# Differential test against Pallas

These tests check without a TPU that TUDA and Pallas **lower to equivalent code**.
Both sides lower the same kernel to StableHLO. The test takes the `tpu_custom_call`,
decodes the Mosaic bytecode in its `backend_config`, normalizes it and compares
part by part.

**This covers the lowering only, not numerical results and not speed.** Those need
a real TPU: see [test/tpu](../tpu/README.md).

## Running

```sh
scripts/difftest_env.sh deps/jax-venv        # jax at the pinned commit, with jaxlib 0.12.1
cmake ... -DTUDA_DIFFTEST_PYTHON=$PWD/deps/jax-venv/bin/python
ctest --test-dir build -R difftest --output-on-failure
```

With ClangIR, CTest prepares `shared-primitives/prims.cir` once per run
for all the primitive cases, including negative ones. A filter like
`-R '^difftest.pallas.prim_exp2$'` also runs the preparation fixture.
Each test still selects and lowers its own kernel, generates its own Pallas
reference and writes its own report. Without ClangIR the checked-in CIR is used.

On a TPU VM, also point `TUDA_DIFFTEST_PYTHON` at a separate CPU environment
**without libtpu**. Setting `JAX_PLATFORMS=cpu` is not enough: the pinned JAX checks
the installed libtpu version, and with 0.0.55 `prim_conv`, `prim_conv1d` and their
negative padding test fail before lowering. Use the
[TPU environment](../tpu/requirements.txt) to run on the device.

If `TUDA_DIFFTEST_PYTHON` is not set, CMake tries the default Python 3. If that
Python cannot import jax, these tests are not registered. Some CPU tests in
`engine/` are registered only when the variable is set.

The jax 0.12.1 wheel lowers Pallas quite differently from the pinned commit. The
Python side therefore installs the pinned jax from source (`e3ce09b`, see
`requirements.txt`) with jaxlib 0.12.1 from the same period. Without a TPU backend
jax serializes Mosaic at its forward-compatible version 15, which matches
`tpu-opt --mosaic-version=15`.

To run one kernel:

```sh
python test/difftest/pallas_kernels.py --out /tmp/out vector_add
python test/difftest/mosaic_diff.py /tmp/out/vector_add.pallas.stablehlo.mlir tuda.stablehlo.mlir \
    --name vector_add --report /tmp/out/report.md --dump-dir /tmp/out
```

## What is compared

| Part | Content |
|---|---|
| Outer module | module attributes, signature of `main` |
| custom_call | `call_target_name`, `kernel_name`, operand and result types and layouts, `has_side_effect`, `api_version` and so on |
| backend_config | fields, their order, and the JSON text without the body |
| Mosaic bytecode | version, producer, `stable_mosaic.version`, serialized op names |
| Functions | list of functions, signatures, `dimension_semantics`, `iteration_bounds`, `window_params`, `scalar_prefetch`, `scratch_operands`, `core_type` |
| Function bodies | the kernel and every index_map transform: first the text, then, if it differs, the text after `canonicalize,cse` |

## Verdicts

- **same**: identical.
- **cosmetic**: does not affect the compiled result. Only these count: the outer
  module name (`jit_x` against `tuda_x`), `jax.uses_shape_polymorphism`, defaults that
  are written out (`api_version = 1`), `mhlo.frontend_attributes`, which only Pallas
  has, the producer string, function bodies that are equal after canonicalize+cse
  (with the constants that canonicalize hoists put in a fixed order), and serialized
  op names that differ only in ops that canonicalize removes, such as the identity
  `vector.shape_cast` that Pallas adds when lowering under a TPU mesh.
- **accepted**: a semantic difference that was reviewed and is accepted for now,
  listed in `known_differences.json`.
- **semantic**: everything else. An unlisted semantic difference fails the test.

55 negative tests (`difftest.negative.*`) break the Pallas side on purpose to
confirm that the tool notices. 32 of them (`primbad_*`) each change one primitive in
`pallas_prims.py`. The other 23 are:

- vector_add: a different operation, index_map and dimension_semantics
- matmul_acc: an extra scratch; scoped: no run_scoped region
- dma_copy: a missing wait, and an input in HBM instead of ANY
- double buffering: the next block copied into the slot in use
- prefetch_gather: an index_map that does not read the prefetched array
- dyn_slice: a different mask range
- while_break: a loop condition that ignores the break flag
- switch_chain: case 2 sent to default; switch_fall: no fall-through
- goto_out: the multiplication after the loop is not skipped
- early_return: the return does not stop the loop
- flash_attention: `sm_scale` 0.125 instead of 1.0; the causal kernel against the
  non-causal Pallas module; the backward pass with a different `sm_scale`
- gmm: k not split into blocks; splash backward: a mask that lets everything through
- paged attention: a soft cap; ragged paged attention: a sliding window
- all_gather: operands in HBM

Pallas asks for the TPU model when it lowers `run_scoped` and `sync_copy`, which on a
CPU fails with `Unsupported TPU device kind: cpu`. `pallas_kernels.py` exports the
kernels in `NEEDS_TPU_MESH` under an abstract TPU mesh (`TPU v5 lite`); ragged paged
attention needs it too. all_gather, in `SHARDED_4`, uses an abstract mesh of four
devices with the input sharded by rows. With the pinned jax the output is the same
for v4, v5 lite and v6 lite.

## Results (2026-12-18)

The full build of 2026-12-22 ran the whole suite, including `accumulate` and the 142
single-primitive tests (`prim_*`); see the
[release check](../tpu/README.md#release-check-2026-12-22). The notes below are from
the earlier review of the larger kernels.

There is no semantic difference for `vector_add`, `matmul_bf16`, `matmul_acc` (scratch
accumulator), `scoped` and `scoped_ret` (`run_scoped`), `dma_copy`, `dma_sync`,
`dma_double_buffer`, `prefetch_gather`, `smem_scale`, `dyn_slice`, `nd_block`,
`while_acc`, `while_break`, `for_continue`, `switch_chain`, `switch_fall`, `goto_out`,
`early_return`, `flash_attention`, `flash_attention_bf16`, `flash_attention_causal`,
`flash_attention_ab`, `flash_attention_segment_ids` and `flash_attention_bwd` (3
kernels), nor for the ops that ship with jax: `jax_double`, `jax_matmul`,
`jax_matmul_bf16`, `jax_gmm`, `jax_tgmm`, `jax_philox`, `jax_threefry`, `jax_splash`,
`jax_splash_bwd` (3 kernels), `jax_paged_attention`, `jax_ragged_paged_attention` and
`jax_all_gather`.

- **Wrappers of the jax ops.** XLA computes some things outside the kernel: megablox's
  group metadata, key reshaping and output slicing for philox and threefry, splash's
  mask metadata, the broadcast of segment_ids. TUDA's wrapper takes the kernel's own
  operands, so `main.types` differs. This is listed per variant in
  `known_differences.json`, also for paged and ragged paged attention. For all_gather
  jax's wrapper is a shard_map over 4 partitions and TUDA's is the per-device custom
  call, so `num_partitions` is listed as well. The operands and results of the
  `tpu_custom_call` itself are compared separately and agree.
- **Scratch.** These match Pallas `scratch_shapes`: the trailing scratch memrefs,
  `scratch_operands = 1`, and `window_params` and transforms that cover only the block
  operands.
- **run_scoped.** The `memref.alloca` at the start of the `tpu.region`, the body and
  `tpu.yield`, with and without a return value, match `pl.run_scoped`.
- **DMA.** These match Pallas: `memory_space<any>` and the empty window `{}` of `pl.ANY`
  operands, transforms numbered by block operand, the semaphore scratch
  `memref<[2x]!tpu.dma_semaphore, semaphore_mem>`, `tpu.memref_slice` and
  `memref_squeeze`, `tpu.enqueue_dma` with `tpu.wait_dma <wait_target = true>`, and
  `tpu.region { tpu.sem_alloc ... }` for `sync_copy`. C++ `i % 2` truncates, so the
  reference uses `lax.rem`; jnp's `%` rounds down and adds a chain of selects.
- **Scalar prefetch and SMEM.** These match: `scalar_prefetch = 1`, prefetched memrefs
  after the grid indices, one more prefetch argument per transform, `idx[i]` as
  `index_cast` + `memref.load`, `window_bounds = array<i64: 4>` for the SMEM block and
  `pipeline_mode<synchronous>` for a window over a whole VMEM block. The comparison
  showed that the C++ builders for `memref.load` and `memref.store` write the defaults
  `nontemporal = false` and `invariant = false`; they were removed.
- **Dynamic slices and masks.** These match: `muli` + `index_cast` for
  `pl.ds(i * 8, 8)`, `tpu.vector_store ... masked`, `tpu.iota <dimensions = [1]>`,
  `cmpi` + `select` for `jnp.where`, and `vector<1x1xMxN>` loads and stores with a
  `shape_cast` for 4-D blocks.
- **Loops.** A C++ `while` becomes an `scf.while` with the condition in the before
  region, as `lax.while_loop` does, with carried values in the order of the state
  tuple. A counted `for` with a run-time bound becomes an i32 `scf.for`, as
  `lax.fori_loop` does. Pallas has no break or continue. `break` corresponds to an extra
  "left the loop" flag in the state with `& ~brk` in the condition, and `continue` to a
  `lax.cond` in the body. TUDA lowers to the same forms.
- **Flash attention.** The reference is jax's own
  `jax.experimental.pallas.ops.tpu.flash_attention` (non-causal, `sm_scale=1.0`,
  `block_q = block_k = 128`, q 2×2×256×128, k and v 2×2×512×128), not a kernel written
  for this test. The TUDA version in `examples/flash_attention/` follows Pallas's order
  of operations: initialize m, l and acc at `kv == 0`, `q @ k^T` with `matmul_nt`, online
  softmax with `row_max`, `maximum` and `exp`, correct l and acc, cast `p` to the input
  type, accumulate its product with v, and write o on the last kv block. The 2×2×2×4
  grid, the dimension semantics (three parallel, the last arbitrary), the three
  scratches, the index_maps and the cost estimate match. After canonicalize+cse the 69
  ops of the f32 body are identical, and the bf16 body matches too, including the
  `arith.truncf` of `p` and the output. In the causal version the index_map of k and v is
  a `lax.select` that reads block 0 above the diagonal and saves the DMA.
  TUDA writes the same condition as a `TUDA_INDEX_MAP` function, which lowers to the
  same `arith.select`. The kernel skips blocks above the diagonal with an `if` and
  builds the mask from an iota with an offset, like `pl.when` and `jnp.where`.
- **Identical everywhere:** backend_config (fields, order, text without the body),
  bytecode version and producer, function signatures, grid and dimension_semantics,
  window_params, layouts, kernel names.
- **Cosmetic only:** the outer module name, `jax.uses_shape_polymorphism`, the
  `api_version = 1` that TUDA writes out, the `kernel_metadata` that only Pallas has, one unused `vector.load`
  in Pallas kernels (from its swap semantics), and duplicate constants in transforms.
  The last two disappear after canonicalize.
- **Fixed in TUDA because of this test:** a store used to lower to `vector.store` and now
  uses `tpu.vector_store` like Pallas; a redundant `nontemporal = false` on
  `vector.load` is gone.

The Mosaic dialect and serde in jaxlib 0.12.1 and the XLA `f762b64` that TUDA uses are
not the same source. Both sides are decoded with the same tool before comparing.
