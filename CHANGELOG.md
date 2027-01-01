# Changes

## 0.2.0-alpha.1

The first release with a prebuilt SDK, an alpha for developers. Tested on one TPU v5e
chip and one v6e chip. See [compatibility](docs/compatibility.md)
for versions and limits.

### Release

- The SDK for Linux x86-64 includes the ClangIR compiler, so nobody has to build LLVM first.
  CI builds it, runs every test that needs no TPU, checks it in a clean container and publishes it.
- The example model engines are not in the SDK. `-DTUDA_INSTALL_ENGINE=OFF` leaves
  `tuda-engine` out of your own installation; the default still installs it.
- `tuda-cc --version`. Without a ClangIR compiler, `tuda-cc` now says so and what to do.
- [Parallel strategies](examples/parallel/README.md): data, tensor, pipeline, expert and sequence
  parallel programs with TUDA kernels in JAX and PyTorch, with a mode that runs all chips'
  work on one. Checked that way on a v5e; a run on eight chips is still to come.
- Validated on a [TPU v6e](test/tpu/README.md#tpu-v6e-2026-12-31-utc):
  173 of 182 kernels byte-identical to Pallas, 520 of 520 random kernels equal at levels 0 and 2.

### Compiler

- `tuda-cc` checks full tensor counts, dtypes, ranks, dynamic grid scalars,
  prefetch and whole-buffer shapes against Mosaic. Forwarded `-Xpack --alias`
  entries reach the optimizer and generated header. The packer rejects
  conflicting aliases, incompatible tensor types and overflowing dimensions.
- Keep sufficient VMEM for spills when overlapping copies. Preserve float
  min/max inputs across DMA waits and avoid reassociating independent products
  on unroll. Fold wrapped scalar doubling chains and propagate provable loop
  index alignment. See [hardware regressions](test/fuzz/README.md#hardware-regressions).
- `tuda-cc --kernel-opt 1..3` enables [device optimization](docs/optimizer.md):
  grid-step merging, DMA pipelining and loop rewrites. Level 0 remains the
  default. Use `--merge-steps 1` to keep the original grid or `--fast-math` to
  allow rounding changes. The C++ JIT accepts these flags through
  `JitKernelSpec::compile_args`. See the [v5e comparison](test/tpu/plain/README.md).
- Guard against a libtpu bug that drops scratch stores used only by later
  iterations. Before, such a kernel could compute wrong results without an
  error, at level 0 as well. See the limits in
  [scratch buffers in loops](docs/conventions.md#scratch-buffers-in-loops).
- Some kernels that libtpu rejected with "failed to legalize operation
  'arith.select'" compile now: those where both branches of an `if` only pick,
  slice, join or make constant tiles, or compute small bitwise integer expressions.
- A `double` constant in a kernel is rounded at compile time. Run-time `double`
  arithmetic is an error with a source line; libtpu used to reject the module.
- `tuda_tune.py estimate` chooses a configuration by a cost model, without a TPU. The
  model is fitted to 2,036 measured v5e configurations. The JIT's `fast` mode now uses
  it; before, it ranked candidates by a formula that ignored the kernel.
- [Optimizer fuzzing](test/fuzz/README.md#the-optimizer) compares output bytes
  in the simulator and on a TPU, or checks v5e compilation offline.
- CTest now generates ClangIR for the shared primitive source once per run,
  including filtered runs; Pallas comparisons still run per kernel.

### Kernel programming

- Two-input `emit_pipeline<Grid, BM, XBuf, YBuf>` supports independent input
  prefetch depths for same-shaped, same-dtype, fully tiled 2-D arrays.
- Kernels may use structs, arrays, `std::array`, pointers into locals and
  `constexpr` tables with run-time indices, 8, 16 and 64-bit integers, float
  comparisons, `std::` math functions and single Tile elements (`t[k]`). The
  [C++ subset](docs/cpp-subset.md) lists what is missing.
- VMEM blocks can span a whole array dimension smaller than a TPU tile, or
  a supported fraction of the tile's rows. `tuda-cc` checks the array shapes
  when packing the kernel. See [the shape rules](docs/conventions.md#vmem-block-shapes).
- `std::fmax` and `__builtin_elementwise_max` / `min` on floats compile for the
  TPU; before, libtpu rejected them.
- `RemoteDma` binds the transfer endpoints and semaphores. Separate
  `wait_send()` and `wait_recv()` may replace the existing combined wait.
  This does not add multi-device execution to the standalone PJRT runtime.

### H3 (example)

- The tuning spec moved from `compiler/tuda-tune/specs/h3.json` to `engine/h3/tune.json`. The
  tuner has no H3 code left: a kernel declares operands that index a table with `TUDA_TUNE_INDEX`.
- `H3_ROUTE_HEADS=14` builds routed attention for groups of 14 heads. This makes
  buckets from 81,920 rows buildable and was 9-13% faster per block from 38,867 to
  72,288 live rows. The default is unchanged. See [engine/h3](engine/h3/README.md).

### Execution plans

- `tuda::plan` describes a model as stages and dispatches it by a separate plan:
  segment sizes, queue depth and resident weights. The H3 C++ engine uses it.
  Its StableHLO, outputs, log lines and executable-cache keys are unchanged.
  See [docs/tuda-plan.md](docs/tuda-plan.md).
- `Execution::TakeOutputs` hands out output buffers before completion, so that
  dependent executions can be queued. `tuda-engine h3 --inflight N` uses it.
- `tuda-engine h3 --prefetch N` loads N streamed blocks at once, 4 by default. On
  the 50-layer checkpoint this cut a fully streamed 4096-row step from 3.26 s to
  2.17 s.
- `tuda-engine attn|h3 --tune-plan` compares plans in one process.
  `engine/bench/tune_dispatch.py` repeats it over processes and replays the choice.

### PyTorch

- **Fixed wrong results from `torch.compile`** after replacing a kernel. PyTorch's on-disk graph
  cache goes by the operator name, so a new process could run the previous kernel. Without a name,
  `torch_op` now adds a hash of the module to it. `Kernel.versioned_name()` does the same
  for a name of your own.
- `validate.py build --tune-db` and `compare.py` build and time kernels with the tiles of a chip.
- `torch_op(..., backend="stablehlo")` registers a complete TUDA module
  without JAX using a private TorchTPU binding. The public `jax_op` path
  remains the default. Both adapters check the packer contract and reject
  aliases, side effects and collectives. The SDK installs the adapter in
  `share/tuda/python`. Added CPU export checks, a real TPU validation
  harness and a W8A8 ConvRot FF2 example with a row-count fallback.
- `interop/torchtpu/tuda_torch.py` registers a compiled kernel as a PyTorch
  operator through TorchTPU's `jax_op`, and attaches handwritten backward
  passes. See [interop/torchtpu](interop/torchtpu/README.md).

### Correctness and compatibility

- Lower narrow integer tile min/max through 32-bit comparisons and fix shape
  inference for `row_sum_col` and `row_max_col`. Work around libtpu layout
  errors in loops whose carried tiles stop being uniform after the first iteration.
- H3 routed attention masks inactive Q/K/V rows before pooling and proxy
  construction. The C++ loader validates input positions, lengths, packing
  and staged buffer sizes. The Python runner distinguishes attention modes
  and checks FF13 layout when switching cached graphs.
- The attention tuner generates valid packed lengths and sorted sparse
  routes. Layout-dependent tiles stay fixed to the supplied tensor ABI.
  FF13 weights and scales follow the candidate's interleaving. Invalid
  measurements and non-finite comparison results are rejected.
- Online search separates problem defines from fallback tiles. Dynamic grids
  follow selected configurations; Q2 need not share the O projection's tile.
  The H3 model spec now supports `verify --check-build-only`.
- The C++ and Python JIT caches track included headers and compiler tools.
  The `--write-config` JSON includes a new `cache_inputs` object with paths
  from the build host. This is local provenance, not a runtime requirement.
- The dispatch benchmark's default inputs (`walk`) make a chain check sensitive to
  the number of calls. The earlier `periodic` and `mixed` inputs remain available.
  Under `mixed` a long chain settles near mean(V) and passes with fewer calls.
- TPU validation reports exact numerical equality and byte equality
  separately. Legacy measurements are not reclassified as byte-identical.

### Upgrade notes

Operators registered with `torch_op(path)` have new names. Export graphs again that refer to
`tuda::KERNEL`, or pass that name.
Rebuild bundles, including generated headers. Start a fresh TPU result
directory and remeasure attention tuning entries before using them as
performance baselines. The model performance tables predate these changes.
See the [v5e validation record](test/tpu/README.md#release-check-2026-12-22)
for the new byte comparisons and live smoke tests.
Streamed H3 inference now holds up to three more blocks (about 1.1 GiB for the
full model) in HBM. Pass `--prefetch 1` for the previous memory use, for example
if `--resident` was set close to the limit.
The `build/tools` symlink is gone: call `build/compiler/<tool>/<tool>` or set
`TUDA_CC`. Installed CMake packages now look for Threads.
See [release checks](docs/release.md).
