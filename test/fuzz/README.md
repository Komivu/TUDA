# Fuzzing TUDA kernels on a TPU

Random kernels whose control flow (if / else, loops with break / continue,
switch, gotos forward and backward, into nested blocks and out of loops and
`tuda::run_scoped` bodies, early returns) and elementwise f32 math are
written once and built twice: by tuda-cc for the TPU and by the host C++
compiler as the reference.

- `fuzz_gen.py --out DIR --count N --seed S` writes N cases (seeds S..S+N-1,
  case `fS`) and `DIR/batch.tgz` for the runner. `--tuda-cc-arg=ARG` passes ARG to
  tuda-cc (e.g. `--tuda-cc-arg=--i1-as-i32` for a libtpu older than 0.0.55).
- `tpu_runner.py` runs on the TPU VM: it takes each batch from the bucket
  inbox (`$TUDA_FUZZ_INBOX`), runs every case's StableHLO module, compares
  with the reference (relative tolerance, NaN equal to NaN) and uploads
  `<batch>.json` and the TPU outputs of the cases that did not match to
  `$TUDA_FUZZ_RESULTS`. Between batches it keeps the TPU busy with a small
  matmul every minute. A case that never finishes hangs the TPU, so a
  watchdog ends the runner after `$TUDA_FUZZ_TIMEOUT` seconds (120); run it
  in a loop (`while :; do python3 tpu_runner.py; sleep 3; done`) and the next
  run reports that case as hung and finishes the batch.
- `fuzz_gen.py --cpu` also runs each case's Mosaic module (`tuda-cc --emit
  mosaic`) in `mosaic_interp.py`, a small CPU interpreter for the ops tuda-cc
  emits, and marks a case `cpu_mismatch` when it disagrees with the host
  build. A case that matches on the CPU and not on the TPU points past TUDA's
  lowering, at Mosaic's compiler or the TPU. CTest runs 30 cases this way
  (`tuda-cc.fuzz.cpu`).
- `tpu_reduce.py CASE_DIR` shrinks a case that gives wrong numbers on the TPU,
  one batch of candidates per round, to `CASE_DIR/kernel.min.cpp`.
- `reduce.py kernel.cpp PATTERN` shrinks a kernel while a local command (by
  default tuda-cc) keeps printing PATTERN, for compile errors.

The cases that found bugs are kept as lit tests in `test/tpu-opt/gotos.mlir`.

## The optimizer

`opt_fuzz.py` compares level 0 with `--level` (default 2) on random kernels.
By default it tests pairs whose Mosaic IR differs; `gen --all` includes
unchanged pairs.

```sh
python3 test/fuzz/opt_fuzz.py gen --out /tmp/f --count 300 --seed 0   # compile, simulate
python3 test/fuzz/opt_fuzz.py tpu /tmp/f                              # the same pairs on a TPU
```

`gen` checks output bytes and DMA hazards in `compiler/tuda-evolve/mosaic_sim.py`.
Only execution on a TPU checks device rounding. CTest runs 60 general seeds
(`tuda-cc.fuzz.optimizer`) and 40 grid cases (`tuda-cc.fuzz.merge_steps`,
`gen --kind grid`) in the simulator.

For VMEM stress tests, `--kind large` generates rotations and unaligned
concatenations on realistic block sizes. On x86-64 Linux with
[the TPU dependencies](../tpu/requirements.txt):

```sh
python3 test/fuzz/opt_fuzz.py gen --out /tmp/large --kind large --no-sim --all --count 200
JAX_PLATFORMS=cpu python3 test/fuzz/opt_fuzz.py tpu /tmp/large --compile-only
```

`--compile-only` targets a single v5e without executing the kernels. In
`aot0.json`, `level0_rejected` means the baseline failed; `rejected` means
only the optimized build failed. Omit this flag on a TPU to compare bytes.

### Hardware regressions

```sh
# On the build host (keep the gen.json, including the simulator hashes)
python3 test/fuzz/opt_fuzz.py gen --regressions --jobs 2 --out /tmp/reg
# On the TPU host
JAX_PLATFORMS=tpu python3 test/fuzz/opt_fuzz.py tpu /tmp/reg --strict
```

This suite compares even pairs where the optimizer now chooses to do nothing.
`--strict` treats a failure of *either* build as a failure. Without it, a
partial set of baseline rejections is still reported but does not fail a
random sweep. An empty selection is an error. For integer-only simulated cases
the device outputs must also match the simulator's byte fingerprints. For
floating point, agreement between levels alone is **not** a numerical oracle.

| Seeds | Failure before the fix |
| --- | --- |
| Mixed 71928, 72141, 202104 | libtpu drops a [loop-carried scratch store](../../docs/conventions.md#scratch-buffers-in-loops) at level 0 |
| Mixed 202590 | overlapping copies **and** widening together exhaust VMEM next to 15 MiB of buffers |
| DMA 230204 | a DMA wait splits two loads, losing the identical-input fold of max and changing subnormals / NaN payloads |
| Window 300485 | after unrolling, per-register folding leaves a scalar select of vectors |
| Window 302309 | libtpu reassociates a product exposed by unrolling |
| Mixed 401014, 401095 | repeated i32 doublings obscure a tile offset that is zero modulo 2³² |
| Window 610110, 610177 | alignment not inferred for a descending induction variable in `scf.while` |

All 11 pairs matched byte for byte on one v5e-1 with libtpu 0.0.55. Other
`arith.select` cases can still fail when an `if` changes some registers of a tile
but not others. Only small, safe integer expressions are additionally hoisted.

The VMEM limit is a property of the **pair**. Pass e.g.
`gen --vmem-limit-bytes 33554432` to request 32 MiB for both levels.
`--tuda-cc-arg` only affects the optimized build. The default limit remains
16 MiB. DMA seeds 505448 and 505457 and window seed 610094 exhausted the
default budget at level 0; the larger budget is not an optimizer speedup.

## Open cases

Kernels that match the host on the CPU interpreter and not on the TPU v5e
(found with libtpu 0.0.50 and jax 0.11.2; all but 3855, which wasn't rerun,
still so with libtpu 0.0.55), so the difference is after TUDA's lowering:

- Seeds 191, 305, 3046, 3047, 3210, 3214, 3855, 3956, 4037, 4091, 4102, 4127,
  4188, 4199: some elements off. The kernels compare results of `sin`, `cos`
  or `tanh` (`tanh(x) > x`), and the TPU's versions round differently from the
  C library's, which flips the compare. Seeds 3956 to 4199 give the same
  output with and without `--i1-as-i32`, on libtpu 0.0.53.3 and 0.0.55.
- Seed 4009: Mosaic rejects the kernel ("Invalid relayout: Non-singleton
  logical dimension is replicated in destination but not in source",
  `32,{0,0}` to `32,{*,*}` for a `vector<32x128xf32>`), on every libtpu tried.

## Fixed on the TPU side

Seeds 159, 3146, 3265 and 3503 also matched on the CPU and gave most of the
output wrong on the v5e (a reduction of seed 159 hung it). Their Mosaic
carried i1 flags (early return, break and goto flags) through nested
`scf.while` loops or out of nested `scf.if`s; Mosaic's LLO for them looked
right, so the fault is after that, in libtpu. `tpu-opt` now carries those
values as i32 (`widenWhileI1` and `widenIfI1` in
`compiler/lib/Transforms/MosaicCanonicalizeAndVerify.cpp`) and all four match.

libtpu 0.0.55 computes them right, and TUDA now pins it
(`test/tpu/requirements.txt`), so the widening is off by default and
`tuda-cc --i1-as-i32` turns it on for an older libtpu. Without it, on the v5e:

| libtpu | 159 | 3146 | 3265 | 3503 |
|---|---|---|---|---|
| 0.0.50 | wrong | wrong | wrong | wrong |
| 0.0.53.3 | wrong | wrong | right | right |
| 0.0.54 | right | right | wrong | right |
| 0.0.55 | right | right | right | right |

With `--i1-as-i32` all four are right on 0.0.53.3, 0.0.54 and 0.0.55 (the
results repeat run to run). 1,200 kernels (seeds 100 to 399, 3000 to 3599
and 3900 to 4199, built without the widening) then ran on 0.0.55: 1,186
match, and the other 14 are the open cases above.
