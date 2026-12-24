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

`opt_fuzz.py` checks `tuda-cc --kernel-opt`: it compiles random kernels at level 0
and at `--level`, made of what the passes rewrite and of look-alikes that they must
leave alone, and compares the output bytes.

```sh
python3 test/fuzz/opt_fuzz.py gen --out /tmp/f --count 300 --seed 0   # compile, simulate
python3 test/fuzz/opt_fuzz.py tpu /tmp/f                              # the same pairs on a TPU
```

`gen` runs both modules in `compiler/tuda-evolve/mosaic_sim.py`, which also reports
a buffer used while a copy is in flight. The simulator computes with host
arithmetic, so differences in rounding (a division folded at compile time) show
only in `tpu`. CTest runs 60 seeds without a TPU (`tuda-cc.fuzz.optimizer`).

For the grid merger, use `gen --kind grid`. To stress VMEM, the `large` generator
uses realistic window sizes with rotations and unaligned concatenations.
For example, to check for new compiler rejections on an x86-64 Linux CPU
with [the TPU dependencies](../tpu/requirements.txt):

```sh
python3 test/fuzz/opt_fuzz.py gen --out /tmp/large --kind large --no-sim --all --count 200
JAX_PLATFORMS=cpu python3 test/fuzz/opt_fuzz.py tpu /tmp/large --compile-only
```

`--compile-only` compiles for a single v5e using libtpu's offline compiler and
writes `aot0.json`. It does not execute the kernels or check numerical results.
`level0_rejected` means the baseline already failed; `rejected` means the
optimized build failed where the baseline compiled. Without this flag, use
a real TPU for the byte comparison.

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
