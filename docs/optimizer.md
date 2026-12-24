# The device-code optimizer (`--kernel-opt`)

```sh
tuda-cc kernel.cpp --kernel-opt 2 ...                  # optimize for the same output bits
tuda-cc kernel.cpp --kernel-opt 2 --merge-steps 1 ...  # keep the original grid
tuda-cc kernel.cpp --kernel-opt 2 --fast-math ...      # allow changes in rounding
```

Level 0, the default, lowers the kernel without the optimization passes. Levels 1
to 3 currently run the same passes on Mosaic IR before libtpu sees it. They target
the same output bytes as level 0. In the runtime, set
`JitKernelSpec::compile_args = {"--kernel-opt", "2"}`.

libtpu schedules instructions and allocates registers well, but it takes the
structure of a kernel as given: on a v5e with libtpu 0.0.55 it does not move
invariant code out of loops, unroll, peel, merge row loops or overlap blocking
copies. These passes do.

## What it does

| Pass | Rewrite |
| --- | --- |
| `--tuda-mosaic-peephole` | `x / c` to `x * (1/c)` for suitable powers of two. With `--fast-math`, also for other constants and loop-invariant divisors; use `rsqrt(x)` for division by `sqrt(x)` or `x * sqrt(x)` |
| `--tuda-mosaic-merge-steps` | Combines consecutive grid steps into a loop over slices of larger blocks, so the DMA pass can pipeline copies inside it |
| `--tuda-mosaic-async-dma` | A loop of blocking copies and work becomes a software pipeline: the next blocks are fetched and the last results written while this block is computed. Copies outside such loops start as early and are waited for as late as possible |
| `--tuda-mosaic-tile-widen` | A loop over 8-row chunks becomes one pass over the whole tile. A loop that carries a tile larger than the vector register file runs over chunks that fit, or is unrolled |
| `--tuda-mosaic-loop-opt` | Moves invariant code out of loops, splits loops where a condition on the loop variable changes (`if (r == 0)`), unswitches, unrolls |

The optimizer legalizes operations for libtpu before and after these passes. At
level 0, `--fast-math` enables only the preparation and peephole steps. The
[full pipeline](conventions.md#optimizer-stage) also checks loop layouts at every
level: libtpu can reject a loop when a tile starts with identical rows or columns
and they first differ on a later iteration.

## Merging grid steps

For example, 4,096 steps of 8 rows can become 64 steps of 512 rows. Inside step
`p`, the loop visits slices `n = 0..63` with the original program ID `64*p + n`.
This saves grid overhead. A table shared by consecutive steps may now need only
one copy. The trade-off is larger VMEM blocks and fewer steps over which to overlap
copies and compute.

At levels 1 to 3, `--merge-steps N` selects the policy:

- **0 (default)**: use a cost model fitted on a v5e. It leaves at least eight
  steps and requires a predicted saving of more than 3% of the modeled cost.
- **1**: skip merging without turning off the other optimizations.
- **N > 1**: request the largest legal factor up to N that fits the VMEM
  estimate, bypassing the cost test. The factor counts original steps per
  new step, not the number of steps left.

The pass works from the innermost dimension of a static grid outwards. Along the
dimension being merged a window must stay fixed or advance by one aligned block
at a time. Parallel steps must not write a fixed window. To inspect the decision,
compare `iteration_bounds` and `window_bounds` in `tuda-cc --emit mosaic` output.

The optimizer budgets 16 MiB of VMEM by default. Set a different limit with
`-Xpack --vmem-limit-bytes -Xpack BYTES`. The estimate includes window buffers,
scratch and temporary tiles. A v5e core has 32 vector registers of 8 x 128
32-bit words. Ordinary elementwise operations stream through them, but loop-carried
tiles, rotations and concatenations at unaligned boundaries can need space for
whole tiles. The optimizer limits widening and unrolling in such cases. Neither the VMEM
estimate nor the speed prediction is exact. If libtpu reports a VMEM error or a
kernel slows down, compare with `--merge-steps 1` and with level 0.

## Results

In a [separate test of 14 plain kernels](../test/tpu/plain/README.md), level 2
helped most with loops (Mandelbrot, Jacobi and FIR). Most other kernels changed
little. On a larger rotary embedding, merging all eight steps per head cut time
from 3,197 to 1,679 µs versus level 2 with merging disabled. These v5e measurements
predate the tighter VMEM checks.

The following earlier v5e-1 measurements (libtpu 0.0.55, f32) predate step merging.
Unlike the 14 plain kernels, these were written to exercise specific rewrites.
"As written" is a first version and "hand-tuned" the same math restructured by
hand ([naive.cpp](../test/tpu/optimizer/naive.cpp), operands of 32768 x 512).

| Kernel | As written | `--kernel-opt 2` | Hand-tuned |
| --- | ---: | ---: | ---: |
| 24 Euler steps, first one special | 1704 µs | 354 µs | 352 µs |
| Layer norm, 8 rows at a time | 812 µs | 314 µs | 314 µs |
| Gate, three blocking copies per block | 524 µs | 313 µs | 314 µs |
| 12 Newton steps, 8 rows at a time | 488 µs | 318 µs | 318 µs |
| In-place scale, blocking copies | 285 µs | 212 µs | 212 µs |

The outputs of the first two columns are byte-identical.

The grid rewrite can change already-tuned code too. In the v5e development
build used for the 14 plain kernels, level 2 changed the Mosaic IR of 10 of
184 Pallas comparison kernels, versus 3 with merging disabled. For one engine
flash-attention configuration (`fa_4096_512x512`), merging reduced the median
from 1,890 to 1,785 µs at level 2 with byte-identical output.

## What "every bit" rests on

- Compute is never reordered against compute that depends on it, and float sums are
  never regrouped.
- **A constant can change the result of an op.** What the TPU computes and what MLIR
  and libtpu fold at compile time are different numbers: folded `exp(0.4)` is 21 units
  in the last place off the TPU's own, `log` and `tanh` up to thousands and hundreds,
  and the TPU flushes denormals. Also `x + 0`, `x * 1` and `max(x, x)` become `x`,
  denormals and NaN payloads included. A loop can hide a constant, e.g. the
  zero that starts a sum. To unroll the loop fully without exposing it to
  constant folding, the optimizer can compute that zero at run time from the
  nonnegative grid index (`pid >> 31`). If it cannot rule out a rounding change,
  it keeps a loop. `--fast-math` relaxes this check.
- Two copies overlap only if they provably touch different HBM bytes or both read.
  Operands tied by `alias=` may be the same buffer. Offsets must be affine in the loop
  variable.
- What cannot be proved is left alone. DMAs started and waited for by hand,
  semaphores and trace scopes are not moved.

This assumes a well-defined kernel. In particular, mask any elements of a block
outside the array: those values can change when grid steps are merged.

## Checking it

- `test/tpu-opt/{opt_*,tile_*}.mlir`: every rewrite, and the look-alikes that must
  not be touched.
- [`opt_fuzz.py`](../test/fuzz/README.md#the-optimizer) compiles random kernels at levels 0 and 2
  and compares the outputs byte for byte, in the CPU simulator (which also checks
  DMA use) and on a TPU. The rounding rule above came out of a TPU run; the simulator
  computes with host arithmetic and cannot see it. For grid cases use
  `gen --kind grid`; for VMEM stress cases use `gen --kind large --no-sim` and
  run the generated pairs on a TPU. With libtpu installed, `tpu DIR --compile-only`
  checks whether a v5e would compile both builds without allocating a TPU.
- `test/tpu/optimizer/run.sh` times the benchmarks, `engine_kernels.sh` with
  `compare.py` the engine's kernels, and `rebuild_difftest.py` rebuilds the Pallas
  comparison at a given level for `tpu_validate.py`.

The performance of these passes on a v6e has not been measured.
