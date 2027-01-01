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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/optimizer-dark.svg">
  <img src="images/optimizer-light.svg" alt="As written, each block is copied in, computed and copied out before the next starts. With --kernel-opt 2 these steps overlap between neighbouring blocks, and the output stays the same.">
</picture>

## What it does

| Pass | Rewrite |
| --- | --- |
| `--tuda-mosaic-peephole` | `x / c` to `x * (1/c)` for suitable powers of two. With `--fast-math`, also for other constants and loop-invariant divisors; use `rsqrt(x)` for division by `sqrt(x)` or `x * sqrt(x)` |
| `--tuda-mosaic-merge-steps` | Combines consecutive grid steps into a loop over slices of larger blocks, so the DMA pass can pipeline copies inside it |
| `--tuda-mosaic-async-dma` | A loop of blocking copies and work becomes a software pipeline: the next blocks are fetched and the last results written while this block is computed. Copies outside such loops start as early and are waited for as late as possible |
| `--tuda-mosaic-tile-widen` | A loop over 8-row chunks becomes one pass over the whole tile. A loop that carries a tile larger than the vector register file, or that sums rotations of one (a filter), runs over chunks of rows, or is unrolled |
| `--tuda-mosaic-loop-opt` | Moves invariant code out of loops, splits loops where a condition on the loop variable changes (`if (r == 0)`), unswitches, unrolls |

The [full pipeline](conventions.md#optimizer-stage) also checks loop layouts at
every level: libtpu can reject a loop when rows or columns stay identical for
one iteration but diverge later. At level 0, `--fast-math` enables only
preparation and peephole rewrites.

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

The VMEM budget defaults to 16 MiB. Override it with
`-Xpack --vmem-limit-bytes -Xpack BYTES`. The estimate includes window buffers,
scratch and temporary tiles. A v5e core has 32 vector registers of 8 × 128
32-bit words. Rotations and unaligned concatenations can keep whole tiles live
even after unrolling, unlike streaming elementwise operations.
The optimizer limits widening and unrolling accordingly. If a kernel slows down
or exceeds VMEM, compare with `--merge-steps 1` and with level 0.

## Results

The [14-kernel comparison](../test/tpu/plain/README.md) on a v5e and a v6e covers
plain kernels, hand tuning, Pallas and XLA, and on the v5e the effect of grid merging.

The [microbenchmarks](../test/tpu/optimizer/naive.cpp) below isolate specific
rewrites (v5e-1, libtpu 0.0.55, `f32[32768,512]`). “As written” and “Hand-tuned”
use level 0.

| Kernel | As written | `--kernel-opt 2` | Hand-tuned |
| --- | ---: | ---: | ---: |
| 24 Euler steps, first one special | 1699 µs | 353 µs | 351 µs |
| Layer norm, 8 rows at a time | 812 µs | 314 µs | 314 µs |
| Gate, three blocking copies per block | 521 µs | 313 µs | 313 µs |
| 12 Newton steps, 8 rows at a time | 488 µs | 317 µs | 317 µs |
| In-place scale, blocking copies | 285 µs | 213 µs | 214 µs |

The outputs of the first two columns are byte-identical.

The grid rewrite can change already-tuned code too. In a build of 2026-12-24,
level 2 changed the Mosaic IR of 10 of 184 Pallas comparison kernels, versus 3
with merging disabled. Of the 13 engine kernels, level 2 made one
flash-attention configuration (`fa_4096_512x512`) 5.7% faster than level 0. The
others changed by -1 to 3%. All outputs were byte-identical.

## What "every bit" rests on

- Compute is never reordered against compute that depends on it, and float sums are
  never regrouped. libtpu itself does regroup some long chains of products in
  straight-line code, independently of the TUDA optimization level.
- **A constant can change the result of an op.** What the TPU computes and what MLIR
  and libtpu fold at compile time are different numbers: folded `exp(0.4)` is 21 units
  in the last place off the TPU's own, `log` and `tanh` up to thousands and hundreds,
  and the TPU flushes denormals. Also `x + 0`, `x * 1` and `max(x, x)` become `x`,
  denormals and NaN payloads included. A loop can hide a constant, e.g. the
  zero that starts a sum. To unroll the loop fully without exposing it to
  constant folding, the optimizer can compute that zero at run time from the
  nonnegative grid index (`pid >> 31`). If it cannot rule out a rounding change,
  it keeps a loop. `--fast-math` relaxes this check.
- The same happens when a loop goes away because all of it moved in front: its
  result may turn out to be the other operand of a `max`, or a stored constant
  may meet its load. The optimizer then leaves the loop alone. libtpu also knows
  the index of a grid dimension with a single step, so that one counts as a
  constant.
- Two copies overlap only if they provably touch different HBM bytes or both read.
  Operands tied by `alias=` may be the same buffer. Offsets must be affine in the loop
  variable.
- Even independent copies may need a boundary. A wait inside a chain of
  loads and stores can stop libtpu recognizing identical operands of a float
  min/max. The straight-line scheduler avoids cutting live tiles there.
  It also keeps the original boundaries when VMEM buffers alone eat into the
  2 MiB reserve, as a later widening pass may combine the work on both sides.
- Unrolling a running product over independent rows exposes a chain of
  multiplies to libtpu's accumulation reassociation. Without `--fast-math`
  the optimizer keeps the loop. See the [regression cases](../test/fuzz/README.md#hardware-regressions).
- What cannot be proved is left alone. DMAs started and waited for by hand,
  semaphores and trace scopes are not moved.

This assumes a well-defined kernel. In particular, mask any elements of a block
outside the array: those values can change when grid steps are merged.

## Checking it

- `test/tpu-opt/{opt_*,tile_*}.mlir`: every rewrite, and the look-alikes that must
  not be touched.
- [Optimizer fuzzing](../test/fuzz/README.md#the-optimizer) checks output bytes in
  the simulator and on a TPU. The simulator does not fold constants the way libtpu
  does, so errors in denormals, -0 and NaN payloads show on a TPU only. They are
  rare: the last two that fuzzing found took about 3,400 kernels. Offline v5e compilation catches VMEM rejections
  but cannot test rounding or performance.
- In `test/tpu/optimizer/`, run `run.sh` for the benchmarks, `pairs.py --time FILE.mlir...`
  for individual modules, or `engine_kernels.sh` with `compare.py` for engine kernels.
  `rebuild_difftest.py` rebuilds the Pallas comparison for `tpu_validate.py`.

On a v6e the same suites gave equal bytes at levels 0 and 2
([record](../test/tpu/README.md#tpu-v6e-2026-12-31-utc)). The cost model for merging grid
steps is fitted on a v5e only.
