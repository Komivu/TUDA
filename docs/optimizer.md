# The device-code optimizer (`--kernel-opt`)

```sh
tuda-cc kernel.cpp --kernel-opt 2 ...              # same output bits, less time
tuda-cc kernel.cpp --kernel-opt 2 --fast-math ...  # also rewrites that change rounding
```

Level 0, the default, keeps the lowering that matches Pallas op for op. From level
1 up `tpu-opt` rewrites the Mosaic kernel before libtpu sees it (levels 1 to 3 do
the same today). All rewrites
at `--kernel-opt` keep every output bit. In the runtime, pass
`JitKernelSpec::compile_args = {"--kernel-opt", "2"}`.

libtpu schedules instructions and allocates registers well, but it takes the
structure of a kernel as given: on a v5e with libtpu 0.0.55 it does not move
invariant code out of loops, unroll, peel, merge row loops or overlap blocking
copies. These passes do.

## What it does

| Pass | Rewrite |
| --- | --- |
| `--tuda-mosaic-peephole` | `x / c` to `x * (1/c)` when `c` is a power of two. With `--fast-math` also for other constants and for a divisor that a loop does not change, and `a / sqrt(x)` to `a * rsqrt(x)` |
| `--tuda-mosaic-async-dma` | A loop of blocking copies and work becomes a software pipeline: the next blocks are fetched and the last results written while this block is computed. Copies outside such loops start as early and are waited for as late as possible |
| `--tuda-mosaic-tile-widen` | A loop over 8-row chunks becomes one pass over the whole tile. A loop that carries a tile larger than the vector register file runs over chunks that fit, or is unrolled |
| `--tuda-mosaic-loop-opt` | Moves invariant code out of loops, splits loops where a condition on the loop variable changes (`if (r == 0)`), unswitches, unrolls |

Why tile sizes matter: a v5e core has 32 vector registers of 8 x 128 32-bit words.
Straight-line elementwise code is evaluated register by register however large the
tile is. A tile that a loop carries from one iteration to the next is not: a
256 x 256 f32 tile takes 64 registers and is spilled in every iteration.

## Results

TPU v5e-1, libtpu 0.0.55, f32. "As written" is a plain first version of the
kernel, "hand-tuned" the same math restructured by hand
([naive.cpp](../test/tpu/optimizer/naive.cpp), operands of 32768 x 512). The
kernels were written for this test, to contain what the passes look for.

| Kernel | As written | `--kernel-opt 2` | Hand-tuned |
| --- | ---: | ---: | ---: |
| 24 Euler steps, first one special | 1704 µs | 354 µs | 352 µs |
| Layer norm, 8 rows at a time | 812 µs | 314 µs | 314 µs |
| Gate, three blocking copies per block | 524 µs | 313 µs | 314 µs |
| 12 Newton steps, 8 rows at a time | 488 µs | 318 µs | 318 µs |
| In-place scale, blocking copies | 285 µs | 212 µs | 212 µs |

The outputs of the first two columns are byte-identical.

**Kernels that are already tuned gain next to nothing.** The engine's W8A8 GEMM gets
0.4 to 1.3% faster; its flash attention and adaLN kernels do not change. Of the 184
kernels of the Pallas comparison three change at all. A window of a grid kernel is
double-buffered by Mosaic anyway, so the DMA pass matters only to kernels that copy
for themselves.

## What "every bit" rests on

- Compute is never reordered against compute that depends on it, and float sums are
  never regrouped.
- **A constant can change the result of an op.** What the TPU computes and what MLIR
  and libtpu fold at compile time are different numbers: folded `exp(0.4)` is 21 units
  in the last place off the TPU's own, `log` and `tanh` up to thousands and hundreds,
  and the TPU flushes denormals. Also `x + 0`, `x * 1` and `max(x, x)` become `x`,
  denormals and NaN payloads included. Both levels fold what is constant in the source,
  with equal results. But a loop hides constants (the 0 that a sum starts with), and
  the passes do not unroll or split one if that would uncover them. Two iterations or
  more stay a loop there; `--fast-math` drops the rule.
- Two copies overlap only if they provably touch different HBM bytes or both read.
  Operands tied by `alias=` may be the same buffer. Offsets must be affine in the loop
  variable.
- What cannot be proved is left alone. DMAs started and waited for by hand,
  semaphores and trace scopes are not moved.

Extra buffers count against the VMEM limit (`tuda-pack --vmem-limit-bytes`, which
`tuda-cc -Xpack` passes on); the pass uses fewer buffers, or none, when they do
not fit.

## Checking it

- `test/tpu-opt/{opt_*,tile_*}.mlir`: every rewrite, and the look-alikes that must
  not be touched.
- [`opt_fuzz.py`](../test/fuzz/README.md) compiles random kernels at levels 0 and 2
  and compares the outputs byte for byte, in the CPU simulator (which also checks
  DMA use) and on a TPU. The rounding rule above came out of a TPU run; the simulator
  computes with host arithmetic and cannot see it.
- `test/tpu/optimizer/run.sh` times the benchmarks, `engine_kernels.sh` with
  `compare.py` the engine's kernels, and `rebuild_difftest.py` rebuilds the Pallas
  comparison at a given level for `tpu_validate.py`.

Costs were fitted on a v5e. The rewrites are valid on a v6e, but whether they pay there
has not been measured.
