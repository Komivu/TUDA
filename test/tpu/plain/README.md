# Plainly written kernels

Does `--kernel-opt` help with kernels written without looking at the optimizer?
Two Claude agents wrote the 14 plain kernels from one-line descriptions, the
headers, examples and API docs. They saw some commit titles but not the optimizer,
its tests or its documentation. The plain versions were frozen before timing.
The tuned variants and some compiler improvements came **after** those first
timings, so this is not a held-out benchmark. Some kernels still use explicit
padding from before [smaller VMEM blocks](../../../docs/conventions.md) were supported.

Run from the repository root with the [full compiler](../../../README.md#part-2--full-compiler-linux-x86-64)
and JAX. Set `TUDA_CC` if `tuda-cc` is not in `build/compiler/tuda-cc/`. For the
TPU run, use [these versions](../requirements.txt).

```sh
JAX_PLATFORMS=cpu python3 test/tpu/plain/bench.py build /tmp/plain
JAX_PLATFORMS=tpu python3 test/tpu/plain/bench.py run /tmp/plain
```

Append names such as `jacobi fir` to both commands to run a subset. The runner
prints one JSON record per kernel, including the median call time in microseconds
(`us`), relative interquartile range (`spread`) and a byte comparison between
levels 0 and 2 (`opt_bits_equal`).

## Results

Both tables are from the 2026-12-24 development build on a TPU v5e-1 with
libtpu 0.0.55, **before** tightening the VMEM checks for grid merging and tile
widening. The compiler may now choose different blocks.

The first table shows median µs per call over 11 rounds with the variants timed
in shuffled order. “As written” and “Tuned” use level 0; “Tuned” builds
`*_tuned.cpp` where present. Pallas follows the plain algorithm; XLA is
`jax.jit` of the JAX reference without a custom kernel.

| Kernel | As written | `--kernel-opt 2` | and `--fast-math` | Tuned | Pallas | XLA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| softmax | 418 | 418 | 417 | – | 418 | 779 |
| rmsnorm | 418 | 417 | 417 | – | 417 | 597 |
| swiglu | 559 | 558 | 558 | – | 557 | 547 |
| adam | 728 | 724 | 723 | – | 725 | 729 |
| attention | 143 | 141 | 141 | 107 | 142 | 435 |
| cross_entropy | 368 | 368 | 368 | – | 368 | 815 |
| rope | 136 | 114 | 114 | 114 | 135 | 150 |
| black_scholes | 414 | 412 | 412 | – | 412 | 1011 |
| mandelbrot | 1011 | 277 | 277 | 205 | 1010 | 1750 |
| jacobi | 462 | 369 | 369 | 285 | 462 | 1453 |
| nbody | 688 | 687 | 519 | 234 | 695 | 1566 |
| kmeans | 139 | 140 | 141 | 140 | 141 | 141 |
| cumsum | 212 | 209 | 209 | – | 211 | 1077 |
| fir | 1263 | 1012 | 1014 | 438 | 1013 | 3121 |

On the test inputs, every variant met its kernel's tolerance against XLA, and
the level 2 outputs without `--fast-math` were byte-identical to level 0. A tiny
call (adding one to an 8 × 128 array) took 87 µs here. Treat differences near
that dispatch cost, especially for attention, rope and kmeans, with caution.

- **Most kernels gained little.** Softmax, rmsnorm, adam, cross_entropy,
  black_scholes and cumsum were already near copy speed (about 640 GB/s of reads
  and writes combined). Swiglu was close to the cost of its three matrix products.
- **Loops benefited most.** Mandelbrot ran 3.6× faster, Jacobi and FIR about
  1.25×. FIR caught up with Pallas: tracing unrolls the Python loop over the taps,
  while the C++ loop stays a loop until optimized.
- **Tuning by hand changes the comparison.** FIR regroups sums; nbody reuses
  forces across pairs of blocks. Both can change rounding. Mandelbrot checks for
  escape every eighth iteration and then refines the count, assuming escaped
  points never return. This is not proved for rounded arithmetic. The tuned
  attention and kmeans files document overflow and near-tie differences.
  Jacobi pipelines copies across all blocks rather than just the merged steps.

## Isolating grid merging

A separate experiment used larger inputs for four kernels and kept softmax at
its original size as a control. Both columns use `--kernel-opt 2`: compare
`--merge-steps 1` (original grid) with the automatic choice. The output bytes
matched for each pair. Times are median µs per call over five rounds; these
shapes are not a second mode of `bench.py`.

| Kernel | Operand | Grid as written | Time | Merged grid | Time |
| --- | --- | ---: | ---: | ---: | ---: |
| rope | 256 heads x 4096 x 128 | 256 x 8 | 3197 | 256 x 1 | 1679 |
| jacobi | 16384 x 1024 | 64 | 871 | 32 | 758 |
| kmeans | 262144 x 128 | 512 | 763 | 64 | 667 |
| attention | 64 heads x 2048 x 128 | 64 x 8 | 1118 | 64 x 1 | 1102 |
| softmax | 32768 x 1024 | 128 | 444 | 128 | 441 |
