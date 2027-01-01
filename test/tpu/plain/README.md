# Plainly written kernels

Two Claude agents wrote the 14 kernels from one-line descriptions, headers,
examples and API docs, without reading the optimizer, its tests or docs. They
saw some commit titles. The plain versions were frozen before timing; the
tuned variants and some compiler improvements followed, so the results are
not a held-out evaluation. Some kernels still pad inputs despite support for
[smaller VMEM blocks](../../../docs/conventions.md#vmem-block-shapes).

Run from the repository root with the [full compiler](../../../docs/building.md#full-compiler-linux-x86-64)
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

The first and the last table were measured on 2026-12-25 on a TPU v5e-1 with libtpu 0.0.55.

The first table shows median µs per call over 11 rounds with the variants timed
in shuffled order. “As written” and “Tuned” use level 0; “Tuned” builds
`*_tuned.cpp` where present. Pallas follows the plain algorithm; XLA is
`jax.jit` of the JAX reference without a custom kernel.

| Kernel | As written | `--kernel-opt 2` | and `--fast-math` | Tuned | Pallas | XLA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| softmax | 419 | 417 | 418 | – | 417 | 778 |
| rmsnorm | 419 | 418 | 418 | – | 418 | 598 |
| swiglu | 559 | 557 | 558 | – | 558 | 548 |
| adam | 723 | 721 | 722 | – | 721 | 726 |
| attention | 142 | 140 | 140 | 107 | 141 | 433 |
| cross_entropy | 369 | 369 | 369 | – | 369 | 817 |
| rope | 136 | 115 | 115 | 114 | 135 | 151 |
| black_scholes | 414 | 413 | 413 | – | 413 | 1012 |
| mandelbrot | 1012 | 277 | 278 | 204 | 1011 | 1751 |
| jacobi | 462 | 369 | 369 | 284 | 461 | 1451 |
| nbody | 688 | 688 | 519 | 235 | 696 | 1568 |
| kmeans | 139 | 140 | 140 | 114 | 139 | 130 |
| cumsum | 213 | 210 | 210 | – | 212 | 1081 |
| fir | 1268 | 985 | 984 | 439 | 1016 | 3127 |

On the test inputs, every variant met its kernel's tolerance against XLA, and
the level 2 outputs without `--fast-math` were byte-identical to level 0. A tiny
call (adding one to an 8 × 128 array) took 118 µs here. Treat differences near
that dispatch cost, especially for attention, rope and kmeans, with caution.

- **Most kernels gained little.** Softmax, rmsnorm, adam, cross_entropy,
  black_scholes and cumsum were already near copy speed (about 640 GB/s of reads
  and writes combined). Swiglu was close to the cost of its three matrix products.
- **Loops benefited most.** Mandelbrot ran 3.6× faster, Jacobi 1.25× and FIR
  1.29×. Pallas unrolls the Python loop over the taps of FIR while tracing; the
  C++ loop stays a loop until optimized. Level 2 also works on 8 rows at a time
  there, which made it 3% faster than Pallas.
- **Tuning by hand changes the comparison.** FIR regroups sums; nbody reuses
  forces across pairs of blocks. Both can change rounding. Mandelbrot checks for
  escape every eighth iteration and then refines the count, assuming escaped
  points never return. This is not proved for rounded arithmetic. The tuned
  attention and kmeans files document overflow and near-tie differences.
  Jacobi pipelines copies across all blocks rather than just the merged steps.

### On a TPU v6e

The same on a v6e-1 on 2026-12-31 (commit `e0e27d9`, libtpu 0.0.55). Every variant met its
tolerance, and levels 0 and 2 were byte-identical. A tiny call took 61 µs.

| Kernel | As written | `--kernel-opt 2` | and `--fast-math` | Tuned | Pallas | XLA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| softmax | 231 | 225 | 232 | – | 223 | 472 |
| rmsnorm | 228 | 232 | 224 | – | 225 | 350 |
| swiglu | 201 | 201 | 200 | – | 199 | 144 |
| adam | 406 | 402 | 411 | – | 393 | 408 |
| attention | 104 | 101 | 101 | 67 | 103 | 135 |
| cross_entropy | 250 | 244 | 243 | – | 246 | 488 |
| rope | 106 | 65 | 65 | 66 | 105 | 88 |
| black_scholes | 228 | 228 | 233 | – | 220 | 646 |
| mandelbrot | 575 | 223 | 223 | 176 | 574 | 1012 |
| jacobi | 328 | 286 | 286 | 213 | 327 | 1014 |
| nbody | 410 | 409 | 348 | 152 | 409 | 867 |
| kmeans | 121 | 107 | 107 | 71 | 121 | 79 |
| cumsum | 132 | 116 | 115 | – | 131 | 554 |
| fir | 844 | 663 | 662 | 346 | 655 | 1952 |

Mandelbrot gained 2.6× from level 2, rope 1.6×, and fir, jacobi, kmeans and cumsum 1.1× to 1.3×.
Softmax, rmsnorm, swiglu, adam, cross_entropy and black_scholes varied by up to 10%
between rounds (interquartile range), so small differences there mean nothing. XLA was faster for swiglu and kmeans, as on the v5e, and level for adam.

## Isolating grid merging

A separate experiment used larger inputs for four kernels and kept softmax at
its original size as a control. Both columns use `--kernel-opt 2`: compare
`--merge-steps 1` (original grid) with the automatic choice. The output bytes
matched for each pair. Times are median µs per call over five rounds; these
shapes are not a second mode of `bench.py`.

| Kernel | Operand | Grid as written | Time | Merged grid | Time |
| --- | --- | ---: | ---: | ---: | ---: |
| rope | 256 heads x 4096 x 128 | 256 x 8 | 3196 | 256 x 1 | 1683 |
| jacobi | 16384 x 1024 | 64 | 870 | 32 | 757 |
| kmeans | 262144 x 128 | 512 | 764 | 64 | 664 |
| attention | 64 heads x 2048 x 128 | 64 x 8 | 1125 | 64 x 1 | 1104 |
| softmax | 32768 x 1024 | 128 | 446 | 128 | 448 |
