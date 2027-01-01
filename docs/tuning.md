# Tuning

The fastest block sizes depend on the chip. A kernel declares what may vary, and
`tuda-tune` measures the combinations on a TPU and stores the winner in a database.

Declare tunable tiles and validity constraints right in C++ (`include/tuda/tune.h`):

```cpp
TUDA_TUNABLE(FA_BQ, 256, 512, 768, 1024, 1536, 2048, 2304);
TUDA_TUNABLE(FA_BK, 256, 512, 768, 1024, 1536, 2048, 2304);
TUDA_TUNE_REQUIRE(FA_S % FA_BQ == 0 && FA_S % FA_BK == 0);
TUDA_TUNE_SET(FA_NQ, FA_S / FA_BQ);
TUDA_TUNE_SET(FA_NK, FA_S / FA_BK);
```

## Using tuned settings

```sh
tuda-cc kernel.cpp --tune-db v6e ...                                             # shipped settings
tuda-cc kernel.cpp --tune-db my.json --tune-device 'TPU v6 lite' ...             # your own
```

The entry must match the kernel, its tensor types and its problem defines exactly.
Use `--tune-kernel NAME` when a graph renames the kernel. Tiles of a v5e run up to 14%
slower on a v6e than the v6e's own ([measurements](../engine/README.md#tuning-tunetpu_v6ejson-and-the-v5e-choices-on-the-v6e)).

Do not raise `--vmem-limit-bytes` further than a kernel needs. XLA uses the rest of VMEM to
keep arrays between kernels, and a [pipeline of small kernels](../examples/parallel/README.md#what-we-learned)
ran 1.7 times slower when every kernel reserved 64 MiB instead of 16.

## Measuring

`tuda_tune.py`, installed as `tuda-tune`, works in three steps. Only `run` needs a TPU.

| Step | What it does |
| --- | --- |
| `build` | compiles every valid combination |
| `run` | times them, checks that all give the same result, resumes after a crash, and repeats the best ones in alternating finals (`--finals`) |
| `pick` | writes the winner to the database |

`auto_tune.py` does this for all kernels of a spec, such as those in
`compiler/tuda-tune/specs/`. `--workload` weights several live lengths of one shape.

Without a TPU, `estimate --device v5e --db DB` picks by a cost model. On kernels like
those it was fitted on it was 0 to 8% slower than the best configuration of a v5e,
where the defaults in the sources are 7 to 59% slower
([details](../compiler/tuda-evolve/README.md#calibrating-the-estimate)).

[`tuda-evolve`](../compiler/tuda-evolve/README.md) goes further and tries changed versions
of the kernel source, checked on the CPU first and then judged on a TPU.

## Tuning and cache compatibility

`--autotune db` reads an existing DB. `--autotune miss` searches on the
attached device when needed and persists winners. Use a writable, per-device
DB, not the shipped presets. Fixed fused epilogues and shared-grid companions
reuse their resolved configuration. See [engine configuration](../engine/README.md#online-tuning).
Rebuild older bundles after upgrading. JIT keys now track transitive includes
and toolchain changes; generated `--write-config` manifests can contain local
paths.
