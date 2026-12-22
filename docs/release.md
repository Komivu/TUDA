# Release verification

Run from the repository root. Use a clean output directory for each build;
do not ship local caches, temporary compiler paths, PJRT executables or weights.

## Host and SDK

```sh
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build-host
ctest --test-dir build-host --output-on-failure --no-tests=error
cmake --install build-host --prefix "$PWD/build-host/sdk"
```

Use Python with NumPy and CPU JAX/JAXLIB 0.12.1 for the full host checks.
Check that `engine.h3.routing_cpu` is registered. It executes the production
routing subgraph on CPU with clean, NaN and large finite padding. It does not
execute the outer custom calls. The installed consumer test checks a separate
CMake build against mock PJRT. A host-only SDK **cannot compile device code**.

## Compiler without a TPU

Use [the pinned toolchain](../README.md#build--install) in a separate `build`
directory. Configure `TUDA_DIFFTEST_PYTHON` with [the pinned JAX revision](../test/difftest/requirements.txt),
not the JAX wheel used for the small CPU tests. Keep libtpu out of this
interpreter, even on a TPU VM (the Pallas convolution version gate checks
installed packages). Use a second environment for TPU execution. Require the optional suites:

```sh
ctest --test-dir build -N > build/tests.txt
grep -F 'tpu-opt.lit' build/tests.txt
grep -F 'difftest.pallas.vector_add' build/tests.txt
ctest --test-dir build --output-on-failure --no-tests=error -j 2
```

### Prebuilt LLVM

`scripts/fetch_prebuilt_llvm.sh` accepts one archive, pinned by its SHA-256:
`tuda-llvm-5bef2bfb-clangir-mlir-x86_64-linux.tar.xz` (about 300 MB). It is not
published yet. With a copy of it, replace the two dependency commands in the README:

```sh
SKIP_LLVM=1 scripts/fetch_deps.sh deps
scripts/fetch_prebuilt_llvm.sh "<URL or local .tar.xz>" deps
```

Add LLVM's license to the archive before publishing it.

### The manual CI job

The manual **CI → Run workflow** job builds LLVM from source unless the
repository variable `TUDA_LLVM_ARCHIVE_URL` names that archive. Use a public URL
only: the log shows the variable, so never a presigned one. The job runs the compiler and CPU suites, not hardware tests.
Review the DMA lowering fixtures, especially `remote_split`, `remote_scoped`
and `zip_add`. Record toolchain pins and test counts with the release.

## Hardware

- On a TPU VM use [test/tpu](../test/tpu/README.md) with fresh output paths.
  Record per-kernel exclusions, numerical equality and byte equality separately.
- Rebuild the H3 bundle. Compare routed execution for aligned and partial
  buckets against the same routing policy. Check finite live rows, frozen
  conditioning rows, and error vs dense. Remeasure v5e/v6e latency separately.
- Compare a cold online tuning miss with a warm DB hit. Confirm actual grid,
  packing and device in the generated configuration, then measure application
  latency separately from the tuning run.
- Report split remote waits as experimental until a coordinated multi-chip
  harness has exercised both semaphore completions. The single-device
  standalone runtime is not such a harness.

The [2026-12-22 single-chip run](../test/tpu/README.md#release-check-2026-12-22)
records the validated scope and remaining differences.

## Distribution

Include [LICENSE](../LICENSE) and [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)
and retain upstream notices. If bundling Clang,
LLVM or other third-party binaries, include the corresponding license and
attribution files from those exact builds. The source distribution does not
contain libtpu, a Google TPU driver, or model checkpoints.
