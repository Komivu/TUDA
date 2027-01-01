# Releasing

CI builds and publishes releases. Pushing a tag is the only step that publishes.

## Steps

1. Set the version in `CMakeLists.txt`: `project(TUDA VERSION ...)`, and the suffix, such
   as `-alpha.1`, in `TUDA_VERSION_STRING`. Rename the top section of
   [CHANGELOG.md](../CHANGELOG.md) to the same version. `scripts/release_notes.sh v0.2.0-alpha.1`
   prints what will be published, or says what does not match.
2. Merge to `main`, then run **Actions → CI → Run workflow** there. It builds the whole SDK
   without publishing it. The archive is the artifact `tuda-sdk` of the run.
3. Try that archive on a TPU VM, see [below](#checks-on-a-tpu).
4. Push the tag: `git tag v0.2.0-alpha.1 && git push origin v0.2.0-alpha.1`.

A tag with a suffix becomes a prerelease on GitHub. The release has the SDK archive, its
SHA-256 and the notes from the changelog.

## What CI does

[sdk.yml](../.github/workflows/sdk.yml) has three jobs, and nothing is published unless all pass:

| Job | Work |
| --- | --- |
| `toolchain` | builds the pinned LLVM with ClangIR, about 3.5 hours, and caches it |
| `build` | builds the compiler, runs all tests that need no TPU, checks kernels with the TorchTPU wheel, and packs the SDK |
| `install` | unpacks the SDK in a clean Ubuntu 24.04 container, compiles two examples and runs one against a mock TPU |

GitHub drops caches after a week without use and shares only those of `main` with tags.
Step 2 therefore also saves the tag from building LLVM again. Every push runs the host
tests only ([ci.yml](../.github/workflows/ci.yml)).

To do the same by hand after a [full build](building.md) with
`-DTUDA_INSTALL_CLANG_TOOLCHAIN=ON -DTUDA_INSTALL_ENGINE=OFF`:

```sh
scripts/package_sdk.sh build deps dist
tar -xf dist/tuda-sdk-*.tar.xz -C /tmp
scripts/check_sdk.sh /tmp/tuda-sdk-*/ build/runtime/libtuda_mock_pjrt_plugin.so
```

## Checks on a TPU

CI has no TPU. Before a tag, on each chip named in [compatibility](compatibility.md):

- `scripts/check_sdk.sh SDK_DIR /path/to/libtpu.so` with the archive from step 2.
- [The TorchTPU validation](../interop/torchtpu/README.md#reproduce) with both adapters.
- After a change to the compiler, the [Pallas comparison](../test/tpu/README.md#pallas-comparisons)
  and [optimizer fuzzing](../test/fuzz/README.md#the-optimizer). Use fresh output directories, and
  record numerical and byte equality separately.
- After a change to an example engine, the [smoke tests](../test/tpu/README.md#single-chip-smoke-tests).
- Measure again before quoting a number. Compare like with like.

Transfers between chips have only been lowered, never run. Call them experimental until a
coordinated run on several chips has exercised them.

## Test environments

For all host tests, use Python with NumPy and CPU JAX 0.12.1, and check that
`engine.h3.routing_cpu` is registered. The full build needs
[the pinned JAX revision](../test/difftest/requirements.txt) in `TUDA_DIFFTEST_PYTHON`, without
libtpu in the same environment: the Pallas convolutions check the installed packages.
Use a second environment for TPU execution.

## A prebuilt LLVM

`scripts/fetch_prebuilt_llvm.sh` accepts one archive, pinned by its SHA-256:
`tuda-llvm-5bef2bfb-clangir-mlir-x86_64-linux.tar.xz` (about 300 MB). It is not public. With a
copy of it, replace the two dependency commands of the [build](building.md#full-compiler-linux-x86-64):

```sh
SKIP_LLVM=1 scripts/fetch_deps.sh deps
scripts/fetch_prebuilt_llvm.sh "<URL or local .tar.xz>" deps
```

## Licenses

`package_sdk.sh` puts the licenses of LLVM, Clang, MLIR, OpenXLA and Abseil, and
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), into the archive. Neither the sources nor the
SDK contain libtpu or model weights.
