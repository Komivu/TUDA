# Compatibility

TUDA is an alpha. The C++ API, the flags and the file formats can change between
versions. Recompile kernels when you update.

## Tested versions

| Component | Version | Note |
| --- | --- | --- |
| SDK host | Linux x86-64, glibc ≥ 2.39 (Ubuntu 24.04) | On other systems, compile elsewhere and copy the `.mlir` file, or [build from source](building.md) |
| libtpu | 0.0.55 | With 0.0.54 and older, compile with `tuda-cc --i1-as-i32`: they compute some loop flags wrongly |
| TorchTPU | 0.3.0 with torch 2.15.0 | `backend="stablehlo"` uses a private TorchTPU interface and may break with any other version |
| JAX, for `backend="jax"` | 0.12.2 | Not needed by the C++ runtime |
| LLVM / ClangIR | `5bef2bfb` | Included in the SDK |
| OpenXLA Mosaic | `f762b649` | Kernels are serialized as Mosaic version 15 |

## Tested hardware

| | TPU v5e, one chip | TPU v6e, one chip | Several chips |
| --- | --- | --- | --- |
| [Parallel strategies](../examples/parallel/README.md) | passed, one chip doing the work of eight | not tested | queued |
| Kernels against Pallas, level 2 | [176 of 182 byte-identical](../test/tpu/README.md#compiler-and-torchtpu-review-2026-12-30-utc) | [173 of 182](../test/tpu/README.md#tpu-v6e-2026-12-31-utc) | not tested |
| Random kernels, level 0 against 2 | 520 of 520 equal | 520 of 520 equal | not tested |
| PyTorch: eager, `torch.compile`, gradients | passed | passed | not tested |
| C++ runtime | passed | passed (`hello_tpu`) | one device only |

Of the kernels that are not byte-identical to Pallas, `log2` (both chips) and
`logistic` (v6e) differ by at most 5e-7. For the rest, Pallas itself failed in this
setup, so there was nothing to compare with.

## Known limits

- **Several chips.** Single-chip kernels work with JAX and TorchTPU collectives in principle,
  see the [parallel strategies](../examples/parallel/README.md). Kernels that send data to other
  chips themselves have been compiled, never run. The C++ runtime drives one device.
- **Chip-specific tiles.** Tiles tuned for a v5e work on a v6e but can be slower than
  the stock operator there. Use `--tune-db v6e`, or [tune](tuning.md).
- **v6e matrix unit.** Kernels that push 128×128 matrices by hand
  (`tuda::intrin` FIFO operations) must use 256×256 on a v6e.
- **Not available on either chip:** conversion to and from 4-bit floats, and shared
  VMEM scratch buffers.
- **Scratch buffers.** libtpu drops some stores that only a later loop iteration reads.
  TUDA works around it and warns when it cannot, see
  [scratch buffers in loops](conventions.md#scratch-buffers-in-loops).
- [What C++ a kernel can use](cpp-subset.md).
