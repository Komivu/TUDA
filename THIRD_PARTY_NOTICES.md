# Third-party notices

TUDA is licensed under the [Apache License 2.0](LICENSE). Copyright 2026 The TUDA
Authors. It contains the following work by others, all under the same license.

## Included unchanged

- [`pjrt_c_api.h`](third_party/pjrt/xla/pjrt/c/pjrt_c_api.h) from
  [OpenXLA](https://github.com/openxla/xla) at commit `f762b64`. Copyright 2022
  The OpenXLA Authors.

## Rewritten for TUDA

These files follow an original closely and were changed: ported from Python to
TUDA C++, or reduced to the part that TUDA needs. JAX paths are from
[jax-ml/jax](https://github.com/jax-ml/jax) at `e3ce09b`, the XLA path is from
openxla/xla at `f762b64`.

| File here | Original | Copyright |
| --- | --- | --- |
| `examples/jax_ops/all_gather_kernel.cpp` | `jax/experimental/pallas/ops/tpu/all_gather.py` | 2023 The JAX Authors |
| `examples/jax_ops/double_kernel.cpp` | `jax/experimental/pallas/ops/tpu/example_kernel.py` | 2023 The JAX Authors |
| `examples/jax_ops/gmm_kernel.cpp` | `jax/experimental/pallas/ops/tpu/megablox/gmm.py` | 2024 The JAX Authors |
| `examples/jax_ops/tgmm_kernel.cpp` | `jax/experimental/pallas/ops/tpu/megablox/gmm.py` | 2024 The JAX Authors |
| `examples/jax_ops/matmul.h` | `jax/experimental/pallas/ops/tpu/matmul.py` | 2023 The JAX Authors |
| `examples/jax_ops/paged_attention_kernel.cpp` | `jax/experimental/pallas/ops/tpu/paged_attention/paged_attention_kernel.py` | 2024 The JAX Authors |
| `examples/jax_ops/ragged_paged_attention_kernel.cpp` | `jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py` | 2025 The JAX Authors |
| `examples/jax_ops/philox_kernel.cpp` | `jax/experimental/pallas/ops/tpu/random/philox.py` | 2024 The JAX Authors |
| `examples/jax_ops/threefry_kernel.cpp` | `jax/experimental/pallas/ops/tpu/random/threefry.py` | 2024 The JAX Authors |
| `examples/jax_ops/splash_kernel.cpp` | `jax/experimental/pallas/ops/tpu/splash_attention/splash_attention_kernel.py` | 2023 The JAX Authors |
| `examples/flash_attention/flash_attention.h` | `jax/experimental/pallas/ops/tpu/flash_attention.py` | 2023 The JAX Authors |
| `examples/flash_attention/flash_attention_bwd_kernel.cpp` | `jax/experimental/pallas/ops/tpu/flash_attention.py` | 2023 The JAX Authors |
| `runtime/src/pack/backend_config.cpp` | `jax/_src/tpu_custom_call.py` | 2023 The JAX Authors |
| `third_party/mosaic/shim/xla/layout.h` | `xla/layout.h` | 2018 The OpenXLA Authors |

The other files in `examples/flash_attention` use the shared kernel in
`flash_attention.h`. The packed-sequence position grids in `engine/h3/h3_ref.py`
follow `minimax_h3/packed_sequence.py` from
[SGLang](https://github.com/sgl-project/sglang) (Apache-2.0).

## Written after

`engine/block/reference.py` and `engine/model/reference_model.py` reproduce the math
of the Wan transformer in [MaxDiffusion](https://github.com/AI-Hypercomputer/maxdiffusion)
(Apache-2.0). `engine/zimage/zimage_ref.py` computes what the Z-Image pipeline of
[Diffusers](https://github.com/huggingface/diffusers) (Apache-2.0) computes.

## Not included

LLVM, ClangIR, the Mosaic dialect and Abseil are downloaded at build time under
their own licenses. An installed SDK that bundles their binaries has to carry
those licenses too. TUDA ships neither libtpu nor model weights, and the weights
have licenses of their own. The one for [MiniMax H3](engine/h3/README.md) is
restrictive.
