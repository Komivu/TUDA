# TUDA kernels in PyTorch on TPU

`tuda_torch.py` registers a compiled TUDA kernel as a PyTorch operator through
TorchTPU's public `torch.tpu.pallas.jax_op`. TorchTPU is not modified, and the
kernel body is passed through unchanged. TorchTPU 0.3.0 warns that `jax_op` is
experimental, so expect changes.

```python
import torch, torch_tpu, tuda_torch

attention = tuda_torch.torch_op("flash_attention_dit.stablehlo.mlir")  # from tuda-cc
out = attention(q, k, v)                                               # device="tpu"
```

The operator works in eager mode, inside `nn.Module` and under
`torch.compile(backend="tpu")`. Each kernel has one fixed shape. Give kernels
that share a name different operator names: `torch_op(path, "tuda::gemm_up")`.

## Gradients

TUDA does not derive gradients. `register_backward(op, backward)` attaches a
handwritten backward pass, which can call other TUDA operators. The causal
attention kernels in `examples/flash_attention/flash_attention_bwd_kernel.cpp`
were tested this way.

## Setup

Install `torch` in a version that the `torch_tpu` wheel was built for.
`torch_tpu 0.3.0` goes up to 2.15, but pip pairs it with 2.16, which fails on
import with an undefined symbol. JAX is needed as well:

```sh
pip install "torch==2.15.*" torch_tpu jax --extra-index-url https://download.pytorch.org/whl/cpu
```

## Results

TPU v5e-1, 2026-12-22, torch 2.15.0, torch_tpu 0.3.0, jax 0.12.2, libtpu 0.0.55.
Median of 9 interleaved rounds of dependent calls (40 for attention, 20 for the
feed-forward).

Attention, bf16, 24 heads, 4096 tokens, head size 128, eager:

| Implementation | Time | Relative L2 error against float64 |
| --- | ---: | ---: |
| **TUDA** (2048 x 1024) | **1.256 ms** | 0.0029 |
| `scaled_dot_product_attention` | 1.332 ms | 0.0023 |
| Tokamax 0.0.12 splash, best of four block sizes (1024 x 2048) | 1.364 ms | 0.0040 |

This table was measured with jax 0.12.1, since Tokamax did not import with
0.12.2. Its kernel was called without the transposes of its public API, but it
takes the softmax scale as a separate multiply. A fifth block size ran out of
memory.

Feed-forward `nn.Module` (LayerNorm, 3072 -> 12288, GELU, 12288 -> 3072, 4096
tokens):

| Linear layers | eager | `torch.compile` | Relative L2 error of the update |
| --- | ---: | ---: | ---: |
| **TUDA W8A8 ConvRot** | **2.52 ms** | **2.47 ms** | 0.018 |
| `nn.Linear`, bf16 | 4.70 ms | 3.82 ms | 0.005 |

Errors are against float32 with random weights, so they say nothing about model
quality. The 3072 -> 12288 kernel matched the NumPy int8 reference exactly on the
64 rows checked.

Backward pass of causal attention (f32, 2 x 2 x 256 queries, 512 keys): the
output and the gradients of q, k and v are bit-identical to `jax.vjp` of the
Pallas operator, and within 0.5% of float64 autograd on the CPU.

Not tested: v6e, several chips, aliasing kernels (rejected by `load`) and a
whole model.

`test_tuda_torch.py PATH/TO/tuda-pack` checks the exported module without a TPU.
