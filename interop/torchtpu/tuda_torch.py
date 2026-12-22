"""Call compiled TUDA kernels from JAX and, through TorchTPU, from PyTorch.

  import tuda_torch
  attention = tuda_torch.torch_op("flash_attention_dit.stablehlo.mlir")
  out = attention(q, k, v)  # tensors on device="tpu"

A module written by tuda-cc or tuda-pack holds one `tpu_custom_call`. This
module emits the same call from a JAX function, which
`torch.tpu.pallas.jax_op` registers as a PyTorch operator. The kernel body is
passed through unchanged; neither TUDA's runtime nor a compiler is needed here.

Kernels have fixed shapes and dtypes. Pass gradients to register_backward to
train through one; TUDA does not derive them.
"""
import dataclasses
import inspect
import json
import os
import re

_DTYPES = {"f32": "float32", "bf16": "bfloat16", "f16": "float16", "i1": "bool", "i8": "int8", "ui8": "uint8",
           "i16": "int16", "ui16": "uint16", "i32": "int32", "ui32": "uint32"}
_TENSOR = re.compile(r"tensor<((?:\d+x)*)(\w+)>")
_CALL = "stablehlo.custom_call @tpu_custom_call("


@dataclasses.dataclass(frozen=True)
class Kernel:
  name: str
  operands: tuple  # ((shape, dtype name), ...)
  results: tuple
  backend_config: str  # JSON with the serialized Mosaic body


def _unescape(text):
  # MLIR string literals: \" \\ \n \t and two hex digits.
  simple = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
  return re.sub(r'\\(["\\nt]|[0-9A-Fa-f]{2})',
                lambda m: simple.get(m[1]) or chr(int(m[1], 16)), text)


def _types(text):
  out = []
  for dims, elem in _TENSOR.findall(text):
    if elem not in _DTYPES:
      raise ValueError(f"unsupported element type {elem}")
    out.append((tuple(int(d) for d in dims.split("x")[:-1]), _DTYPES[elem]))
  return tuple(out)


def load(source):
  """Reads a single-kernel StableHLO module, given as text or as a path."""
  text = os.fspath(source)
  if "stablehlo" not in text or "\n" not in text:
    with open(text) as f:
      text = f.read()
  if text.count(_CALL) != 1:
    raise ValueError(f"expected one tpu_custom_call, found {text.count(_CALL)}")
  call = text[text.index(_CALL):].split("\n", 1)[0]
  config = re.search(r'backend_config = "((?:[^"\\]|\\.)*)"', call)
  name = re.search(r'kernel_name = "([^"]+)"', call)
  if not config or not name:
    raise ValueError("custom call without backend_config or kernel_name")
  # Attributes hold tensor types too, so take the signature from the end.
  signature, result = call[config.end():].rsplit("} : (", 1)[1].split(") -> ", 1)
  if "output_operand_alias" in call and not re.search(r"output_operand_aliases = \[\s*\]", call):
    raise ValueError(f"{name[1]} writes into an operand; aliasing kernels are not supported here")
  for layout in re.findall(r"dense<(\[[\d, ]*\])>", call):
    order = json.loads(layout)
    if order != sorted(order, reverse=True):
      raise ValueError(f"{name[1]} needs a layout that is not row-major")
  backend_config = _unescape(config[1])
  json.loads(backend_config)
  return Kernel(name[1], _types(signature), _types(result), backend_config)


def jax_fn(kernel):
  """A JAX function that runs the kernel. It lowers for TPU only."""
  import jax
  import jax.numpy as jnp

  if not isinstance(kernel, Kernel):
    kernel = load(kernel)
  specs = [jax.ShapeDtypeStruct(shape, jnp.dtype(dtype)) for shape, dtype in kernel.results]
  single = len(specs) == 1

  def call(*args):
    if len(args) != len(kernel.operands):
      raise TypeError(f"{kernel.name} takes {len(kernel.operands)} operands, got {len(args)}")
    for i, (arg, (shape, dtype)) in enumerate(zip(args, kernel.operands)):
      if tuple(arg.shape) != shape or arg.dtype != jnp.dtype(dtype):
        raise TypeError(f"{kernel.name} operand {i} is {arg.dtype}{list(arg.shape)}, "
                        f"the kernel was compiled for {dtype}{list(shape)}")
    return jax.ffi.ffi_call("tpu_custom_call", specs[0] if single else tuple(specs),
                            custom_call_api_version=1,
                            legacy_backend_config=kernel.backend_config)(*args)

  # jax_op derives the PyTorch schema from an annotated signature.
  call.__name__ = call.__qualname__ = kernel.name
  call.__signature__ = inspect.Signature(
      [inspect.Parameter(f"x{i}", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=jax.Array)
       for i in range(len(kernel.operands))],
      return_annotation=jax.Array if single else tuple[(jax.Array,) * len(specs)])
  call.__annotations__ = {**{f"x{i}": jax.Array for i in range(len(kernel.operands))},
                          "return": call.__signature__.return_annotation}
  return call


def torch_op(kernel, name=None):
  """Registers the kernel as a PyTorch operator `tuda::<kernel name>`.

  Kernels of one name but different shapes need different operator names.
  """
  import torch

  if not isinstance(kernel, Kernel):
    kernel = load(kernel)
  return torch.tpu.pallas.jax_op(name or f"tuda::{kernel.name}", jax_fn(kernel))


def register_backward(op, backward):
  """Makes `op` differentiable. backward(inputs, outputs, grads) returns one
  gradient, or None, per input. It may call other TUDA operators."""
  def setup(ctx, inputs, output):
    outputs = output if isinstance(output, tuple) else (output,)
    ctx.num_inputs = len(inputs)
    ctx.save_for_backward(*inputs, *outputs)

  def run(ctx, *grads):
    saved = ctx.saved_tensors
    return backward(saved[:ctx.num_inputs], saved[ctx.num_inputs:], grads)

  op.register_autograd(run, setup_context=setup)
  return op
