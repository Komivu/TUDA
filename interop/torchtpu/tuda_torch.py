"""Call compiled TUDA kernels from JAX and, through TorchTPU, from PyTorch.

  import tuda_torch
  attention = tuda_torch.torch_op("flash_attention_dit.stablehlo.mlir")
  out = attention(q, k, v)  # tensors on device="tpu"

A module written by tuda-cc or tuda-pack holds one `tpu_custom_call`. This
module either emits the call through TorchTPU's public `jax_op` or sends the
original module to its private MLIR registry (backend="stablehlo"). Neither
TUDA's runtime nor a compiler is needed here.

Kernels have fixed shapes and dtypes. Pass gradients to register_backward to
train through one; TUDA does not derive them.
"""
import base64
import dataclasses
import hashlib
import inspect
import json
import os
import re

_DTYPES = {"f32": "float32", "bf16": "bfloat16", "f16": "float16", "i1": "bool", "i8": "int8", "ui8": "uint8",
           "i16": "int16", "ui16": "uint16", "i32": "int32", "ui32": "uint32",
           "f8E4M3FN": "float8_e4m3fn", "f8E5M2": "float8_e5m2"}
_TENSOR = re.compile(r"tensor<((?:\d+x)*)(\w+)>")
_CALL = "stablehlo.custom_call @tpu_custom_call("


@dataclasses.dataclass(frozen=True)
class Kernel:
  name: str
  operands: tuple  # ((shape, dtype name), ...)
  results: tuple
  backend_config: str = dataclasses.field(repr=False)
  stablehlo: str = dataclasses.field(default="", repr=False)

  def versioned_name(self, base=None, *, backend="jax"):
    """An operator name that changes with the compiled module and the adapter.

    PyTorch's on-disk graph cache goes by the operator name. A process that
    registers another kernel under a name used before can get the old one from
    torch.compile, without an error.
    """
    prefix = base or f"tuda::{self.name}"
    module = self.stablehlo or repr((self.operands, self.results, self.backend_config))
    digest = hashlib.sha256(module.encode()).hexdigest()
    return f"{prefix}__{backend}_{digest[:32]}"


def _unescape(text):
  # MLIR string literals: \" \\ \n \t and two hex digits.
  simple = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
  return re.sub(r'\\(["\\nt]|[0-9A-Fa-f]{2})',
                lambda m: simple.get(m[1]) or chr(int(m[1], 16)), text)


def _types(text):
  out = []
  for tensor in text.split(", ") if text else ():
    match = _TENSOR.fullmatch(tensor)
    if not match:
      raise ValueError(f"expected a static tensor type, got {tensor!r}")
    dims, elem = match.groups()
    if elem not in _DTYPES:
      raise ValueError(f"unsupported element type {elem}")
    out.append((tuple(int(d) for d in dims.split("x")[:-1]), _DTYPES[elem]))
  return tuple(out)


def _layouts(types):
  def layout(rank):
    order = str(list(reversed(range(rank)))) if rank > 1 else "0" if rank else ""
    return f"dense<{order}> : tensor<{rank}xindex>"
  return "[" + ", ".join(layout(len(shape)) for shape, _ in types) + "]"


def load(source):
  """Reads the single-call wrapper emitted by tuda-cc/tuda-pack, not arbitrary MLIR.

  Both backends require the identity argument/result mapping: the JAX path
  rebuilds the call, whereas the direct path uses the original module.
  """
  text = os.fsdecode(source)
  if "\n" not in text:
    with open(text, encoding="utf-8") as f:
      text = f.read()
  if text.count(_CALL) != 1:
    raise ValueError(f"expected one tpu_custom_call, found {text.count(_CALL)}")
  lines = [s.strip() for s in text.splitlines() if s.strip()]
  if (len(lines) != 6 or _CALL not in lines[2] or lines[4:] != ["}", "}"] or
      not re.fullmatch(r'module @(?:[\w.$]+|"(?:[^"\\]|\\.)*") attributes '
                       r'\{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32\} \{', lines[0])):
    raise ValueError("expected a single-kernel tuda-pack module with no other operations")
  call, sep, signature = lines[2].rpartition("} : (")
  inputs, arrow, result = signature.partition(") -> ")
  if not sep or not arrow or not result:
    raise ValueError("malformed tpu_custom_call signature")
  outputs = result[1:-1] if result.startswith("(") and result.endswith(")") else result
  operands, results = _types(inputs), _types(outputs)
  if not results:
    raise ValueError("expected at least one result")
  args = [f"%arg{i}" for i in range(len(operands))]
  params = ", ".join(f"{a}: {t}" for a, t in zip(args, inputs.split(", ")))
  count = len(results)
  lhs = "%0" if count == 1 else f"%0:{count}"
  ret = "%0" if count == 1 else ", ".join(f"%0#{i}" for i in range(count))
  prefix = f"{lhs} = {_CALL}{', '.join(args)}) {{api_version = 1 : i32, backend_config = "
  if (not call.startswith(prefix) or lines[1] != f"func.func public @main({params}) -> {result} {{" or
      lines[3] != f"return {ret} : {outputs}"):
    raise ValueError("expected tuda-pack API version 1, matching types and original argument/result order")
  # The backend config may contain megabytes of base64. Split it off before
  # matching small attributes; never search inside it for attribute names.
  config, sep, attrs = call[len(prefix):].partition(', kernel_name = ')
  if not sep:
    raise ValueError("custom call without kernel_name")
  if config.endswith(", has_side_effect = true"):
    raise ValueError("side-effecting kernels cannot be registered as pure operators")
  if not config.startswith('"') or not config.endswith('"'):
    raise ValueError("malformed backend_config")
  name = re.match(r'"((?:[^"\\]|\\.)+)", (?:mhlo.frontend_attributes = '
                  r'\{kernel_metadata = "(?:[^"\\]|\\.)*"\}, )?', attrs)
  if not name:
    raise ValueError("expected a tuda-pack kernel identifier")
  layouts = attrs[name.end():]
  if "output_operand_alias" in layouts:
    raise ValueError(f"{name[1]} writes into an operand; aliasing kernels are not supported here")
  if layouts != f"operand_layouts = {_layouts(operands)}, result_layouts = {_layouts(results)}":
    raise ValueError(f"{name[1]} needs explicit row-major layouts and no extra attributes")
  backend_config = _unescape(config[1:-1])
  parsed = json.loads(backend_config)
  options = parsed.get("custom_call_config") if isinstance(parsed, dict) else None
  if not isinstance(options, dict) or not isinstance(options.get("body"), str) or not options["body"]:
    raise ValueError("missing Mosaic body in custom_call_config")
  base64.b64decode(options["body"], validate=True)
  if options.get("has_communication") or "collective_id" in options:
    raise ValueError("collective kernels require coordinated execution, not a single-device operator")
  return Kernel(_unescape(name[1]), operands, results, backend_config, text)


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


def _stablehlo_op(kernel, name):
  """Opt-in adapter for TorchTPU's private MLIR registry (no JAX export)."""
  import torch

  try:
    from torch_tpu._internal.pallas import tpu_torch_pallas as registry
    register = registry.register_custom_kernel
    invoke = registry.call_custom_kernel
  except (ImportError, AttributeError) as exc:
    raise RuntimeError("TorchTPU MLIR registry unavailable; install JAX and use backend='jax'") from exc

  key = hashlib.sha256(kernel.stablehlo.encode()).hexdigest()
  register(name, key, serialized_mlir_module=kernel.stablehlo)
  outputs = [(shape, getattr(torch, dtype)) for shape, dtype in kernel.results]
  inputs = [(shape, getattr(torch, dtype)) for shape, dtype in kernel.operands]
  schema = ", ".join(f"Tensor x{i}" for i in range(len(inputs)))
  returns = "Tensor" if len(outputs) == 1 else "(" + ", ".join(["Tensor"] * len(outputs)) + ")"

  def validate(args):
    device = args[0].device
    for i, (arg, (shape, dtype)) in enumerate(zip(args, inputs)):
      if arg.device != device:
        raise ValueError(f"{name} needs all inputs on the same device")
      if tuple(arg.shape) != shape or arg.dtype != dtype:
        raise TypeError(f"{name} operand {i} is {arg.dtype}{list(arg.shape)}, "
                        f"the kernel was compiled for {dtype}{list(shape)}")

  def placeholders(device):
    return [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in outputs]

  # The registry only reads shapes, strides and dtypes. Do not create a
  # second set of full-size TPU tensors for the output descriptors per call.
  descriptors = placeholders("meta")

  def unpack(xs):
    return xs[0] if len(outputs) == 1 else tuple(xs)

  @torch.library.custom_op(name, mutates_args=(), schema=f"({schema}) -> {returns}")
  def op(*args):
    if args[0].device.type != "tpu":
      raise ValueError(f"{name} requires TPU tensors, got {args[0].device}")
    validate(args)
    return unpack(invoke(name, key, inputs=list(args), output_shapes=descriptors))

  @op.register_fake
  def fake(*args):
    validate(args)
    return unpack(placeholders(args[0].device))

  return op


def torch_op(kernel, name=None, *, backend="jax"):
  """Registers a fixed-shape kernel as a PyTorch operator.

  'jax' (default) uses the public jax_op API. 'stablehlo' uses TorchTPU's
  private MLIR registry and does not require JAX. Without a name, the
  operator gets Kernel.versioned_name(). A name of your own must change with
  the kernel, also between processes that share a graph cache.
  """
  import torch

  if not isinstance(kernel, Kernel):
    kernel = load(kernel)
  elif backend == "stablehlo" and (not kernel.stablehlo or load(kernel.stablehlo) != kernel):
    raise ValueError("direct registration requires an unmodified tuda-pack module")
  if not kernel.operands:
    raise ValueError("a PyTorch operator needs at least one input tensor for device dispatch")
  name = name or kernel.versioned_name(backend=backend)
  if not re.fullmatch(r"[A-Za-z_]\w*::[A-Za-z_]\w*", name):
    raise ValueError("expected a PyTorch operator name of the form namespace::operator")
  namespace, symbol = name.split("::")
  if hasattr(getattr(torch.ops, namespace), symbol):
    raise ValueError(f"{name} already exists; choose a distinct operator name")
  if backend == "stablehlo":
    return _stablehlo_op(kernel, name)
  if backend != "jax":
    raise ValueError("backend must be 'jax' or 'stablehlo'")
  return torch.tpu.pallas.jax_op(name, jax_fn(kernel))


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
