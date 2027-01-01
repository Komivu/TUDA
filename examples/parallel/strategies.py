#!/usr/bin/env python3
"""Common parallel strategies with TUDA kernels on the devices of one TPU host.

  python strategies.py build DIR               # needs tuda-cc, no TPU
  python strategies.py run DIR                 # on a TPU host with 8 chips
  python strategies.py run DIR --emulate       # on one chip, one device after the other
  python strategies.py run --ops xla --cpu 8   # only the logic, on 8 simulated CPUs

Each strategy is ordinary JAX under shard_map: TUDA kernels do the work of one
device, and JAX collectives connect the devices. ring_all_gather also
communicates inside the kernel. Every result is compared with NumPy on the
unsharded data. The same code then runs with Pallas kernels that have the same
blocks, whose output must match byte for byte, and with XLA's own operators.
torch_strategies.py does the same in PyTorch.

--emulate checks everything except the links between chips: vmap gives the
collectives their meaning, and each kernel runs 8 times in a row. Its times are
the work of all devices together.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
N = 8  # devices

BF16, F32 = "bf16", "f32"


def mm_spec(m, k, n):
  return dict(kernel="mm", defines=dict(MM_K=k, MM_GM=m // 512, MM_GN=n // 512),
              operands=[f"bf16[{m},{k}]", f"bf16[{k},{n}]"], results=[f"f32[{m},{n}]"])


def attention_spec(h, q, k, bq, bk, vmem=16):
  return dict(kernel="attention_part", blocks=(bq, bk), vmem=vmem << 20,
              defines=dict(AT_H=h, AT_BQ=bq, AT_BK=bk, AT_GQ=q // bq, AT_GK=k // bk),
              operands=[f"bf16[1,{h},{q},128]"] + [f"bf16[1,{h},{k},128]"] * 2,
              results=[f"f32[1,{h},{q},128]"] * 3)


def gather_spec(n, r, c):
  return dict(kernel="ring_all_gather", defines=dict(AG_N=n, AG_R=r, AG_C=c), collective=True,
              operands=[f"f32[{r},{c}]"], results=[f"f32[{n},{r},{c}]"])


# Large blocks need more VMEM than the default limit of 16 MiB. Raise it only where
# needed: XLA keeps arrays between kernels in what is left. With 64 MiB for all
# kernels, the pipeline below took 6.2 instead of 3.6 ms on a v5e.
SPECS = {
    "mm_1024_1024_4096": mm_spec(1024, 1024, 4096),
    "mm_1024_1024_1024": mm_spec(1024, 1024, 1024),
    "mm_1024_1024_512": mm_spec(1024, 1024, 512),
    "mm_1024_512_1024": mm_spec(1024, 512, 1024),
    "mm_2048_1024_1024": mm_spec(2048, 1024, 1024),
    "attention_8_512_512": attention_spec(8, 512, 512, 512, 512),
    "attention_1_4096_4096": attention_spec(1, 4096, 4096, 2048, 1024, vmem=64),
    "gather_4": gather_spec(4, 128, 1024),
    "gather_8": gather_spec(8, 128, 1024),
}


def build(args):
  args.directory.mkdir(parents=True, exist_ok=True)
  for name, spec in SPECS.items():
    cmd = [args.cc, HERE / "kernels.cpp", "-k", spec["kernel"], "--kernel-opt", str(args.kernel_opt),
           "-o", args.directory / f"{name}.mlir"]
    cmd += [f"-D{k}={v}" for k, v in spec["defines"].items()]
    for flag, types in (("--operand", spec["operands"]), ("--result", spec["results"])):
      for t in types:
        cmd += [flag, t]
    if "vmem" in spec:
      cmd += [f"-DTUDA_MAX_BLOCK_BYTES={spec['vmem']}", "-Xpack", "--vmem-limit-bytes", "-Xpack", str(spec["vmem"])]
    if spec.get("collective"):
      cmd += ["-Xpack", "--collective-id", "-Xpack", "0"]
    subprocess.run(cmd, check=True)
    print(json.dumps(dict(built=name)), flush=True)


# --- The work of one device, by TUDA or by XLA --------------------------------------

def kernel_fn(path, spec):
  """The custom call as a JAX function. tuda_torch.jax_fn does the same for
  kernels that do not communicate."""
  import re
  import jax
  import jax.numpy as jnp
  sys.path[:0] = [str(HERE.parents[1] / "interop" / "torchtpu"), str(HERE)]
  import tuda_torch
  config = re.search(r'backend_config = "((?:[^"\\]|\\.)*)"', path.read_text())[1]
  config = tuda_torch._unescape(config)
  dtypes = {"f32": jnp.float32, "bf16": jnp.bfloat16}
  outs = []
  for t in spec["results"]:
    dt, dims = re.fullmatch(r"(\w+)\[(.*)\]", t).groups()
    outs.append(jax.ShapeDtypeStruct(tuple(map(int, dims.split(","))), dtypes[dt]))

  def call(*xs):
    got = [f"{'bf16' if x.dtype == jnp.bfloat16 else x.dtype.name.replace('float', 'f')}"
           f"[{','.join(map(str, x.shape))}]" for x in xs]
    if got != spec["operands"]:
      raise TypeError(f"{path.name}: got {got}, compiled for {spec['operands']}")
    out = jax.ffi.ffi_call("tpu_custom_call", tuple(outs), custom_call_api_version=1,
                           legacy_backend_config=config)(*xs)
    return out if len(outs) > 1 else out[0]
  return call


class TudaOps:
  def __init__(self, directory, name="tuda"):
    self.name = name
    self.fns = {name: kernel_fn(directory / f"{name}.mlir", spec) for name, spec in SPECS.items()}

  def mm(self, a, b):
    import jax.numpy as jnp
    m, k, n = *a.shape, b.shape[1]
    return self.fns[f"mm_{m}_{k}_{n}"](a.astype(jnp.bfloat16), b.astype(jnp.bfloat16))

  def attention(self, q, k, v):
    return self.fns[f"attention_{q.shape[1]}_{q.shape[2]}_{k.shape[2]}"](q, k, v)

  def all_gather(self, x, axis, n):
    return self.fns[f"gather_{n}"](x)


class PallasOps:
  """The same kernels written in Pallas, with the same blocks."""
  name = "pallas"

  def mm(self, a, b):
    import jax
    from jax.experimental import pallas as pl
    import jax.numpy as jnp
    m, k, n = *a.shape, b.shape[1]

    def body(a, b, c):
      c[...] = jax.lax.dot(a[...], b[...], preferred_element_type=jnp.float32)
    return pl.pallas_call(body, grid=(m // 512, n // 512), out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
                          in_specs=[pl.BlockSpec((512, k), lambda i, j: (i, 0)),
                                    pl.BlockSpec((k, 512), lambda i, j: (0, j))],
                          out_specs=pl.BlockSpec((512, 512), lambda i, j: (i, j)))(
                              a.astype(jnp.bfloat16), b.astype(jnp.bfloat16))

  def attention(self, q, k, v):
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    import jax.numpy as jnp
    heads, rows, keys = q.shape[1], q.shape[2], k.shape[2]
    spec = SPECS[f"attention_{heads}_{rows}_{keys}"]
    bq, bk = spec["blocks"]
    steps = keys // bk

    def body(q, k, v, o, l, m, top, total, acc):
      step = pl.program_id(3)

      @pl.when(step == 0)
      def _():
        top[...] = jnp.full_like(top, -jnp.inf)
        total[...] = jnp.zeros_like(total)
        acc[...] = jnp.zeros_like(acc)
      s = jax.lax.dot_general(q[0, 0], k[0, 0], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
      before = top[...]
      now = jnp.maximum(before, jnp.broadcast_to(s.max(1, keepdims=True), before.shape))
      alpha = jnp.exp(before - now)
      p = jnp.exp(s - now.max(1, keepdims=True))
      top[...] = now
      total[...] = alpha * total[...] + jnp.broadcast_to(p.sum(1, keepdims=True), before.shape)
      acc[...] = acc[...] * alpha + jax.lax.dot(p.astype(jnp.bfloat16), v[0, 0], preferred_element_type=jnp.float32)

      @pl.when(step == steps - 1)
      def _():
        o[0, 0] = acc[...] * pltpu.reciprocal(total[...])
        l[0, 0] = total[...]
        m[0, 0] = top[...]

    by_q = pl.BlockSpec((1, 1, bq, 128), lambda b, h, i, j: (b, h, i, 0))
    by_k = pl.BlockSpec((1, 1, bk, 128), lambda b, h, i, j: (b, h, j, 0))
    grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0, grid=(1, heads, rows // bq, steps), in_specs=[by_q, by_k, by_k],
        out_specs=(by_q,) * 3, scratch_shapes=[pltpu.VMEM((bq, 128), jnp.float32)] * 3)
    return pl.pallas_call(body, grid_spec=grid, out_shape=(jax.ShapeDtypeStruct(q.shape, jnp.float32),) * 3,
                          compiler_params=pltpu.CompilerParams(
                              dimension_semantics=("parallel",) * 3 + ("arbitrary",), vmem_limit_bytes=spec["vmem"]))(q, k, v)

  def all_gather(self, x, axis, n):
    import functools
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental.pallas.ops.tpu import all_gather as ag
    sems = (pltpu.SemaphoreType.DMA,) * 2
    vmem = pl.BlockSpec(memory_space=pltpu.VMEM)
    return pl.pallas_call(functools.partial(ag.ag_kernel, axis_name=axis, mesh=self.mesh),
                          out_shape=jax.ShapeDtypeStruct((n, *x.shape), x.dtype),
                          compiler_params=pltpu.CompilerParams(collective_id=0),
                          grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=0, scratch_shapes=(sems, sems),
                                                                 in_specs=[vmem], out_specs=vmem))(x)


class XlaOps:
  name = "xla"

  def mm(self, a, b):
    import jax.numpy as jnp
    return jnp.matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16), preferred_element_type=jnp.float32)

  def attention(self, q, k, v):
    import jax.numpy as jnp
    s = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32)
    m = s.max(-1, keepdims=True)
    p = jnp.exp(s - m)
    l = p.sum(-1, keepdims=True)
    return jnp.einsum("bhqk,bhkd->bhqd", p.astype(jnp.bfloat16), v, preferred_element_type=jnp.float32) / l, l, m

  def all_gather(self, x, axis, n):
    import jax
    return jax.lax.all_gather(x, axis)


# --- References in NumPy --------------------------------------------------------------

def bf16(x):
  """Round like the operands of mm()."""
  import ml_dtypes
  import numpy as np
  return np.asarray(x, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def np_mm(a, b):
  return bf16(a) @ bf16(b)


# --- Strategies -----------------------------------------------------------------------
# Each returns (function of one device, mesh shape, inputs with their PartitionSpec,
# PartitionSpec of the outputs, function that computes the expected outputs,
# relative tolerance).

def strategies(ops, rng, unit=1024):
  """unit: rows per device. The kernels are compiled for 1024; a smaller one is for
  checking the logic without them."""
  import jax
  import jax.numpy as jnp
  from jax import lax
  from jax.sharding import PartitionSpec as P
  import numpy as np

  def normal(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)

  out = {}

  # Data parallel: every device has all weights and a slice of the batch. The
  # gradients are summed over the devices.
  x, w, t = normal(N * unit, unit), normal(unit, 4 * unit, scale=unit ** -0.5), normal(N * unit, 4 * unit)
  rows = len(x)

  def step_ref():
    r = np_mm(x, w) - t
    return np.mean(r.astype(np.float64) ** 2), np_mm(x.T, r) / rows

  def dp_step(x, t, w):
    r = ops.mm(x, w) - t
    grad = lax.psum(ops.mm(x.T, r), "d") / rows
    return lax.pmean(jnp.mean(r * r), "d"), grad
  out["data_parallel"] = (dp_step, {"d": N}, [(x, P("d")), (t, P("d")), (w, P())], (P(), P()),
                          step_ref, 2e-3)

  # Fully sharded data parallel: the weights are sharded, too. They are gathered
  # for the step, and each device keeps only its part of the summed gradient.
  def fsdp_step(x, t, w_shard):
    w = lax.all_gather(w_shard, "d", tiled=True)
    r = ops.mm(x, w) - t
    grad = lax.psum_scatter(ops.mm(x.T, r), "d", tiled=True) / rows
    return lax.pmean(jnp.mean(r * r), "d"), grad
  out["fsdp"] = (fsdp_step, {"d": N}, [(x, P("d")), (t, P("d")), (w, P("d"))], (P(), P("d")),
                 step_ref, 2e-3)

  # Tensor parallel: an MLP with the first matrix split by columns and the second
  # by rows. Only the end needs communication.
  x1, up = normal(unit, unit), normal(unit, 4 * unit, scale=unit ** -0.5)
  down = normal(4 * unit, unit, scale=(4 * unit) ** -0.5)
  mlp = lambda x: lambda: np_mm(np.maximum(np_mm(x, up), 0), down)

  def tp(x, up, down):
    return lax.psum(ops.mm(jax.nn.relu(ops.mm(x, up)), down), "m")
  out["tensor_parallel"] = (tp, {"m": N}, [(x1, P()), (up, P(None, "m")), (down, P("m"))], P(),
                            mlp(x1), 2e-3)

  # Both at once on a 2 x 4 mesh: two slices of the batch, four of the hidden size.
  x2 = normal(2 * unit, unit)
  out["data_and_tensor_parallel"] = (tp, {"d": 2, "m": 4},
                                     [(x2, P("d")), (up, P(None, "m")), (down, P("m"))], P("d"),
                                     mlp(x2), 2e-3)

  # Pipeline parallel: device i holds layer i. Eight micro-batches pass through the
  # devices, each step hands the activations to the next one.
  micro, layers = normal(N, unit, unit), normal(N, unit, unit, scale=unit ** -0.5)

  def pipeline_ref():
    y = micro
    for layer in layers:
      y = np.stack([b + np.tanh(np_mm(b, layer)) for b in y])
    return y

  def pipeline(micro, layer):
    layer, stage = layer[0], lax.axis_index("s")
    state, done = jnp.zeros_like(micro[0]), []
    for step in range(2 * N - 1):
      if step < N:
        state = jnp.where(stage == 0, micro[step], state)
      state = state + jnp.tanh(ops.mm(state, layer))
      if step >= N - 1:
        done.append(state)
      # Stage 0 takes the next micro-batch instead of what the last stage sends.
      state = lax.ppermute(state, "s", [(i, (i + 1) % N) for i in range(N)])
    return lax.psum(jnp.where(stage == N - 1, jnp.stack(done), 0), "s")
  out["pipeline_parallel"] = (pipeline, {"s": N}, [(micro, P()), (layers, P("s"))], P(), pipeline_ref, 5e-3)

  # Expert parallel: device i holds expert i. Tokens travel to the expert that the
  # router picked and back. Each device reserves cap places per expert.
  cap = unit // 4
  tokens, router = normal(N * unit, unit), normal(unit, N)
  experts = normal(N, unit, unit, scale=unit ** -0.5)
  pick = (tokens @ router).argmax(1)
  worst = max(np.bincount(c, minlength=N).max() for c in pick.reshape(N, -1))
  assert worst <= cap, f"{worst} tokens for one expert, capacity {cap}"

  def moe_ref():
    y = np.empty_like(tokens)
    for e in range(N):
      y[pick == e] = np_mm(tokens[pick == e], experts[e])
    return y

  def moe(x, router, expert):
    # A TPU multiplies f32 matrices with less than f32 precision unless told not to.
    pick = jnp.matmul(x, router, precision="highest").argmax(1)
    order = jnp.argsort(pick, stable=True)
    counts = jnp.bincount(pick, length=N)
    place = jnp.arange(len(x)) - (jnp.cumsum(counts) - counts)[pick[order]]
    boxes = jnp.zeros((N, cap, x.shape[1]), x.dtype).at[pick[order], place].set(x[order])
    boxes = lax.all_to_all(boxes, "e", 0, 0)
    y = ops.mm(boxes.reshape(N * cap, -1), expert[0]).reshape(N, cap, -1)
    y = lax.all_to_all(y, "e", 0, 0)
    return jnp.zeros((len(x), y.shape[-1]), y.dtype).at[order].set(y[pick[order], place])
  out["expert_parallel"] = (moe, {"e": N}, [(tokens, P("e")), (router, P()), (experts, P("e"))], P("e"),
                            moe_ref, 2e-3)

  # Sequence parallel attention, 8 heads, 4096 tokens, 512 per device.
  size = (1, 8, N * unit // 2, 128)
  q, k, v = bf16(normal(*size, scale=128 ** -0.5)), bf16(normal(*size)), bf16(normal(*size))
  seq = P(None, None, "q")

  def attention_ref():
    s = q @ k.swapaxes(-1, -2)
    prob = np.exp(s - s.max(-1, keepdims=True))
    return prob / prob.sum(-1, keepdims=True) @ v

  # Ring attention: queries stay, keys and values go once around the ring. The
  # partial results merge through their softmax statistics.
  def ring(q, k, v):
    q, k, v = (x.astype(jnp.bfloat16) for x in (q, k, v))
    for step in range(N):
      o, l, m = ops.attention(q, k, v)
      if step == 0:
        out, total, top = o, l, m
      else:
        new = jnp.maximum(top, m)
        a, b = total * jnp.exp(top - new), l * jnp.exp(m - new)
        out, total, top = (out * a + o * b) / (a + b), a + b, new
      if step < N - 1:
        k, v = lax.ppermute((k, v), "q", [(i, (i + 1) % N) for i in range(N)])
    return out
  out["ring_attention"] = (ring, {"q": N}, [(q, seq), (k, seq), (v, seq)], seq, attention_ref, 2e-2)

  # Ulysses: swap the split from tokens to heads, so each device computes whole heads.
  def ulysses(q, k, v):
    to_heads = lambda x: lax.all_to_all(x.astype(jnp.bfloat16), "q", split_axis=1, concat_axis=2, tiled=True)
    o = ops.attention(to_heads(q), to_heads(k), to_heads(v))[0]
    return lax.all_to_all(o, "q", split_axis=2, concat_axis=1, tiled=True)
  out["ulysses_attention"] = (ulysses, {"q": N}, [(q, seq), (k, seq), (v, seq)], seq, attention_ref, 2e-2)

  # The collective itself as a kernel, with remote DMAs between neighbours.
  for n in (4, N):
    shards = normal(n * unit // 8, unit)
    want = lambda shards=shards, n=n: np.broadcast_to(shards.reshape(n, unit // 8, unit), (n, n, unit // 8, unit))
    out[f"ring_all_gather_{n}"] = (lambda x, n=n: ops.all_gather(x, "d", n)[None], {"d": n},
                                   [(shards, P("d"))], P("d"), want, 0.0)
  return out


# --- Runner -----------------------------------------------------------------------------

class OneByOne:
  """Operators for --emulate: under vmap, run the unchanged kernel once per device."""

  def __init__(self, ops):
    import jax
    self.name = ops.name
    self.mm, self.attention = map(jax.custom_batching.sequential_vmap, (ops.mm, ops.attention))


def emulate(fn, shape, inputs, out_specs):
  """fn on all devices of the mesh shape, as a function of the whole arrays."""
  import jax
  from jax.sharding import PartitionSpec as P
  import jax.numpy as jnp
  axes = list(shape)

  def split(x, spec):  # -> [*shape, *local shape]
    for axis in reversed(axes):
      dim = list(spec).index(axis) if axis in spec else None
      if dim is None:
        x = jnp.broadcast_to(x, (shape[axis], *x.shape))
      else:
        # Axes added so far come first; dim counts from the back of them.
        dim += len(axes) - 1 - axes.index(axis)
        x = jnp.stack(jnp.split(x, shape[axis], dim))
    return x

  def join(x, spec):
    for axis in axes:
      dim = list(spec).index(axis) if axis in spec else None
      if dim is None:
        x = x[0]
      else:
        x = jnp.concatenate(list(x), dim + len(axes) - 1 - axes.index(axis))
    return x

  def whole(*xs):
    f = fn
    for axis in reversed(axes):
      f = jax.vmap(f, axis_name=axis)
    out = f(*[split(x, spec) for x, (_, spec) in zip(xs, inputs)])
    return jax.tree.map(join, out, out_specs, is_leaf=lambda x: isinstance(x, P))
  return whole


def place(mesh, inputs):
  import jax
  from jax.sharding import NamedSharding
  return [jax.device_put(x, NamedSharding(mesh, spec)) for x, spec in inputs]


def run(args):
  if args.cpu:
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={args.cpu}"
    os.environ["JAX_PLATFORMS"] = "cpu"
  import jax
  from jax.sharding import Mesh
  import numpy as np

  devices = jax.devices()
  report = lambda **kw: print(json.dumps(kw), flush=True)
  report(device=devices[0].device_kind, count=len(devices), jax=jax.__version__,
         coords=[getattr(d, "coords", None) for d in devices])
  if len(devices) < N and not args.emulate:
    raise SystemExit(f"needs {N} devices, found {len(devices)}")
  kinds = {"tuda": lambda: TudaOps(args.directory), "pallas": PallasOps, "xla": XlaOps}
  if args.level0:
    args.ops.append("tuda_level0")
    kinds["tuda_level0"] = lambda: TudaOps(args.level0, "tuda_level0")
  modes = [kinds[name]() for name in args.ops]
  modes = [OneByOne(ops) for ops in modes] if args.emulate else modes
  plans = {ops.name: strategies(ops, np.random.default_rng(0), 128 if args.cpu else 1024) for ops in modes}
  failed = []
  for name in next(iter(plans.values())):
    if (args.only and name not in args.only) or (args.emulate and name.startswith("ring_all_gather")):
      continue
    calls, times, outputs, want = {}, {}, {}, None
    for ops in modes:
      mode = ops.name
      fn, shape, inputs, out_specs, reference, tolerance = plans[mode][name]
      want = want or jax.tree.leaves(reference())
      try:
        if args.emulate:
          step = jax.jit(emulate(fn, shape, inputs, out_specs))
          xs = jax.device_put([x for x, _ in inputs], devices[0])
        else:
          ops.mesh = Mesh(np.array(devices[:int(np.prod(list(shape.values())))]).reshape(*shape.values()), tuple(shape))
          step = jax.jit(jax.shard_map(fn, mesh=ops.mesh, in_specs=tuple(s for _, s in inputs), out_specs=out_specs))
          xs = place(ops.mesh, inputs)
        start = time.perf_counter()
        got = jax.block_until_ready(step(*xs))
        first = time.perf_counter() - start
        errors = []
        outputs[mode] = [np.asarray(jax.device_get(g)) for g in jax.tree.leaves(got)]
        for g, w in zip(outputs[mode], want):
          g, w = np.asarray(g, np.float64), np.asarray(w, np.float64)
          if g.shape != w.shape:
            raise AssertionError(f"shape {g.shape}, expected {w.shape}")
          errors.append(float(np.linalg.norm(g - w) / max(np.linalg.norm(w), 1e-30)))
        ok = all(e <= tolerance for e in errors)
        report(strategy=name, ops=mode, mesh=shape, relative_l2=errors, tolerance=tolerance, ok=ok,
               first_call_s=round(first, 3))
        calls[mode], times[mode] = (step, xs), []
      except Exception as e:  # report it and go on with the others
        ok = False
        report(strategy=name, ops=mode, ok=False, error=f"{type(e).__name__}: {e}"[:1500])
      if not ok:
        failed.append(f"{name}/{mode}")
    for other in ("pallas", "tuda_level0"):
      if "tuda" in outputs and other in outputs:
        pairs = list(zip(outputs["tuda"], outputs[other]))
        same = all(a.tobytes() == b.tobytes() for a, b in pairs)
        report(strategy=name, compared_with=other, bytes_equal=same,
               different_elements=[int((a != b).sum()) for a, b in pairs])
        if not same:
          failed.append(f"{name}/bytes/{other}")
    for i in range(args.rounds + 3 if calls and args.rounds else 0):
      order = list(calls.items())
      for mode, (step, xs) in order[i % len(order):] + order[:i % len(order)]:
        start = time.perf_counter()
        jax.block_until_ready(step(*xs))
        times[mode].append((time.perf_counter() - start) * 1e3)
    for mode, ms in times.items():
      if ms:
        report(strategy=name, ops=mode, median_ms=round(statistics.median(ms[3:]), 4),
               p95_ms=round(sorted(ms[3:])[math.ceil(0.95 * (len(ms) - 3)) - 1], 4), rounds=len(ms) - 3)
  report(passed=not failed, failed=failed)
  return 1 if failed else 0


def main():
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  sub = p.add_subparsers(dest="action", required=True)
  b = sub.add_parser("build", help="compile the kernels")
  b.add_argument("directory", type=Path)
  b.add_argument("--cc", default=os.environ.get("TUDA_CC", "tuda-cc"))
  b.add_argument("--kernel-opt", type=int, default=2)
  r = sub.add_parser("run", help="run, check and time the strategies")
  r.add_argument("directory", type=Path, nargs="?")
  r.add_argument("--ops", nargs="+", choices=["tuda", "pallas", "xla"], default=None)
  r.add_argument("--level0", type=Path, help="kernels built with --kernel-opt 0, to compare")
  r.add_argument("--only", action="append", default=[])
  r.add_argument("--rounds", type=int, default=50)
  r.add_argument("--emulate", action="store_true", help="run all devices one after the other on a single chip")
  r.add_argument("--cpu", type=int, default=0, help="simulate this many CPU devices; needs --ops xla")
  args = p.parse_args()
  if args.action == "build":
    return build(args)
  args.ops = args.ops or ["tuda", "pallas", "xla"]
  if "tuda" in args.ops and not args.directory:
    p.error("run needs the directory of the kernels, or --ops xla")
  return run(args)


if __name__ == "__main__":
  sys.exit(main())
