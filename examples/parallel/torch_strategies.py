"""The strategies of strategies.py in PyTorch, one process per chip.

  eval $(python -m torch.tpu.distributed | sed 's/^/export /')
  torchrun --nproc_per_node=8 torch_strategies.py DIR

Each strategy runs with TUDA kernels and with TorchTPU's own operators, in both
cases compiled as one graph with torch.distributed collectives. Results are
compared with the same NumPy references. Rank 0 prints JSON lines. With --cpu
only the logic runs, in PyTorch on 8 CPU processes.

  python torch_strategies.py DIR --emulate      # on one chip

runs the ranks one after the other in eager mode and exchanges their tensors on
that chip. It checks everything except the links between chips.
"""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # JAX only lowers here; the chip belongs to PyTorch

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

CPU = "--cpu" in sys.argv
EMULATE = "--emulate" in sys.argv
DEVICE = "cpu" if CPU else "tpu"
if not CPU:
  import torch_tpu  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "interop" / "torchtpu")]
import strategies as S  # noqa: E402
import tuda_torch  # noqa: E402

N = S.N


class StockOps:
  name = "torch_tpu"

  def mm(self, a, b):
    if CPU:  # has no out_dtype
      return a.bfloat16().float() @ b.bfloat16().float()
    return torch.mm(a.bfloat16(), b.bfloat16(), out_dtype=torch.float32)

  def attention(self, q, k, v):
    if CPU:
      s = q[0].float() @ k[0].float().transpose(1, 2)
    else:
      s = torch.bmm(q[0], k[0].transpose(1, 2), out_dtype=torch.float32)
    m = s.amax(-1, keepdim=True)
    p = torch.exp(s - m)
    l = p.sum(-1, keepdim=True)
    p = p.bfloat16()
    o = p.float() @ v[0].float() if CPU else torch.bmm(p, v[0], out_dtype=torch.float32)
    return (o / l)[None], l[None], m[None]

  def whole_attention(self, q, k, v):
    return F.scaled_dot_product_attention(q, k, v, scale=1.0).float()

  def all_gather(self, x):
    return gather(x).view(N, *x.shape)


class TudaOps:
  name = "tuda"

  def __init__(self, directory, backend):
    self.fns = {}
    for name, spec in S.SPECS.items():
      if not spec.get("collective"):
        self.fns[name] = tuda_torch.torch_op(directory / f"{name}.mlir", backend=backend)
    self.ring = None if EMULATE else ring_gather_op(directory / f"gather_{N}.mlir")

  def mm(self, a, b):
    return self.fns[f"mm_{a.shape[0]}_{a.shape[1]}_{b.shape[1]}"](a.bfloat16(), b.bfloat16())

  def attention(self, q, k, v):
    return self.fns[f"attention_{q.shape[1]}_{q.shape[2]}_{k.shape[2]}"](q, k, v)

  def whole_attention(self, q, k, v):
    return self.attention(q, k, v)[0]

  def all_gather(self, x):
    return self.ring(x).view(N, *x.shape)


class Turns:
  """Eight ranks as threads of which only one runs at a time (--emulate)."""

  def __init__(self):
    self.local, self.baton = threading.local(), threading.Lock()
    self.meet, self.slots = threading.Barrier(N), [None] * N

  def swap(self, x):
    """Everybody's x. The other ranks run until they get here, too."""
    self.slots[self.local.rank] = x
    self.baton.release()
    try:
      self.meet.wait()
      xs = list(self.slots)
      self.meet.wait()
    finally:
      self.baton.acquire()
    return xs

  def run(self, fn):
    """[fn(rank) for every rank]"""
    out, errors = [None] * N, []

    def work(rank):
      self.local.rank = rank
      with self.baton, torch.no_grad():
        try:
          out[rank] = fn(rank)
        except Exception as e:
          errors.append(e)
          self.meet.abort()
    self.meet.reset()
    threads = [threading.Thread(target=work, args=(rank,)) for rank in range(N)]
    for t in threads:
      t.start()
    for t in threads:
      t.join()
    if errors:
      raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
    return out


TURNS = Turns()


# --- Collectives ------------------------------------------------------------------------

def total(x, group=None):
  if EMULATE:
    xs = TURNS.swap(x)
    return sum(xs[i] for i in group or range(N))
  y = x.clone()
  dist.all_reduce(y, group=group)
  return y


def gather(x):
  if EMULATE:
    return torch.cat(TURNS.swap(x))
  out = x.new_empty((N * x.shape[0], *x.shape[1:]))
  dist.all_gather_into_tensor(out, x)
  return out


def sum_scatter(x):
  if EMULATE:
    return total(x).chunk(N)[TURNS.local.rank]
  if CPU:  # not in Gloo
    return total(x).chunk(N)[dist.get_rank()]
  out = x.new_empty((x.shape[0] // N, *x.shape[1:]))
  dist.reduce_scatter_tensor(out, x)
  return out


def exchange(x):
  """x[i] goes to rank i."""
  if EMULATE:
    return torch.stack([y[TURNS.local.rank] for y in TURNS.swap(x)])
  x = x.contiguous()
  out = torch.empty_like(x)
  dist.all_to_all_single(out, x)
  return out


def mesh_op(name, fn):
  """A JAX function of one device's shard, with the ranks as its mesh."""
  import jax
  P = jax.sharding.PartitionSpec
  mesh = torch.tpu.pallas.get_pallas_mesh(axis_names=("rank",), mesh_shape=(N,))

  def whole(x: jax.Array) -> jax.Array:
    return jax.shard_map(fn, mesh=mesh, in_specs=P("rank"), out_specs=P("rank"), check_vma=False)(x)
  return torch.tpu.pallas.jax_op(name, whole, mesh=mesh, input_partition_specs=[P("rank")],
                                 output_partition_specs=[P("rank")])


def ring_gather_op(path):
  """TUDA's kernel with remote DMAs. tuda_torch takes only single-device kernels."""
  kernel = S.kernel_fn(path, S.SPECS[path.stem])
  return mesh_op("tuda_parallel::ring_all_gather", lambda x: kernel(x).reshape(N * x.shape[0], x.shape[1]))


def shift_op():
  """Rank i sends to i + 1. torch.distributed has no such collective."""
  if EMULATE:
    return lambda x: TURNS.swap(x)[(TURNS.local.rank - 1) % N]
  if CPU:
    return lambda x: gather(x[None])[(dist.get_rank() - 1) % N]
  import jax
  return mesh_op("tuda_parallel::shift",
                 lambda x: jax.lax.ppermute(x, "rank", [(i, (i + 1) % N) for i in range(N)]))


# --- Strategies: functions of one rank -----------------------------------------------------

def rank_functions(ops, rank, tensor_group, shift):
  def dp(x, t, w):
    r = ops.mm(x, w) - t
    return total((r * r).mean()) / N, total(ops.mm(x.t(), r)) / (N * len(x))

  def fsdp(x, t, w_shard):
    r = ops.mm(x, gather(w_shard)) - t
    return total((r * r).mean()) / N, sum_scatter(ops.mm(x.t(), r)) / (N * len(x))

  def tp(group):
    return lambda x, up, down: total(ops.mm(F.relu(ops.mm(x, up)), down), group)

  def moe(x, router, expert):
    cap = len(x) // 4
    # Not x @ router: a TPU multiplies f32 matrices with less than f32 precision.
    pick = (x[:, :, None] * router).sum(1).argmax(1)
    order = torch.argsort(pick, stable=True)
    counts = (pick[:, None] == torch.arange(N, device=x.device)).sum(0)
    sorted_pick = pick[order]
    place = torch.arange(len(x), device=x.device) - (counts.cumsum(0) - counts)[sorted_pick]
    slot = sorted_pick * cap + place
    boxes = x.new_zeros((N * cap, x.shape[1])).index_copy(0, slot, x[order])
    boxes = exchange(boxes.view(N, cap, -1)).view(N * cap, -1)
    y = exchange(ops.mm(boxes, expert[0]).view(N, cap, -1)).view(N * cap, -1)
    return x.new_zeros((len(x), y.shape[1])).index_copy(0, order, y[slot])

  def ring(q, k, v):
    q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
    out = sums = top = None
    for step in range(N):
      o, l, m = ops.attention(q, k, v)
      if out is None:
        out, sums, top = o, l, m
      else:
        new = torch.maximum(top, m)
        a, b = sums * torch.exp(top - new), l * torch.exp(m - new)
        out, sums, top = (out * a + o * b) / (a + b), a + b, new
      if step < N - 1:
        k, v = shift(k), shift(v)
    return out

  def ulysses(q, k, v):
    def to_heads(x):  # [1, 8, 512, 128] -> [1, 1, 4096, 128]
      return exchange(x[0].bfloat16()).reshape(1, 1, -1, x.shape[3])
    o = ops.whole_attention(to_heads(q), to_heads(k), to_heads(v))
    return exchange(o.view(N, -1, o.shape[3]))[None]

  def pipeline_step(micro, layer, first, last):
    state, done = torch.zeros_like(micro[0]), []
    for step in range(2 * N - 1):
      if step < N:
        state = first * micro[step] + (1 - first) * state
      state = state + torch.tanh(ops.mm(state, layer[0]))
      if step >= N - 1:
        done.append(state)
      if step < 2 * N - 2:
        state = shift(state)
    return total(last * torch.stack(done))

  flag = lambda on: torch.full((), float(on), device=DEVICE)
  first, last = flag(rank == 0), flag(rank == N - 1)
  return {
      "data_parallel": dp, "fsdp": fsdp, "tensor_parallel": tp(None), "data_and_tensor_parallel": tp(tensor_group),
      "pipeline_parallel": (pipeline_step, (first, last)), "expert_parallel": moe, "ring_attention": ring,
      "ulysses_attention": ulysses, f"ring_all_gather_{N}": lambda x: ops.all_gather(x)[None],
  }


def shard(array, spec, shape, rank):
  """This rank's part of a global array under a PartitionSpec."""
  coords = dict(zip(shape, np.unravel_index(rank, tuple(shape.values()))))
  for dim, axis in enumerate(spec):
    if axis is not None:
      size = array.shape[dim] // shape[axis]
      array = np.take(array, range(coords[axis] * size, (coords[axis] + 1) * size), dim)
  return np.array(array, order="C")  # ascontiguousarray would give scalars a dimension


def emulate(args):
  """All strategies on one device, every rank in turn."""
  synchronize = (lambda: None) if CPU else torch.accelerator.synchronize
  report = lambda **kw: print(json.dumps(kw), flush=True)
  report(device="cpu" if CPU else torch.tpu.get_device_properties().name, emulated_ranks=N, torch=torch.__version__,
         backend=args.backend)
  modes = [StockOps()] if CPU else [TudaOps(args.directory, args.backend), StockOps()]
  plan = S.strategies(None, np.random.default_rng(0), 128 if CPU else 1024)
  failed = []
  for name in rank_functions(modes[0], 0, None, None):
    if name.startswith("ring_all_gather") or (args.only and name not in args.only):
      continue
    _, shape, inputs, out_specs, reference, tolerance = plan[name]
    want = reference()
    want = want if isinstance(want, tuple) else (want,)
    out_specs = out_specs if type(out_specs) is tuple else (out_specs,)
    data = [[torch.from_numpy(shard(x, s, shape, rank)).to(DEVICE) for x, s in inputs] for rank in range(N)]
    for ops in modes:
      def one(rank):
        group = list(range(rank // 4 * 4, rank // 4 * 4 + 4))
        fn, extra = rank_functions(ops, rank, group, shift_op())[name], ()
        if isinstance(fn, tuple):
          fn, extra = fn
        return fn(*data[rank], *extra)
      try:
        times = []
        for _ in range(3):  # the first call compiles
          start = time.perf_counter()
          got = TURNS.run(one)
          synchronize()
          times.append((time.perf_counter() - start) * 1e3)
        sums = np.zeros((len(want), 2))
        for rank, out in enumerate(got):
          for i, g in enumerate(out if isinstance(out, tuple) else (out,)):
            w = shard(np.asarray(want[i], np.float64), out_specs[i], shape, rank)
            g = g.cpu().double().numpy()
            if g.shape != w.shape:
              raise AssertionError(f"shape {g.shape}, expected {w.shape}")
            sums[i] += ((g - w) ** 2).sum(), (w ** 2).sum()
        errors = np.sqrt(sums[:, 0] / np.maximum(sums[:, 1], 1e-30)).tolist()
        ok = all(e <= tolerance for e in errors)
        report(strategy=name, ops=ops.name, relative_l2=errors, tolerance=tolerance, ok=ok,
               all_ranks_ms=[round(t, 2) for t in times])
      except Exception as e:
        ok = False
        report(strategy=name, ops=ops.name, ok=False, error=f"{type(e).__name__}: {e}"[:1500])
      if not ok:
        failed.append(f"{name}/{ops.name}")
  report(passed=not failed, failed=failed)
  return 1 if failed else 0


@torch.no_grad()
def main():
  p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  p.add_argument("directory", type=Path)
  p.add_argument("--backend", choices=["jax", "stablehlo"], default="jax")
  p.add_argument("--only", action="append", default=[])
  p.add_argument("--rounds", type=int, default=50)
  p.add_argument("--cpu", action="store_true")
  p.add_argument("--emulate", action="store_true")
  args = p.parse_args()
  if args.emulate:
    return emulate(args)
  dist.init_process_group(backend="gloo" if CPU else "tpu_dist")
  synchronize = (lambda: None) if CPU else torch.accelerator.synchronize
  rank = dist.get_rank()
  assert dist.get_world_size() == N, f"needs {N} ranks"

  def report(**kw):
    if rank == 0:
      print(json.dumps(kw), flush=True)
  report(device="cpu" if CPU else torch.tpu.get_device_properties().name, ranks=N, torch=torch.__version__, backend=args.backend)
  # Two slices of the batch times four of the hidden size: ranks 0-3 and 4-7.
  tensor_group = [dist.new_group(list(range(i, i + 4))) for i in (0, 4)][rank // 4]
  shift = shift_op()
  modes = [StockOps()] if CPU else [TudaOps(args.directory, args.backend), StockOps()]
  plan = S.strategies(None, np.random.default_rng(0), 128 if CPU else 1024)
  functions = {ops.name: rank_functions(ops, rank, tensor_group, shift) for ops in modes}
  failed = []
  for name in functions[StockOps.name]:
    if args.only and name not in args.only:
      continue
    _, shape, inputs, out_specs, reference, tolerance = plan[name]
    want = reference()
    want = want if isinstance(want, tuple) else (want,)
    out_specs = out_specs if type(out_specs) is tuple else (out_specs,)
    want = [shard(np.asarray(w, np.float32), s, shape, rank) for w, s in zip(want, out_specs)]
    xs = [torch.from_numpy(shard(x, s, shape, rank)).to(DEVICE) for x, s in inputs]
    steps, times = {}, {}
    for ops in modes:
      fn, extra = functions[ops.name][name], ()
      if isinstance(fn, tuple):
        fn, extra = fn
      try:
        step = fn if CPU else torch.compile(torch.tpu.distributed.spmd_safe(fn), backend="tpu", fullgraph=True,
                                            dynamic=False)
        start = time.perf_counter()
        got = step(*xs, *extra)
        synchronize()
        first = time.perf_counter() - start
        got = got if isinstance(got, tuple) else (got,)
        parts = []
        for g, w in zip(got, want):
          g = g.cpu().float().numpy()
          if g.shape != w.shape:
            raise AssertionError(f"shape {g.shape}, expected {w.shape}")
          parts += [float(((g.astype(np.float64) - w) ** 2).sum()), float((w.astype(np.float64) ** 2).sum())]
        sums = total(torch.tensor(parts, dtype=torch.float32, device=DEVICE)).cpu().tolist()
        errors = [(a / max(b, 1e-30)) ** 0.5 for a, b in zip(sums[::2], sums[1::2])]
        ok = all(e <= tolerance for e in errors)
        report(strategy=name, ops=ops.name, relative_l2=errors, tolerance=tolerance, ok=ok, first_call_s=round(first, 3))
        steps[ops.name], times[ops.name] = (step, extra), []
      except Exception as e:  # the same on every rank, so the others can go on
        ok = False
        report(strategy=name, ops=ops.name, ok=False, error=f"{type(e).__name__}: {e}"[:1500])
      if not ok:
        failed.append(f"{name}/{ops.name}")
    for i in range(args.rounds + 3 if args.rounds else 0):
      order = list(steps.items())
      for mode, (step, extra) in order[i % len(order):] + order[:i % len(order)] if order else []:
        start = time.perf_counter()
        step(*xs, *extra)
        synchronize()
        times[mode].append((time.perf_counter() - start) * 1e3)
    for mode, ms in times.items():
      if ms:
        report(strategy=name, ops=mode, median_ms=round(statistics.median(ms[3:]), 4),
               p95_ms=round(sorted(ms[3:])[math.ceil(0.95 * (len(ms) - 3)) - 1], 4), rounds=len(ms) - 3)
  report(passed=not failed, failed=failed)
  dist.destroy_process_group()
  return 1 if failed else 0


if __name__ == "__main__":
  sys.exit(main())
