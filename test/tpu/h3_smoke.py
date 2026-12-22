"""Compare a tiny C++ H3 denoising loop to NumPy on one real TPU.

Run from the repository root after a full build with TUDA_PJRT_PLUGIN set.
No model download or original checkpoint is needed.
"""
import argparse
from contextlib import closing
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine/h3"))
import engine as E
import h3_ref as H


MODEL = dict(hidden=256, heads=4, ffn=512, seed=42)
INPUT_SEED = 43
ATTENTION_MODES = ("varlen", "routed")
MODALITIES = ("video", "audio")
MAX_REL_L2 = .03


@dataclass
class H3Case:
  tmp: Path
  cfg: H.H3Config
  edges: dict
  blocks: list
  layout: dict
  inputs: dict
  bucket: int

  def reference(self, attention, steps):
    engine = E.TudaH3SwapEngine(self.cfg, self.edges, blocks_q=self.blocks, bucket_base=256,
                                attention=attention, route_block=256)
    return engine.run_swap(video_rows=self.inputs["video_rows"], audio_rows=self.inputs["audio_rows"],
                           refined_text=self.inputs["refined_text"], packed=self.layout, steps=steps)

  def build_bundle(self, build, attention):
    env = dict(os.environ, H3_S=str(self.bucket), H3_C=str(self.cfg.hidden_size),
               H3_H=str(self.cfg.num_attention_heads), H3_F=str(self.cfg.ffn_dim),
               H3_SELF_ATTN=attention, FA_BQ="256", FA_BK="256", GF_BN="256", TUDA_TUNE_DB="",
               TUDA_CC=str(build / "compiler/tuda-cc/tuda-cc"))
    subprocess.run(["sh", "engine/h3/build_h3.sh", self.tmp / attention],
                   cwd=ROOT, env=env, check=True)

  def execute(self, build, attention, out, *, steps, resident, group, inflight=1, timeout=None):
    cmd = [build / "engine/tuda-engine", "h3", "--bundle", self.tmp / attention,
           "--weights", self.tmp / "weights.safetensors", "--inputs", self.tmp / "inputs.safetensors",
           "--out", out, "--steps", str(steps), "--layers", str(self.cfg.num_layers),
           "--resident", str(resident), "--group-layers", str(group), "--inflight", str(inflight),
           "--cache", self.tmp / "cache"]
    start = time.monotonic()
    stdout = subprocess.check_output(cmd, text=True, timeout=timeout)
    elapsed = time.monotonic() - start
    print(stdout, end="", flush=True)
    return stdout, elapsed

  def compare(self, out, ref, baseline):
    """Validate frozen anchors and active rows; compare bytes to the first dispatch plan."""
    metrics = {}
    with closing(H.SafetensorsMmap(out, strip_prefix="")) as got:
      for name in MODALITIES:
        k = name + "_rows"
        value = got.get_f32(k).copy()
        active = self.inputs[name + "_update_mask"].astype(bool)
        if not np.isfinite(value).all():
          raise ValueError(f"Non-finite {name} output")
        np.testing.assert_array_equal(value[~active], self.inputs[k][~active])
        if np.array_equal(value[active], self.inputs[k][active]):
          raise ValueError(f"Unchanged active {name} rows")
        err = float(np.linalg.norm(value[active] - ref[k][active]) / np.linalg.norm(ref[k][active]))
        raw = value.tobytes()
        metrics[name] = dict(rel_l2=err, sha256=hashlib.sha256(raw).hexdigest(),
                             exact_vs_g1=raw == baseline.setdefault(k, raw))
    return metrics


def make_case(tmp, sparse, layers):
  """One protected tile for smoke, or eight tiles to exercise routed proxies."""
  cfg, edges, _, blocks = E._make_synthetic_h3_bundle(
      **MODEL, layers=layers, refiners=1, ff13_block=256)
  weights = dict(edges)
  for i, block in enumerate(blocks):
    weights.update({f"blocks.{i}.{k}": v for k, v in block.items()})
  H.write_safetensors(tmp / "weights.safetensors", weights,
                      metadata={"ff13_block": "256", "rot": "0"})
  frames, side = (28, 16) if sparse else (2, 4)
  layout = H.build_swap_packed_sequence(
      text_len=12, latent_t=frames, latent_h=side, latent_w=side, audio_t=4,
      ref_image_count=1, ref_image_hw=(4, 4), cond_video_t=2, cond_video_hw=(4, 4), ref_audio_t=2)
  rng = np.random.default_rng(INPUT_SEED)
  inputs = {k: layout[k] for k in ("video_positions", "audio_positions", "text_positions",
                                    "video_update_mask", "audio_update_mask", "token_tags")}
  inputs["position_ids"] = layout["position_ids"].astype(np.float32)
  for name, width in (("video", cfg.video_patch_dim), ("audio", cfg.audio_in_channels),
                      ("text", cfg.hidden_size)):
    data = rng.standard_normal((len(inputs[name + "_positions"]), width)).astype(np.float32)
    inputs["refined_text" if name == "text" else name + "_rows"] = data
  H.write_safetensors(tmp / "inputs.safetensors", inputs)
  bucket = H.row_bucket(layout["used_len"], base=256)
  print(f"H3: {layout['used_len']} live / {bucket} rows")
  return H3Case(tmp, cfg, edges, blocks, layout, inputs, bucket)


def run(tmp, build, sparse):
  case = make_case(tmp, sparse, layers=2)
  for attention in ATTENTION_MODES:
    ref = case.reference(attention, steps=3)
    case.build_bundle(build, attention)
    baseline = {}
    # The two-layer graph has its own cache entry; the all-resident run
    # should not even load the one-block executable for that case.
    # Queued dispatches (inflight > 1) reuse the same executables.
    for resident, group, inflight, cache_hit in ((0, 1, 1, False), (2, 1, 1, True), (0, 1, 2, True),
                                                 (2, 1, 2, True), (2, 2, 1, False), (2, 2, 1, True)):
      out = tmp / f"{attention}-{resident}-{group}-{inflight}-{cache_hit}.safetensors"
      stdout, _ = case.execute(build, attention, out, steps=3, resident=resident, group=group,
                               inflight=inflight)
      graph = "h3_step" if group > 1 else "h3_block"
      status = "loaded from cache" if cache_hit else "compiled and cached"
      assert f"{status} {graph} (" in stdout, stdout
      if group > 1:
        assert " h3_block (" not in stdout, stdout
        assert stdout.count("num_dispatches=1)") == 3, stdout
      for name, metric in case.compare(out, ref, baseline).items():
        err = metric["rel_l2"]
        print(f"{attention} resident={resident} group={group} inflight={inflight} {name} "
              f"live rel_l2={err:.6g}")
        assert err < MAX_REL_L2, (attention, name, err)
        assert metric["exact_vs_g1"], (attention, resident, group, inflight, name)
  print("PASS: H3 synthetic three-step C++ vs NumPy; streamed vs resident vs grouped vs queued")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--build", type=Path, default=ROOT / "build")
  parser.add_argument("--sparse", action="store_true", help="exercise multi-tile routed proxies")
  args = parser.parse_args()
  with tempfile.TemporaryDirectory() as tmp:
    run(Path(tmp), args.build.resolve(), args.sparse)
