#!/usr/bin/env python3
"""Pure-NumPy MiniMax H3 Swap architecture, safetensors I/O, and reference math.

Runs on macOS CPU with only NumPy (no JAX/PyTorch required). Optional JAX
helpers are imported lazily when called on a TPU host.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

MINIMAX_H3_VIDEO = 0
MINIMAX_H3_TEXT = 1
MINIMAX_H3_AUDIO = 2
MINIMAX_H3_PADDING = -1
CONVROT_GROUP_SIZE = 256
ROW_BUCKET_POLICIES = ("1024", "oct8", "oct16")

_POSITION_INTERPOLATION = 32.0
_TEMPORAL_GROUP = 5
_FRAMES_PER_TOKEN = (1.0, 4.0, 4.0, 4.0, 4.0)
_FRAME_RESCALE = 5.0 / 3.0

_ST_DTYPE_INFO = {
    "BOOL": (np.bool_, 1),
    "U8": (np.uint8, 1),
    "I8": (np.int8, 1),
    "I16": (np.int16, 2),
    "U16": (np.uint16, 2),
    "I32": (np.int32, 4),
    "U32": (np.uint32, 4),
    "I64": (np.int64, 8),
    "U64": (np.uint64, 8),
    "F16": (np.float16, 2),
    "BF16": (np.uint16, 2),
    "F32": (np.float32, 4),
    "F64": (np.float64, 8),
}
_NP_TO_ST = {
    np.dtype(np.bool_): "BOOL",
    np.dtype(np.uint8): "U8",
    np.dtype(np.int8): "I8",
    np.dtype(np.int16): "I16",
    np.dtype(np.uint16): "U16",
    np.dtype(np.int32): "I32",
    np.dtype(np.uint32): "U32",
    np.dtype(np.int64): "I64",
    np.dtype(np.uint64): "U64",
    np.dtype(np.float16): "F16",
    np.dtype(np.float32): "F32",
    np.dtype(np.float64): "F64",
}


def _try_ml_dtypes():
  try:
    import ml_dtypes
    return ml_dtypes
  except ImportError:
    return None


def to_bf16_u16(x: np.ndarray) -> np.ndarray:
  """Round float32 array to IEEE bfloat16 bit patterns (ties-to-even)."""
  f = np.ascontiguousarray(x, dtype=np.float32)
  u = f.view(np.uint32)
  lsb = (u >> np.uint32(16)) & np.uint32(1)
  rounded = (u + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
  raw_hi = u >> np.uint32(16)
  nan_hi = raw_hi | np.uint32(0x0040)
  out = np.where(np.isfinite(f), rounded, np.where(np.isnan(f), nan_hi, raw_hi))
  return out.astype(np.uint16)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def bf16_rne(x: np.ndarray) -> np.ndarray:
  return bf16_u16_to_f32(to_bf16_u16(x))


def regular_hadamard_256() -> np.ndarray:
  """Symmetric normalized regular H256 (H4^{kron 4}) used by ComfyUI ConvRot."""
  h4 = np.array(
      [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
      dtype=np.float32,
  ) / np.float32(2.0)
  h16 = np.kron(h4, h4)
  return np.ascontiguousarray(np.kron(h16, h16), dtype=np.float32)


def sylvester_hadamard_256() -> np.ndarray:
  h = np.ones((1, 1), dtype=np.float32)
  while h.shape[0] < CONVROT_GROUP_SIZE:
    h = np.block([[h, h], [h, -h]])
  return np.ascontiguousarray(h / np.float32(np.sqrt(CONVROT_GROUP_SIZE)), dtype=np.float32)


def hadamard_256(rot: int = 0) -> np.ndarray:
  return sylvester_hadamard_256() if int(rot) == 1 else regular_hadamard_256()


def quantize_convrot_weight(w: np.ndarray, hm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Rotate weight [N, K] along K in 256-wide groups and quantize per output row."""
  wf = np.asarray(w, dtype=np.float32)
  n, k = wf.shape
  if k % CONVROT_GROUP_SIZE != 0:
    raise ValueError(f"K={k} must be divisible by {CONVROT_GROUP_SIZE}")
  g = k // CONVROT_GROUP_SIZE
  rot = np.einsum("ngk,kj->ngj", wf.reshape(n, g, CONVROT_GROUP_SIZE), hm).reshape(n, k)
  amax = np.maximum(np.max(np.abs(rot), axis=1, keepdims=True), np.float32(1e-12))
  scale = (amax / np.float32(127.0)).astype(np.float32)
  q = np.clip(np.rint(rot / scale), -127, 127).astype(np.int8)
  return q, scale


def interleave_ff13(gate: np.ndarray, up: np.ndarray, block: int) -> np.ndarray:
  """Interleave [F, K] gate and up rows into [2F, K] in `block`-row chunks for GM_EPI=3."""
  if gate.shape != up.shape:
    raise ValueError(f"gate/up shape mismatch: {gate.shape} vs {up.shape}")
  if block <= 0 or block % 2 != 0:
    raise ValueError(f"ff13_block must be a positive even integer, got {block}")
  f, k = gate.shape
  half = block // 2
  if f % half != 0:
    raise ValueError(f"ffn_dim={f} is not divisible by ff13_block/2={half}")
  chunks = f // half
  return np.stack([gate.reshape(chunks, half, k), up.reshape(chunks, half, k)], axis=1).reshape(
      2 * f, k
  )


def row_bucket(s: int, policy: str = "oct8", base: int = 1024) -> int:
  """Compute the padded row-capacity bucket (`1024`, `oct8`, or `oct16`)."""
  s, base = int(s), int(base)
  if s < 1 or base < 1:
    raise ValueError("row_bucket needs positive rows and base")
  cap = -(-s // base) * base
  if policy == "1024":
    return cap
  if policy not in ROW_BUCKET_POLICIES:
    raise ValueError(f"unknown row bucket policy {policy!r}; expected one of {ROW_BUCKET_POLICIES}")
  if base & (base - 1):
    raise ValueError("octave row buckets need a power-of-two base")
  top = 1 << (cap - 1).bit_length()
  step = max(base, top // (2 * int(policy[3:])))
  return -(-s // step) * step


def row_bucket_grid(policy: str, lo: int, hi: int, base: int = 1024) -> list[int]:
  if lo < 1 or hi < lo:
    raise ValueError("row_bucket_grid needs 1 <= lo <= hi")
  first = -(-int(lo) // base) * base
  return sorted({row_bucket(s, policy, base) for s in range(first, int(hi) + base, base) if s - base < hi})


def video_protection(
    segments: list[tuple[int, int, str]],
    live: int,
    capacity: int,
    block: int = 1024,
    *,
    positions: np.ndarray | None = None,
    padded: bool = True,
) -> np.ndarray:
  """Mark tiles that must stay dense in routed attention (text, audio, still refs, tail)."""
  fits = live <= capacity if padded else capacity - block < live <= capacity
  if capacity % block or not fits:
    raise ValueError("routed attention needs one live prefix fitting block-aligned capacity")
  protected = np.zeros(capacity // block, dtype=np.int32)
  end = 0
  for a, b, kind in segments:
    if a != end or not a <= b <= live:
      raise ValueError("noncontiguous H3 layout")
    is_video = kind == "video"
    if b > a and kind in ("cond", "ref_img") and positions is not None:
      is_video = bool(positions[a, 0] != positions[b - 1, 0])
    if b > a and not is_video:
      protected[a // block : (b + block - 1) // block] = 1
    end = b
  if end != live:
    raise ValueError("incomplete H3 layout")
  protected[(live - 1) // block] = 1
  return protected


def modulation_indices(
    s: int,
    sp: int,
    mod_segments: list[tuple[int, int, Any]],
    num_times: int,
    modalities: int = 3,
) -> np.ndarray:
  """Pack contiguous (begin, end, mod_idx) runs into int32[sp]."""
  idx = np.zeros(sp, dtype=np.int32)
  end = 0
  for a, b, r in mod_segments:
    a, b = int(a), int(b)
    if a != end or not a <= b <= s:
      raise ValueError(f"expected contiguous H3 segments at row {end}, got {a}:{b}")
    idx[a:b] = np.asarray(r, dtype=np.int32)
    end = b
  if end != s or not s or int(idx.min()) < 0 or int(idx.max()) >= num_times * modalities:
    raise ValueError("incomplete or invalid H3 modulation indices")
  return idx


def read_safetensors_header(path: str | os.PathLike) -> tuple[dict[str, Any], dict[str, str], int]:
  with open(path, "rb") as fh:
    (hlen,) = struct.unpack("<Q", fh.read(8))
    header = json.loads(fh.read(hlen).decode("utf-8"))
  metadata = dict(header.pop("__metadata__", {}) or {})
  return header, metadata, 8 + hlen


def _strip_prefix(header: dict[str, Any], prefix: str = "model.diffusion_model.") -> dict[str, Any]:
  if not any(k.startswith(prefix) for k in header):
    return header
  out: dict[str, Any] = {}
  for k, v in header.items():
    sk = k[len(prefix) :] if k.startswith(prefix) else k
    if sk in out:
      raise ValueError(f"safetensors header collision after stripping {prefix}: {sk}")
    out[sk] = v
  return out


class SafetensorsMmap:
  """Safetensors reader with sequential pread() (overlayfs-safe) and mmap modes."""

  def __init__(
      self,
      path: str | os.PathLike,
      strip_prefix: str = "model.diffusion_model.",
      *,
      use_pread: bool | None = None,
  ) -> None:
    self.path = str(path)
    raw_header, self.metadata, self.base = read_safetensors_header(self.path)
    self.header = _strip_prefix(raw_header, strip_prefix) if strip_prefix else raw_header
    # Default to sequential os.pread() so streaming multi-GB checkpoints never
    # triggers 4 KB random mmap page-fault stalls inside PJRT H2D threads.
    if use_pread is None:
      use_pread = os.environ.get("TUDA_SAFETENSORS_MMAP", "0") != "1"
    self._use_pread = bool(use_pread and hasattr(os, "pread"))
    self._fd = os.open(self.path, os.O_RDONLY) if self._use_pread else -1
    self._mm = None if self._use_pread else np.memmap(self.path, dtype=np.uint8, mode="r")
    self._ml_dtypes = _try_ml_dtypes()

  def keys(self):
    return self.header.keys()

  def __contains__(self, name: str) -> bool:
    return name in self.header

  def info(self, name: str) -> dict[str, Any]:
    return self.header[name]

  def _read_bytes(self, start: int, end: int) -> bytes:
    n = end - start
    if n <= 0:
      return b""
    off = self.base + start
    if n <= (64 << 20):
      buf = os.pread(self._fd, n, off)
      if len(buf) == n:
        return buf
    chunks: list[bytes] = []
    rem = n
    cur = off
    while rem > 0:
      c = os.pread(self._fd, min(rem, 64 << 20), cur)
      if not c:
        raise EOFError(f"unexpected EOF reading {self.path} at offset {cur}")
      chunks.append(c)
      cur += len(c)
      rem -= len(c)
    return b"".join(chunks)

  def get_raw(self, name: str) -> np.ndarray:
    entry = self.header[name]
    start, end = entry["data_offsets"]
    dt_name = entry["dtype"]
    if dt_name == "BF16" and self._ml_dtypes is not None:
      dt = self._ml_dtypes.bfloat16
    elif dt_name in _ST_DTYPE_INFO:
      dt = _ST_DTYPE_INFO[dt_name][0]
    else:
      raise ValueError(f"unsupported safetensors dtype {dt_name!r} for {name}")
    if self._use_pread:
      raw = self._read_bytes(start, end)
      return np.frombuffer(raw, dtype=dt).reshape(entry["shape"]).copy()
    return self._mm[self.base + start : self.base + end].view(dt).reshape(entry["shape"])

  def get_f32(self, name: str) -> np.ndarray:
    entry = self.header[name]
    if entry["dtype"] == "BF16":
      start, end = entry["data_offsets"]
      if self._use_pread:
        raw = self._read_bytes(start, end)
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(entry["shape"])
      else:
        u16 = self._mm[self.base + start : self.base + end].view(np.uint16).reshape(entry["shape"])
      return bf16_u16_to_f32(u16)
    return np.asarray(self.get_raw(name), dtype=np.float32)

  def close(self) -> None:
    if self._fd >= 0:
      os.close(self._fd)
      self._fd = -1
    self._mm = None  # type: ignore[assignment]


def write_safetensors(
    path: str | os.PathLike,
    tensors: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
    bf16_keys: set[str] | None = None,
) -> None:
  """Dependency-free safetensors writer supporting BF16 (ml_dtypes or uint16 via bf16_keys)."""
  ml_dtypes = _try_ml_dtypes()
  bf16_keys = bf16_keys or set()
  entries: list[tuple[str, str, list[int], bytes]] = []
  header: dict[str, Any] = {}
  if metadata:
    header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
  offset = 0
  for name, arr in sorted(tensors.items()):
    a = np.ascontiguousarray(arr)
    if name in bf16_keys:
      if a.dtype == np.uint16:
        raw = a.tobytes()
      else:
        raw = to_bf16_u16(a).tobytes()
      dt_tag = "BF16"
    elif ml_dtypes is not None and a.dtype == np.dtype(ml_dtypes.bfloat16):
      raw = a.view(np.uint16).tobytes()
      dt_tag = "BF16"
    elif a.dtype in _NP_TO_ST:
      raw = a.tobytes()
      dt_tag = _NP_TO_ST[a.dtype]
    else:
      raise ValueError(f"unsupported dtype {a.dtype} for safetensors tensor {name}")
    header[name] = {
        "dtype": dt_tag,
        "shape": [int(d) for d in a.shape],
        "data_offsets": [offset, offset + len(raw)],
    }
    entries.append((name, dt_tag, list(a.shape), raw))
    offset += len(raw)
  hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
  pad = (-len(hdr_bytes)) % 8
  if pad:
    hdr_bytes += b" " * pad
  p = Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  with p.open("wb") as fh:
    fh.write(struct.pack("<Q", len(hdr_bytes)))
    fh.write(hdr_bytes)
    for _, _, _, raw in entries:
      fh.write(raw)


@dataclasses.dataclass
class H3Config:
  num_layers: int = 50
  num_refiner_layers: int = 2
  hidden_size: int = 5376
  num_attention_heads: int = 56
  attention_head_dim: int = 128
  ffn_dim: int = 14336
  in_channels: int = 24
  audio_in_channels: int = 32
  patch_size: tuple[int, int, int] = (1, 2, 2)
  text_dim: int = 5120
  freq_dim: int = 256
  time_embed_hidden_dim: int = 5376
  time_embed_dim: int = 8
  adaln_curve_grid: int | None = 1025
  adaln_modalities: int = 3
  rope_freq_dim: int = 16
  rope_theta: float = 10000.0
  rotary_dim: int = 96
  norm_eps: float = 1e-5
  qk_norm_eps: float = 1e-5
  final_norm_eps: float = 1e-5
  packed_alignment: int = 64
  convrot_int8: bool = True
  convrot_group_size: int = CONVROT_GROUP_SIZE
  flow_shift: float = 12.0
  audio_flow_shift: float = 3.0

  @property
  def attention_inner_dim(self) -> int:
    return self.num_attention_heads * self.attention_head_dim

  @property
  def video_patch_dim(self) -> int:
    pt, ph, pw = self.patch_size
    return self.in_channels * pt * ph * pw

  @property
  def apply_silu(self) -> bool:
    return self.adaln_curve_grid is None

  @classmethod
  def from_safetensors(cls, path: str | os.PathLike, **overrides: Any) -> "H3Config":
    raw_header, _, _ = read_safetensors_header(path)
    header = _strip_prefix(raw_header)
    vals: dict[str, Any] = {}

    block_ids = set()
    ref_ids = set()
    for k in header:
      if k.startswith("blocks."):
        parts = k.split(".")
        if len(parts) > 2 and parts[1].isdigit():
          block_ids.add(int(parts[1]))
      elif k.startswith("token_refiner.blocks."):
        parts = k.split(".")
        if len(parts) > 3 and parts[2].isdigit():
          ref_ids.add(int(parts[2]))
    if block_ids:
      vals["num_layers"] = max(block_ids) + 1
    if ref_ids:
      vals["num_refiner_layers"] = max(ref_ids) + 1

    if "blocks.0.attn.qkv_proj.weight" in header:
      qkv_info = header["blocks.0.attn.qkv_proj.weight"]
      vals["hidden_size"] = int(qkv_info["shape"][1])
      vals["num_attention_heads"] = int(qkv_info["shape"][0]) // (3 * 128)
      vals["convrot_int8"] = qkv_info["dtype"] == "I8"
    elif "blocks.0.wqkv" in header:
      qkv_info = header["blocks.0.wqkv"]
      vals["hidden_size"] = int(qkv_info["shape"][1])
      vals["num_attention_heads"] = int(qkv_info["shape"][0]) // (3 * 128)
      vals["convrot_int8"] = qkv_info["dtype"] == "I8"
    if "blocks.0.mlp.fc1.weight" in header:
      vals["ffn_dim"] = int(header["blocks.0.mlp.fc1.weight"]["shape"][0]) // 2
    elif "blocks.0.w13" in header:
      vals["ffn_dim"] = int(header["blocks.0.w13"]["shape"][0]) // 2
    if "adaln_t_table" in header:
      sh = header["adaln_t_table"]["shape"]
      vals["adaln_curve_grid"] = int(sh[0])
      vals["time_embed_dim"] = int(sh[1])
    elif "blocks.0.adaln_proj.linear.weight" in header:
      vals["adaln_curve_grid"] = None
      vals["time_embed_dim"] = int(header["blocks.0.adaln_proj.linear.weight"]["shape"][1])
    elif "blocks.0.adaln_w" in header:
      vals["adaln_curve_grid"] = None
      vals["time_embed_dim"] = int(header["blocks.0.adaln_w"]["shape"][1])
    if "video_patch_proj.weight" in header:
      vals["in_channels"] = int(header["video_patch_proj.weight"]["shape"][1]) // 4
    if "audio_patch_proj.weight" in header:
      vals["audio_in_channels"] = int(header["audio_patch_proj.weight"]["shape"][1])
    if "condition_proj.weight" in header:
      vals["text_dim"] = int(header["condition_proj.weight"]["shape"][1])
    if "rope.inv_freq" in header:
      rf = int(np.prod(header["rope.inv_freq"]["shape"]))
      vals["rope_freq_dim"] = rf
      vals["rotary_dim"] = 6 * rf

    vals.update(overrides)
    return cls(**vals)


def patchify_video(latent: np.ndarray, patch_size: tuple[int, int, int] = (1, 2, 2)) -> np.ndarray:
  """[B, C, T, H, W] -> [B*t*h*w, C*pt*ph*pw]."""
  x = np.asarray(latent, dtype=np.float32)
  b, c, full_t, full_h, full_w = x.shape
  pt, ph, pw = patch_size
  t, h, w = full_t // pt, full_h // ph, full_w // pw
  y = x.reshape(b, c, t, pt, h, ph, w, pw).transpose(0, 2, 4, 6, 1, 3, 5, 7)
  return y.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(
    rows: np.ndarray,
    latent_shape: tuple[int, int, int, int],
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> np.ndarray:
  """[N, C*pt*ph*pw] -> [B, C, T, H, W], latent_shape=(patched_t, patched_h, patched_w, C)."""
  x = np.asarray(rows, dtype=np.float32)
  t, h, w, c = latent_shape
  pt, ph, pw = patch_size
  y = x.reshape(-1, t, h, w, c, pt, ph, pw).transpose(0, 4, 1, 5, 2, 6, 3, 7)
  return y.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(audio: np.ndarray) -> np.ndarray:
  """[C, D, T] -> [C*T, D]."""
  x = np.asarray(audio, dtype=np.float32)
  c, d, t = x.shape
  return x.transpose(0, 2, 1).reshape(c * t, d)


def unpack_audio(rows: np.ndarray, audio_t: int, audio_channels: int = 2) -> np.ndarray:
  """[C*T, D] -> [C, D, T]."""
  x = np.asarray(rows, dtype=np.float32)
  return x.reshape(audio_channels, audio_t, x.shape[-1]).transpose(0, 2, 1)


def default_inv_freq(freq_dim: int = 16, theta: float = 10000.0) -> np.ndarray:
  return np.exp(-math.log(theta) * np.arange(freq_dim, dtype=np.float32) / freq_dim).astype(
      np.float32
  )


def build_rope_tables(
    position_ids: np.ndarray,
    inv_freq: np.ndarray,
    bucket: int,
    rot_dim: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
  """Build f32[bucket, 128] (cos_t, sin_t) tables for H3 partial 3-axis split-half RoPE."""
  pos = np.asarray(position_ids, dtype=np.float32)
  live = int(pos.shape[0])
  if live > bucket:
    raise ValueError(f"position_ids length {live} exceeds bucket {bucket}")
  inv = np.asarray(inv_freq, dtype=np.float32).reshape(-1)
  half = rot_dim // 2
  cos_t = np.ones((bucket, 128), dtype=np.float32)
  sin_t = np.zeros((bucket, 128), dtype=np.float32)
  if rot_dim > 0:
    if pos.shape[1] * inv.size != half:
      raise ValueError(f"3 * inv_freq ({pos.shape[1] * inv.size}) != rot_dim/2 ({half})")
    ang = (pos[:, :, None] * inv[None, None, :]).reshape(live, half)
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    cos_t[:live, :half] = c
    cos_t[:live, half:rot_dim] = c
    sin_t[:live, :half] = -s
    sin_t[:live, half:rot_dim] = s
  return cos_t, sin_t


def flow_sigmas(steps: int, shift: float) -> np.ndarray:
  steps = int(steps)
  if steps < 1:
    raise ValueError("steps must be >= 1")
  out = np.zeros(steps + 1, dtype=np.float32)
  for i in range(steps):
    lin = 1.0 if steps == 1 else (1.0 - float(i) / float(steps))
    out[i] = (shift * lin) / (1.0 + (shift - 1.0) * lin)
  return out


def euler_step(x: np.ndarray, v: np.ndarray, sigma_curr: float, sigma_next: float) -> np.ndarray:
  return np.asarray(x, dtype=np.float32) + (np.float32(sigma_next) - np.float32(sigma_curr)) * np.asarray(
      v, dtype=np.float32
  )


# The position grids below follow sglang's minimax_h3/packed_sequence.py
# (sgl-project/sglang, Apache-2.0), rewritten in NumPy. See THIRD_PARTY_NOTICES.md.
def _axis_from_sqrt_area(dim: int, patch: int, sqrt_area: float) -> np.ndarray:
  ratio = dim / sqrt_area
  left = (1.0 - ratio) / 2.0
  right = left + ratio
  return np.linspace(left, right, dim // patch, endpoint=False, dtype=np.float64) * _POSITION_INTERPOLATION


def _video_t_grid(length: int, origin: float) -> np.ndarray:
  spans = np.asarray(
      [_FRAME_RESCALE * _FRAMES_PER_TOKEN[index % _TEMPORAL_GROUP] for index in range(length)],
      dtype=np.float64,
  )
  return origin + np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(spans[:-1])))


def build_swap_packed_sequence(
    *,
    text_len: int,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    audio_t: int,
    ref_image_count: int = 0,
    ref_image_hw: tuple[int, int] | None = None,
    cond_video_t: int = 0,
    cond_video_hw: tuple[int, int] | None = None,
    ref_audio_t: int = 0,
    audio_channels: int = 2,
    alignment: int = 64,
) -> dict[str, Any]:
  """Pack an H3 Swap sequence: [text | ref_images | cond_video | ref_audio | target_video | target_audio]."""
  segments: list[tuple[int, int, str]] = []
  pos_chunks: list[np.ndarray] = []
  tag_chunks: list[np.ndarray] = []
  text_pos: list[np.ndarray] = []
  vid_pos: list[np.ndarray] = []
  aud_pos: list[np.ndarray] = []
  vid_upd: list[np.ndarray] = []
  aud_upd: list[np.ndarray] = []

  cursor = 0

  def _spatial_grid(lh: int, lw: int) -> tuple[np.ndarray, np.ndarray]:
    sq = float(np.sqrt(lh * lw))
    hg = _axis_from_sqrt_area(lh, 2, sq)
    wg = _axis_from_sqrt_area(lw, 2, sq)
    hh, ww = np.meshgrid(hg, wg, indexing="ij")
    return np.stack((hh.reshape(-1), ww.reshape(-1)), axis=-1), wg

  # 1. Text
  text_p = np.zeros((text_len, 3), dtype=np.float64)
  text_p[:, 0] = np.arange(text_len, dtype=np.float64)
  pos_chunks.append(text_p)
  tag_chunks.append(np.full(text_len, MINIMAX_H3_TEXT, dtype=np.int32))
  text_pos.append(np.arange(cursor, cursor + text_len, dtype=np.int32))
  segments.append((cursor, cursor + text_len, "text"))
  cursor += text_len

  t_cursor = float(text_len)

  # 2. Identity reference cards (frozen still images)
  if ref_image_count > 0:
    rh, rw = ref_image_hw or (latent_h, latent_w)
    sp_r, _ = _spatial_grid(rh, rw)
    n_r = sp_r.shape[0]
    for _ in range(ref_image_count):
      p = np.zeros((n_r, 3), dtype=np.float64)
      p[:, 0] = t_cursor
      p[:, 1:] = sp_r
      pos_chunks.append(p)
      tag_chunks.append(np.full(n_r, MINIMAX_H3_VIDEO, dtype=np.int32))
      vid_pos.append(np.arange(cursor, cursor + n_r, dtype=np.int32))
      vid_upd.append(np.zeros(n_r, dtype=bool))
      segments.append((cursor, cursor + n_r, "ref_img"))
      cursor += n_r
      t_cursor += 1.0

  # 3. Conditioning source motion video (frozen multi-frame reference)
  if cond_video_t > 0:
    ch, cw = cond_video_hw or (latent_h, latent_w)
    sp_c, _ = _spatial_grid(ch, cw)
    fr_c = sp_c.shape[0]
    n_c = cond_video_t * fr_c
    p = np.zeros((cond_video_t, fr_c, 3), dtype=np.float64)
    tg = _video_t_grid(cond_video_t, t_cursor)
    p[:, :, 0] = tg[:, None]
    p[:, :, 1:] = sp_c[None]
    pos_chunks.append(p.reshape(n_c, 3))
    tag_chunks.append(np.full(n_c, MINIMAX_H3_VIDEO, dtype=np.int32))
    vid_pos.append(np.arange(cursor, cursor + n_c, dtype=np.int32))
    vid_upd.append(np.zeros(n_c, dtype=bool))
    segments.append((cursor, cursor + n_c, "ref_img"))
    cursor += n_c
    t_cursor = float(tg[-1]) + 1.0

  sp_v, w_grid = _spatial_grid(latent_h, latent_w)

  # 4. Reference audio (frozen source audio)
  if ref_audio_t > 0:
    n_ra = ref_audio_t * audio_channels
    p = np.zeros((n_ra, 3), dtype=np.float64)
    atg = t_cursor + np.arange(ref_audio_t, dtype=np.float64)
    p[:, 0] = np.tile(atg, audio_channels)
    for ch_i in range(audio_channels):
      w_val = w_grid[0] if ch_i == 0 else w_grid[-1]
      p[ch_i * ref_audio_t : (ch_i + 1) * ref_audio_t, 2] = w_val
    pos_chunks.append(p)
    tag_chunks.append(np.full(n_ra, MINIMAX_H3_AUDIO, dtype=np.int32))
    aud_pos.append(np.arange(cursor, cursor + n_ra, dtype=np.int32))
    aud_upd.append(np.zeros(n_ra, dtype=bool))
    segments.append((cursor, cursor + n_ra, "audio"))
    cursor += n_ra

  # 5. Target swap video (denoised)
  fr_v = sp_v.shape[0]
  n_v = latent_t * fr_v
  p = np.zeros((latent_t, fr_v, 3), dtype=np.float64)
  tg_v = _video_t_grid(latent_t, t_cursor)
  p[:, :, 0] = tg_v[:, None]
  p[:, :, 1:] = sp_v[None]
  pos_chunks.append(p.reshape(n_v, 3))
  tag_chunks.append(np.full(n_v, MINIMAX_H3_VIDEO, dtype=np.int32))
  vid_pos.append(np.arange(cursor, cursor + n_v, dtype=np.int32))
  vid_upd.append(np.ones(n_v, dtype=bool))
  segments.append((cursor, cursor + n_v, "video"))
  cursor += n_v

  # 6. Target audio (denoised)
  if audio_t > 0:
    n_a = audio_t * audio_channels
    p = np.zeros((n_a, 3), dtype=np.float64)
    atg = t_cursor + np.arange(audio_t, dtype=np.float64)
    p[:, 0] = np.tile(atg, audio_channels)
    for ch_i in range(audio_channels):
      w_val = w_grid[0] if ch_i == 0 else w_grid[-1]
      p[ch_i * audio_t : (ch_i + 1) * audio_t, 2] = w_val
    pos_chunks.append(p)
    tag_chunks.append(np.full(n_a, MINIMAX_H3_AUDIO, dtype=np.int32))
    aud_pos.append(np.arange(cursor, cursor + n_a, dtype=np.int32))
    aud_upd.append(np.ones(n_a, dtype=bool))
    segments.append((cursor, cursor + n_a, "audio"))
    cursor += n_a

  used_len = cursor
  seq_len = ((used_len + alignment - 1) // alignment) * alignment
  position_ids = np.concatenate(pos_chunks, axis=0)
  token_tags = np.concatenate(tag_chunks, axis=0)
  return {
      "used_len": used_len,
      "seq_len": seq_len,
      "segments": segments,
      "position_ids": position_ids.astype(np.float32),
      "token_tags": token_tags,
      "text_positions": np.concatenate(text_pos),
      "video_positions": np.concatenate(vid_pos),
      "audio_positions": np.concatenate(aud_pos) if aud_pos else np.zeros(0, dtype=np.int32),
      "video_update_mask": np.concatenate(vid_upd),
      "audio_update_mask": np.concatenate(aud_upd) if aud_upd else np.zeros(0, dtype=bool),
      "cu_seqlens": np.asarray([0, used_len], dtype=np.int32),
  }


def conditioned_timestep_inputs(
    packed: dict[str, Any],
    *,
    video_timestep: float,
    audio_timestep: float,
    imgvid_cond_noise_aug: float = 0.0,
    audio_ref_cond_noise_aug: float = 0.0,
    modalities: int = 3,
) -> dict[str, Any]:
  """Map every packed token to one of 4 unique timesteps x 3 modalities = 12 AdaLN rows."""
  used = int(packed["used_len"])
  unique_t = np.asarray(
      [video_timestep, audio_timestep, imgvid_cond_noise_aug, audio_ref_cond_noise_aug],
      dtype=np.float32,
  )
  inv = np.zeros(used, dtype=np.int32)
  tags = np.asarray(packed["token_tags"], dtype=np.int32)
  vp = np.asarray(packed["video_positions"], dtype=np.int32)
  vu = np.asarray(packed["video_update_mask"], dtype=bool)
  inv[vp] = np.where(vu, 0, 2).astype(np.int32)
  ap = np.asarray(packed["audio_positions"], dtype=np.int32)
  if ap.size:
    au = np.asarray(packed["audio_update_mask"], dtype=bool)
    inv[ap] = np.where(au, 1, 3).astype(np.int32)
  combined = inv * np.int32(modalities) + np.maximum(tags, 0)
  return {
      "unique_timesteps": unique_t,
      "inverse_indices": inv,
      "combined_indices": combined.astype(np.int32),
      "mod_segments": [(0, used, combined.astype(np.int32))],
  }


# ---------------------------------------------------------------------------
# Reference math (NumPy)


def rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5, out_bf16: bool = True) -> np.ndarray:
  xf = np.asarray(x, dtype=np.float32)
  inv = np.float32(1.0) / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + np.float32(eps))
  y = xf * (inv * np.asarray(weight, dtype=np.float32))
  return bf16_rne(y) if out_bf16 else y


def silu_np(x: np.ndarray) -> np.ndarray:
  xf = np.asarray(x, dtype=np.float32)
  return xf * (np.float32(1.0) / (np.float32(1.0) + np.exp(-xf)))


def time_embedding_np(
    timesteps: np.ndarray,
    *,
    adaln_t_table: np.ndarray | None = None,
    time_embedder: dict[str, np.ndarray] | None = None,
    freq_dim: int = 256,
) -> np.ndarray:
  ts = np.asarray(timesteps, dtype=np.float32).reshape(-1)
  if adaln_t_table is not None:
    tab = np.asarray(adaln_t_table, dtype=np.float32)
    grid = tab.shape[0]
    pos = np.clip(ts, 0.0, 1.0) * float(grid - 1)
    lo = np.minimum(np.floor(pos).astype(np.int32), grid - 2)
    frac = (pos - lo.astype(np.float32))[:, None]
    return tab[lo] + frac * (tab[lo + 1] - tab[lo])
  if time_embedder is None:
    raise ValueError("need either adaln_t_table or time_embedder weights")
  half = freq_dim // 2
  freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float32) / half)
  ang = ts[:, None] * freqs[None, :]
  emb = np.concatenate([np.cos(ang), np.sin(ang)], axis=-1)
  h = emb @ time_embedder["proj_in.weight"].T + time_embedder["proj_in.bias"]
  h = silu_np(h)
  out = h @ time_embedder["proj_out.weight"].T + time_embedder["proj_out.bias"]
  return silu_np(out)


def apply_rope_np(x: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, rot_dim: int = 96) -> np.ndarray:
  """x: [S, H, 128], cos_t/sin_t: [S, 128] holding [cos|cos|1..], [-sin|+sin|0..]."""
  xf = np.asarray(x, dtype=np.float32)
  if rot_dim <= 0:
    return xf
  half = rot_dim // 2
  xr = xf[..., :rot_dim]
  xp = xf[..., rot_dim:]
  first, second = xr[..., :half], xr[..., half:]
  swapped = np.concatenate([second, first], axis=-1)
  c = cos_t[: xf.shape[0], None, :rot_dim]
  s = sin_t[: xf.shape[0], None, :rot_dim]
  return np.concatenate([xr * c + swapped * s, xp], axis=-1)


def dense_attention_np(q: np.ndarray, k: np.ndarray, v: np.ndarray, live: int | None = None) -> np.ndarray:
  """q, k, v: [S, H, 128] -> [S, H, 128]."""
  s, h, d = q.shape
  n = s if live is None else int(live)
  qh = q[:n].astype(np.float32).transpose(1, 0, 2)
  kh = k[:n].astype(np.float32).transpose(1, 0, 2)
  vh = v[:n].astype(np.float32).transpose(1, 0, 2)
  sc = np.matmul(qh, kh.transpose(0, 2, 1)) / np.float32(math.sqrt(d))
  sc = sc - np.max(sc, axis=-1, keepdims=True)
  p = np.exp(sc)
  p = p / np.sum(p, axis=-1, keepdims=True)
  o = np.matmul(p, vh).transpose(1, 0, 2)
  out = np.zeros_like(q, dtype=np.float32)
  out[:n] = o
  return out


def routes_and_proxies_np(
    q_h: np.ndarray,
    k_h: np.ndarray,
    v_h: np.ndarray,
    live: int,
    protected: np.ndarray,
    *,
    ratio: float = 0.33,
    block: int = 1024,
    group: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Compute H3 routed attention tables + 64-key proxy summaries matching sglang-jax."""
  h, cap, d = q_h.shape
  if cap % block != 0 or block % group != 0:
    raise ValueError("capacity must divide block and block must divide group")
  n = cap // block
  n_live = (int(live) + block - 1) // block
  scale = 1.0 / math.sqrt(d)
  # Match the device graph: the inactive rows may never have been written.
  if not 0 < live <= cap:
    raise ValueError("live length must be in [1, capacity]")

  def blocks(x):
    active = x.astype(np.float32, copy=True)
    active[:, live:, :] = 0
    return active.reshape(h, n, block, d)

  qb, kb, vb = map(blocks, (q_h, k_h, v_h))

  # Sub-block affinity routing (max over sub x sub).
  sub_n = min(8, max(1, block // 32))
  sub_sz = block // sub_n
  qp = qb.reshape(h, n * sub_n, sub_sz, d).mean(axis=2)
  kp_s = kb.reshape(h, n * sub_n, sub_sz, d).mean(axis=2)
  logits = np.matmul(qp, kp_s.transpose(0, 2, 1)).reshape(h, n, sub_n, n, sub_n)
  scores = logits.max(axis=(2, 4)) * scale
  idx = np.arange(n)
  alive = idx < n_live
  prot = np.asarray(protected, dtype=bool)
  scores = np.where(alive[None, None, :], scores, -np.inf)
  req = (np.abs(idx[:, None] - idx[None, :]) <= 1) | prot[None, :]
  req = (req | prot[:, None]) & alive[None, :]
  k_keep = max(1, math.ceil(n_live * ratio))
  ranked = np.where(req[None], np.inf, scores)
  order = np.argsort(-ranked, axis=-1, kind="stable")[:, :, :k_keep]
  mask = np.zeros((h, n, n), dtype=bool)
  for hi in range(h):
    for qi in range(n):
      mask[hi, qi, order[hi, qi]] = True
  mask |= req[None]
  mask &= alive[None, None, :]

  counts = np.zeros((h, n), dtype=np.int32)
  route = np.zeros((h, n, n), dtype=np.int32)
  for hi in range(h):
    for qi in range(n_live):
      sel = np.flatnonzero(mask[hi, qi])
      counts[hi, qi] = sel.size
      route[hi, qi, : sel.size] = sel

  # 64-key weighted summaries anchored at mean live query per head.
  per = block // group
  m = n * per
  sub = ((m + 127) // 128) * 128
  live_q = qb.reshape(h, cap, d)[:, :live, :]
  anchor = live_q.sum(axis=1) / max(1, live)
  kg = kb.reshape(h, m, group, d)
  vg = vb.reshape(h, m, group, d)
  g_pos = np.arange(m)[:, None] * group + np.arange(group)[None, :]
  g_alive = g_pos < live
  asc = np.einsum("hngd,hd->hng", kg, anchor) * scale
  asc = np.where(g_alive[None], asc, -1e30)
  amax = asc.max(axis=-1, keepdims=True)
  p = np.where(g_alive[None], np.exp(asc - amax), 0.0)
  den = np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)
  w = p / den
  kp = np.zeros((h, sub, d), dtype=np.float32)
  vp = np.zeros((h, sub, d), dtype=np.float32)
  kp[:, :m, :] = np.einsum("hng,hngd->hnd", w, kg)
  vp[:, :m, :] = np.einsum("hng,hngd->hnd", w, vg)
  mass = amax[..., 0] + np.log(den[..., 0])
  pivot = np.einsum("hnd,hd->hn", kp[:, :m, :], anchor)
  raw_bias = mass - pivot * scale
  skipped = ~np.repeat(mask, per, axis=-1)
  valid_group = np.any(g_alive, axis=-1)[None, None, :]
  bias = np.full((h, n, 1, sub), -1e30, dtype=np.float32)
  bias[:, :, 0, :m] = np.where(skipped & valid_group, raw_bias[:, None, :], -1e30)
  return counts, route, kp, vp, bias


def routed_attention_np(
    q_h: np.ndarray,
    k_h: np.ndarray,
    v_h: np.ndarray,
    counts: np.ndarray,
    route: np.ndarray,
    kp: np.ndarray,
    vp: np.ndarray,
    bias: np.ndarray,
    live: int,
    block: int = 1024,
) -> np.ndarray:
  """Evaluate routed sparse FlashAttention + proxy summary softmax on CPU."""
  h, cap, d = q_h.shape
  n = cap // block
  n_live = (int(live) + block - 1) // block
  scale = np.float32(1.0 / math.sqrt(d))
  out = np.zeros((h, cap, d), dtype=np.float32)
  for hi in range(h):
    for qi in range(n_live):
      cnt = int(counts[hi, qi])
      q_tile = q_h[hi, qi * block : (qi + 1) * block].astype(np.float32)
      ks, vs, bs = [], [], []
      for s_i in range(cnt):
        ki = int(route[hi, qi, s_i])
        k_t = k_h[hi, ki * block : (ki + 1) * block].astype(np.float32)
        v_t = v_h[hi, ki * block : (ki + 1) * block].astype(np.float32)
        sc = (q_tile @ k_t.T) * scale
        k_pos = ki * block + np.arange(block)
        valid = k_pos < live
        sc = np.where(valid[None, :], sc, -1e30)
        ks.append(sc)
        vs.append(np.where(valid[:, None], v_t, 0.0))
      if cnt < n_live:
        b = bias[hi, qi, 0, :]
        alive_p = b > -1e29
        psc = (q_tile @ kp[hi].astype(np.float32).T) * scale + np.where(alive_p[None, :], b[None, :], -1e30)
        ks.append(psc)
        vs.append(np.where(alive_p[:, None], vp[hi].astype(np.float32), 0.0))
      all_sc = np.concatenate(ks, axis=-1)
      all_v = np.concatenate(vs, axis=0)
      all_sc -= np.max(all_sc, axis=-1, keepdims=True)
      p = np.exp(all_sc)
      o = (p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)) @ all_v
      out[hi, qi * block : (qi + 1) * block] = o
  out[:, live:, :] = 0.0
  return out


def w8a8_convrot_gemm_np(
    x: np.ndarray,
    w_q: np.ndarray,
    w_scale: np.ndarray,
    hm: np.ndarray,
    *,
    swiglu_block: int = 0,
) -> np.ndarray:
  """NumPy equivalent of engine/w8a8_convrot_gemm_kernel.cpp."""
  xf = np.asarray(x, dtype=np.float32)
  m, k = xf.shape
  g = k // CONVROT_GROUP_SIZE
  hmf = np.asarray(hm, dtype=np.float32)
  r = np.einsum("mgk,kj->mgj", xf.reshape(m, g, CONVROT_GROUP_SIZE), hmf).reshape(m, k)
  amax = np.maximum(np.max(np.abs(r), axis=1, keepdims=True), np.float32(1e-12))
  sx = amax * np.float32(1.0 / 127.0)
  xq = np.rint(r * (np.float32(127.0) / amax))
  # Exact: the sums stay far below 2^53. NumPy's integer matmul has no BLAS and
  # takes hours on a full checkpoint.
  acc = xq.astype(np.float64) @ np.asarray(w_q, dtype=np.float64).T
  y = acc.astype(np.float32) * sx * np.asarray(w_scale, dtype=np.float32).reshape(1, -1)
  t = bf16_rne(y)
  if swiglu_block > 0:
    half = swiglu_block // 2
    t2 = t.reshape(m, -1, 2, half)
    a, b = t2[:, :, 0, :], t2[:, :, 1, :]
    s = bf16_rne(silu_np(a))
    return bf16_rne(s * b).reshape(m, -1)
  return t


def block_forward_np(
    x: np.ndarray,
    adaln_in: np.ndarray,
    mod_idx: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    bw: dict[str, np.ndarray],
    *,
    heads: int,
    rot_dim: int = 96,
    live: int | None = None,
) -> np.ndarray:
  """Float32/BF16 reference forward of one MiniMax H3 DiT block (raw weights)."""
  s, c = x.shape
  n = s if live is None else int(live)
  d = 128
  a = heads * d
  proj = adaln_in @ bw["adaln_w"].T + bw["adaln_b"]
  proj = proj.reshape(-1, 6, c)
  sh1, sc1, g1, sh2, sc2, g2 = (proj[:, i, :] for i in range(6))
  idx = mod_idx[:n]

  h = rms_norm_np(x[:n], bw["norm1_w"].reshape(1, c), out_bf16=True)
  m = bf16_rne(h * (1.0 + sc1[idx]) + sh1[idx])
  if bw["wqkv"].dtype == np.int8:
    hm = bw["had"]
    qkv = w8a8_convrot_gemm_np(m, bw["wqkv"], bw["sqkv"], hm)
  else:
    qkv = bf16_rne(m @ bw["wqkv"].T)
  q = apply_rope_np(
      rms_norm_np(qkv[:, :a].reshape(n, heads, d), bw["qn"].reshape(1, 1, d)),
      cos_t[:n], sin_t[:n], rot_dim,
  )
  k = apply_rope_np(
      rms_norm_np(qkv[:, a : 2 * a].reshape(n, heads, d), bw["kn"].reshape(1, 1, d)),
      cos_t[:n], sin_t[:n], rot_dim,
  )
  v = qkv[:, 2 * a :].reshape(n, heads, d)
  att = dense_attention_np(q, k, v, live=n).reshape(n, a)
  if bw["wo"].dtype == np.int8:
    o = w8a8_convrot_gemm_np(att, bw["wo"], bw["so"], bw["had"])
  else:
    o = bf16_rne(att @ bw["wo"].T)
  x1 = bf16_rne(x[:n] + g1[idx] * o)

  h2 = rms_norm_np(x1, bw["norm2_w"].reshape(1, c), out_bf16=True)
  m2 = bf16_rne(h2 * (1.0 + sc2[idx]) + sh2[idx])
  if bw["w13"].dtype == np.int8:
    ff = w8a8_convrot_gemm_np(m2, bw["w13"], bw["s13"], bw["had"], swiglu_block=int(bw["ff13_block"]))
    f_out = w8a8_convrot_gemm_np(ff, bw["w2"], bw["s2"], bw["had"])
  else:
    gu = bf16_rne(m2 @ bw["w13"].T)
    half = gu.shape[1] // 2
    ff = bf16_rne(bf16_rne(silu_np(gu[:, :half])) * gu[:, half:])
    f_out = bf16_rne(ff @ bw["w2"].T)
  out = np.zeros_like(x, dtype=np.float32)
  out[:n] = bf16_rne(x1 + g2[idx] * f_out)
  return out


def tuda_math_block_np(
    x: np.ndarray,
    adaln_in: np.ndarray,
    mod_idx: np.ndarray,
    cos_t: np.ndarray,
    sin_t: np.ndarray,
    had: np.ndarray,
    bw: dict[str, np.ndarray],
    *,
    heads: int,
    ff13_block: int,
    rot_dim: int = 96,
    live: int | None = None,
    attention: str = "varlen",
    protected: np.ndarray | None = None,
    route_block: int = 1024,
    kv_ratio: float = 0.33,
) -> np.ndarray:
  """Kernel-by-kernel NumPy equivalent of TUDA's @h3_block graph."""
  s, c = x.shape
  n = s if live is None else int(live)
  d = 128
  a = heads * d
  proj = adaln_in @ bw["adaln_w"].T + bw["adaln_b"]
  proj = proj.reshape(-1, 6, c)
  sh1, sc1, g1, sh2, sc2, g2 = (proj[:, i, :] for i in range(6))
  idx = mod_idx[:n]

  m1 = bf16_rne(rms_norm_np(x[:n], bw["norm1_w"].reshape(1, c)) * (1.0 + sc1[idx]) + sh1[idx])
  qkv = w8a8_convrot_gemm_np(m1, bw["wqkv"], bw["sqkv"], had)
  q = bf16_rne(apply_rope_np(
      rms_norm_np(qkv[:, :a].reshape(n, heads, d), bw["qn"].reshape(1, 1, d)),
      cos_t[:n], sin_t[:n], rot_dim,
  ))
  k = bf16_rne(apply_rope_np(
      rms_norm_np(qkv[:, a : 2 * a].reshape(n, heads, d), bw["kn"].reshape(1, 1, d)),
      cos_t[:n], sin_t[:n], rot_dim,
  ))
  v = qkv[:, 2 * a :].reshape(n, heads, d)
  if attention == "routed":
    if s % route_block != 0:
      raise ValueError(f"routed attention needs bucket {s} divisible by route_block {route_block}")
    qp = np.zeros((heads, s, d), dtype=np.float32)
    kp_in = np.zeros((heads, s, d), dtype=np.float32)
    vp_in = np.zeros((heads, s, d), dtype=np.float32)
    qp[:, :n, :] = q.transpose(1, 0, 2)
    kp_in[:, :n, :] = k.transpose(1, 0, 2)
    vp_in[:, :n, :] = v.transpose(1, 0, 2)
    prot = np.ones(s // route_block, dtype=np.int32) if protected is None else protected
    counts, route, kp_s, vp_s, bias = routes_and_proxies_np(
        qp, kp_in, vp_in, n, prot, ratio=kv_ratio, block=route_block
    )
    att = routed_attention_np(qp, kp_in, vp_in, counts, route, kp_s, vp_s, bias, n, block=route_block)
    att = att[:, :n, :].transpose(1, 0, 2).reshape(n, a)
  else:
    att = bf16_rne(dense_attention_np(q, k, v, live=n)).reshape(n, a)
  o = w8a8_convrot_gemm_np(att, bw["wo"], bw["so"], had)
  x1 = bf16_rne(x[:n] + g1[idx] * o)
  m2 = bf16_rne(rms_norm_np(x1, bw["norm2_w"].reshape(1, c)) * (1.0 + sc2[idx]) + sh2[idx])
  ff = w8a8_convrot_gemm_np(m2, bw["w13"], bw["s13"], had, swiglu_block=ff13_block)
  f_out = w8a8_convrot_gemm_np(ff, bw["w2"], bw["s2"], had)
  out = np.zeros_like(x, dtype=np.float32)
  out[:n] = bf16_rne(x1 + g2[idx] * f_out)
  return out


def refine_prompt_embeds_np(
    text: np.ndarray,
    edges: dict[str, np.ndarray],
    cfg: H3Config,
) -> np.ndarray:
  """condition_proj + token_refiner blocks + final_norm."""
  h = np.asarray(text, dtype=np.float32) @ edges["condition_proj.weight"].T + edges["condition_proj.bias"]
  h = bf16_rne(h)
  a = cfg.attention_inner_dim
  d = cfg.attention_head_dim
  for i in range(cfg.num_refiner_layers):
    p = f"token_refiner.blocks.{i}."
    n1 = rms_norm_np(h, edges[p + "norm1.weight"].reshape(1, -1))
    qkv = bf16_rne(n1 @ edges[p + "attn.qkv_proj.weight"].T)
    q = rms_norm_np(qkv[:, :a].reshape(-1, cfg.num_attention_heads, d), edges[p + "attn.q_norm.weight"])
    k = rms_norm_np(qkv[:, a : 2 * a].reshape(-1, cfg.num_attention_heads, d), edges[p + "attn.k_norm.weight"])
    v = qkv[:, 2 * a :].reshape(-1, cfg.num_attention_heads, d)
    att = bf16_rne(dense_attention_np(q, k, v)).reshape(-1, a)
    h = bf16_rne(h + bf16_rne(att @ edges[p + "attn.out_proj.weight"].T))
    n2 = rms_norm_np(h, edges[p + "norm2.weight"].reshape(1, -1))
    gu = bf16_rne(n2 @ edges[p + "mlp.fc1.weight"].T)
    half = gu.shape[1] // 2
    ff = bf16_rne(bf16_rne(silu_np(gu[:, :half])) * gu[:, half:])
    h = bf16_rne(h + bf16_rne(ff @ edges[p + "mlp.fc2.weight"].T))
  return rms_norm_np(h, edges["token_refiner.final_norm.weight"].reshape(1, -1))


def embed_packed_np(
    video_rows: np.ndarray,
    audio_rows: np.ndarray,
    refined_text: np.ndarray,
    packed: dict[str, Any],
    edges: dict[str, np.ndarray],
    bucket: int,
    hidden: int,
) -> np.ndarray:
  x = np.zeros((bucket, hidden), dtype=np.float32)
  x[packed["text_positions"]] = bf16_rne(refined_text)
  ve = video_rows @ edges["video_patch_proj.weight"].T + edges["video_patch_proj.bias"]
  x[packed["video_positions"]] = bf16_rne(ve)
  if audio_rows.shape[0] > 0:
    ae = audio_rows @ edges["audio_patch_proj.weight"].T + edges["audio_patch_proj.bias"]
    x[packed["audio_positions"]] = bf16_rne(ae)
  return x


def final_layer_np(
    x: np.ndarray,
    adaln_in: np.ndarray,
    inv_idx: np.ndarray,
    packed: dict[str, Any],
    edges: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
  c = x.shape[1]
  mod = adaln_in @ edges["final_layer.adaln_proj.linear.weight"].T + edges["final_layer.adaln_proj.linear.bias"]
  shift = mod[:, :c]
  scale = mod[:, c:]
  nw = edges["final_layer.norm.weight"].reshape(1, c)

  def _proj(positions: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    if positions.size == 0:
      return np.zeros((0, w.shape[0]), dtype=np.float32)
    h = rms_norm_np(x[positions], nw, out_bf16=True)
    ti = inv_idx[positions]
    h = h * (1.0 + scale[ti]) + shift[ti]
    return h @ w.T + b

  v_pred = _proj(packed["video_positions"], edges["final_layer.video_out.weight"], edges["final_layer.video_out.bias"])
  a_pred = _proj(packed["audio_positions"], edges["final_layer.audio_out.weight"], edges["final_layer.audio_out.bias"])
  return v_pred, a_pred
