"""Compare device output leaves. No JAX/TPU required for host-side tests."""
import numpy as np


def output_metrics(got, ref):
  if not ref or len(got) != len(ref):
    raise ValueError(f"output count mismatch: {len(got)} vs {len(ref)}")
  bitwise = numerical = True
  max_abs = scale = 0.0
  for i, (x, y) in enumerate(zip(got, ref)):
    a, b = np.asarray(x), np.asarray(y)
    if a.shape != b.shape or a.dtype != b.dtype:
      raise ValueError(f"output {i}: {a.shape} {a.dtype} vs {b.shape} {b.dtype}")
    # Compare bytes *before* widening. Numeric equality alone accepts -0 vs
    # +0 and (with equal_nan) NaNs with different payloads.
    bitwise &= a.tobytes() == b.tobytes()
    if not a.size:
      continue
    # Also handles ml_dtypes (bf16/fp8/int4) and avoids integer subtraction
    # overflow. TUDA has at most 32-bit integer and floating point elements.
    a, b = a.astype(np.float64), b.astype(np.float64)
    equal = (a == b) | (np.isnan(a) & np.isnan(b))
    numerical &= bool(equal.all())
    scale = max(scale, float(np.max(np.where(np.isfinite(b), np.abs(b), 0))))
    with np.errstate(invalid="ignore"):
      diff = np.where(equal, 0, np.abs(a - b))
    max_abs = max(max_abs, float(np.max(np.where(np.isnan(diff), np.inf, diff))))
  return dict(comparison_version=2, bitwise_equal=bitwise,
              numerically_equal=numerical, max_abs_err=max_abs, ref_scale=scale)
