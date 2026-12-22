// Syntax and semantic smoke check for <tuda/ops/ops.h> (device & host).
#include <tuda/tuda.h>
#include <tuda/ops/ops.h>

#if TUDA_DEVICE_COMPILE
using namespace tuda;

TUDA_GLOBAL(grid<2>, semantics<parallel>)
void ops_elem_norm(Window<VmemRef<float, 8, 128>, i, 0> x,
                   Window<VmemRef<float, 8, 128>, i, 0> y,
                   Window<VmemRef<float, 8, 128>, i, 0> out) {
  auto a = x.load();
  auto b = y.load();
  auto s = ops::silu(a);
  auto g = ops::gelu_tanh(a);
  auto w = ops::swiglu(a, b);
  auto m = ops::adaln_modulate(a, s, g);
  auto rn = ops::rms_norm<8, 128>(w, 1e-6f);
  auto rnw = ops::rms_norm<8, 128>(w, m, 1e-6f);
  auto ln = ops::layer_norm<8, 128>(rn + rnw, 1e-6f);
  out.store(ln);
}

TUDA_GLOBAL(no_grid)
void ops_matmul_dequant(VmemRef<int8_t, 128, 128> q,
                        VmemRef<float, 128, 128> scale,
                        VmemRef<bf16, 128, 128> rhs,
                        VmemRef<float, 128, 128> out) {
  auto dq = ops::dequant_rowwise(q.load(), scale.load());
  auto c = ops::matmul_f32<128, 128, 128>(dq, astype<float>(rhs.load()));
  c = ops::matmul_acc_f32<128, 128, 128>(dq, astype<float>(rhs.load()), c);
  out.store(c);
}

TUDA_GLOBAL(no_grid, scratch<3>)
void ops_flash_attn_fast(VmemRef<bf16, 128, 128> q,
                         VmemRef<bf16, 128, 128> k,
                         VmemRef<bf16, 128, 128> v,
                         VmemRef<bf16, 128, 128> o,
                         VmemRef<float, 128, 128> m_s,
                         VmemRef<float, 128, 128> l_s,
                         VmemRef<float, 128, 128> acc_s) {
  m_s.store(full<float, 128, 128>(-1e30f));
  l_s.store(full<float, 128, 128>(0.0f));
  acc_s.store(full<float, 128, 128>(0.0f));
  auto qs = astype<bf16>(astype<float>(q.load()) * (ops::kLog2e * 0.08838834764831845f));
  ops::flash_attn_step_scratch<128, 128, 128, true, true>(
      m_s, l_s, acc_s, qs, k.load(), v.load());
  auto s = matmul_nt<128, 128, 128>(qs, k.load());
  ops::flash_attn_scores_step_scratch<128, 128, 128, true, false>(
      m_s, l_s, acc_s, s, v.load());
  o.store(ops::flash_attn_finalize_safe<128, 128>(acc_s.load(), l_s.load()));
}

TUDA_GLOBAL(no_grid, scratch<3>)
void ops_flash_attn_int8(VmemRef<std::int8_t, 128, 128> qi,
                         VmemRef<std::int8_t, 128, 128> ki,
                         VmemRef<std::int8_t, 128, 128> vi,
                         VmemRef<float, 1, 128> qs,
                         VmemRef<float, 1, 128> ks,
                         VmemRef<float, 1, 128> vs,
                         VmemRef<std::int32_t, 1, 128> vsum,
                         VmemRef<bf16, 128, 128> o,
                         VmemRef<float, 128, 128> m_s,
                         VmemRef<float, 128, 128> l_s,
                         VmemRef<float, 128, 128> acc_s) {
  m_s.store(full<float, 128, 128>(-1e30f));
  l_s.store(full<float, 128, 128>(0.0f));
  acc_s.store(full<float, 128, 128>(0.0f));
  auto scores = ops::int8_qk_scores<128, 128, 128>(
      qi.load(), ki.load(), transpose<1, 128>(qs.load()), ks.load());
  ops::int8_pv_step_scratch<128, 128, 128, true>(
      m_s, l_s, acc_s, scores, vi.load(), vs.load(), vsum.load());
  o.store(ops::flash_attn_finalize_safe<128, 128>(acc_s.load(), l_s.load()));
}

TUDA_GLOBAL(no_grid)
void ops_rope_smoke(VmemRef<bf16, 128, 128> x,
                    VmemRef<float, 128, 128> cos_t,
                    VmemRef<float, 128, 128> sin_t,
                    VmemRef<bf16, 128, 128> out_half,
                    VmemRef<bf16, 128, 128> out_interleaved) {
  auto c = cos_t.load();
  auto s = sin_t.load();
  out_half.store(ops::rope_half_apply<128, 128>(x.load(), c, s));
  out_interleaved.store(
      ops::rope_interleaved_apply<128, 128>(astype<float, 128, 128>(x.load()), c, s));
}
#else
void ops_host_types_check() {
  using S = tuda::ops::OnlineSoftmax<128, 128>;
  (void)sizeof(S);
}
#endif
