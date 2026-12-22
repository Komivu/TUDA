// One DiT transformer block (maxdiffusion's WanTransformerBlock at 24 heads
// of 128, MLP 12288, 4096 image tokens, 512 cached text tokens) as a single
// XLA program: 13 TUDA kernels strung together with tuda::runtime::Graph,
// every intermediate in HBM, no XLA ops in between.
//
//   engine/block/build_block.sh OUT        # the kernels and headers
//   dit_block_graph [-o FILE] [--print]
// Built against build_block.sh's DB_DYN=1 kernels (dit_block_graph_dyn), the
// program takes the token count n (s32, 1 <= n <= S) as its first argument
// and computes each kernel's grid extent ceil(n / block rows) in the program;
// the arrays keep S rows, and only the first n rows of the result count
// (docs/dynamic_shapes.md).
//     -o       write the program's StableHLO (default dit_block.stablehlo.mlir)
//     --print  print it without the kernel bodies instead
//
// bench_block.py compiles and times the written program on a TPU and checks
// it against reference.py. The graph's arguments are reference.INPUT_NAMES,
// in that order; the result is the block's output hidden states.
//
// The block, with the kernel doing each step:
//   self-attention   m1  = ln_mod(x, 1 + scale_msa, shift_msa)
//                    qkv = gemm_qkv(m1)                  [S, 3C], fused q|k|v
//                    q,k = qk_norm_rope(qkv)             RMSNorm over C + RoPE
//                    a   = attn_self(q, k, qkv)          v read from qkv
//                    h1  = gemm_o(a) * gate_msa + x      residual in the epilogue
//   cross-attention  n2  = ln_mod(h1, norm2 w, b)
//                    q2  = rms_norm(gemm_q2(n2))
//                    a2  = attn_cross(q2, k_text, v_text)  cached text k / v
//                    h2  = gemm_o2(a2) + h1
//   MLP              m3  = ln_mod(h2, 1 + c_scale, c_shift)
//                    u   = gemm_ff1(m3)                  GELU in the epilogue
//                    out = gemm_ff2(u) * c_gate + h2
// All linear layers are W8A8 with ConvRot rotation (int8 weights prepared
// offline, reference.quantize); everything is in the token-major [S, C]
// layout, so no transposes.
#include <fstream>
#include <iostream>
#include <regex>
#include <string>

#include "block_rows.h"
#include "attn_cross.tuda.h"
#include "attn_self.tuda.h"
#include "gemm_ff1.tuda.h"
#include "gemm_ff2.tuda.h"
#include "gemm_o.tuda.h"
#include "gemm_o2.tuda.h"
#include "gemm_q2.tuda.h"
#if defined(DB_FUSE_Q2_RMS_BUILD) && DB_FUSE_Q2_RMS_BUILD
#include "gemm_q2_rms.tuda.h"
#endif
#include "gemm_qkv.tuda.h"
#include "ln_mod.tuda.h"
#include "qk_norm_rope.tuda.h"
#include "rms_norm.tuda.h"
#include "tuda/runtime/graph.h"

namespace K = tuda_kernels;
namespace call = tuda_kernels::call;

std::string BuildBlock() {
  tuda::runtime::Graph g(DB_DYN_BUILD ? "dit_block_dyn" : "dit_block");
#if DB_DYN_BUILD
  // Token count, then each kernel's leading operand(s): ceil(n / its block rows).
  auto n = g.Input("s32", {});
  constexpr int D = 1;  // operands of ln_mod etc. after the extent
#else
  constexpr int D = 0;
#endif
  // Activations and per-step vectors (reference.graph_inputs).
  auto x = g.Input(K::ln_mod.operands[D + 0]);            // [S, C] bf16
  auto k_text = g.Input(K::attn_cross.operands[D + 1]);   // [L, C] bf16
  auto v_text = g.Input(K::attn_cross.operands[D + 2]);
  auto vec = [&] { return g.Input(K::ln_mod.operands[D + 1]); };  // f32 [1, C]
  auto shift1 = vec(), a1 = vec(), gate1 = vec(), n2_w = vec(), n2_b = vec();
  auto shift3 = vec(), a3 = vec(), gate3 = vec(), ones = vec();
  auto cos_t = g.Input(K::qk_norm_rope.operands[D + 4]);  // [S, 128] bf16
  auto sin_t = g.Input(K::qk_norm_rope.operands[D + 5]);
  auto had = g.Input(K::gemm_qkv.operands[D + 3]);        // [256, 256] bf16
  // Weights: int8 [N, K], channel scale f32 [1, N], bias f32 [1, N].
  auto w_in = [&](const tuda::runtime::KernelDesc& k, int i) { return g.Input(k.operands[D + i]); };
  auto wqkv = w_in(K::gemm_qkv, 1), sqkv = w_in(K::gemm_qkv, 2), bqkv = w_in(K::gemm_qkv, 4);
  auto nq = vec(), nk = vec();
  auto wo = w_in(K::gemm_o, 1), so = w_in(K::gemm_o, 2), bo = w_in(K::gemm_o, 4);
  auto wq2 = w_in(K::gemm_q2, 1), sq2 = w_in(K::gemm_q2, 2), bq2 = w_in(K::gemm_q2, 4);
  auto nq2 = vec();
  auto wo2 = w_in(K::gemm_o2, 1), so2 = w_in(K::gemm_o2, 2), bo2 = w_in(K::gemm_o2, 4);
  auto w1 = w_in(K::gemm_ff1, 1), s1 = w_in(K::gemm_ff1, 2), b1 = w_in(K::gemm_ff1, 4);
  auto w2 = w_in(K::gemm_ff2, 1), s2 = w_in(K::gemm_ff2, 2), b2 = w_in(K::gemm_ff2, 4);

#if DB_DYN_BUILD
  auto e_ln = g.CeilDiv(n, ROWS_LN);
  auto e_qkv = g.CeilDiv(n, ROWS_GQKV), e_o = g.CeilDiv(n, ROWS_GO);
  auto e_ff1 = g.CeilDiv(n, ROWS_GFF1), e_ff2 = g.CeilDiv(n, ROWS_GFF2);
  auto e_q = g.CeilDiv(n, ROWS_FA_Q), e_kv = g.CeilDiv(n, ROWS_FA_KV);
  auto e_q2 = g.CeilDiv(n, ROWS_FA2_Q);
  auto n1 = g.Reshape(n, {1});
  auto e_gq2 = ROWS_GQ2 == ROWS_GO ? e_o : g.CeilDiv(n, ROWS_GQ2);
#define EXT(e) e,
#else
#define EXT(e)
#endif
  // Self-attention.
  auto m1 = call::ln_mod(g, EXT(e_ln) x, a1, shift1);
  auto qkv = call::gemm_qkv(g, EXT(e_qkv) m1, wqkv, sqkv, had, bqkv);
  auto [q, k] = call::qk_norm_rope(g, EXT(e_ln) qkv, qkv, nq, nk, cos_t, sin_t);
#if DB_DYN_BUILD
  auto att = call::attn_self(g, e_q, e_kv, n1, q, k, qkv);
#else
  auto att = call::attn_self(g, q, k, qkv);
#endif
  auto h1 = call::gemm_o(g, EXT(e_o) att, wo, so, had, bo, x, gate1);
  // Cross-attention.
  auto n2 = call::ln_mod(g, EXT(e_ln) h1, n2_w, n2_b);
#if defined(DB_FUSE_Q2_RMS_BUILD) && DB_FUSE_Q2_RMS_BUILD
  auto q2 = call::gemm_q2_rms(g, EXT(e_gq2) n2, wq2, sq2, had, bq2, nq2);
#else
  auto q2 = call::rms_norm(g, EXT(e_ln) call::gemm_q2(g, EXT(e_gq2) n2, wq2, sq2, had, bq2), nq2);
#endif
  auto att2 = call::attn_cross(g, EXT(e_q2) q2, k_text, v_text);
  auto h2 = call::gemm_o2(g, EXT(e_o) att2, wo2, so2, had, bo2, h1, ones);
  // MLP.
  auto m3 = call::ln_mod(g, EXT(e_ln) h2, a3, shift3);
  auto u = call::gemm_ff1(g, EXT(e_ff1) m3, w1, s1, had, b1);
  g.Output(call::gemm_ff2(g, EXT(e_ff2) u, w2, s2, had, b2, h2, gate3));
#undef EXT
  return g.ToStableHlo();
}

int main(int argc, char** argv) {
  std::string out = DB_DYN_BUILD ? "dit_block_dyn.stablehlo.mlir" : "dit_block.stablehlo.mlir";
  bool print = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-o" && i + 1 < argc) out = argv[++i];
    else if (a == "--print") print = true;
    else { std::cerr << "usage: dit_block_graph [-o FILE] [--print]\n"; return 2; }
  }
  std::string program = BuildBlock();
  if (print) {
    std::cout << std::regex_replace(program, std::regex("\\\\\"body\\\\\": \\\\\"[^\\\\]*\\\\\""),
                                    "\\\"body\\\": \\\"...\\\"");
    return 0;
  }
  std::ofstream(out) << program;
  std::cout << "wrote " << out << " (" << program.size() << " bytes, 13 kernels)\n";
  return 0;
}
