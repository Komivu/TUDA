// The transformer of a whole Wan model (Wan2.2 TI2V-5B by default: 30 blocks
// of maxdiffusion's WanTransformerBlock at 24 heads of 128, MLP 14336) for one
// denoising step, as a single XLA program of TUDA kernels strung together with
// tuda::runtime::Graph:
//
//   x   = gemm_patch(latent)                 patch embedding, [S, P] -> [S, C]
//   x   = block_l(x)  for l in 0..L-1        13 kernels each, as in
//                                            ../block/dit_block_graph.cpp
//   m   = ln_mod(x, 1 + scale_out, shift_out)
//   out = gemm_head(m)                       [S, C] -> [S, P], the velocity
//
// The latent is token-major [S, P]: one row per 1 x 2 x 2 patch, its
// (kh, kw, c) values (192 for 48 latent channels) zero-padded to P = 256
// lanes; the output has the same layout, so a sampler can keep the latent in
// it for all steps and patchify / unpatchify once per video
// (reference_model.patchify). What depends only on the timestep (the time
// embedding and every block's adaLN vectors) is a few matrix-vector products
// that reference_model.cond computes outside the graph, like the RoPE tables;
// the text k / v of every block are computed once per prompt and cached.
//
//   engine/model/build_model.sh OUT        # the kernels and headers
//   wan_model_graph [-o FILE] [--layers N] [--print]
//     -o        write the program's StableHLO (default wan_model.stablehlo.mlir)
//     --layers  number of blocks (default 30)
//     --print   print it without the kernel bodies instead
//
// The graph's arguments are reference_model.SHARED_NAMES, then
// reference_model.LAYER_NAMES once per block, in that order; the result is
// the velocity [S, P]. bench_model.py compiles and times it on a TPU.
#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

#include "attn_cross.tuda.h"
#include "attn_self.tuda.h"
#include "gemm_ff1.tuda.h"
#include "gemm_ff2.tuda.h"
#include "gemm_head.tuda.h"
#include "gemm_o.tuda.h"
#include "gemm_o2.tuda.h"
#include "gemm_patch.tuda.h"
#include "gemm_q2.tuda.h"
#include "gemm_qkv.tuda.h"
#include "ln_mod.tuda.h"
#include "qk_norm_rope.tuda.h"
#include "rms_norm.tuda.h"
#include "tuda/runtime/graph.h"

namespace K = tuda_kernels;
namespace call = tuda_kernels::call;
using tuda::runtime::Graph;
using tuda::runtime::Value;

std::string BuildModel(int layers) {
  Graph g("wan_model");
  auto vec = [&] { return g.Input(K::ln_mod.operands[1]); };  // f32 [1, C]
  // reference_model.SHARED_NAMES
  auto latent = g.Input(K::gemm_patch.operands[0]);     // [S, P] bf16
  auto cos_t = g.Input(K::qk_norm_rope.operands[4]);    // [S, 128] bf16
  auto sin_t = g.Input(K::qk_norm_rope.operands[5]);
  auto had = g.Input(K::gemm_qkv.operands[3]);          // [256, 256] bf16
  auto ones = vec();
  auto wp = g.Input(K::gemm_patch.operands[1]), sp = g.Input(K::gemm_patch.operands[2]),
       bp = g.Input(K::gemm_patch.operands[4]);
  auto head_a = vec(), head_shift = vec();
  auto wh = g.Input(K::gemm_head.operands[1]), sh = g.Input(K::gemm_head.operands[2]),
       bh = g.Input(K::gemm_head.operands[4]);

  // reference_model.LAYER_NAMES, once per block (all inputs come before the
  // first call).
  struct Layer {
    Value k_text, v_text, shift1, a1, gate1, n2_w, n2_b, shift3, a3, gate3, nq, nk, nq2;
    std::array<Value, 3> qkv, o, q2, o2, f1, f2;  // int8 weight, channel scale, bias
  };
  auto w = [&](const tuda::runtime::KernelDesc& k) {
    return std::array<Value, 3>{g.Input(k.operands[1]), g.Input(k.operands[2]),
                                g.Input(k.operands[4])};
  };
  std::vector<Layer> ls;
  for (int l = 0; l < layers; ++l) {
    Layer L;
    L.k_text = g.Input(K::attn_cross.operands[1]);  // [L_text, C] bf16
    L.v_text = g.Input(K::attn_cross.operands[2]);
    L.shift1 = vec(), L.a1 = vec(), L.gate1 = vec(), L.n2_w = vec(), L.n2_b = vec();
    L.shift3 = vec(), L.a3 = vec(), L.gate3 = vec(), L.nq = vec(), L.nk = vec(), L.nq2 = vec();
    L.qkv = w(K::gemm_qkv), L.o = w(K::gemm_o), L.q2 = w(K::gemm_q2);
    L.o2 = w(K::gemm_o2), L.f1 = w(K::gemm_ff1), L.f2 = w(K::gemm_ff2);
    ls.push_back(L);
  }

  Value x = call::gemm_patch(g, latent, wp, sp, had, bp);
  for (const Layer& L : ls) {
    // Self-attention.
    auto m1 = call::ln_mod(g, x, L.a1, L.shift1);
    auto qkv = call::gemm_qkv(g, m1, L.qkv[0], L.qkv[1], had, L.qkv[2]);
    auto [q, k] = call::qk_norm_rope(g, qkv, qkv, L.nq, L.nk, cos_t, sin_t);
    auto att = call::attn_self(g, q, k, qkv);
    auto h1 = call::gemm_o(g, att, L.o[0], L.o[1], had, L.o[2], x, L.gate1);
    // Cross-attention against the cached text k / v.
    auto n2 = call::ln_mod(g, h1, L.n2_w, L.n2_b);
    auto q2 = call::rms_norm(g, call::gemm_q2(g, n2, L.q2[0], L.q2[1], had, L.q2[2]), L.nq2);
    auto att2 = call::attn_cross(g, q2, L.k_text, L.v_text);
    auto h2 = call::gemm_o2(g, att2, L.o2[0], L.o2[1], had, L.o2[2], h1, ones);
    // MLP.
    auto m3 = call::ln_mod(g, h2, L.a3, L.shift3);
    auto u = call::gemm_ff1(g, m3, L.f1[0], L.f1[1], had, L.f1[2]);
    x = call::gemm_ff2(g, u, L.f2[0], L.f2[1], had, L.f2[2], h2, L.gate3);
  }
  auto m = call::ln_mod(g, x, head_a, head_shift);
  g.Output(call::gemm_head(g, m, wh, sh, had, bh));
  return g.ToStableHlo();
}

int main(int argc, char** argv) {
  std::string out = "wan_model.stablehlo.mlir";
  bool print = false;
  int layers = 30;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-o" && i + 1 < argc) out = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
    else if (a == "--print") print = true;
    else {
      std::cerr << "usage: wan_model_graph [-o FILE] [--layers N] [--print]\n";
      return 2;
    }
  }
  if (layers < 1) { std::cerr << "--layers must be >= 1\n"; return 2; }
  std::string program = BuildModel(layers);
  if (print) {
    std::cout << std::regex_replace(program, std::regex("\\\\\"body\\\\\": \\\\\"[^\\\\]*\\\\\""),
                                    "\\\"body\\\": \\\"...\\\"");
    return 0;
  }
  std::ofstream(out) << program;
  std::cout << "wrote " << out << " (" << program.size() << " bytes, " << layers << " blocks, "
            << 13 * layers + 3 << " kernels)\n";
  return 0;
}
