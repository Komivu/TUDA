// One denoising step of the Z-Image-Turbo transformer (6B, 30 blocks of 30
// heads of 128 plus 2 noise-refiner blocks, SwiGLU MLP 10240) as one
// tuda::runtime::Graph, every linear layer a W8A8 ConvRot GEMM:
//
//   x   = gemm_embed(latent)                     patch embedding, n_img rows
//   noise refiner blocks (image tokens only, attention over n_img tokens)
//   x   = merge_rows(x, cap)                     [image tokens, caption]
//   main blocks (all n tokens)
//   out = gemm_head(ln_mod(x, 1 + scale, 0))     [S, 256], 64 used
//
// and each block (zimage_kernels.cpp has the math):
//   m       = rms_mod(x, a1)                     (first block of each stack;
//                                                 later ones get m from the
//                                                 previous res_norm_mod)
//   qkv     = gemm_qkv(m)
//   q, k    = qk_headnorm_rope(qkv)
//   att     = attn(q, k, qkv)                    keys masked past the length
//   x, m    = res_norm_mod(x, gemm_o(att), gw1, a2)
//   x, m    = res_norm_mod(x, gemm_ff2(gemm_ff13(m)), gw2, next a1)
//             (res_norm, no m, before merge_rows and before the final layer)
//
// The token counts are run-time values (the graph's first two arguments):
// n = n_img + the padded caption length <= the bucket (ZI_BUCKET rows), and
// each kernel's grid extent is ceil(count / its row block), computed in the
// program. So one compiled program serves every image size and prompt that
// fit the bucket. The caption (embedded and through the context refiner),
// the RoPE tables and the per-step vectors are computed outside (engine.py).
//
//   zimage_graph [-o FILE] [--layers N] [--refiners N] [--print]
//
// The graph's arguments are engine.SHARED_NAMES, then engine.LAYER_NAMES for
// each block (refiners first), in that order; the result is the model output
// [S, 256] (columns 0..63 of the image rows, the patchified velocity).
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

#include "zimage_rows.h"
#include "attn.tuda.h"
#include "gemm_embed.tuda.h"
#include "gemm_ff13.tuda.h"
#include "gemm_head.tuda.h"
#include "gemm_qkv.tuda.h"
#include "ln_mod.tuda.h"
#include "merge_rows.tuda.h"
#include "qk_headnorm_rope.tuda.h"
#include "rms_mod.tuda.h"
#if ZI_FUSE_RES_BUILD
#include "gemm_ff2_res.tuda.h"
#include "gemm_ff2_res_mod.tuda.h"
#include "gemm_o_res_mod.tuda.h"
#else
#include "gemm_ff2.tuda.h"
#include "gemm_o.tuda.h"
#include "res_norm.tuda.h"
#include "res_norm_mod.tuda.h"
#endif
#include "tuda/runtime/graph.h"

namespace K = tuda_kernels;
namespace call = tuda_kernels::call;
using tuda::runtime::Graph;
using tuda::runtime::Value;

struct Layer {
  Value a1, gw1, a2, gw2, qn, kn;
  Value wqkv, sqkv, wo, so, w13, s13, w2, s2;
};

// Grid extents for one token count.
struct Extents {
  Value ew, fa_q, fa_kv, len1, qkv, o, ff13, ff2;
  Extents(Graph& g, Value n)
      : ew(g.CeilDiv(n, ROWS_EW)), fa_q(g.CeilDiv(n, ROWS_FA_Q)),
        fa_kv(g.CeilDiv(n, ROWS_FA_KV)), len1(g.Reshape(n, {1})),
        qkv(g.CeilDiv(n, ROWS_GQ)), o(g.CeilDiv(n, ROWS_GO)),
        ff13(g.CeilDiv(n, ROWS_GF)), ff2(g.CeilDiv(n, ROWS_G2)) {}
};

std::string BuildStep(int layers, int refiners) {
  Graph g("zimage_step");
  auto n = g.Input("s32", {});
  auto n_img = g.Input("s32", {});
  // Operand i of a kernel, after its leading grid extent.
  auto in = [&](const tuda::runtime::KernelDesc& k, int i) { return g.Input(k.operands[1 + i]); };
  auto latent = in(K::gemm_embed, 0);        // [S, 256] bf16
  auto cap = in(K::merge_rows, 2);           // [S, C] bf16, rows n_img..n used
  auto cos_t = in(K::qk_headnorm_rope, 4);   // [S, 128] f32
  auto sin_t = in(K::qk_headnorm_rope, 5);
  auto had = in(K::gemm_qkv, 3);             // [256, 256] bf16
  auto we = in(K::gemm_embed, 1), se = in(K::gemm_embed, 2), be = in(K::gemm_embed, 4);
  auto wh = in(K::gemm_head, 1), sh = in(K::gemm_head, 2), bh = in(K::gemm_head, 4);
  auto vec = [&] { return in(K::rms_mod, 1); };  // f32 [1, C]
  auto a_final = vec(), b_final = vec();
  std::vector<Layer> ls;
  for (int l = 0; l < refiners + layers; ++l) {
    Layer L;
    L.a1 = vec(), L.gw1 = vec(), L.a2 = vec(), L.gw2 = vec();
    L.qn = in(K::qk_headnorm_rope, 2), L.kn = in(K::qk_headnorm_rope, 3);
    L.wqkv = in(K::gemm_qkv, 1), L.sqkv = in(K::gemm_qkv, 2);
#if ZI_FUSE_RES_BUILD
    L.wo = in(K::gemm_o_res_mod, 1), L.so = in(K::gemm_o_res_mod, 2);
#else
    L.wo = in(K::gemm_o, 1), L.so = in(K::gemm_o, 2);
#endif
    L.w13 = in(K::gemm_ff13, 1), L.s13 = in(K::gemm_ff13, 2);
#if ZI_FUSE_RES_BUILD
    L.w2 = in(K::gemm_ff2_res_mod, 1), L.s2 = in(K::gemm_ff2_res_mod, 2);
#else
    L.w2 = in(K::gemm_ff2, 1), L.s2 = in(K::gemm_ff2, 2);
#endif
    ls.push_back(L);
  }

  Extents ei(g, n_img), ea(g, n);
  Value x = call::gemm_embed(g, g.CeilDiv(n_img, ROWS_GE), latent, we, se, had, be);
  Value m;
  for (int l = 0; l < refiners + layers; ++l) {
    const Layer& L = ls[l];
    const Extents& e = l < refiners ? ei : ea;
    if (l == refiners) x = call::merge_rows(g, ea.ew, g.Reshape(n_img, {1}), x, cap);
    if (l == 0 || l == refiners) m = call::rms_mod(g, e.ew, x, L.a1);
    auto qkv = call::gemm_qkv(g, e.qkv, m, L.wqkv, L.sqkv, had);
    auto [q, k] = call::qk_headnorm_rope(g, e.ew, qkv, qkv, L.qn, L.kn, cos_t, sin_t);
    auto att = call::attn(g, e.fa_q, e.fa_kv, e.len1, q, k, qkv);
#if ZI_FUSE_RES_BUILD
    auto [x1, m1] = call::gemm_o_res_mod(g, e.o, att, L.wo, L.so, had, x, L.gw1, L.a2);
    auto h = call::gemm_ff13(g, e.ff13, m1, L.w13, L.s13, had);
    bool last = l == refiners - 1 || l == refiners + layers - 1;
    if (last) {
      x = call::gemm_ff2_res(g, e.ff2, h, L.w2, L.s2, had, x1, L.gw2);
    } else {
      auto [x2, m2] =
          call::gemm_ff2_res_mod(g, e.ff2, h, L.w2, L.s2, had, x1, L.gw2, ls[l + 1].a1);
      x = x2, m = m2;
    }
#else
    auto o = call::gemm_o(g, e.o, att, L.wo, L.so, had);
    auto [x1, m1] = call::res_norm_mod(g, e.ew, x, o, L.gw1, L.a2);
    auto h = call::gemm_ff13(g, e.ff13, m1, L.w13, L.s13, had);
    auto f = call::gemm_ff2(g, e.ff2, h, L.w2, L.s2, had);
    bool last = l == refiners - 1 || l == refiners + layers - 1;
    if (last) {
      x = call::res_norm(g, e.ew, x1, f, L.gw2);
    } else {
      auto [x2, m2] = call::res_norm_mod(g, e.ew, x1, f, L.gw2, ls[l + 1].a1);
      x = x2, m = m2;
    }
#endif
  }
  auto mf = call::ln_mod(g, ei.ew, x, a_final, b_final);
  g.Output(call::gemm_head(g, g.CeilDiv(n_img, ROWS_GH), mf, wh, sh, had, bh));
  return g.ToStableHlo();
}

int main(int argc, char** argv) {
  std::string out = "zimage_step.stablehlo.mlir";
  bool print = false;
  int layers = 30, refiners = 2;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-o" && i + 1 < argc) out = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
    else if (a == "--refiners" && i + 1 < argc) refiners = std::atoi(argv[++i]);
    else if (a == "--print") print = true;
    else {
      std::cerr << "usage: zimage_graph [-o FILE] [--layers N] [--refiners N] [--print]\n";
      return 2;
    }
  }
  if (layers < 1 || refiners < 1) {
    std::cerr << "--layers and --refiners must be >= 1\n";
    return 2;
  }
  std::string program = BuildStep(layers, refiners);
  if (print) {
    std::cout << std::regex_replace(program, std::regex("\\\\\"body\\\\\": \\\\\"[^\\\\]*\\\\\""),
                                    "\\\"body\\\": \\\"...\\\"");
    return 0;
  }
  std::ofstream(out) << program;
  std::cout << "wrote " << out << " (" << program.size() << " bytes, " << refiners
            << " refiner + " << layers << " blocks)\n";
  return 0;
}
