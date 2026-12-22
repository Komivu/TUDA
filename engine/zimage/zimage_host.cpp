// Pure-C++ multi-step denoising CLI for Z-Image-Turbo (no Python, no JAX).
//
// Builds a single StableHLO module that fuses:
//   * per-step sinusoidal timestep embedding + 2-layer MLP + batched adaLN
//     modulation folding (matching engine.py make_step_vectors),
//   * all TUDA W8A8 ConvRot / attention / norm kernels (static or ZI_FUSE_RES=1),
//   * in-place donated-buffer FlowMatch Euler update (latent += (s'-s)*(-out)).
//
// Usage:
//   zimage_host --print-mlir [--layers N] [--refiners N] [--t-hidden H]
//   zimage_host --weights packed.safetensors --out latent_out.safetensors
//               [--inputs cond.safetensors] [--plugin /path/to/libtpu.so]
//               [--cache DIR] [--size WxH] [--steps 8] [--seed 42]
//               [--layers 30] [--refiners 2]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <regex>
#include <stdexcept>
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
#include "tuda/runtime/pjrt.h"
#include "tuda/runtime/safetensors.h"

namespace K = tuda_kernels;
namespace call = tuda_kernels::call;
using tuda::runtime::Graph;
using tuda::runtime::SafeTensorsFile;
using tuda::runtime::SafeTensorWrite;
using tuda::runtime::Value;

namespace {

constexpr int64_t kAdalnDim = 256;
constexpr int64_t kPatchCols = 256;
constexpr int64_t kInChannels = 16;
constexpr int64_t kPatch = 2;
constexpr double kRopeTheta = 256.0;
constexpr int kAxesDims[3] = {32, 48, 48};

struct LayerWeights {
  Value qn, kn, wqkv, sqkv, wo, so, w13, s13, w2, s2;
};

struct Extents {
  Value ew, fa_q, fa_kv, len1, qkv, o, ff13, ff2;
  Extents(Graph& g, Value n)
      : ew(g.CeilDiv(n, ROWS_EW)), fa_q(g.CeilDiv(n, ROWS_FA_Q)),
        fa_kv(g.CeilDiv(n, ROWS_FA_KV)), len1(g.Reshape(n, {1})),
        qkv(g.CeilDiv(n, ROWS_GQ)), o(g.CeilDiv(n, ROWS_GO)),
        ff13(g.CeilDiv(n, ROWS_GF)), ff2(g.CeilDiv(n, ROWS_G2)) {}
};

Value SiluBf16(Graph& g, const Value& x_bf16) {
  Value xf = g.Convert(x_bf16, "f32");
  return g.Convert(g.Multiply(xf, g.Logistic(xf)), "bf16");
}

std::string BuildDenoiseStep(int layers, int refiners, int64_t t_hidden) {
  const int64_t S = K::gemm_embed.operands[1].dims[0];
  const int64_t C = K::rms_mod.operands[1].dims[1];
  const int64_t L = int64_t(refiners + layers);

  Graph g("zimage_denoise_step");
  // Dynamic scalars & donated latent state.
  Value n = g.Input("s32", {});
  Value n_img = g.Input("s32", {});
  Value t = g.Input("f32", {});
  Value step_delta = g.Input("f32", {});  // sigma_next - sigma (<= 0)
  Value latent_f32 = g.Input("f32", {S, kPatchCols});

  auto in = [&](const tuda::runtime::KernelDesc& k, int i) { return g.Input(k.operands[1 + i]); };
  Value cap = in(K::merge_rows, 2);         // bf16[S, C]
  Value cos_t = in(K::qk_headnorm_rope, 4); // f32[S, 128]
  Value sin_t = in(K::qk_headnorm_rope, 5); // f32[S, 128]
  Value had = in(K::gemm_qkv, 3);           // bf16[256, 256]
  Value we = in(K::gemm_embed, 1), se = in(K::gemm_embed, 2), be = in(K::gemm_embed, 4);
  Value wh = in(K::gemm_head, 1), sh = in(K::gemm_head, 2), bh = in(K::gemm_head, 4);
  Value b_final = in(K::rms_mod, 1);        // f32[1, C]

  // Conditioning parameters (evaluated inside the compiled XLA graph).
  Value t_mlp0_w = g.Input("bf16", {t_hidden, kAdalnDim});
  Value t_mlp0_b = g.Input("bf16", {t_hidden});
  Value t_mlp2_w = g.Input("bf16", {kAdalnDim, t_hidden});
  Value t_mlp2_b = g.Input("bf16", {kAdalnDim});
  Value mod_w = g.Input("bf16", {L, 4 * C, kAdalnDim});
  Value mod_b = g.Input("bf16", {L, 4 * C});
  Value norms = g.Input("f32", {L, 4, C});
  Value final_mod_w = g.Input("bf16", {C, kAdalnDim});
  Value final_mod_b = g.Input("bf16", {C});

  std::vector<LayerWeights> ls;
  ls.reserve(size_t(L));
  for (int l = 0; l < L; ++l) {
    LayerWeights W;
    W.qn = in(K::qk_headnorm_rope, 2), W.kn = in(K::qk_headnorm_rope, 3);
    W.wqkv = in(K::gemm_qkv, 1), W.sqkv = in(K::gemm_qkv, 2);
#if ZI_FUSE_RES_BUILD
    W.wo = in(K::gemm_o_res_mod, 1), W.so = in(K::gemm_o_res_mod, 2);
#else
    W.wo = in(K::gemm_o, 1), W.so = in(K::gemm_o, 2);
#endif
    W.w13 = in(K::gemm_ff13, 1), W.s13 = in(K::gemm_ff13, 2);
#if ZI_FUSE_RES_BUILD
    W.w2 = in(K::gemm_ff2_res_mod, 1), W.s2 = in(K::gemm_ff2_res_mod, 2);
#else
    W.w2 = in(K::gemm_ff2, 1), W.s2 = in(K::gemm_ff2, 2);
#endif
    ls.push_back(W);
  }

  // 1. Timestep sinusoidal embedding + MLP + batched adaLN vector folding.
  const int64_t half = kAdalnDim / 2;
  const size_t nHalf = static_cast<size_t>(half);
  std::vector<float> freqs(nHalf);
  for (int64_t i = 0; i < half; ++i)
    freqs[size_t(i)] = float(std::exp(-std::log(10000.0) * double(i) / double(half)));
  Value t_scaled = g.Multiply(t, g.FloatConstant(1000.0f));
  Value ang = g.Multiply(g.BroadcastInDim(t_scaled, {half}, {}), g.FloatConstant1D(freqs));
  Value emb = g.Reshape(g.Convert(g.Concatenate({g.Cosine(ang), g.Sine(ang)}, 0), "bf16"),
                        {1, kAdalnDim});
  Value h0_f = g.Add(g.DotGeneral(emb, t_mlp0_w, {}, {}, {1}, {1}, "f32"),
                     g.BroadcastInDim(g.Convert(t_mlp0_b, "f32"), {1, t_hidden}, {1}));
  Value h0 = SiluBf16(g, g.Convert(h0_f, "bf16"));
  Value adaln_2d = g.Convert(
      g.Add(g.DotGeneral(h0, t_mlp2_w, {}, {}, {1}, {1}, "f32"),
            g.BroadcastInDim(g.Convert(t_mlp2_b, "f32"), {1, kAdalnDim}, {1})),
      "bf16");
  Value adaln = g.Reshape(adaln_2d, {kAdalnDim});
  Value mod_bf = g.Convert(
      g.Add(g.DotGeneral(mod_w, adaln, {}, {}, {2}, {0}, "f32"), g.Convert(mod_b, "f32")),
      "bf16");
  Value one_bf = g.BroadcastInDim(g.Convert(g.FloatConstant(1.0f), "bf16"), {1, C}, {});

  const size_t nL = static_cast<size_t>(L);
  std::vector<Value> a1(nL), gw1(nL), a2(nL), gw2(nL);
  for (int64_t l = 0; l < L; ++l) {
    Value s_msa = g.Slice(mod_bf, {l, 0}, {l + 1, C});
    Value g_msa = g.Slice(mod_bf, {l, C}, {l + 1, 2 * C});
    Value s_mlp = g.Slice(mod_bf, {l, 2 * C}, {l + 1, 3 * C});
    Value g_mlp = g.Slice(mod_bf, {l, 3 * C}, {l + 1, 4 * C});
    Value n0 = g.Reshape(g.Slice(norms, {l, 0, 0}, {l + 1, 1, C}), {1, C});
    Value n1 = g.Reshape(g.Slice(norms, {l, 1, 0}, {l + 1, 2, C}), {1, C});
    Value n2 = g.Reshape(g.Slice(norms, {l, 2, 0}, {l + 1, 3, C}), {1, C});
    Value n3 = g.Reshape(g.Slice(norms, {l, 3, 0}, {l + 1, 4, C}), {1, C});
    a1[size_t(l)] = g.Multiply(n0, g.Convert(g.Add(one_bf, s_msa), "f32"));
    gw1[size_t(l)] = g.Multiply(g.Convert(g.Tanh(g_msa), "f32"), n1);
    a2[size_t(l)] = g.Multiply(n2, g.Convert(g.Add(one_bf, s_mlp), "f32"));
    gw2[size_t(l)] = g.Multiply(g.Convert(g.Tanh(g_mlp), "f32"), n3);
  }
  Value fl_bf = g.Convert(
      g.Add(g.DotGeneral(SiluBf16(g, adaln_2d), final_mod_w, {}, {}, {1}, {1}, "f32"),
            g.BroadcastInDim(g.Convert(final_mod_b, "f32"), {1, C}, {1})),
      "bf16");
  Value a_final = g.Convert(g.Add(one_bf, fl_bf), "f32");

  // 2. DiT forward pass (TUDA kernels).
  Extents ei(g, n_img), ea(g, n);
  Value latent_bf = g.Convert(latent_f32, "bf16");
  Value x = call::gemm_embed(g, g.CeilDiv(n_img, ROWS_GE), latent_bf, we, se, had, be);
  Value m;
  for (int l = 0; l < L; ++l) {
    const LayerWeights& W = ls[size_t(l)];
    const Extents& e = l < refiners ? ei : ea;
    if (l == refiners) x = call::merge_rows(g, ea.ew, g.Reshape(n_img, {1}), x, cap);
    if (l == 0 || l == refiners) m = call::rms_mod(g, e.ew, x, a1[size_t(l)]);
    auto qkv = call::gemm_qkv(g, e.qkv, m, W.wqkv, W.sqkv, had);
    auto [q, k] = call::qk_headnorm_rope(g, e.ew, qkv, qkv, W.qn, W.kn, cos_t, sin_t);
    auto att = call::attn(g, e.fa_q, e.fa_kv, e.len1, q, k, qkv);
#if ZI_FUSE_RES_BUILD
    auto [x1, m1] = call::gemm_o_res_mod(g, e.o, att, W.wo, W.so, had, x, gw1[size_t(l)], a2[size_t(l)]);
    auto h = call::gemm_ff13(g, e.ff13, m1, W.w13, W.s13, had);
    bool last = l == refiners - 1 || l == L - 1;
    if (last) {
      x = call::gemm_ff2_res(g, e.ff2, h, W.w2, W.s2, had, x1, gw2[size_t(l)]);
    } else {
      auto [x2, m2] = call::gemm_ff2_res_mod(g, e.ff2, h, W.w2, W.s2, had, x1,
                                             gw2[size_t(l)], a1[size_t(l + 1)]);
      x = x2, m = m2;
    }
#else
    auto o = call::gemm_o(g, e.o, att, W.wo, W.so, had);
    auto [x1, m1] = call::res_norm_mod(g, e.ew, x, o, gw1[size_t(l)], a2[size_t(l)]);
    auto h = call::gemm_ff13(g, e.ff13, m1, W.w13, W.s13, had);
    auto f = call::gemm_ff2(g, e.ff2, h, W.w2, W.s2, had);
    bool last = l == refiners - 1 || l == L - 1;
    if (last) {
      x = call::res_norm(g, e.ew, x1, f, gw2[size_t(l)]);
    } else {
      auto [x2, m2] = call::res_norm_mod(g, e.ew, x1, f, gw2[size_t(l)], a1[size_t(l + 1)]);
      x = x2, m = m2;
    }
#endif
  }
  Value mf = call::ln_mod(g, ei.ew, x, a_final, b_final);
  Value out_bf = call::gemm_head(g, g.CeilDiv(n_img, ROWS_GH), mf, wh, sh, had, bh);

  // 3. In-place donated FlowMatch Euler update: latent += (sigma' - sigma) * (-out).
  // Slice valid patch columns (64) and pad 64..255 with zeros so unused columns stay 0.
  Value out_valid = g.Convert(g.Slice(out_bf, {0, 0}, {S, 64}), "f32");
  Value out_pad = g.BroadcastInDim(g.FloatConstant(0.0f), {S, kPatchCols - 64}, {});
  Value out_f32 = g.Concatenate({out_valid, out_pad}, 1);
  Value next_lat = g.Add(latent_f32,
                         g.Multiply(g.BroadcastInDim(step_delta, {S, kPatchCols}, {}),
                                    g.Negate(out_f32)));
  g.Output(next_lat, latent_f32);
  return g.ToStableHlo();
}

void BuildRopeTables(int64_t ht, int64_t wt, int64_t lp, int64_t S,
                     std::vector<float>* cos_out, std::vector<float>* sin_out) {
  const int64_t n_img = ht * wt;
  const int64_t n = n_img + lp;
  if (n > S) throw std::invalid_argument("image + caption tokens exceed bucket " + std::to_string(S));
  cos_out->assign(size_t(S * 128), 0.0f);
  sin_out->assign(size_t(S * 128), 0.0f);
  std::vector<double> freqs[3];
  for (int a = 0; a < 3; ++a) {
    freqs[a].resize(size_t(kAxesDims[a] / 2));
    for (int j = 0; j < kAxesDims[a] / 2; ++j)
      freqs[a][size_t(j)] = 1.0 / std::pow(kRopeTheta, double(2 * j) / double(kAxesDims[a]));
  }
  auto fill_row = [&](int64_t row, int64_t p0, int64_t p1, int64_t p2) {
    int64_t pos[3] = {p0, p1, p2};
    int64_t col = 0;
    for (int a = 0; a < 3; ++a) {
      for (int j = 0; j < kAxesDims[a] / 2; ++j) {
        float ang = float(double(pos[a]) * freqs[a][size_t(j)]);
        float c = std::cos(ang);
        float s = std::sin(ang);
        (*cos_out)[size_t(row * 128 + col)] = c;
        (*cos_out)[size_t(row * 128 + col + 1)] = c;
        (*sin_out)[size_t(row * 128 + col)] = -s;
        (*sin_out)[size_t(row * 128 + col + 1)] = s;
        col += 2;
      }
    }
  };
  for (int64_t r = 0; r < n_img; ++r)
    fill_row(r, lp + 1, r / wt, r % wt);
  for (int64_t i = 0; i < lp; ++i)
    fill_row(n_img + i, 1 + i, 0, 0);
}

std::vector<float> Patchify(const float* lat, int64_t h, int64_t w, int64_t S) {
  int64_t ht = h / kPatch, wt = w / kPatch;
  std::vector<float> rows(size_t(S * kPatchCols), 0.0f);
  for (int64_t ty = 0; ty < ht; ++ty) {
    for (int64_t tx = 0; tx < wt; ++tx) {
      int64_t row = ty * wt + tx;
      for (int64_t ph = 0; ph < kPatch; ++ph) {
        for (int64_t pw = 0; pw < kPatch; ++pw) {
          for (int64_t c = 0; c < kInChannels; ++c) {
            int64_t col = (ph * kPatch + pw) * kInChannels + c;
            int64_t src = (c * h + ty * kPatch + ph) * w + (tx * kPatch + pw);
            rows[size_t(row * kPatchCols + col)] = lat[size_t(src)];
          }
        }
      }
    }
  }
  return rows;
}

std::vector<float> Unpatchify(const float* rows, int64_t h, int64_t w) {
  int64_t ht = h / kPatch, wt = w / kPatch;
  std::vector<float> lat(size_t(kInChannels * h * w), 0.0f);
  for (int64_t ty = 0; ty < ht; ++ty) {
    for (int64_t tx = 0; tx < wt; ++tx) {
      int64_t row = ty * wt + tx;
      for (int64_t ph = 0; ph < kPatch; ++ph) {
        for (int64_t pw = 0; pw < kPatch; ++pw) {
          for (int64_t c = 0; c < kInChannels; ++c) {
            int64_t col = (ph * kPatch + pw) * kInChannels + c;
            int64_t dst = (c * h + ty * kPatch + ph) * w + (tx * kPatch + pw);
            lat[size_t(dst)] = rows[size_t(row * kPatchCols + col)];
          }
        }
      }
    }
  }
  return lat;
}

std::vector<float> FlowMatchSigmas(int steps, float shift = 3.0f) {
  std::vector<float> s(size_t(steps + 1), 0.0f);
  for (int i = 0; i < steps; ++i) {
    float lin = steps == 1 ? 1.0f : float(1.0 - (1.0 - 1.0 / double(steps)) * double(i) / double(steps - 1));
    s[size_t(i)] = (shift * lin) / (1.0f + (shift - 1.0f) * lin);
  }
  return s;
}

void Usage() {
  std::cerr << "usage:\n"
               "  zimage_host --print-mlir [--layers N] [--refiners N] [--t-hidden H]\n"
               "  zimage_host --weights packed.safetensors --out latent.safetensors\n"
               "              [--inputs cond.safetensors] [--plugin libtpu.so]\n"
               "              [--cache DIR] [--size WxH] [--steps 8] [--seed 42]\n"
               "              [--layers 30] [--refiners 2]\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    bool print_mlir = false;
    int layers = 30, refiners = 2, steps = 8, seed = 42;
    int64_t t_hidden = 1024;
    std::string weights_path, inputs_path, out_path, plugin_path, cache_dir;
    std::string size = "1024x1024";
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
        return argv[++i];
      };
      if (a == "--print-mlir") print_mlir = true;
      else if (a == "--weights") weights_path = next();
      else if (a == "--inputs") inputs_path = next();
      else if (a == "--out") out_path = next();
      else if (a == "--plugin") plugin_path = next();
      else if (a == "--cache") cache_dir = next();
      else if (a == "--size") size = next();
      else if (a == "--steps") steps = std::atoi(next().c_str());
      else if (a == "--seed") seed = std::atoi(next().c_str());
      else if (a == "--layers") layers = std::atoi(next().c_str());
      else if (a == "--refiners") refiners = std::atoi(next().c_str());
      else if (a == "--t-hidden") t_hidden = std::atoll(next().c_str());
      else { Usage(); return 2; }
    }
    if (layers < 1 || refiners < 1 || steps < 1 || t_hidden < 1) {
      Usage();
      return 2;
    }
    if (print_mlir) {
      std::string prog = BuildDenoiseStep(layers, refiners, t_hidden);
      std::cout << std::regex_replace(prog, std::regex("\\\\\"body\\\\\": \\\\\"[^\\\\]*\\\\\""),
                                      "\\\"body\\\": \\\"...\\\"");
      return 0;
    }
    if (weights_path.empty() || out_path.empty()) {
      Usage();
      return 2;
    }
    if (plugin_path.empty()) {
      const char* env = std::getenv("TUDA_PJRT_PLUGIN");
      if (env && *env) plugin_path = env;
      else throw std::invalid_argument("pass --plugin /path/to/libtpu.so or set TUDA_PJRT_PLUGIN");
    }
    size_t xpos = size.find('x');
    if (xpos == std::string::npos) throw std::invalid_argument("bad --size " + size);
    int64_t W = std::atoll(size.substr(0, xpos).c_str());
    int64_t H = std::atoll(size.substr(xpos + 1).c_str());
    int64_t h_lat = H / 8, w_lat = W / 8;
    int64_t ht = H / 16, wt = W / 16;
    int64_t n_img = ht * wt;

    const int64_t S = K::gemm_embed.operands[1].dims[0];
    const int64_t C = K::rms_mod.operands[1].dims[1];

    SafeTensorsFile wf = SafeTensorsFile::Open(weights_path);
#ifdef ROWS_GF_BN
    if (auto it = wf.Metadata().find("ff13_block"); it != wf.Metadata().end() && !it->second.empty()) {
      int packed_ff13 = std::stoi(it->second);
      if (packed_ff13 != ROWS_GF_BN) {
        throw std::runtime_error("packed weights ff13_block (" + std::to_string(packed_ff13) +
                                 ") does not match compiled ROWS_GF_BN (" +
                                 std::to_string(ROWS_GF_BN) + "); repack weights for this build");
      }
    }
#endif
    t_hidden = wf.Get("t_embedder.mlp.0.weight").shape[0];
    std::string prog = BuildDenoiseStep(layers, refiners, t_hidden);

    auto plugin = tuda::pjrt::Plugin::Load(plugin_path);
    auto client = tuda::pjrt::Client::Create(plugin);
    auto ms_since = [](std::chrono::steady_clock::time_point t0) {
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    auto tc0 = std::chrono::steady_clock::now();
    bool cache_hit = false;
    auto exe = cache_dir.empty()
                   ? client.Compile(prog)
                   : client.CompileCached(prog, cache_dir,
                                          tuda::pjrt::CompileOptions{}.Serialize(), "mlir",
                                          &cache_hit);
    std::cout << (cache_dir.empty() ? "compiled"
                                    : cache_hit ? "loaded from cache" : "compiled and cached")
              << " in " << ms_since(tc0) << " ms\n";

    // Load caption & initial latent from optional --inputs safetensors.
    int64_t lp = 64;
    std::vector<uint16_t> cap_rows(size_t(S * C), 0);
    std::vector<float> lat0(size_t(kInChannels * h_lat * w_lat), 0.0f);
    if (!inputs_path.empty()) {
      SafeTensorsFile inf = SafeTensorsFile::Open(inputs_path);
      if (inf.Has("cap")) {
        const auto& ci = inf.Get("cap");
        if (ci.dtype != "BF16" || ci.shape.size() != 2 || ci.shape[1] != C)
          throw std::runtime_error("inputs.cap must be BF16[lp, C]");
        lp = ci.shape[0];
        if (n_img + lp > S) throw std::runtime_error("n_img + lp exceeds bucket S");
        std::memcpy(cap_rows.data() + size_t(n_img * C), inf.DataPtr("cap"), ci.data_size);
      }
      if (inf.Has("latent0")) {
        const auto& li = inf.Get("latent0");
        if (li.dtype != "F32" || li.data_size != lat0.size() * sizeof(float))
          throw std::runtime_error("inputs.latent0 shape/dtype mismatch");
        std::memcpy(lat0.data(), inf.DataPtr("latent0"), li.data_size);
      } else {
        std::mt19937 rng(static_cast<uint32_t>(seed));
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (float& v : lat0) v = dist(rng);
      }
    } else {
      std::mt19937 rng(static_cast<uint32_t>(seed));
      std::normal_distribution<float> dist(0.0f, 1.0f);
      for (float& v : lat0) v = dist(rng);
    }

    int32_t n_val = int32_t(n_img + lp);
    int32_t n_img_val = int32_t(n_img);
    std::vector<float> cos_tab, sin_tab;
    BuildRopeTables(ht, wt, lp, S, &cos_tab, &sin_tab);
    std::vector<float> lat_rows = Patchify(lat0.data(), h_lat, w_lat, S);

    // Stage all invariant buffers on TPU once.
    std::vector<tuda::pjrt::Buffer> bufs;
    bufs.push_back(client.FromHost(&n_val, PJRT_Buffer_Type_S32, {}));
    bufs.push_back(client.FromHost(&n_img_val, PJRT_Buffer_Type_S32, {}));
    tuda::pjrt::Buffer lat_buf = client.FromHost(lat_rows.data(), PJRT_Buffer_Type_F32, {S, kPatchCols});
    bufs.push_back(client.FromHost(cap_rows.data(), PJRT_Buffer_Type_BF16, {S, C}));
    bufs.push_back(client.FromHost(cos_tab.data(), PJRT_Buffer_Type_F32, {S, 128}));
    bufs.push_back(client.FromHost(sin_tab.data(), PJRT_Buffer_Type_F32, {S, 128}));
    for (const char* k : {"had", "we", "se", "be", "wh", "sh", "bh", "b_final",
                          "t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias",
                          "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias",
                          "mod_w", "mod_b", "norms",
                          "all_final_layer.2-1.adaLN_modulation.1.weight",
                          "all_final_layer.2-1.adaLN_modulation.1.bias"}) {
      bufs.push_back(wf.ToDevice(client, k));
    }
    for (int l = 0; l < refiners + layers; ++l) {
      std::string pre = "blocks." + std::to_string(l) + ".";
      for (const char* k : {"qn", "kn", "wqkv", "sqkv", "wo", "so", "w13", "s13", "w2", "s2"})
        bufs.push_back(wf.ToDevice(client, pre + k));
    }

    // Build pointer table matching BuildDenoiseStep argument order.
    std::vector<float> sig = FlowMatchSigmas(steps);
    std::vector<double> step_ms;
    step_ms.reserve(static_cast<size_t>(steps));
    for (int s = 0; s < steps; ++s) {
      float t_val = (1000.0f - sig[size_t(s)] * 1000.0f) / 1000.0f;
      float delta_val = sig[size_t(s + 1)] - sig[size_t(s)];
      tuda::pjrt::Buffer t_buf = client.FromHost(&t_val, PJRT_Buffer_Type_F32, {});
      tuda::pjrt::Buffer d_buf = client.FromHost(&delta_val, PJRT_Buffer_Type_F32, {});
      std::vector<const tuda::pjrt::Buffer*> args;
      args.reserve(bufs.size() + 3);
      args.push_back(&bufs[0]);
      args.push_back(&bufs[1]);
      args.push_back(&t_buf);
      args.push_back(&d_buf);
      args.push_back(&lat_buf);
      for (size_t i = 2; i < bufs.size(); ++i) args.push_back(&bufs[i]);
      uintptr_t prev_ptr = s == 0 ? lat_buf.DevicePointer() : 0;
      auto ts0 = std::chrono::steady_clock::now();
      auto outs = exe.Execute(args);
      if (s == 0) {
        bool donated = lat_buf.IsDeleted();
        bool same_mem = outs[0].DevicePointer() == prev_ptr;
        std::cout << "step 0 donation: donated=" << (donated ? "yes" : "no")
                  << " same_memory=" << (same_mem ? "yes" : "no") << "\n";
      }
      double dt = ms_since(ts0);
      step_ms.push_back(dt);
      std::cout << "  step " << s << ": " << dt << " ms\n";
      lat_buf = std::move(outs[0]);
    }
    if (!step_ms.empty()) {
      std::vector<double> sorted = step_ms;
      std::sort(sorted.begin(), sorted.end());
      double med = sorted[sorted.size() / 2];
      std::cout << "median step: " << med << " ms\n";
    }

    std::vector<float> out_rows = lat_buf.ToHostAs<float>();
    std::vector<float> out_lat = Unpatchify(out_rows.data(), h_lat, w_lat);
    std::vector<SafeTensorWrite> save = {
        {"latent", "F32", {kInChannels, h_lat, w_lat}, out_lat.data(),
         out_lat.size() * sizeof(float)},
    };
    tuda::runtime::SaveSafeTensors(out_path, save,
                                   {{"size", size}, {"steps", std::to_string(steps)}});
    std::cout << "wrote " << out_path << " (" << steps << " steps, " << size << ")\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "zimage_host error: " << e.what() << "\n";
    return 1;
  }
}
