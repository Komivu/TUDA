#!/usr/bin/env python3
"""Part-1 CPU smoke test for the unified tuda-engine binary (no LLVM/TPU needed).

Packs minimal synthetic StableHLO bundles with tuda-pack, then checks:
  - `tuda-engine dit-block --bundle ... --dyn --print-mlir`
  - `tuda-engine zimage --bundle ... --fuse-res --print-mlir --layers 1 --refiners 1`
  - `tuda-engine wan --bundle ... --print-mlir --layers 2`
  - `tuda-engine dit-block --bundle ... --bench --warmup 0 --iters 0 --cache ... --plugin mock_pjrt`
    (verifying PJRT compile + disk cache hit on the second call)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile


def pack_kernel(tuda_pack, body, out_path, name, operands, results):
  cmd = [tuda_pack, "--kernel-name", name, "--body", body, "--mosaic-version", "15"]
  for op in operands:
    cmd += ["--operand", op]
  for r in results:
    cmd += ["--result", r]
  cmd += ["-o", out_path]
  subprocess.run(cmd, check=True)


def main():
  if len(sys.argv) != 4:
    raise SystemExit("usage: test_tuda_engine_mock.py TUDA_ENGINE TUDA_PACK MOCK_PJRT")
  engine, tuda_pack, mock_pjrt = sys.argv[1:4]
  tmp = tempfile.mkdtemp(prefix="tuda_engine_mock_")
  try:
    body = os.path.join(tmp, "dummy.bc")
    open(body, "wb").write(b"TUDA-PLACEHOLDER")

    # 1. Synthetic dynamic DiT block bundle (S=256, H=2, C=256, Q=768, F=512, L=128)
    S, C, Q, F, L = 256, 256, 768, 512, 128
    bdir = os.path.join(tmp, "blk")
    os.makedirs(bdir)
    bfSC, bfSQ, bfLC = f"bf16[{S},{C}]", f"bf16[{S},{Q}]", f"bf16[{L},{C}]"
    f1C, bS128 = f"f32[1,{C}]", f"bf16[{S},128]"
    pack_kernel(tuda_pack, body, f"{bdir}/ln_mod.stablehlo.mlir", "ln_mod",
                ["s32[]", bfSC, f1C, f1C], [bfSC])
    pack_kernel(tuda_pack, body, f"{bdir}/qk_norm_rope.stablehlo.mlir", "qk_norm_rope",
                ["s32[]", bfSQ, bfSQ, f1C, f1C, bS128, bS128], [bfSC, bfSC])
    pack_kernel(tuda_pack, body, f"{bdir}/rms_norm.stablehlo.mlir", "rms_norm",
                ["s32[]", bfSC, f1C], [bfSC])
    pack_kernel(tuda_pack, body, f"{bdir}/attn_self.stablehlo.mlir", "attn_self",
                ["s32[]", "s32[]", "s32[1]", bfSC, bfSC, bfSQ], [bfSC])
    pack_kernel(tuda_pack, body, f"{bdir}/attn_cross.stablehlo.mlir", "attn_cross",
                ["s32[]", bfSC, bfLC, bfLC], [bfSC])

    def pgemm(name, K, N, epi):
      ops = ["s32[]", f"bf16[{S},{K}]", f"s8[{N},{K}]", f"f32[1,{N}]", "bf16[256,256]", f"f32[1,{N}]"]
      if epi == 2:
        ops += [f"bf16[{S},{N}]", f"f32[1,{N}]"]
      pack_kernel(tuda_pack, body, f"{bdir}/{name}.stablehlo.mlir", name, ops, [f"bf16[{S},{N}]"])

    pgemm("gemm_qkv", C, Q, 0)
    pgemm("gemm_o", C, C, 2)
    pgemm("gemm_q2", C, C, 0)
    pgemm("gemm_o2", C, C, 2)
    pgemm("gemm_ff1", C, F, 1)
    pgemm("gemm_ff2", F, C, 2)
    json.dump({
        "bucket": S, "heads": 2, "text_len": L, "ffn": F, "dyn": 1,
        "rows": {"ln": 128, "fa_q": 128, "fa_kv": 128, "fa2_q": 128,
                 "gqkv": 128, "go": 128, "gff1": 128, "gff2": 128},
    }, open(f"{bdir}/block_build.json", "w"))

    p1 = subprocess.run([engine, "dit-block", "--bundle", bdir, "--print-mlir"],
                        capture_output=True, text=True, check=True)
    assert "module @dit_block_dyn" in p1.stdout
    assert 'kernel_name = "attn_self"' in p1.stdout
    assert 'kernel_name = "gemm_ff2"' in p1.stdout

    # PJRT compile + cache hit via mock plugin.
    cdir = os.path.join(tmp, "pjrt_cache")
    b1 = subprocess.run([engine, "dit-block", "--bundle", bdir, "--bench",
                         "--warmup", "0", "--iters", "0", "--cache", cdir,
                         "--plugin", mock_pjrt],
                        capture_output=True, text=True, check=True)
    j1 = json.loads(b1.stdout.strip().splitlines()[-1])
    assert j1["model"] == "dit-block" and j1["cache_hit"] is False, j1
    b2 = subprocess.run([engine, "dit-block", "--bundle", bdir, "--bench",
                         "--warmup", "0", "--iters", "0", "--cache", cdir,
                         "--plugin", mock_pjrt],
                        capture_output=True, text=True, check=True)
    j2 = json.loads(b2.stdout.strip().splitlines()[-1])
    assert j2["cache_hit"] is True, j2

    # 2. Synthetic fused Z-Image bundle (S=256, H=2, C=256, Q=768, F=512, P=256)
    zdir = os.path.join(tmp, "zi")
    os.makedirs(zdir)
    P = 256
    fS128 = f"f32[{S},128]"
    bfSP, bfSF, s8CF = f"bf16[{S},{P}]", f"bf16[{S},{F}]", f"s8[{C},{F}]"
    pack_kernel(tuda_pack, body, f"{zdir}/rms_mod.stablehlo.mlir", "rms_mod",
                ["s32[]", bfSC, f1C], [bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/ln_mod.stablehlo.mlir", "ln_mod",
                ["s32[]", bfSC, f1C, f1C], [bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/merge_rows.stablehlo.mlir", "merge_rows",
                ["s32[]", "s32[1]", bfSC, bfSC], [bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/qk_headnorm_rope.stablehlo.mlir", "qk_headnorm_rope",
                ["s32[]", bfSQ, bfSQ, "f32[1,128]", "f32[1,128]", fS128, fS128], [bfSC, bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/attn.stablehlo.mlir", "attn",
                ["s32[]", "s32[]", "s32[1]", bfSC, bfSC, bfSQ], [bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/gemm_embed.stablehlo.mlir", "gemm_embed",
                ["s32[]", bfSP, f"s8[{C},{P}]", f1C, "bf16[256,256]", f1C], [bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/gemm_head.stablehlo.mlir", "gemm_head",
                ["s32[]", bfSC, f"s8[{P},{C}]", f"f32[1,{P}]", "bf16[256,256]", f"f32[1,{P}]"], [bfSP])
    pack_kernel(tuda_pack, body, f"{zdir}/gemm_qkv.stablehlo.mlir", "gemm_qkv",
                ["s32[]", bfSC, f"s8[{Q},{C}]", f"f32[1,{Q}]", "bf16[256,256]"], [bfSQ])
    pack_kernel(tuda_pack, body, f"{zdir}/gemm_ff13.stablehlo.mlir", "gemm_ff13",
                ["s32[]", bfSC, f"s8[{2*F},{C}]", f"f32[1,{2*F}]", "bf16[256,256]"], [bfSF])
    pack_kernel(tuda_pack, body, f"{zdir}/gemm_o_res_mod.stablehlo.mlir", "gemm_o_res_mod",
                ["s32[]", bfSC, f"s8[{C},{C}]", f1C, "bf16[256,256]", bfSC, f1C, f1C], [bfSC, bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/gemm_ff2_res_mod.stablehlo.mlir", "gemm_ff2_res_mod",
                ["s32[]", bfSF, s8CF, f1C, "bf16[256,256]", bfSC, f1C, f1C], [bfSC, bfSC])
    pack_kernel(tuda_pack, body, f"{zdir}/gemm_ff2_res.stablehlo.mlir", "gemm_ff2_res",
                ["s32[]", bfSF, s8CF, f1C, "bf16[256,256]", bfSC, f1C], [bfSC])
    json.dump({
        "bucket": S, "heads": 2, "ffn": F, "ff13_block": 256, "fuse_res": 1,
        "rows": {"ew": 128, "fa_q": 128, "fa_kv": 128, "embed": 128,
                 "qkv": 128, "o": 128, "ff13": 128, "ff2": 128, "head": 128},
    }, open(f"{zdir}/zimage_build.json", "w"))

    p2 = subprocess.run([engine, "zimage", "--bundle", zdir, "--layers", "1",
                         "--refiners", "1", "--t-hidden", "64", "--print-mlir"],
                        capture_output=True, text=True, check=True)
    assert "module @zimage_denoise_step" in p2.stdout
    assert "tf.aliasing_output = 0 : i32" in p2.stdout
    assert 'kernel_name = "gemm_o_res_mod"' in p2.stdout
    assert 'kernel_name = "gemm_ff2_res"' in p2.stdout

    # A donated latent cannot be reused for independent in-flight requests.
    conflict = subprocess.run([engine, "zimage", "--bundle", zdir, "--layers", "1",
                               "--refiners", "1", "--t-hidden", "64", "--bench",
                               "--async-depth", "2", "--plugin", mock_pjrt],
                              capture_output=True, text=True)
    assert conflict.returncode and "donated input" in conflict.stderr, conflict.stderr

    # 3. Synthetic static Wan bundle
    wdir = os.path.join(tmp, "wan")
    os.makedirs(wdir)
    pack_kernel(tuda_pack, body, f"{wdir}/ln_mod.stablehlo.mlir", "ln_mod", [bfSC, f1C, f1C], [bfSC])
    pack_kernel(tuda_pack, body, f"{wdir}/qk_norm_rope.stablehlo.mlir", "qk_norm_rope",
                [bfSQ, bfSQ, f1C, f1C, bS128, bS128], [bfSC, bfSC])
    pack_kernel(tuda_pack, body, f"{wdir}/rms_norm.stablehlo.mlir", "rms_norm", [bfSC, f1C], [bfSC])
    pack_kernel(tuda_pack, body, f"{wdir}/attn_self.stablehlo.mlir", "attn_self", [bfSC, bfSC, bfSQ], [bfSC])
    pack_kernel(tuda_pack, body, f"{wdir}/attn_cross.stablehlo.mlir", "attn_cross", [bfSC, bfLC, bfLC], [bfSC])

    def wgemm(name, K, N, epi):
      ops = [f"bf16[{S},{K}]", f"s8[{N},{K}]", f"f32[1,{N}]", "bf16[256,256]", f"f32[1,{N}]"]
      if epi == 2:
        ops += [f"bf16[{S},{N}]", f"f32[1,{N}]"]
      pack_kernel(tuda_pack, body, f"{wdir}/{name}.stablehlo.mlir", name, ops, [f"bf16[{S},{N}]"])

    wgemm("gemm_patch", P, C, 0)
    wgemm("gemm_head", C, P, 0)
    wgemm("gemm_qkv", C, Q, 0)
    wgemm("gemm_o", C, C, 2)
    wgemm("gemm_q2", C, C, 0)
    wgemm("gemm_o2", C, C, 2)
    wgemm("gemm_ff1", C, F, 1)
    wgemm("gemm_ff2", F, C, 2)
    p3 = subprocess.run([engine, "wan", "--bundle", wdir, "--layers", "2", "--print-mlir"],
                        capture_output=True, text=True, check=True)
    assert "module @wan_model" in p3.stdout
    assert 'kernel_name = "gemm_patch"' in p3.stdout
    assert 'kernel_name = "gemm_head"' in p3.stdout

    # 4. Synthetic dit-block bundle with varlen self-attn + dual cross-attention
    vdir = os.path.join(tmp, "blk_varlen_dual")
    shutil.copytree(bdir, vdir)
    pack_kernel(tuda_pack, body, f"{vdir}/attn_self.stablehlo.mlir", "varlen_flash_attention",
                ["s32[17]", "s32[1]", bfSC, bfSC, bfSC], [bfSC])
    pack_kernel(tuda_pack, body, f"{vdir}/attn_cross.stablehlo.mlir", "attn_cross",
                ["s32[]", bfSC, f"bf16[2,{L},128]", f"bf16[2,{L},128]",
                 f"bf16[2,128,128]", f"bf16[2,128,128]"], [bfSC])
    p4 = subprocess.run([engine, "dit-block", "--bundle", vdir, "--print-mlir"],
                        capture_output=True, text=True, check=True)
    assert "module @dit_block_dyn" in p4.stdout
    assert "stablehlo.slice" in p4.stdout
    assert 'kernel_name = "varlen_flash_attention"' in p4.stdout
    assert 'kernel_name = "attn_cross"' in p4.stdout

    # 5. Standalone `tuda-engine attn --kind varlen --bundle ... --bench`
    adir = os.path.join(tmp, "attn_varlen")
    os.makedirs(adir)
    pack_kernel(tuda_pack, body, f"{adir}/varlen_flash_attention.stablehlo.mlir",
                "varlen_flash_attention", ["s32[17]", "s32[1]", bfSC, bfSC, bfSC], [bfSC])
    b5 = subprocess.run([engine, "attn", "--kind", "varlen", "--bundle", adir,
                         "--bench", "--warmup", "0", "--iters", "0",
                         "--token-count", str(S), "--plugin", mock_pjrt],
                        capture_output=True, text=True, check=True)
    j5 = json.loads(b5.stdout.strip().splitlines()[-1])
    assert j5["model"] == "attn", j5

    # The mock implements add, so exercise the generic benchmark loop with
    # that signature and inspect a separate, real dense-attention graph.
    add_dir = os.path.join(tmp, "add_bench")
    os.makedirs(add_dir)
    pack_kernel(tuda_pack, body, f"{add_dir}/add.stablehlo.mlir", "add",
                ["f32[32,128]"] * 2, ["f32[32,128]"])
    for depth in (1, 3, 16):
      result = subprocess.check_output(
          [engine, "attn", "--bundle", add_dir, "--bench", "--async-depth", str(depth),
           "--rounds", "2", "--warmup", "3", "--iters", "7", "--plugin", mock_pjrt], text=True)
      stats = json.loads(result.splitlines()[-1])
      assert stats["async_depth"] == depth and stats["sample_count"] == 2 * ((7 + depth - 1) // depth)
      assert len(stats["round_us_per_call"]) == 2
      assert stats["invocations_per_second"] > 0 and stats["p95_ms"] >= stats["median_ms"]

    compared = subprocess.check_output(
        [engine, "attn", "--bundle", add_dir, "--bench", "--async-depth", "3",
         "--compare-window", "--rounds", "6", "--warmup", "2", "--iters", "7",
         "--plugin", mock_pjrt], text=True)
    stats = json.loads(compared.splitlines()[-1])
    for mode, samples in ((stats, 18), (stats["sync"], 42), (stats["window"], 6)):
      assert mode["sample_count"] == samples and len(mode["round_us_per_call"]) == 6
    for mode in (stats, stats["window"]):
      assert mode["observed_count"] == 6 * 7 and mode["observed_p95_us"] >= mode["observed_median_us"]

    dense_dir = os.path.join(tmp, "dense_chain")
    os.makedirs(dense_dir)
    ty = "bf16[1,2,256,128]"
    pack_kernel(tuda_pack, body, f"{dense_dir}/dense.stablehlo.mlir", "dense", [ty] * 3, [ty])
    cmd = [engine, "attn", "--bundle", dense_dir]
    chain = subprocess.check_output(cmd + ["--graph-calls", "3", "--print-mlir"], text=True)
    assert chain.count("stablehlo.custom_call") == 3
    assert "(%v0, %arg1, %arg2)" in chain and "(%v1, %arg1, %arg2)" in chain and "return %v2" in chain
    for flags in (["--async-depth", "0"], ["--graph-calls", "0"], ["--rounds", "-1"],
                  ["--async-depth", "2", "--host-calls", "2"], ["--group-layers", "2"],
                  ["--compare-window"], ["--compare-window", "--async-depth", "10"],
                  ["--input-pattern", "unknown"], ["--input-pattern", "periodic"]):
      bad = subprocess.run(cmd + ["--bench", *flags], capture_output=True, text=True)
      assert bad.returncode and "error:" in bad.stderr and "plugin" not in bad.stderr, bad.stderr

    # 6. Verify engine/jit.py compile_attention_kernel dispatches all 8 kinds.
    eng_dir = os.path.dirname(os.path.abspath(__file__))
    if eng_dir not in sys.path:
      sys.path.insert(0, eng_dir)
    import jit as ejit
    calls = []
    class FakeJit:
      def compile_kernel(self, src, kname, ops, res, defines=None, pack_args=None, **kwargs):
        calls.append((os.path.basename(src), kname, ops, res, defines))
        return True
    fj = FakeJit()
    for kind in ("dense", "int8", "int8_pv", "varlen", "routed", "nabla", "dual_cross", "rope_half"):
      assert ejit.compile_attention_kernel(fj, kind, seq_len=512, heads=2, head_dim=64 if kind == "nabla" else 128)
    assert len(calls) == 8, calls

    # 7. Synthetic MiniMax H3 Swap bundle (asymmetric: S=256, C=256, H=4 -> A=512, Q=1536, F=512).
    HS, HC, HH, HF, HDT, HMR, HMS = 256, 256, 4, 512, 8, 12, 16
    HA, HQ = HH * 128, 3 * HH * 128
    hdir = os.path.join(tmp, "h3")
    os.makedirs(hdir)
    hbfSC = f"bf16[{HS},{HC}]"
    hbfSA = f"bf16[{HS},{HA}]"
    hbfSQ = f"bf16[{HS},{HQ}]"
    hf1C = f"f32[1,{HC}]"
    hfMC = f"f32[{HMR},1,{HC}]"
    hsIdx = f"s32[{HS},128]"
    hfS128 = f"f32[{HS},128]"
    pack_kernel(tuda_pack, body, f"{hdir}/h3_rms_mod.stablehlo.mlir", "h3_rms_mod",
                ["s32[]", hbfSC, hsIdx, hf1C, hfMC, hfMC], [hbfSC])
    pack_kernel(tuda_pack, body, f"{hdir}/h3_gated_res_mod.stablehlo.mlir", "h3_gated_res_mod",
                ["s32[]", hbfSC, hbfSC, hsIdx, hfMC, hf1C, hfMC, hfMC], [hbfSC, hbfSC])
    pack_kernel(tuda_pack, body, f"{hdir}/h3_gated_res.stablehlo.mlir", "h3_gated_res",
                ["s32[]", hbfSC, hbfSC, hsIdx, hfMC], [hbfSC])
    pack_kernel(tuda_pack, body, f"{hdir}/h3_qk_norm_rope.stablehlo.mlir", "h3_qk_norm_rope",
                ["s32[]", hbfSQ, hbfSQ, "f32[1,128]", "f32[1,128]", hfS128, hfS128], [hbfSA, hbfSA])
    pack_kernel(tuda_pack, body, f"{hdir}/attn_self.stablehlo.mlir", "attn_self",
                [f"s32[{HMS + 1}]", "s32[1]", hbfSA, hbfSA, hbfSQ], [hbfSA])
    pack_kernel(tuda_pack, body, f"{hdir}/gemm_qkv.stablehlo.mlir", "gemm_qkv",
                ["s32[]", hbfSC, f"s8[{HQ},{HC}]", f"f32[1,{HQ}]", "bf16[256,256]"], [hbfSQ])
    pack_kernel(tuda_pack, body, f"{hdir}/gemm_o.stablehlo.mlir", "gemm_o",
                ["s32[]", hbfSA, f"s8[{HC},{HA}]", hf1C, "bf16[256,256]"], [hbfSC])
    pack_kernel(tuda_pack, body, f"{hdir}/gemm_ff13.stablehlo.mlir", "gemm_ff13",
                ["s32[]", hbfSC, f"s8[{2*HF},{HC}]", f"f32[1,{2*HF}]", "bf16[256,256]"],
                [f"bf16[{HS},{HF}]"])
    pack_kernel(tuda_pack, body, f"{hdir}/gemm_ff2.stablehlo.mlir", "gemm_ff2",
                ["s32[]", f"bf16[{HS},{HF}]", f"s8[{HC},{HF}]", hf1C, "bf16[256,256]"], [hbfSC])
    json.dump({
        "bucket": HS, "hidden": HC, "heads": HH, "ffn": HF, "time_dim": HDT,
        "mod_rows": HMR, "rot_dim": 96, "rot": 0, "max_seqs": HMS,
        "self_attn": "varlen", "ff13_block": 256, "dyn": 1,
        "rows": {"ew": 128, "fa_q": 128, "fa_kv": 128,
                 "qkv": 128, "o": 128, "ff13": 128, "ff2": 128},
    }, open(f"{hdir}/h3_build.json", "w"))

    ph1 = subprocess.run([engine, "h3", "--bundle", hdir, "--print-mlir"],
                         capture_output=True, text=True, check=True)
    assert "module @h3_block" in ph1.stdout
    for tok in ("stablehlo.dot_general", "stablehlo.broadcast_in_dim",
                'kernel_name = "h3_rms_mod"', 'kernel_name = "h3_qk_norm_rope"',
                'kernel_name = "attn_self"', 'kernel_name = "h3_gated_res_mod"',
                'kernel_name = "h3_gated_res"'):
      assert tok in ph1.stdout, tok

    ph2 = subprocess.run([engine, "h3", "--bundle", hdir, "--graph-kind", "step",
                          "--layers", "2", "--print-mlir"],
                         capture_output=True, text=True, check=True)
    assert "module @h3_step" in ph2.stdout

    # Routed H3 bundle: attn_self uses routed_flash_attention (9 operands), with
    # device-side routing + 64-key proxy construction emitted directly in StableHLO
    # taking only (live, protected_kv[nk], kv_ratio) instead of host-built tables.
    hrdir = os.path.join(tmp, "h3_routed")
    shutil.copytree(hdir, hrdir)
    pack_kernel(tuda_pack, body, f"{hrdir}/attn_self.stablehlo.mlir", "routed_flash_attention",
                [f"s32[{HH},1]", "s32[1]", f"s32[{HH},1,2]",
                 f"bf16[{HH},1,256,128]", f"bf16[{HH},2,128,128]", f"bf16[{HH},2,128,128]",
                 f"bf16[{HH},128,128]", f"bf16[{HH},128,128]", f"f32[{HH},1,1,128]"],
                [f"bf16[{HH},1,256,128]"])
    hr_cfg = json.load(open(f"{hrdir}/h3_build.json"))
    hr_cfg["self_attn"] = "routed"
    json.dump(hr_cfg, open(f"{hrdir}/h3_build.json", "w"))
    phr = subprocess.run([engine, "h3", "--bundle", hrdir, "--self-attn", "routed", "--print-mlir"],
                         capture_output=True, text=True, check=True)
    for tok in (
        "%arg0: tensor<i32>, %arg1: tensor<2xi32>, %arg2: tensor<f32>, %arg3: tensor<256x256xbf16>",
        "stablehlo.transpose",
        '"stablehlo.sort"',
        '"stablehlo.scatter"',
        '"stablehlo.reduce"',
        "stablehlo.log",
        'kernel_name = "routed_flash_attention"',
    ):
      assert tok in phr.stdout, tok

    # Multi-layer routed step graph also works now that routing is device-side.
    phrs = subprocess.run([engine, "h3", "--bundle", hrdir, "--self-attn", "routed",
                           "--graph-kind", "step", "--layers", "2", "--print-mlir"],
                          capture_output=True, text=True, check=True)
    assert "module @h3_step" in phrs.stdout
    assert phrs.stdout.count('kernel_name = "routed_flash_attention"') == 2

    # H3 PJRT compile + disk cache hit on mock plugin (both varlen and routed).
    hcdir = os.path.join(tmp, "h3_pjrt_cache")
    bh1 = subprocess.run([engine, "h3", "--bundle", hdir, "--bench",
                          "--warmup", "0", "--iters", "0", "--cache", hcdir,
                          "--plugin", mock_pjrt],
                         capture_output=True, text=True, check=True)
    jh1 = json.loads(bh1.stdout.strip().splitlines()[-1])
    assert jh1["model"] == "h3" and jh1["cache_hit"] is False, jh1
    bh2 = subprocess.run([engine, "h3", "--bundle", hdir, "--bench",
                          "--warmup", "0", "--iters", "0", "--cache", hcdir,
                          "--plugin", mock_pjrt],
                         capture_output=True, text=True, check=True)
    jh2 = json.loads(bh2.stdout.strip().splitlines()[-1])
    assert jh2["model"] == "h3" and jh2["cache_hit"] is True, jh2
    bhr = subprocess.run([engine, "h3", "--bundle", hrdir, "--self-attn", "routed", "--bench",
                          "--warmup", "0", "--iters", "0", "--cache", hcdir,
                          "--plugin", mock_pjrt],
                         capture_output=True, text=True, check=True)
    jhr = json.loads(bhr.stdout.strip().splitlines()[-1])
    assert jhr["model"] == "h3" and jhr["cache_hit"] is False, jhr

    for flags, expected in ((["--token-count", str(HS + 1)], "exceeds"),
                            (["--kv-ratio", "nan"], "kv-ratio")):
      bad = subprocess.run([engine, "h3", "--bundle", hrdir, "--bench", *flags],
                           capture_output=True, text=True)
      assert bad.returncode and expected in bad.stderr, bad.stderr

    # Malformed host inputs must fail before loading PJRT or scattering
    # rows. Use real packed weights for the tiny model when NumPy is present.
    import importlib.util
    if importlib.util.find_spec("numpy"):
      import numpy as np
      sys.path.insert(0, os.path.join(eng_dir, "h3"))
      import h3_ref as h3
      import engine as h3engine
      cfg, edges, _, blocks = h3engine._make_synthetic_h3_bundle(
          hidden=HC, heads=HH, ffn=HF, layers=1, refiners=1, ff13_block=256)
      weights = os.path.join(tmp, "weights.safetensors")
      inputs = os.path.join(tmp, "inputs.safetensors")
      h3.write_safetensors(weights, {**edges, **{"blocks.0." + k: v for k, v in blocks[0].items()}})
      data = dict(refined_text=np.zeros((1, HC), np.float32),
                  video_rows=np.zeros((1, cfg.video_patch_dim), np.float32),
                  text_positions=np.array([0], np.int32), video_positions=np.array([1], np.int32),
                  video_update_mask=np.array([1], np.int32), token_tags=np.array([1, 0], np.int32),
                  position_ids=np.zeros((2, 3), np.float32))
      for changed, message in ((dict(video_positions=np.array([-1], np.int32)), "token position"),
                               (dict(position_ids=np.zeros((1, 3), np.float32)), "position_ids"),
                               (dict(video_rows=np.zeros((1, 1), np.float32)), "video_rows")):
        h3.write_safetensors(inputs, {**data, **changed})
        bad = subprocess.run([engine, "h3", "--bundle", hdir, "--weights", weights,
                              "--inputs", inputs, "--out", os.path.join(tmp, "out.safetensors"),
                              "--plugin", mock_pjrt, "--layers", "1"],
                             capture_output=True, text=True)
        assert bad.returncode and message in bad.stderr, bad.stderr

      # Whole denoising loops on the tracing mock: outputs depend on every
      # operand of every op, so all dispatch plans must agree byte for byte.
      layers = 5
      cfg, edges, _, blocks = h3engine._make_synthetic_h3_bundle(
          hidden=HC, heads=HH, ffn=HF, layers=layers, refiners=1, ff13_block=256)
      def write_weights(order):
        h3.write_safetensors(weights, {**edges, **{f"blocks.{i}.{k}": v for i, b in enumerate(order)
                                                   for k, v in blocks[b].items()}})
      h3.write_safetensors(inputs, data)
      trace = dict(os.environ, TUDA_MOCK_PJRT_TRACE="1", TUDA_PJRT_PLUGIN=mock_pjrt)
      base = [engine, "h3", "--weights", weights, "--inputs", inputs, "--layers", str(layers)]
      def h3_run(bundle, *flags):
        out = os.path.join(tmp, "out.safetensors")
        log = subprocess.check_output([*base, "--bundle", bundle, "--out", out, "--steps", "2", *flags],
                                      text=True, env=trace)
        return open(out, "rb").read(), log
      for bundle in (hdir, hrdir):
        write_weights(range(layers))
        want, log = h3_run(bundle)
        assert "compiled h3_block (" in log and "h3_step" not in log, log
        for resident, group, inflight, dispatches in ((0, 1, 3, 5), (3, 1, 1, None), (3, 2, 1, 4), (3, 2, 2, 4),
                                                      (4, 4, 1, 2), (5, 5, 1, 1), (5, 2, 9, 3)):
          got, log = h3_run(bundle, "--resident", str(resident), "--group-layers", str(group),
                            "--inflight", str(inflight))
          assert got == want, (bundle, resident, group, inflight)
          assert log.count(f"num_dispatches={dispatches})") == (2 if dispatches else 0), log
        for prefetch, inflight in ((1, 1), (2, 1), (3, 2), (9, 1)):
          got, _ = h3_run(bundle, "--resident", "1", "--prefetch", str(prefetch), "--inflight", str(inflight))
          assert got == want, (bundle, prefetch, inflight)
        write_weights([0, 1, 3, 2, 4])
        assert h3_run(bundle)[0] != want, "the mock must notice swapped layers"
      write_weights(range(layers))
      tuned = json.loads(subprocess.check_output(
          [*base, "--bundle", hdir, "--tune-plan", "--resident", "4", "--inflight", "2", "--prefetch", "1",
           "--warmup", "0", "--iters", "1", "--rounds", "2"], text=True, env=trace).splitlines()[-1])
      search = tuned["tuning"]["search"]
      assert [t["name"] for t in search] == ["g1_i1", "g1_i2", "g2_i1", "g2_i2", "g4_i1", "g4_i2"], search
      assert [t["dispatches"] for t in search] == [5, 5, 3, 3, 2, 2] and not any("error" in t for t in search)
      # Four streamed blocks are loaded at once unless told otherwise.
      tuned = json.loads(subprocess.check_output(
          [*base, "--bundle", hdir, "--tune-plan", "--resident", "0", "--inflight", "1", "--warmup", "0",
           "--iters", "1", "--rounds", "2"], text=True, env=trace).splitlines()[-1])
      assert [t["prefetch"] for t in tuned["tuning"]["search"]] == [1, 2, 4], tuned
      for flags in (["--tune-plan"], ["--inflight", "2"], ["--chain", "2"], ["--tune-plan", "--group-layers", "2"],
                    ["--inflight", "0"], ["--max-p95-us", "5"], ["--prefetch", "2"], ["--prefetch", "0"]):
        bad = subprocess.run([engine, "h3", "--bundle", hdir, *flags], capture_output=True, text=True)
        assert bad.returncode and "error:" in bad.stderr, (flags, bad.stderr)

    # 8. Verify resolve_config.py --target h3 on full and small asymmetric shapes.
    rc_py = os.path.join(eng_dir, "resolve_config.py")
    for label, s_arg, c_arg, h_arg, f_arg in (
        ("full", "4096", "5376", "56", "14336"),
        ("small", "256", "256", "3", "512"),
    ):
      rout = os.path.join(tmp, f"res_h3_{label}")
      renv = dict(os.environ, H3_S=s_arg, H3_C=c_arg, H3_H=h_arg, H3_F=f_arg, TUDA_DEVICE="v5e")
      subprocess.run([sys.executable, rc_py, "--target", "h3", "--out", rout],
                     env=renv, check=True)
      rcfg = json.load(open(f"{rout}/h3_build.json"))
      assert rcfg["ff13_block"] > 0 and (2 * int(f_arg)) % rcfg["ff13_block"] == 0, rcfg
      if label == "full":
        go_bn = None
        with open(f"{rout}/resolved.sh") as rf:
          for line in rf:
            if line.startswith("GO_BN="):
              go_bn = int(line.strip().split("=", 1)[1])
        assert go_bn is not None and 5376 % go_bn == 0, go_bn
      else:
        assert int(s_arg) % rcfg["rows"]["qkv"] == 0, rcfg
        with open(f"{rout}/resolved.sh") as rf:
          vals = dict(ln.strip().split("=", 1) for ln in rf if "=" in ln)
        assert int(vals["GO_NBUF"]) == 0 or (int(c_arg) // int(vals["GO_BN"])) >= int(vals["GO_NBUF"]) - 1, vals

    # 9. Verify H3 tuning DB exact (S=4096) and cross-bucket (S=49152) lookup in
    #    resolve_config.py and tuda-engine --jit.
    tdb_path = os.path.join(tmp, "h3_tune_db.json")
    tdb = {
        "tuda_tune_db": 1,
        "entries": [
            {
                "kernel": "h3_rms_mod",
                "device": "TPU v5 lite",
                "problem": {
                    "defines": {"H3_S": "4096", "H3_C": "5376", "H3_H": "56", "H3_MOD_ROWS": "12", "H3_DYN": "1"},
                    "operands": ["s32[]", "bf16[4096,5376]", "s32[4096,128]", "f32[1,5376]", "f32[12,1,5376]", "f32[12,1,5376]"],
                    "results": ["bf16[4096,5376]"],
                },
                "defines": {"H3_BS": "256"},
                "ms": 0.1,
            },
            {
                "kernel": "w8a8_convrot_gemm",
                "device": "TPU v5 lite",
                "problem": {
                    "defines": {"TUDA_MAX_BLOCK_BYTES": "104857600", "GM_DYN": "1", "GM_M": "4096",
                                "GM_K": "5376", "GM_N": "28672", "GM_BIAS": "0", "GM_EPI": "3", "GM_ROT": "0"},
                    "operands": ["s32[]", "bf16[4096,5376]", "s8[28672,5376]", "f32[1,28672]", "bf16[256,256]"],
                    "results": ["bf16[4096,14336]"],
                },
                "defines": {"GM_BM": "512", "GM_BN": "512", "GM_KC": "5376", "GM_NBUF": "2"},
                "ms": 1.0,
            },
            {
                "kernel": "varlen_flash_attention",
                "device": "TPU v5 lite",
                "problem": {
                    "defines": {"VFA_CAP": "32768", "VFA_H": "56", "VFA_MAX_SEQS": "64", "VFA_CAUSAL": "0", "VFA_DYN": "0"},
                    "operands": ["s32[65]", "s32[1]", "bf16[32768,7168]", "bf16[32768,7168]", "bf16[32768,21504]"],
                    "results": ["bf16[32768,7168]"],
                },
                "defines": {"VFA_BQ": "1536", "VFA_BK": "1024", "VFA_EXP2": "1", "VFA_ONES": "0"},
                "ms": 10.0,
            },
            {
                "kernel": "varlen_flash_attention",
                "device": "TPU v5 lite",
                "problem": {
                    "defines": {"VFA_CAP": "4096", "VFA_H": "56", "VFA_MAX_SEQS": "64", "VFA_CAUSAL": "0", "VFA_DYN": "0"},
                    "operands": ["s32[65]", "s32[1]", "bf16[4096,7168]", "bf16[4096,7168]", "bf16[4096,21504]"],
                    "results": ["bf16[4096,7168]"],
                },
                "defines": {"VFA_BQ": "1024", "VFA_BK": "512", "VFA_EXP2": "0", "VFA_ONES": "0"},
                "ms": 2.0,
            },
            {
                "kernel": "routed_flash_attention",
                "device": "TPU v5 lite",
                "problem": {
                    "defines": {"RFA_H": "56", "RFA_S": "32768", "RFA_GROUP": "64", "RFA_PROXY": "1", "RFA_LIVE": "1"},
                    "operands": ["s32[56,16]", "s32[1]", "s32[56,16,64]",
                                 "bf16[56,16,2048,128]", "bf16[56,64,512,128]", "bf16[56,64,512,128]",
                                 "bf16[56,512,128]", "bf16[56,512,128]", "f32[56,16,1,512]"],
                    "results": ["bf16[56,16,2048,128]"],
                },
                "defines": {"RFA_BQ": "2048", "RFA_BK": "512", "RFA_NQ": "16", "RFA_NK": "64", "RFA_EXP2": "1", "RFA_ONES": "0"},
                "ms": 5.0,
            },
            {
                "kernel": "routed_flash_attention",
                "device": "TPU v5 lite",
                "problem": {
                    "defines": {"RFA_H": "56", "RFA_S": "4096", "RFA_GROUP": "64", "RFA_PROXY": "1", "RFA_LIVE": "1"},
                    "operands": ["s32[56,8]", "s32[1]", "s32[56,8,8]",
                                 "bf16[56,8,512,128]", "bf16[56,8,512,128]", "bf16[56,8,512,128]",
                                 "bf16[56,128,128]", "bf16[56,128,128]", "f32[56,8,1,128]"],
                    "results": ["bf16[56,8,512,128]"],
                },
                "defines": {"RFA_BQ": "512", "RFA_BK": "512", "RFA_NQ": "8", "RFA_NK": "8", "RFA_EXP2": "1", "RFA_ONES": "0"},
                "ms": 1.0,
            },
        ],
    }
    json.dump(tdb, open(tdb_path, "w"))

    # Fake tuda-cc that records defines passed for each kernel and emits a valid packed StableHLO.
    fake_cc_log = os.path.join(tmp, "fake_cc_log.jsonl")
    fake_cc = os.path.join(tmp, "fake_tuda_cc.py")
    with open(fake_cc, "w") as f:
      f.write(f"""#!/usr/bin/env python3
import json, subprocess, sys
args = sys.argv[1:]
kname = ""; ops = []; res = []; defs = {{}}; out = ""; cfg_out = ""
i = 0
while i < len(args):
  a = args[i]
  if a == "-k": kname = args[i+1]; i += 2
  elif a == "--operand": ops.append(args[i+1]); i += 2
  elif a == "--result": res.append(args[i+1]); i += 2
  elif a == "-D":
    k, v = args[i+1].split("=", 1); defs[k] = v; i += 2
  elif a.startswith("-D"):
    k, v = a[2:].split("=", 1); defs[k] = v; i += 1
  elif a == "--write-config": cfg_out = args[i+1]; i += 2
  elif a == "-o": out = args[i+1]; i += 2
  else: i += 1
source = 'cli'
if '--tune-db' in args:
  entry = next(e for e in json.load(open(args[args.index('--tune-db') + 1]))['entries']
               if e['kernel'] == kname and e['problem']['operands'] == ops)
  assert not (set(entry['defines']) & set(defs)), (entry, defs)
  defs.update(entry['defines'])
  source = 'tune_db'
with open({fake_cc_log!r}, "a") as lf:
  lf.write(json.dumps({{"kernel": kname, "defs": defs, "ops": ops, "res": res}}) + "\\n")
if cfg_out:
  with open(cfg_out, "w") as cf:
    json.dump({{"kernel": kname, "defines": defs, "operands": ops, "results": res,
               "kernels": [{{"tune_source": source}}]}}, cf)
cmd = [{tuda_pack!r}, "--kernel-name", kname, "--body", {body!r}, "--mosaic-version", "15"]
for o in ops: cmd += ["--operand", o]
for r in res: cmd += ["--result", r]
cmd += ["-o", out]
subprocess.run(cmd, check=True)
""")
    os.chmod(fake_cc, 0o755)

    for s_arg, mode, exp_bs, exp_bq, exp_bk, exp_exp2 in (
        ("4096", "varlen", "256", "1024", "512", "0"),
        ("49152", "varlen", "256", "1536", "1024", "1"),
        ("4096", "routed", "256", "512", "512", "1"),
        ("49152", "routed", "256", "2048", "512", "1"),
        ("73728", "routed", "256", "3072", "1024", "1"),
    ):
      rout = os.path.join(tmp, f"res_h3_db_{s_arg}_{mode}")
      renv = dict(
          os.environ, H3_S=s_arg, H3_C="5376", H3_H="56", H3_F="14336",
          H3_SELF_ATTN=mode, TUDA_DEVICE="v5e", TUDA_TUNE_DB=tdb_path,
          TUDA_TUNE_DEVICE="TPU v5 lite",
      )
      subprocess.run([sys.executable, rc_py, "--target", "h3", "--out", rout], env=renv, check=True)
      rc = json.load(open(f"{rout}/resolved_config.json"))
      assert rc["kernels"]["h3_rms_mod"]["defines"]["H3_BS"] == exp_bs, (s_arg, mode, rc["kernels"]["h3_rms_mod"])
      assert rc["kernels"]["gemm_ff13"]["defines"]["GM_BM"] == "512", rc["kernels"]["gemm_ff13"]
      assert rc["kernels"]["gemm_ff13"]["defines"]["GM_BN"] == "512", rc["kernels"]["gemm_ff13"]
      assert rc["kernels"]["gemm_ff13"]["defines"]["GM_NBUF"] == "2", rc["kernels"]["gemm_ff13"]
      ak = rc["kernels"]["attn_self"]["defines"]
      pfx = "VFA" if mode == "varlen" else "RFA"
      assert ak[f"{pfx}_BQ"] == exp_bq and ak[f"{pfx}_BK"] == exp_bk and ak[f"{pfx}_EXP2"] == exp_exp2, (s_arg, mode, ak)

      if os.path.exists(fake_cc_log):
        os.unlink(fake_cc_log)
      subprocess.run([
          engine, "h3", "--jit", "--tuda-cc", fake_cc, "--device", "v5e",
          "--tune-db", tdb_path, "--tune-device", "TPU v5 lite", "--autotune", "db",
          "--bucket", s_arg, "--hidden", "5376", "--heads", "56", "--ffn", "14336",
          "--rot-dim", "96", "--rot", "0", "--self-attn", mode,
          "--cache", os.path.join(tmp, f"jc_{s_arg}_{mode}"), "--print-mlir",
      ], capture_output=True, text=True, check=True)
      recs = {json.loads(line)["kernel"]: json.loads(line)["defs"] for line in open(fake_cc_log)}
      assert recs["h3_rms_mod"]["H3_BS"] == exp_bs, (s_arg, mode, recs["h3_rms_mod"])
      assert recs["gemm_ff13"]["GM_BM"] == "512" and recs["gemm_ff13"]["GM_BN"] == "512" and recs["gemm_ff13"]["GM_NBUF"] == "2", recs["gemm_ff13"]
      assert recs["attn_self"][f"{pfx}_BQ"] == exp_bq and recs["attn_self"][f"{pfx}_BK"] == exp_bk and recs["attn_self"][f"{pfx}_EXP2"] == exp_exp2, (s_arg, mode, recs["attn_self"])

    # Fewer heads per routed call keep the SMEM route table small, so long
    # sequences keep a 2048-row query tile. The graph calls the kernel per group.
    hg_dir = os.path.join(tmp, "h3_route_heads")
    hg_env = dict(os.environ, H3_S="114688", H3_ROUTE_HEADS="14", H3_SELF_ATTN="routed",
                  TUDA_DEVICE="v5e", TUDA_TUNE_DB="", TUDA_CC=fake_cc)
    subprocess.run(["sh", "engine/h3/build_h3.sh", hg_dir],
                   cwd=os.path.dirname(eng_dir), env=hg_env, check=True)
    with open(os.path.join(hg_dir, "h3_build.json")) as f:
      meta = json.load(f)
    assert (meta["heads"], meta["route_heads"], meta["rows"]["fa_q"]) == (56, 14, 2048), meta
    hg_mlir = os.path.join(hg_dir, "h3_block.stablehlo.mlir")
    subprocess.run([engine, "h3", "--bundle", hg_dir, "--time-dim", "8",
                    "--self-attn", "routed", "-o", hg_mlir], check=True)
    with open(hg_mlir) as f:
      calls = [line for line in f if "call" in line and "attn_self" in line and "tensor<14x56x" in line]
    assert len(calls) == 4, calls
    bad = subprocess.run([sys.executable, rc_py, "--target", "h3", "--out", hg_dir],
                         env=dict(hg_env, H3_ROUTE_HEADS="15"), capture_output=True, text=True)
    assert bad.returncode and "H3_ROUTE_HEADS" in bad.stderr, bad.stderr

    # AOT: the Q2 projection has no gated residual and may win a different
    # row tile from O. Its compiler flags, graph constants and manifest must agree.
    db_q2 = os.path.join(tmp, "q2.json")
    entry = {
        "kernel": "w8a8_convrot_gemm", "device": "TPU v5 lite",
        "problem": {"defines": {"GM_EPI": "0"},
                    "operands": ["bf16[4096,3072]", "s8[3072,3072]", "f32[1,3072]",
                                 "bf16[256,256]", "f32[1,3072]"],
                    "results": ["bf16[4096,3072]"]},
        "defines": {"GM_BM": "512", "GM_BN": "512", "GM_KC": "3072", "GM_NBUF": "2"},
    }
    with open(db_q2, "w") as f:
      json.dump({"tuda_tune_db": 1, "entries": [entry]}, f)
    q2_dir = os.path.join(tmp, "q2")
    subprocess.run(["sh", "engine/block/build_block.sh", q2_dir],
                   cwd=os.path.dirname(eng_dir), check=True,
                   env=dict(os.environ, DB_DYN="1", DB_FUSE_Q2_RMS="0", TUDA_CC=fake_cc,
                            TUDA_DEVICE="v5e", TUDA_TUNE_DB=db_q2, TUDA_TUNE_DEVICE="TPU v5 lite"))
    with open(os.path.join(q2_dir, "block_build.json")) as f:
      rows = json.load(f)["rows"]
    assert rows["gq2"] == 512 and rows["go"] != rows["gq2"], rows

    # Exercise the actual declaration parser, candidate enumeration and DB
    # round-trip. Only hardware timing and the device compiler are stand-ins.
    import shlex
    from pathlib import Path
    wrapper = Path(tmp) / "python-wrapper"
    fake_times = Path(tmp) / "times.json"
    fake_times.write_text("{}")
    wrapper.write_text(f"""#!/bin/sh
if [ "$2" = run ]; then set -- "$@" --fake {shlex.quote(str(fake_times))}; fi
exec {shlex.quote(sys.executable)} "$@"
""")
    wrapper.chmod(0o755)
    cache = os.path.join(tmp, "online")
    online_env = dict(os.environ, TUDA_PYTHON=str(wrapper), TUDA_TUNE_DB="")
    for kind in ("dense", "varlen", "routed", "nabla", "int8", "int8_pv", "dual-cross", "rope-half"):
      cmd = [engine, "attn", "--kind", kind, "--jit", "--tuda-cc", fake_cc,
             "--bucket", "256", "--heads", "2", "--cache", cache,
             "--tune-device", "fake TPU", "--autotune", "miss"]
      subprocess.run(cmd, env=online_env, check=True)
      record = json.loads(Path(fake_cc_log).read_text().splitlines()[-1])
      entries = json.loads(Path(cache, "jit_tune_db.json").read_text())["entries"]
      saved, = [e for e in entries if e["kernel"] == record["kernel"]
                and e["problem"]["operands"] == record["ops"]]
      assert saved["defines"] and not (set(saved["defines"]) & set(saved["problem"]["defines"]))
      # DB hits must work even with no tuner installed.
      subprocess.run(cmd, env=dict(online_env, TUDA_PYTHON="/no/such/python"), check=True)
      actual = json.loads(Path(fake_cc_log).read_text().splitlines()[-1])["defs"]
      for name, value in saved["defines"].items():
        assert actual[name] == str(value), (kind, name, value, actual)

    # A checked-in dense FA entry should override the engine's 512x512
    # fallback without searching or having tuda-cc ignore the DB.
    subprocess.run([engine, "attn", "--kind", "dense", "--tuda-cc", fake_cc,
                    "--device", "v5e", "--bucket", "4608", "--cache", cache,
                    "--tune-db", str(Path(eng_dir).parent / "tune/tpu_v5e.json")],
                   env=dict(online_env, TUDA_TUNE_DEVICE=""), check=True)
    actual = json.loads(Path(fake_cc_log).read_text().splitlines()[-1])["defs"]
    assert (actual["FA_BQ"], actual["FA_BK"], actual["FA_NQ"], actual["FA_NK"]) == (
        "2304", "1536", "2", "3"), actual
    print("PASS: tuda-engine.bundle_mock")
  finally:
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
  main()
