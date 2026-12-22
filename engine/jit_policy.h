#pragma once

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "tuda/runtime/jit.h"

namespace tuda::engine {

// Engine presets are fallback tiles, not explicit user -D overrides. Never
// send a TUDA_TUNABLE or its TUDA_TUNE_SET values to the candidate builder.
// Companion elementwise kernels share the leader's row size, and some DiT
// sources also contain unrelated kernels: only tune the indicated entry.
inline bool PrepareSearch(runtime::JitKernelSpec& spec,
                          const std::map<std::string, std::string>& defs) {
  const auto& name = spec.kernel_name;
  std::vector<std::string> knobs;
  std::string grid;
  if (defs.count("GM_M") && !defs.count("GM_Q2_RMS") && !defs.count("GM_ZIMAGE_RES")) {
    knobs = {"GM_BM", "GM_BN", "GM_KC", "GM_NBUF", "GM_NM", "GM_NN"};
    grid = "GM_M,0=GM_NM";
  } else if (name == "h3_rms_mod") {
    knobs = {"H3_BS", "H3_NS"};
    grid = "H3_S,0=H3_NS";
  } else if (name == "rms_mod") {
    knobs = {"ZI_BS", "ZI_NS"};
    grid = "ZI_S,0=ZI_NS";
  } else if (name == "flash_attention_dit") {
    knobs = {"FA_BQ", "FA_BK", "FA_EXP2", "FA_T", "FA_ONES", "FA_NKC", "FA_NQ", "FA_NK"};
  } else if (defs.count("FA_NAME")) {
    knobs = {"FA_BQ", "FA_BK", "FA_EXP2", "FA_NQ", "FA_NK"};
    grid = defs.count("FA_KV_DYN") ? "DB_S,0=FA_NQ,1=FA_NK,2=DB_S" : "DB_S,0=FA_NQ";
  } else if (defs.count("VFA_CAP")) {
    knobs = {"VFA_BQ", "VFA_BK", "VFA_EXP2", "VFA_ONES"};
  } else if (defs.count("RFA_S")) {
    knobs = {"RFA_BQ", "RFA_BK", "RFA_EXP2", "RFA_ONES", "RFA_NQ", "RFA_NK"};
  } else if (defs.count("IFA_S")) {
    knobs = {"IFA_BQ", "IFA_BK", "IFA_EXP2", "IFA_ONES", "IFA_NQ", "IFA_NK"};
  } else if (defs.count("NFA_S")) {
    knobs = {"NFA_BLK", "NFA_NB", "NFA_EXP2", "NFA_ONES"};
  } else if (defs.count("DCA_S")) {
    knobs = {"DCA_BQ", "DCA_EXP2", "DCA_ONES", "DCA_NQ"};
    grid = "DCA_S,0=DCA_NQ";
  } else if (defs.count("RA_S")) {
    knobs = {"RA_BS", "RA_NS"};
  } else {
    return false;
  }
  for (const auto& kv : defs) {
    auto& dest = std::find(knobs.begin(), knobs.end(), kv.first) == knobs.end()
                     ? spec.defines : spec.tune_defaults;
    dest.push_back(kv);
  }
  if (!grid.empty() && spec.operands.at(0) == "s32[]") spec.workloads.push_back(grid);
  return true;
}

}  // namespace tuda::engine
