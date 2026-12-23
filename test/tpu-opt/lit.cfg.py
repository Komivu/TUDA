# lit config for tpu-opt tests. Substitutions:
#   %tpu_opt, FileCheck, not       tools
#   %examples                      <repo>/examples/vector_add
#   %inputs                        test/tpu-opt/Inputs
#   %cir_compile                   clang++ -fclangir -emit-cir (docs/cir-findings.md)
# Features: mosaic (real tpu dialect + mosaic-serde), clangir (CIR emission).
# Without the real dialect, %tpu_opt_flags adds --allow-unregistered-dialect so
# #tpu.* attributes and tpu.* ops parse as opaque.
import os
import lit.formats

config.name = "TUDA tpu-opt"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir", ".test"]
config.excludes = ["Inputs", "CMakeLists.txt", "lit.cfg.py"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = config.tuda_obj_root

config.substitutions.append(("%examples",
                             os.path.join(config.tuda_src_root, "examples", "vector_add")))
config.substitutions.append(("%inputs", os.path.join(config.test_source_root, "Inputs")))
config.substitutions.append(("%tpu_opt_flags",
                             "" if config.have_mosaic else "--allow-unregistered-dialect"))
# The store lowers to tpu.vector_store with the real tpu dialect (as Pallas)
# and to vector.store without it; tests check it with the STORE-TPU or
# STORE-VEC prefix chosen here.
config.substitutions.append(("%store_prefix",
                             "STORE-TPU" if config.have_mosaic else "STORE-VEC"))
config.substitutions.append(("%cir_compile",
                             config.clangir_cxx + " -std=c++17 -O0 -target x86_64-unknown-linux-gnu"
                             " -fclangir -emit-cir -Xclang -fno-clangir-call-conv-lowering"
                             " -ffp-contract=off -fno-math-errno -Wno-deprecated-builtins -I " +
                             os.path.join(config.tuda_src_root, "include")))
config.substitutions.append(("%tpu_opt", config.tpu_opt))
config.substitutions.append(("FileCheck", config.filecheck))
config.substitutions.append(("not ", config.not_tool + " "))

if config.have_mosaic:
    config.available_features.add("mosaic")
if config.clangir_cxx:
    config.available_features.add("clangir")
