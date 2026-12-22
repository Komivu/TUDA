// Serialization through the real Mosaic mosaic-serde pass + bytecode v0
// (jax _lower_mosaic_module_to_asm), and round trip back to the tpu dialect.
// REQUIRES: mosaic

// RUN: %tpu_opt %examples/vector_add.cir --tuda-to-mosaic --emit-mosaic-bytecode=%t.mlirbc -o %t.mlir
// RUN: od -An -tx1 -N4 %t.mlirbc | FileCheck %s --check-prefix=MAGIC
// MAGIC: 4d 4c ef 52

// Serialized form: every op mangled to stable_mosaic.<dialect>.<op>, version
// attribute = default 15.
// RUN: %tpu_opt %t.mlirbc --allow-unregistered-dialect | FileCheck %s --check-prefix=SER
// SER: module @vector_add attributes {stable_mosaic.version = 15 : i64}
// SER: "stable_mosaic.func.func"
// SER: "stable_mosaic.vector.load"
// SER: "stable_mosaic.arith.addf"
// SER: "stable_mosaic.tpu.vector_store"

// RUN: %tpu_opt %examples/vector_add.cir --tuda-to-mosaic --emit-mosaic-bytecode=%t.v20.mlirbc --mosaic-version=20 -o /dev/null
// RUN: %tpu_opt %t.v20.mlirbc --allow-unregistered-dialect | FileCheck %s --check-prefix=V20
// V20: stable_mosaic.version = 20 : i64

// Deserialize: back to the in-memory dialects, same kernel (mosaic-serde keeps
// the version attribute by default, keep-version-attr=true).
// RUN: %tpu_opt %t.mlirbc --allow-unregistered-dialect --mosaic-serde=serialize=false | FileCheck %s --check-prefix=RT
// RT-LABEL: module @vector_add attributes {stable_mosaic.version = 15 : i64}
// The deserialized func.func prints in generic form at this LLVM pin (serde
// recreates ops from the attribute dictionary); it still verifies.
// RT:       {{"?}}func.func{{"?}}
// RT:       memref<8x128xf32, #tpu.memory_space<vmem>>
// RT:       arith.addf
// RT:       tpu.vector_store
