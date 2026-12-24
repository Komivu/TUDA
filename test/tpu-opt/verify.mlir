// MosaicCanonicalizeAndVerifyPass checks on hand-written Mosaic modules.
// RUN: not %tpu_opt %s --split-input-file --tuda-mosaic-canonicalize-verify %tpu_opt_flags 2>&1 | FileCheck %s

// CHECK: error: VMEM block 'memref<8x200xf32, #tpu.memory_space<vmem>>' (kernel parameter 1) violates the TPU tiling: last dim must be a multiple of 128 and second-minor a multiple of 8 for 32-bit elements, or less when it is all of the array's
module @misaligned {
  func.func @k(%arg0: i32, %arg1: memref<8x200xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 1>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 200>}]} {
    return
  }
  func.func @transform_0(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    return %c0_i32, %c0_i32 : i32, i32
  }
}

// -----

// bf16 packs 16 rows per (8,128) tile.
// CHECK: error: VMEM block 'memref<24x128xbf16, #tpu.memory_space<vmem>>' (kernel parameter 1) violates the TPU tiling: {{.*}} second-minor a multiple of 16 for 16-bit elements
module @bf16_rows {
  func.func @k(%arg0: i32, %arg1: memref<24x128xbf16, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 1>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 24, 128>}]} {
    return
  }
  func.func @transform_0(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    return %c0_i32, %c0_i32 : i32, i32
  }
}

// -----

// CHECK: error: CIR operation survived lowering to Mosaic
module @leftover_cir {
  func.func @k() -> !cir.int<s, 32> {
    %0 = cir.const #cir.int<1> : !cir.int<s, 32>
    return %0 : !cir.int<s, 32>
  }
}
