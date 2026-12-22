// Golden CIR (examples/vector_add/vector_add.cir) -> Mosaic. Must match the
// structure of examples/vector_add/reference/vector_add.mosaic.mlir (what
// Pallas emits for the same kernel). test/difftest compares it with real
// Pallas output.
// RUN: %tpu_opt %examples/vector_add.cir --tuda-to-mosaic %tpu_opt_flags | FileCheck %s --check-prefixes=CHECK,%store_prefix

// CHECK-LABEL: module @vector_add {
// CHECK-NEXT:  func.func @vector_add(%[[I:.*]]: i32, %[[X:.*]]: memref<8x128xf32, #tpu.memory_space<vmem>>, %[[Y:.*]]: memref<8x128xf32, #tpu.memory_space<vmem>>, %[[Z:.*]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
// CHECK-SAME:  attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 4>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 8, 128>}]} {
// CHECK-NEXT:    %[[C0:.*]] = arith.constant 0 : index
// CHECK-NEXT:    %[[A:.*]] = vector.load %[[X]][%[[C0]], %[[C0]]] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
// CHECK-NEXT:    %[[B:.*]] = vector.load %[[Y]][%[[C0]], %[[C0]]] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
// CHECK-NEXT:    %[[S:.*]] = arith.addf %[[A]], %[[B]] : vector<8x128xf32>
// STORE-TPU-NEXT: tpu.vector_store %[[Z]][%[[C0]], %[[C0]]], %[[S]] <strides = []> : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>,
// STORE-VEC-NEXT: vector.store %[[S]], %[[Z]][%[[C0]], %[[C0]]] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
// CHECK-NOT:     nontemporal
// CHECK-NEXT:    return
// CHECK-NEXT:  }
// CHECK-COUNT-3: func.func @transform_{{[0-2]}}(%[[G:.*]]: i32) -> (i32, i32) {
// CHECK-NOT:   cir.
// CHECK-NOT:   unrealized_conversion_cast

// Each transform is index_map "i,0".
// RUN: %tpu_opt %examples/vector_add.cir --tuda-to-mosaic %tpu_opt_flags | FileCheck %s --check-prefix=XFORM
// XFORM:      func.func @transform_0(%[[G:.*]]: i32) -> (i32, i32) {
// XFORM-NEXT:   %[[Z0:.*]] = arith.constant 0 : i32
// XFORM-NEXT:   return %[[G]], %[[Z0]] : i32, i32

// Pass 1 alone: one kernel, intrinsic declarations kept, locals promoted.
// RUN: %tpu_opt %examples/vector_add.cir --tuda-extract-tpu-kernels | FileCheck %s --check-prefix=EXTRACT
// EXTRACT:     module @vector_add {
// EXTRACT:     cir.func {{.*}}@vector_add(%[[A0:.*]]: !rec{{.*}}, %{{.*}}: !rec{{.*}}, %[[A2:.*]]: !rec
// EXTRACT-SAME: tuda.core_type = "tc", tuda.dimension_semantics = ["parallel"], tuda.grid = array<i64: 4>, tuda.index_map = {{\[\["i", 0\], \["i", 0\], \["i", 0\]\]}}, tuda.kernel
// EXTRACT-NOT: cir.alloca
// EXTRACT:     cir.call @_ZN4tuda6intrin4load{{.*}}(%[[A0]])
// EXTRACT:     cir.fadd
// EXTRACT:     cir.call @_ZN4tuda6intrin5store{{.*}}(%[[A2]],
// EXTRACT:     cir.func private @_ZN4tuda6intrin5store
