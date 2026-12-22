// The hand-written Pallas references parse and verify, and after the same
// canonicalization tpu-opt applies they have the same structure as tpu-opt's
// output for the golden CIR. Both store with tpu.vector_store (Pallas also
// emits a dead load that canonicalize removes); without the tpu dialect tpu-opt
// falls back to vector.store, so the store line accepts either.
// test/difftest compares tpu-opt with real Pallas output, not these files.

// RUN: %tpu_opt %examples/reference/vector_add.mosaic.mlir %tpu_opt_flags --tuda-mosaic-canonicalize-verify | FileCheck %s --check-prefix=VADD
// RUN: %tpu_opt %examples/vector_add.cir --tuda-to-mosaic %tpu_opt_flags | FileCheck %s --check-prefix=VADD
// VADD-LABEL: module @vector_add {
// VADD-NEXT:  func.func @vector_add(%{{[a-z0-9_]+}}: i32, %[[X:[a-z0-9_]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>, %[[Y:[a-z0-9_]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>, %[[Z:[a-z0-9_]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
// VADD-SAME:  attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 4>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 8, 128>}]} {
// VADD-NEXT:    %[[C0:.*]] = arith.constant 0 : index
// VADD-NEXT:    %[[A:.*]] = vector.load %[[X]][%[[C0]], %[[C0]]] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
// VADD-NEXT:    %[[B:.*]] = vector.load %[[Y]][%[[C0]], %[[C0]]] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
// VADD-NEXT:    %{{.*}} = arith.addf %[[A]], %[[B]] : vector<8x128xf32>
// VADD-NEXT:    {{"?(tpu\.vector_store"?|vector\.store)}}
// VADD-SAME:    %[[Z]]
// VADD-NEXT:    return
// VADD-NEXT:  }
// VADD-NEXT:  func.func @transform_0(%[[G0:.*]]: i32) -> (i32, i32) {
// VADD-NEXT:    %[[Z0:.*]] = arith.constant 0 : i32
// VADD-NEXT:    return %[[G0]], %[[Z0]] : i32, i32
// VADD-NEXT:  }
// VADD-NEXT:  func.func @transform_1(
// VADD:       func.func @transform_2(
// VADD-NOT:   func.func

// RUN: %tpu_opt %examples/reference/matmul_bf16.mosaic.mlir %tpu_opt_flags --tuda-mosaic-canonicalize-verify | FileCheck %s --check-prefix=MM
// RUN: %tpu_opt %examples/matmul.cir --tuda-to-mosaic %tpu_opt_flags | FileCheck %s --check-prefix=MM
// MM-LABEL: module @matmul_bf16 {
// MM-NEXT:  func.func @matmul_bf16(%{{[a-z0-9_]+}}: i32, %{{[a-z0-9_]+}}: i32, %[[A:[a-z0-9_]+]]: memref<128x512xbf16, #tpu.memory_space<vmem>>, %[[B:[a-z0-9_]+]]: memref<512x128xbf16, #tpu.memory_space<vmem>>, %[[C:[a-z0-9_]+]]: memref<128x128xf32, #tpu.memory_space<vmem>>)
// MM-SAME:  attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 2, 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 128, 512>}, {transform_indices = @transform_1, window_bounds = array<i64: 512, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 128, 128>}]} {
// MM-NEXT:    %[[ACC:.*]] = arith.constant dense<0.000000e+00> : vector<128x128xf32>
// MM-NEXT:    %[[C0:.*]] = arith.constant 0 : index
// MM-NEXT:    %[[LA:.*]] = vector.load %[[A]][%[[C0]], %[[C0]]] : memref<128x512xbf16, #tpu.memory_space<vmem>>, vector<128x512xbf16>
// MM-NEXT:    %[[LB:.*]] = vector.load %[[B]][%[[C0]], %[[C0]]] : memref<512x128xbf16, #tpu.memory_space<vmem>>, vector<512x128xbf16>
// MM-NEXT:    %{{.*}} = {{"?}}tpu.matmul{{"?}}{{.*}}%[[LA]], %[[LB]], %[[ACC]]
// MM-SAME:    dimension_numbers = {{(#tpu.dot_dimension_numbers)?}}<[1], [0], [0], [1], [0, 0, 1, 1], [], []>
// MM-SAME:    transpose_lhs_hint = false
// MM-SAME:    vector<128x512xbf16>, vector<512x128xbf16>, vector<128x128xf32>
// MM-NEXT:    {{"?(tpu\.vector_store"?|vector\.store)}}
// MM-SAME:    %[[C]]
// MM-NEXT:    return
// MM:       func.func @transform_0(%[[I0:.*]]: i32, %{{.*}}: i32) -> (i32, i32) {
// MM-NEXT:    %[[Z0:.*]] = arith.constant 0 : i32
// MM-NEXT:    return %[[I0]], %[[Z0]] : i32, i32
// MM:       func.func @transform_1(%{{.*}}: i32, %[[J1:.*]]: i32) -> (i32, i32) {
// MM-NEXT:    %[[Z1:.*]] = arith.constant 0 : i32
// MM-NEXT:    return %[[Z1]], %[[J1]] : i32, i32
// MM:       func.func @transform_2(%[[I2:.*]]: i32, %[[J2:.*]]: i32) -> (i32, i32) {
// MM-NEXT:    return %[[I2]], %[[J2]] : i32, i32
