// Golden CIR (examples/vector_add/matmul.cir): bf16 128x512 @ 512x128 -> f32,
// grid 2x2, index_map i,0;0,j;i,j.
// RUN: %tpu_opt %examples/matmul.cir --tuda-to-mosaic %tpu_opt_flags | FileCheck %s --check-prefixes=CHECK,%store_prefix

// CHECK-LABEL: module @matmul_bf16 {
// CHECK:       func.func @matmul_bf16(%{{.*}}: i32, %{{.*}}: i32, %[[A:.*]]: memref<128x512xbf16, #tpu.memory_space<vmem>>, %[[B:.*]]: memref<512x128xbf16, #tpu.memory_space<vmem>>, %[[C:.*]]: memref<128x128xf32, #tpu.memory_space<vmem>>)
// CHECK-SAME:  dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 2, 2>
// CHECK-SAME:  window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 128, 512>}, {transform_indices = @transform_1, window_bounds = array<i64: 512, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 128, 128>}]
// CHECK-DAG:   %[[ACC:.*]] = arith.constant dense<0.000000e+00> : vector<128x128xf32>
// CHECK-DAG:   %[[LA:.*]] = vector.load %[[A]]{{.*}} vector<128x512xbf16>
// CHECK-DAG:   %[[LB:.*]] = vector.load %[[B]]{{.*}} vector<512x128xbf16>
// CHECK:       %[[R:.*]] = {{"?}}tpu.matmul{{"?}}{{.*}}%[[LA]], %[[LB]], %[[ACC]]
// CHECK-SAME:  dimension_numbers = {{(#tpu.dot_dimension_numbers)?}}<[1], [0], [0], [1], [0, 0, 1, 1], [], []>
// CHECK-SAME:  transpose_lhs_hint = false
// STORE-TPU:   tpu.vector_store %[[C]][{{.*}}], %[[R]] <strides = []>
// STORE-VEC:   vector.store %[[R]], %[[C]]
// CHECK:       func.func @transform_0(%[[I:.*]]: i32, %[[J:.*]]: i32) -> (i32, i32)
// CHECK:         return %[[I]], %{{.*}} : i32, i32
// CHECK:       func.func @transform_1(%[[I:.*]]: i32, %[[J:.*]]: i32) -> (i32, i32)
// CHECK:         return %{{.*}}, %[[J]] : i32, i32
// CHECK:       func.func @transform_2(%[[I:.*]]: i32, %[[J:.*]]: i32) -> (i32, i32)
// CHECK-NEXT:    return %[[I]], %[[J]] : i32, i32
