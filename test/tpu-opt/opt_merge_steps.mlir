// --tuda-mosaic-merge-steps: one grid step does the work of several.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-merge-steps --canonicalize %tpu_opt_flags | FileCheck %s
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-merge-steps=steps=3 --canonicalize %tpu_opt_flags | FileCheck %s --check-prefix=THREE

// 4096 steps of 8 rows: larger blocks, visited in the same order.
// CHECK-LABEL: func.func @small(
// CHECK-SAME:    memref<[[ROWS:[0-9]+]]x1024xf32, {{.*}}>, %{{.*}}: memref<[[ROWS]]x1024xf32
// CHECK-SAME:    iteration_bounds = array<i64: 64>
// CHECK-SAME:    window_bounds = array<i64: 512, 1024>
// CHECK:         %[[FIRST:.*]] = arith.muli %arg0, %c64_i32
// CHECK:         scf.for %[[N:.*]] = %c0_i32 to %c64_i32 step %c1_i32
// CHECK:           arith.addi %[[FIRST]], %[[N]]
// CHECK:           %[[ROW:.*]] = arith.muli %[[N]], %c8_i32
// CHECK:           tpu.memref_slice %arg1[%[[ROW]], %c0_i32]
// CHECK-LABEL: func.func @rows(
// CHECK-NEXT:    arith.constant 0
// CHECK-NEXT:    return %arg0, %{{.*}} : i32, i32
!b = memref<8x1024xf32, #tpu.memory_space<vmem>>
func.func @small(%pid: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 4096>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @rows, window_bounds = array<i64: 8, 1024>}, {transform_indices = @rows, window_bounds = array<i64: 8, 1024>}]} {
  %z = arith.constant 0 : index
  %f = arith.sitofp %pid : i32 to f32
  %v = vector.broadcast %f : f32 to vector<8x1024xf32>
  %t = vector.load %x[%z, %z] : !b, vector<8x1024xf32>
  %s = arith.addf %t, %v : vector<8x1024xf32>
  vector.store %s, %o[%z, %z] : !b, vector<8x1024xf32>
  return
}
func.func @rows(%pid: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %pid, %c0 : i32, i32
}

// -----

// A table that every row of steps reads again: with the whole inner dimension in
// one step it is copied once.
// CHECK-LABEL: func.func @table(
// CHECK-SAME:    memref<1x4096x128xf32, {{.*}}>, %{{.*}}: memref<4096x128xf32,
// CHECK-SAME:    iteration_bounds = array<i64: 256, 1>
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c8_i32
!b3 = memref<1x512x128xf32, #tpu.memory_space<vmem>>
!t = memref<512x128xf32, #tpu.memory_space<vmem>>
func.func @table(%i: i32, %j: i32, %x: !b3, %cos: !t, %o: !b3) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 256, 8>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @both, window_bounds = array<i64: 1, 512, 128>}, {transform_indices = @inner, window_bounds = array<i64: 512, 128>}, {transform_indices = @both, window_bounds = array<i64: 1, 512, 128>}]} {
  %z = arith.constant 0 : index
  %a = vector.load %x[%z, %z, %z] : !b3, vector<512x128xf32>
  %c = vector.load %cos[%z, %z] : !t, vector<512x128xf32>
  %p = arith.mulf %a, %c : vector<512x128xf32>
  vector.store %p, %o[%z, %z, %z] : !b3, vector<512x128xf32>
  return
}
func.func @both(%i: i32, %j: i32) -> (i32, i32, i32) {
  %c0 = arith.constant 0 : i32
  return %i, %j, %c0 : i32, i32, i32
}
func.func @inner(%i: i32, %j: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %j, %c0 : i32, i32
}

// -----

// i * 64 + j: j merges, and i keeps its place among the larger blocks.
// CHECK-LABEL: func.func @linear(
// CHECK-SAME:    iteration_bounds = array<i64: 16, 2>
// CHECK-LABEL: func.func @flat(
// CHECK:         %[[I:.*]] = arith.muli %arg0, %c2_i32
// CHECK:         %[[R:.*]] = arith.addi %[[I]], %arg1
// CHECK:         return %[[R]], %c0_i32
!b = memref<8x1024xf32, #tpu.memory_space<vmem>>
func.func @linear(%i: i32, %j: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 16, 64>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @flat, window_bounds = array<i64: 8, 1024>}, {transform_indices = @flat, window_bounds = array<i64: 8, 1024>}]} {
  %z = arith.constant 0 : index
  %t = vector.load %x[%z, %z] : !b, vector<8x1024xf32>
  vector.store %t, %o[%z, %z] : !b, vector<8x1024xf32>
  return
}
func.func @flat(%i: i32, %j: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  %c64 = arith.constant 64 : i32
  %a = arith.muli %i, %c64 : i32
  %b = arith.addi %a, %j : i32
  return %b, %c0 : i32, i32
}

// -----

// The same linear map computed in wrapping i32 arithmetic. Divide 64 by
// the merge factor, not 2^32 + 64.
// CHECK-LABEL: func.func @wrapped(
// CHECK-SAME:    iteration_bounds = array<i64: 16, 2>
// CHECK-LABEL: func.func @wrap_map(
// CHECK:         %[[I:.*]] = arith.muli %arg0, %c2_i32
// CHECK:         %[[R:.*]] = arith.addi %[[I]], %arg1
// CHECK:         return %[[R]], %c0_i32
!b = memref<8x1024xf32, #tpu.memory_space<vmem>>
func.func @wrapped(%i: i32, %j: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 16, 64>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @wrap_map, window_bounds = array<i64: 8, 1024>}, {transform_indices = @wrap_map, window_bounds = array<i64: 8, 1024>}]} {
  %z = arith.constant 0 : index
  %t = vector.load %x[%z, %z] : !b, vector<8x1024xf32>
  vector.store %t, %o[%z, %z] : !b, vector<8x1024xf32>
  return
}
func.func @wrap_map(%i: i32, %j: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  %c = arith.constant 1073741840 : i32
  %four = arith.constant 4 : i32
  %large = arith.muli %i, %c : i32
  %a = arith.muli %large, %four : i32
  %b = arith.addi %a, %j : i32
  return %b, %c0 : i32, i32
}

// -----

// Not merged: blocks that are large already, a map with gaps, and parallel
// steps that all write one block.
// CHECK-LABEL: func.func @large(
// CHECK-SAME:    iteration_bounds = array<i64: 128>
!b = memref<256x1024xf32, #tpu.memory_space<vmem>>
func.func @large(%i: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 128>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @rows, window_bounds = array<i64: 256, 1024>}, {transform_indices = @rows, window_bounds = array<i64: 256, 1024>}]} {
  %z = arith.constant 0 : index
  %t = vector.load %x[%z, %z] : !b, vector<256x1024xf32>
  vector.store %t, %o[%z, %z] : !b, vector<256x1024xf32>
  return
}
func.func @rows(%i: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %i, %c0 : i32, i32
}

// -----

// CHECK-LABEL: func.func @gaps(
// CHECK-SAME:    iteration_bounds = array<i64: 4096>
!b = memref<8x1024xf32, #tpu.memory_space<vmem>>
func.func @gaps(%i: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 4096>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @every_other, window_bounds = array<i64: 8, 1024>}, {transform_indices = @rows, window_bounds = array<i64: 8, 1024>}]} {
  %z = arith.constant 0 : index
  %t = vector.load %x[%z, %z] : !b, vector<8x1024xf32>
  vector.store %t, %o[%z, %z] : !b, vector<8x1024xf32>
  return
}
func.func @every_other(%i: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  %c2 = arith.constant 2 : i32
  %a = arith.muli %i, %c2 : i32
  return %a, %c0 : i32, i32
}
func.func @rows(%i: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %i, %c0 : i32, i32
}

// -----

// A sum over an inner dimension: fine when the steps are in order, not when they
// are parallel.
// CHECK-LABEL: func.func @sum(
// CHECK-SAME:    iteration_bounds = array<i64: 8, 1>
!b = memref<8x1024xf32, #tpu.memory_space<vmem>>
func.func @sum(%i: i32, %k: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>], iteration_bounds = array<i64: 16, 64>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @inner, window_bounds = array<i64: 8, 1024>}, {transform_indices = @outer, window_bounds = array<i64: 8, 1024>}]} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %zero = arith.constant dense<0.0> : vector<8x1024xf32>
  %first = arith.cmpi eq, %k, %c0 : i32
  scf.if %first {
    vector.store %zero, %o[%z, %z] : !b, vector<8x1024xf32>
  }
  %t = vector.load %x[%z, %z] : !b, vector<8x1024xf32>
  %a = vector.load %o[%z, %z] : !b, vector<8x1024xf32>
  %s = arith.addf %a, %t : vector<8x1024xf32>
  vector.store %s, %o[%z, %z] : !b, vector<8x1024xf32>
  return
}
func.func @inner(%i: i32, %k: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %k, %c0 : i32, i32
}
func.func @outer(%i: i32, %k: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %i, %c0 : i32, i32
}

// -----

// CHECK-LABEL: func.func @parallel_sum(
// CHECK-SAME:    iteration_bounds = array<i64: 16, 64>
!b = memref<8x1024xf32, #tpu.memory_space<vmem>>
func.func @parallel_sum(%i: i32, %k: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 16, 64>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @inner, window_bounds = array<i64: 8, 1024>}, {transform_indices = @outer, window_bounds = array<i64: 8, 1024>}]} {
  %z = arith.constant 0 : index
  %t = vector.load %x[%z, %z] : !b, vector<8x1024xf32>
  %a = vector.load %o[%z, %z] : !b, vector<8x1024xf32>
  %s = arith.addf %a, %t : vector<8x1024xf32>
  vector.store %s, %o[%z, %z] : !b, vector<8x1024xf32>
  return
}
func.func @inner(%i: i32, %k: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %k, %c0 : i32, i32
}
func.func @outer(%i: i32, %k: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %i, %c0 : i32, i32
}

// -----

// All steps in one: libtpu knows that its index is 0, so 0 * 3 + n may not look
// like something that only the TPU knows (grid seed 30483: x + 0 kept -0 and
// denormals).
// THREE-LABEL: func.func @only(
// THREE-SAME:    iteration_bounds = array<i64: 1>
// THREE-NOT:     %arg0
// THREE:         scf.for %[[N:.*]] = %c0_i32 to %c3_i32
// THREE:           arith.sitofp %[[N]] : i32 to f32
// THREE-LABEL: func.func @rows(
!b = memref<8x1024xf32, #tpu.memory_space<vmem>>
func.func @only(%pid: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 3>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @rows, window_bounds = array<i64: 8, 1024>}, {transform_indices = @rows, window_bounds = array<i64: 8, 1024>}]} {
  %z = arith.constant 0 : index
  %f = arith.sitofp %pid : i32 to f32
  %v = vector.broadcast %f : f32 to vector<8x1024xf32>
  %t = vector.load %x[%z, %z] : !b, vector<8x1024xf32>
  %s = arith.addf %t, %v : vector<8x1024xf32>
  vector.store %s, %o[%z, %z] : !b, vector<8x1024xf32>
  return
}
func.func @rows(%pid: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %pid, %c0 : i32, i32
}
