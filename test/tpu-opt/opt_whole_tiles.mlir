// Rotations can take an entire tile of VMEM each. Test the two unrollers
// independently: the first may not leave a dangerous loop to the second.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --tuda-mosaic-tile-widen | FileCheck %s --check-prefix=WIDEN
// RUN: %tpu_opt %s --tuda-mosaic-tile-widen=vmem-limit-bytes=33554432 | FileCheck %s --check-prefix=ROOM
// RUN: %tpu_opt %s --tuda-mosaic-loop-opt=vmem-limit-bytes=4194304 | FileCheck %s --check-prefix=TIGHT
// RUN: %tpu_opt %s --tuda-mosaic-loop-opt | FileCheck %s --check-prefix=LOOP

// Large seed 70: 23 independent, one-MiB rotations. Keep this loop unless
// there is room for the straight-line code.
// WIDEN-LABEL: func.func @independent(
// WIDEN:         scf.for
// WIDEN:           tpu.dynamic_rotate
// ROOM-LABEL: func.func @independent(
// ROOM-NOT:     scf.for
// ROOM:         tpu.dynamic_rotate
// ROOM:         tpu.dynamic_rotate
func.func @independent(%x: vector<128x2048xi32>) -> vector<128x2048xi32> {
  %c1 = arith.constant 1 : i32
  %c24 = arith.constant 24 : i32
  %r = scf.for %i = %c1 to %c24 step %c1 iter_args(%a = %x) -> (vector<128x2048xi32>) : i32 {
    %t = tpu.dynamic_rotate %x by %i dim 1 : vector<128x2048xi32>, i32 -> vector<128x2048xi32>
    %b = arith.addi %a, %t : vector<128x2048xi32>
    scf.yield %b : vector<128x2048xi32>
  }
  return %r : vector<128x2048xi32>
}

// The same rotations of the previous iteration's result take turns.
// WIDEN-LABEL: func.func @carried(
// WIDEN-NOT:     scf.for
// WIDEN:         tpu.dynamic_rotate
// WIDEN:         tpu.dynamic_rotate
func.func @carried(%x: vector<128x2048xi32>) -> vector<128x2048xi32> {
  %c1 = arith.constant 1 : i32
  %c24 = arith.constant 24 : i32
  %r = scf.for %i = %c1 to %c24 step %c1 iter_args(%a = %x) -> (vector<128x2048xi32>) : i32 {
    %t = tpu.dynamic_rotate %a by %i dim 1 : vector<128x2048xi32>, i32 -> vector<128x2048xi32>
    %b = arith.addi %x, %t : vector<128x2048xi32>
    scf.yield %b : vector<128x2048xi32>
  }
  return %r : vector<128x2048xi32>
}

// Three one-MiB rotations fit by default, but not in a four-MiB budget
// after reserving space for libtpu.
// TIGHT-LABEL: func.func @short(
// TIGHT:         scf.for
// TIGHT:           tpu.dynamic_rotate
// LOOP-LABEL: func.func @short(
// LOOP-NOT:     scf.for
// LOOP:         tpu.dynamic_rotate
// LOOP:         tpu.dynamic_rotate
func.func @short(%x: vector<128x2048xi32>) -> vector<128x2048xi32> {
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %r = scf.for %i = %c1 to %c4 step %c1 iter_args(%a = %x) -> (vector<128x2048xi32>) : i32 {
    %t = tpu.dynamic_rotate %x by %i dim 1 : vector<128x2048xi32>, i32 -> vector<128x2048xi32>
    %b = arith.addi %a, %t : vector<128x2048xi32>
    scf.yield %b : vector<128x2048xi32>
  }
  return %r : vector<128x2048xi32>
}

// Even an explicit request to merge 16 steps must fit the VMEM budget.
// Two double-buffered windows take 512 KiB per step; seven independent
// rotations take another 896 KiB, in addition to the 2 MiB reserve.
// RUN: %tpu_opt %s "--tuda-mosaic-merge-steps=steps=16 vmem-limit-bytes=4194304" | FileCheck %s --check-prefix=MERGE
// MERGE-LABEL: func.func @filter(
// MERGE-SAME:    iteration_bounds = array<i64: 512>
// MERGE-SAME:    window_bounds = array<i64: 128, 512>
!b = memref<64x512xf32, #tpu.memory_space<vmem>>
func.func @filter(%pid: i32, %x: !b, %o: !b) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 1024>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @rows, window_bounds = array<i64: 64, 512>}, {transform_indices = @rows, window_bounds = array<i64: 64, 512>}]} {
  %z = arith.constant 0 : index
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %v = vector.load %x[%z, %z] : !b, vector<64x512xf32>
  %r = scf.for %i = %c1 to %c8 step %c1 iter_args(%a = %v) -> (vector<64x512xf32>) : i32 {
    %t = tpu.dynamic_rotate %v by %i dim 1 : vector<64x512xf32>, i32 -> vector<64x512xf32>
    %b = arith.addf %a, %t : vector<64x512xf32>
    scf.yield %b : vector<64x512xf32>
  }
  vector.store %r, %o[%z, %z] : !b, vector<64x512xf32>
  return
}
func.func @rows(%pid: i32) -> (i32, i32) {
  %c0 = arith.constant 0 : i32
  return %pid, %c0 : i32, i32
}

// The FIR filter of test/tpu/plain. 16 rotations of one MiB are too much next to
// the windows, but not chunk by chunk, where the loop can then be unrolled.
// RUN: %tpu_opt %s --tuda-mosaic-tile-widen --tuda-mosaic-loop-opt | FileCheck %s --check-prefix=FILTER
// FILTER-LABEL: func.func @taps16(
// FILTER:         scf.for %{{.*}} = %c0_i32 to %c64_i32 step %c8_i32
// FILTER-NOT:       scf.for
// FILTER-COUNT-16:  tpu.dynamic_rotate {{.*}} : vector<8x4096xf32>
// FILTER-NOT:     scf.for
// FILTER-LABEL: func.func @two_filters(
!w = memref<64x4096xf32, #tpu.memory_space<vmem>>
func.func @taps16(%pid: i32, %x: !w, %o: !w) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 128>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @rows, window_bounds = array<i64: 64, 4096>}, {transform_indices = @rows, window_bounds = array<i64: 64, 4096>}]} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  %v = vector.load %x[%z, %z] : !w, vector<64x4096xf32>
  %r = scf.for %i = %c0 to %c16 step %c1 iter_args(%a = %v) -> (vector<64x4096xf32>) : i32 {
    %t = tpu.dynamic_rotate %v by %i dim 1 : vector<64x4096xf32>, i32 -> vector<64x4096xf32>
    %b = arith.addf %a, %t : vector<64x4096xf32>
    scf.yield %b : vector<64x4096xf32>
  }
  vector.store %r, %o[%z, %z] : !w, vector<64x4096xf32>
  return
}

// Large seed 38: each loop on its own needs less than the available
// 12 MiB; unrolling both at once exceeds it. In chunks both fit.
// WIDEN-LABEL: func.func @two_filters(
// WIDEN:         scf.for %{{.*}} = %c0_i32 to %c64_i32 step %c16_i32
// WIDEN-COUNT-15:  tpu.dynamic_rotate {{.*}} : vector<16x4096xbf16>
// WIDEN:           scf.for
// WIDEN:             tpu.dynamic_rotate {{.*}} : vector<16x4096xbf16>
!h = memref<64x4096xbf16, #tpu.memory_space<vmem>>
func.func @two_filters(%pid: i32, %x: !h, %o: !h) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 16>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @rows, window_bounds = array<i64: 64, 4096>}, {transform_indices = @rows, window_bounds = array<i64: 64, 4096>}]} {
  %z = arith.constant 0 : index
  %c1 = arith.constant 1 : i32
  %c16 = arith.constant 16 : i32
  %c24 = arith.constant 24 : i32
  %v = vector.load %x[%z, %z] : !h, vector<64x4096xbf16>
  %r = scf.for %i = %c1 to %c16 step %c1 iter_args(%a = %v) -> (vector<64x4096xbf16>) : i32 {
    %t = tpu.dynamic_rotate %v by %i dim 1 : vector<64x4096xbf16>, i32 -> vector<64x4096xbf16>
    %b = arith.addf %a, %t : vector<64x4096xbf16>
    scf.yield %b : vector<64x4096xbf16>
  }
  %s = scf.for %j = %c1 to %c24 step %c1 iter_args(%a = %r) -> (vector<64x4096xbf16>) : i32 {
    %t = tpu.dynamic_rotate %v by %j dim 1 : vector<64x4096xbf16>, i32 -> vector<64x4096xbf16>
    %b = arith.addf %a, %t : vector<64x4096xbf16>
    scf.yield %b : vector<64x4096xbf16>
  }
  vector.store %s, %o[%z, %z] : !h, vector<64x4096xbf16>
  return
}
