// FoldLaneReplicatedExtractBroadcast in --tuda-mosaic-canonicalize-verify:
// folds `broadcast<M, N, M, 1>(extract<0, c, M, 1, M, L>(v))` when `v` is
// provably lane-replicated along dim 1, and leaves non-replicated vectors
// untouched.
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-canonicalize-verify %tpu_opt_flags | FileCheck %s

// 1. Direct broadcast source: broadcast(extract(broadcast(col))) -> broadcast(col).
// CHECK-LABEL: func.func @direct_broadcast(
// CHECK-NOT:   vector.extract_strided_slice
// CHECK-NOT:   vector.multi_reduction
// CHECK:       %[[B:.*]] = vector.broadcast %{{.*}} : vector<8x1xf32> to vector<8x256xf32>
// CHECK:       return %[[B]]
module @m1 {
  func.func @direct_broadcast(%col: vector<8x1xf32>) -> vector<8x256xf32> {
    %v = vector.broadcast %col : vector<8x1xf32> to vector<8x128xf32>
    %s = vector.extract_strided_slice %v offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<8x128xf32> to vector<8x1xf32>
    %b = vector.broadcast %s : vector<8x1xf32> to vector<8x256xf32>
    return %b : vector<8x256xf32>
  }
}

// -----

// 2. Same-width N == L on a lane-replicated elementwise result: folds to %v itself.
// CHECK-LABEL: func.func @same_width_identity(
// CHECK-NOT:   vector.extract_strided_slice
// CHECK-NOT:   vector.multi_reduction
// CHECK:       %[[M:.*]] = arith.maximumf
// CHECK-NEXT:  return %[[M]] : vector<8x128xf32>
module @m2 {
  func.func @same_width_identity(%a: vector<8x1xf32>, %b: vector<8x1xf32>) -> vector<8x128xf32> {
    %va = vector.broadcast %a : vector<8x1xf32> to vector<8x128xf32>
    %vb = vector.broadcast %b : vector<8x1xf32> to vector<8x128xf32>
    %m = arith.maximumf %va, %vb : vector<8x128xf32>
    %s = vector.extract_strided_slice %m offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<8x128xf32> to vector<8x1xf32>
    %r = vector.broadcast %s : vector<8x1xf32> to vector<8x128xf32>
    return %r : vector<8x128xf32>
  }
}

// -----

// 3. Elementwise chain on Mx128 widened to Mx512 (Flash Attention m_next):
//    rewrites extract_strided_slice + broadcast to multi_reduction <maximumf>.
// CHECK-LABEL: func.func @elementwise_widened(
// CHECK-NOT:   vector.extract_strided_slice
// CHECK:       %[[M:.*]] = arith.maximumf
// CHECK:       %[[RED:.*]] = vector.multi_reduction <maximumf>, %[[M]], %{{.*}} [1] : vector<8x128xf32> to vector<8xf32>
// CHECK-NEXT:  %[[COL:.*]] = vector.shape_cast %[[RED]] : vector<8xf32> to vector<8x1xf32>
// CHECK-NEXT:  %[[OUT:.*]] = vector.broadcast %[[COL]] : vector<8x1xf32> to vector<8x512xf32>
// CHECK-NEXT:  return %[[OUT]]
module @m3 {
  func.func @elementwise_widened(%a: vector<8x1xf32>, %b: vector<8x1xf32>) -> vector<8x512xf32> {
    %va = vector.broadcast %a : vector<8x1xf32> to vector<8x128xf32>
    %vb = vector.broadcast %b : vector<8x1xf32> to vector<8x128xf32>
    %m = arith.maximumf %va, %vb : vector<8x128xf32>
    %s = vector.extract_strided_slice %m offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<8x128xf32> to vector<8x1xf32>
    %r = vector.broadcast %s : vector<8x1xf32> to vector<8x512xf32>
    return %r : vector<8x512xf32>
  }
}

// -----

// 4. Kernel-private VMEM scratch operand with base init + inductive self-update
//    (Flash Attention m_s / W8A8 GEMM sx): proven lane-replicated!
// CHECK-LABEL: func.func @scratch_inductive(
// CHECK-NOT:   vector.extract_strided_slice
// CHECK:       arith.maximumf
// CHECK-NEXT:  vector.store
// CHECK-NEXT:  %[[REL:.*]] = vector.load
// CHECK-NEXT:  %[[RED:.*]] = vector.multi_reduction <maximumf>, %[[REL]], %{{.*}} [1] : vector<8x128xf32> to vector<8xf32>
// CHECK-NEXT:  %[[COL:.*]] = vector.shape_cast %[[RED]] : vector<8xf32> to vector<8x1xf32>
// CHECK-NEXT:  vector.broadcast %[[COL]] : vector<8x1xf32> to vector<8x256xf32>
module @m4 {
  func.func @scratch_inductive(%step: i32,
                               %in_col: memref<8x128xf32, #tpu.memory_space<vmem>>,
                               %out: memref<8x256xf32, #tpu.memory_space<vmem>>,
                               %sx: memref<8x128xf32, #tpu.memory_space<vmem>>)
      attributes {dimension_semantics = [#tpu.dimension_semantics<arbitrary>],
                  iteration_bounds = array<i64: 4>,
                  scalar_prefetch = 0 : i64,
                  scratch_operands = 1 : i64,
                  tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %is0 = arith.cmpi eq, %step, %c0_i32 : i32
    scf.if %is0 {
      %neg_inf = arith.constant dense<0xFF800000> : vector<8x128xf32>
      vector.store %neg_inf, %sx[%c0, %c0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    }
    %x = vector.load %in_col[%c0, %c0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %init = arith.constant dense<0xFF800000> : vector<8xf32>
    %xmax1 = vector.multi_reduction <maximumf>, %x, %init [1] : vector<8x128xf32> to vector<8xf32>
    %xcol = vector.shape_cast %xmax1 : vector<8xf32> to vector<8x1xf32>
    %xb = vector.broadcast %xcol : vector<8x1xf32> to vector<8x128xf32>
    %prev = vector.load %sx[%c0, %c0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %next = arith.maximumf %prev, %xb : vector<8x128xf32>
    vector.store %next, %sx[%c0, %c0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %reloaded = vector.load %sx[%c0, %c0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %sl = vector.extract_strided_slice %reloaded offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<8x128xf32> to vector<8x1xf32>
    %wide = vector.broadcast %sl : vector<8x1xf32> to vector<8x256xf32>
    vector.store %wide, %out[%c0, %c0] : memref<8x256xf32, #tpu.memory_space<vmem>>, vector<8x256xf32>
    return
  }
}

// -----

// 5. Loop-carried lane-replicated accumulator through scf.for + math.rsqrt:
//    proven lane-replicated!
// CHECK-LABEL: func.func @scf_for_carried(
// CHECK-NOT:   vector.extract_strided_slice
// CHECK:       %[[FOR:.*]] = scf.for
// CHECK:       %[[INV:.*]] = math.rsqrt %[[FOR]] : vector<8x128xf32>
// CHECK:       %[[RED:.*]] = vector.multi_reduction <maximumf>, %[[INV]], %{{.*}} [1] : vector<8x128xf32> to vector<8xf32>
// CHECK-NEXT:  %[[COL:.*]] = vector.shape_cast %[[RED]] : vector<8xf32> to vector<8x1xf32>
// CHECK-NEXT:  %[[OUT:.*]] = vector.broadcast %[[COL]] : vector<8x1xf32> to vector<8x256xf32>
// CHECK-NEXT:  return %[[OUT]]
module @m5 {
  func.func @scf_for_carried(%col: vector<8x1xf32>) -> vector<8x256xf32> {
    %c0 = arith.constant 0 : index
    %c4 = arith.constant 4 : index
    %c1 = arith.constant 1 : index
    %zero = arith.constant dense<1.000000e-06> : vector<8x128xf32>
    %step_v = vector.broadcast %col : vector<8x1xf32> to vector<8x128xf32>
    %acc = scf.for %i = %c0 to %c4 step %c1 iter_args(%cur = %zero) -> (vector<8x128xf32>) {
      %nxt = arith.addf %cur, %step_v : vector<8x128xf32>
      scf.yield %nxt : vector<8x128xf32>
    }
    %inv = math.rsqrt %acc : vector<8x128xf32>
    %sl = vector.extract_strided_slice %inv offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<8x128xf32> to vector<8x1xf32>
    %wide = vector.broadcast %sl : vector<8x1xf32> to vector<8x256xf32>
    return %wide : vector<8x256xf32>
  }
}

// -----

// 6. Negative soundness check: non-replicated input vector MUST keep
//    extract_strided_slice and MUST NOT emit multi_reduction!
// CHECK-LABEL: func.func @non_replicated_preserved(
// CHECK:       %[[SL:.*]] = vector.extract_strided_slice %arg0 offsets = [0, 0], sizes = [8, 1], strides = [1, 1]
// CHECK-NEXT:  %[[BC:.*]] = vector.broadcast %[[SL]] : vector<8x1xf32> to vector<8x256xf32>
// CHECK-NEXT:  return %[[BC]]
module @m6 {
  func.func @non_replicated_preserved(%v: vector<8x128xf32>) -> vector<8x256xf32> {
    %s = vector.extract_strided_slice %v offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<8x128xf32> to vector<8x1xf32>
    %b = vector.broadcast %s : vector<8x1xf32> to vector<8x256xf32>
    return %b : vector<8x256xf32>
  }
}
