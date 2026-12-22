// Scalar ternaries, a run-time grid extent ("?"), tuda::transpose and
// TUDA_TRACE_START / tuda::trace_stop,
// compiled from Inputs/kernels.cpp at test time.
// REQUIRES: clangir
// RUN: %cir_compile %inputs/kernels.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=ternaries %tpu_opt_flags | FileCheck %s

// CHECK-LABEL: func.func @ternaries(
// CHECK-SAME:  %{{[a-z0-9]+}}: i32, %[[G:[a-z0-9]+]]: i32,
// CHECK-SAME:  iteration_bounds = array<i64: 4, -9223372036854775808>
// CHECK:       %[[N:.*]] = tpu.iteration_bound 1 : i32
// CHECK:       %[[GT:.*]] = arith.cmpi sgt, %[[G]],
// CHECK-NEXT:  %[[SUB:.*]] = arith.subi %[[G]],
// CHECK-NEXT:  %[[PREV:.*]] = arith.select %[[GT]], %[[SUB]],
// CHECK:       %[[Q:.*]] = scf.if %{{.*}} -> (i32) {
// CHECK-NEXT:    %[[DIV:.*]] = arith.divsi %[[N]], %[[G]] : i32
// CHECK-NEXT:    scf.yield %[[DIV]]
// CHECK:       arith.addi %[[PREV]], %[[Q]] : i32
// CHECK:       "tpu.trace_start"() <{level = 10 : i32, message = "transpose"}>
// CHECK:       tpu.transpose %{{.*}}, [1, 0] : vector<128x256xf32> -> vector<256x128xf32>
// CHECK:       tpu.vector_store
// CHECK-NEXT:  "tpu.trace_stop"()
