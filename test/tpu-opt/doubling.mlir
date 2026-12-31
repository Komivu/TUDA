// REQUIRES: mosaic
// Consecutive i32 doublings are a modular scale, not an alignment hint.
// RUN: %tpu_opt %s --tuda-mosaic-canonicalize-verify | FileCheck %s

// CHECK-LABEL: func.func @scale(
// CHECK:         arith.constant 8 : i32
// CHECK-NOT:     arith.addi
// CHECK:         arith.muli
func.func @scale(%x: i32) -> i32 {
  %a = arith.addi %x, %x : i32
  %b = arith.addi %a, %a : i32
  %c = arith.addi %b, %b : i32
  return %c : i32
}

// A nonzero tile offset plus an exactly vanishing term.
// CHECK-LABEL: func.func @tile(
// CHECK-NEXT:    return %arg0 : i32
func.func @tile(%idx: i32, %y: i32) -> i32 {
  %k = arith.constant -2147483648 : i32
  %v = arith.muli %y, %k : i32
  %z = arith.addi %v, %v : i32
  %r = arith.addi %idx, %z : i32
  return %r : i32
}

// CHECK-LABEL: func.func @no_wrap(
// CHECK:         arith.addi {{.*}} overflow<nsw>
// CHECK:         arith.addi
func.func @no_wrap(%x: i32) -> i32 {
  %a = arith.addi %x, %x overflow<nsw> : i32
  %b = arith.addi %a, %a : i32
  return %b : i32
}

// A negative step and a nonzero base: gcd(24, 16) = 8. A different step
// or a different initial value need not be aligned, and arithmetic not used
// as an address keeps the original induction variable.
// CHECK-LABEL: func.func @down(
// CHECK:         scf.while
// CHECK:         ^bb0(%[[IV:.*]]: i32):
// CHECK:           %[[H:.*]] = tpu.assume_multiple %[[IV]], 8 : i32
// CHECK:           arith.index_cast %[[H]]
// CHECK:           arith.subi %[[IV]]
func.func @down(%buf: memref<32x128xf32, #tpu.memory_space<vmem>>, %v: vector<8x128xf32>) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c24 = arith.constant 24 : i32
  %c16 = arith.constant 16 : i32
  %r = scf.while (%i = %c24) : (i32) -> i32 {
    %p = arith.cmpi sge, %i, %c0 : i32
    scf.condition(%p) %i : i32
  } do {
  ^bb0(%i: i32):
    %idx = arith.index_cast %i : i32 to index
    vector.store %v, %buf[%idx, %z] : memref<32x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %next = arith.subi %i, %c16 : i32
    scf.yield %next : i32
  }
  return
}

// CHECK-LABEL: func.func @unknown_step(
// CHECK:         scf.while
// CHECK-NOT:     tpu.assume_multiple
// CHECK:         arith.index_cast
func.func @unknown_step(%buf: memref<32x128xf32, #tpu.memory_space<vmem>>, %v: vector<8x128xf32>, %step: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c24 = arith.constant 24 : i32
  %r = scf.while (%i = %c24) : (i32) -> i32 {
    %p = arith.cmpi sge, %i, %c0 : i32
    scf.condition(%p) %i : i32
  } do {
  ^bb0(%i: i32):
    %idx = arith.index_cast %i : i32 to index
    vector.store %v, %buf[%idx, %z] : memref<32x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %next = arith.subi %i, %step : i32
    scf.yield %next : i32
  }
  return
}
