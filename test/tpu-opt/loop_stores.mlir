// libtpu drops a store that only a later iteration reads, as it compares the
// address of the load with that of the store in the same iteration. The store's
// address gets a term that is 0 but not known to be, (r * (r + 1)) & 1.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --split-input-file --verify-diagnostics --tuda-mosaic-canonicalize-verify | FileCheck %s

// CHECK-LABEL: func.func @shift(
// CHECK:         scf.for %[[R:.*]] = %c0_i32
// CHECK:           %[[NEXT:.*]] = arith.addi %[[R]], %c8_i32
// CHECK:           %[[R1:.*]] = arith.addi %[[R]], %c1_i32
// CHECK:           %[[EVEN:.*]] = arith.muli %[[R]], %[[R1]]
// CHECK:           %[[BIT:.*]] = arith.andi %[[EVEN]], %c1_i32
// CHECK:           %[[ZERO:.*]] = arith.muli %[[BIT]], %c8_i32
// CHECK:           %[[ROW:.*]] = arith.addi %[[NEXT]], %[[ZERO]]
// CHECK:           %[[INDEX:.*]] = arith.index_cast %[[ROW]]
// CHECK:           vector.store %{{.*}}, %arg2[%[[INDEX]], %c0]
!b = memref<40x128xf32, #tpu.memory_space<vmem>>
func.func @shift(%pid: i32, %x: !b, %s: !b) attributes {iteration_bounds = array<i64: 2>, scratch_operands = 1 : i64} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c8 = arith.constant 8 : i32
  %c32 = arith.constant 32 : i32
  scf.for %r = %c0 to %c32 step %c8 : i32 {
    %i = arith.index_cast %r : i32 to index
    %a = vector.load %s[%i, %z] : !b, vector<8x128xf32>
    vector.store %a, %x[%i, %z] : !b, vector<8x128xf32>
    %n = arith.addi %r, %c8 : i32
    %j = arith.index_cast %n : i32 to index
    vector.store %a, %s[%j, %z] : !b, vector<8x128xf32>
  }
  return
}

// -----

// A copy reads the buffer as a load does. 16 rows of bf16 are one register.
// CHECK-LABEL: func.func @copied(
// CHECK:         scf.for %[[R:.*]] = %c0_i32
// CHECK:           %[[BIT:.*]] = arith.andi %{{.*}}, %c1_i32
// CHECK:           arith.muli %[[BIT]], %c16_i32
// CHECK:           vector.store
!b = memref<64x128xbf16, #tpu.memory_space<vmem>>
!v = memref<16x128xbf16, #tpu.memory_space<vmem>>
!s = memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
func.func @copied(%pid: i32, %x: !v, %s: !b, %sem: !s) attributes {iteration_bounds = array<i64: 1>, scratch_operands = 2 : i64} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c16 = arith.constant 16 : i32
  %c48 = arith.constant 48 : i32
  scf.for %r = %c0 to %c48 step %c16 : i32 {
    %from = tpu.memref_slice %s[%r, %c0] : !b -> !v
    tpu.enqueue_dma source(%from : !v) target(%x : !v) target_semaphore(%sem : !s)
    tpu.wait_dma source(%from : !v) target(%x : !v) target_semaphore(%sem : !s) <wait_target = true>
    %a = vector.load %x[%z, %z] : !v, vector<16x128xbf16>
    %n = arith.addi %r, %c16 : i32
    %j = arith.index_cast %n : i32 to index
    vector.store %a, %s[%j, %z] : !b, vector<16x128xbf16>
  }
  return
}

// -----

// The same rows, rows that have nothing to do with each other, and a buffer that
// is not the kernel's own: libtpu keeps these stores.
// CHECK-LABEL: func.func @kept(
// CHECK-NOT:     arith.andi
// CHECK:         return
!b = memref<40x128xf32, #tpu.memory_space<vmem>>
func.func @kept(%pid: i32, %x: !b, %s: !b, %t: !b) attributes {iteration_bounds = array<i64: 2>, scratch_operands = 2 : i64} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c8 = arith.constant 8 : i32
  %c24 = arith.constant 24 : index
  %c32 = arith.constant 32 : i32
  scf.for %r = %c0 to %c32 step %c8 : i32 {
    %i = arith.index_cast %r : i32 to index
    %n = arith.addi %r, %c8 : i32
    %j = arith.index_cast %n : i32 to index
    %a = vector.load %s[%i, %z] : !b, vector<8x128xf32>
    %b = vector.load %t[%i, %z] : !b, vector<8x128xf32>
    %c = vector.load %x[%i, %z] : !b, vector<8x128xf32>
    vector.store %b, %s[%i, %z] : !b, vector<8x128xf32>
    vector.store %a, %t[%c24, %z] : !b, vector<8x128xf32>
    vector.store %c, %x[%j, %z] : !b, vector<8x128xf32>
  }
  return
}

// -----

// The row stays at 3, which is not a multiple of 8, so that libtpu could not prove
// that the sum is a constant. The columns move and get the term.
// CHECK-LABEL: func.func @columns(
// CHECK:         %[[BIT:.*]] = arith.andi
// CHECK:         arith.muli %[[BIT]], %c128_i32
// CHECK:         vector.store %{{.*}}, %arg2[%c3, %{{.*}}]
!w = memref<8x640xf32, #tpu.memory_space<vmem>>
func.func @columns(%pid: i32, %x: !w, %s: !w) attributes {iteration_bounds = array<i64: 2>, scratch_operands = 1 : i64} {
  %row = arith.constant 3 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %c7 = arith.constant 7 : i32
  scf.for %j = %c0 to %c4 step %c1 : i32 {
    %o = arith.shli %j, %c7 : i32
    %i = arith.index_cast %o : i32 to index
    %a = vector.load %s[%row, %i] : !w, vector<1x128xf32>
    vector.store %a, %x[%row, %i] : !w, vector<1x128xf32>
    %n = arith.addi %j, %c1 : i32
    %p = arith.shli %n, %c7 : i32
    %q = arith.index_cast %p : i32 to index
    vector.store %a, %s[%row, %q] : !w, vector<1x128xf32>
  }
  return
}

// -----

// The load reads only half of what is stored at the same place, the next
// iteration the other half.
// CHECK-LABEL: func.func @half(
// CHECK:         arith.andi
// CHECK:         vector.store %{{.*}} : memref<40x128xf32, #tpu.memory_space<vmem>>, vector<16x128xf32>
!b = memref<40x128xf32, #tpu.memory_space<vmem>>
func.func @half(%pid: i32, %x: !b, %s: !b) attributes {iteration_bounds = array<i64: 2>, scratch_operands = 1 : i64} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c8 = arith.constant 8 : i32
  %c24 = arith.constant 24 : i32
  scf.for %r = %c0 to %c24 step %c8 : i32 {
    %i = arith.index_cast %r : i32 to index
    %a = vector.load %s[%i, %z] : !b, vector<8x128xf32>
    %b = vector.load %x[%i, %z] : !b, vector<16x128xf32>
    vector.store %a, %x[%i, %z] : !b, vector<8x128xf32>
    vector.store %b, %s[%i, %z] : !b, vector<16x128xf32>
  }
  return
}

// -----

// A scratch buffer keeps its contents from one step of the grid to the next, so that
// the grid is a loop, too.
// CHECK-LABEL: func.func @steps(
// CHECK:         %[[P1:.*]] = arith.addi %arg0, %c1_i32
// CHECK:         %[[EVEN:.*]] = arith.muli %arg0, %[[P1]]
// CHECK:         arith.andi %[[EVEN]], %c1_i32
// CHECK:         vector.store
!b = memref<40x128xf32, #tpu.memory_space<vmem>>
!v = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @steps(%pid: i32, %x: !v, %s: !b) attributes {iteration_bounds = array<i64: 4>, scratch_operands = 1 : i64} {
  %z = arith.constant 0 : index
  %c8 = arith.constant 8 : i32
  %r = arith.muli %pid, %c8 : i32
  %i = arith.index_cast %r : i32 to index
  %a = vector.load %s[%i, %z] : !b, vector<8x128xf32>
  vector.store %a, %x[%z, %z] : !v, vector<8x128xf32>
  %n = arith.addi %r, %c8 : i32
  %j = arith.index_cast %n : i32 to index
  vector.store %a, %s[%j, %z] : !b, vector<8x128xf32>
  return
}

// -----

// The term comes from the loop index, not from the masked one: libtpu knows that the
// latter is even, and that the term is 0 then.
// CHECK-LABEL: func.func @even(
// CHECK:         scf.for %[[R:.*]] = %c0_i32
// CHECK:           %[[R1:.*]] = arith.addi %[[R]], %c1_i32
// CHECK:           arith.muli %[[R]], %[[R1]]
// CHECK:           vector.store
!b = memref<40x128xf32, #tpu.memory_space<vmem>>
func.func @even(%pid: i32, %x: !b, %s: !b) attributes {iteration_bounds = array<i64: 1>, scratch_operands = 1 : i64} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c4 = arith.constant 4 : i32
  %c8 = arith.constant 8 : i32
  %c32 = arith.constant 32 : i32
  %m = arith.constant -8 : i32
  scf.for %r = %c0 to %c32 step %c4 : i32 {
    %q = arith.andi %r, %m : i32
    %i = arith.index_cast %q : i32 to index
    %a = vector.load %s[%i, %z] : !b, vector<8x128xf32>
    vector.store %a, %x[%i, %z] : !b, vector<8x128xf32>
    %n = arith.addi %q, %c8 : i32
    %j = arith.index_cast %n : i32 to index
    vector.store %a, %s[%j, %z] : !b, vector<8x128xf32>
  }
  return
}

// -----

// 2^40 paths lead to the loop index. The doubled term wraps to zero,
// leaving just r. The store at r + 8 still feeds the next iteration.
// CHECK-LABEL: func.func @doubled(
// CHECK:         scf.for %[[ROW:.*]] =
// CHECK-NEXT:      %[[I:.*]] = arith.index_cast %[[ROW]]
// CHECK:           vector.load %arg2[%[[I]], %c0]
// CHECK:         arith.andi
// CHECK:         vector.store %{{.*}}, %arg2[
!b = memref<40x128xf32, #tpu.memory_space<vmem>>
func.func @doubled(%pid: i32, %x: !b, %s: !b) attributes {iteration_bounds = array<i64: 2>, scratch_operands = 1 : i64} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c32 = arith.constant 32 : i32
  %c8 = arith.constant 8 : i32
  scf.for %r = %c0 to %c32 step %c8 : i32 {
    %d1 = arith.addi %r, %r : i32
    %d2 = arith.addi %d1, %d1 : i32
    %d3 = arith.addi %d2, %d2 : i32
    %d4 = arith.addi %d3, %d3 : i32
    %d5 = arith.addi %d4, %d4 : i32
    %d6 = arith.addi %d5, %d5 : i32
    %d7 = arith.addi %d6, %d6 : i32
    %d8 = arith.addi %d7, %d7 : i32
    %d9 = arith.addi %d8, %d8 : i32
    %d10 = arith.addi %d9, %d9 : i32
    %d11 = arith.addi %d10, %d10 : i32
    %d12 = arith.addi %d11, %d11 : i32
    %d13 = arith.addi %d12, %d12 : i32
    %d14 = arith.addi %d13, %d13 : i32
    %d15 = arith.addi %d14, %d14 : i32
    %d16 = arith.addi %d15, %d15 : i32
    %d17 = arith.addi %d16, %d16 : i32
    %d18 = arith.addi %d17, %d17 : i32
    %d19 = arith.addi %d18, %d18 : i32
    %d20 = arith.addi %d19, %d19 : i32
    %d21 = arith.addi %d20, %d20 : i32
    %d22 = arith.addi %d21, %d21 : i32
    %d23 = arith.addi %d22, %d22 : i32
    %d24 = arith.addi %d23, %d23 : i32
    %d25 = arith.addi %d24, %d24 : i32
    %d26 = arith.addi %d25, %d25 : i32
    %d27 = arith.addi %d26, %d26 : i32
    %d28 = arith.addi %d27, %d27 : i32
    %d29 = arith.addi %d28, %d28 : i32
    %d30 = arith.addi %d29, %d29 : i32
    %d31 = arith.addi %d30, %d30 : i32
    %d32 = arith.addi %d31, %d31 : i32
    %d33 = arith.addi %d32, %d32 : i32
    %d34 = arith.addi %d33, %d33 : i32
    %d35 = arith.addi %d34, %d34 : i32
    %d36 = arith.addi %d35, %d35 : i32
    %d37 = arith.addi %d36, %d36 : i32
    %d38 = arith.addi %d37, %d37 : i32
    %d39 = arith.addi %d38, %d38 : i32
    %d40 = arith.addi %d39, %d39 : i32
    %row = arith.addi %d40, %r : i32
    %i = arith.index_cast %row : i32 to index
    %a = vector.load %s[%i, %z] : !b, vector<8x128xf32>
    vector.store %a, %x[%i, %z] : !b, vector<8x128xf32>
    %n = arith.addi %row, %c8 : i32
    %j = arith.index_cast %n : i32 to index
    vector.store %a, %s[%j, %z] : !b, vector<8x128xf32>
  }
  return
}
