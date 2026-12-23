// --tuda-mosaic-loop-opt, index-set splitting and unswitching (unrolling
// off).
// REQUIRES: mosaic
// RUN: %tpu_opt %s "--tuda-mosaic-loop-opt=unroll=false" %tpu_opt_flags | FileCheck %s

module @m {
  // if (r == 0) t = x; else t = t * y + x;
  // CHECK-LABEL: func.func @first(
  // CHECK-NOT:   scf.if
  // CHECK:       %[[R:.*]] = scf.for %{{.*}} = %c1_i32 to %c100_i32 step %c1_i32 iter_args(%[[T:.*]] = %arg0)
  // CHECK-NEXT:    %[[M:.*]] = arith.mulf %[[T]], %arg1
  // CHECK-NEXT:    %[[A:.*]] = arith.addf %[[M]], %arg0
  // CHECK-NEXT:    scf.yield %[[A]]
  // CHECK:       return %[[R]]
  func.func @first(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c100 = arith.constant 100 : i32
    %r = scf.for %i = %c0 to %c100 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %c = arith.cmpi eq, %i, %c0 : i32
      %q = scf.if %c -> (vector<8x128xf32>) {
        scf.yield %x : vector<8x128xf32>
      } else {
        %m = arith.mulf %t, %y : vector<8x128xf32>
        %a = arith.addf %m, %x : vector<8x128xf32>
        scf.yield %a : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // The last of 4, 7, ..., 40, through an index cast, a widened i1 and a
  // negation: three rounds of the loop body, then one with the exp.
  // CHECK-LABEL: func.func @last(
  // CHECK-NOT:   scf.if
  // CHECK:       scf.for %{{.*}} = %c4_i32 to %c40_i32 step %c3_i32
  // CHECK-NEXT:    arith.mulf
  // CHECK-NEXT:    scf.yield
  // CHECK:       arith.mulf
  // CHECK-NEXT:  math.exp
  // CHECK-NEXT:  return
  func.func @last(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c41 = arith.constant 41 : i32
    %k40 = arith.constant 40 : index
    %true = arith.constant true
    %r = scf.for %i = %c4 to %c41 step %c3 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %ii = arith.index_cast %i : i32 to index
      %ne = arith.cmpi ne, %ii, %k40 : index
      %w = arith.extsi %ne : i1 to i32
      %c = arith.cmpi eq, %w, %c0 : i32
      %m = arith.mulf %t, %y : vector<8x128xf32>
      %q = scf.if %c -> (vector<8x128xf32>) {
        %e = math.exp %m : vector<8x128xf32>
        scf.yield %e : vector<8x128xf32>
      } else {
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // 10 <= r < 20: three loops.
  // CHECK-LABEL: func.func @range(
  // CHECK-NOT:   scf.if
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c10_i32 step %c1_i32
  // CHECK-NEXT:    arith.addf
  // CHECK-NEXT:    scf.yield
  // CHECK:       scf.for %{{.*}} = %c10_i32 to %c20_i32 step %c1_i32
  // CHECK-NEXT:    arith.mulf
  // CHECK-NEXT:    scf.yield
  // CHECK:       scf.for %{{.*}} = %c20_i32 to %c64_i32 step %c1_i32
  // CHECK-NEXT:    arith.addf
  // CHECK-NEXT:    scf.yield
  func.func @range(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c10 = arith.constant 10 : i32
    %c20 = arith.constant 20 : i32
    %c64 = arith.constant 64 : i32
    %r = scf.for %i = %c0 to %c64 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %p = arith.cmpi sge, %i, %c10 : i32
      %n = arith.cmpi slt, %i, %c20 : i32
      %c = arith.andi %p, %n : i1
      %q = scf.if %c -> (vector<8x128xf32>) {
        %m = arith.mulf %t, %y : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      } else {
        %m = arith.addf %t, %y : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // r == 0 && flag: the first iteration keeps the test of the flag, the
  // others lose both.
  // CHECK-LABEL: func.func @first_and_flag(
  // CHECK:       scf.if %arg2
  // CHECK:       scf.for %{{.*}} = %c1_i32 to %c50_i32
  // CHECK-NOT:   scf.if
  // CHECK:       return
  func.func @first_and_flag(%x: vector<8x128xf32>, %y: vector<8x128xf32>, %flag: i1) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c50 = arith.constant 50 : i32
    %r = scf.for %i = %c0 to %c50 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %z = arith.cmpi eq, %i, %c0 : i32
      %c = arith.andi %z, %flag : i1
      %m = arith.mulf %t, %y : vector<8x128xf32>
      %q = scf.if %c -> (vector<8x128xf32>) {
        %e = math.exp %m : vector<8x128xf32>
        scf.yield %e : vector<8x128xf32>
      } else {
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // A condition that no iteration changes, any trip count: two loops.
  // CHECK-LABEL: func.func @unswitch(
  // CHECK:       scf.if %arg2
  // CHECK-NEXT:    scf.for
  // CHECK-NEXT:      math.exp
  // CHECK-NEXT:      scf.yield
  // CHECK:       } else {
  // CHECK-NEXT:    scf.for
  // CHECK-NEXT:      arith.mulf
  // CHECK-NEXT:      scf.yield
  // CHECK-NOT:   scf.if
  // CHECK:       return
  func.func @unswitch(%x: vector<8x128xf32>, %y: vector<8x128xf32>, %flag: i1, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %q = scf.if %flag -> (vector<8x128xf32>) {
        %e = math.exp %t : vector<8x128xf32>
        scf.yield %e : vector<8x128xf32>
      } else {
        %m = arith.mulf %t, %y : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // The bound is not known: the first iteration may not exist.
  // CHECK-LABEL: func.func @unknown_trip(
  // CHECK:       scf.for
  // CHECK:       scf.if
  func.func @unknown_trip(%x: vector<8x128xf32>, %y: vector<8x128xf32>, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %c = arith.cmpi eq, %i, %c0 : i32
      %q = scf.if %c -> (vector<8x128xf32>) {
        %e = math.exp %t : vector<8x128xf32>
        scf.yield %e : vector<8x128xf32>
      } else {
        %m = arith.mulf %t, %y : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // The condition depends on a carried value.
  // CHECK-LABEL: func.func @carried_condition(
  // CHECK:       scf.for
  // CHECK:       scf.if
  func.func @carried_condition(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c50 = arith.constant 50 : i32
    %r:2 = scf.for %i = %c0 to %c50 step %c1 iter_args(%t = %x, %k = %c1) -> (vector<8x128xf32>, i32) : i32 {
      %k2 = arith.muli %k, %k : i32
      %c = arith.cmpi eq, %k2, %i : i32
      %q = scf.if %c -> (vector<8x128xf32>) {
        %e = math.exp %t : vector<8x128xf32>
        scf.yield %e : vector<8x128xf32>
      } else {
        %m = arith.mulf %t, %y : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      }
      %k3 = arith.addi %k2, %i : i32
      scf.yield %q, %k3 : vector<8x128xf32>, i32
    }
    return %r#0 : vector<8x128xf32>
  }

  // r % 0 has no value: nothing is known about the condition.
  // CHECK-LABEL: func.func @division_by_zero(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c50_i32
  // CHECK:       scf.if
  func.func @division_by_zero(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c50 = arith.constant 50 : i32
    %r = scf.for %i = %c0 to %c50 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %d = arith.remsi %c1, %i : i32
      %c = arith.cmpi eq, %d, %c0 : i32
      %q = scf.if %c -> (vector<8x128xf32>) {
        %e = math.exp %t : vector<8x128xf32>
        scf.yield %e : vector<8x128xf32>
      } else {
        %m = arith.mulf %t, %y : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // Loops with DMAs are left to the async-dma pass.
  // CHECK-LABEL: func.func @dma(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c8_i32
  // CHECK:       scf.if
  func.func @dma(%h: memref<64x128xf32, #tpu.memory_space<any>>, %a: memref<64x128xf32, #tpu.memory_space<vmem>>, %sem: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    scf.for %i = %c0 to %c8 step %c1 : i32 {
      %c = arith.cmpi sgt, %i, %c0 : i32
      scf.if %c {
        tpu.wait_dma source(%h : memref<64x128xf32, #tpu.memory_space<any>>) target(%a : memref<64x128xf32, #tpu.memory_space<vmem>>) target_semaphore(%sem : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) <wait_target = true>
      }
      tpu.enqueue_dma source(%h : memref<64x128xf32, #tpu.memory_space<any>>) target(%a : memref<64x128xf32, #tpu.memory_space<vmem>>) target_semaphore(%sem : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>)
    }
    return
  }
}
