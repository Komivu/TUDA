// --tuda-mosaic-loop-opt, unrolling.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --tuda-mosaic-loop-opt %tpu_opt_flags | FileCheck %s

module @m {
  // Small enough to disappear.
  // CHECK-LABEL: func.func @full(
  // CHECK-NOT:   scf.for
  // CHECK-COUNT-5: arith.mulf
  // CHECK-NOT:   arith.mulf
  // CHECK:       return
  func.func @full(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c5 = arith.constant 5 : i32
    %r = scf.for %i = %c0 to %c5 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %m = arith.mulf %t, %y : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // 16 copies would leave a rest of 100 iterations, 10 do not.
  // CHECK-LABEL: func.func @divisor(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c100_i32 step %c10_i32
  // CHECK-COUNT-10: arith.mulf
  // CHECK-NOT:   arith.mulf
  // CHECK:       return
  func.func @divisor(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c100 = arith.constant 100 : i32
    %r = scf.for %i = %c0 to %c100 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %m = arith.mulf %t, %y : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // -3, 0, ..., 300 (102 iterations; the last step is cut short by the
  // bound) with the induction variable in use: 6 copies are left over.
  // CHECK-LABEL: func.func @iv(
  // CHECK:       scf.for %{{.*}} = %c-3_i32 to %{{.*}} step %{{.*}} iter_args
  // CHECK:       return
  func.func @iv(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c3 = arith.constant 3 : i32
    %cm3 = arith.constant -3 : i32
    %c302 = arith.constant 302 : i32
    %r = scf.for %i = %cm3 to %c302 step %c3 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %f = arith.sitofp %i : i32 to f32
      %b = vector.broadcast %f : f32 to vector<8x128xf32>
      %m = arith.mulf %t, %b : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // 67 is prime: four rounds of 16 copies and three more.
  // CHECK-LABEL: func.func @rest(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c64_i32 step %c16_i32
  // CHECK-COUNT-16: arith.mulf
  // CHECK-NEXT:  scf.yield
  // CHECK-COUNT-3: arith.mulf
  // CHECK-NOT:   arith.mulf
  // CHECK:       return
  func.func @rest(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c67 = arith.constant 67 : i32
    %r = scf.for %i = %c0 to %c67 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %m = arith.mulf %t, %y : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // r % 3 == 1 is constant in each copy.
  // CHECK-LABEL: func.func @periodic(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c300_i32 step %c15_i32
  // CHECK-NOT:   scf.if
  // CHECK:       return
  func.func @periodic(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %c300 = arith.constant 300 : i32
    %r = scf.for %i = %c0 to %c300 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %p = arith.remsi %i, %c3 : i32
      %c = arith.cmpi eq, %p, %c1 : i32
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

  // The inner loop disappears, then the outer one is unrolled.
  // CHECK-LABEL: func.func @nest(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c100_i32 step %c10_i32
  // CHECK-NOT:   scf.for
  // CHECK-COUNT-40: arith.mulf
  // CHECK-NOT:   arith.mulf
  // CHECK:       return
  func.func @nest(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %c100 = arith.constant 100 : i32
    %r = scf.for %i = %c0 to %c100 step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %q = scf.for %j = %c0 to %c4 step %c1 iter_args(%s = %t) -> (vector<8x128xf32>) : i32 {
        %m = arith.mulf %s, %y : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // Bounds not known, and a loop over scalars: left alone.
  // CHECK-LABEL: func.func @dynamic(
  // CHECK:       scf.for
  // CHECK-COUNT-1: arith.mulf
  // CHECK-NOT:   arith.mulf
  // CHECK:       return
  func.func @dynamic(%x: vector<8x128xf32>, %y: vector<8x128xf32>, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %m = arith.mulf %t, %y : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // CHECK-LABEL: func.func @scalars(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c8_i32 step %c1_i32
  func.func @scalars(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%t = %n) -> (i32) : i32 {
      %m = arith.muli %t, %n : i32
      scf.yield %m : i32
    }
    return %r : i32
  }

  // The value after the last iteration would not fit an i32.
  // CHECK-LABEL: func.func @near_overflow(
  // CHECK:       scf.for
  // CHECK-COUNT-1: arith.mulf
  // CHECK-NOT:   arith.mulf
  // CHECK:       return
  func.func @near_overflow(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
    %lb = arith.constant 2147483000 : i32
    %ub = arith.constant 2147483647 : i32
    %st = arith.constant 100 : i32
    %r = scf.for %i = %lb to %ub step %st iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %m = arith.mulf %t, %y : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // One copy is over the size limit already.
  // CHECK-LABEL: func.func @big(
  // CHECK:       scf.for
  // CHECK-COUNT-1: arith.divf
  // CHECK-NOT:   arith.divf
  // CHECK:       return
  func.func @big(%x: vector<512x512xf32>, %y: vector<512x512xf32>) -> vector<512x512xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%t = %x) -> (vector<512x512xf32>) : i32 {
      %m = arith.divf %y, %t : vector<512x512xf32>
      scf.yield %m : vector<512x512xf32>
    }
    return %r : vector<512x512xf32>
  }

  // Semaphores.
  // CHECK-LABEL: func.func @semaphore(
  // CHECK:       scf.for %{{.*}} = %c0_i32 to %c4_i32 step %c1_i32
  func.func @semaphore(%x: vector<8x128xf32>, %a: memref<8x128xf32, #tpu.memory_space<vmem>>, %sem: memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>) {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    scf.for %i = %c0 to %c4 step %c1 : i32 {
      tpu.sem_wait %sem, %c1 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
      tpu.vector_store %a[%z, %z], %x <strides = []> : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>,
    }
    return
  }
}
