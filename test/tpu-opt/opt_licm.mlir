// --tuda-mosaic-loop-opt, loop-invariant code motion (splitting and
// unrolling off).
// REQUIRES: mosaic
// RUN: %tpu_opt %s "--tuda-mosaic-loop-opt=unroll=false split=false" %tpu_opt_flags | FileCheck %s
// RUN: %tpu_opt %s "--tuda-mosaic-loop-opt=unroll=false split=false vmem-limit-bytes=8388608" %tpu_opt_flags | FileCheck %s --check-prefix=SMALL

module @m {
  // Any trip count: pure ops cannot trap. Out of both loops.
  // CHECK-LABEL: func.func @pure(
  // CHECK:       %[[E:.*]] = math.exp %arg0
  // CHECK:       %[[S:.*]] = arith.addf %[[E]], %arg0
  // CHECK:       scf.for
  // CHECK-NEXT:  scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
  // CHECK-NEXT:  arith.mulf %[[T]], %[[S]]
  func.func @pure(%x: vector<8x128xf32>, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %x) -> (vector<8x128xf32>) : i32 {
      %q = scf.for %j = %c0 to %n step %c1 iter_args(%t = %s) -> (vector<8x128xf32>) : i32 {
        %e = math.exp %x : vector<8x128xf32>
        %a = arith.addf %e, %x : vector<8x128xf32>
        %m = arith.mulf %t, %a : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // An op inside an scf.if might never run: it stays. A division by a value
  // that may be zero cannot move either.
  // CHECK-LABEL: func.func @speculative(
  // CHECK-NOT:   math.exp
  // CHECK-NOT:   arith.divsi
  // CHECK:       scf.for
  // CHECK:       arith.divsi
  // CHECK:       scf.if
  // CHECK:       math.exp
  func.func @speculative(%x: vector<8x128xf32>, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %d = arith.divsi %c1, %n : i32
      %c = arith.cmpi eq, %i, %d : i32
      %q = scf.if %c -> (vector<8x128xf32>) {
        %e = math.exp %x : vector<8x128xf32>
        %m = arith.mulf %t, %e : vector<8x128xf32>
        scf.yield %m : vector<8x128xf32>
      } else {
        scf.yield %t : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // A broadcast is cheap to make again: hoisted into a loop that has the
  // registers for it, left in one that carries more than fits; what is
  // computed from it with a costly op moves in both cases, with it.
  // CHECK-LABEL: func.func @broadcast_fits(
  // CHECK:       vector.broadcast
  // CHECK:       scf.for
  func.func @broadcast_fits(%x: vector<8x128xf32>, %f: f32, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %b = vector.broadcast %f : f32 to vector<8x128xf32>
      %m = arith.mulf %t, %b : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }
  // CHECK-LABEL: func.func @broadcast_does_not_fit(
  // CHECK-NOT:   vector.broadcast
  // CHECK:       scf.for
  // CHECK:       vector.broadcast
  func.func @broadcast_does_not_fit(%x: vector<256x256xf32>, %f: f32, %n: i32) -> vector<256x256xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<256x256xf32>) : i32 {
      %b = vector.broadcast %f : f32 to vector<256x256xf32>
      %m = arith.mulf %t, %b : vector<256x256xf32>
      scf.yield %m : vector<256x256xf32>
    }
    return %r : vector<256x256xf32>
  }
  // CHECK-LABEL: func.func @exp_of_broadcast(
  // CHECK:       vector.broadcast
  // CHECK-NEXT:  math.exp
  // CHECK:       scf.for
  func.func @exp_of_broadcast(%x: vector<256x256xf32>, %f: f32, %n: i32) -> vector<256x256xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<256x256xf32>) : i32 {
      %b = vector.broadcast %f : f32 to vector<256x256xf32>
      %e = math.exp %b : vector<256x256xf32>
      %m = arith.mulf %t, %e : vector<256x256xf32>
      scf.yield %m : vector<256x256xf32>
    }
    return %r : vector<256x256xf32>
  }

  // Loads: nothing in the loop writes, or only the scratch operand (%s) does.
  // CHECK-LABEL: func.func @load(
  // CHECK:       vector.load %arg0
  // CHECK:       scf.for
  // CHECK:       vector.load %arg2
  // CHECK:       tpu.vector_store %arg2
  func.func @load(%a: memref<64x128xf32, #tpu.memory_space<vmem>>, %o: memref<64x128xf32, #tpu.memory_space<vmem>>, %s: memref<64x128xf32, #tpu.memory_space<vmem>>) attributes {scratch_operands = 1 : i64} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c9 = arith.constant 9 : i32
    scf.for %i = %c0 to %c9 step %c1 : i32 {
      %x = vector.load %a[%z, %z] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>
      %t = vector.load %s[%z, %z] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>
      %m = arith.mulf %t, %x : vector<64x128xf32>
      tpu.vector_store %s[%z, %z], %m <strides = []> : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>,
    }
    return
  }
  // An output may share its buffer with an input.
  // CHECK-LABEL: func.func @load_may_alias(
  // CHECK:       scf.for
  // CHECK:       vector.load %arg0
  func.func @load_may_alias(%a: memref<64x128xf32, #tpu.memory_space<vmem>>, %o: memref<64x128xf32, #tpu.memory_space<vmem>>) attributes {scratch_operands = 0 : i64} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c9 = arith.constant 9 : i32
    scf.for %i = %c0 to %c9 step %c1 : i32 {
      %x = vector.load %a[%z, %z] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>
      %m = arith.mulf %x, %x : vector<64x128xf32>
      tpu.vector_store %o[%z, %z], %m <strides = []> : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>,
    }
    return
  }
  // The loop may not run at all.
  // CHECK-LABEL: func.func @load_unknown_trip(
  // CHECK:       scf.for
  // CHECK:       vector.load %arg0
  func.func @load_unknown_trip(%a: memref<64x128xf32, #tpu.memory_space<vmem>>, %n: i32, %y: vector<64x128xf32>) -> vector<64x128xf32> {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %y) -> (vector<64x128xf32>) : i32 {
      %x = vector.load %a[%z, %z] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>
      %m = arith.mulf %t, %x : vector<64x128xf32>
      scf.yield %m : vector<64x128xf32>
    }
    return %r : vector<64x128xf32>
  }
  // A DMA that the loop waits for fills the buffer.
  // CHECK-LABEL: func.func @load_after_wait(
  // CHECK:       scf.for
  // CHECK-NEXT:  tpu.wait_dma
  // CHECK-NEXT:  vector.load %arg1
  func.func @load_after_wait(%h: memref<64x128xf32, #tpu.memory_space<any>>, %a: memref<64x128xf32, #tpu.memory_space<vmem>>, %sem: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, %y: vector<64x128xf32>) -> vector<64x128xf32> {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c9 = arith.constant 9 : i32
    %r = scf.for %i = %c0 to %c9 step %c1 iter_args(%t = %y) -> (vector<64x128xf32>) : i32 {
      tpu.wait_dma source(%h : memref<64x128xf32, #tpu.memory_space<any>>) target(%a : memref<64x128xf32, #tpu.memory_space<vmem>>) target_semaphore(%sem : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) <wait_target = true>
      %x = vector.load %a[%z, %z] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>
      %m = arith.mulf %t, %x : vector<64x128xf32>
      scf.yield %m : vector<64x128xf32>
    }
    return %r : vector<64x128xf32>
  }

  // scf.while: pure ops of both regions move, loads do not.
  // CHECK-LABEL: func.func @while(
  // CHECK:       math.exp %arg0
  // CHECK:       scf.while
  // CHECK:       vector.load
  func.func @while(%x: vector<64x128xf32>, %a: memref<64x128xf32, #tpu.memory_space<vmem>>, %n: i32) -> vector<64x128xf32> {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r:2 = scf.while (%t = %x, %k = %c0) : (vector<64x128xf32>, i32) -> (vector<64x128xf32>, i32) {
      %c = arith.cmpi slt, %k, %n : i32
      scf.condition(%c) %t, %k : vector<64x128xf32>, i32
    } do {
    ^bb0(%t: vector<64x128xf32>, %k: i32):
      %e = math.exp %x : vector<64x128xf32>
      %l = vector.load %a[%z, %z] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<64x128xf32>
      %m = arith.mulf %t, %e : vector<64x128xf32>
      %m2 = arith.addf %m, %l : vector<64x128xf32>
      %k1 = arith.addi %k, %c1 : i32
      scf.yield %m2, %k1 : vector<64x128xf32>, i32
    }
    return %r#0 : vector<64x128xf32>
  }

  // Each tile takes 1 MiB for as long as the loop runs. The two windows need
  // 4 MiB: with 8 MiB there is room for two tiles, with 16 MiB for all.
  // CHECK-LABEL: func.func @vmem(
  // CHECK-COUNT-3: math.exp
  // CHECK:       scf.for
  // CHECK-NOT:   math.exp
  // CHECK:       return
  // SMALL-LABEL: func.func @vmem(
  // SMALL-COUNT-2: math.exp
  // SMALL:       scf.for
  // SMALL-NEXT:    math.exp
  // SMALL:       return
  func.func @vmem(%a: memref<512x512xf32, #tpu.memory_space<vmem>>, %o: memref<512x512xf32, #tpu.memory_space<vmem>>, %n: i32) attributes {window_params = [{}, {}], scratch_operands = 0 : i64} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %x = vector.load %a[%z, %z] : memref<512x512xf32, #tpu.memory_space<vmem>>, vector<512x512xf32>
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<512x512xf32>) : i32 {
      %e1 = math.exp %x : vector<512x512xf32>
      %e2 = math.exp %e1 : vector<512x512xf32>
      %e3 = math.exp %e2 : vector<512x512xf32>
      %p = arith.mulf %t, %e1 : vector<512x512xf32>
      %q = arith.mulf %p, %e2 : vector<512x512xf32>
      %s = arith.mulf %q, %e3 : vector<512x512xf32>
      scf.yield %s : vector<512x512xf32>
    }
    tpu.vector_store %o[%z, %z], %r <strides = []> : memref<512x512xf32, #tpu.memory_space<vmem>>, vector<512x512xf32>,
    return
  }
}
