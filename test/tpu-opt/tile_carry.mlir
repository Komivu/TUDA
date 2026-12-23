// --tuda-mosaic-tile-widen on loops that carry a tile larger than the vector
// register file: short ones are unrolled, long ones run chunk by chunk.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-tile-widen | FileCheck %s

// 200x256 f32 is 50 registers, carried and invariant: chunks of 64 rows, then
// the last 8.
// CHECK-LABEL: func.func @carried(
// CHECK:         scf.for %[[R:.*]] = %{{.*}} to %c192_i32 step %c64_i32
// CHECK:           %[[I:.*]] = arith.index_cast %[[R]] : i32 to index
// CHECK-DAG:       %[[T:.*]] = vector.load %arg0[%[[I]], %{{.*}}] : {{.*}}, vector<64x256xf32>
// CHECK-DAG:       %[[Y:.*]] = vector.load %arg1[%[[I]], %{{.*}}] : {{.*}}, vector<64x256xf32>
// CHECK:           %[[L:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %[[T]]) -> (vector<64x256xf32>)
// CHECK:             arith.mulf %{{.*}}, %[[Y]] : vector<64x256xf32>
// CHECK:           tpu.vector_store %arg2[%[[I]], %{{.*}}], %[[L]]
// CHECK:         }
// CHECK:         vector.load %arg0[%c192, %{{.*}}] : {{.*}}, vector<8x256xf32>
// CHECK:         scf.for {{.*}} -> (vector<8x256xf32>)
// CHECK:         tpu.vector_store %arg2[%c192, %{{.*}}]
!vm = memref<200x256xf32, #tpu.memory_space<vmem>>
func.func @carried(%a: !vm, %b: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c512 = arith.constant 512 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<200x256xf32>
  %y = vector.load %b[%z, %z] : !vm, vector<200x256xf32>
  %t = scf.for %k = %c0 to %c512 step %c1 iter_args(%u = %x) -> (vector<200x256xf32>) : i32 {
    %v = arith.mulf %u, %y : vector<200x256xf32>
    scf.yield %v : vector<200x256xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<200x256xf32>,
  return
}

// -----

// Few rows, many lanes: chunks of lanes. With more rows, both ways.
// CHECK-LABEL: func.func @lanes(
// CHECK:         scf.for {{.*}} step %c2048_i32
// CHECK:           vector.load %arg0[%{{.*}}, %{{.*}}] : {{.*}}, vector<8x2048xf32>
// CHECK:           scf.for {{.*}} -> (vector<8x2048xf32>)
!vm = memref<8x16384xf32, #tpu.memory_space<vmem>>
func.func @lanes(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<8x16384xf32>
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<8x16384xf32>) : i32 {
    %v = math.exp %u : vector<8x16384xf32>
    scf.yield %v : vector<8x16384xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<8x16384xf32>,
  return
}

// -----

// CHECK-LABEL: func.func @both(
// CHECK:         scf.for {{.*}} to %c16384_i32
// CHECK:           scf.for {{.*}} to %c64_i32 step %c8_i32
// CHECK:             scf.for {{.*}} -> (vector<8x2048xf32>)
!vm = memref<64x16384xf32, #tpu.memory_space<vmem>>
func.func @both(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<64x16384xf32>
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<64x16384xf32>) : i32 {
    %v = math.exp %u : vector<64x16384xf32>
    scf.yield %v : vector<64x16384xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<64x16384xf32>,
  return
}

// -----

// A constant start, a tile from the block around, tiles used again after the
// loop, and a nested loop. bf16 rows go in 16s.
// CHECK-LABEL: func.func @around(
// CHECK:         scf.for {{.*}} to %c10_i32
// CHECK:           scf.for %{{.*}} = %{{.*}} to %c256_i32 step %c[[R:16|32|64]]_i32
// CHECK:             scf.for {{.*}} -> (vector<[[R]]x512xf32>)
// CHECK-NOT:         vector<256x512
// CHECK:         return
!vm = memref<256x512xbf16, #tpu.memory_space<vmem>>
func.func @around(%a: !vm, %b: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c10 = arith.constant 10 : i32
  %zero = arith.constant dense<0.0> : vector<256x512xf32>
  %y0 = vector.load %b[%z, %z] : !vm, vector<256x512xbf16>
  %y = arith.extf %y0 : vector<256x512xbf16> to vector<256x512xf32>
  scf.for %q = %c0 to %c10 step %c1 : i32 {
    %x0 = vector.load %a[%z, %z] : !vm, vector<256x512xbf16>
    %x = arith.extf %x0 : vector<256x512xbf16> to vector<256x512xf32>
    %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %zero) -> (vector<256x512xf32>) : i32 {
      %i = scf.for %j = %c0 to %n step %c1 iter_args(%w = %u) -> (vector<256x512xf32>) : i32 {
        %v = arith.addf %w, %y : vector<256x512xf32>
        scf.yield %v : vector<256x512xf32>
      }
      %v = arith.mulf %i, %x : vector<256x512xf32>
      scf.yield %v : vector<256x512xf32>
    }
    %s = arith.addf %t, %x : vector<256x512xf32>
    %r = arith.truncf %s : vector<256x512xf32> to vector<256x512xbf16>
    tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<256x512xbf16>,
  }
  return
}

// -----

// 12 iterations: straight-line code.
// CHECK-LABEL: func.func @short(
// CHECK-NOT:     scf.for
// CHECK-COUNT-12: arith.select
// CHECK-NOT:     arith.select
!vm = memref<256x512xf32, #tpu.memory_space<vmem>>
!vi = memref<256x512xi32, #tpu.memory_space<vmem>>
!vt = memref<12x1x512xf32, #tpu.memory_space<vmem>>
func.func @short(%idx: !vi, %tab: !vt, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c12 = arith.constant 12 : i32
  %zero = arith.constant dense<0.0> : vector<256x512xf32>
  %i = vector.load %idx[%z, %z] : !vi, vector<256x512xi32>
  %t = scf.for %k = %c0 to %c12 step %c1 iter_args(%u = %zero) -> (vector<256x512xf32>) : i32 {
    %ki = arith.index_cast %k : i32 to index
    %r = vector.load %tab[%ki, %z, %z] : !vt, vector<1x1x512xf32>
    %s = vector.shape_cast %r : vector<1x1x512xf32> to vector<1x512xf32>
    %b = vector.broadcast %s : vector<1x512xf32> to vector<256x512xf32>
    %kb = vector.broadcast %k : i32 to vector<256x512xi32>
    %m = arith.cmpi eq, %i, %kb : vector<256x512xi32>
    %v = arith.select %m, %b, %u : vector<256x512xi1>, vector<256x512xf32>
    scf.yield %v : vector<256x512xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<256x512xf32>,
  return
}

// -----

// Carried in a scratch buffer: in registers, chunk by chunk, and the buffer
// gets its last value.
// CHECK-LABEL: func.func @through_vmem(
// CHECK:         tpu.vector_store %arg1
// CHECK:         scf.for {{.*}} step %c64_i32
// CHECK-DAG:       vector.load %arg0{{.*}}, vector<64x256xf32>
// CHECK-DAG:       %[[S:.*]] = vector.load %arg1{{.*}}, vector<64x256xf32>
// CHECK:           %[[T:.*]] = scf.for {{.*}} iter_args(%{{.*}} = %[[S]])
// CHECK-NOT:         vector.load
// CHECK:           tpu.vector_store %arg1{{.*}}, %[[T]]
// CHECK:         }
// CHECK:         vector.load %arg1{{.*}}, vector<256x256xf32>
// CHECK:         tpu.vector_store %arg2
!vm = memref<256x256xf32, #tpu.memory_space<vmem>>
func.func @through_vmem(%a: !vm, %s: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<256x256xf32>
  tpu.vector_store %s[%z, %z], %x <strides = []> : !vm, vector<256x256xf32>,
  scf.for %k = %c0 to %n step %c1 : i32 {
    %u = vector.load %s[%z, %z] : !vm, vector<256x256xf32>
    %v = arith.mulf %u, %x : vector<256x256xf32>
    tpu.vector_store %s[%z, %z], %v <strides = []> : !vm, vector<256x256xf32>,
  }
  %l = vector.load %s[%z, %z] : !vm, vector<256x256xf32>
  tpu.vector_store %o[%z, %z], %l <strides = []> : !vm, vector<256x256xf32>,
  return
}

// -----

// Two buffers swapped every iteration.
// CHECK-LABEL: func.func @swapped(
// CHECK:         scf.for {{.*}} step %c32_i32
// CHECK:           %[[T:.*]]:2 = scf.for {{.*}} iter_args(%[[P:.*]] = %{{.*}}, %[[Q:.*]] = %{{.*}})
// CHECK:             scf.yield %[[Q]], %[[P]]
// CHECK-DAG:       tpu.vector_store %arg0{{.*}}, %[[T]]#0
// CHECK-DAG:       tpu.vector_store %arg1{{.*}}, %[[T]]#1
!vm = memref<256x256xf32, #tpu.memory_space<vmem>>
func.func @swapped(%s: !vm, %t: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %k = %c0 to %n step %c1 : i32 {
    %u = vector.load %s[%z, %z] : !vm, vector<256x256xf32>
    %v = vector.load %t[%z, %z] : !vm, vector<256x256xf32>
    tpu.vector_store %s[%z, %z], %v <strides = []> : !vm, vector<256x256xf32>,
    tpu.vector_store %t[%z, %z], %u <strides = []> : !vm, vector<256x256xf32>,
  }
  return
}

// -----

// Not when another place of the buffer is used too, nor when the loop then
// has to stay whole.
// CHECK-LABEL: func.func @two_places(
// CHECK:         scf.for
// CHECK:           vector.load %arg0{{.*}}vector<256x256xf32>
// CHECK-LABEL: func.func @vmem_and_rows(
// CHECK:         scf.for
// CHECK:           vector.load %arg0{{.*}}vector<256x256xf32>
// CHECK:           tpu.vector_store %arg0{{.*}}vector<256x256xf32>
!vd = memref<264x256xf32, #tpu.memory_space<vmem>>
!vm = memref<256x256xf32, #tpu.memory_space<vmem>>
func.func @two_places(%s: !vd, %n: i32) {
  %z = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %k = %c0 to %n step %c1 : i32 {
    %u = vector.load %s[%z, %z] : !vd, vector<256x256xf32>
    tpu.vector_store %s[%c8, %z], %u <strides = []> : !vd, vector<256x256xf32>,
  }
  return
}
func.func @vmem_and_rows(%s: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  scf.for %k = %c0 to %n step %c1 : i32 {
    %u = vector.load %s[%z, %z] : !vm, vector<256x256xf32>
    %v = tpu.transpose %u, [1, 0] : vector<256x256xf32> -> vector<256x256xf32>
    %w = arith.addf %u, %v : vector<256x256xf32>
    tpu.vector_store %s[%z, %z], %w <strides = []> : !vm, vector<256x256xf32>,
  }
  return
}

// -----

// == carried as before

// Fits already (128x128 is 16 registers).
// CHECK-LABEL: func.func @fits(
// CHECK:         scf.for {{.*}} -> (vector<128x128xf32>)
!vm = memref<128x128xf32, #tpu.memory_space<vmem>>
func.func @fits(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<128x128xf32>
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<128x128xf32>) : i32 {
    %v = math.exp %u : vector<128x128xf32>
    scf.yield %v : vector<128x128xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<128x128xf32>,
  return
}

// -----

// The body mixes rows and lanes; the result goes on whole; a buffer the loop
// reads is written before its result is stored; a trace scope ends in between;
// the store hits the rows another chunk reads.
// CHECK-LABEL: func.func @mixes(
// CHECK:         scf.for {{.*}} -> (vector<256x256xf32>)
// CHECK-LABEL: func.func @used_whole(
// CHECK:         scf.for {{.*}} -> (vector<256x256xf32>)
// CHECK-LABEL: func.func @overwritten(
// CHECK:         scf.for {{.*}} -> (vector<256x256xf32>)
// CHECK-LABEL: func.func @scoped(
// CHECK:         scf.for {{.*}} -> (vector<256x256xf32>)
// (Columns do not mix there, so chunks of columns are fine.)
// CHECK-LABEL: func.func @moved_rows(
// CHECK:         scf.for {{.*}} -> (vector<256x128xf32>)
// CHECK-LABEL: func.func @yielded(
// CHECK:           scf.for {{.*}} -> (vector<256x256xf32>)
!vm = memref<256x256xf32, #tpu.memory_space<vmem>>
!vd = memref<512x256xf32, #tpu.memory_space<vmem>>
func.func @mixes(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<256x256xf32>
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<256x256xf32>) : i32 {
    %v = tpu.transpose %u, [1, 0] : vector<256x256xf32> -> vector<256x256xf32>
    %w = arith.addf %v, %u : vector<256x256xf32>
    scf.yield %w : vector<256x256xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<256x256xf32>,
  return
}
func.func @used_whole(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<256x256xf32>
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<256x256xf32>) : i32 {
    %w = math.exp %u : vector<256x256xf32>
    scf.yield %w : vector<256x256xf32>
  }
  %v = tpu.transpose %t, [1, 0] : vector<256x256xf32> -> vector<256x256xf32>
  tpu.vector_store %o[%z, %z], %v <strides = []> : !vm, vector<256x256xf32>,
  return
}
func.func @overwritten(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %one = arith.constant dense<1.0> : vector<8x256xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<256x256xf32>
  tpu.vector_store %a[%z, %z], %one <strides = []> : !vm, vector<8x256xf32>,
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<256x256xf32>) : i32 {
    %w = math.exp %u : vector<256x256xf32>
    scf.yield %w : vector<256x256xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<256x256xf32>,
  return
}
func.func @scoped(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<256x256xf32>
  "tpu.trace_start"() <{level = 10 : i32, message = "loop"}> : () -> ()
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<256x256xf32>) : i32 {
    %w = math.exp %u : vector<256x256xf32>
    scf.yield %w : vector<256x256xf32>
  }
  "tpu.trace_stop"() : () -> ()
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<256x256xf32>,
  return
}
func.func @moved_rows(%s: !vd, %n: i32) {
  %z = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %s[%z, %z] : !vd, vector<256x256xf32>
  %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %x) -> (vector<256x256xf32>) : i32 {
    %w = math.exp %u : vector<256x256xf32>
    scf.yield %w : vector<256x256xf32>
  }
  tpu.vector_store %s[%c8, %z], %t <strides = []> : !vd, vector<256x256xf32>,
  return
}
func.func @yielded(%a: !vm, %o: !vm, %n: i32) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<256x256xf32>
  %q = scf.for %j = %c0 to %n step %c1 iter_args(%p = %x) -> (vector<256x256xf32>) : i32 {
    %t = scf.for %k = %c0 to %n step %c1 iter_args(%u = %p) -> (vector<256x256xf32>) : i32 {
      %w = math.exp %u : vector<256x256xf32>
      scf.yield %w : vector<256x256xf32>
    }
    %v = tpu.transpose %t, [1, 0] : vector<256x256xf32> -> vector<256x256xf32>
    scf.yield %v : vector<256x256xf32>
  }
  tpu.vector_store %o[%z, %z], %q <strides = []> : !vm, vector<256x256xf32>,
  return
}

// -----

// Loads and stores in the middle of a register: libtpu takes such an offset as
// a constant only, which it is not for a chunk.
// CHECK-LABEL: func.func @unaligned(
// CHECK-COUNT-1: scf.for
// CHECK:           arith.mulf {{.*}} : vector<192x256xf32>
// CHECK-NOT:     scf.for
!vm = memref<200x256xf32, #tpu.memory_space<vmem>>
func.func @unaligned(%a: !vm, %b: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %four = arith.constant 4 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c512 = arith.constant 512 : i32
  %x = vector.load %a[%four, %z] : !vm, vector<192x256xf32>
  %y = vector.load %b[%z, %z] : !vm, vector<192x256xf32>
  %t = scf.for %k = %c0 to %c512 step %c1 iter_args(%u = %x) -> (vector<192x256xf32>) : i32 {
    %v = arith.mulf %u, %y : vector<192x256xf32>
    scf.yield %v : vector<192x256xf32>
  }
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<192x256xf32>,
  return
}

// -----

// The tile carried in VMEM starts as zeros. Straight-line code would turn
// 0 + x into x; chunks keep a loop.
// CHECK-LABEL: func.func @from_zero(
// CHECK:         tpu.vector_store %arg1
// CHECK:         scf.for
// CHECK:           scf.for
// CHECK:             arith.addf {{.*}} : vector<64x256xf32>
!vm = memref<512x256xf32, #tpu.memory_space<vmem>>
func.func @from_zero(%a: !vm, %s: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %zero = arith.constant dense<0.0> : vector<512x256xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<512x256xf32>
  tpu.vector_store %s[%z, %z], %zero <strides = []> : !vm, vector<512x256xf32>,
  scf.for %k = %c0 to %c3 step %c1 : i32 {
    %t = vector.load %s[%z, %z] : !vm, vector<512x256xf32>
    %v = arith.addf %t, %x : vector<512x256xf32>
    tpu.vector_store %s[%z, %z], %v <strides = []> : !vm, vector<512x256xf32>,
  }
  return
}
