// --tuda-mosaic-tile-widen: loops over chunks of a tile and loops that carry a
// tile are regrouped so that what crosses a loop back edge fits the vector
// registers. Each rewrite, then the look-alikes that must stay as they are.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-tile-widen | FileCheck %s

// == row chunks

// 8 rows at a time, in the unit-step r * 8 + 8 form: rows 8 to 63 at once.
// CHECK-LABEL: func.func @rows(
// CHECK-DAG:     %[[C8:.*]] = arith.constant 8 : index
// CHECK-DAG:     %[[ONE:.*]] = arith.constant dense<1.000000e+00> : vector<56x256xf32>
// CHECK-NOT:     scf.for
// CHECK:         %[[A:.*]] = vector.load %arg0[%[[C8]], %{{.*}}] : {{.*}}, vector<56x256xf32>
// CHECK-NEXT:    %[[B:.*]] = arith.addf %[[A]], %[[ONE]] : vector<56x256xf32>
// CHECK-NEXT:    tpu.vector_store %arg1[%[[C8]], %{{.*}}], %[[B]] {{.*}}vector<56x256xf32>
!vm = memref<64x256xf32, #tpu.memory_space<vmem>>
func.func @rows(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c7 = arith.constant 7 : i32
  %c8 = arith.constant 8 : i32
  %one = arith.constant dense<1.0> : vector<8x256xf32>
  scf.for %r = %c0 to %c7 step %c1 : i32 {
    %m = arith.muli %r, %c8 : i32
    %p = arith.addi %m, %c8 : i32
    %i = arith.index_cast %p : i32 to index
    %x = vector.load %a[%i, %z] : !vm, vector<8x256xf32>
    %y = arith.addf %x, %one : vector<8x256xf32>
    tpu.vector_store %o[%i, %z], %y <strides = []> : !vm, vector<8x256xf32>,
  }
  return
}

// -----

// Rows and columns: both loops go.
// CHECK-LABEL: func.func @rows_and_columns(
// CHECK-NOT:     scf.for
// CHECK:         vector.load %arg0[%[[Z:.*]], %[[Z]]] : {{.*}}, vector<64x256xf32>
// CHECK-NEXT:    math.exp {{.*}} : vector<64x256xf32>
// CHECK-NEXT:    tpu.vector_store %arg1[%[[Z]], %[[Z]]]
!vm = memref<64x256xf32, #tpu.memory_space<vmem>>
func.func @rows_and_columns(%a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %c128 = arith.constant 128 : index
  %c256 = arith.constant 256 : index
  scf.for %r = %c0 to %c64 step %c8 {
    scf.for %c = %c0 to %c256 step %c128 {
      %x = vector.load %a[%r, %c] : !vm, vector<8x128xf32>
      %y = math.exp %x : vector<8x128xf32>
      tpu.vector_store %o[%r, %c], %y <strides = []> : !vm, vector<8x128xf32>,
    }
  }
  return
}

// -----

// One block of a 3-D ref per iteration, through a slice of the output.
// CHECK-LABEL: func.func @blocks(
// CHECK-NOT:     scf.for
// CHECK:         %[[A:.*]] = vector.load %arg0[%[[Z:.*]], %[[Z]], %[[Z]]] : {{.*}}, vector<4x16x128xf32>
// CHECK-NEXT:    %[[S:.*]] = vector.shape_cast %[[A]] : vector<4x16x128xf32> to vector<64x128xf32>
// CHECK-NEXT:    %[[N:.*]] = arith.negf %[[S]] : vector<64x128xf32>
// CHECK-NEXT:    tpu.vector_store %arg1[%[[Z]], %[[Z]]], %[[N]] {{.*}}vector<64x128xf32>
!va = memref<4x16x128xf32, #tpu.memory_space<vmem>>
!vo = memref<64x128xf32, #tpu.memory_space<vmem>>
!vs = memref<16x128xf32, #tpu.memory_space<vmem>>
func.func @blocks(%a: !va, %o: !vo) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %c16 = arith.constant 16 : i32
  scf.for %h = %c0 to %c4 step %c1 : i32 {
    %i = arith.index_cast %h : i32 to index
    %x = vector.load %a[%i, %z, %z] : !va, vector<1x16x128xf32>
    %t = vector.shape_cast %x : vector<1x16x128xf32> to vector<16x128xf32>
    %y = arith.negf %t : vector<16x128xf32>
    %m = arith.muli %h, %c16 : i32
    %s = tpu.memref_slice %o[%m, %c0] : !vo -> !vs
    tpu.vector_store %s[%z, %z], %y <strides = []> : !vs, vector<16x128xf32>,
  }
  return
}

// -----

// What each row needs from elsewhere: a 1xN row, its own first column, its own
// sum, a mask of itself, lane indices.
// CHECK-LABEL: func.func @row_independent(
// CHECK-NOT:     scf.for
// CHECK:         vector.broadcast %{{.*}} : vector<1x256xf32> to vector<64x256xf32>
// CHECK:         tpu.iota {{.*}} : vector<64x256xi32>
// CHECK:         vector.extract_strided_slice {{.*}} sizes = [64, 1]{{.*}} : vector<64x256xf32> to vector<64x1xf32>
// CHECK:         vector.multi_reduction <add>, {{.*}} [1] : vector<64x256xf32> to vector<64xf32>
// CHECK:         vector.shape_cast {{.*}} : vector<64xf32> to vector<64x1xf32>
// CHECK:         tpu.vector_store {{.*}} masked {{.*}}vector<64x256xf32>, vector<64x256xi1>
!vm = memref<64x256xf32, #tpu.memory_space<vmem>>
!vr = memref<1x256xf32, #tpu.memory_space<vmem>>
func.func @row_independent(%a: !vm, %w: !vr, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant dense<0.0> : vector<8xf32>
  %seven = arith.constant dense<7> : vector<8x256xi32>
  %row = vector.load %w[%c0, %c0] : !vr, vector<1x256xf32>
  scf.for %r = %c0 to %c64 step %c8 {
    %rows = vector.broadcast %row : vector<1x256xf32> to vector<8x256xf32>
    %x = vector.load %a[%r, %c0] : !vm, vector<8x256xf32>
    %l = tpu.iota <dimensions = [1]> : vector<8x256xi32>
    %in = arith.cmpi sgt, %l, %seven : vector<8x256xi32>
    %c = vector.extract_strided_slice %x offsets = [0, 0], sizes = [8, 1], strides = [1, 1] : vector<8x256xf32> to vector<8x1xf32>
    %cb = vector.broadcast %c : vector<8x1xf32> to vector<8x256xf32>
    %s = vector.multi_reduction <add>, %x, %zero [1] : vector<8x256xf32> to vector<8xf32>
    %sc = vector.shape_cast %s : vector<8xf32> to vector<8x1xf32>
    %sb = vector.broadcast %sc : vector<8x1xf32> to vector<8x256xf32>
    %1 = arith.mulf %x, %rows : vector<8x256xf32>
    %2 = arith.addf %1, %cb : vector<8x256xf32>
    %3 = arith.divf %2, %sb : vector<8x256xf32>
    tpu.vector_store %o[%r, %c0], %3 masked %in <strides = []> : !vm, vector<8x256xf32>, vector<8x256xi1>
  }
  return
}

// -----

// One row at a time; the fixed row is repeated for all of them.
// CHECK-LABEL: func.func @single_rows(
// CHECK-NOT:     scf.for
// CHECK:         %[[W:.*]] = vector.load %arg1{{.*}} : {{.*}}, vector<1x128xf32>
// CHECK:         vector.broadcast %[[W]] : vector<1x128xf32> to vector<24x128xf32>
// CHECK:         arith.mulf {{.*}} : vector<24x128xf32>
!vm = memref<24x128xf32, #tpu.memory_space<vmem>>
!vr = memref<1x128xf32, #tpu.memory_space<vmem>>
func.func @single_rows(%a: !vm, %w: !vr, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c24 = arith.constant 24 : index
  %row = vector.load %w[%c0, %c0] : !vr, vector<1x128xf32>
  scf.for %r = %c0 to %c24 step %c1 {
    %x = vector.load %a[%r, %c0] : !vm, vector<1x128xf32>
    %y = arith.mulf %x, %row : vector<1x128xf32>
    tpu.vector_store %o[%r, %c0], %y <strides = []> : !vm, vector<1x128xf32>,
  }
  return
}

// -----

// The chunk loop's body carries a tile through 512 iterations: chunks of 64
// rows (16 registers) and one of the last 8.
// CHECK-LABEL: func.func @carrying_body(
// CHECK:         scf.for %{{.*}} = %{{.*}} to %c256 step %c64 {
// CHECK:           scf.for {{.*}} -> (vector<64x256xf32>)
// CHECK:           tpu.vector_store {{.*}}vector<64x256xf32>
// CHECK:         }
// CHECK:         vector.load %arg0[%c256, %{{.*}}] : {{.*}}, vector<8x256xf32>
// CHECK:         scf.for {{.*}} -> (vector<8x256xf32>)
!vm = memref<264x256xf32, #tpu.memory_space<vmem>>
func.func @carrying_body(%a: !vm, %b: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c8 = arith.constant 8 : index
  %c264 = arith.constant 264 : index
  %c512 = arith.constant 512 : index
  scf.for %r = %c0 to %c264 step %c8 {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x256xf32>
    %y = vector.load %b[%r, %c0] : !vm, vector<8x256xf32>
    %t = scf.for %k = %c0 to %c512 step %c1 iter_args(%u = %x) -> (vector<8x256xf32>) {
      %v = arith.mulf %u, %y : vector<8x256xf32>
      scf.yield %v : vector<8x256xf32>
    }
    tpu.vector_store %o[%r, %c0], %t <strides = []> : !vm, vector<8x256xf32>,
  }
  return
}

// -----

// Two loops over one scratch buffer, updated in place at its own rows.
// CHECK-LABEL: func.func @in_place(
// CHECK-NOT:     scf.for
// CHECK:         vector.load %arg0{{.*}}vector<64x128xf32>
// CHECK:         vector.load %arg1{{.*}}vector<64x128xf32>
// CHECK:         tpu.vector_store %arg1{{.*}}vector<64x128xf32>
!vm = memref<64x128xf32, #tpu.memory_space<vmem>>
func.func @in_place(%a: !vm, %s: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    %y = vector.load %s[%r, %c0] : !vm, vector<8x128xf32>
    %z = arith.addf %x, %y : vector<8x128xf32>
    tpu.vector_store %s[%r, %c0], %z <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}

// -----

// == row chunks that must stay

// Each chunk reads what the one before wrote.
// CHECK-LABEL: func.func @shifted(
// CHECK:         scf.for
// CHECK:           vector.load {{.*}}vector<8x128xf32>
// The halves of one buffer are apart: no dependence.
// CHECK-LABEL: func.func @halves(
// CHECK-NOT:     scf.for
!vm = memref<128x128xf32, #tpu.memory_space<vmem>>
func.func @shifted(%s: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %s[%r, %c0] : !vm, vector<8x128xf32>
    %y = math.exp %x : vector<8x128xf32>
    %n = arith.addi %r, %c8 : index
    tpu.vector_store %s[%n, %c0], %y <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @halves(%s: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %s[%r, %c0] : !vm, vector<8x128xf32>
    %y = math.exp %x : vector<8x128xf32>
    %n = arith.addi %r, %c64 : index
    tpu.vector_store %s[%n, %c0], %y <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}

// -----

// The same buffer under another type.
// CHECK-LABEL: func.func @other_view(
// CHECK:         scf.for
!vm = memref<64x128xf32, #tpu.memory_space<vmem>>
!vi = memref<64x128xi32, #tpu.memory_space<vmem>>
func.func @other_view(%s: !vm, %b: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %i = tpu.memref_bitcast %s : !vm -> !vi
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %s[%r, %c0] : !vm, vector<8x128xf32>
    %y = arith.fptosi %x : vector<8x128xf32> to vector<8x128xi32>
    tpu.vector_store %i[%r, %c0], %y <strides = []> : !vi, vector<8x128xi32>,
  }
  return
}

// -----

// Rows that are not independent, a value that depends on the iteration, and
// loads that do not advance by their size.
// CHECK-LABEL: func.func @over_rows(
// CHECK:         scf.for
// CHECK-LABEL: func.func @accumulates(
// CHECK:         scf.for
// CHECK-LABEL: func.func @iv_value(
// CHECK:         scf.for
// CHECK-LABEL: func.func @first_iteration(
// CHECK:         scf.for
// CHECK-LABEL: func.func @gaps(
// CHECK:         scf.for
// CHECK-LABEL: func.func @fixed_tile(
// CHECK:         scf.for
// CHECK-LABEL: func.func @row_indices(
// CHECK:         scf.for
// CHECK-LABEL: func.func @dynamic_bound(
// CHECK:         scf.for
!vm = memref<128x128xf32, #tpu.memory_space<vmem>>
func.func @over_rows(%a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant dense<0.0> : vector<128xf32>
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    %s = vector.multi_reduction <add>, %x, %zero [0] : vector<8x128xf32> to vector<128xf32>
    %b = vector.broadcast %s : vector<128xf32> to vector<8x128xf32>
    tpu.vector_store %o[%r, %c0], %b <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @accumulates(%a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %s = scf.for %r = %c0 to %c64 step %c8 iter_args(%t = %zero) -> (vector<8x128xf32>) {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    %n = arith.addf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%c0, %c0], %s <strides = []> : !vm, vector<8x128xf32>,
  return
}
func.func @iv_value(%a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : i32
  %z = arith.constant 0 : index
  %c8 = arith.constant 8 : i32
  %c64 = arith.constant 64 : i32
  scf.for %r = %c0 to %c64 step %c8 : i32 {
    %i = arith.index_cast %r : i32 to index
    %f = arith.sitofp %r : i32 to f32
    %b = vector.broadcast %f : f32 to vector<8x128xf32>
    %x = vector.load %a[%i, %z] : !vm, vector<8x128xf32>
    %n = arith.addf %b, %x : vector<8x128xf32>
    tpu.vector_store %o[%i, %z], %n <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @first_iteration(%a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    %f = arith.cmpi eq, %r, %c0 : index
    scf.if %f {
      tpu.vector_store %o[%r, %c0], %x <strides = []> : !vm, vector<8x128xf32>,
    }
  }
  return
}
func.func @gaps(%a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c16 {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    tpu.vector_store %o[%r, %c0], %x <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @fixed_tile(%a: !vm, %b: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    %y = vector.load %b[%c0, %c0] : !vm, vector<8x128xf32>
    %n = arith.addf %x, %y : vector<8x128xf32>
    tpu.vector_store %o[%r, %c0], %n <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @row_indices(%o: memref<64x128xi32, #tpu.memory_space<vmem>>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    %x = tpu.iota <dimensions = [0]> : vector<8x128xi32>
    tpu.vector_store %o[%r, %c0], %x <strides = []> : memref<64x128xi32, #tpu.memory_space<vmem>>, vector<8x128xi32>,
  }
  return
}
func.func @dynamic_bound(%n: index, %a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  scf.for %r = %c0 to %n step %c8 {
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    tpu.vector_store %o[%r, %c0], %x <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}

// -----

// Transposes, matmuls and anything with effects of its own.
// CHECK-LABEL: func.func @transposed(
// CHECK:         scf.for
// CHECK-LABEL: func.func @traced(
// CHECK:         scf.for
// CHECK-LABEL: func.func @waits(
// CHECK:         scf.for
!vm = memref<128x128xf32, #tpu.memory_space<vmem>>
func.func @transposed(%a: memref<8x1024xf32, #tpu.memory_space<vmem>>, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    %x = vector.load %o[%r, %c0] : !vm, vector<8x128xf32>
    %t = tpu.transpose %x, [1, 0] : vector<8x128xf32> -> vector<128x8xf32>
    %u = tpu.transpose %t, [1, 0] : vector<128x8xf32> -> vector<8x128xf32>
    tpu.vector_store %o[%r, %c0], %u <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @traced(%a: !vm, %o: !vm) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  scf.for %r = %c0 to %c64 step %c8 {
    "tpu.trace_start"() <{level = 10 : i32, message = "chunk"}> : () -> ()
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    tpu.vector_store %o[%r, %c0], %x <strides = []> : !vm, vector<8x128xf32>,
    "tpu.trace_stop"() : () -> ()
  }
  return
}
func.func @waits(%a: !vm, %o: !vm, %s: memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %one = arith.constant 1 : i32
  scf.for %r = %c0 to %c64 step %c8 {
    tpu.sem_wait %s, %one : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %x = vector.load %a[%r, %c0] : !vm, vector<8x128xf32>
    tpu.vector_store %o[%r, %c0], %x <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}

// -----

// Rows filled with a constant: libtpu sees it in a load that follows, but not
// from one loop to the next. One chunk of all rows would make x + 0 an x;
// two chunks have to do.
// CHECK-LABEL: func.func @filled(
// CHECK:         scf.for %{{.*}} = %c0 to %c64 step %c32
// CHECK-NEXT:      tpu.vector_store {{.*}}vector<32x256xf32>
// CHECK:         vector.load %arg1{{.*}}vector<64x256xf32>
!vm = memref<64x256xf32, #tpu.memory_space<vmem>>
func.func @filled(%a: !vm, %s: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant dense<0.0> : vector<8x256xf32>
  scf.for %r = %z to %c64 step %c8 {
    tpu.vector_store %s[%r, %z], %zero <strides = []> : !vm, vector<8x256xf32>,
  }
  %x = vector.load %a[%z, %z] : !vm, vector<64x256xf32>
  %y = vector.load %s[%z, %z] : !vm, vector<64x256xf32>
  %t = arith.addf %x, %y : vector<64x256xf32>
  tpu.vector_store %o[%z, %z], %t <strides = []> : !vm, vector<64x256xf32>,
  return
}

// -----

// The loop lies between a store of zeros and the load of them, and hides them
// as well: x - 0 would become x if it went away.
// CHECK-LABEL: func.func @between(
// CHECK:         scf.for %{{.*}} = %c0 to %c64 step %c32
// CHECK:         arith.subf
!vm = memref<64x256xf32, #tpu.memory_space<vmem>>
func.func @between(%a: !vm, %s: !vm, %o: !vm) attributes {scratch_operands = 2 : i64} {
  %z = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %zero = arith.constant dense<-0.0> : vector<64x256xf32>
  tpu.vector_store %s[%z, %z], %zero <strides = []> : !vm, vector<64x256xf32>,
  scf.for %r = %z to %c64 step %c8 {
    %v = vector.load %a[%r, %z] : !vm, vector<8x256xf32>
    %e = math.exp %v : vector<8x256xf32>
    tpu.vector_store %o[%r, %z], %e <strides = []> : !vm, vector<8x256xf32>,
  }
  %x = vector.load %a[%z, %z] : !vm, vector<64x256xf32>
  %y = vector.load %s[%z, %z] : !vm, vector<64x256xf32>
  %t = arith.subf %x, %y : vector<64x256xf32>
  tpu.vector_store %a[%z, %z], %t <strides = []> : !vm, vector<64x256xf32>,
  return
}

// -----

// (r + 2^29 - 1) * 8 is r * 8 - 8 in 32 bits: each row block reads the one
// that was just written.
// CHECK-LABEL: func.func @wraps(
// CHECK:         scf.for
// CHECK:           vector.load {{.*}}vector<8x256xf32>
!vm = memref<64x256xf32, #tpu.memory_space<vmem>>
func.func @wraps(%a: !vm) {
  %z = arith.constant 0 : index
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %big = arith.constant 536870911 : i32
  %one = arith.constant dense<1.0> : vector<8x256xf32>
  scf.for %r = %c1 to %c8 step %c1 : i32 {
    %p = arith.addi %r, %big : i32
    %q = arith.muli %p, %c8 : i32
    %i = arith.index_cast %q : i32 to index
    %m = arith.muli %r, %c8 : i32
    %j = arith.index_cast %m : i32 to index
    %x = vector.load %a[%i, %z] : !vm, vector<8x256xf32>
    %y = arith.addf %x, %one : vector<8x256xf32>
    tpu.vector_store %a[%j, %z], %y <strides = []> : !vm, vector<8x256xf32>,
  }
  return
}

// -----

// 40 doublings of r: 2^40 paths to it, but 40 values (and 0 in 32 bits).
// CHECK-LABEL: func.func @doublings(
// CHECK-NOT:     scf.for
// CHECK:         vector.load %arg0{{.*}}vector<64x256xf32>
!vm = memref<64x256xf32, #tpu.memory_space<vmem>>
func.func @doublings(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c8 = arith.constant 8 : i32
  %c64 = arith.constant 64 : i32
  scf.for %d0 = %c0 to %c64 step %c8 : i32 {
    %d1 = arith.addi %d0, %d0 : i32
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
    %s = arith.addi %d40, %d0 : i32
    %i = arith.index_cast %s : i32 to index
    %j = arith.index_cast %d0 : i32 to index
    %x = vector.load %a[%i, %z] : !vm, vector<8x256xf32>
    tpu.vector_store %o[%j, %z], %x <strides = []> : !vm, vector<8x256xf32>,
  }
  return
}
