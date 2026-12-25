// Loops that libtpu 0.0.55 rejects ("Invalid relayout: Non-singleton logical
// dimension is replicated in destination but not in source") because a carried
// tile that starts replicated stops being so after the first iteration only
// (LoopStarts.cpp). Checked on a v5e; here, which start values change.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --tuda-mosaic-legalize | FileCheck %s

// b becomes unequal in the first iteration, which libtpu handles; a in the
// second, through b: a gets another start.
// CHECK-LABEL: func.func @second_round(
// CHECK-DAG:     %[[ONE:.*]] = arith.constant dense<1.000000e+00> : vector<16x256xf32>
// CHECK-DAG:     %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<16x256xf32>
// CHECK:         %[[BITS:.*]] = tpu.bitcast %[[ONE]]
// CHECK:         %[[SAME:.*]] = arith.xori %[[BITS]]
// CHECK:         %[[START:.*]] = tpu.bitcast %[[SAME]]
// CHECK:         scf.for {{.*}} iter_args(%{{.*}} = %[[START]], %{{.*}} = %[[ZERO]])
func.func @second_round(%x: vector<16x256xf32>) -> vector<16x256xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %one = arith.constant dense<1.0> : vector<16x256xf32>
  %zero = arith.constant dense<0.0> : vector<16x256xf32>
  %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %one, %b = %zero) -> (vector<16x256xf32>, vector<16x256xf32>) : i32 {
    %a1 = arith.addf %a, %b : vector<16x256xf32>
    %b1 = arith.addf %b, %x : vector<16x256xf32>
    scf.yield %a1, %b1 : vector<16x256xf32>, vector<16x256xf32>
  }
  return %r#0 : vector<16x256xf32>
}

// A plain sum compiles as it is, and so does one of values that stay equal.
// CHECK-LABEL: func.func @untouched(
// CHECK-NOT:     tpu.iota
// CHECK:         return
func.func @untouched(%x: vector<16x256xf32>, %s: f32) -> (vector<16x256xf32>, vector<16x256xf32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %one = arith.constant dense<1.0> : vector<16x256xf32>
  %same = vector.broadcast %s : f32 to vector<16x256xf32>
  %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %one, %b = %one) -> (vector<16x256xf32>, vector<16x256xf32>) : i32 {
    %a1 = arith.addf %a, %x : vector<16x256xf32>
    %b1 = arith.mulf %b, %same : vector<16x256xf32>
    scf.yield %a1, %b1 : vector<16x256xf32>, vector<16x256xf32>
  }
  return %r#0, %r#1 : vector<16x256xf32>, vector<16x256xf32>
}

// A column of x is equal along the lanes only: a loses that in round two.
// CHECK-LABEL: func.func @column(
// CHECK:         vector.broadcast
// CHECK:         arith.xori
// CHECK:         scf.for
func.func @column(%x: vector<16x256xf32>) -> vector<16x256xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %zero = arith.constant dense<0.0> : vector<16x256xf32>
  %e = vector.extract_strided_slice %x offsets = [0, 3], sizes = [16, 1], strides = [1, 1] : vector<16x256xf32> to vector<16x1xf32>
  %col = vector.broadcast %e : vector<16x1xf32> to vector<16x256xf32>
  %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %col, %b = %zero) -> (vector<16x256xf32>, vector<16x256xf32>) : i32 {
    %a1 = arith.addf %a, %b : vector<16x256xf32>
    %b1 = arith.addf %b, %x : vector<16x256xf32>
    scf.yield %a1, %b1 : vector<16x256xf32>, vector<16x256xf32>
  }
  return %r#0 : vector<16x256xf32>
}

// On the first visit to the inner loop, p looks like a late start. But the
// outer loop's back edge already forces it to have a full layout.
// CHECK-LABEL: func.func @nested(
// CHECK-NOT:     tpu.iota
// CHECK:         return
func.func @nested(%x: vector<16x256xf32>) -> vector<16x256xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %one = arith.constant dense<1.0> : vector<16x256xf32>
  %zero = arith.constant dense<0.0> : vector<16x256xf32>
  %r = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %one) -> (vector<16x256xf32>) : i32 {
    %s:2 = scf.for %j = %c0 to %c8 step %c1 iter_args(%p = %a, %q = %zero) -> (vector<16x256xf32>, vector<16x256xf32>) : i32 {
      %p1 = arith.addf %p, %q : vector<16x256xf32>
      %q1 = arith.addf %q, %x : vector<16x256xf32>
      scf.yield %p1, %q1 : vector<16x256xf32>, vector<16x256xf32>
    }
    %a1 = arith.mulf %s#0, %x : vector<16x256xf32>
    scf.yield %a1 : vector<16x256xf32>
  }
  return %r : vector<16x256xf32>
}

// A rotation materializes a full tile even if its input is a splat.
// CHECK-LABEL: func.func @rotate(
// CHECK-NOT:     tpu.iota
// CHECK:         return
func.func @rotate(%x: vector<16x256xf32>) -> vector<16x256xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %zero = arith.constant dense<0.0> : vector<16x256xf32>
  %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %zero, %b = %zero) -> (vector<16x256xf32>, vector<16x256xf32>) : i32 {
    %t = tpu.dynamic_rotate %a by %i dim 0 : vector<16x256xf32>, i32 -> vector<16x256xf32>
    %a1 = arith.addf %t, %b : vector<16x256xf32>
    %b1 = arith.addf %b, %x : vector<16x256xf32>
    scf.yield %a1, %b1 : vector<16x256xf32>, vector<16x256xf32>
  }
  return %r#0 : vector<16x256xf32>
}

// The row sum of b is replicated in both dimensions on the first visit,
// only along columns on the second. The shape cast preserves that distinction.
// CHECK-LABEL: func.func @row_sum(
// CHECK:         arith.xori
// CHECK:         scf.for
func.func @row_sum(%x: vector<16x256xf32>) -> vector<16x256xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %zero = arith.constant dense<0.0> : vector<16x256xf32>
  %init = arith.constant dense<0.0> : vector<16xf32>
  %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %zero, %b = %zero) -> (vector<16x256xf32>, vector<16x256xf32>) : i32 {
    %s = vector.multi_reduction <add>, %b, %init [1] : vector<16x256xf32> to vector<16xf32>
    %col = vector.shape_cast %s : vector<16xf32> to vector<16x1xf32>
    %t = vector.broadcast %col : vector<16x1xf32> to vector<16x256xf32>
    %a1 = arith.addf %a, %t : vector<16x256xf32>
    %b1 = arith.addf %b, %x : vector<16x256xf32>
    scf.yield %a1, %b1 : vector<16x256xf32>, vector<16x256xf32>
  }
  return %r#0 : vector<16x256xf32>
}

// The copy must not fold to the -1 sentinel, even after canonicalization.
// CHECK-LABEL: func.func @sentinel(
// CHECK:         %[[NEG:.*]] = arith.constant dense<-1>
// CHECK:         %[[COPY:.*]] = arith.xori %[[NEG]],
// CHECK:         scf.while ({{.*}} = %[[COPY]],
func.func @sentinel(%x: vector<16x128xi32>, %go: i1) -> vector<16x128xi32> {
  %neg = arith.constant dense<-1> : vector<16x128xi32>
  %zero = arith.constant dense<0> : vector<16x128xi32>
  %r:2 = scf.while (%a = %neg, %b = %zero) : (vector<16x128xi32>, vector<16x128xi32>) -> (vector<16x128xi32>, vector<16x128xi32>) {
    %a1 = arith.addi %a, %b : vector<16x128xi32>
    %b1 = arith.addi %b, %x : vector<16x128xi32>
    scf.condition(%go) %a1, %b1 : vector<16x128xi32>, vector<16x128xi32>
  } do {
  ^bb0(%p: vector<16x128xi32>, %q: vector<16x128xi32>):
    scf.yield %p, %q : vector<16x128xi32>, vector<16x128xi32>
  }
  return %r#0 : vector<16x128xi32>
}

// Preserve the start's bits without a round trip through f32.
// CHECK-LABEL: func.func @narrow_start(
// CHECK-NOT:     arith.extf
// CHECK:         %[[MASK:.*]] = arith.trunci {{.*}} to vector<16x128xi16>
// CHECK:         %[[BITS16:.*]] = tpu.bitcast
// CHECK:         %[[SAME16:.*]] = arith.xori %[[BITS16]], %[[MASK]]
// CHECK:         %[[START16:.*]] = tpu.bitcast %[[SAME16]]
// CHECK:         scf.for {{.*}} iter_args(%{{.*}} = %[[START16]],
func.func @narrow_start(%x: vector<16x128xbf16>) -> vector<16x128xbf16> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %zero = arith.constant dense<0.0> : vector<16x128xbf16>
  %r:2 = scf.for %i = %c0 to %c8 step %c1 iter_args(%a = %zero, %b = %zero) -> (vector<16x128xbf16>, vector<16x128xbf16>) : i32 {
    %a1 = arith.addf %a, %b : vector<16x128xbf16>
    %b1 = arith.addf %b, %x : vector<16x128xbf16>
    scf.yield %a1, %b1 : vector<16x128xbf16>, vector<16x128xbf16>
  }
  return %r#0 : vector<16x128xbf16>
}

// The mask of a compare of rows in 16-bit registers has such registers as well:
// picking one of the two keeps the rows equal, but in the second iteration b is
// no longer the same in all columns.
// CHECK-LABEL: func.func @narrow_mask(
// CHECK:         %[[SAME:.*]] = arith.xori
// CHECK:         %[[COPY:.*]] = tpu.bitcast %[[SAME]] : vector<16x128xi16> -> vector<16x128xbf16>
// CHECK:         scf.for {{.*}} iter_args(%{{.*}} = %{{.*}}, %{{.*}} = %[[COPY]])
func.func @narrow_mask(%row: vector<1x128xbf16>) -> vector<16x128xbf16> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %two = arith.constant dense<2.0> : vector<16x128xbf16>
  %half = arith.constant dense<5.0e-01> : vector<16x128xf32>
  %rows = vector.broadcast %row : vector<1x128xbf16> to vector<16x128xbf16>
  %r:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a = %rows, %b = %two) -> (vector<16x128xbf16>, vector<16x128xbf16>) : i32 {
    %m = arith.cmpf ogt, %a, %a : vector<16x128xbf16>
    %s = arith.select %m, %a, %b : vector<16x128xi1>, vector<16x128xbf16>
    %wa = arith.extf %a : vector<16x128xbf16> to vector<16x128xf32>
    %ws = arith.extf %s : vector<16x128xbf16> to vector<16x128xf32>
    %p = arith.mulf %wa, %ws : vector<16x128xf32>
    %a1 = arith.truncf %p : vector<16x128xf32> to vector<16x128xbf16>
    %q = arith.addf %p, %half : vector<16x128xf32>
    %n = arith.truncf %q : vector<16x128xf32> to vector<16x128xbf16>
    %b1 = arith.minimumf %a1, %n : vector<16x128xbf16>
    scf.yield %a1, %b1 : vector<16x128xbf16>, vector<16x128xbf16>
  }
  return %r#0 : vector<16x128xbf16>
}

// min and max of 16-bit integer tiles: compared as i32.
// CHECK-LABEL: func.func @narrow_min(
// CHECK-NOT:     arith.minsi
// CHECK:         arith.cmpi slt, {{.*}} : vector<16x128xi32>
// CHECK:         arith.select {{.*}} : vector<16x128xi1>, vector<16x128xi16>
func.func @narrow_min(%a: vector<16x128xi16>, %b: vector<16x128xi16>) -> vector<16x128xi16> {
  %0 = arith.minsi %a, %b : vector<16x128xi16>
  return %0 : vector<16x128xi16>
}
