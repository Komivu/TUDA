// --tuda-mosaic-legalize: scalars and operations that libtpu does not compile.
// The results are checked by running them (test/frontend/cxx); this checks what
// they become, and that the pass leaves everything else alone.
// RUN: %tpu_opt %s --tuda-mosaic-legalize --canonicalize | FileCheck %s

// An index that was widened to 64 bits, and i8 conversions, need nothing.
// CHECK-LABEL: func.func @untouched(
// CHECK-NEXT:    arith.trunci %{{.*}} : i32 to i8
// CHECK-NEXT:    arith.sitofp %{{.*}} : i8 to f32
// CHECK-NEXT:    arith.maximumf
// CHECK-NEXT:    return
func.func @untouched(%a: i32, %f: f32) -> f32 {
  %0 = arith.trunci %a : i32 to i8
  %1 = arith.sitofp %0 : i8 to f32
  %2 = arith.maximumf %1, %f : f32
  return %2 : f32
}

// The sum is one of i32, cut to 16 bits; conversions of an i16 may stay.
// CHECK-LABEL: func.func @short_add(
// CHECK-NOT:     arith.addi {{.*}} : i16
// CHECK:         arith.addi {{.*}} : i32
// CHECK:         arith.shli %{{.*}}, %c16_i32 : i32
// CHECK:         arith.extsi %{{.*}} : i16 to i32
// CHECK-NEXT:    return
func.func @short_add(%a: i32, %b: i32) -> i32 {
  %0 = arith.trunci %a : i32 to i16
  %1 = arith.trunci %b : i32 to i16
  %2 = arith.addi %0, %1 : i16
  %3 = arith.extsi %2 : i16 to i32
  return %3 : i32
}

// Only the low half is used: one 32-bit addition and multiplication.
// CHECK-LABEL: func.func @long_low(
// CHECK-SAME:    %[[A:.*]]: i32, %[[B:.*]]: i32)
// CHECK-NEXT:    %[[S:.*]] = arith.addi %[[A]], %[[B]] : i32
// CHECK-NEXT:    %[[P:.*]] = arith.muli %[[S]], %[[A]] : i32
// CHECK-NEXT:    return %[[P]] : i32
func.func @long_low(%a: i32, %b: i32) -> i32 {
  %0 = arith.extsi %a : i32 to i64
  %1 = arith.extsi %b : i32 to i64
  %2 = arith.addi %0, %1 : i64
  %3 = arith.muli %2, %0 : i64
  %4 = arith.trunci %3 : i64 to i32
  return %4 : i32
}

// CHECK-LABEL: func.func @long_carried(
// CHECK-NOT:     i64
// CHECK:         scf.for {{.*}} -> (i32, i32)
// CHECK:           arith.cmpi ult
// CHECK:           scf.yield %{{.*}}, %{{.*}} : i32, i32
// CHECK-NOT:     i64
// CHECK:         return
func.func @long_carried(%a: i32, %n: index) -> i32 {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : i64
  %0 = arith.extsi %a : i32 to i64
  %1 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %0) -> (i64) {
    %2 = arith.addi %s, %s : i64
    scf.yield %2 : i64
  }
  %3 = arith.shrsi %1, %c32 : i64
  %4 = arith.trunci %3 : i64 to i32
  return %4 : i32
}

// CHECK-LABEL: func.func @long_loop_variable(
// CHECK:         scf.for %{{.*}} = %c0_i32{{.*}} to %{{.*}} step %c1_i32{{.*}} : i32
func.func @long_loop_variable(%a: i32) -> i32 {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %z = arith.constant 0 : i32
  %n = arith.extsi %a : i32 to i64
  %0 = scf.for %i = %c0 to %n step %c1 iter_args(%s = %z) -> (i32) : i64 {
    %1 = arith.trunci %i : i64 to i32
    %2 = arith.xori %s, %1 : i32
    scf.yield %2 : i32
  }
  return %0 : i32
}

// float(double(x) * 0.5) is x * 0.5f; 0.1 is not a float, so that one stays
// (and is reported by --tuda-mosaic-canonicalize-verify).
// CHECK-LABEL: func.func @doubles(
// CHECK:         arith.mulf %{{.*}}, %{{.*}} : f32
// CHECK:         arith.mulf %{{.*}}, %{{.*}} : f64
func.func @doubles(%x: f32) -> (f32, f32) {
  %half = arith.constant 0.5 : f64
  %tenth = arith.constant 0.1 : f64
  %0 = arith.extf %x : f32 to f64
  %1 = arith.mulf %0, %half : f64
  %2 = arith.truncf %1 : f64 to f32
  %3 = arith.mulf %0, %tenth : f64
  %4 = arith.truncf %3 : f64 to f32
  return %2, %4 : f32, f32
}

// fmax takes the other operand when one is a NaN; a constant is not one.
// CHECK-LABEL: func.func @fmax(
// CHECK-SAME:    %[[A:.*]]: vector<8x128xf32>, %[[B:.*]]: vector<8x128xf32>)
// CHECK:         %[[G:.*]] = arith.cmpf oge, %[[A]], %[[B]]
// CHECK:         %[[M:.*]] = arith.select %[[G]], %[[A]], %[[B]]
// CHECK:         %[[N:.*]] = arith.cmpf oeq, %[[B]], %[[B]]
// CHECK:         %[[R:.*]] = arith.select %[[N]], %[[M]], %[[A]]
// CHECK:         %[[Z:.*]] = arith.cmpf ole, %[[R]], %[[C:.*]] : vector<8x128xf32>
// CHECK:         %[[Q:.*]] = arith.select %[[Z]], %[[R]], %[[C]]
// CHECK-NEXT:    return %[[Q]]
func.func @fmax(%a: vector<8x128xf32>, %b: vector<8x128xf32>) -> vector<8x128xf32> {
  %one = arith.constant dense<1.0> : vector<8x128xf32>
  %0 = arith.maxnumf %a, %b : vector<8x128xf32>
  %1 = arith.minnumf %0, %one : vector<8x128xf32>
  return %1 : vector<8x128xf32>
}
