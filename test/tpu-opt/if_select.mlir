// libtpu folds more than the canonicalizer, and register by register. An scf.if
// that then only picks one of two vectors becomes an arith.select on a scalar
// i1, which libtpu cannot lower ("failed to legalize operation
// 'arith.select'"). What it could fold moves in front of the scf.if, so that the
// select is made here, with a mask.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --tuda-mosaic-canonicalize-verify | FileCheck %s

// The maximum of a constant.
// CHECK-LABEL: func.func @constant(
// CHECK-NOT:     scf.if
// CHECK:         %[[M:.*]] = vector.broadcast %arg0 : i1 to vector<8x128xi1>
// CHECK:         arith.select %[[M]], %{{.*}}, %{{.*}} : vector<8x128xi1>, vector<8x128xf32>
func.func @constant(%c: i1, %x: vector<8x128xf32>) -> vector<8x128xf32> {
  %half = arith.constant dense<5.0e-01> : vector<8x128xf32>
  %inf = arith.constant dense<0xFF800000> : vector<128xf32>
  %r = scf.if %c -> (vector<8x128xf32>) {
    scf.yield %x : vector<8x128xf32>
  } else {
    %m = vector.multi_reduction <maximumf>, %half, %inf [0] : vector<8x128xf32> to vector<128xf32>
    %b = vector.broadcast %m : vector<128xf32> to vector<8x128xf32>
    scf.yield %b : vector<8x128xf32>
  }
  return %r : vector<8x128xf32>
}

// The upper register is x's in both branches.
// CHECK-LABEL: func.func @registers(
// CHECK-NOT:     scf.if
// CHECK:         arith.select %{{.*}}, %{{.*}}, %{{.*}} : vector<16x128xi1>, vector<16x128xf32>
func.func @registers(%c: i1, %x: vector<16x128xf32>, %y: vector<8x128xf32>) -> vector<16x128xf32> {
  %r = scf.if %c -> (vector<16x128xf32>) {
    scf.yield %x : vector<16x128xf32>
  } else {
    %t = vector.extract_strided_slice %x offsets = [0, 0], sizes = [8, 128], strides = [1, 1] : vector<16x128xf32> to vector<8x128xf32>
    %b = tpu.concatenate %t, %y in 0 : vector<8x128xf32>, vector<8x128xf32> -> vector<16x128xf32>
    scf.yield %b : vector<16x128xf32>
  }
  return %r : vector<16x128xf32>
}

// Work stays in its branch.
// CHECK-LABEL: func.func @work(
// CHECK:         scf.if
// CHECK:           math.exp
func.func @work(%c: i1, %x: vector<8x128xf32>) -> vector<8x128xf32> {
  %r = scf.if %c -> (vector<8x128xf32>) {
    scf.yield %x : vector<8x128xf32>
  } else {
    %e = math.exp %x : vector<8x128xf32>
    scf.yield %e : vector<8x128xf32>
  }
  return %r : vector<8x128xf32>
}

// Not one op of a result that stays in its branch anyway: the reshaped tile
// would only take VMEM on both paths.
// CHECK-LABEL: func.func @reshaped(
// CHECK:         scf.if
// CHECK:           vector.shape_cast
// CHECK:           math.exp
func.func @reshaped(%c: i1, %x: vector<16x128xf32>) -> vector<16x128xf32> {
  %r = scf.if %c -> (vector<16x128xf32>) {
    scf.yield %x : vector<16x128xf32>
  } else {
    %s = vector.shape_cast %x : vector<16x128xf32> to vector<8x256xf32>
    %e = math.exp %s : vector<8x256xf32>
    %b = vector.shape_cast %e : vector<8x256xf32> to vector<16x128xf32>
    scf.yield %b : vector<16x128xf32>
  }
  return %r : vector<16x128xf32>
}

// The first register of x and y can be identical after a previous store is
// forwarded. Do the inexpensive integer work before the vector select.
// CHECK-LABEL: func.func @bitwise(
// CHECK-NOT:     scf.if
// CHECK:         arith.xori
// CHECK:         arith.minsi
// CHECK:         vector.broadcast
// CHECK:         arith.select
func.func @bitwise(%c: i1, %x: vector<8x384xi32>, %y: vector<8x384xi32>) -> vector<8x384xi32> {
  %r = scf.if %c -> (vector<8x384xi32>) {
    %a = arith.xori %x, %y : vector<8x384xi32>
    %b = arith.maxsi %x, %y : vector<8x384xi32>
    %d = arith.minsi %a, %b : vector<8x384xi32>
    scf.yield %d : vector<8x384xi32>
  } else {
    scf.yield %x : vector<8x384xi32>
  }
  return %r : vector<8x384xi32>
}

// Large branches are not made unconditional.
// CHECK-LABEL: func.func @large_bitwise(
// CHECK:         scf.if
// CHECK:           arith.xori
func.func @large_bitwise(%c: i1, %x: vector<256x128xi32>, %y: vector<256x128xi32>) -> vector<256x128xi32> {
  %r = scf.if %c -> (vector<256x128xi32>) {
    %a = arith.xori %x, %y : vector<256x128xi32>
    scf.yield %a : vector<256x128xi32>
  } else {
    scf.yield %x : vector<256x128xi32>
  }
  return %r : vector<256x128xi32>
}
