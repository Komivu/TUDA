// Unrolling and splitting must not leave a division, tanh, exp ... with constant
// operands: the canonicalizer folds it with the host's arithmetic, and the TPU
// rounds these ops differently (1 ulp seen on a v5e).
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-loop-opt %tpu_opt_flags | FileCheck %s

// tanh of the loop variable: stays a loop.
// CHECK-LABEL: func.func @iv(
// CHECK:         scf.for
// CHECK:           math.tanh
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @iv(%o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %x = vector.load %o[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %x) -> (vector<8x128xf32>) : i32 {
    %f = arith.sitofp %i : i32 to f32
    %v = vector.broadcast %f : f32 to vector<8x128xf32>
    %t = math.tanh %v : vector<8x128xf32>
    %n = arith.addf %a, %t : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  vector.store %r, %o[%z, %z] : !vm, vector<8x128xf32>
  return
}

// -----

// The constant comes out of a branch that splitting decides, and is divided
// after the loop.
// CHECK-LABEL: func.func @after(
// CHECK:         scf.for
// CHECK:         arith.divf
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @after(%o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %k = arith.constant dense<0.7> : vector<8x128xf32>
  %tenth = arith.constant dense<0.1> : vector<8x128xf32>
  %x = vector.load %o[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %x) -> (vector<8x128xf32>) : i32 {
    %last = arith.cmpi eq, %i, %c1 : i32
    %n = scf.if %last -> (vector<8x128xf32>) {
      scf.yield %k : vector<8x128xf32>
    } else {
      %m = arith.mulf %a, %x : vector<8x128xf32>
      scf.yield %m : vector<8x128xf32>
    }
    scf.yield %n : vector<8x128xf32>
  }
  %d = arith.divf %r, %tenth : vector<8x128xf32>
  vector.store %d, %o[%z, %z] : !vm, vector<8x128xf32>
  return
}

// -----

// Operands that no copy can make constant: unrolled as usual.
// CHECK-LABEL: func.func @fine(
// CHECK-NOT:     scf.for
// CHECK-COUNT-4: math.tanh
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @fine(%o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %x = vector.load %o[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%a = %x) -> (vector<8x128xf32>) : i32 {
    %t = math.tanh %a : vector<8x128xf32>
    %n = arith.addf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  vector.store %r, %o[%z, %z] : !vm, vector<8x128xf32>
  return
}
