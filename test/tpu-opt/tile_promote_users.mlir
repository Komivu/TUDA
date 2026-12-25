// Splitting a loop into chunks takes the loops along that use its results. The
// pass must not visit those again (mixed seed 70859: a crash).
// REQUIRES: mosaic
// RUN: %tpu_opt %s --tuda-mosaic-tile-widen | FileCheck %s

// CHECK-LABEL: func.func @users(
// CHECK:         scf.for
// CHECK:         return
!b = memref<256x1024xf32, #tpu.memory_space<vmem>>
func.func @users(%x: !b, %s: !b, %o: !b) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c100 = arith.constant 100 : i32
  %v = vector.load %x[%z, %z] : !b, vector<256x1024xf32>
  %a = scf.for %i = %c0 to %c100 step %c1 iter_args(%t = %v) -> (vector<256x1024xf32>) : i32 {
    %l = vector.load %s[%z, %z] : !b, vector<256x1024xf32>
    %m = arith.mulf %t, %l : vector<256x1024xf32>
    %n = arith.addf %m, %l : vector<256x1024xf32>
    vector.store %n, %s[%z, %z] : !b, vector<256x1024xf32>
    scf.yield %m : vector<256x1024xf32>
  }
  %b = scf.for %i = %c0 to %c100 step %c1 iter_args(%t = %a) -> (vector<256x1024xf32>) : i32 {
    %l = vector.load %s[%z, %z] : !b, vector<256x1024xf32>
    %m = arith.addf %t, %l : vector<256x1024xf32>
    vector.store %m, %s[%z, %z] : !b, vector<256x1024xf32>
    scf.yield %m : vector<256x1024xf32>
  }
  vector.store %b, %o[%z, %z] : !b, vector<256x1024xf32>
  return
}
