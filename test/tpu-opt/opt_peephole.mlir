// --tuda-mosaic-peephole: x / 2^k -> x * 2^-k, exact on the TPU for these k
// (compiler/lib/Transforms/OptPeephole.cpp), and with fast-math reciprocals
// of other constants, of divisors a loop does not change, and rsqrt.
// RUN: %tpu_opt %s --tuda-mosaic-peephole %tpu_opt_flags | FileCheck %s
// RUN: %tpu_opt %s --tuda-mosaic-peephole=fast-math=true %tpu_opt_flags | FileCheck %s --check-prefix=FAST

module @m {
  // CHECK-LABEL: func.func @pow2(
  // CHECK-DAG:   %[[Q:.*]] = arith.constant dense<2.500000e-01> : vector<8x128xf32>
  // CHECK-DAG:   %[[N:.*]] = arith.constant dense<-2.000000e+00> : vector<16x128xbf16>
  // CHECK-DAG:   %[[H:.*]] = arith.constant dense<{{.*}}> : vector<16x128xf16>
  // CHECK:       arith.mulf %arg0, %[[Q]] : vector<8x128xf32>
  // CHECK:       arith.mulf %arg1, %[[N]] : vector<16x128xbf16>
  // CHECK:       arith.mulf %arg2, %[[H]] : vector<16x128xf16>
  // CHECK-NOT:   arith.divf
  // CHECK:       return
  func.func @pow2(%x: vector<8x128xf32>, %y: vector<16x128xbf16>, %z: vector<16x128xf16>) -> (vector<8x128xf32>, vector<16x128xbf16>, vector<16x128xf16>) {
    %c4 = arith.constant dense<4.0> : vector<8x128xf32>
    %ch = arith.constant dense<-0.5> : vector<16x128xbf16>
    %cs = arith.constant dense<16384.0> : vector<16x128xf16>
    %a = arith.divf %x, %c4 : vector<8x128xf32>
    %b = arith.divf %y, %ch : vector<16x128xbf16>
    %c = arith.divf %z, %cs : vector<16x128xf16>
    return %a, %b, %c : vector<8x128xf32>, vector<16x128xbf16>, vector<16x128xf16>
  }

  // libtpu finds the zeros that %s was filled with. It folds their product with
  // a constant but not their quotient, and 0 + x becomes x: other signs of zero.
  // CHECK-LABEL: func.func @stored_constant(
  // CHECK:       arith.divf
  // CHECK:       arith.mulf
  // CHECK:       return
  // FAST-LABEL:  func.func @stored_constant(
  // FAST-NOT:    arith.divf
  // FAST:        return
  func.func @stored_constant(%s: memref<8x128xf32, #tpu.memory_space<vmem>>, %x: vector<8x128xf32>) -> (vector<8x128xf32>, vector<8x128xf32>) {
    %z = arith.constant 0 : index
    %zero = arith.constant dense<0.0> : vector<8x128xf32>
    %c = arith.constant dense<-8.0> : vector<8x128xf32>
    vector.store %zero, %s[%z, %z] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %y = vector.load %s[%z, %z] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %a = arith.divf %y, %c : vector<8x128xf32>
    %b = arith.divf %x, %c : vector<8x128xf32>
    return %a, %b : vector<8x128xf32>, vector<8x128xf32>
  }

  // Not a power of two: libtpu's reciprocal of 3 need not be the nearest one.
  // CHECK-LABEL: func.func @other_constant(
  // CHECK-NOT:   arith.mulf
  // CHECK:       arith.divf
  // FAST-LABEL:  func.func @other_constant(
  // FAST:        %[[R:.*]] = arith.constant dense<0.333333343> : vector<8x128xf32>
  // FAST:        arith.mulf %arg0, %[[R]]
  func.func @other_constant(%x: vector<8x128xf32>) -> vector<8x128xf32> {
    %c3 = arith.constant dense<3.0> : vector<8x128xf32>
    %a = arith.divf %x, %c3 : vector<8x128xf32>
    return %a : vector<8x128xf32>
  }

  // 2^120: the TPU's reciprocal is off in the 13th bit there. A denormal
  // divisor, or one whose reciprocal is a denormal or infinite, is flushed.
  // Zero and infinity have no reciprocal to multiply with. None change, not
  // even with fast-math but for 2^120.
  // CHECK-LABEL: func.func @out_of_range(
  // CHECK-NOT:   arith.mulf
  // CHECK-COUNT-6: arith.divf
  // CHECK-NOT:   arith.mulf
  // CHECK:       return
  // FAST-LABEL:  func.func @out_of_range(
  // FAST-COUNT-1: arith.mulf
  // FAST-COUNT-5: arith.divf
  // FAST:        return
  func.func @out_of_range(%x: vector<8x128xf32>, %z: vector<16x128xf16>) -> (vector<8x128xf32>, vector<8x128xf32>, vector<8x128xf32>, vector<8x128xf32>, vector<8x128xf32>, vector<16x128xf16>) {
    %big = arith.constant dense<0x7B800000> : vector<8x128xf32>
    %max = arith.constant dense<0x7F000000> : vector<8x128xf32>
    %den = arith.constant dense<0x00400000> : vector<8x128xf32>
    %zero = arith.constant dense<0.0> : vector<8x128xf32>
    %inf = arith.constant dense<0x7F800000> : vector<8x128xf32>
    %h15 = arith.constant dense<32768.0> : vector<16x128xf16>
    %a = arith.divf %x, %big : vector<8x128xf32>
    %b = arith.divf %x, %max : vector<8x128xf32>
    %c = arith.divf %x, %den : vector<8x128xf32>
    %d = arith.divf %x, %zero : vector<8x128xf32>
    %e = arith.divf %x, %inf : vector<8x128xf32>
    %f = arith.divf %z, %h15 : vector<16x128xf16>
    return %a, %b, %c, %d, %e, %f : vector<8x128xf32>, vector<8x128xf32>, vector<8x128xf32>, vector<8x128xf32>, vector<8x128xf32>, vector<16x128xf16>
  }

  // Scalars and constants that are not a splat stay.
  // CHECK-LABEL: func.func @not_a_splat(
  // CHECK-COUNT-2: arith.divf
  // CHECK:       return
  // FAST-LABEL:  func.func @not_a_splat(
  // FAST-COUNT-2: arith.divf
  // FAST:        return
  func.func @not_a_splat(%s: f32, %x: vector<1x2xf32>) -> (f32, vector<1x2xf32>) {
    %c4 = arith.constant 4.0 : f32
    %cc = arith.constant dense<[[2.0, 4.0]]> : vector<1x2xf32>
    %a = arith.divf %s, %c4 : f32
    %b = arith.divf %x, %cc : vector<1x2xf32>
    return %a, %b : f32, vector<1x2xf32>
  }

  // CHECK-LABEL: func.func @rsqrt(
  // CHECK-NOT:   math.rsqrt
  // CHECK:       return
  // FAST-LABEL:  func.func @rsqrt(
  // FAST:        %[[A:.*]] = math.rsqrt %arg0
  // FAST:        %[[B:.*]] = math.rsqrt %arg1
  // FAST:        %[[C:.*]] = arith.mulf %arg0, %[[B]]
  // FAST:        return %[[A]], %[[C]]
  func.func @rsqrt(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> (vector<8x128xf32>, vector<8x128xf32>) {
    %one = arith.constant dense<1.0> : vector<8x128xf32>
    %rx = math.sqrt %x : vector<8x128xf32>
    %ry = math.sqrt %y : vector<8x128xf32>
    %a = arith.divf %one, %rx : vector<8x128xf32>
    %b = arith.divf %x, %ry : vector<8x128xf32>
    return %a, %b : vector<8x128xf32>, vector<8x128xf32>
  }

  // The square root is needed anyway.
  // FAST-LABEL:  func.func @sqrt_used(
  // FAST-NOT:    math.rsqrt
  // FAST:        return
  func.func @sqrt_used(%x: vector<8x128xf32>) -> (vector<8x128xf32>, vector<8x128xf32>) {
    %one = arith.constant dense<1.0> : vector<8x128xf32>
    %r = math.sqrt %x : vector<8x128xf32>
    %a = arith.divf %one, %r : vector<8x128xf32>
    return %a, %r : vector<8x128xf32>, vector<8x128xf32>
  }

  // y does not change in either loop: its reciprocal goes in front of both.
  // CHECK-LABEL: func.func @invariant_divisor(
  // CHECK:       scf.for
  // CHECK:       scf.for
  // CHECK:       arith.divf
  // FAST-LABEL:  func.func @invariant_divisor(
  // FAST:        %[[R:.*]] = arith.divf %{{.*}}, %arg1
  // FAST-NEXT:   scf.for
  // FAST:        scf.for {{.*}} iter_args(%[[T:.*]] = %{{.*}})
  // FAST:        arith.mulf %[[T]], %[[R]]
  // FAST-NOT:    arith.divf
  // FAST:        return
  func.func @invariant_divisor(%x: vector<8x128xf32>, %y: vector<8x128xf32>, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%s = %x) -> (vector<8x128xf32>) : i32 {
      %q = scf.for %j = %c0 to %n step %c1 iter_args(%t = %s) -> (vector<8x128xf32>) : i32 {
        %a = arith.divf %t, %y : vector<8x128xf32>
        scf.yield %a : vector<8x128xf32>
      }
      scf.yield %q : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // The divisor changes in the loop.
  // FAST-LABEL:  func.func @carried_divisor(
  // FAST-NOT:    arith.mulf
  // FAST:        return
  func.func @carried_divisor(%x: vector<8x128xf32>, %n: i32) -> vector<8x128xf32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %r = scf.for %i = %c0 to %n step %c1 iter_args(%t = %x) -> (vector<8x128xf32>) : i32 {
      %a = arith.divf %x, %t : vector<8x128xf32>
      scf.yield %a : vector<8x128xf32>
    }
    return %r : vector<8x128xf32>
  }

  // The square root is needed for nothing else.
  // CHECK-LABEL: func.func @cubed_root(
  // CHECK:       arith.divf
  // FAST-LABEL:  func.func @cubed_root(
  // FAST:        %[[R:.*]] = math.rsqrt %arg1
  // FAST-NEXT:   %[[A:.*]] = arith.mulf %arg0, %[[R]]
  // FAST-NEXT:   %[[B:.*]] = arith.mulf %[[A]], %[[R]]
  // FAST-NEXT:   %[[C:.*]] = arith.mulf %[[B]], %[[R]]
  // FAST-NEXT:   return %[[C]]
  func.func @cubed_root(%a: vector<8x128xf32>, %x: vector<8x128xf32>) -> vector<8x128xf32> {
    %s = math.sqrt %x : vector<8x128xf32>
    %p = arith.mulf %x, %s : vector<8x128xf32>
    %q = arith.divf %a, %p : vector<8x128xf32>
    return %q : vector<8x128xf32>
  }

  // Not a power of the same number.
  // FAST-LABEL:  func.func @other_product(
  // FAST:        arith.divf
  func.func @other_product(%a: vector<8x128xf32>, %x: vector<8x128xf32>) -> vector<8x128xf32> {
    %s = math.sqrt %x : vector<8x128xf32>
    %p = arith.mulf %a, %s : vector<8x128xf32>
    %q = arith.divf %a, %p : vector<8x128xf32>
    return %q : vector<8x128xf32>
  }
}
