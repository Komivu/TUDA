// tuda::log / sqrt / tanh and an int8 SMEM scalar-prefetch operand, compiled
// from Inputs/kernels.cpp at test time.
// REQUIRES: clangir
// RUN: %cir_compile %inputs/kernels.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=math_i8 %tpu_opt_flags | FileCheck %s

// CHECK-LABEL: func.func @math_i8(
// CHECK-SAME: memref<4xi8, #tpu.memory_space<smem>>
// CHECK: %[[B:.*]] = memref.load %{{.*}} : memref<4xi8, #tpu.memory_space<smem>>
// CHECK: arith.sitofp %[[B]] : i8 to f32
// CHECK: math.log
// CHECK: math.sqrt
// CHECK: math.tanh
