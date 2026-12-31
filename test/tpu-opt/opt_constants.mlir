// --tuda-mosaic-loop-opt must not bring a float op together with a constant that
// the loop kept apart from it. MLIR and libtpu then make x + 0, x * 1 and
// max(x, -inf) an x, which keeps denormals and NaN payloads that the TPU's
// arithmetic does not, and fold constants without flushing denormals. All
// seen on a v5e; a loop of at least two iterations hides the constant.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-loop-opt %tpu_opt_flags | FileCheck %s
// RUN: %tpu_opt %s --split-input-file --tuda-mosaic-loop-opt=fast-math=true %tpu_opt_flags | FileCheck %s --check-prefix=FAST

// A sum from zero: two iterations of two copies are left. x + 0 is not x for
// -0 either.
// FAST-LABEL: func.func @sum(
// FAST-NOT:      scf.for
// FAST:          return
// CHECK-LABEL: func.func @sum(
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c4_i32 step %c2_i32
// CHECK-COUNT-2:   arith.addf
// CHECK-NOT:       arith.addf
// CHECK:         return
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @sum(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %zero) -> (vector<8x128xf32>) : i32 {
    %n = arith.addf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// Eleven iterations: five copies would leave a single one over, so it is four,
// and the other three stay a loop as well.
// CHECK-LABEL: func.func @product(
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c8_i32 step %c4_i32
// CHECK-COUNT-4:   arith.mulf
// CHECK:         scf.for %{{.*}} = %c8_i32 to %c11_i32 step %c1_i32
// CHECK-NEXT:      arith.mulf
// CHECK-NEXT:      scf.yield
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @product(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c11 = arith.constant 11 : i32
  %one = arith.constant dense<1.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c11 step %c1 iter_args(%t = %one) -> (vector<8x128xf32>) : i32 {
    %n = arith.mulf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// The result of arithmetic is no denormal and has no payload, so 1 * x is x.
// CHECK-LABEL: func.func @product_of_results(
// CHECK-NOT:     scf.for
// CHECK:         return
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @product_of_results(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %one = arith.constant dense<1.0> : vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %one) -> (vector<8x128xf32>) : i32 {
    %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
    %y = arith.addf %x, %t : vector<8x128xf32>
    %n = arith.mulf %t, %y : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// A constant that nothing simplifies away: unrolled.
// CHECK-LABEL: func.func @half(
// CHECK-NOT:     scf.for
// CHECK:         return
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @half(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %half = arith.constant dense<0.5> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %half) -> (vector<8x128xf32>) : i32 {
    %n = arith.addf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// 1e-20 * 1e-20 is a denormal on the host and zero on the TPU. The copies
// see it whatever the trip count is: the loop stays.
// CHECK-LABEL: func.func @denormal(
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c4_i32 step %c1_i32
// CHECK:           arith.mulf %arg{{.*}}, %cst
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @denormal(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %small = arith.constant dense<1.0e-20> : vector<8x128xf32>
  %next = arith.constant dense<2.0e-20> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %x, %s = %small) -> (vector<8x128xf32>, vector<8x128xf32>) : i32 {
    %p = arith.mulf %s, %small : vector<8x128xf32>
    %n = arith.addf %t, %p : vector<8x128xf32>
    scf.yield %n, %next : vector<8x128xf32>, vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r#0 <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// max(x, x) is x, denormals included, if the maximum starts with an operand.
// CHECK-LABEL: func.func @maximum(
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c4_i32 step %c2_i32
// CHECK-COUNT-2:   arith.maximumf
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @maximum(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %y = vector.load %o[%z, %z] : !vm, vector<8x128xf32>
  %r:2 = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %x, %u = %y) -> (vector<8x128xf32>, vector<8x128xf32>) : i32 {
    %n = arith.maximumf %t, %x : vector<8x128xf32>
    %m = arith.addf %u, %n : vector<8x128xf32>
    scf.yield %n, %m : vector<8x128xf32>, vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r#1 <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// libtpu knows that the buffer holds zeros if no loop is in between: the sum in
// memory stays a loop,
// CHECK-LABEL: func.func @sum_in_memory(
// CHECK:         tpu.vector_store
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c4_i32 step %c2_i32
// and the invariant load is not moved next to the store.
// CHECK-LABEL: func.func @invariant_load(
// CHECK:         tpu.vector_store
// CHECK-NEXT:    scf.for
// CHECK:           vector.load %arg1
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @sum_in_memory(%a: !vm, %s: !vm, %o: !vm) attributes {scratch_operands = 1 : i32} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  tpu.vector_store %o[%z, %z], %zero <strides = []> : !vm, vector<8x128xf32>,
  scf.for %i = %c0 to %c4 step %c1 : i32 {
    %t = vector.load %o[%z, %z] : !vm, vector<8x128xf32>
    %n = arith.addf %t, %x : vector<8x128xf32>
    tpu.vector_store %o[%z, %z], %n <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @invariant_load(%a: !vm, %s: !vm, %o: !vm) attributes {scratch_operands = 1 : i32} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c100 = arith.constant 100 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  tpu.vector_store %s[%z, %z], %zero <strides = []> : !vm, vector<8x128xf32>,
  scf.for %i = %c0 to %c100 step %c1 : i32 {
    %t = vector.load %s[%z, %z] : !vm, vector<8x128xf32>
    %n = arith.addf %x, %t : vector<8x128xf32>
    tpu.vector_store %o[%z, %z], %n <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}

// -----

// In a kernel with a grid the sum may start from a zero that only the TPU knows
// to be one: the loop goes, and the first addition stays an addition.
// CHECK-LABEL: func.func @sum_in_grid(
// CHECK:         %[[S:.*]] = arith.shrsi %arg0, %c31_i32 : i32
// CHECK-NEXT:    %[[F:.*]] = arith.sitofp %[[S]] : i32 to f32
// CHECK-NEXT:    %[[Z:.*]] = vector.broadcast %[[F]] : f32 to vector<8x128xf32>
// CHECK-NOT:     scf.for
// CHECK:         arith.addf %[[Z]], %{{.*}}
// CHECK-COUNT-3: arith.addf
// A product from 1, and -0, which 0 + -0 does not give: that loop stays.
// CHECK-LABEL: func.func @product_in_grid(
// CHECK:         arith.addf %{{.*}}, %cst{{.*}} : f32
// CHECK-NOT:     scf.for
// CHECK:         return
// CHECK-LABEL: func.func @negative_zero(
// CHECK:         scf.for
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @sum_in_grid(%g: i32, %a: !vm, %o: !vm) attributes {iteration_bounds = array<i64: 4>} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %zero) -> (vector<8x128xf32>) : i32 {
    %n = arith.addf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}
func.func @product_in_grid(%g: i32, %a: !vm, %o: !vm) attributes {iteration_bounds = array<i64: 4>} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %one = arith.constant dense<1.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %one) -> (vector<8x128xf32>) : i32 {
    %n = arith.mulf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}
func.func @negative_zero(%g: i32, %a: !vm, %o: !vm) attributes {iteration_bounds = array<i64: 4>} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<-0.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%t = %zero) -> (vector<8x128xf32>) : i32 {
    %n = arith.addf %t, %x : vector<8x128xf32>
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %o[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// The first iteration would be split off, and see the zero.
// CHECK-LABEL: func.func @first(
// CHECK:         scf.for
// CHECK:           arith.addf
// CHECK:           scf.if
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @first(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c100 = arith.constant 100 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %r = scf.for %i = %c0 to %c100 step %c1 iter_args(%t = %zero) -> (vector<8x128xf32>) : i32 {
    %n = arith.addf %t, %x : vector<8x128xf32>
    %c = arith.cmpi eq, %i, %c0 : i32
    scf.if %c {
      tpu.vector_store %o[%z, %z], %n <strides = []> : !vm, vector<8x128xf32>,
    }
    scf.yield %n : vector<8x128xf32>
  }
  tpu.vector_store %a[%z, %z], %r <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// The loop would go away with the load, and max(t, x) become max(x, x), an x
// (dma seed 40379).
// CHECK-LABEL: func.func @loop_of_a_load(
// CHECK:         %[[T:.*]] = scf.for
// CHECK:           vector.load
// CHECK:         arith.maximumf
// FAST-LABEL: func.func @loop_of_a_load(
// FAST-NOT:      scf.for
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @loop_of_a_load(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c40 = arith.constant 40 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %t = scf.for %i = %c0 to %c40 step %c1 iter_args(%u = %zero) -> (vector<8x128xf32>) : i32 {
    %l = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
    scf.yield %l : vector<8x128xf32>
  }
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %m = arith.maximumf %t, %x : vector<8x128xf32>
  tpu.vector_store %o[%z, %z], %m <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// The same without a load: a slice of x is as raw as x.
// CHECK-LABEL: func.func @loop_of_a_slice(
// CHECK:         scf.for
// CHECK:         arith.maximumf
func.func @loop_of_a_slice(%x: vector<16x128xf32>) -> vector<8x128xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c40 = arith.constant 40 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %t = scf.for %i = %c0 to %c40 step %c1 iter_args(%u = %zero) -> (vector<8x128xf32>) : i32 {
    %s = vector.extract_strided_slice %x offsets = [8, 0], sizes = [8, 128], strides = [1, 1] : vector<16x128xf32> to vector<8x128xf32>
    scf.yield %s : vector<8x128xf32>
  }
  %y = vector.extract_strided_slice %x offsets = [8, 0], sizes = [8, 128], strides = [1, 1] : vector<16x128xf32> to vector<8x128xf32>
  %m = arith.maximumf %t, %y : vector<8x128xf32>
  return %m : vector<8x128xf32>
}

// -----

// The index of a grid of one step is a constant to libtpu, and so is an
// iteration's own index plus that: the first copy would add 0 to x.
// CHECK-LABEL: func.func @one_step(
// CHECK:         scf.for
// CHECK:           arith.addf
// CHECK-LABEL: func.func @more_steps(
// CHECK-NOT:     scf.for
// CHECK:         return
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @one_step(%pid: i32, %a: !vm, %o: !vm) attributes {iteration_bounds = array<i64: 1>} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  scf.for %i = %c0 to %c3 step %c1 : i32 {
    %n = arith.addi %pid, %i : i32
    %f = arith.sitofp %n : i32 to f32
    %v = vector.broadcast %f : f32 to vector<8x128xf32>
    %s = arith.addf %x, %v : vector<8x128xf32>
    tpu.vector_store %o[%z, %z], %s <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}
func.func @more_steps(%pid: i32, %a: !vm, %o: !vm) attributes {iteration_bounds = array<i64: 2>} {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  scf.for %i = %c0 to %c3 step %c1 : i32 {
    %n = arith.addi %pid, %i : i32
    %f = arith.sitofp %n : i32 to f32
    %v = vector.broadcast %f : f32 to vector<8x128xf32>
    %s = arith.addf %x, %v : vector<8x128xf32>
    tpu.vector_store %o[%z, %z], %s <strides = []> : !vm, vector<8x128xf32>,
  }
  return
}

// -----

// Two loops around the load go away one after the other.
// CHECK-LABEL: func.func @nested(
// CHECK:         scf.for
// CHECK:         arith.maximumf
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @nested(%a: !vm, %o: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c40 = arith.constant 40 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %t = scf.for %i = %c0 to %c40 step %c1 iter_args(%u = %zero) -> (vector<8x128xf32>) : i32 {
    %r = scf.for %j = %c0 to %c40 step %c1 iter_args(%w = %u) -> (vector<8x128xf32>) : i32 {
      %l = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
      scf.yield %l : vector<8x128xf32>
    }
    scf.yield %r : vector<8x128xf32>
  }
  %x = vector.load %a[%z, %z] : !vm, vector<8x128xf32>
  %m = arith.maximumf %t, %x : vector<8x128xf32>
  tpu.vector_store %o[%z, %z], %m <strides = []> : !vm, vector<8x128xf32>,
  return
}

// -----

// Without the loop between them, libtpu sees that the load of s reads the 0:
// y + 0 is y. The loop itself may stay or go, but not its load on its own.
// CHECK-LABEL: func.func @past(
// CHECK:         vector.store
// CHECK:         scf.for
// CHECK:           vector.load
// CHECK:         arith.addf
!vm = memref<8x128xf32, #tpu.memory_space<vmem>>
func.func @past(%x: !vm, %y: !vm, %s: !vm, %o: !vm, %p: !vm) {
  %z = arith.constant 0 : index
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c40 = arith.constant 40 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %two = arith.constant dense<2.0> : vector<8x128xf32>
  vector.store %zero, %s[%z, %z] : !vm, vector<8x128xf32>
  %t = scf.for %i = %c0 to %c40 step %c1 iter_args(%u = %two) -> (vector<8x128xf32>) : i32 {
    %l = vector.load %x[%z, %z] : !vm, vector<8x128xf32>
    scf.yield %l : vector<8x128xf32>
  }
  %v = vector.load %y[%z, %z] : !vm, vector<8x128xf32>
  %w = vector.load %s[%z, %z] : !vm, vector<8x128xf32>
  %a = arith.addf %v, %w : vector<8x128xf32>
  vector.store %a, %o[%z, %z] : !vm, vector<8x128xf32>
  vector.store %t, %p[%z, %z] : !vm, vector<8x128xf32>
  return
}

// -----

// Split at 40, the second loop would compute max(x, x).
// CHECK-LABEL: func.func @split_select(
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c80_i32
// CHECK:           arith.maximumf
func.func @split_select(%x: vector<8x128xf32>, %y: vector<8x128xf32>) -> vector<8x128xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c40 = arith.constant 40 : i32
  %c80 = arith.constant 80 : i32
  %zero = arith.constant dense<0.0> : vector<8x128xf32>
  %r = scf.for %i = %c0 to %c80 step %c1 iter_args(%v = %zero) -> (vector<8x128xf32>) : i32 {
    %late = arith.cmpi sge, %i, %c40 : i32
    %t = scf.if %late -> (vector<8x128xf32>) {
      scf.yield %x : vector<8x128xf32>
    } else {
      scf.yield %y : vector<8x128xf32>
    }
    %m = arith.maximumf %t, %x : vector<8x128xf32>
    scf.yield %m : vector<8x128xf32>
  }
  return %r : vector<8x128xf32>
}

// -----

// Independent factors from different rows: libtpu reassociates the unrolled
// chain, even when it has no neutral start. Window seed 302309.
// CHECK-LABEL: func.func @row_product(
// CHECK:         scf.for %{{.*}} = %c0_i32 to %c16_i32 step %c1_i32
// CHECK:           arith.mulf
// CHECK-NEXT:      scf.yield
// FAST-LABEL: func.func @row_product(
// FAST-NOT:      scf.for
// FAST-COUNT-16: arith.mulf
// FAST:          return
!input = memref<128x128xf32, #tpu.memory_space<vmem>>
func.func @row_product(%x: !input, %init: vector<8x128xf32>) -> vector<8x128xf32> {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c8 = arith.constant 8 : i32
  %c16 = arith.constant 16 : i32
  %z = arith.constant 0 : index
  %r = scf.for %i = %c0 to %c16 step %c1 iter_args(%t = %init) -> (vector<8x128xf32>) : i32 {
    %idx = arith.muli %i, %c8 : i32
    %row = arith.index_cast %idx : i32 to index
    %v = vector.load %x[%row, %z] : !input, vector<8x128xf32>
    %m = arith.mulf %v, %t : vector<8x128xf32>
    scf.yield %m : vector<8x128xf32>
  }
  return %r : vector<8x128xf32>
}
