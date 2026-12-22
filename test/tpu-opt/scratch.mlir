// Scratch operands ("scratch=N") and tuda::run_scoped, against the Pallas
// lowering (jax e3ce09b, pallas/mosaic/lowering.py): scratch buffers are the
// trailing kernel operands, counted by scratch_operands and left out of
// window_params; run_scoped is a tpu.region whose buffers are memref.alloca at
// its start and whose result comes back through tpu.yield.
// REQUIRES: clangir, mosaic
// RUN: %cir_compile %inputs/scratch.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=scratch_acc %tpu_opt_flags | FileCheck %s --check-prefix=ACC
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=scratch_two %tpu_opt_flags | FileCheck %s --check-prefix=TWO
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=scoped_mix %tpu_opt_flags | FileCheck %s --check-prefix=MIX
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=too_much_scratch %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=TOOMANY
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=scratch_with_index_map %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=IMAP
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=bare_scoped_alloc %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=BARE

// ACC-LABEL: func.func @scratch_acc(%arg0: i32, %arg1: i32,
// ACC-SAME: %arg2: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<8x128xf32, #tpu.memory_space<vmem>>)
// ACC-SAME: scratch_operands = 1 : i64
// ACC-SAME: window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}]}
// ACC: scf.if
// ACC-NEXT: tpu.vector_store %arg4
// ACC: vector.load %arg4
// ACC: tpu.vector_store %arg4
// ACC: %[[A:.*]] = vector.load %arg4
// ACC: tpu.vector_store %arg3[{{.*}}], %[[A]]
// ACC: func.func @transform_1
// ACC-NOT: func.func @transform_2

// TWO-LABEL: func.func @scratch_two(%arg0: i32,
// TWO-SAME: %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<4xi32, #tpu.memory_space<smem>>)
// TWO-SAME: scratch_operands = 2 : i64
// TWO-NOT: func.func @transform_2

// MIX-LABEL: func.func @scoped_mix
// MIX: scf.for
// MIX-NEXT: %[[R:.*]] = "tpu.region"() ({
// MIX-NEXT: %[[A:.*]] = memref.alloca() : memref<8x128xf32, #tpu.memory_space<vmem>>
// MIX-NEXT: %[[B:.*]] = memref.alloca() : memref<8x128xf32, #tpu.memory_space<vmem>>
// MIX-NEXT: tpu.vector_store %[[A]]
// MIX: tpu.vector_store %[[B]]
// MIX: %[[INNER:.*]] = "tpu.region"() ({
// MIX-NEXT: %[[C:.*]] = memref.alloca() : memref<8x128xf32, #tpu.memory_space<vmem>>
// MIX-NEXT: %[[LB:.*]] = vector.load %[[B]]
// MIX-NEXT: tpu.vector_store %[[C]][{{.*}}], %[[LB]]
// MIX-NEXT: %[[LC:.*]] = vector.load %[[C]]
// MIX-NEXT: tpu.yield %[[LC]] : vector<8x128xf32>
// MIX-NEXT: }) : () -> vector<8x128xf32>
// MIX-NEXT: tpu.yield %[[INNER]] : vector<8x128xf32>
// MIX-NEXT: }) : () -> vector<8x128xf32>
// MIX-NEXT: scf.yield %[[R]]

// TOOMANY: scratch.cpp:{{[0-9]+}}:1: error: scratch=3 but the kernel has only 2 parameters
// IMAP: error: index_map has 3 entries but the kernel has 2 windowed block operands (scratch operands take no entry)
// BARE: scratch.cpp:{{[0-9]+}}:{{[0-9]+}}: error: tuda::intrin::scoped_alloc must be called by tuda::run_scoped (directly inside its body block)
