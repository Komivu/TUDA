// C++ for / if / helpers / compares, compiled from Inputs/kernels.cpp at test
// time (needs a ClangIR-enabled clang: -DTUDA_CLANGIR_CXX).
// REQUIRES: clangir
// RUN: %cir_compile %inputs/kernels.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=loops %tpu_opt_flags | FileCheck %s --check-prefixes=LOOPS,LOOPS-%store_prefix
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=select_relu %tpu_opt_flags | FileCheck %s --check-prefix=SELECT
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=int_ops %tpu_opt_flags | FileCheck %s --check-prefix=INT
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=bf16_cast %tpu_opt_flags | FileCheck %s --check-prefix=BF16
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=matmul_loop %tpu_opt_flags | FileCheck %s --check-prefix=MMLOOP

// for (int r = 0; r <= n; ++r) with n = num_programs<1>() (= 2), a helper
// taking Tile& (inlined, promoted), a nested loop, and if/else on program_id.
// LOOPS-LABEL: func.func @loops(
// LOOPS-SAME:  %[[I:[a-z0-9]+]]: i32, %[[J:[a-z0-9]+]]: i32,
// LOOPS-DAG:   %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<8x128xf32>
// LOOPS-DAG:   %[[C0I:.*]] = arith.constant 0 : i32
// LOOPS-DAG:   %[[C1I:.*]] = arith.constant 1 : i32
// LOOPS-DAG:   %[[C3I:.*]] = arith.constant 3 : i32
// LOOPS:       %[[X:.*]] = vector.load
// LOOPS:       %[[Y:.*]] = vector.load
// LOOPS:       %[[L:.*]] = scf.for %[[R:.*]] = %[[C0I]] to %[[C3I]] step %[[C1I]] iter_args(%[[ACC:.*]] = %[[ZERO]]) -> (vector<8x128xf32>)  : i32 {
// LOOPS:         arith.sitofp %[[R]] : i32 to f32
// LOOPS:         vector.broadcast
// LOOPS:         %[[AX:.*]] = arith.addf %[[ACC]],
// LOOPS:         %[[IN:.*]] = scf.for %{{.*}} = %[[C1I]] to %[[C3I]] step %[[C1I]] iter_args(%[[ACC2:.*]] = %[[AX]]) -> (vector<8x128xf32>)  : i32 {
// LOOPS-NEXT:      %[[D:.*]] = arith.subf %[[ACC2]], %[[Y]] : vector<8x128xf32>
// LOOPS-NEXT:      scf.yield %[[D]]
// LOOPS:         scf.yield %[[IN]]
// LOOPS:       %[[COND:.*]] = arith.cmpi ne, %[[J]], %[[C0I]] : i32
// LOOPS:       %[[RES:.*]] = scf.if %[[COND]] -> (vector<8x128xf32>) {
// LOOPS:         arith.negf %[[L]]
// LOOPS:       } else {
// LOOPS:         arith.divf %[[L]]
// LOOPS-STORE-TPU: tpu.vector_store {{.*}}, %[[RES]]
// LOOPS-STORE-VEC: vector.store %[[RES]]
// LOOPS-NOT:   cir.

// SELECT-LABEL: func.func @select_relu(
// SELECT:       %[[A:.*]] = vector.load
// SELECT:       %[[B:.*]] = vector.load
// SELECT:       %[[M:.*]] = arith.cmpf ogt, %[[A]], %[[B]] : vector<8x128xf32>
// SELECT:       %[[S:.*]] = arith.select %[[M]], %[[A]], %[[B]] : vector<8x128xi1>, vector<8x128xf32>
// fmax(x, 0): libtpu has no arith.maxnumf.
// SELECT:       %[[G:.*]] = arith.cmpf oge, %[[S]], %[[Z:.*]] : vector<8x128xf32>
// SELECT:       arith.select %[[G]], %[[S]], %[[Z]] : vector<8x128xi1>, vector<8x128xf32>
// SELECT-NOT:   maxnumf
// SELECT:       math.exp %[[B]] : vector<8x128xf32>

// INT-LABEL: func.func @int_ops(
// INT:       arith.divsi
// INT:       arith.remsi
// INT:       arith.shli
// INT:       arith.addi
// INT:       arith.sitofp {{.*}} : vector<8x128xi32> to vector<8x128xf32>

// BF16-LABEL: func.func @bf16_cast(%{{.*}}: i32, %{{.*}}: memref<16x128xbf16, #tpu.memory_space<vmem>>, %{{.*}}: memref<16x128xf32, #tpu.memory_space<vmem>>)
// BF16:       arith.extf {{.*}} : vector<16x128xbf16> to vector<16x128xf32>

// K-loop accumulation: the accumulator is an scf.for iter_arg feeding tpu.matmul.
// MMLOOP-LABEL: func.func @matmul_loop(
// MMLOOP:       scf.for {{.*}} iter_args(%[[ACC:.*]] = %{{.*}}) -> (vector<8x128xf32>)
// MMLOOP:         %[[M:.*]] = {{"?}}tpu.matmul{{"?}}{{.*}}, %[[ACC]]
// MMLOOP:         scf.yield %[[M]]
