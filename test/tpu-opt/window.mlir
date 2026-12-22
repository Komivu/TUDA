// Index maps on the parameter types (tuda::Window<Ref, Index...>) instead of
// an index_map= string, from Inputs/window.cpp.
// REQUIRES: clangir
// RUN: %cir_compile %inputs/window.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=by_string %tpu_opt_flags -o %t.string.mlir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=by_type %tpu_opt_flags -o %t.type.mlir
// RUN: sed -e 's/@by_string/@K/' -e 's/module @by_string/module @K/' %t.string.mlir > %t.a.mlir
// RUN: sed -e 's/@by_type/@K/' -e 's/module @by_type/module @K/' %t.type.mlir > %t.b.mlir
// RUN: diff %t.a.mlir %t.b.mlir
// RUN: FileCheck %s --check-prefix=SAME < %t.type.mlir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=mixed %tpu_opt_flags | FileCheck %s --check-prefix=MIXED
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=both_forms %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=BOTH
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=grid_out_of_range %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=GRID
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=prefetch_out_of_range %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=PREFETCH
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=window_scratch %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=SCRATCH

// The string and type forms give the same module (checked by diff above).
// SAME-LABEL: func.func @transform_0(%arg0: i32, %arg1: i32, %arg2: memref<3xi32, #tpu.memory_space<smem>>) -> (i32, i32)
// SAME:         %[[J:.*]] = arith.index_cast %arg1
// SAME:         %[[P:.*]] = memref.load %arg2[%[[J]]]
// SAME:         return %[[P]], %arg0
// SAME-LABEL: func.func @transform_1(
// SAME:         return %c0_i32, %arg1
// SAME-LABEL: func.func @transform_2(
// SAME:         return %arg0, %c0_i32

// MIXED-LABEL: func.func @transform_0(
// MIXED:         %[[P:.*]] = memref.load %arg1[%c3]
// MIXED:         return %[[P]], %c0_i32
// MIXED-LABEL: func.func @transform_1(
// MIXED:         return %c0_i32, %c0_i32
// MIXED-LABEL: func.func @transform_2(
// MIXED:         return %c1_i32
// MIXED-LABEL: func.func @transform_3(
// MIXED:         return %arg0, %c0_i32

// BOTH: error: index_map= and tuda::Window parameters cannot be mixed; write the index map on the types only
// GRID: error: parameter 0: tuda::Window uses grid id 'j' but the grid has only 1 dims
// PREFETCH: error: parameter 1: tuda::Window uses tuda::p<1> but the kernel has only 1 scalar-prefetch operands (prefetch=)
// SCRATCH: error: parameter 1 is a tuda::Window, but scratch operands have no index map; use the plain VmemRef / SmemRef
