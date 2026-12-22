// What Pallas (jax e3ce09b, lowering.py: lower_jaxpr_to_module +
// _dot_general_lowering_rule) emits for examples/vector_add/matmul_kernel.cpp's
// Pallas equivalent, before mosaic-serde:
//   def k(a, b, c):
//     c[...] = jnp.dot(a[...], b[...], preferred_element_type=jnp.float32)
//   pl.pallas_call(k, grid=(2, 2),
//                  in_specs=[pl.BlockSpec((128, 512), lambda i, j: (i, 0)),
//                            pl.BlockSpec((512, 128), lambda i, j: (0, j))],
//                  out_specs=pl.BlockSpec((128, 128), lambda i, j: (i, j)),
//                  compiler_params=pltpu.CompilerParams(
//                      dimension_semantics=("parallel", "parallel")))
// The dot becomes a zero accumulator + tpu.matmul with canonical dimension
// numbers; transpose_lhs_hint is false (no implicit transpose). As for
// vector_add, Pallas stores through a dead load + tpu.vector_store; tpu-opt
// emits the same tpu.vector_store without the load. Checked against real
// Pallas output by test/difftest. tpu ops in generic form (see vector_add).
module @matmul_bf16 {
  func.func @matmul_bf16(%arg0: i32, %arg1: i32,
                         %arg2: memref<128x512xbf16, #tpu.memory_space<vmem>>,
                         %arg3: memref<512x128xbf16, #tpu.memory_space<vmem>>,
                         %arg4: memref<128x128xf32, #tpu.memory_space<vmem>>)
      attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>],
                  iteration_bounds = array<i64: 2, 2>,
                  scalar_prefetch = 0 : i64, scratch_operands = 0 : i64,
                  tpu.core_type = #tpu.core_type<tc>,
                  window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 128, 512>},
                                   {transform_indices = @transform_1, window_bounds = array<i64: 512, 128>},
                                   {transform_indices = @transform_2, window_bounds = array<i64: 128, 128>}]} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg2[%c0, %c0_0] : memref<128x512xbf16, #tpu.memory_space<vmem>>, vector<128x512xbf16>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %1 = vector.load %arg3[%c0_1, %c0_2] : memref<512x128xbf16, #tpu.memory_space<vmem>>, vector<512x128xbf16>
    %cst = arith.constant dense<0.000000e+00> : vector<128x128xf32>
    %2 = "tpu.matmul"(%0, %1, %cst) <{dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs_hint = false}>
        : (vector<128x512xbf16>, vector<512x128xbf16>, vector<128x128xf32>) -> vector<128x128xf32>
    %c0_3 = arith.constant 0 : index
    %c0_4 = arith.constant 0 : index
    %3 = vector.load %arg4[%c0_3, %c0_4] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
    "tpu.vector_store"(%2, %arg4, %c0_3, %c0_4) <{operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>}>
        : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    return
  }
  func.func @transform_0(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
  func.func @transform_1(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    return %c0_i32, %arg1 : i32, i32
  }
  func.func @transform_2(%arg0: i32, %arg1: i32) -> (i32, i32) {
    return %arg0, %arg1 : i32, i32
  }
}
