// What Pallas (jax e3ce09b, jax/_src/pallas/mosaic/lowering.py,
// lower_jaxpr_to_module) emits for examples/vector_add/vector_add_kernel.cpp's
// Pallas equivalent, before mosaic-serde:
//   pl.pallas_call(lambda x, y, o: o.__setitem__(..., x[...] + y[...]),
//                  grid=(4,), in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))] * 2,
//                  out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)))
// `o[...] = v` lowers through _masked_swap_lowering_rule: a (dead) vector.load
// of the old value plus tpu.vector_store. tpu-opt emits the same
// tpu.vector_store without the dead load. Checked against real Pallas output by
// test/difftest (identical after canonicalize + cse).
// tpu ops are spelled in generic form so the file also parses without the
// Mosaic dialect (--allow-unregistered-dialect).
module @vector_add {
  func.func @vector_add(%arg0: i32,
                        %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>,
                        %arg2: memref<8x128xf32, #tpu.memory_space<vmem>>,
                        %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>)
      attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>],
                  iteration_bounds = array<i64: 4>,
                  scalar_prefetch = 0 : i64, scratch_operands = 0 : i64,
                  tpu.core_type = #tpu.core_type<tc>,
                  window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 128>},
                                   {transform_indices = @transform_1, window_bounds = array<i64: 8, 128>},
                                   {transform_indices = @transform_2, window_bounds = array<i64: 8, 128>}]} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg1[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %1 = vector.load %arg2[%c0_1, %c0_2] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %2 = arith.addf %0, %1 : vector<8x128xf32>
    %c0_3 = arith.constant 0 : index
    %c0_4 = arith.constant 0 : index
    %3 = vector.load %arg3[%c0_3, %c0_4] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    "tpu.vector_store"(%2, %arg3, %c0_3, %c0_4) <{operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>}>
        : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    return
  }
  func.func @transform_0(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
  func.func @transform_1(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
  func.func @transform_2(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
}
