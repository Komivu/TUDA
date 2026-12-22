// Diagnostics for unsupported C++ and bad modules.
// REQUIRES: clangir
// RUN: %cir_compile %inputs/unsupported.cpp -o %t.cir
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=MULTI
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=nope %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=NOTFOUND
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=calls_undefined %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=UNDEF
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=bad_grid_dim %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=GRID
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=bad_map %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=MAP

// MULTI: error: module has several kernels; pick one with kernel=<name>: calls_undefined bad_grid_dim bad_map
// NOTFOUND: error: kernel 'nope' not found
// UNDEF: error: call to '{{.*}}undefined_helper{{.*}}', which is neither defined in this translation unit nor a tuda::intrin intrinsic
// GRID: error: grid dimension out of range for grid of rank 1
// MAP: unsupported.cpp:{{[0-9]+}}:{{[0-9]+}}: error: index map function 'one_arg_map(int)' must take 2 int (one per grid dimension) and return tuda::BlockIndex<2>
