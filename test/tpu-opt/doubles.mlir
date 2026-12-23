// The TPU has no f64. A double literal that ends up as a float is rounded at
// compile time (0.1, which float cannot hold exactly, used to leave an f64
// truncation that only libtpu rejected); double arithmetic is an error here.
// REQUIRES: clangir
// RUN: %cir_compile %inputs/doubles.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=literals %tpu_opt_flags | FileCheck %s
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=run_time %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=ERR

// CHECK-LABEL: func.func @literals(
// CHECK-NOT:   f64
// CHECK-DAG:   dense<0.699999988> : vector<8x128xf32>
// CHECK-NOT:   f64
// CHECK:       return

// ERR: doubles.cpp:14:{{[0-9]+}}: error: double arithmetic in a TPU kernel: the TPU has no 64-bit floating point; use float (0.1f, not 0.1)
