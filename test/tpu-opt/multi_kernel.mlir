// Several kernels in one run: kernel=a,b and kernel=* give one nested module
// per kernel, and --emit-mosaic-bytecode writes one file per kernel (%k).
// REQUIRES: clangir
// RUN: %cir_compile %inputs/gotos.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=two_returns,goto_back %tpu_opt_flags | FileCheck %s --check-prefix=TWO
// RUN: %tpu_opt %t.cir '--tuda-to-mosaic=kernel=*' %tpu_opt_flags | FileCheck %s --check-prefix=ALL
// RUN: rm -rf %t.dir && mkdir %t.dir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=two_returns,goto_back %tpu_opt_flags --emit-mosaic-bytecode=%t.dir/%%k.bc -o /dev/null
// RUN: test -s %t.dir/two_returns.bc && test -s %t.dir/goto_back.bc
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=two_returns,goto_back %tpu_opt_flags --emit-mosaic-bytecode=%t.dir/one.bc -o /dev/null 2>&1 | FileCheck %s --check-prefix=NOK
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=two_returns,nope %tpu_opt_flags -o /dev/null 2>&1 | FileCheck %s --check-prefix=NOTFOUND

// TWO:      module {
// TWO-NEXT:   module @two_returns {
// TWO-NEXT:     func.func @two_returns(
// TWO:          func.func @transform_0(
// TWO:        module @goto_back {
// TWO-NEXT:     func.func @goto_back(
// TWO-NOT:    cir.

// ALL: module @goto_back {
// ALL: module @goto_into {
// ALL: module @goto_into_loop {
// ALL: module @two_returns {
// ALL: module @scoped_break {
// ALL: module @scoped_return {

// NOK: error: several kernels: the bytecode output name needs %k
// NOTFOUND: error: kernel 'nope' not found
