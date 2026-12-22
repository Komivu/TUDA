// goto loops, gotos into nested blocks, jumps out of run_scoped bodies and
// several early returns, compiled from Inputs/gotos.cpp.
// REQUIRES: clangir
// RUN: %cir_compile %inputs/gotos.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=goto_back %tpu_opt_flags | FileCheck %s --check-prefix=BACK
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=goto_into %tpu_opt_flags | FileCheck %s --check-prefix=INTO
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=goto_into_loop %tpu_opt_flags | FileCheck %s --check-prefix=LOOP
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=two_returns %tpu_opt_flags | FileCheck %s --check-prefix=RET
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=scoped_break %tpu_opt_flags | FileCheck %s --check-prefix=SBRK
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=scoped_return %tpu_opt_flags | FileCheck %s --check-prefix=SRET
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=goto_back_into_if %tpu_opt_flags | FileCheck %s --check-prefix=BIF
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=goto_cross %tpu_opt_flags | FileCheck %s --check-prefix=CROSS
// RUN: %tpu_opt %t.cir "--tuda-to-mosaic=kernel=goto_into_loop i1-as-i32=true" %tpu_opt_flags | FileCheck %s --check-prefix=LOOPW
// RUN: %tpu_opt %t.cir "--tuda-to-mosaic=kernel=two_returns i1-as-i32=true" %tpu_opt_flags | FileCheck %s --check-prefix=RETW
// RUN: %tpu_opt %t.cir "--tuda-to-mosaic=kernel=goto_back_into_if i1-as-i32=true" %tpu_opt_flags | FileCheck %s --check-prefix=BIFW

// The goto loop becomes a do-while: the body sits in the before region.
// BACK-LABEL: func.func @goto_back(
// BACK:       %[[A:.*]] = vector.load
// BACK:       %[[L:.*]]:2 = scf.while (%{{.*}} = %[[A]], %{{.*}}) : (vector<8x128xf32>, i32)
// BACK-NEXT:    arith.addf
// BACK-NEXT:    arith.addi
// BACK-NEXT:    arith.cmpi slt
// BACK-NEXT:    scf.condition
// BACK-NEXT:  } do {
// BACK-NEXT:  ^bb0
// BACK-NEXT:    scf.yield
// BACK:       vector_store {{.*}}, %[[L]]#0
// BACK-NOT:   cir.

// The goto's flag skips the doubling and also opens the if it jumps into.
// INTO-LABEL: func.func @goto_into(
// INTO-SAME:  %[[I:[a-z0-9]+]]: i32,
// INTO:       %[[A:.*]] = vector.load
// INTO:       %[[G:.*]] = arith.cmpi eq, %[[I]]
// INTO:       %[[D:.*]] = scf.if
// INTO-NEXT:    arith.addf %[[A]], %[[A]]
// INTO:       } else {
// INTO-NEXT:    scf.yield %[[A]]
// INTO:       %[[T:.*]] = arith.ori %{{.*}}, %[[G]]
// INTO-NEXT:  scf.if %[[T]]
// INTO-NEXT:    arith.mulf %[[D]], %[[D]]
// INTO-NOT:   cir.

// Entering the loop skips its first test (the flag is or-ed into it) and the
// ++i; the continue at the label leaves only the sideways goto's loop and
// then skips the squaring.
// LOOP-LABEL: func.func @goto_into_loop(
// LOOP:       %[[W:.*]]:4 = scf.while
// LOOP:         arith.cmpi slt
// LOOP-NEXT:    arith.ori
// LOOP-NEXT:    scf.condition
// LOOP:         %[[IN:.*]]:3 = scf.while
// LOOP:         } do {
// LOOP:         scf.if %[[IN]]#0
// LOOP-NEXT:      scf.yield
// LOOP-NEXT:    } else {
// LOOP-NEXT:      arith.mulf
// LOOP:       vector_store {{.*}}, %[[W]]#1
// LOOP-NOT:   cir.

// The second return is tested again before the last store.
// RET-LABEL: func.func @two_returns(
// RET:       vector_store
// RET:       %[[R:.*]] = scf.if
// RET:         arith.select
// RET:       %[[N:.*]] = arith.xori %[[R]]
// RET-NEXT:  scf.if %[[N]]
// RET-NEXT:    arith.addf
// RET-NEXT:    vector_store
// RET-NOT:   cir.

// A break out of a run_scoped body: the flag leaves the region as a result.
// SBRK-LABEL: func.func @scoped_break(
// SBRK:       scf.while
// SBRK:         %[[R:.*]]:2 = "tpu.region"()
// SBRK:           memref.alloca
// SBRK:           tpu.yield %{{.*}}, %{{.*}} : vector<8x128xf32>, i1
// SBRK:         scf.if %[[R]]#1
// SBRK-NOT:   cir.

// A return out of a run_scoped body.
// SRET-LABEL: func.func @scoped_return(
// SRET:       %[[R:.*]]:2 = "tpu.region"()
// SRET:         tpu.yield %{{.*}}, %{{.*}} : i1, vector<8x128xf32>
// SRET:       %[[N:.*]] = arith.xori %[[R]]#0
// SRET-NEXT:  scf.if %[[N]]
// SRET-NEXT:    vector_store {{.*}}, %[[R]]#1
// SRET-NOT:   cir.

// Coming back in at `again` skips the tanh calls before it.
// BIF-LABEL: func.func @goto_back_into_if(
// BIF:         scf.while (%[[ENTER:[^ ]*]] = %false,
// BIF:         scf.if %[[ENTER]] -> (vector<8x128xf32>) {
// BIF-NEXT:      scf.yield
// BIF-NEXT:    } else {
// BIF-NEXT:      math.tanh
// BIF-NEXT:      math.tanh
// BIF-NOT:     cir.

// CROSS-LABEL: func.func @goto_cross(
// CROSS:         scf.while
// CROSS-NOT:     cir.

// With i1-as-i32 (tuda-cc --i1-as-i32, for libtpu < 0.0.54) the i1 values
// carried by scf.while and yielded by scf.if become i32: extui going in,
// trunci coming out (widenWhileI1 and widenIfI1 in MosaicCanonicalizeAndVerify).

// LOOPW-LABEL: func.func @goto_into_loop(
// LOOPW:       %[[W:.*]]:4 = scf.while
// LOOPW:         arith.cmpi slt
// LOOPW-NEXT:    arith.ori
// LOOPW-NEXT:    scf.condition
// LOOPW:         %[[IN:.*]]:3 = scf.while
// LOOPW:         } do {
// LOOPW:         %[[INF:.*]] = arith.trunci %[[IN]]#0 : i32 to i1
// LOOPW:         scf.if %[[INF]]
// LOOPW-NEXT:      scf.yield
// LOOPW-NEXT:    } else {
// LOOPW-NEXT:      arith.mulf
// LOOPW:       vector_store {{.*}}, %[[W]]#1
// LOOPW-NOT:   cir.

// RETW-LABEL: func.func @two_returns(
// RETW:       vector_store
// RETW:       %[[RW:.*]] = scf.if {{.*}} -> (i32)
// RETW:         arith.select
// RETW:       %[[R:.*]] = arith.trunci %[[RW]] : i32 to i1
// RETW-NEXT:  %[[N:.*]] = arith.xori %[[R]]
// RETW-NEXT:  scf.if %[[N]]
// RETW-NEXT:    arith.addf
// RETW-NEXT:    vector_store
// RETW-NOT:   cir.

// BIFW-LABEL: func.func @goto_back_into_if(
// BIFW:         scf.while (%[[ENTERW:[^ ]*]] = %c0_i32,
// BIFW-NEXT:      %[[ENTER:.*]] = arith.trunci %[[ENTERW]] : i32 to i1
// BIFW:         scf.if %[[ENTER]] -> (vector<8x128xf32>) {
// BIFW-NEXT:      scf.yield
// BIFW-NEXT:    } else {
// BIFW-NEXT:      math.tanh
// BIFW-NEXT:      math.tanh
// BIFW-NOT:     cir.
