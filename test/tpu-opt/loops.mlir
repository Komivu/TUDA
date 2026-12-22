// Loops other than counted for, from Inputs/loops.cpp. Pallas has
// lax.while_loop (scf.while, condition in the "before" region) and
// lax.fori_loop (scf.for); TUDA maps while / do-while / non-counted for onto
// scf.while and lowers break / continue to flags (see ExtractTpuKernels.cpp).
// while_acc, while_break and for_continue are compared with Pallas in
// test/difftest.
// REQUIRES: clangir
// RUN: %cir_compile %inputs/loops.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=do_while %tpu_opt_flags | FileCheck %s --check-prefix=DO
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=iv_written %tpu_opt_flags | FileCheck %s --check-prefix=IV
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=for_break %tpu_opt_flags | FileCheck %s --check-prefix=BREAK
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=nested %tpu_opt_flags | FileCheck %s --check-prefix=NESTED
// RUN: %tpu_opt %t.cir "--tuda-to-mosaic=kernel=for_break i1-as-i32=true" %tpu_opt_flags | FileCheck %s --check-prefix=BREAKW
// RUN: %tpu_opt %t.cir "--tuda-to-mosaic=kernel=nested i1-as-i32=true" %tpu_opt_flags | FileCheck %s --check-prefix=NESTEDW

// do-while: the body and the test both sit in the "before" region.
// DO-LABEL: func.func @do_while(
// DO:       %[[X:.*]] = vector.load
// DO:       %[[R:.*]]:2 = scf.while (%[[A:.*]] = %[[X]], %[[K:.*]] = %c0_i32) : (vector<8x128xf32>, i32) -> (vector<8x128xf32>, i32) {
// DO-NEXT:    %[[A2:.*]] = arith.addf %[[A]], %[[A]]
// DO-NEXT:    %[[K2:.*]] = arith.addi %[[K]], %c1_i32
// DO-NEXT:    %[[C:.*]] = arith.cmpi slt, %[[K2]], %arg0
// DO-NEXT:    scf.condition(%[[C]]) %[[A2]], %[[K2]]
// DO-NEXT:  } do {
// DO-NEXT:  ^bb0(%[[B0:.*]]: vector<8x128xf32>, %[[B1:.*]]: i32):
// DO-NEXT:    scf.yield %[[B0]], %[[B1]]
// DO:       tpu.vector_store %arg2[%c0, %c0], %[[R]]#0

// The loop variable is written in the body: scf.while carrying it.
// IV-LABEL: func.func @iv_written(
// IV:       scf.while ({{.*}}) : (vector<8x128xf32>, i32) -> (vector<8x128xf32>, i32) {
// IV:         arith.cmpi slt, %{{.*}}, %c8_i32
// IV:       } do {
// IV:         arith.addf
// IV-NEXT:    arith.addi %{{.*}}, %c2_i32
// IV-NOT:   scf.for

// break in a for loop: the "broke" flag is carried, checked by the
// condition, and the step does not run after the break.
// BREAK-LABEL: func.func @for_break(
// BREAK:       scf.while (%{{.*}} = %{{.*}}, %[[I:.*]] = %c0_i32, %[[B:.*]] = %false) : (vector<8x128xf32>, i32, i1)
// BREAK-NEXT:    %[[LT:.*]] = arith.cmpi slt, %[[I]], %c3_i32
// BREAK-NEXT:    %[[NB:.*]] = arith.xori %[[B]], %true
// BREAK-NEXT:    %[[C:.*]] = arith.andi %[[LT]], %[[NB]]
// BREAK-NEXT:    scf.condition(%[[C]])
// BREAK:       } do {
// BREAK:         %[[EQ:.*]] = arith.cmpi eq, %arg0, %[[I2:.*]] : i32
// BREAK-NEXT:    %[[B2:.*]] = arith.select %[[EQ]], %true, %{{.*}} : i1
// BREAK:         scf.if %{{.*}} -> (vector<8x128xf32>) {
// BREAK:         %[[STEP:.*]] = scf.if %[[B2]] -> (i32) {
// BREAK-NEXT:      scf.yield %[[I2]] : i32
// BREAK-NEXT:    } else {
// BREAK-NEXT:      arith.addi %[[I2]], %c1_i32
// BREAK:         scf.yield %{{.*}}, %[[STEP]], %[[B2]]
// while (true) { ...; if (++k == 4) break; }: the condition is only !broke.
// BREAK:       scf.while (%{{.*}} = %{{.*}}, %{{.*}} = %c0_i32, %[[B3:.*]] = %false)
// BREAK-NEXT:    %[[NB3:.*]] = arith.xori %[[B3]], %true
// BREAK-NEXT:    scf.condition(%[[NB3]])

// continue in the outer counted loop (it stays an scf.for, the rest of the
// body under scf.if), break in the inner while (its own flag, not carried
// by the outer loop).
// NESTED-LABEL: func.func @nested(
// NESTED:       scf.for %[[I:.*]] = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%{{.*}} = %{{.*}}) -> (vector<8x128xf32>)  : i32 {
// NESTED-NEXT:    %[[NC:.*]] = arith.cmpi ne, %[[I]], %c1_i32
// NESTED-NEXT:    scf.if %[[NC]] -> (vector<8x128xf32>) {
// NESTED-NEXT:      scf.while ({{.*}}) : (vector<8x128xf32>, i32, i1)
// NESTED:           arith.cmpi eq, %{{.*}}, %[[I]]
// NESTED:         arith.mulf

// With i1-as-i32 (tuda-cc --i1-as-i32, for libtpu < 0.0.54) the i1 values
// carried by scf.while and yielded by scf.if become i32: extui going in,
// trunci coming out (widenWhileI1 and widenIfI1 in MosaicCanonicalizeAndVerify).

// BREAKW-LABEL: func.func @for_break(
// BREAKW:       scf.while (%{{.*}} = %{{.*}}, %[[I:.*]] = %c0_i32, %[[BW:.*]] = %c0_i32{{.*}}) : (vector<8x128xf32>, i32, i32)
// BREAKW-NEXT:    %[[B:.*]] = arith.trunci %[[BW]] : i32 to i1
// BREAKW-NEXT:    %[[LT:.*]] = arith.cmpi slt, %[[I]], %c3_i32
// BREAKW-NEXT:    %[[NB:.*]] = arith.xori %[[B]], %true
// BREAKW-NEXT:    %[[C:.*]] = arith.andi %[[LT]], %[[NB]]
// BREAKW-NEXT:    scf.condition(%[[C]])
// BREAKW:       } do {
// BREAKW:         %[[EQ:.*]] = arith.cmpi eq, %arg0, %[[I2:.*]] : i32
// BREAKW-NEXT:    %[[B2:.*]] = arith.select %[[EQ]], %true, %{{.*}} : i1
// BREAKW:         scf.if %{{.*}} -> (vector<8x128xf32>) {
// BREAKW:         %[[STEP:.*]] = scf.if %[[B2]] -> (i32) {
// BREAKW-NEXT:      scf.yield %[[I2]] : i32
// BREAKW-NEXT:    } else {
// BREAKW-NEXT:      arith.addi %[[I2]], %c1_i32
// BREAKW:         %[[B2W:.*]] = arith.extui %[[B2]] : i1 to i32
// BREAKW-NEXT:    scf.yield %{{.*}}, %[[STEP]], %[[B2W]]
// BREAKW:       scf.while (%{{.*}} = %{{.*}}, %{{.*}} = %c0_i32, %[[B3W:.*]] = %c0_i32{{.*}})
// BREAKW-NEXT:    %[[B3:.*]] = arith.trunci %[[B3W]] : i32 to i1
// BREAKW-NEXT:    %[[NB3:.*]] = arith.xori %[[B3]], %true
// BREAKW-NEXT:    scf.condition(%[[NB3]])

// NESTEDW-LABEL: func.func @nested(
// NESTEDW:       scf.for %[[I:.*]] = %c0_i32 to %c4_i32 step %c1_i32 iter_args(%{{.*}} = %{{.*}}) -> (vector<8x128xf32>)  : i32 {
// NESTEDW-NEXT:    %[[NC:.*]] = arith.cmpi ne, %[[I]], %c1_i32
// NESTEDW-NEXT:    scf.if %[[NC]] -> (vector<8x128xf32>) {
// NESTEDW-NEXT:      scf.while ({{.*}}) : (vector<8x128xf32>, i32, i32)
// NESTEDW:           arith.cmpi eq, %{{.*}}, %[[I]]
// NESTEDW:         arith.mulf
