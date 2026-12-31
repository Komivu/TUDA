// --tuda-mosaic-async-dma: what it does to a plain loop, and kernels that it
// got wrong.
// REQUIRES: mosaic
// RUN: %tpu_opt %s --tuda-mosaic-async-dma %tpu_opt_flags | FileCheck %s

!tile = memref<32x128xf32, #tpu.memory_space<vmem>>
!src = memref<32x128xf32, #tpu.memory_space<any>>
!dma = memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
#any = #tpu.memory_space<any>
#vmem = #tpu.memory_space<vmem>
#sem = #tpu.memory_space<semaphore_mem>

module @m {
  // Read, compute, write: 7 reads ahead, 7 writes behind.
  // CHECK-LABEL: func.func @pipeline(
  // CHECK-COUNT-2: memref.alloca() : memref<8x8x128xf32
  // CHECK-COUNT-2: tpu.sem_alloc : memref<8x!tpu.dma_semaphore
  // CHECK-COUNT-7: tpu.enqueue_dma
  // CHECK:         scf.for
  // CHECK:           scf.if
  // CHECK:             tpu.enqueue_dma
  // CHECK:           tpu.wait_dma
  // CHECK:           vector.load
  // CHECK:           tpu.vector_store
  // CHECK:           tpu.enqueue_dma
  // CHECK:           scf.if
  // CHECK:             tpu.wait_dma
  // CHECK-COUNT-7: tpu.wait_dma
  // CHECK-NOT:     tpu.wait_dma
  // CHECK:         return
  func.func @pipeline(%x: memref<128x128xf32, #any>, %o: memref<128x128xf32, #any>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c16 = arith.constant 16 : i32
    "tpu.region"() ({
      %b = memref.alloca() : memref<8x128xf32, #vmem>
      %c = memref.alloca() : memref<8x128xf32, #vmem>
      scf.for %i = %c0 to %c16 step %c1 : i32 {
        %r = arith.muli %i, %c8 : i32
        %h = tpu.memref_slice %x[%r, %c0] : memref<128x128xf32, #any> -> memref<8x128xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%h : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%h : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
        %v = vector.load %b[%z, %z] : memref<8x128xf32, #vmem>, vector<8x128xf32>
        %w = arith.addf %v, %v : vector<8x128xf32>
        tpu.vector_store %c[%z, %z], %w <strides = []> : memref<8x128xf32, #vmem>, vector<8x128xf32>,
        %g = tpu.memref_slice %o[%r, %c0] : memref<128x128xf32, #any> -> memref<8x128xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
      }
      tpu.yield
    }) : () -> ()
    return
  }

  // The first copy stays as it is, the last one is split. A copy does not
  // move above the semaphore that it keeps.
  // CHECK-LABEL: func.func @semaphore_after_buffer(
  // CHECK:       memref.alloca
  // CHECK:       %[[S:.*]] = tpu.sem_alloc
  // CHECK:       tpu.enqueue_dma source(%arg0 {{.*}} target_semaphore(%[[S]]
  // CHECK:       tpu.wait_dma source(%arg0 {{.*}} target_semaphore(%[[S]]
  func.func @semaphore_after_buffer(%x: memref<8x128xf32, #any>, %o: memref<8x128xf32, #any>, %p: memref<8x128xf32, #any>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %z = arith.constant 0 : index
    "tpu.region"() ({
      %b = memref.alloca() : memref<8x128xf32, #vmem>
      %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
      %c = memref.alloca() : memref<8x128xf32, #vmem>
      %d = memref.alloca() : memref<8x128xf32, #vmem>
      tpu.enqueue_dma source(%x : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
      tpu.wait_dma source(%x : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
      %v = vector.load %b[%z, %z] : memref<8x128xf32, #vmem>, vector<8x128xf32>
      %w = arith.addf %v, %v : vector<8x128xf32>
      tpu.vector_store %c[%z, %z], %w <strides = []> : memref<8x128xf32, #vmem>, vector<8x128xf32>,
      tpu.enqueue_dma source(%c : memref<8x128xf32, #vmem>) target(%o : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
      tpu.wait_dma source(%c : memref<8x128xf32, #vmem>) target(%o : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
      %u = arith.mulf %v, %v : vector<8x128xf32>
      tpu.vector_store %d[%z, %z], %u <strides = []> : memref<8x128xf32, #vmem>, vector<8x128xf32>,
      tpu.enqueue_dma source(%d : memref<8x128xf32, #vmem>) target(%p : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
      tpu.wait_dma source(%d : memref<8x128xf32, #vmem>) target(%p : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
      tpu.yield
    }) : () -> ()
    return
  }

  // A view of a semaphore that lives in the tpu.region of a copy goes away
  // with it.
  // CHECK-LABEL: func.func @semaphore_of_copy(
  // CHECK-NOT:   memref<2x!tpu.dma_semaphore
  // CHECK:       tpu.enqueue_dma source(%arg0
  // CHECK:       tpu.enqueue_dma source(%arg1
  // CHECK:       tpu.wait_dma source(%arg0
  // CHECK:       tpu.wait_dma source(%arg1
  func.func @semaphore_of_copy(%x: memref<8x128xf32, #any>, %y: memref<8x128xf32, #any>, %b: memref<8x128xf32, #vmem>, %c: memref<8x128xf32, #vmem>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 2 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c1 = arith.constant 1 : i32
    "tpu.region"() ({
      %s = tpu.sem_alloc : memref<2x!tpu.dma_semaphore, #sem>
      %t = tpu.memref_slice %s[%c1] : memref<2x!tpu.dma_semaphore, #sem> -> memref<1x!tpu.dma_semaphore, #sem>
      %u = tpu.memref_squeeze %t : memref<1x!tpu.dma_semaphore, #sem> -> memref<!tpu.dma_semaphore, #sem>
      tpu.enqueue_dma source(%x : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%u : memref<!tpu.dma_semaphore, #sem>)
      tpu.wait_dma source(%x : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%u : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
      tpu.yield
    }) : () -> ()
    "tpu.region"() ({
      %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
      tpu.enqueue_dma source(%y : memref<8x128xf32, #any>) target(%c : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
      tpu.wait_dma source(%y : memref<8x128xf32, #any>) target(%c : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
      tpu.yield
    }) : () -> ()
    return
  }

  // The row of the inner copy is computed inside of it. The outer loop, whose
  // copy writes the same array, still compares with it once that copy is gone.
  // CHECK-LABEL: func.func @address_in_copy(
  // CHECK:       memref.alloca() : memref<4x8x128xf32
  // CHECK:       scf.for
  // CHECK:       tpu.enqueue_dma source({{.*}}vmem>>) target({{.*}}any>>)
  // CHECK-NEXT:  tpu.wait_dma
  func.func @address_in_copy(%o: memref<128x128xf32, #any>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %c8 = arith.constant 8 : i32
    "tpu.region"() ({
      %b = memref.alloca() : memref<8x128xf32, #vmem>
      %c = memref.alloca() : memref<8x128xf32, #vmem>
      scf.for %j = %c0 to %c4 step %c1 : i32 {
        %k = arith.constant dense<0.0> : vector<8x128xf32>
        tpu.vector_store %c[%z, %z], %k <strides = []> : memref<8x128xf32, #vmem>, vector<8x128xf32>,
        scf.for %i = %c0 to %c4 step %c1 : i32 {
          "tpu.region"() ({
            %q = arith.xori %i, %c3 : i32
            %r = arith.muli %q, %c8 : i32
            %h = tpu.memref_slice %o[%r, %c0] : memref<128x128xf32, #any> -> memref<8x128xf32, #any>
            %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
            tpu.enqueue_dma source(%h : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
            tpu.wait_dma source(%h : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
            tpu.yield
          }) : () -> ()
          %v = vector.load %b[%z, %z] : memref<8x128xf32, #vmem>, vector<8x128xf32>
          %a = vector.load %c[%z, %z] : memref<8x128xf32, #vmem>, vector<8x128xf32>
          %w = arith.addf %v, %a : vector<8x128xf32>
          tpu.vector_store %c[%z, %z], %w <strides = []> : memref<8x128xf32, #vmem>, vector<8x128xf32>,
        }
        %r = arith.muli %j, %c8 : i32
        %g = tpu.memref_slice %o[%r, %c0] : memref<128x128xf32, #any> -> memref<8x128xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
      }
      tpu.yield
    }) : () -> ()
    return
  }

  // 2^40 paths from the row back to %i. Too much to compute twice, so the read
  // stays; the write is pipelined.
  // CHECK-LABEL: func.func @hashed_address(
  // CHECK:       memref.alloca() : memref<8x128xf32
  // CHECK:       memref.alloca() : memref<8x8x128xf32
  // CHECK-NOT:   memref.alloca()
  // CHECK:       return
  func.func @hashed_address(%x: memref<128x128xf32, #any>, %o: memref<128x128xf32, #any>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    %c15 = arith.constant 15 : i32
    %c16 = arith.constant 16 : i32
    "tpu.region"() ({
      %b = memref.alloca() : memref<8x128xf32, #vmem>
      %c = memref.alloca() : memref<8x128xf32, #vmem>
      scf.for %i = %c0 to %c16 step %c1 : i32 {
        %h0 = arith.addi %i, %c1 : i32
        %s0 = arith.shli %h0, %c1 : i32
        %h1 = arith.addi %h0, %s0 : i32
        %s1 = arith.shli %h1, %c1 : i32
        %h2 = arith.addi %h1, %s1 : i32
        %s2 = arith.shli %h2, %c1 : i32
        %h3 = arith.addi %h2, %s2 : i32
        %s3 = arith.shli %h3, %c1 : i32
        %h4 = arith.addi %h3, %s3 : i32
        %s4 = arith.shli %h4, %c1 : i32
        %h5 = arith.addi %h4, %s4 : i32
        %s5 = arith.shli %h5, %c1 : i32
        %h6 = arith.addi %h5, %s5 : i32
        %s6 = arith.shli %h6, %c1 : i32
        %h7 = arith.addi %h6, %s6 : i32
        %s7 = arith.shli %h7, %c1 : i32
        %h8 = arith.addi %h7, %s7 : i32
        %s8 = arith.shli %h8, %c1 : i32
        %h9 = arith.addi %h8, %s8 : i32
        %s9 = arith.shli %h9, %c1 : i32
        %h10 = arith.addi %h9, %s9 : i32
        %s10 = arith.shli %h10, %c1 : i32
        %h11 = arith.addi %h10, %s10 : i32
        %s11 = arith.shli %h11, %c1 : i32
        %h12 = arith.addi %h11, %s11 : i32
        %s12 = arith.shli %h12, %c1 : i32
        %h13 = arith.addi %h12, %s12 : i32
        %s13 = arith.shli %h13, %c1 : i32
        %h14 = arith.addi %h13, %s13 : i32
        %s14 = arith.shli %h14, %c1 : i32
        %h15 = arith.addi %h14, %s14 : i32
        %s15 = arith.shli %h15, %c1 : i32
        %h16 = arith.addi %h15, %s15 : i32
        %s16 = arith.shli %h16, %c1 : i32
        %h17 = arith.addi %h16, %s16 : i32
        %s17 = arith.shli %h17, %c1 : i32
        %h18 = arith.addi %h17, %s17 : i32
        %s18 = arith.shli %h18, %c1 : i32
        %h19 = arith.addi %h18, %s18 : i32
        %s19 = arith.shli %h19, %c1 : i32
        %h20 = arith.addi %h19, %s19 : i32
        %s20 = arith.shli %h20, %c1 : i32
        %h21 = arith.addi %h20, %s20 : i32
        %s21 = arith.shli %h21, %c1 : i32
        %h22 = arith.addi %h21, %s21 : i32
        %s22 = arith.shli %h22, %c1 : i32
        %h23 = arith.addi %h22, %s22 : i32
        %s23 = arith.shli %h23, %c1 : i32
        %h24 = arith.addi %h23, %s23 : i32
        %s24 = arith.shli %h24, %c1 : i32
        %h25 = arith.addi %h24, %s24 : i32
        %s25 = arith.shli %h25, %c1 : i32
        %h26 = arith.addi %h25, %s25 : i32
        %s26 = arith.shli %h26, %c1 : i32
        %h27 = arith.addi %h26, %s26 : i32
        %s27 = arith.shli %h27, %c1 : i32
        %h28 = arith.addi %h27, %s27 : i32
        %s28 = arith.shli %h28, %c1 : i32
        %h29 = arith.addi %h28, %s28 : i32
        %s29 = arith.shli %h29, %c1 : i32
        %h30 = arith.addi %h29, %s29 : i32
        %s30 = arith.shli %h30, %c1 : i32
        %h31 = arith.addi %h30, %s30 : i32
        %s31 = arith.shli %h31, %c1 : i32
        %h32 = arith.addi %h31, %s31 : i32
        %s32 = arith.shli %h32, %c1 : i32
        %h33 = arith.addi %h32, %s32 : i32
        %s33 = arith.shli %h33, %c1 : i32
        %h34 = arith.addi %h33, %s33 : i32
        %s34 = arith.shli %h34, %c1 : i32
        %h35 = arith.addi %h34, %s34 : i32
        %s35 = arith.shli %h35, %c1 : i32
        %h36 = arith.addi %h35, %s35 : i32
        %s36 = arith.shli %h36, %c1 : i32
        %h37 = arith.addi %h36, %s36 : i32
        %s37 = arith.shli %h37, %c1 : i32
        %h38 = arith.addi %h37, %s37 : i32
        %s38 = arith.shli %h38, %c1 : i32
        %h39 = arith.addi %h38, %s38 : i32
        %s39 = arith.shli %h39, %c1 : i32
        %h40 = arith.addi %h39, %s39 : i32
        %m = arith.andi %h40, %c15 : i32
        %r = arith.muli %m, %c8 : i32
        %h = tpu.memref_slice %x[%r, %c0] : memref<128x128xf32, #any> -> memref<8x128xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%h : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%h : memref<8x128xf32, #any>) target(%b : memref<8x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
        %v = vector.load %b[%z, %z] : memref<8x128xf32, #vmem>, vector<8x128xf32>
        %w = arith.addf %v, %v : vector<8x128xf32>
        tpu.vector_store %c[%z, %z], %w <strides = []> : memref<8x128xf32, #vmem>, vector<8x128xf32>,
        %q = arith.muli %i, %c8 : i32
        %g = tpu.memref_slice %o[%q, %c0] : memref<128x128xf32, #any> -> memref<8x128xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
      }
      tpu.yield
    }) : () -> ()
    return
  }

  // Row %i * 8 of one of two views, 8 rows apart: iterations 0 and 1 write the
  // same rows.
  // CHECK-LABEL: func.func @view_of_either(
  // CHECK:       memref.alloca() : memref<8x128xf32
  // CHECK-NOT:   memref.alloca()
  // CHECK:       return
  func.func @view_of_either(%o: memref<128x128xf32, #any>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c8 = arith.constant 8 : i32
    "tpu.region"() ({
      %c = memref.alloca() : memref<8x128xf32, #vmem>
      scf.for %i = %c0 to %c8 step %c1 : i32 {
        %a = tpu.memref_slice %o[%c0, %c0] : memref<128x128xf32, #any> -> memref<64x128xf32, #any>
        %b = tpu.memref_slice %o[%c8, %c0] : memref<128x128xf32, #any> -> memref<64x128xf32, #any>
        %bit = arith.andi %i, %c1 : i32
        %odd = arith.cmpi eq, %bit, %c1 : i32
        %h = arith.select %odd, %a, %b : memref<64x128xf32, #any>
        %f = arith.sitofp %i : i32 to f32
        %v = vector.broadcast %f : f32 to vector<8x128xf32>
        tpu.vector_store %c[%z, %z], %v <strides = []> : memref<8x128xf32, #vmem>, vector<8x128xf32>,
        %r = arith.muli %i, %c8 : i32
        %g = tpu.memref_slice %h[%r, %c0] : memref<64x128xf32, #any> -> memref<8x128xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%c : memref<8x128xf32, #vmem>) target(%g : memref<8x128xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
      }
      tpu.yield
    }) : () -> ()
    return
  }

  // A wait between the two loads would keep 512 KB of %v on the stack.
  // CHECK-LABEL: func.func @wait_between_loads(
  // CHECK-COUNT-2: tpu.enqueue_dma
  // CHECK-COUNT-2: tpu.wait_dma
  // CHECK:         vector.load
  // CHECK-NEXT:    vector.load
  func.func @wait_between_loads(%x: memref<1024x128xf32, #any>, %y: memref<1024x128xf32, #any>, %b: memref<1024x128xf32, #vmem>, %c: memref<1024x128xf32, #vmem>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 2 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %z = arith.constant 0 : index
    "tpu.region"() ({
      %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
      tpu.enqueue_dma source(%x : memref<1024x128xf32, #any>) target(%b : memref<1024x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
      tpu.wait_dma source(%x : memref<1024x128xf32, #any>) target(%b : memref<1024x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
      tpu.yield
    }) : () -> ()
    "tpu.region"() ({
      %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
      tpu.enqueue_dma source(%y : memref<1024x128xf32, #any>) target(%c : memref<1024x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
      tpu.wait_dma source(%y : memref<1024x128xf32, #any>) target(%c : memref<1024x128xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
      tpu.yield
    }) : () -> ()
    %v = vector.load %b[%z, %z] : memref<1024x128xf32, #vmem>, vector<1024x128xf32>
    %w = vector.load %c[%z, %z] : memref<1024x128xf32, #vmem>, vector<1024x128xf32>
    %u = arith.addf %v, %w : vector<1024x128xf32>
    tpu.vector_store %b[%z, %z], %u <strides = []> : memref<1024x128xf32, #vmem>, vector<1024x128xf32>,
    return
  }

  // 2 MB blocks: a second slot for both fits in 12 MB, but not next to the 8 MB
  // of tiles that are live across the transpose. Only the read gets one.
  // CHECK-LABEL: func.func @stack(
  // CHECK:       memref.alloca() : memref<1024x512xf32
  // CHECK:       memref.alloca() : memref<2x1024x512xf32
  // CHECK-NOT:   memref.alloca()
  // CHECK:       return
  func.func @stack(%x: memref<4096x512xf32, #any>, %y: memref<4096x512xf32, #any>, %o: memref<4096x512xf32, #any>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %z = arith.constant 0 : index
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %c1024 = arith.constant 1024 : i32
    "tpu.region"() ({
      %b = memref.alloca() : memref<1024x512xf32, #vmem>
      %c = memref.alloca() : memref<1024x512xf32, #vmem>
      scf.for %i = %c0 to %c4 step %c1 : i32 {
        %r = arith.muli %i, %c1024 : i32
        %h = tpu.memref_slice %x[%r, %c0] : memref<4096x512xf32, #any> -> memref<1024x512xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%h : memref<1024x512xf32, #any>) target(%b : memref<1024x512xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%h : memref<1024x512xf32, #any>) target(%b : memref<1024x512xf32, #vmem>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
        %v = vector.load %b[%z, %z] : memref<1024x512xf32, #vmem>, vector<1024x512xf32>
        %v2 = arith.mulf %v, %v : vector<1024x512xf32>
        %v3 = arith.mulf %v2, %v : vector<1024x512xf32>
        %v4 = arith.mulf %v3, %v : vector<1024x512xf32>
        %t = vector.transpose %v4, [1, 0] : vector<1024x512xf32> to vector<512x1024xf32>
        %u = vector.transpose %t, [1, 0] : vector<512x1024xf32> to vector<1024x512xf32>
        %a = arith.addf %u, %v : vector<1024x512xf32>
        %a2 = arith.addf %a, %v2 : vector<1024x512xf32>
        %a3 = arith.addf %a2, %v3 : vector<1024x512xf32>
        %a4 = arith.addf %a3, %v4 : vector<1024x512xf32>
        tpu.vector_store %c[%z, %z], %a4 <strides = []> : memref<1024x512xf32, #vmem>, vector<1024x512xf32>,
        %g = tpu.memref_slice %o[%r, %c0] : memref<4096x512xf32, #any> -> memref<1024x512xf32, #any>
        "tpu.region"() ({
          %s = tpu.sem_alloc : memref<!tpu.dma_semaphore, #sem>
          tpu.enqueue_dma source(%c : memref<1024x512xf32, #vmem>) target(%g : memref<1024x512xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>)
          tpu.wait_dma source(%c : memref<1024x512xf32, #vmem>) target(%g : memref<1024x512xf32, #any>) target_semaphore(%s : memref<!tpu.dma_semaphore, #sem>) <wait_target = true>
          tpu.yield
        }) : () -> ()
      }
      tpu.yield
    }) : () -> ()
    return
  }

  // No new barrier between a small load and its forwarded copy (DMA seed
  // 230204). A wait here prevents libtpu folding max(x,x) to x.
  // CHECK-LABEL: func.func @forwarded(
  // CHECK:         tpu.wait_dma
  // CHECK:         vector.load
  // CHECK-NOT:     tpu.wait_dma
  // CHECK:         arith.maximumf
  func.func @forwarded(%x: !src, %a: !tile, %b: !tile) attributes {scalar_prefetch = 0 : i64, scratch_operands = 2 : i64} {
    %z = arith.constant 0 : index
    %s = tpu.sem_alloc : !dma
    tpu.enqueue_dma source(%x : !src) target(%b : !tile) target_semaphore(%s : !dma)
    tpu.wait_dma source(%x : !src) target(%b : !tile) target_semaphore(%s : !dma) <wait_target = true>
    %v = vector.load %a[%z, %z] : !tile, vector<32x128xf32>
    vector.store %v, %b[%z, %z] : !tile, vector<32x128xf32>
    %w = vector.load %b[%z, %z] : !tile, vector<32x128xf32>
    %m = arith.maximumf %v, %w : vector<32x128xf32>
    vector.store %m, %a[%z, %z] : !tile, vector<32x128xf32>
    return
  }

  // 15 MiB of scratch: do not erase the scheduling boundary between two
  // chains of vector operations. The following pass can widen the latter.
  // CHECK-LABEL: func.func @tight(
  // CHECK:         vector.store
  // CHECK:         tpu.enqueue_dma
  // CHECK-NEXT:    tpu.wait_dma
  // CHECK:         vector.load
  func.func @tight(%x: !src, %a: !tile, %b: !tile, %big: memref<3840x1024xf32, #vmem>) attributes {scalar_prefetch = 0 : i64, scratch_operands = 3 : i64} {
    %z = arith.constant 0 : index
    %v = vector.load %a[%z, %z] : !tile, vector<32x128xf32>
    %d = arith.addf %v, %v : vector<32x128xf32>
    vector.store %d, %a[%z, %z] : !tile, vector<32x128xf32>
    %s = tpu.sem_alloc : !dma
    tpu.enqueue_dma source(%x : !src) target(%b : !tile) target_semaphore(%s : !dma)
    tpu.wait_dma source(%x : !src) target(%b : !tile) target_semaphore(%s : !dma) <wait_target = true>
    %w = vector.load %a[%z, %z] : !tile, vector<32x128xf32>
    vector.store %w, %big[%z, %z] : memref<3840x1024xf32, #vmem>, vector<32x128xf32>
    return
  }
}
