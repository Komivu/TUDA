// DMA refs and semaphores, scalar prefetch and SMEM, against the Pallas lowering (jax e3ce09b,
// pallas/mosaic/lowering.py and primitives.py): AnyRef/HbmRef operands are
// memory_space<any>/<hbm> with an empty window ({}) and no transform; DMA
// semaphores are memref<!tpu.dma_semaphore, semaphore_mem> (scratch or
// tpu.sem_alloc in a run_scoped region); slice -> tpu.memref_slice with i32
// offsets; dma_start/dma_wait -> tpu.enqueue_dma / tpu.wait_dma
// (wait_target = true); sync_copy -> tpu.region { sem_alloc, enqueue, wait }.
// The full bodies are compared with Pallas in test/difftest (dma_*).
// REQUIRES: clangir, mosaic
// RUN: %cir_compile %inputs/dma.cpp -o %t.cir
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=hbm_copy %tpu_opt_flags | FileCheck %s --check-prefix=HBM
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=scoped_sem %tpu_opt_flags | FileCheck %s --check-prefix=SCOPED
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=sync_window %tpu_opt_flags | FileCheck %s --check-prefix=SYNC
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=remote_split %tpu_opt_flags | FileCheck %s --check-prefix=SPLIT
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=remote_both %tpu_opt_flags | FileCheck %s --check-prefix=BOTH
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=remote_scoped %tpu_opt_flags | FileCheck %s --check-prefix=RSCOPED
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=zip_add %tpu_opt_flags | FileCheck %s --check-prefix=ZIP
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=any_in_index_map %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=IMAP
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=prefetch_f32 %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=PF32
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=prefetch_vmem %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=PVMEM
// RUN: %tpu_opt %t.cir --tuda-to-mosaic=kernel=prefetch_const %tpu_opt_flags | FileCheck %s --check-prefix=PCONST
// RUN: not %tpu_opt %t.cir --tuda-to-mosaic=kernel=bad_synchronous %tpu_opt_flags 2>&1 | FileCheck %s --check-prefix=BADSYNC

// HBM-LABEL: func.func @hbm_copy(%arg0: i32, %arg1: memref<16x128xf32, #tpu.memory_space<hbm>>, %arg2: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>)
// HBM-SAME: scratch_operands = 1 : i64
// HBM-SAME: window_params = [{}, {transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}]
// HBM: %[[OFF:.*]] = arith.muli %arg0
// HBM: %[[SRC:.*]] = tpu.memref_slice %arg1[%[[OFF]], %{{.*}}] : memref<16x128xf32, #tpu.memory_space<hbm>> -> memref<8x128xf32, #tpu.memory_space<hbm>>
// HBM: tpu.enqueue_dma source(%[[SRC]] : {{.*}}) target(%arg2 : {{.*}}) target_semaphore(%arg3 : {{.*}})
// HBM: tpu.wait_dma source(%[[SRC]] : {{.*}}) target(%arg2 : {{.*}}) target_semaphore(%arg3 : {{.*}}) <wait_target = true>
// HBM-NOT: func.func @transform_0
// HBM: func.func @transform_1

// SCOPED-LABEL: func.func @scoped_sem
// SCOPED-SAME: window_params = [{}, {}]
// SCOPED: "tpu.region"() ({
// SCOPED-NEXT: %[[S:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
// SCOPED-NEXT: tpu.enqueue_dma {{.*}} target_semaphore(%[[S]]
// SCOPED-NEXT: tpu.wait_dma {{.*}} target_semaphore(%[[S]]
// SCOPED-NEXT: tpu.yield
// SCOPED-NOT: func.func @transform

// SYNC-LABEL: func.func @sync_window
// SYNC-SAME: window_params = [{}, {pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}]
// SYNC: "tpu.region"
// SYNC: tpu.sem_alloc

// SPLIT-LABEL: func.func @remote_split
// SPLIT: tpu.enqueue_dma source(%arg0 : {{.*}}) target(%arg1 : {{.*}}) source_semaphore(%arg3 : {{.*}}) target_semaphore(%arg4 : {{.*}}) device_id(%[[PEER:[A-Za-z0-9_]+]])
// SPLIT-NEXT: tpu.wait_dma source(%arg0 : {{.*}}) target(%arg1 : {{.*}}) source_semaphore(%arg3 : {{.*}}) target_semaphore(%arg4 : {{.*}}) device_id(%[[PEER]]) <wait_target = false>
// SPLIT-NOT: tpu.wait_dma
// SPLIT: tpu.vector_store %arg2
// SPLIT-NOT: tpu.wait_dma
// SPLIT: tpu.wait_dma source(%arg0 : {{.*}}) target(%arg1 : memref<8x128xf32, #tpu.memory_space<vmem>>) target_semaphore(%arg4 : {{.*}}) device_id(%[[PEER]]) <wait_target = true>
// SPLIT-NOT: tpu.wait_dma
// SPLIT: return

// BOTH-LABEL: func.func @remote_both
// BOTH: tpu.enqueue_dma
// BOTH-NEXT: tpu.wait_dma {{.*}}source_semaphore(%arg2 : {{.*}}) target_semaphore(%arg3 : {{.*}}) device_id({{.*}}) <wait_target = false>
// BOTH-NEXT: tpu.wait_dma {{.*}}target_semaphore(%arg3 : {{.*}}) device_id({{.*}}) <wait_target = true>
// BOTH-NOT: tpu.wait_dma
// BOTH: return

// RSCOPED-LABEL: func.func @remote_scoped
// RSCOPED: "tpu.region"
// RSCOPED-COUNT-2: tpu.sem_alloc
// RSCOPED: tpu.enqueue_dma source(%arg0 : {{.*}}) target(%arg1 :
// RSCOPED-NEXT: tpu.wait_dma {{.*}}<wait_target = false>
// RSCOPED-NEXT: tpu.wait_dma {{.*}}<wait_target = true>
// RSCOPED-NEXT: tpu.yield

// Unequal input rings: two initial copies from x and one from y; the loop
// prefetches both, waits for both, adds, then streams the output.
// ZIP-LABEL: func.func @zip_add
// ZIP: "tpu.region"
// ZIP-COUNT-3: tpu.enqueue_dma
// ZIP-NOT: tpu.enqueue_dma
// ZIP: scf.for
// ZIP-COUNT-2: tpu.enqueue_dma
// ZIP-COUNT-2: tpu.wait_dma
// ZIP-COUNT-2: vector.load
// ZIP: arith.addf
// ZIP: tpu.vector_store
// ZIP: tpu.enqueue_dma
// ZIP-COUNT-2: tpu.wait_dma
// ZIP: tpu.yield

// IMAP: error: index_map has 2 entries but the kernel has 1 windowed block operands (AnyRef/HbmRef operands take no entry)
// BADSYNC: error: synchronous=1 is out of range: the kernel has 1 windowed block operands
// PF32: error: index_map atom 'p0[i]' needs a 1-D int32 scalar-prefetch operand, not 'memref<4xf32, #tpu.memory_space<smem>>'
// PVMEM: error: scalar-prefetch operands (prefetch=1) must be tuda::SmemRef

// PCONST-LABEL: func.func @prefetch_const(%arg0: i32, %arg1: memref<4xi32, #tpu.memory_space<smem>>, %arg2: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<2xi32, #tpu.memory_space<smem>>)
// PCONST-SAME: scalar_prefetch = 1 : i64, scratch_operands = 1 : i64
// PCONST: %[[V:.*]] = memref.load %arg1[%c3] : memref<4xi32, #tpu.memory_space<smem>>
// PCONST: memref.store %[[V]], %arg4[%c1] : memref<2xi32, #tpu.memory_space<smem>>
// PCONST: func.func @transform_0(%arg0: i32, %arg1: memref<4xi32, #tpu.memory_space<smem>>) -> (i32, i32)
// PCONST: %[[B:.*]] = memref.load %arg1[%c2] : memref<4xi32, #tpu.memory_space<smem>>
// PCONST: return %[[B]], %arg0 : i32, i32
// PCONST: func.func @transform_1(%arg0: i32, %arg1: memref<4xi32, #tpu.memory_space<smem>>) -> (i32, i32)
