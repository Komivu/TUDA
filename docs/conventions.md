# TUDA internal conventions (frontend ⇄ tpu-opt ⇄ packer ⇄ runtime)

This file is the contract between the four components. Change it first, then the code.

Pinned upstreams (verified 2026-12-17):

| Upstream | Commit | Why |
| --- | --- | --- |
| llvm-project | `5bef2bfb8e0bc2799ea59359996bc50a31260b4b` | LLVM pin used by openxla/xla at the time; gives ClangIR (`-fclangir -emit-cir`) and MLIR in one tree |
| openxla/xla | `f762b64938710b36c6ce67538aeab68de4dbc1e8` | Mosaic TPU dialect now lives in `xla/mosaic/dialect/tpu` (moved out of jax); PJRT C API in `xla/pjrt/c` |
| jax | `e3ce09b32da764de1958f3e19bdfae80b67b3fcc` | `jax/_src/tpu_custom_call.py` and `jax/_src/pallas/mosaic/lowering.py` define the formats we mimic |

## 1. Frontend → CIR (what `clang -fclangir -emit-cir` must produce)

* Kernel entry: a free function marked `TUDA_KERNEL(...)`, which expands to
  `__attribute__((annotate("tpu_global", <string literals>...)))` plus `extern "C"`
  so the symbol is unmangled. In CIR this shows up as
  `cir.func @name(...) [#cir.annotation<"tpu_global", ["k=v", ...]>]`.
  Annotation args are `"key=value"` strings:
  * `grid=4x1` iteration bounds (`x`-separated, required, may be `1`). `grid=none`:
    no grid, one invocation, every operand the whole array. An extent `?` is known
    only at run time (Pallas grid from a traced value, e.g. megablox `gmm`): it
    lowers to `ShapedType::kDynamic` in `iteration_bounds`, the custom call takes
    one leading `s32[]` operand per `?`, `num_programs<D>()` on that dim is
    `tpu.iteration_bound {dim = D}`, and `tuda-cc` writes the extent as
    `tuda::runtime::kDynamicExtent`.
  * `semantics=parallel,arbitrary` one per grid dim (default all `arbitrary`).
    `core_parallel` and `subcore_parallel` are also recognized. These annotations
    are not a multi-chip launch API.
  * `core=tc` (only `tc` for now).
  * `scratch=N` (default 0): the last `N` parameters are scratch buffers, Pallas'
    `scratch_shapes` (see below).
  * `prefetch=N` (default 0): the first `N` parameters are scalar-prefetch
    `SmemRef`s, Pallas' `PrefetchScalarGridSpec(num_scalar_prefetch=N)`.
  * `synchronous=a,b` (default none): windowed operands (counted as in
    `index_map=`) that get `pipeline_mode = #tpu.pipeline_mode<synchronous>`.
    Pallas sets it on a VMEM block whose block shape equals the array shape and
    whose index map is all literal 0; TUDA cannot see the array shape, so the
    kernel says so.
  * `alias=I:O[,I:O]` (default none): custom-call operand `I` (scalar prefetch
    and inputs, in call order) and result `O` share one HBM buffer, Pallas'
    `input_output_aliases={I: O}`. The Mosaic kernel is the same with or
    without it; `tuda-cc` reads it from the CIR annotation and passes
    `--alias I:O` to `tuda-pack`, which writes `output_operand_aliases`.
* The same attributes as C++ types: `TUDA_GLOBAL(tuda::grid<2, 2>,
  tuda::semantics<tuda::parallel, tuda::parallel>, tuda::alias<0, 0>)` is the
  kernel `TUDA_KERNEL("grid=2x2", "semantics=parallel,parallel", "alias=0:0")`.
  The arguments are real templates (`tuda::grid<A, ...>` with `tuda::dyn` for
  `?`, `tuda::no_grid`, `tuda::semantics<tuda::parallel | tuda::arbitrary, ...>`,
  `tuda::alias<I, O>` (several, next to each other), `tuda::scratch<N>`,
  `tuda::prefetch<N>`, `tuda::synchronous<a, ...>`, `tuda::core_tc`); index maps
  stay on the parameter types. ClangIR copies only string and integer literals
  into an annotation, so the macro stringifies its arguments into one argument
  `"template:tuda::grid<2, 2>, ..."`; `tuda::detail::to_kernel_attrs`
  (`include/tuda/kernel_spelling.h`, constexpr, no other TUDA header) turns it
  back into the `key=value` strings. The kernel header calls it at compile time
  and then runs the `TUDA_KERNEL` checks; tpu-opt (`parseKernelAnnotation`) and
  `tuda-cc` (aliases) call it when they read the annotation, so both spellings
  give the same Mosaic, StableHLO and header (`tuda-cc.spelling.*` tests).
  Template arguments must be literals: `tuda::grid<N / 128>` compiles as C++,
  but its text means nothing to tpu-opt, so it is a compile error.
* Kernel parameters, in this order, mirroring Pallas/Mosaic:
  1. Grid indices are NOT parameters; they are read with
     `tuda::program_id<D>()` (intrinsic, see below). Grids have rank 1 to 4.
  2. Scalar-prefetch operands (`prefetch=N`): `SmemRef<int32_t, ...>`; no window,
     passed to every `transform_*` after the grid ids.
  3. Block operands, one per input then per output:
     * `tuda::VmemRef<T, D...>` / `tuda::SmemRef<T, D...>`: a pipelined window
       (Pallas `BlockSpec(block_shape, index_map)`, memory space VMEM/SMEM).
       `D...` is the *block* shape seen by the kernel. See
       [VMEM block shapes](#vmem-block-shapes) for alignment and exceptions.
     * `tuda::AnyRef<T, D...>` / `tuda::HbmRef<T, D...>`: the whole array, left
       where it is (Pallas `BlockSpec(memory_space=pl.ANY)` / `pltpu.HBM`). `D...`
       is the full array shape; no window, reached only by DMA.
  4. Each windowed operand's index map is written on its type,
     `tuda::Window<Ref, Index...>` with one index per block dim:
     `tuda::Window<tuda::VmemRef<float, 8, 128>, tuda::i, 0>` reads block (i, 0)
     at grid point (i, ...). An index is `tuda::i`/`j`/`k`/`l` (grid dims 0..3), a
     non-negative `int`, or `tuda::p<N>[a]` (see `pN[a]` below). tpu-opt decodes
     the CIR record name (`tuda::Window<tuda::VmemRef<float, 8, 128>,
     tuda::Axis::i, 0>`; `p<N>[a]` appears as `(tuda::detail::PrefetchAt)<int>`,
     layout in `tuda/types.h`) and checks it against `grid=` and `prefetch=`. A
     windowed operand that is not a `Window` gets index 0 in every dim.
     When the index needs a condition or arithmetic, write the map as a
     function and pass its address: `tuda::Window<Ref, &kv_map>` with
     `TUDA_INDEX_MAP tuda::BlockIndex<4> kv_map(int b, int h, int q, int kv)`
     returning `tuda::BlockIndex<4>{b, h, q > kv ? kv : 0, 0}` (Pallas
     `lax.select`). The function takes one `int` per grid dim, then every
     scalar-prefetch `SmemRef` (all of them, in order, or none), and returns
     one index per block dim. Its body may use what kernel bodies may use on
     scalars (arithmetic, comparisons, `?:`, `if`, loops, `switch`, helper calls,
     prefetch reads); tpu-opt lowers it into `transform_<k>`. Write
     `return tuda::BlockIndex<N>{...}`, not `return {...}`, which GCC rejects.
     The older form, still accepted but not together with `Window` parameters,
     is an `index_map=` annotation entry per windowed operand, in parameter order (AnyRef/HbmRef, prefetch and scratch operands take
     none), as a list of affine-free expressions over grid ids:
     `index_map=i,0;i,0;i,0` means operand k at grid point (i, ...) reads block (i, 0).
     Allowed atoms: `i`,`j`,`k`,`l` (grid dims 0..3), integer literals, or
     `pN[a]` (`a` one of the former): element `a` of scalar-prefetch operand `N`,
     a 1-D `SmemRef<int32_t, ...>` (Pallas `lambda i, idx: (idx[i], 0)`; the
     transform does `arith.index_cast` + `memref.load`).
  5. Scratch buffers (`scratch=N`): the last `N` parameters, `VmemRef`, `SmemRef`,
     `DmaSem` or `DmaSemArray<K>`. They take no `index_map=` entry, are not inputs
     or outputs of the custom call, and keep their contents from one grid step to
     the next (Pallas `pltpu.VMEM` / `pltpu.SMEM` / `pltpu.SemaphoreType.DMA` in
     `scratch_shapes`).
* Every ref is a trivially-copyable struct holding a single `T*` member named
  `ptr`. Shape and memory space come from the template arguments; the pass reads
  them from the CIR record type name (`tuda::VmemRef<float, 8, 128>`,
  `tuda::DmaSemArray<2>`) **and** from the `tpu_op` intrinsic's mangled template
  args. Memory spaces: `VmemRef` vmem, `SmemRef` smem (32-bit elements, or
  `int8_t`/`uint8_t` as Pallas splash attention's mask metadata; `sload` of one
  used as `int` is `memref.load` + `arith.extsi`/`extui`), `AnyRef`
  any, `HbmRef` hbm, `DmaSem` / `DmaSemArray<K>` `memref<[Kx]!tpu.dma_semaphore,
  #tpu.memory_space<semaphore_mem>>`.
* `Tile<T,M,N>` is an alias for `T __attribute__((ext_vector_type(M*N)))` (1-D,
  row-major). CIR: `!cir.vector<M*N x T>`. The pass reshapes it to `vector<MxNxT>`
  using the shape recovered from the load/store intrinsic that produced/consumes it.
  Element-wise C++ operators on Tiles become per-op CIR ops on `!cir.vector`
  (`cir.fadd`, `cir.fmul`, `cir.add`, `cir.fneg`, `cir.vec.splat` for scalar operands,
  `cir.vec.fcmp`/`cir.vec.ternary`, ...; there is no `cir.binop` at this pin).
  See docs/cir-findings.md.
* Intrinsics: function templates declared (never defined) in namespace
  `tuda::intrin`, each with `__attribute__((annotate("tpu_op:<name>")))`.
  The pass matches a `cir.call` by (a) the callee's `tpu_op:` annotation if present,
  else (b) the demangled callee name prefix `tuda::intrin::<name>`. Index and
  offset arguments are `int`s, one per ref dimension; a constant index becomes
  `arith.constant N : index`, any other `arith.index_cast` (what Pallas emits for
  static and `pl.ds` / `program_id` indices). Names:

  | intrinsic | C++ signature | Mosaic lowering (Pallas source) |
  | --- | --- | --- |
  | `load` | `Tile<T,M,N> load(VmemRef<T,...,M,N>)` (leading dims 1); `load<M,N>(ref, i0, ..., ir)` | `vector.load %ref[...] : vector<1x..xMxN>` + `vector.shape_cast` to `MxN` when rank > 2 (`x_ref[...]`, `x_ref[0, 0]`, `x_ref[pl.ds(r, M), :]`) |
  | `store` | `void store(VmemRef<T,...,M,N>, Tile)`; `store<M,N>(ref, tile, i0, ..., ir)` | `tpu.vector_store %ref[...], %v {strides = array<i32>}` (shape_cast first when rank > 2; `vector.store` if built without the tpu dialect) |
  | `store_masked` | `store_masked<M,N>(ref, tile, Tile<bool-like,M,N> mask, i0, ..., ir)` | `tpu.vector_store ... masked %mask` (`pltpu.store(ref.at[...], v, mask=m)`); there is no masked load (Pallas does not lower one either) |
  | `sload` / `sstore` | `T sload(SmemRef, i...)`, `void sstore(SmemRef, T, i...)` | `memref.load` / `memref.store` (`smem_ref[i]`, `smem_ref[i] = v`) |
  | `program_id` | `int program_id<D>()` | the D-th leading `i32` block argument of the kernel |
  | `num_programs` | `int num_programs<D>()` | `arith.constant` from `grid=` |
  | `full` | `Tile<T,M,N> full<T,M,N>(T value)` | `arith.constant dense<v>` if `value` is a `cir.const`, else `vector.broadcast` |
  | `iota` | `Tile<int32_t,M,N> iota<M,N,D>()` | `tpu.iota {dimensions = [D]}` (`lax.broadcasted_iota(int32, (M, N), D)`) |
  | `row_max` / `row_sum` | `Tile<T,M,N> row_max<M,N>(Tile<T,M,N>)` | `vector.multi_reduction <maximumf\|add>` over dim 1 (init -inf / 0) + `vector.shape_cast` to `Mx1` + `vector.broadcast` (`jnp.max(x, axis=1)[:, None]` used against an `(M, N)` array) |
  | `matmul` | `C matmul<M,K,N>(Tile<T,M,K> a, Tile<T,K,N> b, C acc)`, `C = Tile<float,M,N>` (`Tile<int32_t,M,N>` for int8) | `tpu.matmul` with `dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>` |
  | `broadcast` | `Tile<T,M,N> broadcast<M,N,SM,SN>(Tile<T,SM,SN>)`, `SM == 1` or `SN == 1` | `vector.broadcast` (a `(1, N)` row or `(M, 1)` column used against an `(M, N)` array) |
  | `transpose` | `Tile<T,N,M> transpose<M,N>(Tile<T,M,N>)` | `tpu.transpose %x, [1, 0]` (`x.T`) |
  | `trace_start` / `trace_stop` | `TUDA_TRACE_START("msg", level) ... tuda::trace_stop();` | `"tpu.trace_start"() <{level = L, message = "msg"}>` / `tpu.trace_stop` (`jax.named_scope` inside a kernel) |
  | `matmul_nt` | `C matmul_nt<M,K,N>(Tile<T,M,K> a, Tile<T,N,K> b, C acc)` (a @ b^T) | `tpu.matmul` with `dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>` (`lax.dot_general(a, b, (((1,), (1,)), ((), ())))`) |
  | `scoped_alloc` | `Ref scoped_alloc<Ref>()`, `Ref` a `VmemRef`/`SmemRef`/`DmaSem`/`DmaSemArray`; only as an argument in `tuda::run_scoped` | `memref.alloca()` / `tpu.sem_alloc` at the start of the `tpu.region` |
  | `slice` | `Ref' slice<S...>(Ref ref, int o0, ..., int or)` | `tpu.memref_slice %ref[%o...] -> memref<S...>` with `i32` offsets, same memory space (`ref.at[pl.ds(o, S), ...]`) |
  | `at` | `Ref' at(Ref ref, int i)` (drops the leading dim; `DmaSemArray<K>` -> `DmaSem`) | `tpu.memref_slice %ref[%i, 0, ...] -> memref<1x...>` + `tpu.memref_squeeze` (`ref.at[i]`) |
  | `dma_start` | `void dma_start(Src, Dst, DmaSem)` (same element type and shape) | `tpu.enqueue_dma source(..) target(..) target_semaphore(..)` (`make_async_copy(src, dst, sem).start()`) |
  | `dma_wait` | `void dma_wait(Src, Dst, DmaSem)` | `tpu.wait_dma source(..) target(..) target_semaphore(..) <wait_target = true>` (`.wait()`) |
  | `sync_copy` | `void sync_copy(Src, Dst)` | `"tpu.region"() ({ tpu.sem_alloc; tpu.enqueue_dma; tpu.wait_dma; tpu.yield })` (`pltpu.sync_copy`) |
  | `at<D...>` | `Ref' at<D...>(Ref ref, int i, int o1, ..., int or)` | one `tpu.memref_slice %ref[%i, %o...] -> memref<1xD...>` + `tpu.memref_squeeze` (`ref.at[i, pl.ds(o, D), ...]`) |
  | `strided_load` | `Tile<T,M,N> strided_load<M,N,SM,SN>(VmemRef<T,R,C>, int r, int c)` | `tpu.strided_load %ref[...] {strides = [SM, SN]}` (`ref[pl.ds(r, M, stride=SM), :]`) |
  | `bitcast` | `Tile<U,M,N> bitcast<U,M,N>(Tile<T,M,N>)`, same bit width | `tpu.bitcast` (`pltpu.bitcast(x, dtype)`) |
  | `ref_bitcast` / `ref_reshape` | `VmemRef<U,...> ref_bitcast<U>(VmemRef<T,...>)`, `ref_reshape<D...>(VmemRef)` | `tpu.memref_bitcast` / `tpu.memref_reshape` (`ref.bitcast(dtype)`, `ref.reshape(...)`) |
  | 3-D `load` / `store` / `store_masked` / `full` / `iota` / `reshape` | `load<A,B,C>(ref, i...)`, `store<A,B,C>(ref, v, i...)`, `full<T,A,B,C>(v)`, `iota<A,B,C,D>()`, `reshape<A,B,C>(x)` (the Tile is flat, `Tile<T,A*B,C>`) | the same ops on `vector<AxBxC>`; `reshape<M,N>` of a 3-D value is `vector.shape_cast` |
  | `row_max_col` / `row_sum_col` | `Tile<T,M,1> row_max_col<M,N>(Tile<T,M,N>)` | `vector.multi_reduction` + `vector.shape_cast` to `Mx1`, no broadcast (`x.max(axis=-1, keepdims=True)`) |
  | `device_id` | `int device_id()` | `tpu.device_id` (`lax.axis_index` is `device_id / 1 % n`, unsigned) |
  | `barrier_semaphore` | `Sem barrier_semaphore()` | `tpu.sem_barrier` (`pltpu.get_barrier_semaphore()`; needs `tuda-pack --collective-id`) |
  | `sem_signal` / `sem_wait` | `void sem_signal(Sem, int amount, int device)`, `void sem_wait(Sem, int amount)` | `tpu.sem_signal %s, %n device_id %d` / `tpu.sem_wait` (`pl.semaphore_signal(..., device_id=...)`, `pl.semaphore_wait`) |
  | `remote_dma_start` | `void remote_dma_start(Src, Dst, DmaSem send, DmaSem recv, int device)` | `tpu.enqueue_dma ... source_semaphore(send) target_semaphore(recv) device_id(d)` (`make_async_remote_copy(...).start()`) |
  | `remote_dma_wait_send` | same arguments | wait for the local source read only (`wait_target = false`) |
  | `remote_dma_wait_recv` | same arguments | wait for the incoming destination write only (`wait_target = true`) |
  | `remote_dma_wait` | same arguments | `tpu.wait_dma ... source_semaphore(send) target_semaphore(recv) device_id(d) <wait_target = false>`, then `tpu.wait_dma ... target_semaphore(recv) device_id(d) <wait_target = true>` (`.wait()`) |
  | `strided_store` | `void strided_store<M,N,SM,SN>(VmemRef<T,R,C>, Tile<T,M,N>, int r, int c)` | `tpu.strided_store %ref[...], %v <strides = [SM, SN]>` (`ref[pl.ds(r, M, stride=SM), :] = v`) |
  | `empty_ref` | `Ref empty_ref<Ref>()`, anywhere in the body | `memref.alloca()` / `tpu.sem_alloc` where it is called (`jax.empty_ref(...)`) |
  | `has_memory_space` | `bool has_memory_space<Space>(Ref)`, `Space` one of `tuda::space::vmem`, `smem`, `hbm`, `vmem_shared` | `tpu.memref_memory_space_is %ref, <hbm>` (pltpu `has_memory_space`) |
  | `matmul_batched` | `C matmul_batched<B,M,K,N>(Tile a (B,M,K), Tile b (B,K,N), C acc (B,M,N))` (3-D, flat Tiles) | `tpu.matmul` with `dot_dimension_numbers<[2], [1], [1], [2], [0, 0, 0, 1, 1, 2], [0], [0]>` (`lax.dot_general(a, b, (((2,), (1,)), ((0,), (0,))))`) |
  | 3-D `transpose` / `broadcast` | `transpose<P0,P1,P2,A,B,C>(x)`, `broadcast<A,B,C,SA,SB,SC>(x)` | `tpu.transpose %x, [P0, P1, P2]` / `vector.broadcast` (`jnp.transpose(x, perm)`, `jnp.broadcast_to(x[None], ...)`) |
  | semaphore arrays | `SemArray<K...>`, `DmaSemArray<K...>` (any rank); `at(sems, i, j, ...)` | `memref<Kx...x!tpu.semaphore>` / `!tpu.dma_semaphore`; `at` is `tpu.memref_slice` + `tpu.memref_squeeze` (`SemaphoreType.REGULAR((K,))`, `sems.at[i, j]`) |
  | `VmemSharedRef` | `VmemSharedRef<T, D...>` scratch | `memref<..., #tpu.memory_space<vmem_shared>>` (`pltpu.VMEM_SHARED`) |

* Element types: `float`, `tuda::bf16`, `tuda::f16`, `int32_t`, `uint32_t`,
  `int16_t`, `int8_t`, `uint8_t`, `tuda::float8_e4m3fn`, `tuda::float8_e5m2`,
  `tuda::int4` and `tuda::float4_e2m1fn` (`f32 bf16 f16 i32 ui32 i16 i8 ui8
  f8E4M3FN f8E5M2 i4 f4E2M1FN`). The fp8, int4 and fp4 tags only load, store and
  `astype`. The block rule's sublane tile is 8 rows for 32-bit types, 16 for
  16-bit, 32 for 8-bit and 64 for 4-bit.

* `tuda::emit_pipeline<Grid, BM, NBuf>(x, o, body)` (include/tuda/pipeline.h,
  Pallas `pltpu.emit_pipeline` with `pl.Buffered(NBuf)` inputs) is a header
  helper: `run_scoped` buffers, the prologue copies, one `scf.for` that issues
  the next copy, waits, runs `body` on the `BM`-row block and writes it back,
  then the final wait. It produces the same Mosaic as Pallas for 2 and 3 input
  buffers. A kernel with `TUDA_KERNEL("grid=K", "semantics=parallel")` over
  `AnyRef` operands and `program_id<0>()` as the core index is Pallas
  `pl.kernel` over a `pltpu.TensorCoreMesh` of K cores (`core_map`).

* Tuning declarations (include/tuda/tune.h): `TUDA_TUNABLE(NAME, values...)`,
  `TUDA_TUNE_SET(NAME, expr)`, `TUDA_TUNE_REQUIRE(cond)` and
  `TUDA_TUNE_INDEX(kernel, operand, rows)` at namespace scope. The last one names an
  s32 operand that indexes a table, so that measuring does not feed it random values.
  A normal compile turns them into `static_assert`s (values are integers,
  `NAME == expr`, `cond` holds), so a wrong `-D` combination fails with the
  declaration in the message; with `-DTUDA_TUNE_LIST` they become markers that
  `compiler/tuda-tune` reads from the preprocessor output. Expressions are C
  integer expressions over macros (`?:`, `/` and `%` truncate as in C), and
  nothing from them reaches the CIR, so the Mosaic is the same as with the
  macros given by hand.

* The other single-op intrinsics (elementwise math such as `reciprocal`,
  `rsqrt`, `erf`, `exp2`, `log1p`, `sigmoid`, `pow`, `atan2`, `copysign`, `nextafter`; bit
  ops such as `clz`, `population_count`, `mulhi`; `roll`, `extract`,
  `concatenate`, `stack`, `unstack`, `pad`, `tile`, `gather`/`take_along`,
  `dynamic_slice`; reductions `reduce_*`, `argmax`/`argmin`, `top_k`; `conv`,
  `conv1d`; `prng_seed`/`prng_random_bits`; `pack_elementwise`/`unpack_elementwise`,
  `reduce_precision`, `stochastic_round`; `delay`, `multiple_of`,
  `trace_value`, `debug_print`, `debug_check`, `semaphore_read`; the MXU fifo
  ops) each have a comment in include/tuda/intrin.h naming the Pallas call and
  the Mosaic op, and a one-op kernel in examples/prims/prims_kernel.cpp that is
  diff-tested against Pallas (`difftest.pallas.prim_*`).

* A vector `c ? 1 : 0` with `int32_t` elements lowers to `arith.extui` of the
  mask (Pallas `x.astype(jnp.int32)` of a bool), any other vector `?:` to
  `arith.select`. `tuda::Sem` is a regular semaphore
  (`memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>`).
* `matmul` also takes an f32 left operand with a bf16 right one (Pallas
  `jnp.dot(p, v)` with `p` f32), and M, K, N need not be multiples of 8/128.

* `tuda::exp(x)`, `tuda::log(x)`, `tuda::sqrt(x)`, `tuda::tanh(x)`,
  `tuda::maximum(a, b)` and `tuda::astype<U, M, N>(x)` are header
  helpers over Clang's `__builtin_elementwise_*` and `__builtin_convertvector`,
  which tpu-opt lowers to `math.exp` / `log` / `sqrt` / `tanh`,
  `arith.maximumf` (NaN propagating, `jnp.maximum`) and `arith.truncf` / `extf` /
  `sitofp` / `fptosi` (`x.astype(...)`). Under GCC, or a Clang without the builtin
  (`TUDA_HAS_BUILTIN`), they are declarations only, enough for `-fsyntax-only`.

* `tuda::run_scoped<Refs...>(body)` (Pallas `pl.run_scoped`) is an ordinary header
  helper, not an intrinsic: it calls `body` (normally a lambda) with one
  `scoped_alloc<Ref>()` per type inside an explicit `{ }` block and returns what
  `body` returns (nothing, a scalar or a Tile; returning a buffer is a
  `static_assert`). tpu-opt pass 1 inlines the helper and the lambda's
  `operator()`, forwards the closure's captures (each field stored once) so the
  captured locals stay promotable, and turns the `cir.scope` of that block, the
  one that directly holds the `scoped_alloc` calls, into
  `scf.execute_region {tuda.run_scoped}` (mem2reg gives it results). Pass 3 turns
  that into `"tpu.region"() ({ memref.alloca ...; body; tpu.yield })`, allocas
  first in parameter order, as Pallas. A `scoped_alloc` anywhere else is an error.
* Device compile command (canonical; why each flag: docs/cir-findings.md):
  `clang++ -std=c++17 -O0 -target x86_64-unknown-linux-gnu -fclangir -emit-cir
  -Xclang -fno-clangir-call-conv-lowering -ffp-contract=off -fno-math-errno
  -I include k.cpp -o k.cir`.
  Without `-Xclang -fno-clangir-call-conv-lowering` the x86_64 ABI pass rewrites
  `VmemRef` params to `!cir.ptr<!void>` and Tile args to byval pointers.
* Locals become SSA values (`promoteDirectly` / `promoteLocals` in
  `ExtractTpuKernels.cpp`). Scalars, Tiles and refs go through MLIR's mem2reg,
  tried on a copy of the kernel; when a struct, array, pointer or constant table
  is left, `LocalMemory.cpp` takes the kernel apart:
  * an object is split into its scalar leaves, by byte offset; struct copies,
    `memcpy` and `memset` become one load and store per leaf;
  * a loop with a constant trip count whose variable reaches an address is
    unrolled, as Pallas traces a Python loop over a list;
  * a run-time index becomes a chain of `arith.select`, one per element it can
    reach, on the index (a store selects between the old and the new value of
    each element); a pointer that differs by path becomes an i32 address;
  * a ref that differs by path becomes an `scf.if` around each use, since Mosaic
    has no select of buffers.
  The limits at the top of that file bound the number of elements, unrolled
  operations and selects.
* What libtpu does not compile is rewritten before the final verification
  (`Legalize.cpp`, exact for every input), and only in kernels that have it:
  i8 and i16 scalar arithmetic in i32, i64 in two i32, f64 in f32 where one
  operation is rounded to f32 at once; `arith.maxnumf` / `minnumf` (`std::fmax`,
  `__builtin_elementwise_max` on floats) and `copysign` by compares and selects;
  scalar `trunc`, `powf`, `ctpop` and `cttz`. On the TPU the ordered float compares
  are false for a NaN; `one` is true, like `une`.
* `t[k]` of a Tile with a constant `k` is `vector.extract`; with a run-time `k`
  two `tpu.dynamic_rotate` bring the element to position 0 first. `t[k] = v` is
  `arith.select` on `tpu.iota` compared with the row and the column.
* Plain C++ control flow lowers to `scf`, as Pallas' `lax` loops do:
  * `if`/`else`, `?:` -> `scf.if`; a scalar `?:` whose arms are side-effect
    free and cannot trap (no division, no loads, no calls) -> both arms computed,
    then `arith.select`, as `jnp.where` / `lax.select` in Pallas;
  * counted loops `for (int i = a; i < b; i += c)` (also `<=`, `++i`; `b` may be a
    run-time value not written in the loop) -> `scf.for` with i32 bounds
    (`lax.fori_loop`);
  * `while (c)` -> `scf.while { c } do { body }` (`lax.while_loop`), `do body while (c)`
    -> `scf.while { body; c } do {}`, any other `for` -> its init, then
    `scf.while { c } do { body; step }`; locals the loop assigns become carried
    values, in declaration order;
  * `break`/`continue` become `bool` flags: the statements a jump skips go under
    `scf.if`, and a loop with a `break` carries the flag and tests `c && !broke`
    (always an `scf.while`; a `for` step does not run after the break).
  * `switch` becomes an `if`/`else if` chain (`lax.cond` nested in the else
    branch, each label's test made where the previous one failed); labels that
    share a body are or-ed, and a `switch` with fall-through or a `break` nested
    in a case uses `fall` and `done` flags (`if ((fall || match) && !done)`).
  * a forward `goto` and a `return` before the end of the function (also in a
    helper that is inlined) set a flag; the statements they skip go under
    `scf.if`, and every loop they leave tests `c && !flag`.
  * a `goto` backwards makes the statements from its label to the `goto` a
    `do`-`while` loop (`scf.while` with the body in the before region) that
    runs again while the `goto` was taken.
  * a `goto` into a nested `if`, `while`, `for` or `do` body sets an `into`
    flag: the statements in front of the label go under `scf.if (!into)`, an
    `if` on the way takes the branch holding the label (`c || into`), a loop on
    the way is entered whatever its condition says, and the label clears the
    flag. Gotos are rewritten one at a time until none is left (64 rounds at
    most), so gotos that cross each other combine these rules.
  * a `break`, `continue`, `goto` or `return` out of a `tuda::run_scoped` body
    makes the `tpu.region` yield its flag (and the values the body changed);
    the code after the region tests it like any other jump.
  * a `goto` into a `switch` case or into a `for` condition or step is an
    error.

### Scalar address alignment

An address can be aligned even when libtpu cannot prove it. Unflagged i32
doublings fold with modular arithmetic: 32 doublings add zero to any index,
not a shift by the bit width. For `scf.while` (including descending C++ loops)
the compiler can annotate an address index with `tpu.assume_multiple` if the
initial value and a constant additive step share a power of two. That divisor
also divides 2³², so the proof survives wraparound. Unknown steps, conditional
updates and non-identity condition forwarding do not get this hint.

### Scratch buffers in loops

libtpu 0.0.55 drops a store to a scratch buffer that only a later iteration reads:
it compares the address with that of the loads in the same iteration only.

```cpp
for (int r = 0; r < 24; r += 8) {
  auto s = load<8, N>(state, r, 0);
  store<8, N>(state, s + load<8, N>(x, r, 0), r + 8, 0);  // dropped
  store<8, N>(out, s, r, 0);
}
```

The next iteration then loads old values, without an error. The same goes for a
store that only a later step of the grid reads. A load at an unrelated address, or
one after the loop, keeps the store. Plain Pallas is affected in the
same way (`test/tpu/loop_dead_store.py`).

`tuda-mosaic-canonicalize-verify` adds a term to the address of such stores that is 0
but that libtpu does not know to be: the lowest bit of `v * (v + 1)`, where `v` is the
index of the loop or grid that moves the store. This costs a few scalar operations per store and
happens at every optimization level. If no index of the store can take the term,
`tuda-cc` prints a warning. Carry the value in a `Tile` variable then. Accesses
through a view of a `slice` that changes its shape are not analyzed.

### VMEM block shapes

A VMEM block has rank ≥ 2. Its last dimension is normally a multiple of 128;
the row count (second-to-last dimension) is a multiple of 8 for 32-bit elements,
16 for 16-bit, 32 for 8-bit and 64 for 4-bit. Two exceptions apply:

* A smaller dimension can span the whole array dimension, as in a `(64, 1)`
  block of a column or a `(4, 8192)` block of a four-row table.
* Rows may divide the sublane tile if they fill whole 32-bit words:
  1, 2 or 4 rows of f32; 2, 4 or 8 of bf16; 4, 8 or 16 of int8.

`tuda-cc` checks the block against `--operand` and `--result`. Mask elements
outside the array: loads there are undefined and can read data from earlier steps.

## 2. tpu-opt output (Mosaic module, matches Pallas)

```mlir
module attributes {stable_mosaic.version = 15 : i64} {   // only after serialization
  func.func @vector_add(%arg0: i32,                        // one i32 per grid dim
                        %x: memref<8x128xf32, #tpu.memory_space<vmem>>,
                        %y: memref<8x128xf32, #tpu.memory_space<vmem>>,
                        %o: memref<8x128xf32, #tpu.memory_space<vmem>>)
      attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>],
                  iteration_bounds = array<i64: 4>,
                  scalar_prefetch = 0 : i64, scratch_operands = 0 : i64,
                  tpu.core_type = #tpu.core_type<tc>,
                  window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, ...]} {
    ...
  }
  func.func @transform_0(%i: i32) -> (i32, i32) { %c0 = arith.constant 0 : i32
    return %i, %c0 : i32, i32 }
}
```

* Kernel function args: grid ids (`i32` each), scalar-prefetch memrefs (SMEM;
  `scalar_prefetch = N` counts them), block memrefs (VMEM/SMEM block shape, or
  the whole array in `any`/`hbm`), scratch memrefs (`scratch_operands = N`
  counts them). Attrs exactly as above (see jax `lowering.py`,
  `lower_jaxpr_to_module`).
* `window_params` has one entry per block operand (not for scalar-prefetch or
  scratch operands): `{}` for an `AnyRef`/`HbmRef`, else
  `{[pipeline_mode,] transform_indices, window_bounds}`. `transform_<k>` exists
  for each windowed operand, `k` counting all block operands (so a kernel
  `(AnyRef x, VmemRef o)` has only `transform_1`, as Pallas): args = grid ids,
  then the scalar-prefetch memrefs; results = one `i32` *block index* per operand
  dimension.
* Module carries `sym_name` = kernel name.
* `tuda-mosaic-canonicalize-verify` folds `vector.broadcast(vector.extract_strided_slice(v))`
  (extracting an `Mx1` column from `MxL` and broadcasting to `MxN`) when `v` is
  provably lane-replicated along dim 1 (splat constants, scalar or `(1|M)x1`
  broadcasts, elementwise chains, `scf.if`/`scf.for`/`scf.while` invariants, or
  private VMEM scratch buffers whose stores are inductively lane-replicated):
  `broadcast(extract(broadcast(src)))` folds directly to `broadcast(src)`,
  `N == L` folds to `v`, and `Mx128 -> MxN` (float or `i32`) rewrites to
  Pallas's `vector.multi_reduction <maximumf|maxsi> [1] + vector.shape_cast +
  vector.broadcast` so Mosaic keeps zero-overhead lane-replicated reuse.
  Non-replicated inputs are left untouched.

### Optimizer stage

`--tuda-to-mosaic="opt-level=N merge-steps=S fast-math=B vmem-limit-bytes=M"`
(`tuda-cc --kernel-opt N --merge-steps S`, optional `--fast-math`; the limit is
the one given to `tuda-pack`) adds passes between CIR-to-Mosaic conversion and
`tuda-mosaic-canonicalize-verify`:

* Level 0 adds nothing by default. The final verification stage still legalizes
  operations and loop layouts for libtpu.
* Levels 1 to 3 run canonicalize, CSE, `tuda-mosaic-legalize`,
  `tuda-mosaic-peephole`, `tuda-mosaic-merge-steps`, `tuda-mosaic-async-dma`,
  `tuda-mosaic-tile-widen`, `tuda-mosaic-loop-opt` and a final
  `tuda-mosaic-legalize`. With `fast-math` at level 0 the list ends at peephole.
* Merging grid steps changes `iteration_bounds`, the block argument types,
  `window_params` and the corresponding index maps, not the full-array types
  of the custom call. New buffers are `memref.alloca` in VMEM, new semaphores
  `tpu.sem_alloc`.
* Passes skip rewrites they cannot prove safe. Without `fast-math`, this includes
  preserving output bits on the TPU for well-defined kernels. See
  [optimizer rules and limits](optimizer.md).

## 3. Serialization (`mosaic-serde`) and the custom call

Before packaging, `tuda-cc` checks the full-array ABI against the emitted
Mosaic signature. The order is one `s32[]` per dynamic grid extent, prefetched
operands, then block operands and results. Scratch is not a call argument.
All tensor ranks and element types must match (Mosaic integers are signless).
Prefetch, AnyRef and HbmRef require their exact shapes. A window's block need
not be the full array. This check cannot prove which block parameters are
outputs, the bounds of custom index maps or safe access to partial tiles.

Use the source `alias=` annotation or `-Xpack --alias -Xpack IN:OUT`.
The latter applies to all selected kernels. Each alias must pair one distinct
operand with one distinct result of identical type and shape. A standalone
`tuda-pack` cannot retroactively tell earlier optimizer passes about aliases.

* Serialize like jax `_lower_mosaic_module_to_asm`: run the real Mosaic
  `mosaic-serde{serialize=true target-version=N}` pass (every non-module op renamed to
  `stable_mosaic.<op>`, module attr `stable_mosaic.version = N : i64`), then write MLIR
  **bytecode** with `desired_version = 0`.
* `N` must be accepted by the target libtpu. Head is 23; jax uses 15 in forward-compat
  mode, 20 for libtpu < 0.0.55, 22 for < 0.0.56, otherwise head. Default `N = 15`
  (oldest = safest), overridable with `--mosaic-version`.
* backend_config (exact byte layout, jax `CustomCallBackendConfig.to_json`):
  `{"custom_call_config": {"body": "<base64(bytecode)>"}}` plus optional keys appended
  inside `custom_call_config` in this order: `has_communication`, `collective_id`,
  `cost_estimate`, `needs_hlo_passes`, `serialization_format`, `needs_layout_passes`, ...
  Default matches a Pallas TensorCore kernel: `body`, `"serialization_format": 1`,
  `"needs_layout_passes": true` (jax `pallas/mosaic/core.py` defaults, and
  `tpu_custom_call.py`: `needs_layout_passes = needs_layout_passes or has_tc_func or
  not has_sc_func`). Our body has no layouts applied, so libtpu must run them.
  `tuda-pack --body-only` gives the bare form.
* StableHLO wrapper (what the packer emits):

```mlir
module @tuda_vector_add attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%a: tensor<32x128xf32>, %b: tensor<32x128xf32>) -> tensor<32x128xf32> {
    %0 = stablehlo.custom_call @tpu_custom_call(%a, %b)
           {backend_config = "{\"custom_call_config\": {\"body\": \"...\"}}",
            api_version = 1 : i32,
            kernel_name = "vector_add",
            operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>],
            result_layouts = [dense<[1, 0]> : tensor<2xindex>]}
           : (tensor<32x128xf32>, tensor<32x128xf32>) -> tensor<32x128xf32>
    return %0 : tensor<32x128xf32>
  }
}
```

  Layouts are minor-to-major `[ndim-1, ..., 0]`. Full arrays live in HBM; the
  kernel only sees blocks, Mosaic's pipeline emitter does the HBM↔VMEM DMA from
  `window_params`.

## 4. Runtime (PJRT C API)

* `dlopen(path)`, `dlsym("GetPjrtApi")`, check `pjrt_api_version.major_version == 0`,
  call `PJRT_Plugin_Initialize`, then `PJRT_Client_Create` → `PJRT_Client_Compile`
  (program format `"mlir"`, code = StableHLO text or bytecode, `compile_options` =
  serialized `xla.CompileOptionsProto`) → `PJRT_Client_BufferFromHostBuffer` →
  `PJRT_LoadedExecutable_Execute` → `PJRT_Buffer_ToHostBuffer` + `PJRT_Event_Await`.
* `ExecuteAsync` returns a move-only `Execution` holding the single-device
  completion event, outputs, and shared client state. PJRT retains the
  underlying executable and inputs for in-flight work. Submission errors
  throw immediately. `Wait` awaits and destroys the event, then returns
  the outputs or throws for a device error; it cannot be called twice.
  Move assignment drains an existing destination before returning.
  The destructor drains pending work without throwing. `Execute` is
  `ExecuteAsync(args).Wait()`. Each executable caches its output count.
* Events are per submission, not per input buffer. A request with donated
  inputs consumes them at submission; do not pass them to a second call.
  Do not mutate or wait on the same execution from multiple threads.
* PJRT errors are destroyed, including secondary event cleanup errors.
  An execution error takes precedence over a simultaneous cleanup error.


## DMA completion and two-input pipelines

`RemoteDma` is a kernel-side descriptor. Constructing it does not enqueue a
copy. Its destructor does not wait. Both peers must arrange corresponding
transfers and synchronize before first use. Inside a kernel, given compatible
source/destination references, two DMA semaphores and a peer device ID:

```cpp
tuda::RemoteDma copy{src, dst, send_sem, recv_sem, peer};
copy.start();
copy.wait_send();  // The source may now be overwritten.
// Independent work here must not consume the incoming dst.
copy.wait_recv();  // The incoming destination is now ready.
```

Use **either** the two split waits **or** one `copy.wait()` per transfer,
never both. The original free functions remain available. For a ring
protocol, the incoming write need not come from the outgoing peer. The
[all-gather example](../examples/jax_ops/all_gather_kernel.cpp) illustrates
barriers and coordinated sends, not a standalone multi-device launcher.

The two-input overload
`emit_pipeline<Grid, BM, XBuf, YBuf = XBuf>(x, y, out, body)` maps matching
row tiles of three `AnyRef<T, M, N>` arrays. It requires `Grid * BM == M`
(no partial tiles), each input depth in [2, 7], and `depth - 1 <= Grid`.
Each input prefetches up to `depth - 1` blocks; output uses two slots. Provide
a separate output buffer. The callback consumes two tiles and returns one
tile of the same shape and element type. This is not a general region scheduler.

The [host test](../test/frontend/pipeline_mock.cpp) defers copies until wait.
[Lowering tests](../test/tpu-opt/dma.mlir) exercise the compiler separately.
Neither substitutes for a coordinated TPU test.
