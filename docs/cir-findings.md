# What ClangIR emits for TUDA kernels

Observed with the pinned llvm-project `5bef2bfb8e0b` (clang 24, built with `scripts/build_llvm.sh`)
on 2026-12-17. Golden files: `examples/vector_add/vector_add.cir`,
`examples/vector_add/matmul.cir`. With `-DTUDA_CLANGIR_CXX=<clang++>` CTest re-emits
them and checks the shapes below (`ctest -R frontend.cir`).

## Command line

```sh
clang++ -std=c++17 -O0 -target x86_64-unknown-linux-gnu \
  -fclangir -emit-cir -Xclang -fno-clangir-call-conv-lowering -ffp-contract=off \
  -fno-math-errno \
  -I include examples/vector_add/vector_add_kernel.cpp -o vector_add.cir
```

| flag | why |
| --- | --- |
| `-Xclang -fno-clangir-call-conv-lowering` | **Required.** `-emit-cir` runs the CIR-to-CIR pipeline, which on x86_64 includes `CallConvLowering`: `VmemRef` params become `!cir.ptr<!void>` with `"coerce"` allocas + bitcasts, Tile args become `byval` pointers. The driver spelling `-fno-clangir-call-conv-lowering` is accepted but *not forwarded* to cc1 ("argument unused"), so it must go through `-Xclang`. `-Xclang -clangir-disable-passes` gives byte-identical output at `-O0`. |
| `-O0` | At `-O1+` CIRSimplify folds `scalar * tile` splats into huge `#cir.const_vector`s and CIRGen adds `cir.cleanup.scope`, `cir.lifetime.start/end` and `tbaa` attrs. At `-O0` the IR is simpler; tpu-opt canonicalizes anyway. Functions get `no_inline` and `optnone`. |
| `-ffp-contract=off` | Otherwise `a * s + b` is emitted as `cir.fmuladd`. With it, plain `cir.fmul` + `cir.fadd`. (tpu-opt may still want to handle `cir.fmuladd` → `vector.fma` defensively.) |
| `-fno-math-errno` | `std::sqrt`, `std::exp` ... become `cir.sqrt`, `cir.exp` ... instead of calls of library functions that could set errno. |
| `-target x86_64-unknown-linux-gnu` | Any host triple works; x86_64 makes `__bf16` and the record layout predictable. CIR module attrs record the triple; tpu-opt must ignore them. |

No `errorNYI` / unsupported diagnostics were hit by anything in the examples or
`test/frontend/positive.cpp` (float/bf16/int32/int8 tiles, `for`, `if`, scalar
splats, vector compare/select, `__builtin_elementwise_*`, `__builtin_convertvector`).

## Kernel entry

```mlir
cir.func no_inline dso_local @vector_add(%arg0: !rec_..., %arg1: !rec_..., %arg2: !rec_...)
    [#cir.annotation<"tpu_global", ["grid=4", "semantics=parallel", "index_map=i,0;i,0;i,0"]>]
    requires_call_conv_lowering attributes {"cir.target-cpu" = ..., mustprogress, optnone, ...} { ... }
```

* `extern "C"` works: symbol is the plain name.
* The annotation is the `annotations` *property* of `cir.func`
  (`FuncOp::getAnnotationsAttr()` → `ArrayAttr` of `cir::AnnotationAttr`, each with
  `getName()` = `"tpu_global"` and `getArgs()` = `ArrayAttr` of `StringAttr`, in source
  order). It is printed between the signature and `attributes {...}`, not inside it.
* `requires_call_conv_lowering` is a unit marker left because we skipped the ABI pass.
* Only string and integer literals are allowed as annotation args
  (`CIRGenModule::getOrCreateAnnotationArgs`; anything else is `errorNYI`), which is why
  TUDA_KERNEL takes `"key=value"` strings.

## `tpu_op` annotations on intrinsic declarations: survive

Every used intrinsic instance is a declaration-only `cir.func private` that carries the
annotation (attributes are instantiated onto the template specialization):

```mlir
cir.func private @_ZN4tuda6intrin4loadIfLi8ELi128EEEDvmlT0_T1__T_NS_7VmemRefIS2_XT0_EXT1_EEE(!rec_...)
    -> (!cir.vector<1024 x !cir.float> {llvm.noundef}) [#cir.annotation<"tpu_op:load">] requires_call_conv_lowering
```

Calls are direct: `cir.call @<mangled>(%args) : (...) -> ...`. To match, look up the
callee `cir.func` in the module symbol table and read its annotations.

Mangled names and how to get shapes from them (`llvm::demangle` /
`ItaniumPartialDemangler` handle the dependent `Dv<expr>_` vector types; GNU
`c++filt` does **not**):

| call | mangled | demangled (llvm-cxxfilt) |
| --- | --- | --- |
| load | `_ZN4tuda6intrin4loadIfLi8ELi128EEEDvmlT0_T1__T_NS_7VmemRefIS2_XT0_EXT1_EEE` | `float vector[8 * 128] tuda::intrin::load<float, 8, 128>(tuda::VmemRef<float, 8, 128>)` |
| store | `_ZN4tuda6intrin5storeIfLi8ELi128EEEvNS_7VmemRefIT_XT0_EXT1_EEEDvmlT0_T1__S3_` | `void tuda::intrin::store<float, 8, 128>(...)` |
| full | `_ZN4tuda6intrin4fullIfLi128ELi128EEEDvmlT0_T1__T_S2_` | `... tuda::intrin::full<float, 128, 128>(float)` |
| program_id | `_ZN4tuda6intrin10program_idILi0EEENS_6detail14check_grid_dimIXT_EE4typeEv` | `... tuda::intrin::program_id<0>()` |
| num_programs | `_ZN4tuda6intrin12num_programsILi1EEENS_6detail14check_grid_dimIXT_EE4typeEv` | `... tuda::intrin::num_programs<1>()` |
| matmul | `_ZN4tuda6intrin6matmulILi128ELi512ELi128EDv65536_DF16bS2_Dv16384_fEENS_6detail12matmul_checkIXT_EXT0_EXT1_ET2_T3_T4_E4typeES6_S7_S8_` | `... tuda::intrin::matmul<128, 512, 128, ...>(...)` |

Shape recovery without a demangler: load/store/full mangle as
`...I<T>Li<M>ELi<N>EE...`, program_id/num_programs as `...ILi<D>EE...`, matmul as
`...6matmulILi<M>ELi<K>ELi<N>E...` (first three template args). Element type
codes: `f` float, `DF16b` bf16, `i` int32, `j` uint32, `s` int16, `a` int8, `h` uint8.
For load/store the record type of the `VmemRef` operand is simpler (next section).

## `VmemRef` parameters

Passed **by value as the record** (no ABI lowering with the flags above):

```mlir
!rec_tuda3A3AVmemRef3Cfloat2C_82C_1283E = !cir.struct<"tuda::VmemRef<float, 8, 128>" {data !cir.ptr<!cir.float>}>
```

* Record name = canonical printed type: `tuda::VmemRef<float, 8, 128>`,
  `tuda::VmemRef<__bf16, 128, 512>`, `tuda::VmemRef<int, 8, 128>` (int32_t),
  `tuda::VmemRef<signed char, 32, 128>` (int8_t). Parse `<elem, M, N>` from
  `RecordType::getName()`; the `!rec_...` alias is just the escaped name.
* Member names are not kept; the single member is the `!cir.ptr<T>` field 0.
* At `-O0` each param is spilled and copied before every call:
  `cir.alloca "x" init` + `cir.store %arg0`, then per use
  `cir.copy %x to %agg.tmpN` and `cir.load %agg.tmpN : !rec` → call operand.
  `cir.alloca`/`cir.load`/`cir.store`/`cir.copy` implement MLIR's
  `PromotableAllocationOpInterface`/`PromotableMemOpInterface`, so MLIR `mem2reg`
  should fold these back to `%argN` (the loop body / `cir.scope` regions are the
  part to verify in tpu-opt).

## Tiles

* `Tile<float, 8, 128>` is `!cir.vector<1024 x !cir.float>`; bf16 → `!cir.bf16`,
  int32 → `!s32i`, int8 → `!s8i`. Locals of Tile type are `cir.alloca` with
  `align(sizeof)` (e.g. `align(65536)` for 128x128 f32) — harmless, removed by mem2reg.
* Element-wise ops use per-op CIR ops (there is no `cir.binop` at this pin):
  `cir.fadd/fsub/fmul/fdiv/fneg` for float, `cir.add/sub/mul/div/rem/and/or/xor`
  for ints (`nsw` on signed scalar ints), `cir.fmaxnum` (`__builtin_elementwise_max`),
  `cir.exp` (`__builtin_elementwise_exp`), `cir.cast int_to_float` on vectors
  (`__builtin_convertvector`), `cir.vec.fcmp(ogt, a, b) : ..., !cir.vector<N x !s32i>`
  and `cir.vec.ternary(mask, a, b)` for `a > b ? a : b`.
* Scalar operands are broadcast with `cir.vec.splat %s : !cir.float, !cir.vector<...>`.
* **Constant initializers are fully materialized:** `Tile t{}`, `Tile t = 0.0f` and
  `Tile(1.5f)` become `cir.const #cir.const_vector<[...M*N elements...]>` (650 KB of
  text for 128x128). That is why the frontend adds `tuda::full<T,M,N>(value)`
  (`tpu_op:full`), which stays a single call on a `cir.const` scalar.

## Control flow

`for (int r = 0; r < num_programs<1>(); r += 1)` becomes

```mlir
cir.scope {
  %r = cir.alloca "r" ... ; cir.store %c0, %r
  cir.for : cond { ... cir.condition(%cmp) } body { ... cir.yield } step { ... cir.yield }
    loop_id distinct[0]<> loop_hints <must_progress>
}
```

and `if (program_id<0>() == 0)` becomes `cir.scope { ...; cir.if %cond { ... } }`.
Loop-carried Tiles live in an alloca (`acc`) that the body loads/stores; after mem2reg
these become `scf.for` iter_args.

## Lambdas (`tuda::run_scoped`)

A lambda is a closure object: `cir.alloca "ref.tmp0" : !cir.ptr<!rec_anon2E0>`, an
anonymous record with one field per capture. `[&]` stores a pointer to the captured
local, `[=]` a copy:

```mlir
%f = cir.alloca "ref.tmp0" align(8) : !cir.ptr<!rec_anon2E0>
%m = cir.get_member %f[0] {name = "x"} : !cir.ptr<!rec_anon2E0> -> !cir.ptr<!cir.ptr<!rec_VmemRef...>>
cir.store align(8) %x.addr, %m : ...
```

`operator()` is a separate `cir.func lambda internal private @_ZZ<kernel>ENK3$_0clE...`
taking the closure as `this`, and reads each capture back through `cir.get_member`.
After tpu-opt inlines it, the captured locals are still not promotable (their address
sits in the closure), so pass 1 forwards each field's single store to the field's loads
and deletes the closure; then mem2reg runs again.

The block in `run_scoped` (`{ body(intrin::scoped_alloc<Refs>()...); }`) is a
`cir.scope` holding the `scoped_alloc` calls and the call of `operator()`. A helper whose
`return` sits inside a `cir.scope` (e.g. under `if constexpr`) gets
`cir.return` in the scope plus a trailing `cir.trap`, which the inliner refuses; hence
two `enable_if` overloads of `run_scoped` instead of `if constexpr`.

Assigning one `VmemRef` variable to another calls the implicit copy assignment, which
CIR emits inside `cir.try` (nothrow), so tpu-opt cannot inline it: refs can be
initialized and passed, not reassigned.

## Not supported / gotchas

* `SmemRef` has no access intrinsics yet (type only). DMA intrinsics are declared but
  not lowered.
* A function *declaration* `void f(VmemRef<float, 8, 100>);` does not instantiate the
  type, so the shape static_asserts only fire on definitions or uses (every kernel is a
  definition, so this is fine in practice).
* `matmul` needs explicit `<M, K, N>`: a flat Tile does not carry its 2-D shape. Tiles
  with the same element count (16x256 vs 32x128) are the same C++ type; only
  `load`/`store`/`full`/`matmul` template args fix the 2-D shape.
* `ConstantMatrixType` (`-fenable-matrix`, `matrix_type(M, N)`) also maps to CIR
  (`cir::MatrixType`) and would keep the 2-D shape in the type; a possible v1 Tile.
