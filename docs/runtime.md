# The C++ runtime

`libtuda_runtime.a` loads `libtpu.so` through the PJRT C API, and compiles and runs
the modules that `tuda-cc` writes. It needs neither Python, JAX nor LLVM. CMake
projects use `find_package(TUDA REQUIRED)` and link `TUDA::runtime`. It runs on one
device.

## One kernel

`tuda-cc` writes the StableHLO module and, with `--header`, a typed C++ header
(`tuda_kernels::NAME`, `tuda_kernels::call::NAME`):

```sh
tuda-cc examples/vector_add/vector_add_kernel.cpp \
  --operand 'f32[32,128]' --operand 'f32[32,128]' --result 'f32[32,128]' \
  -o vector_add.stablehlo.mlir --header vector_add.tuda.h
```

Repeat `-k NAME` to compile several kernels in one run. `--emit cir|mosaic|bytecode`
stops early. [hello_tpu](../examples/hello_tpu) keeps the kernel and `main()` in one file.

## Several kernels in one program

`tuda::runtime::Graph` fuses sequences of TUDA kernels into one PJRT executable with intermediate tensors kept in HBM, buffer donation (`alias=0:0` / `g.Output(v, reuse)` -> `tf.aliasing_output`), and disk executable caching (`Client::CompileCached`):

```cpp
tuda::runtime::Graph g("matmul_add");
auto a = g.Input(tuda_kernels::matmul_bf16.operands[0]);
auto b = g.Input(tuda_kernels::matmul_bf16.operands[1]);
auto r = g.Input(tuda_kernels::add_256.operands[1]);
auto c = tuda_kernels::call::matmul_bf16(g, a, b);
g.Output(tuda_kernels::call::add_256(g, c, r));
auto exe = client.CompileCached(g.ToStableHlo(), cache_dir);
```

Cached programs are loaded without a signature, so use a directory that only you can
write to.

## Shapes that change

Compile once per bucket capacity `S` and pass the live length `n <= S` at run time (`Graph::CeilDiv`, `tuda/runtime/buckets.h`), and mask the padding rows in attention (see [dynamic shapes](dynamic_shapes.md)).

## Asynchronous host dispatch

Use `ExecuteAsync` for independent requests. Combine small dependent kernels in
a `Graph`, or queue them: `TakeOutputs()` returns the output handles before the
execution completes, and a later submission may use them.

```cpp
auto first = exe.ExecuteAsync({&a, &b});
auto second = exe.ExecuteAsync({&c, &d});
// Prepare other work while the TPU runs.
auto results1 = first.Wait();
auto results2 = second.Wait();
```

`Wait()` consumes the execution and returns the same outputs as `Execute()`.
It reports completion errors. Dropping a live handle waits and discards the
result, so keep it alive to overlap work. Never resubmit a donated buffer.

## Execution plans

`tuda::plan` separates the stages of a model from their schedule: how many
stages share an executable, how many dispatches are queued, and which weights
stay in HBM or are prefetched. It shares executables between equal segments and
frees buffers after their last use. `tuda-engine --tune-plan`
compares schedules on the attached device, checks that outputs are identical,
and remeasures its choice. It changes no default.

On a v5e-1, eight dependent attention calls ran 2.0× (S=2048) to 7.1× (S=256)
faster than with a host wait after each call. At S=2048 a queue alone gives the
whole gain, at S=256 one graph gives most of it, and at S=512 and S=1024 a short
queue of small graphs is fastest. On the real 50-layer H3 checkpoint loading the
streamed weights dominates instead: loading four blocks at once, now the default,
cut a 4096-row step from 3.26 s to 2.17 s. See the [plan API, measurements and limits](tuda-plan.md),
[dispatch benchmarks](../engine/bench/dispatch.md) and
[H3 grouping and queueing](../engine/h3/README.md#grouping-resident-layers).
