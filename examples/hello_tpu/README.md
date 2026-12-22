# hello_tpu: single-file TPU C++

`hello_tpu.cpp` defines both the device kernel (`TUDA_GLOBAL` with in-source
`tuda::operand<...>` / `tuda::result<...>` tensor signatures) and the host
`main()` in one flat file with zero `#ifdef`s, compiled like `nvcc`:

```sh
tuda-cc examples/hello_tpu/hello_tpu.cpp -o hello_tpu
TUDA_PJRT_PLUGIN=/path/to/libtpu.so ./hello_tpu
```

This needs the [full compiler build](../../README.md#part-2--full-compiler-linux-x86-64).
The `tuda-cc` of a host-only build has no ClangIR compiler and stops with
`unknown argument '-emit-cir'`. With an SDK installed from the full build
(`/opt/tuda/bin/tuda-cc`), no flags beyond `-o` are needed.
