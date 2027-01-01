# Security

TUDA is a developer tool that runs on code you trust. Please report security problems like
any other bug, in an [issue](https://github.com/Komivu/TUDA/issues).

Treat these files like executables, and only use them from sources you trust:

- **Compiled kernels** (`.mlir`, serialized Mosaic). `tuda_torch.load` checks the wrapper, not
  what the kernel does.
- **Caches of compiled programs** (`CompileCached`, the JIT cache). They are loaded into
  `libtpu` without a signature. Use a directory that only you can write to, not one in `/tmp`
  on a shared machine.
- **Kernel sources and tuning specs.** Compiling runs a C++ compiler with the flags given,
  and a spec's `verify_cmd` is a shell command.
