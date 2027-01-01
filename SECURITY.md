# Security

Please report vulnerabilities privately, through **Security → Report a vulnerability** on
[GitHub](https://github.com/Komivu/TUDA/security). Only the latest release gets fixes.

TUDA trusts its inputs in these places. Treat such files like executables:

- **Compiled kernels** (`.mlir`, serialized Mosaic). `tuda_torch.load` checks the wrapper, not
  what the kernel does.
- **Caches of compiled programs** (`CompileCached`, the JIT cache). They are loaded into
  `libtpu` without a signature. Use a directory that only you can write to, not one in `/tmp`
  on a shared machine.
- **Kernel sources and tuning specs.** Compiling runs a C++ compiler with the flags given,
  and a spec's `verify_cmd` is a shell command.
