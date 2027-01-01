# C++ in kernels

A kernel has no stack, heap or call stack: every call is inlined and every local
becomes registers. Within that, ordinary C++17 works.
[test/frontend/cxx](../test/frontend/cxx) holds one small kernel per feature, each
compared with the host compiler, and one per limit with its error message
(`unsupported.cpp`).

- Control flow: `if`, `for`, range-based `for`, `while`, `do`, `break`,
  `continue`, `switch` (shared labels and fall-through), `goto` (also into nested
  blocks and out of `tuda::run_scoped`) and early `return`. Not: `goto` into a
  `switch` case or a `for` condition or step, statements of a `switch` outside
  its cases, `for` loops with destructors in the header, exceptions.
- Locals: numbers, Tiles and refs, structs and classes (members, inheritance,
  operators, destructors), C arrays, `std::array`, `std::pair`, `std::tuple`,
  references and pointers into locals, lambdas. Not: bit-fields, variable-length
  arrays, arrays above 8192 elements.
- An array index may be a run-time value. A loop with a constant trip count is
  unrolled when its variable indexes an array (up to 1024 iterations and about
  16,000 operations); otherwise the access compares the index with every element
  it can reach. That is fine for small tables and slow for large ones, and more
  than 1024 elements are an error: pass such a table as an operand.
- Constants: `constexpr` and `const` tables, also of structs and of pointers to
  other tables. Not: globals or `static` locals that change.
- Scalars: the TPU computes on 32-bit integers and floats. `short` and `char`
  become 32-bit integers and 64-bit integers pairs of them, with the results C++
  gives; a 64-bit operation costs several instructions, and a division whose
  operands do not fit in 32 bits a loop of 64 steps. There is no `double`: one
  operation on floats that is rounded to float at once works (`x * 0.5`), any
  other is an error (write `0.1f`).
- Math: `std::` and `tuda::` functions with a TPU instruction. `exp`, `log`,
  `pow`, `sin`, division and `sqrt` round as the TPU does, not as the host. `fmod`,
  `asin`, `acos`, `sinh`, `cosh`, `log10` and a few others are errors that name a
  replacement.
- Tiles: the operators, `?:`, `t[k]` to read or assign one element (`k` counts row
  by row), `__builtin_convertvector` and `__builtin_elementwise_*`. Not `++t`; write
  `t += 1`.
- Calls: any function defined in the same translation unit. Not: recursion,
  virtual calls, and function pointers that are only known at run time.
- Grid annotation arguments must use the supported literal spellings.

## Pipelines and remote copies

Two inputs can use different prefetch depths. This kernel streams five pairs
of 8-row tiles through three X slots, two Y slots and two output slots:

```cpp
#include <tuda/tuda.h>
using Matrix = tuda::AnyRef<float, 40, 128>;
TUDA_GLOBAL(tuda::no_grid)
void zip_add(Matrix x, Matrix y, Matrix out) {
  tuda::emit_pipeline<5, 8, 3, 2>(x, y, out, [](auto a, auto b) { return a + b; });
}
```

`RemoteDma` lets a kernel wait for source reuse separately from destination
readiness. See the [semantics and constraints](conventions.md#dma-completion-and-two-input-pipelines).
These features borrow ideas from [TorchTPU Kiln](https://github.com/google-pytorch/torch_tpu/tree/main/csrc/internal/mosaic/kiln)
without depending on it.
