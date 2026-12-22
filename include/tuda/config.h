// TUDA frontend: compiler detection, compile mode and hardware limits.
//
// Two-compile model
// -----------------
// A TUDA kernel source file (e.g. vector_add_kernel.cpp) is compiled exactly
// once, by the *device compile*:
//
//   clang++ -std=c++17 -O0 -target x86_64-unknown-linux-gnu -fclangir
//           -emit-cir -Xclang -fno-clangir-call-conv-lowering -ffp-contract=off
//           -I include kernel.cpp -o kernel.cir    (then tpu-opt, packer)
// (docs/cir-findings.md explains each flag.)
//
// The *host compile* is the ordinary build of the host program. It never
// includes kernel sources; it loads the packed StableHLO artifact and runs it
// through PJRT (see runtime/). Host code may include <tuda/tuda.h> for the
// types (VmemRef, Tile, ...), but must define TUDA_HOST_COMPILE so that any
// accidental call to a device intrinsic fails at compile time with a readable
// message instead of an undefined-symbol link error.
//
// Device mode (the default) declares intrinsics without definitions: the
// ClangIR pass pipeline pattern-matches calls to them, so there is nothing to
// define and nothing to inline (ClangIR has no inliner).
#ifndef TUDA_CONFIG_H
#define TUDA_CONFIG_H

#if defined(TUDA_HOST_COMPILE) || defined(__TUDA_HOST__)
#define TUDA_DEVICE_COMPILE 0
#else
#define TUDA_DEVICE_COMPILE 1
#endif

// Clang is the only compiler that can produce CIR, and the only one that
// understands ext_vector_type / annotate. GCC is supported for syntax and
// static_assert checking only (Tiles become GCC generic vectors, annotations
// are dropped).
#if defined(__clang__)
#define TUDA_COMPILER_CLANG 1
#define TUDA_ANNOTATE(...) __attribute__((annotate(__VA_ARGS__)))
#define TUDA_HAS_BUILTIN(x) __has_builtin(x)
// An index map written as a function (tuda::Window<Ref, &fn>): `used` makes
// Clang emit an inline function nothing calls, the annotation marks it.
#define TUDA_INDEX_MAP                                                         \
  __attribute__((used, annotate("tpu_index_map"))) inline
#elif defined(__GNUC__)
#define TUDA_COMPILER_CLANG 0
#define TUDA_ANNOTATE(...)
#define TUDA_HAS_BUILTIN(x) 0
#define TUDA_INDEX_MAP __attribute__((used)) inline
#else
#error "TUDA requires Clang (device code) or GCC (syntax checks only)"
#endif

#if __cplusplus < 201703L
#error "TUDA requires C++17 or newer"
#endif

namespace tuda {
namespace hw {

// TPU vreg tile: 8 sublanes x 128 lanes of 32-bit words. Narrower element
// types pack along sublanes (16-bit: 16 rows, 8-bit: 32 rows per tile).
inline constexpr int kLanes = 128;
inline constexpr int kSublanes = 8;

// Upper bound for one VMEM block (window). Conservative default: the scoped
// VMEM limit Mosaic uses on v4/v5 is 16 MiB. Override with -DTUDA_MAX_BLOCK_BYTES.
#ifndef TUDA_MAX_BLOCK_BYTES
#define TUDA_MAX_BLOCK_BYTES (16ll * 1024 * 1024)
#endif
inline constexpr long long kMaxBlockBytes = TUDA_MAX_BLOCK_BYTES;

// Upper bound for one SMEM operand (scalar memory is small).
#ifndef TUDA_MAX_SMEM_BYTES
#define TUDA_MAX_SMEM_BYTES (16ll * 1024)
#endif
inline constexpr long long kMaxSmemBytes = TUDA_MAX_SMEM_BYTES;

} // namespace hw
} // namespace tuda

#endif // TUDA_CONFIG_H
