// Legal TUDA code: must compile cleanly (device mode, and types-only in host
// mode with -DTUDA_HOST_COMPILE).
#include <tuda/tuda.h>

using namespace tuda;

// Tuning declarations (tuda/tune.h): plain checks in a normal compile.
#define TUNE_S 4096
#define TUNE_BQ 1024
#define TUNE_NQ 4
TUDA_TUNABLE(TUNE_BQ, 256, 512, 1024);
TUDA_TUNE_REQUIRE(TUNE_S % TUNE_BQ == 0);
TUDA_TUNE_SET(TUNE_NQ, TUNE_S / TUNE_BQ);

// Sublane packing rule.
static_assert(sublane_tile_v<float> == 8, "");
static_assert(sublane_tile_v<std::int32_t> == 8, "");
static_assert(sublane_tile_v<bf16> == 16, "");
static_assert(sublane_tile_v<std::int8_t> == 32, "");

// Legal block shapes for every element width.
static_assert(sizeof(VmemRef<float, 8, 128>) == sizeof(void *), "");
static_assert(sizeof(VmemRef<std::int32_t, 64, 256>) == sizeof(void *), "");
static_assert(sizeof(VmemRef<bf16, 16, 128>) == sizeof(void *), "");
static_assert(sizeof(VmemRef<std::int8_t, 32, 512>) == sizeof(void *), "");
static_assert(sizeof(SmemRef<std::int32_t, 16>) == sizeof(void *), "");

// Tiles are flat vectors of M*N elements.
static_assert(sizeof(Tile<float, 8, 128>) == 8 * 128 * sizeof(float), "");
static_assert(is_tile_v<Tile<bf16, 16, 256>, bf16, 16, 256>, "");
static_assert(!is_tile_v<Tile<bf16, 16, 256>, bf16, 32, 128> ||
                  sizeof(Tile<bf16, 16, 256>) == sizeof(Tile<bf16, 32, 128>),
              "same element count is indistinguishable by design");
static_assert(!is_tile_v<int, float, 8, 128>, "");

// Kernel attribute validation.
static_assert(detail::check_kernel_attrs({"grid=4", "semantics=parallel",
                                          "index_map=i,0;i,0;i,0"}) ==
                  detail::KernelAttrError::None,
              "");
static_assert(detail::check_kernel_attrs({"grid=2x3x4", "core=tc",
                                          "semantics=parallel,arbitrary,"
                                          "arbitrary",
                                          "index_map=i,k;0,j;i,j"}) ==
                  detail::KernelAttrError::None,
              "");
static_assert(detail::check_kernel_attrs({"grid=4", "scratch=2"}) ==
                  detail::KernelAttrError::None,
              "");

// TUDA_GLOBAL template spelling, read back as TUDA_KERNEL strings.
constexpr bool spelled_as(std::string_view spelled,
                          std::initializer_list<std::string_view> want) {
  detail::KernelAttrs a = detail::to_kernel_attrs(spelled);
  if (a.error != detail::SpellingError::None ||
      a.count != static_cast<int>(want.size()))
    return false;
  int n = 0;
  for (std::string_view w : want)
    if (a.attr(n++) != w)
      return false;
  return true;
}
static_assert(spelled_as("template:tuda::grid<2, 2>, tuda::semantics<"
                         "tuda::parallel, tuda::arbitrary>, tuda::alias<0, 0>",
                         {"grid=2x2", "semantics=parallel,arbitrary",
                          "alias=0:0"}),
              "");
static_assert(spelled_as("::tuda::grid<4, tuda::dyn>, prefetch<1>, scratch<2>, "
                         "synchronous<0, 3>, alias<0, 1>, alias<2, 0>, core_tc",
                         {"grid=4x?", "prefetch=1", "scratch=2",
                          "synchronous=0,3", "alias=0:1,2:0", "core=tc"}),
              "");
static_assert(spelled_as("tuda::no_grid", {"grid=none"}), "");
static_assert(detail::to_kernel_attrs("tuda::grid<N / 2>").error ==
                  detail::SpellingError::NotLiteral,
              "");
static_assert(detail::to_kernel_attrs("tuda::grid<kN>").error ==
                  detail::SpellingError::NotLiteral,
              "");
static_assert(detail::to_kernel_attrs("tuda::blocks<4>").error ==
                  detail::SpellingError::UnknownItem,
              "");
static_assert(detail::to_kernel_attrs("alias<0, 0>, grid<4>, alias<1, 1>")
                      .error == detail::SpellingError::AliasApart,
              "");
static_assert(detail::check_template_spelling(
                  "template:tuda::grid<4, 2>, tuda::semantics<tuda::parallel>") ==
                  detail::KernelAttrError::BadSemantics,
              "");
static_assert(detail::kernel_attr_items<grid<4>, semantics<parallel>,
                                        alias<0, 0>, no_grid, core_tc>(),
              "");
static_assert(detail::kernel_attr_items<
                  grid<2, 2>, semantics<core_parallel, subcore_parallel>>(),
              "");
static_assert(spelled_as(
                  "tuda::grid<2, 2>, tuda::semantics<tuda::core_parallel, "
                  "tuda::subcore_parallel>",
                  {"grid=2x2", "semantics=core_parallel,subcore_parallel"}),
              "");
static_assert(detail::check_kernel_attrs(
                  {"grid=2x2", "semantics=core_parallel,subcore_parallel"}) ==
                  detail::KernelAttrError::None,
              "");
static_assert(spelled_as(
                  "tuda::grid<4>, tuda::operand<float, 32, 128>, "
                  "tuda::operand<int32_t>, tuda::operand<tuda::bf16, 8, 128>, "
                  "tuda::result<float, 32, 128>",
                  {"grid=4", "operands=f32[32,128];s32[];bf16[8,128]",
                   "results=f32[32,128]"}),
              "");
static_assert(detail::check_template_spelling(
                  "template:tuda::grid<4>, tuda::operand<float, 32, 128>, "
                  "tuda::result<float, 32, 128>") ==
                  detail::KernelAttrError::None,
              "");
static_assert(detail::to_kernel_attrs(
                  "tuda::operand<float, 4>, tuda::grid<4>, tuda::operand<float, 4>")
                      .error == detail::SpellingError::OperandsApart,
              "");
static_assert(detail::check_kernel_attrs({"grid=4", "operands=bad"}) ==
                  detail::KernelAttrError::BadOperands,
              "");
static_assert(!detail::kernel_attr_items<grid<4>, int>(), "");

#if TUDA_DEVICE_COMPILE
TUDA_GLOBAL(tuda::grid<4>, tuda::semantics<tuda::parallel>,
            tuda::operand<float, 32, 128>, tuda::result<float, 32, 128>)
void pos_global_add(Window<VmemRef<float, 8, 128>, i, 0> x,
                    Window<VmemRef<float, 8, 128>, i, 0> z) {
  store(z, load(x) * 2.0f);
}

TUDA_KERNEL("grid=4", "semantics=parallel", "index_map=i,0;i,0;i,0")
void pos_add(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> y,
             VmemRef<float, 8, 128> z) {
  store(z, load(x) + load(y) * 2.0f);
}

TUDA_KERNEL("grid=2x2", "semantics=parallel,arbitrary",
            "index_map=i,j;i,j")
void pos_control_flow(VmemRef<std::int32_t, 8, 128> x,
                      VmemRef<std::int32_t, 8, 128> o) {
  Tile<std::int32_t, 8, 128> acc = load(x);
  for (int r = 0; r < num_programs<1>(); r += 1)
    acc = acc + r;
  if (program_id<0>() == 0)
    acc = acc * 2;
  store(o, acc);
}

TUDA_KERNEL("grid=1", "index_map=0,0;0,0;0,0")
void pos_matmul_i8(VmemRef<std::int8_t, 32, 128> a,
                   VmemRef<std::int8_t, 128, 128> b,
                   VmemRef<std::int32_t, 32, 128> c) {
  Tile<std::int32_t, 32, 128> acc = full<std::int32_t, 32, 128>(0);
  store(c, matmul<32, 128, 128>(load(a), load(b), acc));
}

TUDA_KERNEL("grid=1", "index_map=0,0;0,0;0,0")
void pos_matmul_f32(VmemRef<float, 8, 128> a, VmemRef<float, 128, 256> b,
                    VmemRef<float, 8, 256> c) {
  store(c, intrin::matmul<8, 128, 256>(load(a), load(b), load(c)));
}

TUDA_KERNEL("grid=2x4", "semantics=parallel,arbitrary", "index_map=i,0;i,0",
            "scratch=2")
void pos_scratch(VmemRef<float, 8, 128> x, VmemRef<float, 8, 128> o,
                 VmemRef<float, 8, 128> acc, SmemRef<std::int32_t, 4>) {
  if (program_id<1>() == 0)
    store(acc, full<float, 8, 128>(0.0f));
  store(acc, load(acc) + run_scoped<VmemRef<float, 8, 128>>(
                             [&](VmemRef<float, 8, 128> tmp) {
                               store(tmp, load(x));
                               return load(tmp);
                             }));
  run_scoped<VmemRef<float, 8, 128>, SmemRef<std::int32_t, 8>>(
      [&](VmemRef<float, 8, 128> t, SmemRef<std::int32_t, 8>) {
        store(t, load(acc));
        store(o, load(t));
      });
}

TUDA_GLOBAL(no_grid, scratch<2>)
void pos_remote(VmemRef<float, 16, 128> x, VmemRef<float, 16, 128> o,
                DmaSemArray<2> sends, DmaSemArray<2> recvs) {
  int peer = 1 - device_id();
  RemoteDma first{x.slice<8, 128>(0, 0), o.slice<8, 128>(0, 0),
                  sends[0], recvs[0], peer};
  RemoteDma second{x.slice<8, 128>(8, 0), o.slice<8, 128>(8, 0),
                   sends[1], recvs[1], peer};
  first.start();
  second.start();
  first.wait_send();
  second.wait();
  first.wait_recv();
}

#define POS_GRID_N 4
TUDA_GLOBAL(grid<POS_GRID_N>, semantics<parallel>, scratch<2>)
void pos_modern_api(SmemRef<std::int32_t, 4> meta,
                    Window<VmemRef<bf16, 16, 128>, i, 0> x,
                    AnyRef<bf16, 32, 128> w,
                    Window<VmemRef<bf16, 16, 128>, i, 0> o,
                    VmemRef<bf16, 2, 16, 128> wb, DmaSemArray<2> sem) {
  int idx = meta[0];
  auto xf = astype<float>(x.load());
  auto col = row_max_col<16, 128>(xf);
  auto row = load<1, 128>(x, 0, 0);
  auto y = xf * broadcast_cols<128>(col) + astype<float>(broadcast_rows<16>(row));
  auto z = matmul_nt<16, 128, 16>(astype<bf16>(y), astype<bf16>(y));
  (void)z;
  dma_start(w.slice<16, 128>(idx, 0), wb[0], sem[0]);
  dma_wait(w.slice<16, 128>(idx, 0), wb[0], sem[0]);
  auto sub = wb.at<16, 128>(0, 0, 0);
  (void)sub;
  auto mask3 = iota<1, 16, 128, 1>() >= 0;
  wb.store_masked<1, 16, 128>(reshape<1, 16, 128>(wb[0].load()), mask3, 0, 0, 0);
  o.store(wb[0].load());
}
#endif
