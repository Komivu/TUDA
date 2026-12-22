// tuda::emit_pipeline: a software pipeline inside one kernel invocation
// (Pallas pltpu.emit_pipeline), for one or two inputs and one output in
// HBM (tuda::AnyRef), tiled into blocks of BM rows (block i covers rows
// [i * BM, (i + 1) * BM), the index map `lambda i: (i, 0)`).
//
//   tuda::emit_pipeline<Grid, BM, NBuf>(x, o, [&](auto v) { return v + 1.0f; });
//   tuda::emit_pipeline<Grid, BM, 3, 2>(x, y, o, [](auto a, auto b) { return a + b; });
//
// Each input gets 2 to 7 VMEM buffers (NBuf - 1 blocks fetched ahead), the
// output two. All operands have the same shape and element type; the body
// maps one Tile per input to one output Tile. No partial row blocks.
//
// Unary case: the same structure Pallas emits (pallas/mosaic/pipeline.py): a
// tpu.region with the buffers and DMA semaphore arrays, NBuf - 1 prologue
// copies, an scf.for over the grid that carries five counters (input copy
// slot, input wait slot, output copy slot, output wait slot, block index),
// and a final wait for the last output copy, with the same trace scopes.
#ifndef TUDA_PIPELINE_H
#define TUDA_PIPELINE_H

#include "tuda/intrin.h"

#include <utility>

namespace tuda {
namespace detail {

// The prologue's trace scope names need a string literal each.
template <int K> struct ep_init_trace;
#define TUDA_EP_INIT_TRACE_(K)                                                 \
  template <> struct ep_init_trace<K> {                                        \
    static void start() { TUDA_TRACE_START("ep_initialize_" #K, 10); }         \
  };
TUDA_EP_INIT_TRACE_(0)
TUDA_EP_INIT_TRACE_(1)
TUDA_EP_INIT_TRACE_(2)
TUDA_EP_INIT_TRACE_(3)
TUDA_EP_INIT_TRACE_(4)
TUDA_EP_INIT_TRACE_(5)
TUDA_EP_INIT_TRACE_(6)
#undef TUDA_EP_INIT_TRACE_

// The next / previous block index, wrapping around the grid.
template <int G> inline int ep_next(int c) {
  int n = c + 1;
  return n == G ? 0 : n;
}
template <int G> inline int ep_prev(int c) {
  int p = c - 1;
  return p == -1 ? G - 1 : p;
}

// Fetch block k of x into buffer slot k (prologue copy k).
template <int K, int BM, int N, class X, class B, class S>
inline void ep_prologue_copy(X x, B buf, S sems) {
  ep_init_trace<K>::start();
  auto ds = at(sems, K);
  auto dst = at(buf, K);
  dma_start(slice<BM, N>(x, K * BM, 0), dst, ds);
  trace_stop();
}

template <int BM, int N, class X, class B, class S, int... K>
inline void ep_prologue(X x, B buf, S sems, std::integer_sequence<int, K...>) {
  (ep_prologue_copy<K, BM, N>(x, buf, sems), ...);
}

// The block index NBuf - 1 steps ahead of `next` (which is one step ahead).
template <int G, int Steps> struct ep_ahead {
  static int get(int c) { return ep_ahead<G, Steps - 1>::get(ep_next<G>(c)); }
};
template <int G> struct ep_ahead<G, 0> {
  static int get(int c) { return c; }
};

} // namespace detail

template <int G, int BM, int NBuf, class T, int M, int N, class F>
inline void emit_pipeline(AnyRef<T, M, N> x, AnyRef<T, M, N> o, F &&body) {
  static_assert(NBuf >= 2 && NBuf <= 7,
                "TUDA: emit_pipeline supports 2 to 7 input buffers");
  static_assert(G >= NBuf - 1 && G * BM == M,
                "TUDA: emit_pipeline needs Grid * BM == rows and Grid >= "
                "NBuf - 1");
  using InBuf = VmemRef<T, NBuf, BM, N>;
  using OutBuf = VmemRef<T, 2, BM, N>;
  run_scoped<InBuf, DmaSemArray<NBuf>, OutBuf, DmaSemArray<2>>(
      [&](InBuf ib, DmaSemArray<NBuf> is, OutBuf ob, DmaSemArray<2> os) {
        detail::ep_prologue<BM, N>(x, ib, is,
                                   std::make_integer_sequence<int, NBuf - 1>{});
        int in_copy = NBuf - 1;
        int in_wait = 0;
        int out_copy = 0;
        int out_wait = 0;
        int cur = 0;
        for (int s = 0; s < G; ++s) {
          bool first = s == 0;
          bool last = s == G - 1;
          int nxt = detail::ep_next<G>(cur);
          int prv = detail::ep_prev<G>(cur);
          // The block NBuf - 1 steps ahead and the one before it.
          int f_prev = detail::ep_ahead<G, NBuf - 2>::get(cur);
          int f = detail::ep_next<G>(f_prev);
          bool fetch = f_prev != f && s < G - (NBuf - 1);
          if (fetch) {
            TUDA_TRACE_START("ep_copy_in", 10);
            unsigned slot = static_cast<unsigned>(in_copy) % NBuf;
            int row = f * BM;
            auto ds = at(is, slot);
            auto dst = at(ib, slot);
            dma_start(slice<BM, N>(x, row, 0), dst, ds);
            trace_stop();
          }
          int in_copy1 = in_copy + 1;
          in_copy = fetch ? in_copy1 : in_copy;
          bool wait_in = (cur != prv || first) && s >= 0;
          if (wait_in) {
            TUDA_TRACE_START("ep_wait_in", 10);
            int row = cur * BM;
            unsigned slot = static_cast<unsigned>(in_wait) % NBuf;
            auto ds = at(is, slot);
            auto dst = at(ib, slot);
            dma_wait(slice<BM, N>(x, row, 0), dst, ds);
            trace_stop();
          }
          unsigned rs = static_cast<unsigned>(in_wait) % NBuf;
          unsigned ws = static_cast<unsigned>(out_copy) % 2u;
          TUDA_TRACE_START("ep_run_kernel", 10);
          auto v = load<BM, N>(ib, rs, 0, 0);
          store<BM, N>(ob, body(v), ws, 0, 0);
          trace_stop();
          bool copy_out = cur != nxt || last;
          if (copy_out) {
            TUDA_TRACE_START("ep_copy_out", 10);
            unsigned slot = static_cast<unsigned>(out_copy) % 2u;
            int row = cur * BM;
            auto ds = at(os, slot);
            auto dst = slice<BM, N>(o, row, 0);
            dma_start(at(ob, slot), dst, ds);
            trace_stop();
          }
          int out_copy1 = out_copy + 1;
          out_copy = copy_out ? out_copy1 : out_copy;
          bool wait_out = cur != prv && s >= 1;
          if (wait_out) {
            TUDA_TRACE_START("ep_wait_out", 10);
            unsigned slot = static_cast<unsigned>(out_wait) % 2u;
            int row = prv * BM;
            auto ds = at(os, slot);
            auto dst = slice<BM, N>(o, row, 0);
            dma_wait(at(ob, slot), dst, ds);
            trace_stop();
          }
          int out_wait1 = out_wait + 1;
          out_wait = wait_out ? out_wait1 : out_wait;
          int in_wait1 = in_wait + 1;
          in_wait = copy_out ? in_wait1 : in_wait;
          cur = nxt;
        }
        // Wait for the last output copy.
        int prv = detail::ep_prev<G>(cur);
        TUDA_TRACE_START("ep_finalize_0", 10);
        unsigned slot = static_cast<unsigned>(out_wait) % 2u;
        int row = prv * BM;
        auto ds = at(os, slot);
        auto dst = slice<BM, N>(o, row, 0);
        dma_wait(at(ob, slot), dst, ds);
        trace_stop();
      });
}

namespace detail {

// The zip pipeline consumes one block from each input per step. Its prologue
// has already queued [0, Slots - 1). The next prefetch uses the slot vacated
// by the previous step, independently for each input.
template <int G, int Slots, int BM, int N, class T, int M>
inline void ep_prefetch(AnyRef<T, M, N> src, VmemRef<T, Slots, BM, N> buf,
                        DmaSemArray<Slots> sems, int step) {
  int next = step + (Slots - 1);
  if (next < G) {
    int slot = static_cast<unsigned>(next) % Slots;
    dma_start(slice<BM, N>(src, next * BM, 0), at(buf, slot), at(sems, slot));
  }
}

template <int BM, int N, class T, int M>
inline void ep_wait_output(VmemRef<T, 2, BM, N> buf, AnyRef<T, M, N> dst,
                           DmaSemArray<2> sems, int step) {
  int slot = step & 1;
  dma_wait(at(buf, slot), slice<BM, N>(dst, step * BM, 0), at(sems, slot));
}

} // namespace detail

// Zip corresponding row blocks. YBuf defaults to XBuf; unequal depths let
// callers trade each input's prefetch distance against available VMEM.
template <int G, int BM, int XBuf, int YBuf = XBuf, class T, int M, int N, class F>
inline void emit_pipeline(AnyRef<T, M, N> x, AnyRef<T, M, N> y,
                          AnyRef<T, M, N> o, F &&body) {
  static_assert(XBuf >= 2 && XBuf <= 7 && YBuf >= 2 && YBuf <= 7,
                "TUDA: emit_pipeline supports 2 to 7 buffers per input");
  static_assert(G * BM == M && G >= XBuf - 1 && G >= YBuf - 1,
                "TUDA: emit_pipeline needs Grid * BM == rows and Grid >= "
                "each input buffer count minus one");
  using X = VmemRef<T, XBuf, BM, N>;
  using Y = VmemRef<T, YBuf, BM, N>;
  using Out = VmemRef<T, 2, BM, N>;
  run_scoped<X, DmaSemArray<XBuf>, Y, DmaSemArray<YBuf>, Out, DmaSemArray<2>>(
      [&](X xb, DmaSemArray<XBuf> xs, Y yb, DmaSemArray<YBuf> ys, Out ob,
          DmaSemArray<2> os) {
        detail::ep_prologue<BM, N>(x, xb, xs,
                                   std::make_integer_sequence<int, XBuf - 1>{});
        detail::ep_prologue<BM, N>(y, yb, ys,
                                   std::make_integer_sequence<int, YBuf - 1>{});
        for (int s = 0; s < G; ++s) {
          detail::ep_prefetch<G>(x, xb, xs, s);
          detail::ep_prefetch<G>(y, yb, ys, s);
          int xi = static_cast<unsigned>(s) % XBuf;
          int yi = static_cast<unsigned>(s) % YBuf;
          int oi = s & 1;
          dma_wait(slice<BM, N>(x, s * BM, 0), at(xb, xi), at(xs, xi));
          dma_wait(slice<BM, N>(y, s * BM, 0), at(yb, yi), at(ys, yi));
          auto a = load<BM, N>(xb, xi, 0, 0);
          auto b = load<BM, N>(yb, yi, 0, 0);
          store<BM, N>(ob, body(a, b), oi, 0, 0);
          dma_start(at(ob, oi), slice<BM, N>(o, s * BM, 0), at(os, oi));
          // Retire the previous output before its slot is reused at s + 1.
          if (s > 0)
            detail::ep_wait_output(ob, o, os, s - 1);
        }
        detail::ep_wait_output(ob, o, os, G - 1);
      });
}

} // namespace tuda

#endif // TUDA_PIPELINE_H
