# Execution plans (`tuda::plan`)

A model is a list of stages that depend on each other. How those stages reach
the device is a separate decision: how many go into one executable, how many
dispatches may be queued, and which weights stay in HBM. `tuda::plan` keeps the
two apart, so that a schedule can be changed, checked and measured without
touching the model code.

| Piece | Header | Role |
| --- | --- | --- |
| `Program` | `tuda/runtime/plan.h` | Stages, inputs, weight units and outputs. A stage is the smallest unit that can be dispatched alone, usually one block. |
| `Plan` | `tuda/runtime/plan.h` | Contiguous segments of stages, a queue depth, the number of resident weight units and how many others to prefetch. |
| `Lower` | `tuda/runtime/plan.h` | One StableHLO module per distinct segment, plus when to load, run and free. Text only. |
| `Executor` | `tuda/runtime/plan_executor.h` | Compiles and runs a plan through PJRT. |
| `Tune` | `tuda/runtime/plan_tuner.h` | Measures several plans in one process and picks one. |

```cpp
#include <tuda/runtime/plan_executor.h>
namespace plan = tuda::plan;

plan::Program p("decoder");
int block = p.AddKind("block", EmitBlock, "block_group");  // adds one block to a Graph
int x = p.Input("tensor<4096x5376xbf16>");
for (int l = 0; l < layers; ++l) {
  std::vector<int> operands{x};
  for (int w : p.Weights(block_weight_types)) operands.push_back(w);
  x = p.Stage(block, operands)[0];
}
p.Output(x);

plan::WeightStore weights(load_layer);  // int layer -> its device buffers
plan::Executor exe(client, p, plan::MakePlan(p, /*group=*/4, /*resident_units=*/20, /*inflight=*/2),
                   &weights);
auto outputs = exe.Run({&x0});
```

## What the lowering does

- **Partition.** `MakePlan` groups whole runs of equal stages with resident
  weights. Any other list of contiguous segments that covers the program is
  also a valid `Plan`. Stages are never reordered.
- **Module sharing.** Segments with the same stage kinds, wiring, types and
  outputs use one executable. 48 equal layers in groups of 4 compile once.
- **Lifetime.** Each step lists the results, inputs and streamed weights that
  nothing reads later. The executor drops those handles right after dispatch.
- **Checks.** Gaps, overlaps, dead stages, type mismatches and a donated input
  that is still needed are errors before anything is compiled.

## Queue depth is not grouping

`inflight = 1` waits for each segment before the next one is submitted. That
wait is not needed for correctness: PJRT returns output handles at submission
(`Execution::TakeOutputs`) and runs the dependent execution after its producer.
With `inflight = N` the host waits only for the oldest of N queued segments.

This works for streamed weights too, where grouping would need several layers
in HBM at once. The cost is memory: at most N dispatched segments plus the
prefetched units hold their streamed weights, and each queued segment keeps its
results. A graph pays as well, through the temporaries that XLA allocates for
it. Peak device memory of the synthetic H3 stack below, 1828 live rows, all
eight blocks resident:

| Attention | blocking | queue 2 | queue 4 | queue 8 | 8 per graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| varlen | 13.6 MiB | 14.6 MiB | 16.6 MiB | 20.6 MiB | 20.3 MiB |
| routed | 14.3 MiB | 15.3 MiB | 17.3 MiB | 21.3 MiB | 25.7 MiB |

There a queue of 2 ran as fast as the full graph. Start with 2. At
`inflight = 1` and `prefetch = 1` the peak equals that of the previous hand-written loop, byte for
byte, in all ten configurations tried.

## Measured on v5e-1

One Colab TPU v5e-1, libtpu 0.0.55, 2026-12-22. Speedup over blocking after every
stage, median of five processes with 12 interleaved rounds each. The chain is
`Q = attention(Q, K, V)` eight times on BF16 `[1, 2, S, 128]`.

| S | blocking | 1 per graph, 4 queued | 2 per graph, 4 queued | 4 per graph, 2 queued | 8 per graph |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 1402 µs | 2.17× | 3.84× | 6.77× | **7.06×** |
| 512 | 1492 µs | 2.31× | 3.88× | **5.46×** | 5.17× |
| 1024 | 1881 µs | 2.61× | **3.67×** | 3.51× | 3.28× |
| 2048 | 2853 µs | **2.01×** | 1.97× | 1.96× | 1.97× |

A comparison of one graph against blocking calls therefore mixes two effects.
At S=2048 all of the gain comes from not waiting. At S=256 the graph is worth
another 3.3× on top. In between, a short queue of small graphs beats the
single full graph. These are effective wall-clock differences; they do not
separate host, PJRT and device time.

The synthetic eight-block H3 stack (hidden 256, 4 heads, FFN 512), two processes:

| Live rows / bucket | Attention | Resident | blocking | queue 2 | best grouped plan |
| ---: | --- | ---: | ---: | ---: | --- |
| 44 / 256 | varlen | 8 of 8 | 1770 µs | 1.6–1.8× | 4.1–4.3× (4 per graph, queue 2) |
| 44 / 256 | varlen | 0 of 8 | 3019 µs | 1.1× | — |
| 1828 / 2048 | varlen | 8 of 8 | 4930 µs | 1.5–1.6× | 1.5–1.6× |
| 1828 / 2048 | routed | 8 of 8 | 4279 µs | 1.6× | 1.6× |
| 1828 / 2048 | varlen | 0 of 8 | 5533 µs | 1.5× | — |
| 1828 / 2048 | routed | 0 of 8 | 4891 µs | 1.5× | — |

### The 50-layer checkpoint

These small blocks do not predict the real model. The pruned INT8 Ref2VA
checkpoint (21 GB, 50 blocks, about 390 MB each) ran on the same kind of
machine with noise latents and random prompt embeddings:

| Live rows / bucket | Attention | Resident | blocking | queue 2 | prefetch 2 | prefetch 4 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3776 / 4096 | varlen | 0 of 50 | 3.10 s | 1.00× | 1.23× | **1.53×** |
| 3776 / 4096 | varlen | 20 of 50 | 2.09 s | 1.01× | 1.24× | **1.48×** |
| 29216 / 32768 | varlen | 0 of 50 | 12.9 s | 1.00× | — | — |
| 29216 / 32768 | routed | 0 of 50 | 8.14 s | 1.00× | 0.99× | — |

Neither a queue nor grouping matters here: a host wait is small next to a block.
At 4096 rows a block computes for about 13 ms but takes 61 ms to load, 33 ms to
read and reorder and 28 ms to upload, one after the other. Loading several
blocks at once (`prefetch`) is what helps. At 32768 rows the computation
dominates and no schedule changes much. Each extra prefetched block adds its
size to the peak: 0.46 GiB at 1, 0.82 at 2, 1.55 at 4 with nothing resident.
At 4096 rows, queueing on top of `prefetch 2` was slower. `tuda-engine h3`
therefore prefetches 4 blocks by default. `Plan::prefetch` itself defaults to 1,
since a loader must be written for overlapping calls.

Weights must be in the page cache. The first pass read them from the VM's disk
at 0.1 GB/s and took minutes. Outputs were identical for all schedules and for
the previous engine. One step at 1066 live rows agrees with the NumPy reference
to 0.7% (video) and 0.5% (audio) relative L2 over all 50 layers.

## Tuning

```sh
# Eight dependent attention calls (bundle from engine/bench/dispatch.md)
tuda-engine attn --kind dense --bundle DIR --tune-plan --chain 8 --inflight 8
# Independent single-call requests, up to 32 at a time, with a latency limit
tuda-engine attn --kind dense --bundle DIR --tune-plan --chain 1 --async-depth 32 --iters 64 --max-p95-us 400
# The H3 stack with real weights and inputs; streams what --resident leaves out
tuda-engine h3 --bundle DIR --weights W --inputs I --resident 20 --tune-plan --inflight 1 --prefetch 4 \
  --iters 1 --rounds 4 --warmup 0
```

The last output line is JSON. Every plan must reproduce the bytes of the
blocking single-stage plan, up to the live length for padded buckets. Plans
take turns in every round and are compared to the baseline of the same round.
The tuner takes the **simplest plan within 5% of the fastest**. Simplest means
the fewest stages in flight (group × queue × window), which is roughly what a
plan costs in memory and latency, then the smallest group, which compiles
least. It leaves the baseline only for a gain of at least 5%. The choice is then
fixed and measured again; `confirmed` says whether it was still faster and
within the latency limit. A plan that fails or runs out of memory is reported
and skipped.

`p95_us` is what the host observes from submission to `Wait`. With several
independent runs it includes queueing.

Rounds within one process do not capture differences between processes. Use
[`tune_dispatch.py`](../engine/bench/dispatch.md#choosing-a-plan) to repeat the
search and replay it in fresh processes. No tuning run changes a default. Apply
a result with `--group-layers`, `--inflight` and `--prefetch`.

## Limits

- One device, one program at a time, a fixed stage order.
- Resident weights are a prefix of the weight units.
- `Tune` compares outputs exactly. It cannot rank plans that change numerics.
- Kernels may leave rows past the live length unwritten, and what those rows
  hold depends on the plan. Grouped and ungrouped H3 varlen stacks differ
  there and are equal in every live row. Mask or ignore padding.
- Dense attention chains and H3 use this API. Z-Image, Wan and the DiT block
  still build one graph.
