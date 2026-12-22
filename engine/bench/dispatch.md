# Measuring small-kernel dispatch

Use this benchmark to separate **one blocking call's latency** from
**throughput across independent calls** and the **time for a dependent chain**.
A submission is not a completion. The benchmark drains every execution and
releases its outputs before stopping the clock. It excludes compilation,
host transfers, and correctness checks.

## Reproduce

On a single TPU with the full compiler build and [pinned JAX environment](../../test/tpu/requirements.txt),
run from the project root. Keep the TPU exclusive to this test. Use an empty
bundle directory; do not mix kernels from different builds.

```sh
export JAX_PLATFORMS=tpu
export TUDA_PJRT_PLUGIN="$(python3 -c 'import pathlib, libtpu; print(pathlib.Path(libtpu.__file__).with_name("libtpu.so"))')"
mkdir -p build/dispatch/dense
build/compiler/tuda-cc/tuda-cc engine/flash_attention_dit_kernel.cpp \
  -k flash_attention_dit -DFA_H=2 -DFA_B=1 -DFA_S=256 \
  -DFA_BQ=256 -DFA_BK=256 -DFA_NQ=1 -DFA_NK=1 \
  -DFA_EXP2=0 -DFA_T=0 -DFA_ONES=0 -DFA_NKC=2 \
  --operand 'bf16[1,2,256,128]' --operand 'bf16[1,2,256,128]' \
  --operand 'bf16[1,2,256,128]' --result 'bf16[1,2,256,128]' \
  -Xpack --vmem-limit-bytes -Xpack 104857600 \
  -o build/dispatch/dense/flash_attention_dit.stablehlo.mlir
python3 engine/bench/run_dispatch.py --bundle build/dispatch/dense \
  --warmup 32 --iters 256 --rounds 12 --depth 8 --calls 8 \
  --out build/dispatch/results.json
```

The Python runner loads the **same TUDA StableHLO** that the C++ engine
emits. It is not a comparison with a different Pallas kernel. Each frontend
uses its normal PJRT compilation options. Inputs are nonzero deterministic
BF16 arrays, identical in C++ and Python. `--input-pattern` selects them:

- `walk` (default): each call moves every query one row further through V, at
  constant magnitude. A missing or extra call, or a swapped operand, changes
  the result completely, so the check on a chain covers its wiring and length.
  With one call the runner also checks `mixed` inputs, which use a soft softmax.
- `mixed`: small mixed values. With K and V fixed, repeated attention settles
  near mean(V) after a few calls. A long chain passes the thresholds with the
  wrong number of calls. Do not read its error as the accuracy of eight steps.
- `periodic`: the older period-31 cancellation stress case. For S=1024 only one
  row remains after 33 zero-sum periods of V, so the reference is near zero
  and the relative check can fail with a small absolute error.

The thresholds are the same for all. The JSON reports how far the reference is
from one call fewer and from mean(V) (`counts_calls`).
The Python runner checks the result against NumPy, and the
driver compares the BF16 output fingerprints across C++, JAX, and both
implementations of the chain. C++ `--check-output` also byte-compares one
full outstanding group to a blocking invocation outside the timing window.

## Interpreting the numbers

- `--iters` counts invocations per round. With `--host-calls H` one iteration,
  and so one sample in `median_ms` and `invocations_per_second`, is the whole
  chain of H dispatches. `--async-depth N` submits up to N
  **independent** invocations with read-only inputs, then waits on all of
  them. This is bounded batching, not N simultaneous hardware kernels.
  Larger depth can raise memory pressure and delay the first result.
- `--host-calls H --graph-calls G` executes the recurrence
  `Q = attention(Q, K_input, V)` H × G times, in H blocking dispatches of
  G calls each. Each query depends on the previous result. Increasing G
  at fixed H × G removes host synchronization points, not necessarily
  intermediate HBM traffic or kernel boundaries. H > 1 requires depth 1.
- C++ `median_ms` and `p95_ms` are percentiles of **group elapsed / group
  size**, including a partial final group. At depth 1 they describe one
  invocation; at larger depths they are not request-latency percentiles.
  `median_round_us_per_call` is the median of the round means, each divided
  by the number of attention calls per invocation. Multiply by H × G for
  the corresponding average time per chain. C++ and JAX both report it.
- `--async-depth` defaults to 1 and does not change model inference.
  Graphs with a donated input must use depth 1 in this benchmark.
  For a real dependency chain, see [H3 grouping](../h3/README.md#grouping-resident-layers).

## Comparing dispatch policies

```sh
python3 engine/bench/run_dispatch.py --bundle build/dispatch/dense \
  --compare-window --warmup 32 --iters 256 --rounds 12 --depth 8 --calls 8 \
  --out build/dispatch/sweep.json
```

With `--compare-window`, each async mode interleaves three strategies on
the same PJRT executable and buffers. The top-level row still measures
submit-then-drain groups. Its `sync` and `window` fields hold the paired
controls. The FIFO window waits for the oldest request and immediately
refills that slot; it drains only at the end of a round. Use a multiple of
six rounds to balance all six orders. The window's sample unit is **one
round divided by its invocation count**. Compare `median_round_us_per_call`,
not `p95_ms`, across policies. Different depths run in different processes,
which can differ by more than the policies do.

`observed_median_us` and `observed_p95_us` are **per invocation**, from before
submission until the host observes completion via `Wait()`. This includes
queueing and time spent submitting other work, not just device execution. They
come from separate instrumented passes, one per policy and round. The timer
does not include output validation. With `--check-output`, a separate check
also exercises FIFO slot reuse and compares every checked result to the
synchronous reference.

## Choosing a plan

```sh
python3 engine/bench/tune_dispatch.py --bundle build/dispatch/dense \
  --calls 8 --inflight 8 --depth 32 --out build/dispatch/plans.json
```

The driver runs [`tuda-engine attn --tune-plan`](../../docs/tuda-plan.md#tuning),
which measures all plans in one process, for two separate objectives:

* `chain_us`: latency of a dependent chain of `--calls` calls, over graph sizes
  that divide it and queues of up to `--inflight` dependent dispatches.
* `independent_us`: time per independent single-call request, over FIFO windows
  of up to `--depth` requests. Past saturation a deeper window only adds
  latency. Set `--max-p95-us` to bound it.

JAX first runs both graphs and checks them against NumPy; the engine must
report the same digest and the same libtpu. The choice uses medians over
`--processes` engine processes and takes the simplest plan within `--tolerance`
of the fastest. It is written with `"status": "replaying"` **before** `--replays`
fresh processes measure every plan again. `result.regret` is the cost of the
choice over the best plan on replay. `tied` and `fastest_by_process` show how
clear the choice was.

On a v5e-1 the driver chose windows of 4, 4, 8 and 4 at S=256, 512, 1024 and
2048, with a replay regret of 7%, 3%, 5% and 0%, and had no regret on any chain.
Past a window of 4, requests took at most 13% less time, at about 2 to 7 times
the p95 latency. Shapes, device, runtime and input
pattern matter. This is a benchmark; it does not change the kernel tuning
database or inference defaults.
