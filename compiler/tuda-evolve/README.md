# tuda-evolve: agent-driven kernel tuning with honest judging

`tuda-tune` sweeps the knobs a kernel already has (`TUDA_TUNABLE`).
`tuda-evolve` adds the outer loop that changes the kernel itself: an agent
(an LLM, or a person) writes variants of a kernel's source with new tiling,
fusion or pipeline structures, each with its own `TUDA_TUNABLE` knobs, and
the tools decide, without trusting the agent, which variants are correct and
which are faster. The design follows the published agentic kernel loops
(AlphaEvolve's evolve-and-evaluate loop, KernelBench / "Kevin"-style
generate-verify-profile rounds, and their reward-hacking post-mortems), with
the parts that matter on a TPU done on the CPU first so TPU time goes only to
candidates that already look right and fast.

```
            experience store (tune/evolve/experience.jsonl)
                 |                        ^
                 v                        |
  propose -> gate (CPU) ------------> pack -> judge (TPU) -> ingest
  agent     lint, build every knob   bundle   XLA reference,   wins confirmed
            setting, count cost,              hidden seeds,    in a fresh
            estimate per device,              interleaved      process, then
            strict CPU simulator              timing           kept
```

## Pieces

| file | what it does |
|---|---|
| `tuda_evolve.py` | the loop: `init`, `prompt`, `propose`, `gate`, `pack`, `ingest`, `status`, `queue` |
| `mosaic_sim.py` | runs the Mosaic MLIR that `tuda-cc` emits on the CPU: exact int8, bf16 rounding, every DMA tracked (writes into a buffer with a DMA in flight, a source changed before its DMA was waited on, a wait that would hang, a DMA still running at the end, reads of uninitialised scratch, which is filled with NaN / random bits). Cost mode counts MXU passes, VPU / load / store words, HBM bytes, grid steps, and SSA last-use `peak_vreg_bytes` (4 KiB-aligned VREG liveness, excluding `arith.constant`, `vector.shape_cast`, and `tpu.bitcast`) without doing the math |
| `estimate.py` | time estimate from those counts: per step max(compute, HBM), a fixed cost per step and for the prologue, and a penalty for steps whose live tiles pass 34 MB. The rates are fitted per device to measured `tuda-tune` results (`calibrate`). `tuda_tune.py estimate` uses it to choose or prune configurations of any tunable kernel |
| `evolve_lib.py` | lint, declarations (via `tuda-tune`), cached builds and cost counts, the CPU correctness check, the variant and experience stores |
| `proposers.py` | where variants come from: `dir` (files a person or an agent session wrote), `command` (any program), `replay` (tests), `anthropic` (the Claude API; refuses to run without `--yes-spend`, since it is billed) |
| `tpu_judge.py` | the only place speed is decided, on the TPU (below) |
| `targets/<kernel>.py` | per kernel: operands, named problems, the reference math, input distributions, the comparison and small simulator problems |

## Rules the tools enforce

- A variant is one C++ file with the same kernel name and operands as the
  target. Lint allows only `<tuda/...>` and a few std headers, no asm,
  pragmas, `extern`, build macros or host calls.
- Correctness is checked against the target's own reference math (numpy on
  the CPU, XLA on the TPU), never against another kernel, on several input
  distributions with seeds the agent never sees. NaN / Inf fail.
- On the TPU each candidate runs on sets A, B, A and every output must match
  its own set, so a kernel that returns a cached or stale result fails.
- Timing runs incumbent and candidate in the same process, alternating which
  goes first, cycling inputs every call. A win must beat the incumbent by
  more than max(1 %, 3 x its own noise), the outputs are checked again after
  timing, and the win counts only after `pack --confirm` repeats it in a
  fresh process. The fastest confirmed win becomes the incumbent. A
  confirmation bundle can also carry a control (the seed at the winner's
  knob settings), so a win is credited to the structure, not to the knobs.
- A target's `TUDA_CC_ARGS` are passed to every build, e.g. the scoped VMEM
  limit the tuned configs were measured with; without it the TPU compiler
  rejects configs that fit.
- Everything goes into the experience store: variants by hash under
  `tune/evolve/variants/`, what was tried, why it failed, what each idea gave
  on each device. The agent's prompt is built from it.

## A round

```sh
E=compiler/tuda-evolve/tuda_evolve.py
python3 $E init runs/ff2 --target w8a8_convrot_gemm --problem ff2 \
    --device v5e --device v6e          # gates the tuned seed too
python3 $E prompt runs/ff2             # runs/ff2/prompt.md for the agent
python3 $E gate runs/ff2 my_variant.cpp  # or: put files in runs/ff2/inbox/ and run
                                         # propose runs/ff2 --proposer dir
python3 $E status runs/ff2
python3 $E pack runs/ff2 --device v5e --top 6 -o bundle_v5e
# on the TPU machine:
python3 bundle_v5e/tpu_judge.py bundle_v5e --out results.jsonl
python3 $E ingest runs/ff2 results.jsonl
python3 $E pack runs/ff2 --device v5e --confirm -o confirm_v5e   # wins only
python3 $E queue runs/ff2 --device v6e  # what to run once a v6e is up
```

The estimate does the pruning for a device you don't have: `queue` lists the
gated candidates for that device by its own calibrated estimate, and `pack`
makes the bundle for when the machine comes up.

## Calibrating the estimate

```sh
python3 compiler/tuda-evolve/estimate.py calibrate --device v5e \
    tune_out/fa4096 tune_out/gm_ff1 ... -o tune/evolve/estimator.json
```

The arguments are `tuda-tune` directories (`build` and `run` done). Each problem
is also held out of the fit once, to see what the model does with a problem it
has not seen. On a v5e (2,036 configurations, 2026-12-23), slowdown against the
best measured configuration:

| held out | configurations | first choice | best of its first 12 | default in the source |
|---|---|---|---|---|
| flash attention, S=2048 | 416 | 1.9% | 0% | 27% |
| flash attention, S=4096 | 416 | 7.4% | 0% | 21% |
| int8 flash attention, S=4096 | 64 | 0% | 0% | 59% |
| W8A8 GEMM 4096x3072x3072 | 386 | 2.2% | 0% | 14% |
| W8A8 GEMM 4096x3072x12288 | 471 | 0.1% | 0% | 7% |
| W8A8 GEMM 4096x12288x3072 | 283 | 7.9% | 6.3% | 11% |

In every row another shape of the same kernel, or a close relative, was in the
fit. Fitted on the GEMM alone, the first choice for the attention kernels is
between 0 and 23% off. So the model replaces the source's defaults when there is
no TPU at hand, and it shortens a search on one; it does not replace the search.
The absolute times are off by 5 to 20%.

The v6e still has the older fit, on GEMM measurements only (rank correlation
0.84 to 0.93 held out).

## Who proposes

The loop does not care. In this repository the first variants were written
by an agent session (`--proposer dir`); `--proposer command` runs any local
program with the prompt on stdin; `--proposer anthropic` calls the Claude API
and is billed, so it needs `--yes-spend` and an API key or `ant auth login`.

## State in the repository

`tune/evolve/estimator.json` (the calibrations), `tune/evolve/experience.jsonl`,
`tune/evolve/variants/<target>/<hash>.cpp` and the runs under
`tune/evolve/runs/` (`run.json` with the incumbent per device,
`candidates.jsonl` with every candidate's estimate, simulator verdict and
judge results). The first run, `w8a8_ff2`, is the DiT MLP down projection
(4096 x 12288 -> 3072) with three variants written by an agent session:
the rotation as two 128-deep matmuls and a butterfly (Sylvester H only),
no f32 copy of the rotated block (rotate twice, frees VMEM for bigger
blocks), and the whole quantised x kept in VMEM so the weight is read once.

## First result (v5e, ff2, 2026-12-19)

The Sylvester butterfly rotation (`d7f5b7620b06`: two 128x128 MXU matmuls
plus an add and a subtract in place of one 256x256 matmul) at BN 256 runs
W8A8 ff2 (4096x12288x3072) in 1.006 ms against 1.072 ms for the tuned seed in
the same process, 6.2 % faster, bit-identical to the XLA reference, and
confirmed in a fresh process. The seed at the same knob settings measured
1.075 ms, so the gain is the structure. The other three structures (no f32
copy, weight read once, both ideas) were 3 to 17 % slower on the v5e.
