# Dynamic shapes: buckets with a run-time length

A `tuda::runtime::Graph` strings many kernels into one StableHLO program, and
XLA compiles that program for fixed array shapes. A new sequence length used
to mean a new program: tuda-cc for every kernel (about 3 s for the 11 kernels
of the DiT block on the host) and an XLA compile of the whole graph. This page
says what TPUs allow, what TUDA does, and what it costs.

## What can be dynamic on a TPU

* **Array shapes: no.** Every XLA executable on TPU has static buffer shapes,
  so a program whose arrays change size is a new executable. Pallas'
  `dynamic_shapes` export (`pallas_export_experimental`) only defers the
  specialization: `jax.export` keeps a symbolic shape, but every concrete
  shape is still compiled once.
* **Block shapes: no.** A Mosaic kernel's VMEM windows are static.
* **Grid extents: yes.** A grid dimension written `?` (`grid=Hx?`) is given
  at run time as a leading `s32[]` operand of the custom call (megablox `gmm`
  works this way; see `docs/conventions.md`). The kernel reads it with
  `num_programs<D>()`.
* **Scalars: yes.** Scalar prefetch (`"prefetch=N"`, `SmemRef` parameters)
  passes run-time values to the kernel body and to its index maps.

So one program can serve every length up to its array size, if its kernels
run only the row blocks that hold data and ignore the rest.

## What TUDA does

A program is built for a **bucket** size S (arrays of S rows) and takes the
length n <= S used now as its first argument, an `s32` scalar.

* Every kernel's row grid is `?`. The graph computes the extent
  `ceil(n / block rows)` itself (`Graph::CeilDiv`, a few `stablehlo` scalar
  ops) and passes it as the kernel's leading operand. Equal extents are one
  value.
* Rows >= n are **don't care**: nothing reads them for a row < n, except
  attention, which mixes rows. Rows past the last block a kernel runs are
  never written (they hold whatever the buffer held, NaN included).
* The self-attention also gets n itself (`Graph::Reshape` to `s32[1]`, scalar
  prefetch). In the **last** kv block only, it masks keys >= n: scores
  `select(col < n, s, -inf)` and value rows `select(row < n, v, 0)`, so NaN in
  the unused rows cannot reach the result. Every other kv block runs the
  static kernel's code unchanged.

On the host, `tuda/runtime/buckets.h` keeps one compiled program per bucket:

```c++
tuda::runtime::Buckets buckets({2048, 4096});
tuda::runtime::BucketedProgram prog(client, buckets,
    [](int64_t s) { return BuildBlock(s); },   // the graph's StableHLO at S = s
    "/tmp/tuda-cache");                         // optional: CompileCached
auto e = prog.Get(n);       // smallest bucket >= n; compiled once, then reused
// Inputs padded to e.bucket rows (PadRows), n as the first argument; read
// back the first n rows of the result.
```

`prog.stats()` counts compiles, cache loads and reuses.

### Cost

* **Compiles:** one per bucket, ever (and none in a later process with a
  cache directory). The kernels are built once per bucket with tuda-cc.
* **Time:** a kernel runs `ceil(n / block)` blocks, so the waste is at most
  one partial block per kernel, not the padding up to S. Static kernels can
  not do better: they need n to be a multiple of every block size
  (2048 rows for the DiT attention at S = 4096).
* **Memory:** arrays are S rows, whatever n is. That, not time, is the reason
  to have more than one bucket.

## Tuning

Tune a kernel at the bucket size, static (`tuda-tune` as usual). A kernel
with run-time extents has the same blocks plus leading `s32[]` / `s32[1]`
operands; when `tuda-cc --tune-db` finds no entry for its own operand types,
it uses the entry for the operand types without those leading operands and
says so:

```
tuda-cc: tune_add tuned for fake TPU: ADD_BM=32 ADD_NB=2 (0.5 ms) from the
entry without its 1 leading run-time operand(s)
```

The tuned blocks above are the best for the full bucket. When one bucket
serves markedly different active lengths (such as 4160 and 1088 rows in
Z-Image's 4608 bucket), `tuda_tune.py build` accepts repeatable
`--workload '[NAME*WEIGHT:]ACTIVE_ROWS,OP_IDX=EXPR,...'` specs (driven across a
whole graph by `compiler/tuda-tune/auto_tune.py` and
`compiler/tuda-tune/specs/zimage.json`). For each candidate it evaluates the
dynamic grid extents from the candidate's block macros, checks only
`:ACTIVE_ROWS` against the reference, and picks the tile sizes with the lowest
weighted multi-length time.

## The DiT block example

* `DB_DYN=1 engine/block/build_block.sh DIR` builds the 11 kernels
  with run-time row grids (`-DDB_DYN=1`, `-DGM_DYN=1`, and `-DFA_KV_DYN=1` for
  the self-attention's mask); `block_rows.h` in DIR gives each kernel's block
  rows. `dit_block_graph` built against DIR (CMake target
  `dit_block_graph_dyn`) writes `dit_block_dyn.stablehlo.mlir`: argument 0 is
  n, the rest as in the static program.
* `engine/block/attn_dyn_cpu.py` (ctest `tuda-cc.example.dit.attn_dyn_cpu`)
  runs the dynamic self-attention's Mosaic op by op on the CPU at a small
  size, with NaN in every row >= n, and checks the first n rows against
  attention over n tokens for n = 1 ... 512; at n = S the result is the
  static kernel's, bit for bit.
* `engine/block/bench_dynamic.py` measures, on a TPU, the compile, the
  first call and the steady time of the bucket programs at many n against
  one static program per length.

### On a v5e

One DiT block (24 heads x 128, MLP 12288, 512 text tokens, W8A8 GEMMs) on
one TPU v5e chip, jax at the pinned commit with libtpu 0.0.55
(`bench_dynamic.py`, raw lines in `engine/block/results_dynamic_v5e.jsonl`).
Steady time per call in ms; "static" is a program built for exactly n tokens.

| n | bucket 4096 | bucket 2048 | static |
| ---: | ---: | ---: | ---: |
| 512 | 1.24 | 1.19 | not buildable |
| 1000 | 1.41 | 1.36 | not buildable |
| 1024 | 1.37 | 1.32 | 1.17 |
| 1536 | 2.34 | 2.26 | not buildable |
| 2048 | 2.47 | 2.38 | 2.40 |
| 2500 | 4.01 | | not buildable |
| 3072 | 4.11 | | 3.83 |
| 3600 | 5.39 | | not buildable |
| 4096 | 5.34 | | 5.29 |

* **Compiles:** every program, dynamic or static, takes 3.3-4.0 s of XLA
  compile plus about 3.2 s of tuda-cc for its 11 kernels on the host. The
  nine lengths above cost one program (bucket 4096) or two (buckets 2048 and
  4096), against nine static programs, five of which can not be built with
  these block sizes (n must be a multiple of the attention's 2048-row q
  block, or 1024 with smaller blocks).
* **First call at a new n:** 1.6-5.7 ms, about 0.3 ms over the steady time
  (the very first call after the compile, 2.8 ms at n = 512, includes the
  program's one-time setup). A static program's first call at a new n comes
  after its compile.
* **Accuracy:** the first n rows are within 0.49-0.50 % (relative L2) of
  `reference.py`'s block on n tokens, the same as the static programs; at
  n = 4096 the error is the static program's to all printed digits.
* **Steady time** follows the attention's 2048-row q blocks: n = 2500 costs
  about what 3072 does, and 3600 what 4096 does. Next to a static program
  at the same n the dynamic one is 1-3 % slower at 2048 and 4096, 7 % at
  3072 and 13-17 % at 1024, where the static programs use 1024-row q blocks
  (their attention runs no partial block). A smaller bucket (2048) tuned
  with smaller blocks would close most of that gap.

## Limits

* Only the token (row) dimension is dynamic. The cross-attention's text
  length, the batch and the model sizes stay static (the same scheme would
  apply to the text length: mask its last kv block).
* Inputs that are per token (rope tables, the hidden states) must be given
  at the bucket size; their rows past n may hold anything.
* Results have S rows; only the first n mean something.
