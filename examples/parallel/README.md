# Parallel strategies on several chips

TUDA kernels do the work of one chip, and JAX or PyTorch moves the data between chips.
This directory has the common ways to split a model that way, each checked against NumPy
and compared with the same program in Pallas, XLA and TorchTPU.

| Strategy | What is split | Communication |
| --- | --- | --- |
| `data_parallel` | the batch | sum of the gradients |
| `fsdp` | the batch and the weights | gather the weights, scatter the summed gradients |
| `tensor_parallel` | the hidden size of an MLP | sum after the second matrix |
| `data_and_tensor_parallel` | both, on a 2 × 4 mesh | sum over 4 chips |
| `pipeline_parallel` | the layers | activations to the next chip |
| `expert_parallel` | the experts of a mixture-of-experts layer | all-to-all there and back |
| `ring_attention` | the tokens | keys and values go around a ring |
| `ulysses_attention` | tokens, then heads | all-to-all there and back |
| `ring_all_gather_4`, `_8` | – | remote DMAs **inside the kernel**, without a JAX collective |

## Status

**Not yet run on several chips.** A run on a TPU v5e-8 is queued. So far, all strategies but
`ring_all_gather` ran on one v5e chip that does the work of eight, one after the other. That
checks the kernels, the splitting and the meaning of the collectives, but not the links
between chips, and the kernel that uses those links has only been compiled.

## Run it

```sh
python strategies.py build kernels                       # needs tuda-cc from the SDK, no TPU
python strategies.py build kernels0 --kernel-opt 0       # to compare optimizer levels

python strategies.py run kernels --level0 kernels0              # 8 chips
python strategies.py run kernels --level0 kernels0 --emulate    # 1 chip

eval $(python -m torch.tpu.distributed | sed 's/^/export /')    # PyTorch, 8 chips
torchrun --nproc_per_node=8 torch_strategies.py kernels
python torch_strategies.py kernels --emulate                    # PyTorch, 1 chip
```

Use jax and jaxlib 0.12.1 with libtpu 0.0.55, and in a second environment torch 2.15.0,
torch_tpu 0.3.0 and jax 0.12.2. `make_kaggle.py` writes one file that installs all this and
runs everything on a Kaggle TPU v5e-8. Without a TPU, `strategies.py run --ops xla --cpu 8`
and `torchrun ... torch_strategies.py . --cpu` check the logic on small arrays.

## Results on one chip

TPU v5e-1, 2027-01-01, `--emulate`. Milliseconds for the work of **all eight** chips, median
of 50 rounds in rotating order. They compare kernels and say nothing about how well a
strategy scales.
[JAX](results/emulated-v5e-20270101-jax.jsonl) ·
[PyTorch, public adapter](results/emulated-v5e-20270101-torch-jax.jsonl) ·
[PyTorch, without JAX](results/emulated-v5e-20270101-torch-stablehlo.jsonl)

| Strategy | TUDA | Pallas | XLA | TUDA = Pallas | Error against NumPy |
| --- | ---: | ---: | ---: | --- | ---: |
| `data_parallel` | 3.20 | 3.18 | 3.15 | yes | 8.7e-06 |
| `fsdp` | 3.11 | 3.12 | 3.08 | yes | 8.7e-06 |
| `tensor_parallel` | 0.41 | 0.41 | 0.39 | yes | 2.2e-05 |
| `data_and_tensor_parallel` | 0.63 | 0.63 | 0.57 | yes | 2.4e-05 |
| `pipeline_parallel` | 3.57 | 3.57 | 3.12 | yes | 1.5e-03 |
| `expert_parallel` | 1.48 | 1.48 | 1.36 | yes | 1.4e-07 |
| `ring_attention` | 2.64 | 2.64 | 1.52 | yes | 1.5e-03 |
| `ulysses_attention` | 0.80 | 0.80 | 0.85 | yes | 1.6e-03 |

- **Correctness.** TUDA and Pallas gave the same bytes everywhere, and so did optimizer
  levels 0 and 2. Through both PyTorch adapters every strategy met the same tolerance as
  TorchTPU's own operators.
- **Speed against Pallas.** Within 2%. The Pallas kernels have the same blocks and steps, so
  this compares the compilers and not the algorithms.
- **Speed against XLA.** XLA is level or faster, except for Ulysses. It fuses an operation
  such as `tanh` or a sum into the matrix product, while a kernel first writes its result to
  memory. Ring attention shows it most: each of its many small steps writes the softmax state
  128 columns wide, where XLA needs one.
- Eager PyTorch times in the logs are mostly dispatch.

### What we learned

- **Give a kernel no more VMEM than it needs.** XLA keeps arrays between kernels in the rest.
  With a limit of 64 MiB instead of 16 for all kernels, the pipeline took 6.2 instead of 3.6 ms.
- **Multiplying f32 matrices on a TPU is less precise than f32**, in XLA and PyTorch as
  well. The router of the experts then sent some tokens elsewhere than NumPy did, a 4% error
  in all implementations alike. It now asks for full precision.
