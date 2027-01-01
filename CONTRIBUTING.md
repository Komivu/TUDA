# Contributing

Issues and pull requests are welcome. TUDA is an alpha, so please open an issue before
starting on a large change.

- **Found a wrong result?** That matters most. Include the kernel, the `tuda-cc` command,
  the output of `tuda-cc --version`, the chip and the libtpu version. Say whether
  `--kernel-opt 0` gives the right result.
- **Build and test** as described in [building](docs/building.md). The host build takes
  a minute and covers the runtime, the packer and the tools. Changes to `compiler/lib`
  need the full build.
- **Changes to an optimizer pass** need a lit test in `test/tpu-opt` and a run of the
  [optimizer fuzzer](test/fuzz/README.md#the-optimizer), on a TPU if you have one. Say so
  in the pull request if you do not.
- **Performance claims** need the raw log, the chip, the libtpu version and a baseline
  that does the same work.
- Model code belongs in `engine/`, not in the compiler, the runtime or the tuner.

By contributing you agree that your work is licensed under the [Apache License 2.0](LICENSE).
