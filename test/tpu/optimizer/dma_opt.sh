#!/bin/bash
# A stand-in for tpu-opt (tuda-cc --tpu-opt) that lowers at level 0 and then runs
# only the async DMA pass with the options in $DMA_OPTS, to time one setting.
# dma_opt.sh FILE.cir --tuda-to-mosaic=... [args] -o OUT [--emit-mosaic-bytecode=...]
REAL=${TPU_OPT:-build/compiler/tpu-opt/tpu-opt}
in=$1; pipe=$2; shift 2; args=("$@")
for ((i = 0; i < $#; ++i)); do [ "${args[i]}" = -o ] && out=${args[i+1]}; done
$REAL "$in" "$pipe" -o "$out.l0" &&
  $REAL "$out.l0" --tuda-mosaic-async-dma="$DMA_OPTS" --tuda-mosaic-canonicalize-verify "$@"
