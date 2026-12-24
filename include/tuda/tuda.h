// TUDA: write Pallas-style TPU kernels in a checked subset of C++17.
//
// Include this one header in kernel sources. See tuda/config.h for the
// device/host two-compile model and docs/conventions.md for the CIR contract.
#ifndef TUDA_TUDA_H
#define TUDA_TUDA_H

#include "tuda/config.h"
#include "tuda/types.h"
#include "tuda/intrin.h"
#include "tuda/kernel.h"
#include "tuda/pipeline.h"
#include "tuda/tune.h"
// Not included: tuda/ops/ops.h (silu, swiglu, rms_norm, flash attention steps).

#endif // TUDA_TUDA_H
