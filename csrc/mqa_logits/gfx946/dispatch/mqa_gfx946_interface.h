// SPDX-License-Identifier: Apache-2.0
// Public C++ Dispatch Interface for gfx946 Prefill MQA Logits (INT8 / FP8 / MXFP8 / MXFP4)
#pragma once

#include "../common/mqa_gfx946_params.h"
#include <hip/hip_runtime.h>

namespace lightop::mqa_gfx946 {

// Select best default tile variant based on precision & (M, N) workload
// Target shapes: H=32, D=128, Chunk 16K/32K/65K (CP8 -> M=2K/4K/8K), KV 64K/128K/256K.
// Can be overridden at runtime via env var LIGHTOP_MQA_GFX946_TILE={0,1,2,3} for tuning!
TileVariant select_tile_variant(MqaPrecision prec, int64_t m, int64_t n, TileVariant requested = TileVariant::AUTO);

// Unified launch entry for INT8 / FP8 / MXFP8 / MXFP4
hipError_t launch_mqa_logits_gfx946(
    const MqaGfx946Params& params,
    hipStream_t stream = nullptr,
    TileVariant variant = TileVariant::AUTO
);

} // namespace lightop::mqa_gfx946
