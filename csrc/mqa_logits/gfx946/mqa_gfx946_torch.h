// SPDX-License-Identifier: Apache-2.0
// PyTorch C++ Extension Entry for Hygon gfx946 Prefill MQA Logits (INT8 / FP8 / MXFP8 / MXFP4)
#pragma once

#include <torch/extension.h>

namespace lightop::mqa_gfx946 {

// Unified PyTorch entry for gfx946 Prefill MQA Logits:
//   - INT8:  Q [M, H, 128] int8,   K [N, 128] int8,   kv_scale [N] fp32 (optional)
//   - FP8:   Q [M, H, 128] fp8,    K [N, 128] fp8,    kv_scale [N] fp32 (optional)
//   - MXFP8: Q [M, H, 128] fp8,    K [N, 128] fp8,    sf_q [M, H] uint32/int32 (or [M, H, 4] uint8), sf_kv [N] uint32/int32 (or [N, 4] uint8)
//   - MXFP4: Q [M, H, 64]  uint8,  K [N, 64]  uint8,  sf_q & sf_kv UE8M0 (packed 4B/token)
torch::Tensor mqa_logits_gfx946(
    const torch::Tensor& Q,
    const torch::Tensor& K,
    const torch::Tensor& Weights,
    const torch::optional<torch::Tensor>& ks,
    const torch::optional<torch::Tensor>& ke,
    const torch::optional<torch::Tensor>& kv_scale,
    const torch::optional<torch::Tensor>& sf_q,
    const torch::optional<torch::Tensor>& sf_kv,
    bool clean_logit,
    const torch::optional<torch::Tensor>& D_out,
    int64_t tile_variant);

} // namespace lightop::mqa_gfx946
