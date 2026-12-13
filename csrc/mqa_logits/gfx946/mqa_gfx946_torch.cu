// SPDX-License-Identifier: Apache-2.0
// PyTorch C++ Tensor Adapter for Hygon gfx946 Prefill MQA Logits
#include "mqa_gfx946_torch.h"
#include "dispatch/mqa_gfx946_interface.h"

#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#else
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#endif

namespace lightop::mqa_gfx946 {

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
    int64_t tile_variant
) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && Weights.is_cuda(),
                "mqa_logits_gfx946: Q, K, Weights must be CUDA/HIP tensors");
    TORCH_CHECK(Q.dim() == 3 && K.dim() == 2 && Weights.dim() == 2,
                "mqa_logits_gfx946: expected Q [M,H,D], K [N,D], Weights [M,H]");
    TORCH_CHECK(Q.dtype() == K.dtype(),
                "mqa_logits_gfx946: Q and K must share the same dtype");
    TORCH_CHECK(Weights.scalar_type() == torch::kFloat32,
                "mqa_logits_gfx946: Weights must be float32");
    TORCH_CHECK(Q.stride(2) == 1 && K.stride(1) == 1 && Weights.stride(1) == 1,
                "mqa_logits_gfx946: innermost dim of Q, K, Weights must be contiguous");

    const int64_t M = Q.size(0);
    const int64_t H = Q.size(1);
    const int64_t D_raw = Q.size(2);
    const int64_t N = K.size(0);
    TORCH_CHECK(K.size(1) == D_raw, "mqa_logits_gfx946: Q and K last dim mismatch");
    TORCH_CHECK(Weights.size(0) == M && Weights.size(1) == H,
                "mqa_logits_gfx946: Weights shape must be [M, H]");

    const bool has_mx_scales = sf_q.has_value() && sf_kv.has_value();
    MqaPrecision prec;
    int64_t D = D_raw;

    if (Q.scalar_type() == torch::kUInt8) {
        // Packed OCP MXFP4 (2 E2M1 elements per byte -> D_raw == 64 means D == 128)
        TORCH_CHECK(D_raw == 64, "mqa_logits_gfx946 (MXFP4): packed Q/K last dim must be 64 (D=128)");
        TORCH_CHECK(has_mx_scales, "mqa_logits_gfx946 (MXFP4): sf_q and sf_kv are required");
        prec = MqaPrecision::MXFP4;
        D = 128;
    } else if (Q.scalar_type() == torch::kInt8) {
        TORCH_CHECK(D_raw == 128, "mqa_logits_gfx946 (INT8): head_dim must be 128");
        prec = MqaPrecision::INT8;
    } else if (Q.scalar_type() == torch::kFloat8_e4m3fn) {
        TORCH_CHECK(D_raw == 128, "mqa_logits_gfx946 (FP8/MXFP8): head_dim must be 128");
        prec = has_mx_scales ? MqaPrecision::MXFP8 : MqaPrecision::FP8;
    } else {
        TORCH_CHECK(false, "mqa_logits_gfx946: unsupported Q/K dtype (expected int8, float8_e4m3fn, or packed uint8 MXFP4)");
    }

    // Output tensor allocation / validation
    torch::Tensor out;
    if (D_out.has_value()) {
        out = D_out.value();
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32,
                    "mqa_logits_gfx946: D_out must be float32 CUDA/HIP tensor");
        TORCH_CHECK(out.dim() == 2 && out.size(0) >= M && out.size(1) >= N && out.stride(1) == 1,
                    "mqa_logits_gfx946: D_out must be >= [M, N] with contiguous last dim");
    } else {
        out = torch::empty({M, N}, Q.options().dtype(torch::kFloat32));
    }

    MqaGfx946Params p{};
    p.q                = reinterpret_cast<const uint8_t*>(Q.data_ptr());
    p.kv               = reinterpret_cast<const uint8_t*>(K.data_ptr());
    p.weights          = Weights.data_ptr<float>();
    p.out              = out.data_ptr<float>();
    p.m                = M;
    p.n                = N;
    p.h                = H;
    p.d                = D;
    p.q_stride_m       = Q.stride(0) * Q.element_size();
    p.q_stride_h       = Q.stride(1) * Q.element_size();
    p.kv_stride_n      = K.stride(0) * K.element_size();
    p.weights_stride_m = Weights.stride(0);
    p.out_stride_m     = out.stride(0);
    p.clean_logits     = clean_logit ? 1u : 0u;
    p.precision        = static_cast<uint32_t>(prec);

    if (kv_scale.has_value()) {
        const auto& s = kv_scale.value();
        TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kFloat32 && s.is_contiguous() && s.numel() >= N,
                    "mqa_logits_gfx946: kv_scale must be contiguous float32 [>=N]");
        p.kv_scale = s.data_ptr<float>();
    }

    if (has_mx_scales) {
        const auto& sq = sf_q.value();
        const auto& sk = sf_kv.value();
        TORCH_CHECK(sq.is_cuda() && sk.is_cuda() && sq.is_contiguous() && sk.is_contiguous(),
                    "mqa_logits_gfx946: sf_q and sf_kv must be contiguous CUDA/HIP tensors");
        TORCH_CHECK(sq.numel() * sq.element_size() >= M * H * 4,
                    "mqa_logits_gfx946: sf_q must contain at least M*H*4 UE8M0 bytes");
        TORCH_CHECK(sk.numel() * sk.element_size() >= N * 4,
                    "mqa_logits_gfx946: sf_kv must contain at least N*4 UE8M0 bytes");
        p.sf_q          = reinterpret_cast<const uint32_t*>(sq.data_ptr());
        p.sf_kv         = reinterpret_cast<const uint32_t*>(sk.data_ptr());
        p.sf_q_stride_m = H;
    }

    if (ks.has_value()) {
        const auto& t = ks.value();
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.numel() >= M,
                    "mqa_logits_gfx946: ks must be contiguous int32 [>=M]");
        p.ks = t.data_ptr<int32_t>();
    }
    if (ke.has_value()) {
        const auto& t = ke.value();
        TORCH_CHECK(t.is_cuda() && t.scalar_type() == torch::kInt32 && t.is_contiguous() && t.numel() >= M,
                    "mqa_logits_gfx946: ke must be contiguous int32 [>=M]");
        p.ke = t.data_ptr<int32_t>();
    }

    const c10::DeviceGuard device_guard(Q.device());
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__)
    auto stream = at::hip::getCurrentHIPStream().stream();
#else
    auto stream = at::cuda::getCurrentCUDAStream().stream();
#endif

    const auto variant = (tile_variant >= 0 && tile_variant <= 3)
                             ? static_cast<TileVariant>(tile_variant)
                             : TileVariant::AUTO;

    const hipError_t err = launch_mqa_logits_gfx946(p, stream, variant);
    TORCH_CHECK(err == hipSuccess, "mqa_logits_gfx946 launch failed: ", hipGetErrorString(err));

    return out.slice(0, 0, M).slice(1, 0, N);
}

} // namespace lightop::mqa_gfx946
