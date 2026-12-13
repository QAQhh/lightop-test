// SPDX-License-Identifier: Apache-2.0
// Hygon gfx946 (ShaoBo) Unified MQA Logits Dispatcher & Multi-Tile Instantiations
#include "mqa_gfx946_interface.h"
#include "../kernels/mqa_gfx946_int8.cuh"
#include "../kernels/mqa_gfx946_fp8.cuh"
#include "../kernels/mqa_gfx946_mxfp4.cuh"

#include <cstdlib>

namespace lightop::mqa_gfx946 {

TileVariant select_tile_variant(MqaPrecision prec, int64_t m, int64_t n, TileVariant requested) {
    if (requested != TileVariant::AUTO) return requested;

    if (const char* env = std::getenv("LIGHTOP_MQA_GFX946_TILE")) {
        int v = std::atoi(env);
        if (v >= 0 && v <= 3) return static_cast<TileVariant>(v);
    }

    // Heuristic tuned for H=32, D=128, Chunk 16K/32K/65K (CP8), KV 64K/128K/256K:
    if (prec == MqaPrecision::MXFP4) {
        if (m >= 2048 && n >= 65536) return TileVariant::T128x512_S2_W12;
        if (n >= 65536)              return TileVariant::T64x512_S3_W12;
        return TileVariant::T64x256_S4_W8;
    }
    if (n >= 131072) return TileVariant::T64x512_S3_W12;
    if (m >= 4096)   return TileVariant::T128x256_S3_W8;
    return TileVariant::T64x256_S4_W8;
}

namespace {

#define LAUNCH_W8(KERNEL_FN, BM, BN)                                           \
    do {                                                                       \
        dim3 grid(static_cast<unsigned>((p.n + (BN) - 1) / (BN)),              \
                  static_cast<unsigned>((p.m + (BM) - 1) / (BM)), 1);          \
        dim3 block(8 * 64, 1, 1);                                              \
        hipLaunchKernelGGL((KERNEL_FN), grid, block, 0, stream, p);            \
        return hipGetLastError();                                              \
    } while (0)

#define LAUNCH_W12(KERNEL_FN, BM, BN)                                          \
    do {                                                                       \
        dim3 grid(static_cast<unsigned>((p.n + (BN) - 1) / (BN)),              \
                  static_cast<unsigned>((p.m + (BM) - 1) / (BM)), 1);          \
        dim3 block(12 * 64, 1, 1);                                             \
        hipLaunchKernelGGL((KERNEL_FN), grid, block, 0, stream, p);            \
        return hipGetLastError();                                              \
    } while (0)

template <bool HasBounds, bool CleanLogits>
hipError_t dispatch_by_precision(const MqaGfx946Params& p, TileVariant v, hipStream_t stream) {
    const auto prec = static_cast<MqaPrecision>(p.precision);

    switch (prec) {
    case MqaPrecision::INT8:
        switch (v) {
        case TileVariant::T128x256_S3_W8:
            LAUNCH_W8((mqa_gfx946_int8_w8_kernel<128, 256, 3, 24, 232, HasBounds, CleanLogits>), 128, 256);
        case TileVariant::T64x512_S3_W12:
        case TileVariant::T128x512_S2_W12:
            LAUNCH_W12((mqa_gfx946_int8_w12_kernel<64, 512, 3, 24, 180, HasBounds, CleanLogits>), 64, 512);
        case TileVariant::T64x256_S4_W8:
        default:
            LAUNCH_W8((mqa_gfx946_int8_w8_kernel<64, 256, 4, 24, 232, HasBounds, CleanLogits>), 64, 256);
        }

    case MqaPrecision::FP8:
        switch (v) {
        case TileVariant::T128x256_S3_W8:
            LAUNCH_W8((mqa_gfx946_fp8_w8_kernel<128, 256, 3, 24, 232, HasBounds, CleanLogits>), 128, 256);
        case TileVariant::T64x512_S3_W12:
        case TileVariant::T128x512_S2_W12:
            LAUNCH_W12((mqa_gfx946_fp8_w12_kernel<64, 512, 3, 24, 180, HasBounds, CleanLogits>), 64, 512);
        case TileVariant::T64x256_S4_W8:
        default:
            LAUNCH_W8((mqa_gfx946_fp8_w8_kernel<64, 256, 4, 24, 232, HasBounds, CleanLogits>), 64, 256);
        }

    case MqaPrecision::MXFP8:
        switch (v) {
        case TileVariant::T128x256_S3_W8:
            LAUNCH_W8((mqa_gfx946_mxfp8_w8_kernel<128, 256, 3, 24, 232, HasBounds, CleanLogits>), 128, 256);
        case TileVariant::T64x512_S3_W12:
        case TileVariant::T128x512_S2_W12:
            LAUNCH_W12((mqa_gfx946_mxfp8_w12_kernel<64, 512, 3, 24, 180, HasBounds, CleanLogits>), 64, 512);
        case TileVariant::T64x256_S4_W8:
        default:
            LAUNCH_W8((mqa_gfx946_mxfp8_w8_kernel<64, 256, 4, 24, 232, HasBounds, CleanLogits>), 64, 256);
        }

    case MqaPrecision::MXFP4:
        switch (v) {
        case TileVariant::T128x256_S3_W8:
            LAUNCH_W8((mqa_gfx946_mxfp4_w8_kernel<128, 256, 3, 24, 232, HasBounds, CleanLogits>), 128, 256);
        case TileVariant::T64x512_S3_W12:
            LAUNCH_W12((mqa_gfx946_mxfp4_w12_kernel<64, 512, 3, 24, 180, HasBounds, CleanLogits>), 64, 512);
        case TileVariant::T128x512_S2_W12:
            LAUNCH_W12((mqa_gfx946_mxfp4_w12_kernel<128, 512, 2, 24, 180, HasBounds, CleanLogits>), 128, 512);
        case TileVariant::T64x256_S4_W8:
        default:
            LAUNCH_W8((mqa_gfx946_mxfp4_w8_kernel<64, 256, 4, 24, 232, HasBounds, CleanLogits>), 64, 256);
        }
    }
    return hipErrorInvalidValue;
}

#undef LAUNCH_W8
#undef LAUNCH_W12

} // namespace

hipError_t launch_mqa_logits_gfx946(
    const MqaGfx946Params& params, hipStream_t stream, TileVariant variant
) {
    if (params.m <= 0 || params.n <= 0 || params.h <= 0 || params.d != 128) {
        return hipErrorInvalidValue;
    }
    const auto v = select_tile_variant(static_cast<MqaPrecision>(params.precision), params.m, params.n, variant);
    const bool has_bounds = (params.ks != nullptr || params.ke != nullptr);
    const bool clean      = (params.clean_logits != 0);

    if (!has_bounds) {
        return dispatch_by_precision<false, false>(params, v, stream);
    }
    if (clean) {
        return dispatch_by_precision<true, true>(params, v, stream);
    }
    return dispatch_by_precision<true, false>(params, v, stream);
}

} // namespace lightop::mqa_gfx946
