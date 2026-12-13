// SPDX-License-Identifier: Apache-2.0
// Hygon gfx946 (ShaoBo) Prefill MQA Logits — Unified Parameter & Tuning Definitions
#pragma once

#include <cstdint>

namespace lightop::mqa_gfx946 {

enum class MqaPrecision : uint32_t {
    INT8  = 0, // Q, K: int8_t;   per-KV-token float kv_scale
    FP8   = 1, // Q, K: fp8_e4m3; per-KV-token float kv_scale
    MXFP8 = 2, // Q, K: fp8_e4m3; per-32-elem UE8M0 sf_q [M, H] (packed uint32) & sf_kv [N]
    MXFP4 = 3, // Q, K: packed fp4_e2m1 (2/byte); per-32-elem UE8M0 sf_q & sf_kv
};

// Tunable tile variants for gfx946 (128 KB 64-Bank LDS + 8 KB Scale Buffer + WDRA + Abarrier)
enum class TileVariant : int32_t {
    AUTO            = -1,
    T64x256_S4_W8   = 0, // 8W WDRA (4P:48 + 4C:208), 4-stage Q ring, balanced general-purpose
    T128x256_S3_W8  = 1, // 8W WDRA (4P:48 + 4C:208), 3-stage Q ring, 2x KV reuse for chunk 32K/65K
    T64x512_S3_W12  = 2, // 12W WDRA (4P:48 + 8C:168), 3-stage Q ring, 2 Cons/SIMD Co-Issue for KV 128K/256K
    T128x512_S2_W12 = 3, // 12W WDRA (4P:48 + 8C:168), 2-stage Q ring, MXFP4 mega-tile (half KV VGPR!)
};

struct MqaGfx946Params {
    const uint8_t*  q;                // [M, H, D] (B8) or [M, H, D/2] (MXFP4)
    const uint8_t*  kv;               // [N, D]    (B8) or [N, D/2]    (MXFP4)
    const float*    weights;          // [M, H] FP32
    const float*    kv_scale;         // [N] FP32 (for INT8 / FP8; nullptr -> unit scale)
    const uint32_t* sf_q;             // [M, H] packed 4x UE8M0 (D=128 -> 4B/token, for MXFP8 / MXFP4)
    const uint32_t* sf_kv;            // [N]    packed 4x UE8M0 (D=128 -> 4B/token, for MXFP8 / MXFP4)
    float*          out;              // [M, N] FP32
    int64_t         m;                // num Q tokens (e.g. chunk 16K/32K/65K or CP8 per-rank 2K/4K/8K)
    int64_t         n;                // num KV tokens (e.g. 64K / 128K / 256K)
    int64_t         h;                // num heads (primary: 32)
    int64_t         d;                // head_dim (128)
    int64_t         q_stride_m;       // in bytes
    int64_t         q_stride_h;       // in bytes
    int64_t         kv_stride_n;      // in bytes
    int64_t         weights_stride_m; // in float elements
    int64_t         sf_q_stride_m;    // in uint32 elements (default H)
    int64_t         out_stride_m;     // in float elements
    const int32_t*  ks;               // optional [M] window start (clamped to [0, N])
    const int32_t*  ke;               // optional [M] window end   (clamped to [0, N])
    uint32_t        clean_logits;     // 1: write -inf outside [ks[m], ke[m])
    uint32_t        precision;        // MqaPrecision
};

} // namespace lightop::mqa_gfx946
