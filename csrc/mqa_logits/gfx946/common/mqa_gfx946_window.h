// SPDX-License-Identifier: Apache-2.0
// Window Bounds Classification & CleanLogits (-inf) Epilogue Helpers for gfx946
#pragma once

#include "mqa_gfx946_params.h"
#include "mqa_gfx946_arch.h"
#include <cmath>

namespace lightop::mqa_gfx946 {

__device__ __forceinline__ int clamp_i32(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ int tail_len(int64_t rem, int tile) {
    return rem <= 0 ? 0 : (rem < tile ? static_cast<int>(rem) : tile);
}

// Fast tile-level window check: returns true if ANY row in [m0, m0+valid_m) intersects [n0, n0+valid_n).
__device__ __forceinline__ bool tile_has_any_window(
    const MqaGfx946Params& p, int64_t m0, int64_t n0, int valid_m, int valid_n, int lane
) {
    if (!p.ks && !p.ke) return true;
    int any = 0;
    for (int r = lane; r < valid_m; r += 64) {
        int s = p.ks ? clamp_i32(p.ks[m0 + r], 0, static_cast<int>(p.n)) : 0;
        int e = p.ke ? clamp_i32(p.ke[m0 + r], 0, static_cast<int>(p.n)) : static_cast<int>(p.n);
        if (e > s && s < n0 + valid_n && e > n0) {
            any = 1;
        }
    }
    return __ballot(any) != 0;
}

// Fill an entire skipped tile with -inf when clean_logits == 1
template <int BM, int BN>
__device__ __forceinline__ void fill_tile_neg_inf(
    const MqaGfx946Params& p, int64_t m0, int64_t n0, int valid_m, int valid_n,
    int cons_wave, int cons_waves, int lane
) {
    const float neg_inf = -INFINITY;
    const int total_elems = valid_m * valid_n;
    const int tid = cons_wave * 64 + lane;
    const int stride = cons_waves * 64;
    for (int idx = tid; idx < total_elems; idx += stride) {
        int r = idx / valid_n;
        int c = idx % valid_n;
        p.out[(m0 + r) * p.out_stride_m + (n0 + c)] = neg_inf;
    }
}

// Write one 16x16 FP32 tile (standard non-LTS layout: lane%16 = row, (lane/16)*4 + j = col)
// Applies optional per-KV-token kv_scale and window [ks, ke) clamping.
template <bool ApplyKvScale, bool HasBounds, bool CleanLogits>
__device__ __forceinline__ void store_tile_16x16(
    const MqaGfx946Params& p, F4 acc, F4 kv_sc,
    int64_t m_base, int64_t n_base, int lane
) {
    const int row_local = lane & 15;
    const int col_group = (lane >> 4) * 4;
    const int64_t row = m_base + row_local;
    if (row >= p.m) return;

    if constexpr (ApplyKvScale) {
        acc[0] *= kv_sc[0];
        acc[1] *= kv_sc[1];
        acc[2] *= kv_sc[2];
        acc[3] *= kv_sc[3];
    }

    int ks_val = 0;
    int ke_val = static_cast<int>(p.n);
    if constexpr (HasBounds) {
        if (p.ks) ks_val = clamp_i32(p.ks[row], 0, static_cast<int>(p.n));
        if (p.ke) ke_val = clamp_i32(p.ke[row], 0, static_cast<int>(p.n));
    }

    float* dst = p.out + row * p.out_stride_m + n_base + col_group;
    const int64_t c0 = n_base + col_group;
    const float neg_inf = -INFINITY;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int64_t col = c0 + j;
        if (col < p.n) {
            if constexpr (HasBounds) {
                if (col >= ks_val && col < ke_val) {
                    dst[j] = acc[j];
                } else if constexpr (CleanLogits) {
                    dst[j] = neg_inf;
                }
            } else {
                dst[j] = acc[j];
            }
        }
    }
}

} // namespace lightop::mqa_gfx946
