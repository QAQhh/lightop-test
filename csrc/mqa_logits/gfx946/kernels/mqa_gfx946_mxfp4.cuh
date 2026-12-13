// SPDX-License-Identifier: Apache-2.0
// Hygon gfx946 (ShaoBo) OCP MXFP4 Prefill MQA Logits Kernel
// Features:
//   - Compact FP4 (E2M1, 2 elems/byte): D=128 is only 64 B/token!
//   - 1x matrix_load_128x16_b4 (t=true, bps=true) loads 16 tokens x 128 FP4 = 1 KB into 64-Bank LDS
//   - 1x ds_read_matrix_trans_format_u4 (row=4, col=1) reads 16x128 FP4 into 4 VGPR
//   - Resident KV (64 tokens x 128 FP4) takes ONLY 16 VGPR/lane (half of FP8/INT8!)
//   - 2x v_mmac_scale_f32_16x16x64_fp4_lit_lts computes full D=128 with 8 KB Scale Buffer UE8M0
//   - Supports 8-Wave (64x256, 128x256) and 12-Wave (64x512, 128x512 mega-tile!) WDRA + Co-Issue
#pragma once

#include "../common/mqa_gfx946_params.h"
#include "../common/mqa_gfx946_arch.h"
#include "../common/mqa_gfx946_window.h"

namespace lightop::mqa_gfx946 {

template <int BM, int BN, int STAGES, int CONS_WAVES, bool HasBounds, bool CleanLogits>
__device__ __forceinline__ void mqa_mxfp4_producer(
    const MqaGfx946Params& p, int wave_id, int lane,
    uint32_t lds_q_base, uint32_t lds_w_base, uint32_t lds_sf_base, uint32_t lds_kv_base,
    int64_t m0, int64_t n0, int valid_m, int valid_n
) {
    constexpr int TOTAL_WAVES = 4 + CONS_WAVES;
    constexpr int FULL_BASE   = 0;
    constexpr int EMPTY_BASE  = 4;
    constexpr int Q_STAGE_B   = BM * 64;        // BM tokens x 64 B (128 FP4)
    constexpr int W_STAGE_B   = BM * 4;
    constexpr int M_TILES     = BM / 16;        // 4 (BM=64) or 8 (BM=128)
    constexpr int KV_PHASES   = CONS_WAVES / 4; // 1 (BN=256) or 2 (BN=512)
    constexpr int KV_SF_ROWS  = BN / 4;         // 64 (BN=256) or 128 (BN=512)
    constexpr int Q_SF_ROWS   = BM / 4;         // 16 (BM=64)  or 32  (BM=128)

    if (wave_id == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            abar_init(FULL_BASE  + s, 4);
            abar_init(EMPTY_BASE + s, CONS_WAVES);
        }
    }
    ebar_sync(0, TOTAL_WAVES);

    // Phase 0: Load KV (BN x 64 B compact FP4) + KV UE8M0 scales permanently into Scale Buffer
    const int kv_stride_fp4 = static_cast<int>(p.kv_stride_n * 2); // MLS b4 stride is in FP4 elements
    #pragma unroll
    for (int kv_p = 0; kv_p < KV_PHASES; ++kv_p) {
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int n_local = kv_p * 256 + wave_id * 64 + t * 16;
            const int vrows = tail_len(valid_n - n_local, 16);
            const int64_t kv_row = vrows > 0 ? (n0 + n_local) : n0;
            const uint32_t dst = lds_kv_base + static_cast<uint32_t>((wave_id * 4 + t) * 1024);
            if (vrows == 16) {
                mls_load_128x16_b4_t(make_mls_desc_b4_128x16<false>(p.kv + kv_row * p.kv_stride_n, kv_stride_fp4), dst);
            } else if (vrows > 0) {
                mls_load_128x16_b4_t(make_mls_desc_b4_128x16<true>(p.kv + kv_row * p.kv_stride_n, kv_stride_fp4, vrows), dst);
            }
        }
        // Stage 64 KV token scales (64 uint32 = 256 B) per producer wave -> Scale Buffer
        uint32_t* lds_sf = reinterpret_cast<uint32_t*>(uintptr_t(lds_sf_base + static_cast<uint32_t>(wave_id * 256)));
        const int n_base = kv_p * 256 + wave_id * 64;
        lds_sf[lane] = (n_base + lane < valid_n) ? p.sf_kv[n0 + n_base + lane] : 0x7f7f7f7fu;
        wait_lgkm0();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int scale_row = (kv_p * 16 + wave_id * 4 + t) * 4;
            copy_16x4_scale_to_buf(lds_sf_base + static_cast<uint32_t>(wave_id * 256 + t * 64), scale_row, lane);
        }
        wait_lgkm0();
        wait_vm0();
        ebar_sync(1, TOTAL_WAVES);
        ebar_sync(2, TOTAL_WAVES);
    }

    // Phase 1: Stream Q (compact FP4) + Q UE8M0 scales + weights along H via Abarrier
    const int H = static_cast<int>(p.h);
    const int q_stride_fp4 = static_cast<int>(p.q_stride_m * 2);
    for (int h = 0; h < H; ++h) {
        const int s = h % STAGES;
        if (h >= STAGES) {
            const int empty_phase = ((h - STAGES) / STAGES) & 1;
            abar_try_wait(EMPTY_BASE + s, empty_phase);
        }

        // Load weights & Q scales into LDS, then push Q scales into Scale Buffer stage s
        float*    lds_w  = reinterpret_cast<float*>(uintptr_t(lds_w_base + static_cast<uint32_t>(s * W_STAGE_B)));
        uint32_t* lds_sf = reinterpret_cast<uint32_t*>(uintptr_t(lds_sf_base));
        for (int r = wave_id * 64 + lane; r < BM; r += 256) {
            lds_w[r]  = (r < valid_m) ? p.weights[(m0 + r) * p.weights_stride_m + h] : 0.0f;
            lds_sf[r] = (r < valid_m) ? p.sf_q[(m0 + r) * p.sf_q_stride_m + h]       : 0x7f7f7f7fu;
        }
        wait_lgkm0();
        const int q_sf_stage_row = KV_SF_ROWS + s * Q_SF_ROWS;
        #pragma unroll
        for (int mt = wave_id; mt < M_TILES; mt += 4) {
            copy_16x4_scale_to_buf(lds_sf_base + static_cast<uint32_t>(mt * 64), q_sf_stage_row + mt * 4, lane);
        }
        wait_lgkm0();

        // Hardware-tracked MLS B4 Q load (only 1 KB per 16 tokens!)
        abar_seq(FULL_BASE + s);
        const uint32_t q_stage_dst = lds_q_base + static_cast<uint32_t>(s * Q_STAGE_B);
        #pragma unroll
        for (int mt = wave_id; mt < M_TILES; mt += 4) {
            const int m_local = mt * 16;
            const int vrows = tail_len(valid_m - m_local, 16);
            const int64_t q_row = vrows > 0 ? (m0 + m_local) : m0;
            const uint8_t* q_ptr = p.q + q_row * p.q_stride_m + h * p.q_stride_h;
            const uint32_t dst = q_stage_dst + static_cast<uint32_t>(mt * 1024);
            if (vrows == 16) {
                mls_load_128x16_b4_t(make_mls_desc_b4_128x16<false>(q_ptr, q_stride_fp4), dst);
            } else if (vrows > 0) {
                mls_load_128x16_b4_t(make_mls_desc_b4_128x16<true>(q_ptr, q_stride_fp4, vrows), dst);
            }
        }
        abar_arrive(FULL_BASE + s);
    }
}

template <int BM, int BN, int STAGES, int CONS_WAVES, bool HasBounds, bool CleanLogits>
__device__ __forceinline__ void mqa_mxfp4_consumer(
    const MqaGfx946Params& p, int cons_wave, int lane,
    uint32_t lds_q_base, uint32_t lds_w_base, uint32_t lds_kv_base,
    int64_t m0, int64_t n0, int valid_m, int valid_n
) {
    constexpr int TOTAL_WAVES = 4 + CONS_WAVES;
    constexpr int FULL_BASE   = 0;
    constexpr int EMPTY_BASE  = 4;
    constexpr int Q_STAGE_B   = BM * 64;
    constexpr int W_STAGE_B   = BM * 4;
    constexpr int M_TILES     = BM / 16;
    constexpr int KV_PHASES   = CONS_WAVES / 4;
    constexpr int KV_SF_ROWS  = BN / 4;
    constexpr int Q_SF_ROWS   = BM / 4;

    ebar_sync(0, TOTAL_WAVES);

    // Resident KV in VGPR: 64 KV tokens x 128 FP4 = ONLY 16 VGPR!!
    I4 kv[4];
    const int my_kv_phase = cons_wave / 4;
    const int my_kv_slot  = cons_wave & 3;
    #pragma unroll
    for (int kv_p = 0; kv_p < KV_PHASES; ++kv_p) {
        ebar_sync(1, TOTAL_WAVES);
        if (kv_p == my_kv_phase) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t src = lds_kv_base + static_cast<uint32_t>((my_kv_slot * 4 + t) * 1024);
                kv[t] = ds_read_16x128_b4<0>(src);
            }
            wait_lgkm0();
        }
        ebar_sync(2, TOTAL_WAVES);
    }

    // FP32 accumulators: M_TILES x 4 tiles of 16x16
    F4 sum[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            sum[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int H = static_cast<int>(p.h);
    const int row_in_16 = lane & 15;
    const F4 zero4 = {0.0f, 0.0f, 0.0f, 0.0f};
    const int my_kv_sf_base_row = cons_wave * 16;

    for (int h = 0; h < H; ++h) {
        const int s     = h % STAGES;
        const int phase = (h / STAGES) & 1;

        abar_try_wait(FULL_BASE + s, phase);

        const uint32_t q_stage_src = lds_q_base + static_cast<uint32_t>(s * Q_STAGE_B);
        const float*   lds_w       = reinterpret_cast<const float*>(uintptr_t(lds_w_base + static_cast<uint32_t>(s * W_STAGE_B)));
        const int      q_sf_base   = KV_SF_ROWS + s * Q_SF_ROWS;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t q_src = q_stage_src + static_cast<uint32_t>(mt * 1024);
            const I4 q_frag = ds_read_16x128_b4<0>(q_src); // 1 DS read = full D=128!
            const float w   = lds_w[mt * 16 + row_in_16];
            set_scale_m0(q_sf_base + mt * 4, my_kv_sf_base_row);
            wait_lgkm0();

            // Each dot128_mxfp4 is ONLY 2x v_mmac_scale_f32_16x16x64_fp4!
            // Paired issuing overlaps ReLU+FMA VALU into AI-MMAC P1 Co-Issue windows!
            F4 d0 = dot128_mxfp4<0, 0>(q_frag, kv[0], zero4);
            F4 d1 = dot128_mxfp4<0, 4>(q_frag, kv[1], zero4);
            sum[mt][0] = accumulate_relu_fma(sum[mt][0], d0, w);
            F4 d2 = dot128_mxfp4<0, 8>(q_frag, kv[2], zero4);
            sum[mt][1] = accumulate_relu_fma(sum[mt][1], d1, w);
            F4 d3 = dot128_mxfp4<0, 12>(q_frag, kv[3], zero4);
            sum[mt][2] = accumulate_relu_fma(sum[mt][2], d2, w);
            sum[mt][3] = accumulate_relu_fma(sum[mt][3], d3, w);
        }

        if (h + STAGES < H) {
            abar_arrive(EMPTY_BASE + s);
        }
    }

    const F4 unit_sc = {1.0f, 1.0f, 1.0f, 1.0f};
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            store_tile_16x16<false, HasBounds, CleanLogits>(
                p, sum[mt][nt], unit_sc, m0 + mt * 16, n0 + cons_wave * 64 + nt * 16, lane);
        }
    }
}

// 8-Wave WDRA Kernel (12 Scale Buffer slots = 3 KB)
template <int BM, int BN, int STAGES, int PROD_VGPR, int CONS_VGPR, bool HasBounds, bool CleanLogits>
__attribute__((hcu_wdra_waves_per_tg(8)))
__attribute__((hcu_scale_buffer_size(12)))
__global__ void mqa_gfx946_mxfp4_w8_kernel(MqaGfx946Params p) {
    const int wave_id = __builtin_hcu_get_wave_id();
    constexpr int Q_RING_B  = STAGES * BM * 64;
    constexpr int W_RING_B  = STAGES * BM * 4;
    constexpr int SF_TMP_B  = 1024;
    constexpr int TOTAL_Q_B = Q_RING_B + W_RING_B + SF_TMP_B;
    constexpr int KV_BUF_B  = 16384 + SF_TMP_B; // 256 x 64 B = 16 KB
    constexpr int SMEM_B    = TOTAL_Q_B > KV_BUF_B ? TOTAL_Q_B : KV_BUF_B;
    __shared__ __align__(256) uint8_t smem[SMEM_B];

    if (wave_id < 4) {
        __builtin_hcu_s_set_vgpr_size(PROD_VGPR);
        const int lane = threadIdx.x & 63;
        const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
        const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
        const int valid_m = tail_len(p.m - m0, BM);
        const int valid_n = tail_len(p.n - n0, BN);
        const uint32_t base = lds_addr_of(smem);
        const bool active = !HasBounds || tile_has_any_window(p, m0, n0, valid_m, valid_n, lane);
        if (active) {
            mqa_mxfp4_producer<BM, BN, STAGES, 4, HasBounds, CleanLogits>(
                p, wave_id, lane, base, base + Q_RING_B, base + SMEM_B - SF_TMP_B, base, m0, n0, valid_m, valid_n);
        }
    } else {
        __builtin_hcu_s_set_vgpr_size(CONS_VGPR);
        const int lane = threadIdx.x & 63;
        const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
        const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
        const int valid_m = tail_len(p.m - m0, BM);
        const int valid_n = tail_len(p.n - n0, BN);
        const uint32_t base = lds_addr_of(smem);
        const bool active = !HasBounds || tile_has_any_window(p, m0, n0, valid_m, valid_n, lane);
        if (active) {
            mqa_mxfp4_consumer<BM, BN, STAGES, 4, HasBounds, CleanLogits>(
                p, wave_id - 4, lane, base, base + Q_RING_B, base, m0, n0, valid_m, valid_n);
        } else if constexpr (CleanLogits) {
            fill_tile_neg_inf<BM, BN>(p, m0, n0, valid_m, valid_n, wave_id - 4, 4, lane);
        }
    }

    ebar_sync(0, 8);
    if (wave_id == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            abar_inv(0 + s);
            abar_inv(4 + s);
        }
    }
}

// 12-Wave WDRA Kernel (supports 64x512 AND 128x512 mega-tile! 16 Scale Buffer slots = 4 KB)
template <int BM, int BN, int STAGES, int PROD_VGPR, int CONS_VGPR, bool HasBounds, bool CleanLogits>
__attribute__((hcu_wdra_waves_per_tg(12)))
__attribute__((hcu_scale_buffer_size(16)))
__global__ void mqa_gfx946_mxfp4_w12_kernel(MqaGfx946Params p) {
    const int wave_id = __builtin_hcu_get_wave_id();
    constexpr int Q_RING_B  = STAGES * BM * 64;
    constexpr int W_RING_B  = STAGES * BM * 4;
    constexpr int SF_TMP_B  = 1024;
    constexpr int TOTAL_Q_B = Q_RING_B + W_RING_B + SF_TMP_B;
    constexpr int KV_BUF_B  = 16384 + SF_TMP_B;
    constexpr int SMEM_B    = TOTAL_Q_B > KV_BUF_B ? TOTAL_Q_B : KV_BUF_B;
    __shared__ __align__(256) uint8_t smem[SMEM_B];

    if (wave_id < 4) {
        __builtin_hcu_s_set_vgpr_size(PROD_VGPR);
        const int lane = threadIdx.x & 63;
        const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
        const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
        const int valid_m = tail_len(p.m - m0, BM);
        const int valid_n = tail_len(p.n - n0, BN);
        const uint32_t base = lds_addr_of(smem);
        const bool active = !HasBounds || tile_has_any_window(p, m0, n0, valid_m, valid_n, lane);
        if (active) {
            mqa_mxfp4_producer<BM, BN, STAGES, 8, HasBounds, CleanLogits>(
                p, wave_id, lane, base, base + Q_RING_B, base + SMEM_B - SF_TMP_B, base, m0, n0, valid_m, valid_n);
        }
    } else if (wave_id < 8) {
        __builtin_hcu_s_set_vgpr_size(CONS_VGPR);
        const int lane = threadIdx.x & 63;
        const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
        const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
        const int valid_m = tail_len(p.m - m0, BM);
        const int valid_n = tail_len(p.n - n0, BN);
        const uint32_t base = lds_addr_of(smem);
        const bool active = !HasBounds || tile_has_any_window(p, m0, n0, valid_m, valid_n, lane);
        if (active) {
            mqa_mxfp4_consumer<BM, BN, STAGES, 8, HasBounds, CleanLogits>(
                p, wave_id - 4, lane, base, base + Q_RING_B, base, m0, n0, valid_m, valid_n);
        } else if constexpr (CleanLogits) {
            fill_tile_neg_inf<BM, BN>(p, m0, n0, valid_m, valid_n, wave_id - 4, 8, lane);
        }
    } else {
        __builtin_hcu_s_set_vgpr_size(CONS_VGPR);
        const int lane = threadIdx.x & 63;
        const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
        const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
        const int valid_m = tail_len(p.m - m0, BM);
        const int valid_n = tail_len(p.n - n0, BN);
        const uint32_t base = lds_addr_of(smem);
        const bool active = !HasBounds || tile_has_any_window(p, m0, n0, valid_m, valid_n, lane);
        if (active) {
            mqa_mxfp4_consumer<BM, BN, STAGES, 8, HasBounds, CleanLogits>(
                p, wave_id - 4, lane, base, base + Q_RING_B, base, m0, n0, valid_m, valid_n);
        } else if constexpr (CleanLogits) {
            fill_tile_neg_inf<BM, BN>(p, m0, n0, valid_m, valid_n, wave_id - 4, 8, lane);
        }
    }

    ebar_sync(0, 12);
    if (wave_id == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            abar_inv(0 + s);
            abar_inv(4 + s);
        }
    }
}

} // namespace lightop::mqa_gfx946
