// SPDX-License-Identifier: Apache-2.0
// Hygon gfx946 (ShaoBo) INT8 Prefill MQA Logits Kernel
// Features:
//   - MLS 128x16_b8 bypass -> 64-Bank 256B-Swizzled LDS
//   - Warp-Specialized Producer-Consumer via Abarrier (4 Prod + 4/8 Cons, zero vmcnt)
//   - WDRA Dynamic VGPR Reallocation (Producer 48 VGPR -> Consumer 208/168 VGPR)
//   - Fast INT8 bias (0x4b400000) fused INT32->FP32 + ReLU + FMA (Co-Issue friendly)
#pragma once

#include "../common/mqa_gfx946_params.h"
#include "../common/mqa_gfx946_arch.h"
#include "../common/mqa_gfx946_window.h"

namespace lightop::mqa_gfx946 {

template <int BM, int BN, int STAGES, int CONS_WAVES, bool HasBounds, bool CleanLogits>
__device__ __forceinline__ void mqa_int8_producer(
    const MqaGfx946Params& p, int wave_id, int lane,
    uint32_t lds_q_base, uint32_t lds_w_base, uint32_t lds_kv_base,
    int64_t m0, int64_t n0, int valid_m, int valid_n
) {
    constexpr int TOTAL_WAVES = 4 + CONS_WAVES;
    constexpr int FULL_BASE   = 0;
    constexpr int EMPTY_BASE  = 4;
    constexpr int Q_STAGE_B   = BM * 128; // BM tokens x 128 B
    constexpr int W_STAGE_B   = BM * 4;   // BM floats
    constexpr int M_TILES     = BM / 16;  // 4 (BM=64) or 8 (BM=128)
    constexpr int KV_PHASES   = CONS_WAVES / 4; // 1 (BN=256) or 2 (BN=512)

    if (wave_id == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            abar_init(FULL_BASE  + s, 4);          // Producer 4 waves
            abar_init(EMPTY_BASE + s, CONS_WAVES); // Consumer 4 or 8 waves
        }
    }
    ebar_sync(0, TOTAL_WAVES);

    // Phase 0: Cooperatively load KV (BN x 128 B) into lds_kv_base (in 32 KB phases)
    #pragma unroll
    for (int kv_p = 0; kv_p < KV_PHASES; ++kv_p) {
        // Each of the 4 producer waves loads 4 tiles of 16x128 B (= 64 KV tokens = 8 KB)
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int n_local = kv_p * 256 + wave_id * 64 + t * 16;
            const int vrows = tail_len(valid_n - n_local, 16);
            const int64_t kv_row = vrows > 0 ? (n0 + n_local) : n0;
            const uint32_t dst = lds_kv_base + static_cast<uint32_t>((wave_id * 4 + t) * 2048);
            if (vrows == 16) {
                mls_load_128x16_b8_t(make_mls_desc_b8_128x16<false>(p.kv + kv_row * p.kv_stride_n, static_cast<int>(p.kv_stride_n)), dst);
            } else if (vrows > 0) {
                mls_load_128x16_b8_t(make_mls_desc_b8_128x16<true>(p.kv + kv_row * p.kv_stride_n, static_cast<int>(p.kv_stride_n), vrows), dst);
            }
        }
        wait_vm0();
        ebar_sync(1, TOTAL_WAVES); // Consumers read this 256-token KV phase into VGPR
        ebar_sync(2, TOTAL_WAVES); // Safe to reuse lds_kv_base
    }

    // Phase 1: Stream Q (head h = 0..H-1) & weights into STAGES ring buffer via Abarrier
    const int H = static_cast<int>(p.h);
    const int q_stride_m = static_cast<int>(p.q_stride_m);
    for (int h = 0; h < H; ++h) {
        const int s = h % STAGES;
        if (h >= STAGES) {
            const int empty_phase = ((h - STAGES) / STAGES) & 1;
            abar_try_wait(EMPTY_BASE + s, empty_phase);
        }

        // Load BM weights for head h into lds_w_base + s * W_STAGE_B
        float* lds_w = reinterpret_cast<float*>(uintptr_t(lds_w_base + static_cast<uint32_t>(s * W_STAGE_B)));
        for (int r = wave_id * 64 + lane; r < BM; r += 256) {
            lds_w[r] = (r < valid_m) ? p.weights[(m0 + r) * p.weights_stride_m + h] : 0.0f;
        }

        // Track MLS Q bypass loads directly with FULL[s] Abarrier!
        abar_seq(FULL_BASE + s);
        const uint32_t q_stage_dst = lds_q_base + static_cast<uint32_t>(s * Q_STAGE_B);
        #pragma unroll
        for (int mt = wave_id; mt < M_TILES; mt += 4) {
            const int m_local = mt * 16;
            const int vrows = tail_len(valid_m - m_local, 16);
            const int64_t q_row = vrows > 0 ? (m0 + m_local) : m0;
            const uint8_t* q_ptr = p.q + q_row * p.q_stride_m + h * p.q_stride_h;
            const uint32_t dst = q_stage_dst + static_cast<uint32_t>(mt * 2048);
            if (vrows == 16) {
                mls_load_128x16_b8_t(make_mls_desc_b8_128x16<false>(q_ptr, q_stride_m), dst);
            } else if (vrows > 0) {
                mls_load_128x16_b8_t(make_mls_desc_b8_128x16<true>(q_ptr, q_stride_m, vrows), dst);
            }
        }
        abar_arrive(FULL_BASE + s);
    }
}

template <int BM, int BN, int STAGES, int CONS_WAVES, bool HasBounds, bool CleanLogits>
__device__ __forceinline__ void mqa_int8_consumer(
    const MqaGfx946Params& p, int cons_wave, int lane,
    uint32_t lds_q_base, uint32_t lds_w_base, uint32_t lds_kv_base,
    int64_t m0, int64_t n0, int valid_m, int valid_n
) {
    constexpr int TOTAL_WAVES = 4 + CONS_WAVES;
    constexpr int FULL_BASE   = 0;
    constexpr int EMPTY_BASE  = 4;
    constexpr int Q_STAGE_B   = BM * 128;
    constexpr int W_STAGE_B   = BM * 4;
    constexpr int M_TILES     = BM / 16;        // 4 or 8
    constexpr int KV_PHASES   = CONS_WAVES / 4; // 1 (BN=256) or 2 (BN=512)

    ebar_sync(0, TOTAL_WAVES); // Wait for abarrier_init

    // Each Consumer Wave owns 64 KV tokens (4 tiles of 16x128 B -> 32 VGPR resident!)
    I4 kv[4][2];
    const int my_kv_phase = cons_wave / 4;
    const int my_kv_slot  = cons_wave & 3;

    #pragma unroll
    for (int kv_p = 0; kv_p < KV_PHASES; ++kv_p) {
        ebar_sync(1, TOTAL_WAVES);
        if (kv_p == my_kv_phase) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint32_t src = lds_kv_base + static_cast<uint32_t>((my_kv_slot * 4 + t) * 2048);
                kv[t][0] = ds_read_16x64_b8<0>(src);
                kv[t][1] = ds_read_16x64_b8<1024>(src);
            }
            wait_lgkm0();
        }
        ebar_sync(2, TOTAL_WAVES);
    }

    // Load per-KV-token float scales into VGPR (reused across all M_TILES at epilogue)
    F4 kv_sc[4];
    const int col_group = (lane >> 4) * 4;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int64_t c0 = n0 + cons_wave * 64 + nt * 16 + col_group;
        if (p.kv_scale) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                kv_sc[nt][j] = (c0 + j < p.n) ? p.kv_scale[c0 + j] : 1.0f;
            }
        } else {
            kv_sc[nt] = {1.0f, 1.0f, 1.0f, 1.0f};
        }
    }

    // FP32 accumulators: M_TILES x 4 tiles of 16x16 (64 VGPR for BM=64, 128 VGPR for BM=128)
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
    const I4 bias_init = int8_dot_init();

    // Main Head Loop: consume Q from ring buffer via Abarrier
    for (int h = 0; h < H; ++h) {
        const int s     = h % STAGES;
        const int phase = (h / STAGES) & 1;

        abar_try_wait(FULL_BASE + s, phase);

        const uint32_t q_stage_src = lds_q_base + static_cast<uint32_t>(s * Q_STAGE_B);
        const float*   lds_w       = reinterpret_cast<const float*>(uintptr_t(lds_w_base + static_cast<uint32_t>(s * W_STAGE_B)));

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t q_src = q_stage_src + static_cast<uint32_t>(mt * 2048);
            const I4 q0 = ds_read_16x64_b8<0>(q_src);
            const I4 q1 = ds_read_16x64_b8<1024>(q_src);
            const float w = lds_w[mt * 16 + row_in_16];
            wait_lgkm0();

            // Paired dot128 issuing for latency hiding & AI-MMAC / VALU Co-Issue!
            I4 d0 = dot128_int8(q0, q1, kv[0][0], kv[0][1], bias_init);
            I4 d1 = dot128_int8(q0, q1, kv[1][0], kv[1][1], bias_init);
            sum[mt][0] = accumulate_int8_relu_fma(sum[mt][0], d0, w);
            I4 d2 = dot128_int8(q0, q1, kv[2][0], kv[2][1], bias_init);
            sum[mt][1] = accumulate_int8_relu_fma(sum[mt][1], d1, w);
            I4 d3 = dot128_int8(q0, q1, kv[3][0], kv[3][1], bias_init);
            sum[mt][2] = accumulate_int8_relu_fma(sum[mt][2], d2, w);
            sum[mt][3] = accumulate_int8_relu_fma(sum[mt][3], d3, w);
        }

        if (h + STAGES < H) {
            abar_arrive(EMPTY_BASE + s);
        }
    }

    // Epilogue: apply kv_scale + window clamping and write out[M, N]
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            store_tile_16x16<true, HasBounds, CleanLogits>(
                p, sum[mt][nt], kv_sc[nt], m0 + mt * 16, n0 + cons_wave * 64 + nt * 16, lane);
        }
    }
}

// 8-Wave WDRA Kernel (4 Producer: PROD_VGPR, 4 Consumer: CONS_VGPR)
template <int BM, int BN, int STAGES, int PROD_VGPR, int CONS_VGPR, bool HasBounds, bool CleanLogits>
__attribute__((hcu_wdra_waves_per_tg(8)))
__global__ void mqa_gfx946_int8_w8_kernel(MqaGfx946Params p) {
    // WDRA rule: zero VGPR usage before wave_id branch!
    const int wave_id = __builtin_hcu_get_wave_id();
    constexpr int Q_RING_BYTES = STAGES * (BM * 128 + BM * 4);
    constexpr int KV_BUF_BYTES = 32768; // 256 x 128 B
    constexpr int SMEM_BYTES   = Q_RING_BYTES > KV_BUF_BYTES ? Q_RING_BYTES : KV_BUF_BYTES;
    __shared__ __align__(256) uint8_t smem[SMEM_BYTES];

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
            mqa_int8_producer<BM, BN, STAGES, 4, HasBounds, CleanLogits>(
                p, wave_id, lane, base, base + STAGES * BM * 128, base, m0, n0, valid_m, valid_n);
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
            mqa_int8_consumer<BM, BN, STAGES, 4, HasBounds, CleanLogits>(
                p, wave_id - 4, lane, base, base + STAGES * BM * 128, base, m0, n0, valid_m, valid_n);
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

// 12-Wave WDRA Kernel (4 Producer: PROD_VGPR, 8 Consumer: CONS_VGPR -> 2 Cons/SIMD Co-Issue!)
template <int BM, int BN, int STAGES, int PROD_VGPR, int CONS_VGPR, bool HasBounds, bool CleanLogits>
__attribute__((hcu_wdra_waves_per_tg(12)))
__global__ void mqa_gfx946_int8_w12_kernel(MqaGfx946Params p) {
    const int wave_id = __builtin_hcu_get_wave_id();
    constexpr int Q_RING_BYTES = STAGES * (BM * 128 + BM * 4);
    constexpr int KV_BUF_BYTES = 32768;
    constexpr int SMEM_BYTES   = Q_RING_BYTES > KV_BUF_BYTES ? Q_RING_BYTES : KV_BUF_BYTES;
    __shared__ __align__(256) uint8_t smem[SMEM_BYTES];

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
            mqa_int8_producer<BM, BN, STAGES, 8, HasBounds, CleanLogits>(
                p, wave_id, lane, base, base + STAGES * BM * 128, base, m0, n0, valid_m, valid_n);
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
            mqa_int8_consumer<BM, BN, STAGES, 8, HasBounds, CleanLogits>(
                p, wave_id - 4, lane, base, base + STAGES * BM * 128, base, m0, n0, valid_m, valid_n);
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
            mqa_int8_consumer<BM, BN, STAGES, 8, HasBounds, CleanLogits>(
                p, wave_id - 4, lane, base, base + STAGES * BM * 128, base, m0, n0, valid_m, valid_n);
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
