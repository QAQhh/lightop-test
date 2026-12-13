// SPDX-License-Identifier: Apache-2.0
// Hygon gfx946 (ShaoBo) Hardware Primitives:
//   - MLS Load (128x16_b8 / 128x16_b4, bypass->LDS 64-Bank 256B Swizzle)
//   - DS_READ_MATRIX (trans_format_i8 / trans_format_u4)
//   - Abarrier (31-bit async tx tracking + phase flip) & Ebarrier (24-bit sync)
//   - WDRA (get_wave_id + s_set_vgpr_size)
//   - 8 KB Dedicated Scale Buffer (ds_scale_copy_ds2buf + M0 + s_nop 0)
//   - V_MMAC (INT8 / FP8) & V_MMAC_SCALE (MXFP8 / MXFP4)
#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace lightop::mqa_gfx946 {

using I2        = int   __attribute__((ext_vector_type(2)));
using I4        = int   __attribute__((ext_vector_type(4)));
using F2        = float __attribute__((ext_vector_type(2)));
using F4        = float __attribute__((ext_vector_type(4)));
using LdsI32Ptr = int   __attribute__((address_space(3)))*;

__device__ __forceinline__ LdsI32Ptr to_lds_ptr(uint32_t byte_addr) {
    return reinterpret_cast<LdsI32Ptr>(uintptr_t(byte_addr));
}

__device__ __forceinline__ uint32_t lds_addr_of(const void* smem_ptr) {
    return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(smem_ptr));
}

// =========================================================================
// 1. Synchronization Primitives (Abarrier + Ebarrier + Waitcnt)
// =========================================================================
__device__ __forceinline__ void wait_vm0() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

__device__ __forceinline__ void wait_lgkm0() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

__device__ __forceinline__ void ebar_sync(int ebar_id, int wave_cnt) {
    __builtin_hcu_s_ebarrier_sync_cnt(ebar_id, wave_cnt);
}

__device__ __forceinline__ void abar_init(int abar_id, int wave_cnt) {
    __builtin_hcu_s_abarrier_init(abar_id, wave_cnt);
}

__device__ __forceinline__ void abar_inv(int abar_id) {
    __builtin_hcu_s_abarrier_inv(abar_id);
}

__device__ __forceinline__ void abar_seq(int abar_id) {
    __builtin_hcu_s_abarrier_seq(abar_id);
}

__device__ __forceinline__ void abar_arrive(int abar_id) {
    (void)__builtin_hcu_s_abarrier_arrive(abar_id);
}

__device__ __forceinline__ void abar_try_wait(int abar_id, int phase) {
    (void)__builtin_hcu_s_abarrier_try_wait(abar_id, phase);
}

// =========================================================================
// 2. MLS Resource Descriptor & Matrix Load (Global -> 64-Bank LDS Bypass)
// =========================================================================
// B8 (INT8 / FP8 / MXFP8):
//   matrix_load_128x16_b8 with t=true, lds (bypass) loads 16 tokens x 128 B = 2048 B (2 KB)
//   into 64-Bank 256B-swizzled LDS (K-major, ready for ds_read_matrix_trans_format_i8).
template <bool Tail = false>
__device__ __forceinline__ I4 make_mls_desc_b8_128x16(
    const uint8_t* src, int stride_bytes, int valid_rows = 16
) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    int ctrl = 0;
    if constexpr (Tail) {
        ctrl |= (16 - valid_rows) << 8;
    }
    return {static_cast<int>(addr), static_cast<int>(addr >> 32), stride_bytes, ctrl};
}

__device__ __forceinline__ void mls_load_128x16_b8_t(I4 desc, uint32_t lds_byte_addr) {
    const uint32_t off = lds_byte_addr | 0x80000000u; // bit31 = bypass -> LDS
    asm volatile("s_nop 0\n\tmatrix_load_128x16_b8 %0, %1, moffset:0 t lds"
                 : : "s"(desc), "s"(off) : "memory");
}

// B4 (OCP MXFP4 compact):
//   matrix_load_128x16_b4 with t=true, bps=true loads 16 tokens x 128 FP4 (= 16 x 64 B = 1 KB)
//   in ONE instruction! Auto-tracked by s_abarrier_seq!
template <bool Tail = false>
__device__ __forceinline__ I4 make_mls_desc_b4_128x16(
    const uint8_t* src, int stride_fp4_elems, int valid_rows = 16
) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    int ctrl = 0;
    if constexpr (Tail) {
        ctrl |= (16 - valid_rows) << 8;
    }
    return {static_cast<int>(addr), static_cast<int>(addr >> 32), stride_fp4_elems, ctrl};
}

__device__ __forceinline__ void mls_load_128x16_b4_t(I4 desc, uint32_t lds_byte_addr) {
    __builtin_hcu_matrix_load_128x16_b4(
        desc, to_lds_ptr(lds_byte_addr), /*moffset=*/0,
        /*t=*/true, /*r=*/false, /*glc=*/false, /*slc=*/false, /*bps=*/true);
}

// =========================================================================
// 3. DS_READ_MATRIX (64-Bank LDS -> VGPR in exact MMAC Layout)
// =========================================================================
// B8 (INT8 / FP8 / MXFP8): reads 16x64_b8 (1 KB = 4 VGPR = 2 tiles of 16x32)
// Call twice with OffsetBytes = 0 and 1024 to cover D = 128.
template <int OffsetBytes = 0>
__device__ __forceinline__ I4 ds_read_16x64_b8(uint32_t lds_byte_addr) {
    return __builtin_bit_cast(
        I4, __builtin_hcu_ds_read_matrix_trans_format_i8(
                to_lds_ptr(lds_byte_addr), OffsetBytes, /*row=*/3, /*col=*/1, /*alt=*/0));
}

// B4 (OCP MXFP4): reads 16x128_b4 (1 KB = 4 VGPR = 2 tiles of 16x64)
// ONE instruction covers the ENTIRE D = 128 for 16 tokens!
// (ShB DS PPT p.22: element=0x0, row=0x4(128), col=0x1(16), alt=0x0 -> transpose_16x128_b4)
template <int OffsetBytes = 0>
__device__ __forceinline__ I4 ds_read_16x128_b4(uint32_t lds_byte_addr) {
    return __builtin_bit_cast(
        I4, __builtin_hcu_ds_read_matrix_trans_format_u4(
                to_lds_ptr(lds_byte_addr), OffsetBytes, /*row=*/4, /*col=*/1, /*alt=*/0));
}

// =========================================================================
// 4. Dedicated 8 KB Scale Buffer Helpers (MXFP8 & MXFP4)
// =========================================================================
// Copy 16 tokens x 4 UE8M0 (= 16 Dwords = 64 B = 4 consecutive rows in Scale Buffer)
// in a SINGLE ds_scale_copy_ds2buf instruction (opctrl=2 Dword)!
__device__ __forceinline__ void copy_16x4_scale_to_buf(
    uint32_t lds_sf_byte_addr, int scale_row_start, int lane
) {
    if (lane < 16) {
        __builtin_hcu_ds_scale_copy_ds2buf(
            to_lds_ptr(lds_sf_byte_addr + static_cast<uint32_t>(lane * 4)),
            scale_row_start, /*opctrl=*/2, /*offset0=*/0, /*offset1=*/0);
    }
}

// Set M0 for V_MMAC_SCALE: M0[8:0] = scale_a_row, M0[24:16] = scale_b_row
// MUST follow with s_nop 0 to satisfy gfx946 M0 -> MMAC_SCALE 1-cycle hazard!
__device__ __forceinline__ void set_scale_m0(int scale_a_row, int scale_b_row) {
    const int m0_val = ((scale_b_row & 0x1FF) << 16) | (scale_a_row & 0x1FF);
    asm volatile("s_mov_b32 m0, %0\n\ts_nop 0" :: "s"(m0_val) : "m0");
}

// =========================================================================
// 5. V_MMAC & V_MMAC_SCALE Wrappers (K = D = 128)
// =========================================================================
// INT8: 4x v_mmac_i32_16x16x32_i8 (K = 128)
__device__ __forceinline__ I4 dot128_int8(I4 a0, I4 a1, I4 b0, I4 b1, I4 init) {
    I4 c = init;
    c = __builtin_hcu_mmac_i32_16x16x32_i8(I2{a0[0], a0[1]}, I2{b0[0], b0[1]}, c);
    c = __builtin_hcu_mmac_i32_16x16x32_i8(I2{a0[2], a0[3]}, I2{b0[2], b0[3]}, c);
    c = __builtin_hcu_mmac_i32_16x16x32_i8(I2{a1[0], a1[1]}, I2{b1[0], b1[1]}, c);
    c = __builtin_hcu_mmac_i32_16x16x32_i8(I2{a1[2], a1[3]}, I2{b1[2], b1[3]}, c);
    return c;
}

// FP8 (E4M3): 4x v_mmac_f32_16x16x32_fp8_fp8 (K = 128)
__device__ __forceinline__ F4 dot128_fp8(I4 a0, I4 a1, I4 b0, I4 b1, F4 init) {
    F4 c = init;
    c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(I2{a0[0], a0[1]}, I2{b0[0], b0[1]}, c);
    c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(I2{a0[2], a0[3]}, I2{b0[2], b0[3]}, c);
    c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(I2{a1[0], a1[1]}, I2{b1[0], b1[1]}, c);
    c = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8(I2{a1[2], a1[3]}, I2{b1[2], b1[3]}, c);
    return c;
}

// MXFP8 (E4M3 + UE8M0 Scale Buffer): 4x v_mmac_scale_f32_16x16x32_f8f6f4 (RealABTypeId=0: FP8xFP8)
template <int SaOff, int SbOff>
__device__ __forceinline__ F4 dot128_mxfp8(I4 a0, I4 a1, I4 b0, I4 b1, F4 init) {
    F4 c = init;
    c = __builtin_hcu_mmac_scale_f32_16x16x32_f8f6f4_lit_lts(I2{a0[0], a0[1]}, I2{b0[0], b0[1]}, c, 0, false, false, SaOff + 0, SbOff + 0);
    c = __builtin_hcu_mmac_scale_f32_16x16x32_f8f6f4_lit_lts(I2{a0[2], a0[3]}, I2{b0[2], b0[3]}, c, 0, false, false, SaOff + 1, SbOff + 1);
    c = __builtin_hcu_mmac_scale_f32_16x16x32_f8f6f4_lit_lts(I2{a1[0], a1[1]}, I2{b1[0], b1[1]}, c, 0, false, false, SaOff + 2, SbOff + 2);
    c = __builtin_hcu_mmac_scale_f32_16x16x32_f8f6f4_lit_lts(I2{a1[2], a1[3]}, I2{b1[2], b1[3]}, c, 0, false, false, SaOff + 3, SbOff + 3);
    return c;
}

// MXFP4 (E2M1 + UE8M0 Scale Buffer): ONLY 2x v_mmac_scale_f32_16x16x64_fp4 (K = 128)!
// Each instruction consumes K=64 (2 MX blocks -> hardware auto-reads row and row+1).
template <int SaOff, int SbOff>
__device__ __forceinline__ F4 dot128_mxfp4(I4 a, I4 b, F4 init) {
    F4 c = init;
    c = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(I2{a[0], a[1]}, I2{b[0], b[1]}, c, false, false, SaOff + 0, SbOff + 0);
    c = __builtin_hcu_mmac_scale_f32_16x16x64_fp4_lit_lts(I2{a[2], a[3]}, I2{b[2], b[3]}, c, false, false, SaOff + 2, SbOff + 2);
    return c;
}

// =========================================================================
// 6. Fast ReLU + Weighted FMA (Co-Issue Friendly VALU)
// =========================================================================
__device__ __forceinline__ float fast_relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

__device__ __forceinline__ F4 accumulate_relu_fma(F4 sum, F4 dot, float w) {
    F2 w2 = {w, w};
    F4 act = {fast_relu(dot[0]), fast_relu(dot[1]), fast_relu(dot[2]), fast_relu(dot[3])};
    sum.xy = act.xy * w2 + sum.xy;
    sum.zw = act.zw * w2 + sum.zw;
    return sum;
}

// Signed INT8 fast bias trick (D=128 -> |dot| <= 2^21 < 2^22):
// Initializing int32 acc to 0x4b400000 (12582912.0f) lets bit_cast<float>(acc) - 12582912.0f
// convert INT32 -> FP32 in 1 VALU op, and clamping >= 0x4b400000 fuses ReLU!
constexpr int   kInt8DotBiasBits = 0x4b400000;
constexpr float kInt8DotBiasVal  = 12582912.0f;

__device__ __forceinline__ I4 int8_dot_init() {
    return {kInt8DotBiasBits, kInt8DotBiasBits, kInt8DotBiasBits, kInt8DotBiasBits};
}

__device__ __forceinline__ F4 accumulate_int8_relu_fma(F4 sum, I4 biased_dot, float w) {
    F2 w2 = {w, w};
    F4 act;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int clamped = biased_dot[i] > kInt8DotBiasBits ? biased_dot[i] : kInt8DotBiasBits;
        act[i] = __builtin_bit_cast(float, clamped) - kInt8DotBiasVal;
    }
    sum.xy = act.xy * w2 + sum.xy;
    sum.zw = act.zw * w2 + sum.zw;
    return sum;
}

} // namespace lightop::mqa_gfx946
