#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_OBJ="${DIR}/build/mqa_gfx946_dispatch.o"
mkdir -p "${DIR}/build"

echo "=== Compiling gfx946 MQA Logits (INT8 / FP8 / MXFP8 / MXFP4, WDRA 24/232 & 24/180) ==="
hipcc -c --offload-arch=gfx946 -std=c++17 -O3 \
    -Wno-return-type-void-func -Wno-pass-failed -Wno-inline-asm \
    -mllvm -vgpr-greedy-alloc-mode=local-wave \
    -I"${DIR}" \
    "${DIR}/dispatch/-x hip "${DIR}/dispatch/mqa_gfx946_dispatch.cu"" \
    -o "${OUT_OBJ}"

echo "=== Compile SUCCESS: ${OUT_OBJ} ==="
ls -lh "${OUT_OBJ}"

HIPCC_BIN="$(readlink -f "$(which hipcc)")"
OBJDUMP="$(dirname "${HIPCC_BIN}")/../llvm/bin/llvm-objdump"
if [[ ! -x "${OBJDUMP}" ]]; then
    OBJDUMP="$(which llvm-objdump 2>/dev/null || true)"
fi

if [[ -n "${OBJDUMP}" && -x "${OBJDUMP}" ]]; then
    echo "=== Auditing gfx946 ISA Instructions (${OBJDUMP}) ==="
    "${OBJDUMP}" -d "${OUT_OBJ}" > "${DIR}/build/mqa_gfx946.asm"
    for pat in s_set_vgpr_size s_abarrier_init s_abarrier_seq s_abarrier_arrive s_abarrier_try_wait s_ebarrier_sync matrix_load_128x16_b8 matrix_load_128x16_b4 ds_read_matrix_trans_format ds_scale_copy_ds2buf v_mmac_i32_16x16x32_i8 v_mmac_f32_16x16x32_fp8_fp8 v_mmac_scale_f32_16x16x32 v_mmac_scale_f32_16x16x64_fp4 scratch_load scratch_store; do
        cnt=$(grep -c "${pat}" "${DIR}/build/mqa_gfx946.asm" || true)
        printf "  %-32s : %d\n" "${pat}" "${cnt}"
    done
fi
