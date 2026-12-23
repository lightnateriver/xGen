// SPDX-License-Identifier: Apache-2.0
// M4.2: Custom 128-wide FP16 NZ-512 Softmax MicroAPI Vector Functions for Ascend 950 DT (dav-3510)
//
// Split cleanly into two lean __simd_vf__ functions (Pass 1 Max & Pass 2 Exp+HiFP8+Sum) to keep
// vector/W-register pressure minimal and avoid ccec 9.3 W-reg spill codegen issues.
//
// Input (srcUb):  NZ layout from Cube Fixpipe CO2Layout::NZ + QF322F16_PRE:
//                 - Tile 0 (cols 0..min(originN,256)-1):   at srcUb + 0,      16-col strips of [64, 16] half
//                 - Tile 1 (cols 256..originN-1, if >256): at srcUb + 64*256, 16-col strips of [64, 16] half
// Output (dstUb): In-place NZ 8-bit layout (reusing srcUb!):
//                 - Tile 0 (cols 0..n1A32-1): at dstUb + 0,      32-col strips of [64, 32] hifloat8_t
//                 - Tile 1 (cols 0..n2A32-1): at dstUb + 64*256, 32-col strips of [64, 32] hifloat8_t

#ifndef VF_SOFTMAX_NZ512_F16_H_
#define VF_SOFTMAX_NZ512_F16_H_

#include "kernel_tensor.h"
#include "vf_basic_block_utils.h"
#include "vf_softmax_dn_f16.h"

namespace FaVectorApi {
using namespace AscendC;
using namespace MicroAPI;

// Pass 1: 128-wide half Max across all 16-col NZ strips -> update maxUb & compute FP32 expMaxUb
template <bool isUpdate>
__simd_vf__ inline void ProcessVec1Nz512Pass1MaxVF(
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S16,
    const uint16_t n2S16,
    const float lnPScale)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    uint32_t len64 = 64;
    uint32_t len16 = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64);
    MaskReg preg_h16 = UpdateMask<half>(len16);

    RegTensor<half> x0, x1, x2, x3, m_lo, m_hi;
    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign(m_lo, srcUb1 + i * 256);
        LoadAlign(m_hi, srcUb1 + i * 256 + 128);
        if (likely(n1S16 == 16 && n2S16 == 16)) {
            LoadAlign(x2, srcUb2 + i * 256);
            LoadAlign(x3, srcUb2 + i * 256 + 128);
            Max(m_lo, m_lo, x2, preg_h);
            Max(m_hi, m_hi, x3, preg_h);
            for (uint16_t j = 1; j < 16; ++j) {
                LoadAlign(x0, srcUb1 + i * 256 + j * 1024);
                LoadAlign(x1, srcUb1 + i * 256 + j * 1024 + 128);
                LoadAlign(x2, srcUb2 + i * 256 + j * 1024);
                LoadAlign(x3, srcUb2 + i * 256 + j * 1024 + 128);
                Max(m_lo, m_lo, x0, preg_h);
                Max(m_hi, m_hi, x1, preg_h);
                Max(m_lo, m_lo, x2, preg_h);
                Max(m_hi, m_hi, x3, preg_h);
            }
        } else {
            for (uint16_t j = 1; j < n1S16; ++j) {
                LoadAlign(x0, srcUb1 + i * 256 + j * 1024);
                LoadAlign(x1, srcUb1 + i * 256 + j * 1024 + 128);
                Max(m_lo, m_lo, x0, preg_h);
                Max(m_hi, m_hi, x1, preg_h);
            }
            for (uint16_t j = 0; j < n2S16; ++j) {
                LoadAlign(x2, srcUb2 + i * 256 + j * 1024);
                LoadAlign(x3, srcUb2 + i * 256 + j * 1024 + 128);
                Max(m_lo, m_lo, x2, preg_h);
                Max(m_hi, m_hi, x3, preg_h);
            }
        }
        ReduceDataBlock<ReduceType::MAX>(m_lo, m_lo, preg_h);
        ReduceDataBlock<ReduceType::MAX>(m_hi, m_hi, preg_h);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + i * 32, m_lo, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + i * 32 + 16, m_hi, preg_h16);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<uint8_t> idx_cmp, raw_max_b8, cmp_max_b8;
    LoadAlign(idx_cmp, cmpIdxUb);
    LoadAlign(raw_max_b8, reinterpret_cast<__ubuf__ uint8_t *>(scratchUb));
    Gather(cmp_max_b8, raw_max_b8, idx_cmp);

    RegTensor<half> m_cur, v_ln_ps;
    m_cur = (RegTensor<half> &)cmp_max_b8;
    Duplicate(v_ln_ps, static_cast<half>(lnPScale));
    Sub(m_cur, m_cur, v_ln_ps, preg_h64);

    if constexpr (isUpdate) {
        RegTensor<half> m_old;
        LoadAlign(m_old, maxUb);
        Max(m_cur, m_cur, m_old, preg_h64);
        RegTensor<float> e_even, e_odd, v_exp_max_f32, e_tmp;
        ExpSub<float, half, RegLayout::ZERO>(e_even, m_old, m_cur, preg_h64);
        ExpSub<float, half, RegLayout::ONE>(e_odd, m_old, m_cur, preg_h64);
        Interleave(v_exp_max_f32, e_tmp, e_even, e_odd);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_exp_max_f32, preg_f);
    }
    StoreAlign<half, StoreDist::DIST_NORM_B16>(maxUb, m_cur, preg_h64);
}

// Pass 2: 128-wide half Sub + bare vexp(half) + Add(half) + 1-step Cast<hif8, half> + (optional Gather) + FP32 sumUb update
// For H3_M5_MODE >= 1: full 32-col strips skip Gather(idx_nz) via offline 32-col V permute (0.000 dB loss!).
// For isSpecOnly=true (H3_M5_MODE == 2/3): writes compacted sum_h[0..63] to scratchUb[0..63] (+ 4-block max to scratchUb[64..67]) without touching sumUb/expMaxUb!
// For isNoPass1Async=true (H3_M5_MODE == 4): zero-V_S-sync direct expMaxUb=1.0f & sumUb += sum_cur_f32!
template <bool isUpdate, bool skipFullGather = false, bool isSpecOnly = false, bool isNoPass1Async = false>
__simd_vf__ inline void ProcessVec1Nz512Pass2ExpHif8VF(
    __ubuf__ hifloat8_t *expUb1,
    __ubuf__ hifloat8_t *expUb2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *indexesUb,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S32,
    const uint16_t n2S32,
    const uint16_t n1Full32 = 0,
    const uint16_t n2Full32 = 0)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64 = 64;
    uint32_t len16 = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64);
    MaskReg preg_h16 = UpdateMask<half>(len16);

    RegTensor<uint8_t> idx_nz;
    if constexpr (!skipFullGather) {
        LoadAlign(idx_nz, indexesUb);
    } else if (unlikely(n1Full32 < n1S32 || n2Full32 < n2S32)) {
        LoadAlign(idx_nz, indexesUb);
    }

    RegTensor<half> x0, x1, x2, x3, e0, e1, e2, e3;
    RegTensor<half> v_max_lo, v_max_hi, s_lo, s_hi;
    RegTensor<hifloat8_t> p0, p1, p2, p3, p_out0, p_out1;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_lo, maxUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_hi, maxUb + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));

        if constexpr (skipFullGather) {
            for (uint16_t j = 0; j < n1Full32; ++j) {
                LoadAlign(x0, srcUb1 + i * 256 + j * 2048);
                LoadAlign(x1, srcUb1 + i * 256 + j * 2048 + 1024);
                LoadAlign(x2, srcUb1 + i * 256 + j * 2048 + 128);
                LoadAlign(x3, srcUb1 + i * 256 + j * 2048 + 1024 + 128);

                Sub(x0, x0, v_max_lo, preg_h);
                Sub(x1, x1, v_max_lo, preg_h);
                Sub(x2, x2, v_max_hi, preg_h);
                Sub(x3, x3, v_max_hi, preg_h);

                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);

                Add(s_lo, s_lo, e0, preg_h);
                Add(s_lo, s_lo, e1, preg_h);
                Add(s_hi, s_hi, e2, preg_h);
                Add(s_hi, s_hi, e3, preg_h);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, e0, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, e1, preg_h);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb1 + i * 512 + j * 2048, p0, preg_b8);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p2, e2, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p3, e3, preg_h);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb1 + i * 512 + j * 2048 + 256, p2, preg_b8);
            }
            if (unlikely(n1Full32 < n1S32)) {
                const uint16_t j = n1Full32;
                LoadAlign(x0, srcUb1 + i * 256 + j * 2048);
                LoadAlign(x1, srcUb1 + i * 256 + j * 2048 + 1024);
                LoadAlign(x2, srcUb1 + i * 256 + j * 2048 + 128);
                LoadAlign(x3, srcUb1 + i * 256 + j * 2048 + 1024 + 128);
                Sub(x0, x0, v_max_lo, preg_h);
                Sub(x1, x1, v_max_lo, preg_h);
                Sub(x2, x2, v_max_hi, preg_h);
                Sub(x3, x3, v_max_hi, preg_h);
                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);
                Add(s_lo, s_lo, e0, preg_h);
                Add(s_lo, s_lo, e1, preg_h);
                Add(s_hi, s_hi, e2, preg_h);
                Add(s_hi, s_hi, e3, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, e0, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, e1, preg_h);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                Gather(p_out0, p0, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb1 + i * 512 + j * 2048, p_out0, preg_b8);
                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p2, e2, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p3, e3, preg_h);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                Gather(p_out1, p2, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb1 + i * 512 + j * 2048 + 256, p_out1, preg_b8);
            }
            for (uint16_t j = 0; j < n2Full32; ++j) {
                LoadAlign(x0, srcUb2 + i * 256 + j * 2048);
                LoadAlign(x1, srcUb2 + i * 256 + j * 2048 + 1024);
                LoadAlign(x2, srcUb2 + i * 256 + j * 2048 + 128);
                LoadAlign(x3, srcUb2 + i * 256 + j * 2048 + 1024 + 128);

                Sub(x0, x0, v_max_lo, preg_h);
                Sub(x1, x1, v_max_lo, preg_h);
                Sub(x2, x2, v_max_hi, preg_h);
                Sub(x3, x3, v_max_hi, preg_h);

                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);

                Add(s_lo, s_lo, e0, preg_h);
                Add(s_lo, s_lo, e1, preg_h);
                Add(s_hi, s_hi, e2, preg_h);
                Add(s_hi, s_hi, e3, preg_h);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, e0, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, e1, preg_h);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb2 + i * 512 + j * 2048, p0, preg_b8);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p2, e2, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p3, e3, preg_h);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb2 + i * 512 + j * 2048 + 256, p2, preg_b8);
            }
            if (unlikely(n2Full32 < n2S32)) {
                const uint16_t j = n2Full32;
                LoadAlign(x0, srcUb2 + i * 256 + j * 2048);
                LoadAlign(x1, srcUb2 + i * 256 + j * 2048 + 1024);
                LoadAlign(x2, srcUb2 + i * 256 + j * 2048 + 128);
                LoadAlign(x3, srcUb2 + i * 256 + j * 2048 + 1024 + 128);
                Sub(x0, x0, v_max_lo, preg_h);
                Sub(x1, x1, v_max_lo, preg_h);
                Sub(x2, x2, v_max_hi, preg_h);
                Sub(x3, x3, v_max_hi, preg_h);
                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);
                Add(s_lo, s_lo, e0, preg_h);
                Add(s_lo, s_lo, e1, preg_h);
                Add(s_hi, s_hi, e2, preg_h);
                Add(s_hi, s_hi, e3, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, e0, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, e1, preg_h);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                Gather(p_out0, p0, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb2 + i * 512 + j * 2048, p_out0, preg_b8);
                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p2, e2, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p3, e3, preg_h);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                Gather(p_out1, p2, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb2 + i * 512 + j * 2048 + 256, p_out1, preg_b8);
            }
        } else {
            for (uint16_t j = 0; j < n1S32; ++j) {
                LoadAlign(x0, srcUb1 + i * 256 + j * 2048);
                LoadAlign(x1, srcUb1 + i * 256 + j * 2048 + 1024);
                LoadAlign(x2, srcUb1 + i * 256 + j * 2048 + 128);
                LoadAlign(x3, srcUb1 + i * 256 + j * 2048 + 1024 + 128);

                Sub(x0, x0, v_max_lo, preg_h);
                Sub(x1, x1, v_max_lo, preg_h);
                Sub(x2, x2, v_max_hi, preg_h);
                Sub(x3, x3, v_max_hi, preg_h);

                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);

                Add(s_lo, s_lo, e0, preg_h);
                Add(s_lo, s_lo, e1, preg_h);
                Add(s_hi, s_hi, e2, preg_h);
                Add(s_hi, s_hi, e3, preg_h);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, e0, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, e1, preg_h);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                Gather(p_out0, p0, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb1 + i * 512 + j * 2048, p_out0, preg_b8);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p2, e2, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p3, e3, preg_h);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                Gather(p_out1, p2, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb1 + i * 512 + j * 2048 + 256, p_out1, preg_b8);
            }

            for (uint16_t j = 0; j < n2S32; ++j) {
                LoadAlign(x0, srcUb2 + i * 256 + j * 2048);
                LoadAlign(x1, srcUb2 + i * 256 + j * 2048 + 1024);
                LoadAlign(x2, srcUb2 + i * 256 + j * 2048 + 128);
                LoadAlign(x3, srcUb2 + i * 256 + j * 2048 + 1024 + 128);

                Sub(x0, x0, v_max_lo, preg_h);
                Sub(x1, x1, v_max_lo, preg_h);
                Sub(x2, x2, v_max_hi, preg_h);
                Sub(x3, x3, v_max_hi, preg_h);

                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);

                Add(s_lo, s_lo, e0, preg_h);
                Add(s_lo, s_lo, e1, preg_h);
                Add(s_hi, s_hi, e2, preg_h);
                Add(s_hi, s_hi, e3, preg_h);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, e0, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, e1, preg_h);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                Gather(p_out0, p0, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb2 + i * 512 + j * 2048, p_out0, preg_b8);

                Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p2, e2, preg_h);
                Cast<hifloat8_t, half, castTraitF16ToHif8One>(p3, e3, preg_h);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                Gather(p_out1, p2, idx_nz);
                StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(expUb2 + i * 512 + j * 2048 + 256, p_out1, preg_b8);
            }
        }

        ReduceDataBlock<ReduceType::SUM>(s_lo, s_lo, preg_h);
        ReduceDataBlock<ReduceType::SUM>(s_hi, s_hi, preg_h);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + i * 32, s_lo, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + i * 32 + 16, s_hi, preg_h16);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<uint8_t> idx_cmp, raw_sum_b8, cmp_sum_b8;
    LoadAlign(idx_cmp, cmpIdxUb);
    LoadAlign(raw_sum_b8, reinterpret_cast<__ubuf__ uint8_t *>(scratchUb));
    Gather(cmp_sum_b8, raw_sum_b8, idx_cmp);
    RegTensor<half> sum_h;
    sum_h = (RegTensor<half> &)cmp_sum_b8;

    if constexpr (isSpecOnly) {
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb, sum_h, preg_h64);
        RegTensor<half> r_max;
        ReduceDataBlock<ReduceType::MAX>(r_max, sum_h, preg_h64);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + 64, r_max, preg_h16);
    } else if constexpr (isNoPass1Async) {
        RegTensor<float> sum_even, sum_odd, sum_cur_f32, sum_tmp, v_sum_old, v_one;
        Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
        Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
        Interleave(sum_cur_f32, sum_tmp, sum_even, sum_odd);
        Duplicate(v_one, static_cast<float>(1.0f));
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_one, preg_f);
        LoadAlign(v_sum_old, sumUb);
        Add(sum_cur_f32, v_sum_old, sum_cur_f32, preg_f);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_cur_f32, preg_f);
    } else {
        RegTensor<float> sum_even, sum_odd, sum_cur_f32, sum_tmp;
        Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
        Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
        Interleave(sum_cur_f32, sum_tmp, sum_even, sum_odd);

        if constexpr (isUpdate) {
            RegTensor<float> v_exp_max, v_sum_old;
            LoadAlign(v_exp_max, expMaxUb);
            LoadAlign(v_sum_old, sumUb);
            Mul(v_sum_old, v_exp_max, v_sum_old, preg_f);
            Add(sum_cur_f32, v_sum_old, sum_cur_f32, preg_f);
        }
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_cur_f32, preg_f);
    }
}

__simd_vf__ inline void CommitSpecSumHif8VF(
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *sumHScratchUb)
{
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    uint32_t len64 = 64;
    MaskReg preg_h64 = UpdateMask<half>(len64);

    RegTensor<half> sum_h;
    LoadAlign(sum_h, sumHScratchUb);

    RegTensor<float> sum_even, sum_odd, sum_cur_f32, sum_tmp, v_sum_old, v_one;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
    Interleave(sum_cur_f32, sum_tmp, sum_even, sum_odd);

    Duplicate(v_one, static_cast<float>(1.0f));
    StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_one, preg_f);

    LoadAlign(v_sum_old, sumUb);
    Add(sum_cur_f32, v_sum_old, sum_cur_f32, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_cur_f32, preg_f);
}

__aicore__ inline void MaskNz512TailHalf(
    const LocalTensor<half> &srcTensor,
    const uint32_t tileOffsetHalf,
    const uint32_t validCols,
    const uint32_t align16,
    const uint32_t align32)
{
    half minHalf = static_cast<half>(-30000.0f);
    uint32_t rem = validCols & 15;
    if (rem != 0) {
        uint32_t stripOff = tileOffsetHalf + (validCols >> 4) * (64 * 16);
        for (uint32_t r = 0; r < 64; ++r) {
            for (uint32_t c = rem; c < 16; ++c) {
                srcTensor.SetValue(stripOff + r * 16 + c, minHalf);
            }
        }
    }
    if (align16 < align32) {
        uint32_t padOff = tileOffsetHalf + (align16 >> 4) * (64 * 16);
        Duplicate(srcTensor[padOff], minHalf, 64 * 16);
    }
    PipeBarrier<PIPE_ALL>();
}

template <bool isUpdate>
__aicore__ inline void ProcessVec1VfNz512F16(
    const LocalTensor<hifloat8_t> &dstTensor,
    const LocalTensor<float> &expSumTensor,
    const LocalTensor<half> &maxTensor,
    const LocalTensor<half> &srcTensor,
    const LocalTensor<float> &expMaxTensor,
    const LocalTensor<uint8_t> &scratchBuf,
    const LocalTensor<uint8_t> &indexesTensor,
    const uint32_t originN,
    const float lnPScale,
    const TEventID vToSId = 0)
{
    const uint32_t n1 = (originN > 256) ? 256 : originN;
    const uint32_t n2 = (originN > 256) ? (originN - 256) : 0;
    const uint32_t n1A16 = (n1 + 15) >> 4 << 4;
    const uint32_t n1A32 = (n1 + 31) >> 5 << 5;
    const uint32_t n2A16 = (n2 + 15) >> 4 << 4;
    const uint32_t n2A32 = (n2 + 31) >> 5 << 5;

    if (unlikely(n1 < n1A32)) {
        MaskNz512TailHalf(srcTensor, 0, n1, n1A16, n1A32);
    }
    if (unlikely(n2 > 0 && n2 < n2A32)) {
        MaskNz512TailHalf(srcTensor, 64 * 256, n2, n2A16, n2A32);
    }

    __ubuf__ half *srcUb1 = (__ubuf__ half *)srcTensor.GetPhyAddr();
    __ubuf__ half *srcUb2 = srcUb1 + 64 * 256;
    __ubuf__ hifloat8_t *expUb1 = (__ubuf__ hifloat8_t *)dstTensor.GetPhyAddr();
    __ubuf__ hifloat8_t *expUb2 = expUb1 + 64 * 256;
    __ubuf__ float *expMaxUb = (__ubuf__ float *)expMaxTensor.GetPhyAddr();
    __ubuf__ float *sumUb = (__ubuf__ float *)expSumTensor.GetPhyAddr();
    __ubuf__ half *maxUb = (__ubuf__ half *)maxTensor.GetPhyAddr();
    __ubuf__ half *scratchUb = (__ubuf__ half *)scratchBuf.GetPhyAddr();
    __ubuf__ uint8_t *cmpIdxUb = (__ubuf__ uint8_t *)scratchBuf.GetPhyAddr() + 256;
    __ubuf__ uint8_t *indexesUb = (__ubuf__ uint8_t *)indexesTensor.GetPhyAddr();

    const uint16_t n1S16 = static_cast<uint16_t>(n1A32 >> 4);
    const uint16_t n2S16 = static_cast<uint16_t>(n2A32 >> 4);
    const uint16_t n1S32 = static_cast<uint16_t>(n1A32 >> 5);
    const uint16_t n2S32 = static_cast<uint16_t>(n2A32 >> 5);
#if defined(H3_M5_MODE) && (H3_M5_MODE >= 1)
    const uint16_t n1Full32 = static_cast<uint16_t>(n1 >> 5);
    const uint16_t n2Full32 = static_cast<uint16_t>(n2 >> 5);
#if H3_M5_MODE == 4
    if constexpr (isUpdate) {
        // Mode 4: Zero-V_S-sync pure-async 1-pass speculative softmax (benchmarking absolute silicon floor!)
        ProcessVec1Nz512Pass2ExpHif8VF<true, true, false, true>(
            expUb1, expUb2, srcUb1, srcUb2, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, cmpIdxUb,
            n1S32, n2S32, n1Full32, n2Full32);
        return;
    }
#elif (H3_M5_MODE == 3) || (H3_M5_MODE == 5)
    if constexpr (isUpdate) {
        // Mode 3/5: 1-Word (uint64_t = 4 reduced max halves) V_S Speculative Zero-Pass-1 with exact fallback!
        ProcessVec1Nz512Pass2ExpHif8VF<true, true, true, false>(
            expUb1, expUb2, srcUb1, srcUb2, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, cmpIdxUb,
            n1S32, n2S32, n1Full32, n2Full32);
        SetFlag<HardEvent::V_S>(vToSId);
        WaitFlag<HardEvent::V_S>(vToSId);
        uint64_t max4 = *reinterpret_cast<__ubuf__ uint64_t *>(scratchUb + 64);
        uint16_t b0 = static_cast<uint16_t>(max4 & 0xFFFFU);
        uint16_t b1 = static_cast<uint16_t>((max4 >> 16) & 0xFFFFU);
        uint16_t b2 = static_cast<uint16_t>((max4 >> 32) & 0xFFFFU);
        uint16_t b3 = static_cast<uint16_t>((max4 >> 48) & 0xFFFFU);
        bool needFallback = (b0 >= 0x6C00U) || (b1 >= 0x6C00U) || (b2 >= 0x6C00U) || (b3 >= 0x6C00U);
        if (likely(!needFallback)) {
            CommitSpecSumHif8VF(expMaxUb, sumUb, scratchUb);
            return;
        }
        PipeBarrier<PIPE_ALL>();
    }
#elif H3_M5_MODE == 2
    if constexpr (isUpdate) {
        // Speculative Zero-Pass-1: run Pass 2 directly with m_old; check sum_h < 4096.0 (0x6C00), exact fallback if overflow!
        ProcessVec1Nz512Pass2ExpHif8VF<true, true, true>(
            expUb1, expUb2, srcUb1, srcUb2, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, cmpIdxUb,
            n1S32, n2S32, n1Full32, n2Full32);
        SetFlag<HardEvent::V_S>(vToSId);
        WaitFlag<HardEvent::V_S>(vToSId);
        __ubuf__ uint16_t *sumBits = reinterpret_cast<__ubuf__ uint16_t *>(scratchUb);
        bool needFallback = false;
        for (int r = 0; r < 64; ++r) {
            if (unlikely(sumBits[r] >= 0x6C00U)) {
                needFallback = true;
                break;
            }
        }
        if (likely(!needFallback)) {
            CommitSpecSumHif8VF(expMaxUb, sumUb, scratchUb);
            return;
        }
        PipeBarrier<PIPE_ALL>();
    }
#endif
    ProcessVec1Nz512Pass1MaxVF<isUpdate>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb, n1S16, n2S16, lnPScale);
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2ExpHif8VF<isUpdate, true, false>(
        expUb1, expUb2, srcUb1, srcUb2, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, cmpIdxUb,
        n1S32, n2S32, n1Full32, n2Full32);
#else
    (void)vToSId;
    ProcessVec1Nz512Pass1MaxVF<isUpdate>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb, n1S16, n2S16, lnPScale);
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2ExpHif8VF<isUpdate, false, false>(
        expUb1, expUb2, srcUb1, srcUb2, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, cmpIdxUb, n1S32, n2S32);
#endif
}

} // namespace FaVectorApi

#endif // VF_SOFTMAX_NZ512_F16_H_
