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

// Pass 2: 128-wide half Sub + bare vexp(half) + Add(half) + 1-step Cast<hif8, half> + Gather + FP32 sumUb update
template <bool isUpdate>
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
    const uint16_t n2S32)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64 = 64;
    uint32_t len16 = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64);
    MaskReg preg_h16 = UpdateMask<half>(len16);

    RegTensor<uint8_t> idx_nz;
    LoadAlign(idx_nz, indexesUb);

    RegTensor<half> x0, x1, x2, x3, e0, e1, e2, e3;
    RegTensor<half> v_max_lo, v_max_hi, s_lo, s_hi;
    RegTensor<hifloat8_t> p0, p1, p2, p3, p_out0, p_out1;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_lo, maxUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_hi, maxUb + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));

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
    const float lnPScale)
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

    ProcessVec1Nz512Pass1MaxVF<isUpdate>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb, n1S16, n2S16, lnPScale);
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2ExpHif8VF<isUpdate>(
        expUb1, expUb2, srcUb1, srcUb2, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, cmpIdxUb, n1S32, n2S32);
}

#ifdef H3_M6_DUAL_MXFP4
#ifndef H3_M6_QUANT_MODE
#define H3_M6_QUANT_MODE 0
#endif

// M6: Online P -> MXFP4_E2M1 + L1 16x2 E8M0 scale fractal packing.
// H3_M6_QUANT_MODE:
//   0 = Per-32-col UOS E8M0 (reference fine granularity)
//   1 = Per-512-col Pass-1 Shift-Fused Zero-Mul MXFP4 (max speed: 29 ops/chunk, 1 VSELR, 0 VMUL, 0 VCGMAX)
//   2 = Per-256-col Tile Pass-1 Shift-Fused Zero-Mul MXFP4 (2x finer scale, same 29 ops/chunk Pass 2!)
//   3 = Per-64-col Shared E8M0 Online MXFP4 (1 VCGMAX, 2 VSELR, no idx_sh8/VSEL)
static constexpr CastTrait castTraitHalfToBf16M6 = {
    RegLayout::UNKNOWN, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitBf16ToHalfM6 = {
    RegLayout::UNKNOWN, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitH2S16SatM6 = {
    RegLayout::UNKNOWN, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitI32ToF32M6 = {
    RegLayout::UNKNOWN, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitF32ToHalfZeroM6 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitBf16ToFp4_0 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitBf16ToFp4_1 = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitBf16ToFp4_2 = {
    RegLayout::TWO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitBf16ToFp4_3 = {
    RegLayout::THREE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

#if (H3_M6_QUANT_MODE == 1) || (H3_M6_QUANT_MODE == 4) || (H3_M6_QUANT_MODE == 5) || (H3_M6_QUANT_MODE == 6) || (H3_M6_QUANT_MODE == 7) || (H3_M6_QUANT_MODE == 8) || (H3_M6_QUANT_MODE == 9) || (H3_M6_QUANT_MODE == 10)
// Modes 1/4/5/6/7/8/9/10 Pass 1: Max across all 512 cols -> update maxUb/expMaxUb + compute 1 shift_h & E8M0 per row!
template <bool fuseAffineBias = false>
__simd_vf__ inline void ProcessVec1Nz512Pass1Shift512VF(
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *cmpIdxUb,
    __ubuf__ uint8_t *pScaleUb1,
    __ubuf__ uint8_t *pScaleUb2,
    __ubuf__ uint8_t *idxEven16Ub,
    __ubuf__ uint8_t *idxE4DupUb,
    __ubuf__ half *shiftUb,
    __ubuf__ float *scaleF32Ub,
    __ubuf__ uint8_t *tmpScaleUb,
    const uint16_t n1S16,
    const uint16_t n2S16,
    const float lnPScale,
    const float uosMulF32)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_u32 = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg preg_i32 = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16, len128_b8 = 128, len32_b8 = 32;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);
    MaskReg preg_b8_128 = UpdateMask<uint8_t>(len128_b8);
    MaskReg preg_b8_32 = UpdateMask<uint8_t>(len32_b8);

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

    RegTensor<half> m_blk_h, m_cur_h, m_old_h, m_new_h, v_ln_ps;
    m_blk_h = (RegTensor<half> &)cmp_max_b8;
    Duplicate(v_ln_ps, static_cast<half>(lnPScale));
    Sub(m_cur_h, m_blk_h, v_ln_ps, preg_h64);
    LoadAlign(m_old_h, maxUb);
    Max(m_new_h, m_cur_h, m_old_h, preg_h64);

    RegTensor<float> e_even, e_odd, v_exp_max_f32, e_tmp;
    ExpSub<float, half, RegLayout::ZERO>(e_even, m_old_h, m_new_h, preg_h64);
    ExpSub<float, half, RegLayout::ONE>(e_odd, m_old_h, m_new_h, preg_h64);
    Interleave(v_exp_max_f32, e_tmp, e_even, e_odd);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_exp_max_f32, preg_f);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(maxUb, m_new_h, preg_h64);

    RegTensor<float> m_blk_f32, m_new_f32, d_f32, pmax_f32, scale_f32, k_f32, shift_f32, v_ln2;
    Cast<float, half, castTraitF16ToF32Zero>(e_even, m_blk_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(e_odd, m_blk_h, preg_h64);
    Interleave(m_blk_f32, e_tmp, e_even, e_odd);
    Cast<float, half, castTraitF16ToF32Zero>(e_even, m_new_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(e_odd, m_new_h, preg_h64);
    Interleave(m_new_f32, e_tmp, e_even, e_odd);

    Sub(d_f32, m_blk_f32, m_new_f32, preg_f);
    Exp<float, &expModeFastFtz>(pmax_f32, d_f32, preg_f);
    Muls(pmax_f32, pmax_f32, uosMulF32, preg_f);

    RegTensor<uint32_t> e_u32, sc_u32, v_one_u32, v_254_u32;
    RegTensor<int32_t> k_i32, v_127_i32;
    Duplicate(v_one_u32, static_cast<uint32_t>(1));
    Duplicate(v_254_u32, static_cast<uint32_t>(254));
    Duplicate(v_127_i32, static_cast<int32_t>(127));
    ShiftRights(e_u32, (RegTensor<uint32_t> &)pmax_f32, static_cast<int16_t>(23), preg_u32);
    Max(e_u32, e_u32, v_one_u32, preg_u32);
    Min(e_u32, e_u32, v_254_u32, preg_u32);

    ShiftLefts(sc_u32, e_u32, static_cast<int16_t>(23), preg_u32);
    scale_f32 = (RegTensor<float> &)sc_u32;
    StoreAlign<float, StoreDist::DIST_NORM_B32>(scaleF32Ub, scale_f32, preg_f);

    Sub(k_i32, (RegTensor<int32_t> &)e_u32, v_127_i32, preg_i32);
    Cast<float, int32_t, castTraitI32ToF32M6>(k_f32, k_i32, preg_i32);
    Duplicate(v_ln2, static_cast<float>(0.6931471805599453f));
    shift_f32 = m_new_f32;
    MulAddDst(shift_f32, k_f32, v_ln2, preg_f);

    if constexpr (fuseAffineBias) {
        // Mode 5: precompute affine bias = 16250.5 - shift * (128 / ln2) so Pass 2 is 1 VMADD (zero Sub, zero VEXP!)
        RegTensor<float> v_c0, v_neg_a;
        Duplicate(v_c0, static_cast<float>(16250.5f));
        Duplicate(v_neg_a, static_cast<float>(-184.6649652337873f));
        MulAddDst(v_c0, shift_f32, v_neg_a, preg_f);
        shift_f32 = v_c0;
    }

    RegTensor<half> sh_even, sh_packed;
    RegTensor<uint8_t> idx_ev16, idx_e4d, e_dup128, sc_i;
    LoadAlign(idx_ev16, idxEven16Ub);
    LoadAlign(idx_e4d, idxE4DupUb);
    Cast<half, float, castTraitF32ToHalfZeroM6>(sh_even, shift_f32, preg_f);
    Gather((RegTensor<uint8_t> &)sh_packed, (RegTensor<uint8_t> &)sh_even, idx_ev16);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(shiftUb, sh_packed, preg_h64);

    Gather(e_dup128, (RegTensor<uint8_t> &)e_u32, idx_e4d);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(tmpScaleUb, e_dup128, preg_b8_128);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign(sc_i, tmpScaleUb + i * 32U);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 0U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 1U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 2U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 3U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 0U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 1U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 2U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 3U) * 32U, sc_i, preg_b8_32);
    }
}

#if (H3_M6_QUANT_MODE == 4) || (H3_M6_QUANT_MODE == 5)
// Modes 4 & 5 Pass 2: ZERO VEXP.f16, ZERO VCVTFF.f162bf16! Direct Schraudolph-BF16 via VMADD + VMAX + VCVT(f16->s16)!
template <bool fuseAffineBias>
__simd_vf__ inline void ProcessVec1Nz512Pass2SchraudolphVF(
    __ubuf__ uint8_t *pFp4Ub1,
    __ubuf__ uint8_t *pFp4Ub2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *shiftOrBiasUb,
    __ubuf__ float *scaleF32Ub,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *idxFp4Ub,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S64,
    const uint16_t n2S64)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_bf = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);

    RegTensor<uint8_t> idx_fp4;
    LoadAlign(idx_fp4, idxFp4Ub);

    RegTensor<half> v_a_h, v_c0_h, v_zero_h;
    Duplicate(v_a_h, static_cast<half>(184.664965f));
    Duplicate(v_c0_h, static_cast<half>(16250.5f));
    Duplicate(v_zero_h, static_cast<half>(0.0f));

    RegTensor<half> x0, x1, x2, x3, v_sh_lo, v_sh_hi, s_lo_h, s_hi_h;
    RegTensor<bfloat16_t> s_lo_bf, s_hi_bf, t0_bf, t1_bf;
    RegTensor<int16_t> i0, i1, i2, i3;
    RegTensor<fp4x2_e2m1_t> p0, p1, p2, p3;
    RegTensor<uint8_t> p_out;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_lo, shiftOrBiasUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_hi, shiftOrBiasUb + i * 16 + 8);
        Duplicate(s_lo_bf, static_cast<bfloat16_t>(0.0f));
        Duplicate(s_hi_bf, static_cast<bfloat16_t>(0.0f));

        for (uint16_t kPair = 0; kPair < n1S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb1 + srcBase + 0U);
            LoadAlign(x1, srcUb1 + srcBase + 1024U);
            LoadAlign(x2, srcUb1 + srcBase + 2048U);
            LoadAlign(x3, srcUb1 + srcBase + 3072U);
            if constexpr (fuseAffineBias) {
                MulDstAdd(x0, v_a_h, v_sh_lo, preg_h);
                MulDstAdd(x1, v_a_h, v_sh_lo, preg_h);
                MulDstAdd(x2, v_a_h, v_sh_lo, preg_h);
                MulDstAdd(x3, v_a_h, v_sh_lo, preg_h);
            } else {
                Sub(x0, x0, v_sh_lo, preg_h);
                Sub(x1, x1, v_sh_lo, preg_h);
                Sub(x2, x2, v_sh_lo, preg_h);
                Sub(x3, x3, v_sh_lo, preg_h);
                MulDstAdd(x0, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x1, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x2, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x3, v_a_h, v_c0_h, preg_h);
            }
            Max(x0, x0, v_zero_h, preg_h);
            Max(x1, x1, v_zero_h, preg_h);
            Max(x2, x2, v_zero_h, preg_h);
            Max(x3, x3, v_zero_h, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i0, x0, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i1, x1, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i2, x2, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i3, x3, preg_h);
            Add(t0_bf, (RegTensor<bfloat16_t> &)i0, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Add(t1_bf, (RegTensor<bfloat16_t> &)i2, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Add(s_lo_bf, s_lo_bf, t0_bf, preg_bf);
            Add(s_lo_bf, s_lo_bf, t1_bf, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, (RegTensor<bfloat16_t> &)i0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, (RegTensor<bfloat16_t> &)i2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // hi
            LoadAlign(x0, srcUb1 + srcBase + 128U);
            LoadAlign(x1, srcUb1 + srcBase + 1152U);
            LoadAlign(x2, srcUb1 + srcBase + 2176U);
            LoadAlign(x3, srcUb1 + srcBase + 3200U);
            if constexpr (fuseAffineBias) {
                MulDstAdd(x0, v_a_h, v_sh_hi, preg_h);
                MulDstAdd(x1, v_a_h, v_sh_hi, preg_h);
                MulDstAdd(x2, v_a_h, v_sh_hi, preg_h);
                MulDstAdd(x3, v_a_h, v_sh_hi, preg_h);
            } else {
                Sub(x0, x0, v_sh_hi, preg_h);
                Sub(x1, x1, v_sh_hi, preg_h);
                Sub(x2, x2, v_sh_hi, preg_h);
                Sub(x3, x3, v_sh_hi, preg_h);
                MulDstAdd(x0, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x1, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x2, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x3, v_a_h, v_c0_h, preg_h);
            }
            Max(x0, x0, v_zero_h, preg_h);
            Max(x1, x1, v_zero_h, preg_h);
            Max(x2, x2, v_zero_h, preg_h);
            Max(x3, x3, v_zero_h, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i0, x0, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i1, x1, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i2, x2, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i3, x3, preg_h);
            Add(t0_bf, (RegTensor<bfloat16_t> &)i0, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Add(t1_bf, (RegTensor<bfloat16_t> &)i2, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Add(s_hi_bf, s_hi_bf, t0_bf, preg_bf);
            Add(s_hi_bf, s_hi_bf, t1_bf, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, (RegTensor<bfloat16_t> &)i0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, (RegTensor<bfloat16_t> &)i2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
        }

        for (uint16_t kPair = 0; kPair < n2S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb2 + srcBase + 0U);
            LoadAlign(x1, srcUb2 + srcBase + 1024U);
            LoadAlign(x2, srcUb2 + srcBase + 2048U);
            LoadAlign(x3, srcUb2 + srcBase + 3072U);
            if constexpr (fuseAffineBias) {
                MulDstAdd(x0, v_a_h, v_sh_lo, preg_h);
                MulDstAdd(x1, v_a_h, v_sh_lo, preg_h);
                MulDstAdd(x2, v_a_h, v_sh_lo, preg_h);
                MulDstAdd(x3, v_a_h, v_sh_lo, preg_h);
            } else {
                Sub(x0, x0, v_sh_lo, preg_h);
                Sub(x1, x1, v_sh_lo, preg_h);
                Sub(x2, x2, v_sh_lo, preg_h);
                Sub(x3, x3, v_sh_lo, preg_h);
                MulDstAdd(x0, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x1, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x2, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x3, v_a_h, v_c0_h, preg_h);
            }
            Max(x0, x0, v_zero_h, preg_h);
            Max(x1, x1, v_zero_h, preg_h);
            Max(x2, x2, v_zero_h, preg_h);
            Max(x3, x3, v_zero_h, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i0, x0, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i1, x1, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i2, x2, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i3, x3, preg_h);
            Add(t0_bf, (RegTensor<bfloat16_t> &)i0, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Add(t1_bf, (RegTensor<bfloat16_t> &)i2, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Add(s_lo_bf, s_lo_bf, t0_bf, preg_bf);
            Add(s_lo_bf, s_lo_bf, t1_bf, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, (RegTensor<bfloat16_t> &)i0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, (RegTensor<bfloat16_t> &)i2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // hi
            LoadAlign(x0, srcUb2 + srcBase + 128U);
            LoadAlign(x1, srcUb2 + srcBase + 1152U);
            LoadAlign(x2, srcUb2 + srcBase + 2176U);
            LoadAlign(x3, srcUb2 + srcBase + 3200U);
            if constexpr (fuseAffineBias) {
                MulDstAdd(x0, v_a_h, v_sh_hi, preg_h);
                MulDstAdd(x1, v_a_h, v_sh_hi, preg_h);
                MulDstAdd(x2, v_a_h, v_sh_hi, preg_h);
                MulDstAdd(x3, v_a_h, v_sh_hi, preg_h);
            } else {
                Sub(x0, x0, v_sh_hi, preg_h);
                Sub(x1, x1, v_sh_hi, preg_h);
                Sub(x2, x2, v_sh_hi, preg_h);
                Sub(x3, x3, v_sh_hi, preg_h);
                MulDstAdd(x0, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x1, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x2, v_a_h, v_c0_h, preg_h);
                MulDstAdd(x3, v_a_h, v_c0_h, preg_h);
            }
            Max(x0, x0, v_zero_h, preg_h);
            Max(x1, x1, v_zero_h, preg_h);
            Max(x2, x2, v_zero_h, preg_h);
            Max(x3, x3, v_zero_h, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i0, x0, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i1, x1, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i2, x2, preg_h);
            Cast<int16_t, half, castTraitH2S16SatM6>(i3, x3, preg_h);
            Add(t0_bf, (RegTensor<bfloat16_t> &)i0, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Add(t1_bf, (RegTensor<bfloat16_t> &)i2, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Add(s_hi_bf, s_hi_bf, t0_bf, preg_bf);
            Add(s_hi_bf, s_hi_bf, t1_bf, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, (RegTensor<bfloat16_t> &)i0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, (RegTensor<bfloat16_t> &)i1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, (RegTensor<bfloat16_t> &)i2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, (RegTensor<bfloat16_t> &)i3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
        }

        Cast<half, bfloat16_t, castTraitBf16ToHalfM6>(s_lo_h, s_lo_bf, preg_bf);
        Cast<half, bfloat16_t, castTraitBf16ToHalfM6>(s_hi_h, s_hi_bf, preg_bf);
        ReduceDataBlock<ReduceType::SUM>(s_lo_h, s_lo_h, preg_h);
        ReduceDataBlock<ReduceType::SUM>(s_hi_h, s_hi_h, preg_h);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + i * 32, s_lo_h, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + i * 32 + 16, s_hi_h, preg_h16);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<uint8_t> idx_cmp, raw_sum_b8, cmp_sum_b8;
    LoadAlign(idx_cmp, cmpIdxUb);
    LoadAlign(raw_sum_b8, reinterpret_cast<__ubuf__ uint8_t *>(scratchUb));
    Gather(cmp_sum_b8, raw_sum_b8, idx_cmp);
    RegTensor<half> sum_h;
    sum_h = (RegTensor<half> &)cmp_sum_b8;

    RegTensor<float> sum_even, sum_odd, sum_scaled_f32, sum_tmp, v_scale, v_exp_max, v_sum_old;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
    Interleave(sum_scaled_f32, sum_tmp, sum_even, sum_odd);

    LoadAlign(v_scale, scaleF32Ub);
    LoadAlign(v_exp_max, expMaxUb);
    LoadAlign(v_sum_old, sumUb);
    Mul(sum_scaled_f32, sum_scaled_f32, v_scale, preg_f);
    MulAddDst(sum_scaled_f32, v_exp_max, v_sum_old, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_scaled_f32, preg_f);
}

#elif H3_M6_QUANT_MODE == 6
// Mode 6 Pass 2: Exact VEXP.f16 + 2x lo/hi Interleaved ILP (hides VEXP / VCVTFF / VCVTFF2 latency!)
__simd_vf__ inline void ProcessVec1Nz512Pass2Shift512IlpVF(
    __ubuf__ uint8_t *pFp4Ub1,
    __ubuf__ uint8_t *pFp4Ub2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *shiftUb,
    __ubuf__ float *scaleF32Ub,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *idxFp4Ub,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S64,
    const uint16_t n2S64)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_bf = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);

    RegTensor<uint8_t> idx_fp4;
    LoadAlign(idx_fp4, idxFp4Ub);

    RegTensor<half> a0, a1, a2, a3, b0, b1, b2, b3;
    RegTensor<half> v_sh_lo, v_sh_hi, s_lo, s_hi, t0, t1;
    RegTensor<bfloat16_t> ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3;
    RegTensor<fp4x2_e2m1_t> pa0, pa1, pa2, pa3, pb0, pb1, pb2, pb3;
    RegTensor<uint8_t> po_a, po_b;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_lo, shiftUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_hi, shiftUb + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));

        for (uint16_t kPair = 0; kPair < n1S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            LoadAlign(a0, srcUb1 + srcBase + 0U);
            LoadAlign(a1, srcUb1 + srcBase + 1024U);
            LoadAlign(b0, srcUb1 + srcBase + 128U);
            LoadAlign(b1, srcUb1 + srcBase + 1152U);
            LoadAlign(a2, srcUb1 + srcBase + 2048U);
            LoadAlign(a3, srcUb1 + srcBase + 3072U);
            LoadAlign(b2, srcUb1 + srcBase + 2176U);
            LoadAlign(b3, srcUb1 + srcBase + 3200U);

            Sub(a0, a0, v_sh_lo, preg_h); Sub(b0, b0, v_sh_hi, preg_h);
            Sub(a1, a1, v_sh_lo, preg_h); Sub(b1, b1, v_sh_hi, preg_h);
            Sub(a2, a2, v_sh_lo, preg_h); Sub(b2, b2, v_sh_hi, preg_h);
            Sub(a3, a3, v_sh_lo, preg_h); Sub(b3, b3, v_sh_hi, preg_h);

            Exp<half, &expModeFastFtz>(a0, a0, preg_h); Exp<half, &expModeFastFtz>(b0, b0, preg_h);
            Exp<half, &expModeFastFtz>(a1, a1, preg_h); Exp<half, &expModeFastFtz>(b1, b1, preg_h);
            Exp<half, &expModeFastFtz>(a2, a2, preg_h); Exp<half, &expModeFastFtz>(b2, b2, preg_h);
            Exp<half, &expModeFastFtz>(a3, a3, preg_h); Exp<half, &expModeFastFtz>(b3, b3, preg_h);

            Add(t0, a0, a1, preg_h); Add(t1, b0, b1, preg_h);
            Add(s_lo, s_lo, t0, preg_h); Add(s_hi, s_hi, t1, preg_h);
            Add(t0, a2, a3, preg_h); Add(t1, b2, b3, preg_h);
            Add(s_lo, s_lo, t0, preg_h); Add(s_hi, s_hi, t1, preg_h);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba0, a0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb0, b0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba1, a1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb1, b1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba2, a2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb2, b2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba3, a3, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb3, b3, preg_h);

            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(pa0, ba0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(pb0, bb0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(pa1, ba1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(pb1, bb1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(pa2, ba2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(pb2, bb2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(pa3, ba3, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(pb3, bb3, preg_bf);

            Or((RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa1, preg_b8);
            Or((RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb1, preg_b8);
            Or((RegTensor<uint8_t> &)pa2, (RegTensor<uint8_t> &)pa2, (RegTensor<uint8_t> &)pa3, preg_b8);
            Or((RegTensor<uint8_t> &)pb2, (RegTensor<uint8_t> &)pb2, (RegTensor<uint8_t> &)pb3, preg_b8);
            Or((RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa2, preg_b8);
            Or((RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb2, preg_b8);

            Gather(po_a, (RegTensor<uint8_t> &)pa0, idx_fp4);
            Gather(po_b, (RegTensor<uint8_t> &)pb0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U, po_a, preg_b8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U + 256U, po_b, preg_b8);
        }

        for (uint16_t kPair = 0; kPair < n2S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            LoadAlign(a0, srcUb2 + srcBase + 0U);
            LoadAlign(a1, srcUb2 + srcBase + 1024U);
            LoadAlign(b0, srcUb2 + srcBase + 128U);
            LoadAlign(b1, srcUb2 + srcBase + 1152U);
            LoadAlign(a2, srcUb2 + srcBase + 2048U);
            LoadAlign(a3, srcUb2 + srcBase + 3072U);
            LoadAlign(b2, srcUb2 + srcBase + 2176U);
            LoadAlign(b3, srcUb2 + srcBase + 3200U);

            Sub(a0, a0, v_sh_lo, preg_h); Sub(b0, b0, v_sh_hi, preg_h);
            Sub(a1, a1, v_sh_lo, preg_h); Sub(b1, b1, v_sh_hi, preg_h);
            Sub(a2, a2, v_sh_lo, preg_h); Sub(b2, b2, v_sh_hi, preg_h);
            Sub(a3, a3, v_sh_lo, preg_h); Sub(b3, b3, v_sh_hi, preg_h);

            Exp<half, &expModeFastFtz>(a0, a0, preg_h); Exp<half, &expModeFastFtz>(b0, b0, preg_h);
            Exp<half, &expModeFastFtz>(a1, a1, preg_h); Exp<half, &expModeFastFtz>(b1, b1, preg_h);
            Exp<half, &expModeFastFtz>(a2, a2, preg_h); Exp<half, &expModeFastFtz>(b2, b2, preg_h);
            Exp<half, &expModeFastFtz>(a3, a3, preg_h); Exp<half, &expModeFastFtz>(b3, b3, preg_h);

            Add(t0, a0, a1, preg_h); Add(t1, b0, b1, preg_h);
            Add(s_lo, s_lo, t0, preg_h); Add(s_hi, s_hi, t1, preg_h);
            Add(t0, a2, a3, preg_h); Add(t1, b2, b3, preg_h);
            Add(s_lo, s_lo, t0, preg_h); Add(s_hi, s_hi, t1, preg_h);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba0, a0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb0, b0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba1, a1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb1, b1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba2, a2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb2, b2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(ba3, a3, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bb3, b3, preg_h);

            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(pa0, ba0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(pb0, bb0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(pa1, ba1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(pb1, bb1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(pa2, ba2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(pb2, bb2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(pa3, ba3, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(pb3, bb3, preg_bf);

            Or((RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa1, preg_b8);
            Or((RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb1, preg_b8);
            Or((RegTensor<uint8_t> &)pa2, (RegTensor<uint8_t> &)pa2, (RegTensor<uint8_t> &)pa3, preg_b8);
            Or((RegTensor<uint8_t> &)pb2, (RegTensor<uint8_t> &)pb2, (RegTensor<uint8_t> &)pb3, preg_b8);
            Or((RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa0, (RegTensor<uint8_t> &)pa2, preg_b8);
            Or((RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb0, (RegTensor<uint8_t> &)pb2, preg_b8);

            Gather(po_a, (RegTensor<uint8_t> &)pa0, idx_fp4);
            Gather(po_b, (RegTensor<uint8_t> &)pb0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U, po_a, preg_b8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U + 256U, po_b, preg_b8);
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

    RegTensor<float> sum_even, sum_odd, sum_scaled_f32, sum_tmp, v_scale, v_exp_max, v_sum_old;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
    Interleave(sum_scaled_f32, sum_tmp, sum_even, sum_odd);

    LoadAlign(v_scale, scaleF32Ub);
    LoadAlign(v_exp_max, expMaxUb);
    LoadAlign(v_sum_old, sumUb);
    Mul(sum_scaled_f32, sum_scaled_f32, v_scale, preg_f);
    MulAddDst(sum_scaled_f32, v_exp_max, v_sum_old, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_scaled_f32, preg_f);
}

#elif (H3_M6_QUANT_MODE == 7) || (H3_M6_QUANT_MODE == 8) || (H3_M6_QUANT_MODE == 9) || (H3_M6_QUANT_MODE == 10)
// Modes 7/8/9/10 Pass 2: ZERO-VSELR (28 ops/chunk!) Offline 64-col Permuted V matches p0|p1|p2|p3 bit-for-bit!
// isSpecOnly=true (Mode 8/9): writes compacted sum_h[0..63] to scratchUb[0..63] + 4-block max/min to scratchUb[64/80]!
// isNoPass1Async=true (Mode 10): zero-V_S-sync direct expMaxUb=1.0f & sumUb += scale * sum_h!
template <bool isSpecOnly = false, bool isNoPass1Async = false>
__simd_vf__ inline void ProcessVec1Nz512Pass2Shift512NoGatherVF(
    __ubuf__ uint8_t *pFp4Ub1,
    __ubuf__ uint8_t *pFp4Ub2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *shiftUb,
    __ubuf__ float *scaleF32Ub,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S64,
    const uint16_t n2S64)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_bf = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);

    RegTensor<half> x0, x1, x2, x3, e0, e1, e2, e3;
    RegTensor<half> v_sh_lo, v_sh_hi, s_lo, s_hi;
    RegTensor<bfloat16_t> bf0, bf1, bf2, bf3;
    RegTensor<fp4x2_e2m1_t> p0, p1, p2, p3;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_lo, shiftUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_hi, shiftUb + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));

        for (uint16_t kPair = 0; kPair < n1S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb1 + srcBase + 0U);
            LoadAlign(x1, srcUb1 + srcBase + 1024U);
            LoadAlign(x2, srcUb1 + srcBase + 2048U);
            LoadAlign(x3, srcUb1 + srcBase + 3072U);
            Sub(x0, x0, v_sh_lo, preg_h);
            Sub(x1, x1, v_sh_lo, preg_h);
            Sub(x2, x2, v_sh_lo, preg_h);
            Sub(x3, x3, v_sh_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U, (RegTensor<uint8_t> &)p0, preg_b8);

            // hi
            LoadAlign(x0, srcUb1 + srcBase + 128U);
            LoadAlign(x1, srcUb1 + srcBase + 1152U);
            LoadAlign(x2, srcUb1 + srcBase + 2176U);
            LoadAlign(x3, srcUb1 + srcBase + 3200U);
            Sub(x0, x0, v_sh_hi, preg_h);
            Sub(x1, x1, v_sh_hi, preg_h);
            Sub(x2, x2, v_sh_hi, preg_h);
            Sub(x3, x3, v_sh_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U + 256U, (RegTensor<uint8_t> &)p0, preg_b8);
        }

        for (uint16_t kPair = 0; kPair < n2S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb2 + srcBase + 0U);
            LoadAlign(x1, srcUb2 + srcBase + 1024U);
            LoadAlign(x2, srcUb2 + srcBase + 2048U);
            LoadAlign(x3, srcUb2 + srcBase + 3072U);
            Sub(x0, x0, v_sh_lo, preg_h);
            Sub(x1, x1, v_sh_lo, preg_h);
            Sub(x2, x2, v_sh_lo, preg_h);
            Sub(x3, x3, v_sh_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U, (RegTensor<uint8_t> &)p0, preg_b8);

            // hi
            LoadAlign(x0, srcUb2 + srcBase + 128U);
            LoadAlign(x1, srcUb2 + srcBase + 1152U);
            LoadAlign(x2, srcUb2 + srcBase + 2176U);
            LoadAlign(x3, srcUb2 + srcBase + 3200U);
            Sub(x0, x0, v_sh_hi, preg_h);
            Sub(x1, x1, v_sh_hi, preg_h);
            Sub(x2, x2, v_sh_hi, preg_h);
            Sub(x3, x3, v_sh_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U + 256U, (RegTensor<uint8_t> &)p0, preg_b8);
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

#ifndef H3_M6_SPEC_HI
#define H3_M6_SPEC_HI 0x6200U
#endif
#ifndef H3_M6_SPEC_LO
#define H3_M6_SPEC_LO 0x3C00U
#endif

    if constexpr (isSpecOnly) {
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb, sum_h, preg_h64);
        RegTensor<half> r_max;
        ReduceDataBlock<ReduceType::MAX>(r_max, sum_h, preg_h64);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + 64, r_max, preg_h16);
#if H3_M6_SPEC_LO > 0
        RegTensor<half> r_min;
        ReduceDataBlock<ReduceType::MIN>(r_min, sum_h, preg_h64);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + 80, r_min, preg_h16);
#endif
    } else if constexpr (isNoPass1Async) {
        RegTensor<float> sum_even, sum_odd, sum_scaled_f32, sum_tmp, v_scale, v_sum_old, v_one;
        Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
        Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
        Interleave(sum_scaled_f32, sum_tmp, sum_even, sum_odd);
        Duplicate(v_one, static_cast<float>(1.0f));
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_one, preg_f);
        LoadAlign(v_scale, scaleF32Ub);
        LoadAlign(v_sum_old, sumUb);
        MulAddDst(v_sum_old, sum_scaled_f32, v_scale, preg_f);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, v_sum_old, preg_f);
    } else {
        RegTensor<float> sum_even, sum_odd, sum_scaled_f32, sum_tmp, v_scale, v_exp_max, v_sum_old;
        Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
        Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
        Interleave(sum_scaled_f32, sum_tmp, sum_even, sum_odd);

        LoadAlign(v_scale, scaleF32Ub);
        LoadAlign(v_exp_max, expMaxUb);
        LoadAlign(v_sum_old, sumUb);
        Mul(sum_scaled_f32, sum_scaled_f32, v_scale, preg_f);
        MulAddDst(sum_scaled_f32, v_exp_max, v_sum_old, preg_f);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_scaled_f32, preg_f);
    }
}

__simd_vf__ inline void CommitSpecSumMxfp4VF(
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ float *scaleF32Ub,
    __ubuf__ half *sumHScratchUb)
{
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    uint32_t len64 = 64;
    MaskReg preg_h64 = UpdateMask<half>(len64);

    RegTensor<half> sum_h;
    LoadAlign(sum_h, sumHScratchUb);

    RegTensor<float> sum_even, sum_odd, sum_scaled_f32, sum_tmp, v_scale, v_sum_old, v_one;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
    Interleave(sum_scaled_f32, sum_tmp, sum_even, sum_odd);

    Duplicate(v_one, static_cast<float>(1.0f));
    StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_one, preg_f);

    LoadAlign(v_scale, scaleF32Ub);
    LoadAlign(v_sum_old, sumUb);
    MulAddDst(v_sum_old, sum_scaled_f32, v_scale, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, v_sum_old, preg_f);
}

#else
// Mode 1 Pass 2: ULTRA-LEAN 29-op zero-VMUL zero-VCGMAX 1-VSELR MXFP4 Pass 2!
__simd_vf__ inline void ProcessVec1Nz512Pass2Shift512VF(
    __ubuf__ uint8_t *pFp4Ub1,
    __ubuf__ uint8_t *pFp4Ub2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *shiftUb,
    __ubuf__ float *scaleF32Ub,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *idxFp4Ub,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S64,
    const uint16_t n2S64)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_bf = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);

    RegTensor<uint8_t> idx_fp4;
    LoadAlign(idx_fp4, idxFp4Ub);

    RegTensor<half> x0, x1, x2, x3, e0, e1, e2, e3;
    RegTensor<half> v_sh_lo, v_sh_hi, s_lo, s_hi;
    RegTensor<bfloat16_t> bf0, bf1, bf2, bf3;
    RegTensor<fp4x2_e2m1_t> p0, p1, p2, p3;
    RegTensor<uint8_t> p_out;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_lo, shiftUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_hi, shiftUb + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));

        for (uint16_t kPair = 0; kPair < n1S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb1 + srcBase + 0U);
            LoadAlign(x1, srcUb1 + srcBase + 1024U);
            LoadAlign(x2, srcUb1 + srcBase + 2048U);
            LoadAlign(x3, srcUb1 + srcBase + 3072U);
            Sub(x0, x0, v_sh_lo, preg_h);
            Sub(x1, x1, v_sh_lo, preg_h);
            Sub(x2, x2, v_sh_lo, preg_h);
            Sub(x3, x3, v_sh_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // hi
            LoadAlign(x0, srcUb1 + srcBase + 128U);
            LoadAlign(x1, srcUb1 + srcBase + 1152U);
            LoadAlign(x2, srcUb1 + srcBase + 2176U);
            LoadAlign(x3, srcUb1 + srcBase + 3200U);
            Sub(x0, x0, v_sh_hi, preg_h);
            Sub(x1, x1, v_sh_hi, preg_h);
            Sub(x2, x2, v_sh_hi, preg_h);
            Sub(x3, x3, v_sh_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
        }

        for (uint16_t kPair = 0; kPair < n2S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb2 + srcBase + 0U);
            LoadAlign(x1, srcUb2 + srcBase + 1024U);
            LoadAlign(x2, srcUb2 + srcBase + 2048U);
            LoadAlign(x3, srcUb2 + srcBase + 3072U);
            Sub(x0, x0, v_sh_lo, preg_h);
            Sub(x1, x1, v_sh_lo, preg_h);
            Sub(x2, x2, v_sh_lo, preg_h);
            Sub(x3, x3, v_sh_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // hi
            LoadAlign(x0, srcUb2 + srcBase + 128U);
            LoadAlign(x1, srcUb2 + srcBase + 1152U);
            LoadAlign(x2, srcUb2 + srcBase + 2176U);
            LoadAlign(x3, srcUb2 + srcBase + 3200U);
            Sub(x0, x0, v_sh_hi, preg_h);
            Sub(x1, x1, v_sh_hi, preg_h);
            Sub(x2, x2, v_sh_hi, preg_h);
            Sub(x3, x3, v_sh_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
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

    RegTensor<float> sum_even, sum_odd, sum_scaled_f32, sum_tmp, v_scale, v_exp_max, v_sum_old;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
    Interleave(sum_scaled_f32, sum_tmp, sum_even, sum_odd);

    LoadAlign(v_scale, scaleF32Ub);
    LoadAlign(v_exp_max, expMaxUb);
    LoadAlign(v_sum_old, sumUb);
    Mul(sum_scaled_f32, sum_scaled_f32, v_scale, preg_f);
    MulAddDst(sum_scaled_f32, v_exp_max, v_sum_old, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_scaled_f32, preg_f);
}
#endif // inner mode 4/5 vs 6 vs 1

#elif H3_M6_QUANT_MODE == 2
// Mode 2 Pass 1A: Separate Tile 0 & Tile 1 max reduction (split into 2 lean VFs to guarantee 0 predicate spills / unknown=0!)
__simd_vf__ inline void ProcessVec1Nz512Pass1Max256VF(
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ half *scratch0Ub,
    __ubuf__ half *scratch1Ub,
    const uint16_t n1S16,
    const uint16_t n2S16)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    uint32_t len16_h = 16;
    MaskReg preg_h16 = UpdateMask<half>(len16_h);

    RegTensor<half> x0, x1, x2, x3, m0_lo, m0_hi, m1_lo, m1_hi;
    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign(m0_lo, srcUb1 + i * 256);
        LoadAlign(m0_hi, srcUb1 + i * 256 + 128);
        if (likely(n1S16 == 16 && n2S16 == 16)) {
            LoadAlign(m1_lo, srcUb2 + i * 256);
            LoadAlign(m1_hi, srcUb2 + i * 256 + 128);
            for (uint16_t j = 1; j < 16; ++j) {
                LoadAlign(x0, srcUb1 + i * 256 + j * 1024);
                LoadAlign(x1, srcUb1 + i * 256 + j * 1024 + 128);
                LoadAlign(x2, srcUb2 + i * 256 + j * 1024);
                LoadAlign(x3, srcUb2 + i * 256 + j * 1024 + 128);
                Max(m0_lo, m0_lo, x0, preg_h);
                Max(m0_hi, m0_hi, x1, preg_h);
                Max(m1_lo, m1_lo, x2, preg_h);
                Max(m1_hi, m1_hi, x3, preg_h);
            }
        } else {
            for (uint16_t j = 1; j < n1S16; ++j) {
                LoadAlign(x0, srcUb1 + i * 256 + j * 1024);
                LoadAlign(x1, srcUb1 + i * 256 + j * 1024 + 128);
                Max(m0_lo, m0_lo, x0, preg_h);
                Max(m0_hi, m0_hi, x1, preg_h);
            }
            if (n2S16 > 0) {
                LoadAlign(m1_lo, srcUb2 + i * 256);
                LoadAlign(m1_hi, srcUb2 + i * 256 + 128);
                for (uint16_t j = 1; j < n2S16; ++j) {
                    LoadAlign(x2, srcUb2 + i * 256 + j * 1024);
                    LoadAlign(x3, srcUb2 + i * 256 + j * 1024 + 128);
                    Max(m1_lo, m1_lo, x2, preg_h);
                    Max(m1_hi, m1_hi, x3, preg_h);
                }
            } else {
                m1_lo = m0_lo;
                m1_hi = m0_hi;
            }
        }
        ReduceDataBlock<ReduceType::MAX>(m0_lo, m0_lo, preg_h);
        ReduceDataBlock<ReduceType::MAX>(m0_hi, m0_hi, preg_h);
        ReduceDataBlock<ReduceType::MAX>(m1_lo, m1_lo, preg_h);
        ReduceDataBlock<ReduceType::MAX>(m1_hi, m1_hi, preg_h);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch0Ub + i * 32, m0_lo, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch0Ub + i * 32 + 16, m0_hi, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch1Ub + i * 32, m1_lo, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch1Ub + i * 32 + 16, m1_hi, preg_h16);
    }
}

// Mode 2 Pass 1B: Update maxUb/expMaxUb & compute Tile 0 + Tile 1 shifts/E8M0 scales (lean predicates -> unknown=0!)
__simd_vf__ inline void ProcessVec1Nz512Pass1Calc256VF(
    __ubuf__ float *expMaxUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratch0Ub,
    __ubuf__ half *scratch1Ub,
    __ubuf__ uint8_t *cmpIdxUb,
    __ubuf__ uint8_t *pScaleUb1,
    __ubuf__ uint8_t *pScaleUb2,
    __ubuf__ uint8_t *idxEven16Ub,
    __ubuf__ uint8_t *idxE4DupUb,
    __ubuf__ half *shift0Ub,
    __ubuf__ half *shift1Ub,
    __ubuf__ float *scale0F32Ub,
    __ubuf__ float *scale1F32Ub,
    __ubuf__ uint8_t *tmpScaleUb,
    const float lnPScale)
{
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_u32 = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg preg_i32 = CreateMask<int32_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len128_b8 = 128, len32_b8 = 32;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_b8_128 = UpdateMask<uint8_t>(len128_b8);
    MaskReg preg_b8_32 = UpdateMask<uint8_t>(len32_b8);

    RegTensor<uint8_t> idx_cmp, raw_b8, cmp_b8;
    LoadAlign(idx_cmp, cmpIdxUb);
    LoadAlign(raw_b8, reinterpret_cast<__ubuf__ uint8_t *>(scratch0Ub));
    Gather(cmp_b8, raw_b8, idx_cmp);
    RegTensor<half> m_t0_h = (RegTensor<half> &)cmp_b8;

    LoadAlign(raw_b8, reinterpret_cast<__ubuf__ uint8_t *>(scratch1Ub));
    Gather(cmp_b8, raw_b8, idx_cmp);
    RegTensor<half> m_t1_h = (RegTensor<half> &)cmp_b8;

    RegTensor<half> m_blk_h, m_cur_h, m_old_h, m_new_h, v_ln_ps;
    Max(m_blk_h, m_t0_h, m_t1_h, preg_h64);
    Duplicate(v_ln_ps, static_cast<half>(lnPScale));
    Sub(m_cur_h, m_blk_h, v_ln_ps, preg_h64);
    LoadAlign(m_old_h, maxUb);
    Max(m_new_h, m_cur_h, m_old_h, preg_h64);

    RegTensor<float> e_even, e_odd, v_exp_max_f32, e_tmp;
    ExpSub<float, half, RegLayout::ZERO>(e_even, m_old_h, m_new_h, preg_h64);
    ExpSub<float, half, RegLayout::ONE>(e_odd, m_old_h, m_new_h, preg_h64);
    Interleave(v_exp_max_f32, e_tmp, e_even, e_odd);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_exp_max_f32, preg_f);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(maxUb, m_new_h, preg_h64);

    RegTensor<float> m_new_f32, mt_f32, d_f32, pmax_f32, scale_f32, k_f32, shift_f32, v_ln2;
    Cast<float, half, castTraitF16ToF32Zero>(e_even, m_new_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(e_odd, m_new_h, preg_h64);
    Interleave(m_new_f32, e_tmp, e_even, e_odd);
    Duplicate(v_ln2, static_cast<float>(0.6931471805599453f));

    RegTensor<uint32_t> e_u32, sc_u32, v_one_u32, v_254_u32;
    RegTensor<int32_t> k_i32, v_127_i32;
    Duplicate(v_one_u32, static_cast<uint32_t>(1));
    Duplicate(v_254_u32, static_cast<uint32_t>(254));
    Duplicate(v_127_i32, static_cast<int32_t>(127));

    RegTensor<half> sh_even, sh_packed;
    RegTensor<uint8_t> idx_ev16, idx_e4d, e_dup128, sc_i;
    LoadAlign(idx_ev16, idxEven16Ub);
    LoadAlign(idx_e4d, idxE4DupUb);

    // Tile 0
    Cast<float, half, castTraitF16ToF32Zero>(e_even, m_t0_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(e_odd, m_t0_h, preg_h64);
    Interleave(mt_f32, e_tmp, e_even, e_odd);
    Sub(d_f32, mt_f32, m_new_f32, preg_f);
    Exp<float, &expModeFastFtz>(pmax_f32, d_f32, preg_f);
    Muls(pmax_f32, pmax_f32, static_cast<float>(2.0f / 5.90f), preg_f);
    ShiftRights(e_u32, (RegTensor<uint32_t> &)pmax_f32, static_cast<int16_t>(23), preg_u32);
    Max(e_u32, e_u32, v_one_u32, preg_u32);
    Min(e_u32, e_u32, v_254_u32, preg_u32);
    ShiftLefts(sc_u32, e_u32, static_cast<int16_t>(23), preg_u32);
    scale_f32 = (RegTensor<float> &)sc_u32;
    StoreAlign<float, StoreDist::DIST_NORM_B32>(scale0F32Ub, scale_f32, preg_f);
    Sub(k_i32, (RegTensor<int32_t> &)e_u32, v_127_i32, preg_i32);
    Cast<float, int32_t, castTraitI32ToF32M6>(k_f32, k_i32, preg_i32);
    shift_f32 = m_new_f32;
    MulAddDst(shift_f32, k_f32, v_ln2, preg_f);
    Cast<half, float, castTraitF32ToHalfZeroM6>(sh_even, shift_f32, preg_f);
    Gather((RegTensor<uint8_t> &)sh_packed, (RegTensor<uint8_t> &)sh_even, idx_ev16);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(shift0Ub, sh_packed, preg_h64);
    Gather(e_dup128, (RegTensor<uint8_t> &)e_u32, idx_e4d);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(tmpScaleUb, e_dup128, preg_b8_128);

    // Tile 1
    Cast<float, half, castTraitF16ToF32Zero>(e_even, m_t1_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(e_odd, m_t1_h, preg_h64);
    Interleave(mt_f32, e_tmp, e_even, e_odd);
    Sub(d_f32, mt_f32, m_new_f32, preg_f);
    Exp<float, &expModeFastFtz>(pmax_f32, d_f32, preg_f);
    Muls(pmax_f32, pmax_f32, static_cast<float>(2.0f / 5.90f), preg_f);
    ShiftRights(e_u32, (RegTensor<uint32_t> &)pmax_f32, static_cast<int16_t>(23), preg_u32);
    Max(e_u32, e_u32, v_one_u32, preg_u32);
    Min(e_u32, e_u32, v_254_u32, preg_u32);
    ShiftLefts(sc_u32, e_u32, static_cast<int16_t>(23), preg_u32);
    scale_f32 = (RegTensor<float> &)sc_u32;
    StoreAlign<float, StoreDist::DIST_NORM_B32>(scale1F32Ub, scale_f32, preg_f);
    Sub(k_i32, (RegTensor<int32_t> &)e_u32, v_127_i32, preg_i32);
    Cast<float, int32_t, castTraitI32ToF32M6>(k_f32, k_i32, preg_i32);
    shift_f32 = m_new_f32;
    MulAddDst(shift_f32, k_f32, v_ln2, preg_f);
    Cast<half, float, castTraitF32ToHalfZeroM6>(sh_even, shift_f32, preg_f);
    Gather((RegTensor<uint8_t> &)sh_packed, (RegTensor<uint8_t> &)sh_even, idx_ev16);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(shift1Ub, sh_packed, preg_h64);
    Gather(e_dup128, (RegTensor<uint8_t> &)e_u32, idx_e4d);
    StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(tmpScaleUb + 128U, e_dup128, preg_b8_128);

    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign(sc_i, tmpScaleUb + i * 32U);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 0U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 1U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 2U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + 3U) * 32U, sc_i, preg_b8_32);
        LoadAlign(sc_i, tmpScaleUb + 128U + i * 32U);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 0U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 1U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 2U) * 32U, sc_i, preg_b8_32);
        StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + 3U) * 32U, sc_i, preg_b8_32);
    }
}

// Mode 2 Pass 2: Same ultra-lean 29-op zero-VMUL Pass 2, separate Tile 0 / Tile 1 shifts & sums!
__simd_vf__ inline void ProcessVec1Nz512Pass2Shift256VF(
    __ubuf__ uint8_t *pFp4Ub1,
    __ubuf__ uint8_t *pFp4Ub2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *shift0Ub,
    __ubuf__ half *shift1Ub,
    __ubuf__ float *scale0F32Ub,
    __ubuf__ float *scale1F32Ub,
    __ubuf__ half *scratch0Ub,
    __ubuf__ half *scratch1Ub,
    __ubuf__ uint8_t *idxFp4Ub,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S64,
    const uint16_t n2S64)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_bf = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);

    RegTensor<uint8_t> idx_fp4;
    LoadAlign(idx_fp4, idxFp4Ub);

    RegTensor<half> x0, x1, x2, x3, e0, e1, e2, e3;
    RegTensor<half> v_sh_lo, v_sh_hi, s_lo, s_hi;
    RegTensor<bfloat16_t> bf0, bf1, bf2, bf3;
    RegTensor<fp4x2_e2m1_t> p0, p1, p2, p3;
    RegTensor<uint8_t> p_out;

    for (uint16_t i = 0; i < 4; ++i) {
        // Tile 0
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_lo, shift0Ub + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_hi, shift0Ub + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));
        for (uint16_t kPair = 0; kPair < n1S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            LoadAlign(x0, srcUb1 + srcBase + 0U);
            LoadAlign(x1, srcUb1 + srcBase + 1024U);
            LoadAlign(x2, srcUb1 + srcBase + 2048U);
            LoadAlign(x3, srcUb1 + srcBase + 3072U);
            Sub(x0, x0, v_sh_lo, preg_h);
            Sub(x1, x1, v_sh_lo, preg_h);
            Sub(x2, x2, v_sh_lo, preg_h);
            Sub(x3, x3, v_sh_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U, p_out, preg_b8);

            LoadAlign(x0, srcUb1 + srcBase + 128U);
            LoadAlign(x1, srcUb1 + srcBase + 1152U);
            LoadAlign(x2, srcUb1 + srcBase + 2176U);
            LoadAlign(x3, srcUb1 + srcBase + 3200U);
            Sub(x0, x0, v_sh_hi, preg_h);
            Sub(x1, x1, v_sh_hi, preg_h);
            Sub(x2, x2, v_sh_hi, preg_h);
            Sub(x3, x3, v_sh_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
        }
        ReduceDataBlock<ReduceType::SUM>(s_lo, s_lo, preg_h);
        ReduceDataBlock<ReduceType::SUM>(s_hi, s_hi, preg_h);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch0Ub + i * 32, s_lo, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch0Ub + i * 32 + 16, s_hi, preg_h16);

        // Tile 1
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));
        if (n2S64 > 0) {
            LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_lo, shift1Ub + i * 16);
            LoadAlign<half, LoadDist::DIST_E2B_B16>(v_sh_hi, shift1Ub + i * 16 + 8);
            for (uint16_t kPair = 0; kPair < n2S64; ++kPair) {
                const uint32_t srcBase = i * 256U + kPair * 4096U;
                LoadAlign(x0, srcUb2 + srcBase + 0U);
                LoadAlign(x1, srcUb2 + srcBase + 1024U);
                LoadAlign(x2, srcUb2 + srcBase + 2048U);
                LoadAlign(x3, srcUb2 + srcBase + 3072U);
                Sub(x0, x0, v_sh_lo, preg_h);
                Sub(x1, x1, v_sh_lo, preg_h);
                Sub(x2, x2, v_sh_lo, preg_h);
                Sub(x3, x3, v_sh_lo, preg_h);
                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);
                Add(x0, e0, e1, preg_h);
                Add(x2, e2, e3, preg_h);
                Add(s_lo, s_lo, x0, preg_h);
                Add(s_lo, s_lo, x2, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
                Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
                StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U, p_out, preg_b8);

                LoadAlign(x0, srcUb2 + srcBase + 128U);
                LoadAlign(x1, srcUb2 + srcBase + 1152U);
                LoadAlign(x2, srcUb2 + srcBase + 2176U);
                LoadAlign(x3, srcUb2 + srcBase + 3200U);
                Sub(x0, x0, v_sh_hi, preg_h);
                Sub(x1, x1, v_sh_hi, preg_h);
                Sub(x2, x2, v_sh_hi, preg_h);
                Sub(x3, x3, v_sh_hi, preg_h);
                Exp<half, &expModeFastFtz>(e0, x0, preg_h);
                Exp<half, &expModeFastFtz>(e1, x1, preg_h);
                Exp<half, &expModeFastFtz>(e2, x2, preg_h);
                Exp<half, &expModeFastFtz>(e3, x3, preg_h);
                Add(x0, e0, e1, preg_h);
                Add(x2, e2, e3, preg_h);
                Add(s_hi, s_hi, x0, preg_h);
                Add(s_hi, s_hi, x2, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
                Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
                Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
                Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
                Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
                Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
                StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
            }
            ReduceDataBlock<ReduceType::SUM>(s_lo, s_lo, preg_h);
            ReduceDataBlock<ReduceType::SUM>(s_hi, s_hi, preg_h);
        }
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch1Ub + i * 32, s_lo, preg_h16);
        StoreAlign<half, StoreDist::DIST_NORM_B16>(scratch1Ub + i * 32 + 16, s_hi, preg_h16);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<uint8_t> idx_cmp, raw_b8, cmp_b8;
    LoadAlign(idx_cmp, cmpIdxUb);

    LoadAlign(raw_b8, reinterpret_cast<__ubuf__ uint8_t *>(scratch0Ub));
    Gather(cmp_b8, raw_b8, idx_cmp);
    RegTensor<half> sum0_h = (RegTensor<half> &)cmp_b8;
    RegTensor<float> sum_even, sum_odd, sum0_f32, sum1_f32, sum_tmp, v_sc0, v_sc1, v_exp_max, v_sum_old;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum0_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum0_h, preg_h64);
    Interleave(sum0_f32, sum_tmp, sum_even, sum_odd);

    LoadAlign(raw_b8, reinterpret_cast<__ubuf__ uint8_t *>(scratch1Ub));
    Gather(cmp_b8, raw_b8, idx_cmp);
    RegTensor<half> sum1_h = (RegTensor<half> &)cmp_b8;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum1_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum1_h, preg_h64);
    Interleave(sum1_f32, sum_tmp, sum_even, sum_odd);

    LoadAlign(v_sc0, scale0F32Ub);
    LoadAlign(v_sc1, scale1F32Ub);
    LoadAlign(v_exp_max, expMaxUb);
    LoadAlign(v_sum_old, sumUb);
    Mul(sum0_f32, sum0_f32, v_sc0, preg_f);
    MulAddDst(sum0_f32, sum1_f32, v_sc1, preg_f);
    MulAddDst(sum0_f32, v_exp_max, v_sum_old, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum0_f32, preg_f);
}

#elif H3_M6_QUANT_MODE == 3
// Mode 3 Pass 2: Per-64-col Shared E8M0 (1 VCGMAX, 0 idx_sh8, 0 VSEL, 1 v_inv broadcast!)
__simd_vf__ inline void ProcessVec1Nz512Pass2ExpMxfp4G64VF(
    __ubuf__ uint8_t *pFp4Ub1,
    __ubuf__ uint8_t *pFp4Ub2,
    __ubuf__ uint8_t *pScaleUb1,
    __ubuf__ uint8_t *pScaleUb2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *idxBaseUb,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S64,
    const uint16_t n2S64)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_bf = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16, len8_h = 8;
    uint32_t len8_u16 = 8, len32_b8 = 32;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);
    MaskReg preg_h8 = UpdateMask<half>(len8_h);
    MaskReg preg_u16_8 = UpdateMask<uint16_t>(len8_u16);
    MaskReg preg_b8_32 = UpdateMask<uint8_t>(len32_b8);

    RegTensor<uint8_t> idx_fp4, idx_e2b, idx_sc_lo, idx_sc_hi;
    LoadAlign(idx_fp4,   idxBaseUb + 0);
    LoadAlign(idx_e2b,   idxBaseUb + 256);
    LoadAlign(idx_sc_lo, idxBaseUb + 768);
    LoadAlign(idx_sc_hi, idxBaseUb + 1024);

    RegTensor<uint16_t> v_one_u16, v_254_u16;
    Duplicate(v_one_u16, static_cast<uint16_t>(1));
    Duplicate(v_254_u16, static_cast<uint16_t>(254));
    const half uosMul = static_cast<half>(2.0f / 6.05f);

    RegTensor<half> x0, x1, x2, x3, e0, e1, e2, e3;
    RegTensor<half> v_max_lo, v_max_hi, s_lo, s_hi, ma, mb;
    RegTensor<bfloat16_t> bf0, bf1, bf2, bf3, v_inv;
    RegTensor<fp4x2_e2m1_t> p0, p1, p2, p3;
    RegTensor<uint16_t> e_u16, inv_u16;
    RegTensor<uint8_t> p_out, sc_lo_b8, sc_hi_b8;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_lo, maxUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_hi, maxUb + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));

        for (uint16_t kPair = 0; kPair < n1S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb1 + srcBase + 0U);
            LoadAlign(x1, srcUb1 + srcBase + 1024U);
            LoadAlign(x2, srcUb1 + srcBase + 2048U);
            LoadAlign(x3, srcUb1 + srcBase + 3072U);
            Sub(x0, x0, v_max_lo, preg_h);
            Sub(x1, x1, v_max_lo, preg_h);
            Sub(x2, x2, v_max_lo, preg_h);
            Sub(x3, x3, v_max_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            Max(mb, e2, e3, preg_h);
            Max(ma, ma, mb, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Muls(ma, ma, uosMul, preg_h8);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, ma, preg_h8);
            ShiftRights(e_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_8);
            Max(e_u16, e_u16, v_one_u16, preg_u16_8);
            Gather(sc_lo_b8, (RegTensor<uint8_t> &)e_u16, idx_sc_lo);
            Sub(inv_u16, v_254_u16, e_u16, preg_u16_8);
            ShiftLefts(inv_u16, inv_u16, static_cast<int16_t>(7), preg_u16_8);
            Gather((RegTensor<uint8_t> &)v_inv, (RegTensor<uint8_t> &)inv_u16, idx_e2b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inv, preg_bf);
            Mul(bf1, bf1, v_inv, preg_bf);
            Mul(bf2, bf2, v_inv, preg_bf);
            Mul(bf3, bf3, v_inv, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // hi
            LoadAlign(x0, srcUb1 + srcBase + 128U);
            LoadAlign(x1, srcUb1 + srcBase + 1152U);
            LoadAlign(x2, srcUb1 + srcBase + 2176U);
            LoadAlign(x3, srcUb1 + srcBase + 3200U);
            Sub(x0, x0, v_max_hi, preg_h);
            Sub(x1, x1, v_max_hi, preg_h);
            Sub(x2, x2, v_max_hi, preg_h);
            Sub(x3, x3, v_max_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            Max(mb, e2, e3, preg_h);
            Max(ma, ma, mb, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Muls(ma, ma, uosMul, preg_h8);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, ma, preg_h8);
            ShiftRights(e_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_8);
            Max(e_u16, e_u16, v_one_u16, preg_u16_8);
            Gather(sc_hi_b8, (RegTensor<uint8_t> &)e_u16, idx_sc_hi);
            Or(sc_lo_b8, sc_lo_b8, sc_hi_b8, preg_b8_32);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + kPair) * 32U, sc_lo_b8, preg_b8_32);
            Sub(inv_u16, v_254_u16, e_u16, preg_u16_8);
            ShiftLefts(inv_u16, inv_u16, static_cast<int16_t>(7), preg_u16_8);
            Gather((RegTensor<uint8_t> &)v_inv, (RegTensor<uint8_t> &)inv_u16, idx_e2b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inv, preg_bf);
            Mul(bf1, bf1, v_inv, preg_bf);
            Mul(bf2, bf2, v_inv, preg_bf);
            Mul(bf3, bf3, v_inv, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
        }

        for (uint16_t kPair = 0; kPair < n2S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // lo
            LoadAlign(x0, srcUb2 + srcBase + 0U);
            LoadAlign(x1, srcUb2 + srcBase + 1024U);
            LoadAlign(x2, srcUb2 + srcBase + 2048U);
            LoadAlign(x3, srcUb2 + srcBase + 3072U);
            Sub(x0, x0, v_max_lo, preg_h);
            Sub(x1, x1, v_max_lo, preg_h);
            Sub(x2, x2, v_max_lo, preg_h);
            Sub(x3, x3, v_max_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            Max(mb, e2, e3, preg_h);
            Max(ma, ma, mb, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Muls(ma, ma, uosMul, preg_h8);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, ma, preg_h8);
            ShiftRights(e_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_8);
            Max(e_u16, e_u16, v_one_u16, preg_u16_8);
            Gather(sc_lo_b8, (RegTensor<uint8_t> &)e_u16, idx_sc_lo);
            Sub(inv_u16, v_254_u16, e_u16, preg_u16_8);
            ShiftLefts(inv_u16, inv_u16, static_cast<int16_t>(7), preg_u16_8);
            Gather((RegTensor<uint8_t> &)v_inv, (RegTensor<uint8_t> &)inv_u16, idx_e2b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inv, preg_bf);
            Mul(bf1, bf1, v_inv, preg_bf);
            Mul(bf2, bf2, v_inv, preg_bf);
            Mul(bf3, bf3, v_inv, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // hi
            LoadAlign(x0, srcUb2 + srcBase + 128U);
            LoadAlign(x1, srcUb2 + srcBase + 1152U);
            LoadAlign(x2, srcUb2 + srcBase + 2176U);
            LoadAlign(x3, srcUb2 + srcBase + 3200U);
            Sub(x0, x0, v_max_hi, preg_h);
            Sub(x1, x1, v_max_hi, preg_h);
            Sub(x2, x2, v_max_hi, preg_h);
            Sub(x3, x3, v_max_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            Max(mb, e2, e3, preg_h);
            Max(ma, ma, mb, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Muls(ma, ma, uosMul, preg_h8);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, ma, preg_h8);
            ShiftRights(e_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_8);
            Max(e_u16, e_u16, v_one_u16, preg_u16_8);
            Gather(sc_hi_b8, (RegTensor<uint8_t> &)e_u16, idx_sc_hi);
            Or(sc_lo_b8, sc_lo_b8, sc_hi_b8, preg_b8_32);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + kPair) * 32U, sc_lo_b8, preg_b8_32);
            Sub(inv_u16, v_254_u16, e_u16, preg_u16_8);
            ShiftLefts(inv_u16, inv_u16, static_cast<int16_t>(7), preg_u16_8);
            Gather((RegTensor<uint8_t> &)v_inv, (RegTensor<uint8_t> &)inv_u16, idx_e2b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inv, preg_bf);
            Mul(bf1, bf1, v_inv, preg_bf);
            Mul(bf2, bf2, v_inv, preg_bf);
            Mul(bf3, bf3, v_inv, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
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

    RegTensor<float> sum_even, sum_odd, sum_cur_f32, sum_tmp;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
    Interleave(sum_cur_f32, sum_tmp, sum_even, sum_odd);

    RegTensor<float> v_exp_max, v_sum_old;
    LoadAlign(v_exp_max, expMaxUb);
    LoadAlign(v_sum_old, sumUb);
    MulAddDst(sum_cur_f32, v_exp_max, v_sum_old, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_cur_f32, preg_f);
}

#else
// Mode 0 Pass 2: Per-32-col Online UOS MXFP4 (Reference fine granularity)
__simd_vf__ inline void ProcessVec1Nz512Pass2ExpMxfp4VF(
    __ubuf__ uint8_t *pFp4Ub1,
    __ubuf__ uint8_t *pFp4Ub2,
    __ubuf__ uint8_t *pScaleUb1,
    __ubuf__ uint8_t *pScaleUb2,
    __ubuf__ half *srcUb1,
    __ubuf__ half *srcUb2,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *idxBaseUb,
    __ubuf__ uint8_t *cmpIdxUb,
    const uint16_t n1S64,
    const uint16_t n2S64)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_bf = CreateMask<bfloat16_t, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64_h = 64, len16_h = 16, len8_h = 8;
    uint32_t len16_u16 = 16, len32_b8 = 32;
    MaskReg preg_h64 = UpdateMask<half>(len64_h);
    MaskReg preg_h16 = UpdateMask<half>(len16_h);
    MaskReg preg_h8 = UpdateMask<half>(len8_h);
    MaskReg preg_u16_16 = UpdateMask<uint16_t>(len16_u16);
    MaskReg preg_b8_32 = UpdateMask<uint8_t>(len32_b8);

    RegTensor<uint8_t> idx_fp4, idx_e2b_a, idx_e2b_b, idx_sc_lo, idx_sc_hi, idx_sh8;
    LoadAlign(idx_fp4,   idxBaseUb + 0);
    LoadAlign(idx_e2b_a, idxBaseUb + 256);
    LoadAlign(idx_e2b_b, idxBaseUb + 512);
    LoadAlign(idx_sc_lo, idxBaseUb + 768);
    LoadAlign(idx_sc_hi, idxBaseUb + 1024);
    LoadAlign(idx_sh8,   idxBaseUb + 1280);

    RegTensor<uint16_t> v_one_u16, v_254_u16;
    Duplicate(v_one_u16, static_cast<uint16_t>(1));
    Duplicate(v_254_u16, static_cast<uint16_t>(254));

    const half uosMul = static_cast<half>(2.0f / 6.05f);

    RegTensor<half> x0, x1, x2, x3, e0, e1, e2, e3;
    RegTensor<half> v_max_lo, v_max_hi, s_lo, s_hi, ma, mb, mb_sh, mab;
    RegTensor<bfloat16_t> bf0, bf1, bf2, bf3, v_inva, v_invb;
    RegTensor<fp4x2_e2m1_t> p0, p1, p2, p3;
    RegTensor<uint16_t> eab_u16, inv_ab;
    RegTensor<uint8_t> p_out, sc_lo_b8, sc_hi_b8;

    for (uint16_t i = 0; i < 4; ++i) {
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_lo, maxUb + i * 16);
        LoadAlign<half, LoadDist::DIST_E2B_B16>(v_max_hi, maxUb + i * 16 + 8);
        Duplicate(s_lo, static_cast<half>(0.0f));
        Duplicate(s_hi, static_cast<half>(0.0f));

        // Tile 0 (cols 0..min(S2,256)-1)
        for (uint16_t kPair = 0; kPair < n1S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // --- lo: rows 16*i .. 16*i+7 (ZERO barriers, fused 16-lane E8M0 + in-reg Gather) ---
            LoadAlign(x0, srcUb1 + srcBase + 0U);
            LoadAlign(x1, srcUb1 + srcBase + 1024U);
            LoadAlign(x2, srcUb1 + srcBase + 2048U);
            LoadAlign(x3, srcUb1 + srcBase + 3072U);
            Sub(x0, x0, v_max_lo, preg_h);
            Sub(x1, x1, v_max_lo, preg_h);
            Sub(x2, x2, v_max_lo, preg_h);
            Sub(x3, x3, v_max_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Max(mb, e2, e3, preg_h);
            ReduceDataBlock<ReduceType::MAX>(mb, mb, preg_h);
            Gather((RegTensor<uint8_t> &)mb_sh, (RegTensor<uint8_t> &)mb, idx_sh8);
            Select(mab, ma, mb_sh, preg_h8);
            Muls(mab, mab, uosMul, preg_h16);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, mab, preg_h16);
            ShiftRights(eab_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_16);
            Max(eab_u16, eab_u16, v_one_u16, preg_u16_16);
            Gather(sc_lo_b8, (RegTensor<uint8_t> &)eab_u16, idx_sc_lo);
            Sub(inv_ab, v_254_u16, eab_u16, preg_u16_16);
            ShiftLefts(inv_ab, inv_ab, static_cast<int16_t>(7), preg_u16_16);
            Gather((RegTensor<uint8_t> &)v_inva, (RegTensor<uint8_t> &)inv_ab, idx_e2b_a);
            Gather((RegTensor<uint8_t> &)v_invb, (RegTensor<uint8_t> &)inv_ab, idx_e2b_b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inva, preg_bf);
            Mul(bf1, bf1, v_inva, preg_bf);
            Mul(bf2, bf2, v_invb, preg_bf);
            Mul(bf3, bf3, v_invb, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // --- hi: rows 16*i+8 .. 16*i+15 ---
            LoadAlign(x0, srcUb1 + srcBase + 128U);
            LoadAlign(x1, srcUb1 + srcBase + 1152U);
            LoadAlign(x2, srcUb1 + srcBase + 2176U);
            LoadAlign(x3, srcUb1 + srcBase + 3200U);
            Sub(x0, x0, v_max_hi, preg_h);
            Sub(x1, x1, v_max_hi, preg_h);
            Sub(x2, x2, v_max_hi, preg_h);
            Sub(x3, x3, v_max_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Max(mb, e2, e3, preg_h);
            ReduceDataBlock<ReduceType::MAX>(mb, mb, preg_h);
            Gather((RegTensor<uint8_t> &)mb_sh, (RegTensor<uint8_t> &)mb, idx_sh8);
            Select(mab, ma, mb_sh, preg_h8);
            Muls(mab, mab, uosMul, preg_h16);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, mab, preg_h16);
            ShiftRights(eab_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_16);
            Max(eab_u16, eab_u16, v_one_u16, preg_u16_16);
            Gather(sc_hi_b8, (RegTensor<uint8_t> &)eab_u16, idx_sc_hi);
            Or(sc_lo_b8, sc_lo_b8, sc_hi_b8, preg_b8_32);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb1 + (i * 4U + kPair) * 32U, sc_lo_b8, preg_b8_32);

            Sub(inv_ab, v_254_u16, eab_u16, preg_u16_16);
            ShiftLefts(inv_ab, inv_ab, static_cast<int16_t>(7), preg_u16_16);
            Gather((RegTensor<uint8_t> &)v_inva, (RegTensor<uint8_t> &)inv_ab, idx_e2b_a);
            Gather((RegTensor<uint8_t> &)v_invb, (RegTensor<uint8_t> &)inv_ab, idx_e2b_b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inva, preg_bf);
            Mul(bf1, bf1, v_inva, preg_bf);
            Mul(bf2, bf2, v_invb, preg_bf);
            Mul(bf3, bf3, v_invb, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub1 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
        }

        // Tile 1 (cols 256..S2-1)
        for (uint16_t kPair = 0; kPair < n2S64; ++kPair) {
            const uint32_t srcBase = i * 256U + kPair * 4096U;
            // --- lo ---
            LoadAlign(x0, srcUb2 + srcBase + 0U);
            LoadAlign(x1, srcUb2 + srcBase + 1024U);
            LoadAlign(x2, srcUb2 + srcBase + 2048U);
            LoadAlign(x3, srcUb2 + srcBase + 3072U);
            Sub(x0, x0, v_max_lo, preg_h);
            Sub(x1, x1, v_max_lo, preg_h);
            Sub(x2, x2, v_max_lo, preg_h);
            Sub(x3, x3, v_max_lo, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_lo, s_lo, x0, preg_h);
            Add(s_lo, s_lo, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Max(mb, e2, e3, preg_h);
            ReduceDataBlock<ReduceType::MAX>(mb, mb, preg_h);
            Gather((RegTensor<uint8_t> &)mb_sh, (RegTensor<uint8_t> &)mb, idx_sh8);
            Select(mab, ma, mb_sh, preg_h8);
            Muls(mab, mab, uosMul, preg_h16);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, mab, preg_h16);
            ShiftRights(eab_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_16);
            Max(eab_u16, eab_u16, v_one_u16, preg_u16_16);
            Gather(sc_lo_b8, (RegTensor<uint8_t> &)eab_u16, idx_sc_lo);
            Sub(inv_ab, v_254_u16, eab_u16, preg_u16_16);
            ShiftLefts(inv_ab, inv_ab, static_cast<int16_t>(7), preg_u16_16);
            Gather((RegTensor<uint8_t> &)v_inva, (RegTensor<uint8_t> &)inv_ab, idx_e2b_a);
            Gather((RegTensor<uint8_t> &)v_invb, (RegTensor<uint8_t> &)inv_ab, idx_e2b_b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inva, preg_bf);
            Mul(bf1, bf1, v_inva, preg_bf);
            Mul(bf2, bf2, v_invb, preg_bf);
            Mul(bf3, bf3, v_invb, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U, p_out, preg_b8);

            // --- hi ---
            LoadAlign(x0, srcUb2 + srcBase + 128U);
            LoadAlign(x1, srcUb2 + srcBase + 1152U);
            LoadAlign(x2, srcUb2 + srcBase + 2176U);
            LoadAlign(x3, srcUb2 + srcBase + 3200U);
            Sub(x0, x0, v_max_hi, preg_h);
            Sub(x1, x1, v_max_hi, preg_h);
            Sub(x2, x2, v_max_hi, preg_h);
            Sub(x3, x3, v_max_hi, preg_h);
            Exp<half, &expModeFastFtz>(e0, x0, preg_h);
            Exp<half, &expModeFastFtz>(e1, x1, preg_h);
            Exp<half, &expModeFastFtz>(e2, x2, preg_h);
            Exp<half, &expModeFastFtz>(e3, x3, preg_h);
            Add(x0, e0, e1, preg_h);
            Add(x2, e2, e3, preg_h);
            Add(s_hi, s_hi, x0, preg_h);
            Add(s_hi, s_hi, x2, preg_h);

            Max(ma, e0, e1, preg_h);
            ReduceDataBlock<ReduceType::MAX>(ma, ma, preg_h);
            Max(mb, e2, e3, preg_h);
            ReduceDataBlock<ReduceType::MAX>(mb, mb, preg_h);
            Gather((RegTensor<uint8_t> &)mb_sh, (RegTensor<uint8_t> &)mb, idx_sh8);
            Select(mab, ma, mb_sh, preg_h8);
            Muls(mab, mab, uosMul, preg_h16);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, mab, preg_h16);
            ShiftRights(eab_u16, (RegTensor<uint16_t> &)bf0, static_cast<int16_t>(7), preg_u16_16);
            Max(eab_u16, eab_u16, v_one_u16, preg_u16_16);
            Gather(sc_hi_b8, (RegTensor<uint8_t> &)eab_u16, idx_sc_hi);
            Or(sc_lo_b8, sc_lo_b8, sc_hi_b8, preg_b8_32);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pScaleUb2 + (i * 4U + kPair) * 32U, sc_lo_b8, preg_b8_32);

            Sub(inv_ab, v_254_u16, eab_u16, preg_u16_16);
            ShiftLefts(inv_ab, inv_ab, static_cast<int16_t>(7), preg_u16_16);
            Gather((RegTensor<uint8_t> &)v_inva, (RegTensor<uint8_t> &)inv_ab, idx_e2b_a);
            Gather((RegTensor<uint8_t> &)v_invb, (RegTensor<uint8_t> &)inv_ab, idx_e2b_b);

            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf0, e0, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf1, e1, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf2, e2, preg_h);
            Cast<bfloat16_t, half, castTraitHalfToBf16M6>(bf3, e3, preg_h);
            Mul(bf0, bf0, v_inva, preg_bf);
            Mul(bf1, bf1, v_inva, preg_bf);
            Mul(bf2, bf2, v_invb, preg_bf);
            Mul(bf3, bf3, v_invb, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_0>(p0, bf0, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_1>(p1, bf1, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_2>(p2, bf2, preg_bf);
            Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBf16ToFp4_3>(p3, bf3, preg_bf);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
            Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
            Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
            Gather(p_out, (RegTensor<uint8_t> &)p0, idx_fp4);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(pFp4Ub2 + kPair * 2048U + i * 512U + 256U, p_out, preg_b8);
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

    RegTensor<float> sum_even, sum_odd, sum_cur_f32, sum_tmp;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, sum_h, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, sum_h, preg_h64);
    Interleave(sum_cur_f32, sum_tmp, sum_even, sum_odd);

    RegTensor<float> v_exp_max, v_sum_old;
    LoadAlign(v_exp_max, expMaxUb);
    LoadAlign(v_sum_old, sumUb);
    MulAddDst(sum_cur_f32, v_exp_max, v_sum_old, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_cur_f32, preg_f);
}
#endif // H3_M6_QUANT_MODE

__aicore__ inline void MaskNz512TailHalf64(
    const LocalTensor<half> &srcTensor,
    const uint32_t tileOffsetHalf,
    const uint32_t validCols,
    const uint32_t align16,
    const uint32_t align64)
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
    for (uint32_t col = align16; col < align64; col += 16) {
        uint32_t padOff = tileOffsetHalf + (col >> 4) * (64 * 16);
        Duplicate(srcTensor[padOff], minHalf, 64 * 16);
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void ProcessVec1VfNz512Mxfp4(
    const LocalTensor<uint8_t> &m6OutBuf,
    const LocalTensor<float> &expSumTensor,
    const LocalTensor<half> &maxTensor,
    const LocalTensor<half> &srcTensor,
    const LocalTensor<float> &expMaxTensor,
    const LocalTensor<uint8_t> &scratchBuf,
    const uint32_t originN,
    const float lnPScale,
    const bool isSpecReady = false,
    const TEventID vToSId = 0)
{
    const uint32_t n1 = (originN > 256) ? 256 : originN;
    const uint32_t n2 = (originN > 256) ? (originN - 256) : 0;
    const uint32_t n1A16 = (n1 + 15) >> 4 << 4;
    const uint32_t n1A64 = (n1 + 63) >> 6 << 6;
    const uint32_t n2A16 = (n2 + 15) >> 4 << 4;
    const uint32_t n2A64 = (n2 + 63) >> 6 << 6;

    if (unlikely(n1 < n1A64)) {
        MaskNz512TailHalf64(srcTensor, 0, n1, n1A16, n1A64);
    }
    if (unlikely(n2 > 0 && n2 < n2A64)) {
        MaskNz512TailHalf64(srcTensor, 64 * 256, n2, n2A16, n2A64);
    }

    __ubuf__ half *srcUb1 = (__ubuf__ half *)srcTensor.GetPhyAddr();
    __ubuf__ half *srcUb2 = srcUb1 + 64 * 256;
    __ubuf__ uint8_t *outBase = (__ubuf__ uint8_t *)m6OutBuf.GetPhyAddr();
    __ubuf__ uint8_t *pFp4Ub1 = outBase + 0;
    __ubuf__ uint8_t *pFp4Ub2 = outBase + 8192;
    __ubuf__ uint8_t *pScaleUb1 = outBase + 16384;
    __ubuf__ uint8_t *pScaleUb2 = outBase + 16896;
    __ubuf__ uint8_t *idxBaseUb = outBase + 17408;

    __ubuf__ float *expMaxUb = (__ubuf__ float *)expMaxTensor.GetPhyAddr();
    __ubuf__ float *sumUb = (__ubuf__ float *)expSumTensor.GetPhyAddr();
    __ubuf__ half *maxUb = (__ubuf__ half *)maxTensor.GetPhyAddr();
    __ubuf__ half *scratchUb = (__ubuf__ half *)scratchBuf.GetPhyAddr();
    __ubuf__ uint8_t *cmpIdxUb = (__ubuf__ uint8_t *)scratchBuf.GetPhyAddr() + 256;

    const uint16_t n1S16 = static_cast<uint16_t>(n1A64 >> 4);
    const uint16_t n2S16 = static_cast<uint16_t>(n2A64 >> 4);
    const uint16_t n1S64 = static_cast<uint16_t>(n1A64 >> 6);
    const uint16_t n2S64 = static_cast<uint16_t>(n2A64 >> 6);
    (void)isSpecReady;
    (void)vToSId;

#if (H3_M6_QUANT_MODE == 1) || (H3_M6_QUANT_MODE == 4) || (H3_M6_QUANT_MODE == 5) || (H3_M6_QUANT_MODE == 6) || (H3_M6_QUANT_MODE == 7) || (H3_M6_QUANT_MODE == 8) || (H3_M6_QUANT_MODE == 9) || (H3_M6_QUANT_MODE == 10)
    __ubuf__ uint8_t *idxEven16Ub = outBase + 18688;
    __ubuf__ uint8_t *idxE4DupUb  = outBase + 18944;
    __ubuf__ half *shift0Ub       = reinterpret_cast<__ubuf__ half *>(outBase + 19200);
    __ubuf__ float *scale0F32Ub   = reinterpret_cast<__ubuf__ float *>(outBase + 19456);
    __ubuf__ uint8_t *tmpScaleUb  = outBase + 19968;
#if H3_M6_QUANT_MODE == 10
    if (likely(isSpecReady)) {
        // Mode 10: Zero-V_S-sync pure-async 1-pass Dual-MXFP4 (reuses blk 1 shift/scale!)
        ProcessVec1Nz512Pass2Shift512NoGatherVF<false, true>(
            pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
            shift0Ub, scale0F32Ub, scratchUb, cmpIdxUb, n1S64, n2S64);
        return;
    }
    ProcessVec1Nz512Pass1Shift512VF<false>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 6.25f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2Shift512NoGatherVF<false, false>(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, cmpIdxUb, n1S64, n2S64);
#elif H3_M6_QUANT_MODE == 9
    if (likely(isSpecReady)) {
        // Mode 9: 1-word (or 2-word if H3_M6_SPEC_LO>0) V_S Speculative 1-Pass Dual-MXFP4 with exact fallback!
        ProcessVec1Nz512Pass2Shift512NoGatherVF<true, false>(
            pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
            shift0Ub, scale0F32Ub, scratchUb, cmpIdxUb, n1S64, n2S64);
        SetFlag<HardEvent::V_S>(vToSId);
        WaitFlag<HardEvent::V_S>(vToSId);
        uint64_t max4 = *reinterpret_cast<__ubuf__ uint64_t *>(scratchUb + 64);
        uint16_t hi0 = static_cast<uint16_t>(max4 & 0xFFFFU);
        uint16_t hi1 = static_cast<uint16_t>((max4 >> 16) & 0xFFFFU);
        uint16_t hi2 = static_cast<uint16_t>((max4 >> 32) & 0xFFFFU);
        uint16_t hi3 = static_cast<uint16_t>((max4 >> 48) & 0xFFFFU);
        bool needFallback = (hi0 >= H3_M6_SPEC_HI) || (hi1 >= H3_M6_SPEC_HI) ||
                            (hi2 >= H3_M6_SPEC_HI) || (hi3 >= H3_M6_SPEC_HI);
#if H3_M6_SPEC_LO > 0
        uint64_t min4 = *reinterpret_cast<__ubuf__ uint64_t *>(scratchUb + 80);
        uint16_t lo0 = static_cast<uint16_t>(min4 & 0xFFFFU);
        uint16_t lo1 = static_cast<uint16_t>((min4 >> 16) & 0xFFFFU);
        uint16_t lo2 = static_cast<uint16_t>((min4 >> 32) & 0xFFFFU);
        uint16_t lo3 = static_cast<uint16_t>((min4 >> 48) & 0xFFFFU);
        needFallback = needFallback || (lo0 < H3_M6_SPEC_LO) || (lo1 < H3_M6_SPEC_LO) ||
                                       (lo2 < H3_M6_SPEC_LO) || (lo3 < H3_M6_SPEC_LO);
#endif
        if (likely(!needFallback)) {
            CommitSpecSumMxfp4VF(expMaxUb, sumUb, scale0F32Ub, scratchUb);
            return;
        }
        PipeBarrier<PIPE_ALL>();
    }
    ProcessVec1Nz512Pass1Shift512VF<false>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 6.25f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2Shift512NoGatherVF<false, false>(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, cmpIdxUb, n1S64, n2S64);
#elif H3_M6_QUANT_MODE == 8
    if (likely(isSpecReady)) {
        ProcessVec1Nz512Pass2Shift512NoGatherVF<true>(
            pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
            shift0Ub, scale0F32Ub, scratchUb, cmpIdxUb, n1S64, n2S64);
        SetFlag<HardEvent::V_S>(vToSId);
        WaitFlag<HardEvent::V_S>(vToSId);
        __ubuf__ uint16_t *sumBits = reinterpret_cast<__ubuf__ uint16_t *>(scratchUb);
        bool needFallback = false;
        for (int r = 0; r < 64; ++r) {
            uint16_t b = sumBits[r];
            // Trigger exact Pass 1+2 if sum_h >= 768.0 (0x6200, incl. Inf/NaN) or < 1.0 (0x3C00, scale drop)
            if (unlikely(b >= 0x6200U || b < 0x3C00U)) {
                needFallback = true;
                break;
            }
        }
        if (likely(!needFallback)) {
            CommitSpecSumMxfp4VF(expMaxUb, sumUb, scale0F32Ub, scratchUb);
            return;
        }
        PipeBarrier<PIPE_ALL>();
    }
    ProcessVec1Nz512Pass1Shift512VF<false>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 6.25f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2Shift512NoGatherVF<false>(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, cmpIdxUb, n1S64, n2S64);
#elif H3_M6_QUANT_MODE == 7
    ProcessVec1Nz512Pass1Shift512VF<false>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 6.25f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2Shift512NoGatherVF<false>(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, cmpIdxUb, n1S64, n2S64);
#elif H3_M6_QUANT_MODE == 4
    ProcessVec1Nz512Pass1Shift512VF<false>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 5.90f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2SchraudolphVF<false>(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, idxBaseUb, cmpIdxUb, n1S64, n2S64);
#elif H3_M6_QUANT_MODE == 5
    ProcessVec1Nz512Pass1Shift512VF<true>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 5.90f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2SchraudolphVF<true>(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, idxBaseUb, cmpIdxUb, n1S64, n2S64);
#elif H3_M6_QUANT_MODE == 6
    ProcessVec1Nz512Pass1Shift512VF<false>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 6.25f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2Shift512IlpVF(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, idxBaseUb, cmpIdxUb, n1S64, n2S64);
#else
    ProcessVec1Nz512Pass1Shift512VF<false>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb, shift0Ub, scale0F32Ub, tmpScaleUb,
        n1S16, n2S16, lnPScale, static_cast<float>(2.0f / 5.90f));
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2Shift512VF(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, scale0F32Ub, scratchUb, idxBaseUb, cmpIdxUb, n1S64, n2S64);
#endif
#elif H3_M6_QUANT_MODE == 2
    __ubuf__ uint8_t *idxEven16Ub = outBase + 18688;
    __ubuf__ uint8_t *idxE4DupUb  = outBase + 18944;
    __ubuf__ half *shift0Ub       = reinterpret_cast<__ubuf__ half *>(outBase + 19200);
    __ubuf__ half *shift1Ub       = reinterpret_cast<__ubuf__ half *>(outBase + 19328);
    __ubuf__ float *scale0F32Ub   = reinterpret_cast<__ubuf__ float *>(outBase + 19456);
    __ubuf__ float *scale1F32Ub   = reinterpret_cast<__ubuf__ float *>(outBase + 19712);
    __ubuf__ uint8_t *tmpScaleUb  = outBase + 19968;
    __ubuf__ half *scratch1Ub     = reinterpret_cast<__ubuf__ half *>(outBase + 20224);
    ProcessVec1Nz512Pass1Max256VF(srcUb1, srcUb2, scratchUb, scratch1Ub, n1S16, n2S16);
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass1Calc256VF(
        expMaxUb, maxUb, scratchUb, scratch1Ub, cmpIdxUb,
        pScaleUb1, pScaleUb2, idxEven16Ub, idxE4DupUb,
        shift0Ub, shift1Ub, scale0F32Ub, scale1F32Ub, tmpScaleUb, lnPScale);
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2Shift256VF(
        pFp4Ub1, pFp4Ub2, srcUb1, srcUb2, expMaxUb, sumUb,
        shift0Ub, shift1Ub, scale0F32Ub, scale1F32Ub,
        scratchUb, scratch1Ub, idxBaseUb, cmpIdxUb, n1S64, n2S64);
#elif H3_M6_QUANT_MODE == 3
    ProcessVec1Nz512Pass1MaxVF<true>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb, n1S16, n2S16, lnPScale);
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2ExpMxfp4G64VF(
        pFp4Ub1, pFp4Ub2, pScaleUb1, pScaleUb2, srcUb1, srcUb2,
        expMaxUb, sumUb, maxUb, scratchUb, idxBaseUb, cmpIdxUb, n1S64, n2S64);
#else
    ProcessVec1Nz512Pass1MaxVF<true>(
        srcUb1, srcUb2, expMaxUb, maxUb, scratchUb, cmpIdxUb, n1S16, n2S16, lnPScale);
    PipeBarrier<PIPE_V>();
    ProcessVec1Nz512Pass2ExpMxfp4VF(
        pFp4Ub1, pFp4Ub2, pScaleUb1, pScaleUb2, srcUb1, srcUb2,
        expMaxUb, sumUb, maxUb, scratchUb, idxBaseUb, cmpIdxUb, n1S64, n2S64);
#endif
}
#endif

} // namespace FaVectorApi

#endif // VF_SOFTMAX_NZ512_F16_H_
