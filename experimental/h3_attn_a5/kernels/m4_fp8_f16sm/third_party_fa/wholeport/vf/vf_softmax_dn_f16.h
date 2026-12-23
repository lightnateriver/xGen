// SPDX-License-Identifier: Apache-2.0
// M4 (Stage D): Custom 128-wide FP16 DN Softmax MicroAPI Vector Functions for Ascend 950 DT (dav-3510)
//
// Two specialized high-throughput paths fed by Cube Fixpipe QF322F16_PRE (L0C f32 -> UB f16 with fused deqScalar):
//   1. ProcessVec1DnF16ToHif8VF:
//      100% 128-wide half Softmax (LoadAlign/Max/Sub/vexp/Add/Cast<hifloat8_t,half> all at 128 elems/instr!).
//      Uses ExpAlgo::PRECISION_1ULP_FTZ_TRUE to emit single-instruction bare `vexp` on half.
//      Maintains global max (half[64]) and global sum (float[64]) with exact FP32 online rescaling via ExpSub<float,half>.
//   2. ProcessVec1DnF16ToFp8VF:
//      128-wide half Pass-1 Max + 128-wide half LoadAlign + ExpSub<float,half> (0 Muls, exact FP32 exp & sum)
//      + Cast<fp8_e4m3fn_t,float> + 4-row contiguous pack to UB (eliminating bank-stride overhead).

#ifndef VF_SOFTMAX_DN_F16_H_
#define VF_SOFTMAX_DN_F16_H_

#include "kernel_tensor.h"
#include "vf_basic_block_utils.h"

namespace FaVectorApi {
using namespace AscendC;
using namespace MicroAPI;

static constexpr CastTrait castTraitF16ToF32Zero = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN
};
static constexpr CastTrait castTraitF16ToF32One = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN
};
static constexpr CastTrait castTraitF16ToHif8Zero = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND
};
static constexpr CastTrait castTraitF16ToHif8One = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND
};
static constexpr ExpSpecificMode expModeFastFtz = {
    MaskMergeMode::ZEROING, ExpAlgo::PRECISION_1ULP_FTZ_TRUE, ExpPrecision::NORMAL
};

// =====================================================================================================
// Path 1: 100% 128-wide FP16 DN Softmax -> HiFloat8 (hifloat8_t)
//   srcUb: [256, 64] half (already multiplied by scale * deScaleQ * deScaleK in Cube Fixpipe QF322F16_PRE)
//   dstUb: [64 chunks, 256 bytes] hifloat8_t (chunk i has [rows 4i..4i+3, q=0..31] then [q=32..63])
//   maxUb: [64] half (shifted by -ln(pScale))
//   sumUb: [64] float
//   expMaxUb: [64] float (exp(max_old - max_new), written when isUpdate==true)
//   scratchUb: 512 bytes temporary UB (for 64-elem half/float pair fold)
//   indexesUb: 256 bytes idx_4row_hif8
// =====================================================================================================
template <bool isUpdate, uint16_t ubN = 256>
__simd_vf__ inline void ProcessVec1DnF16ToHif8VF(
    __ubuf__ hifloat8_t *dstUb,
    __ubuf__ half *srcUb,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *indexesUb,
    const uint32_t originN,
    const float lnPScale)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64 = 64;
    MaskReg preg_h64 = UpdateMask<half>(len64);

    half minHalf = static_cast<half>(-30000.0f); // safely finite after subtracting any score max
    RegTensor<half> v_min_h;
    Duplicate(v_min_h, minHalf);

    // Mask out-of-range tail rows [originN, ubN) with -65504.0h (64 half per row)
    for (uint16_t r = originN; r < ubN; ++r) {
        StoreAlign<half, StoreDist::DIST_NORM_B16>(srcUb + r * 64, v_min_h, preg_h64);
    }
    if (originN < ubN) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    // Pass 1: 128-wide half Max across 256 rows (32 iters x 4 regs x 2 rows = 256 rows)
    RegTensor<half> m0, m1, m2, m3;
    RegTensor<half> x0, x1, x2, x3;
    Duplicate(m0, minHalf);
    Duplicate(m1, minHalf);
    Duplicate(m2, minHalf);
    Duplicate(m3, minHalf);

    for (uint16_t it = 0; it < uint16_t(ubN / 8); ++it) {
        LoadAlign(x0, srcUb + it * 512);
        LoadAlign(x1, srcUb + it * 512 + 128);
        LoadAlign(x2, srcUb + it * 512 + 256);
        LoadAlign(x3, srcUb + it * 512 + 384);
        Max(m0, m0, x0, preg_h);
        Max(m1, m1, x1, preg_h);
        Max(m2, m2, x2, preg_h);
        Max(m3, m3, x3, preg_h);
    }
    Max(m0, m0, m2, preg_h);
    Max(m1, m1, m3, preg_h);
    Max(m0, m0, m1, preg_h);

    // Fold upper 64 lanes (odd rows) onto lower 64 lanes (even rows) via 256B scratch
    StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb, m0, preg_h);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<half> m_hi;
    LoadAlign(m_hi, scratchUb + 64); // loads lanes [64..127] into [0..63]
    Max(m0, m0, m_hi, preg_h64);     // m0[0..63] = block max over all 256 rows

    // Shift max by -ln(pScale) so exp(x - max_shifted) in [0, pScale] (pScale = 16.0 -> sum <= 4096 in half!)
    RegTensor<half> v_ln_ps;
    Duplicate(v_ln_ps, static_cast<half>(lnPScale));
    Sub(m0, m0, v_ln_ps, preg_h64);

    RegTensor<float> v_exp_max_f32;
    if constexpr (isUpdate) {
        RegTensor<half> m_old;
        LoadAlign(m_old, maxUb); // [0..63] valid
        Max(m0, m0, m_old, preg_h64);
        // Exact FP32 exp(m_old - m_new) for all 64 queries via ExpSub<float, half> + Interleave
        RegTensor<float> e_even, e_odd, e_tmp;
        ExpSub<float, half, RegLayout::ZERO>(e_even, m_old, m0, preg_h64);
        ExpSub<float, half, RegLayout::ONE>(e_odd, m_old, m0, preg_h64);
        Interleave(v_exp_max_f32, e_tmp, e_even, e_odd);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_exp_max_f32, preg_f);
    }
    // Store new_global_max (64 halfs) and duplicate into [0..63] & [64..127] of scratchUb for 2-row broadcast
    StoreAlign<half, StoreDist::DIST_NORM_B16>(maxUb, m0, preg_h64);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb, m0, preg_h64);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + 64, m0, preg_h64);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<half> max_dup;
    LoadAlign(max_dup, scratchUb); // [m[0..63], m[0..63]]

    // Pass 2: 128-wide Sub + bare vexp(half) + Add(half) + 1-step Cast<hif8, half> + Or + Gather + contiguous Store
    RegTensor<half> s0, s1, s2, s3;
    Duplicate(s0, static_cast<half>(0.0f));
    Duplicate(s1, static_cast<half>(0.0f));
    Duplicate(s2, static_cast<half>(0.0f));
    Duplicate(s3, static_cast<half>(0.0f));

    RegTensor<uint8_t> idx_4row;
    LoadAlign(idx_4row, indexesUb);

    RegTensor<half> e0, e1, e2, e3;
    RegTensor<hifloat8_t> p0, p1, p2, p3, p_ord0, p_ord1;

    for (uint16_t it = 0; it < uint16_t(ubN / 8); ++it) {
        LoadAlign(x0, srcUb + it * 512);
        LoadAlign(x1, srcUb + it * 512 + 128);
        LoadAlign(x2, srcUb + it * 512 + 256);
        LoadAlign(x3, srcUb + it * 512 + 384);

        Sub(x0, x0, max_dup, preg_h);
        Sub(x1, x1, max_dup, preg_h);
        Sub(x2, x2, max_dup, preg_h);
        Sub(x3, x3, max_dup, preg_h);

        Exp<half, &expModeFastFtz>(e0, x0, preg_h);
        Exp<half, &expModeFastFtz>(e1, x1, preg_h);
        Exp<half, &expModeFastFtz>(e2, x2, preg_h);
        Exp<half, &expModeFastFtz>(e3, x3, preg_h);

        Add(s0, s0, e0, preg_h);
        Add(s1, s1, e1, preg_h);
        Add(s2, s2, e2, preg_h);
        Add(s3, s3, e3, preg_h);

        Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, e0, preg_h);
        Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, e1, preg_h);
        Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
        Gather(p_ord0, p0, idx_4row);
        StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(dstUb + it * 512, p_ord0, preg_b8);

        Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p2, e2, preg_h);
        Cast<hifloat8_t, half, castTraitF16ToHif8One>(p3, e3, preg_h);
        Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
        Gather(p_ord1, p2, idx_4row);
        StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(dstUb + it * 512 + 256, p_ord1, preg_b8);
    }

    // Reduce tile sum in half -> fold [0..63] + [64..127] -> cast once to float -> update global sumUb
    Add(s0, s0, s2, preg_h);
    Add(s1, s1, s3, preg_h);
    Add(s0, s0, s1, preg_h);

    StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb, s0, preg_h);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<half> s_hi;
    LoadAlign(s_hi, scratchUb + 64);
    Add(s0, s0, s_hi, preg_h64);

    RegTensor<float> sum_even, sum_odd, sum_cur_f32, sum_tmp;
    Cast<float, half, castTraitF16ToF32Zero>(sum_even, s0, preg_h64);
    Cast<float, half, castTraitF16ToF32One>(sum_odd, s0, preg_h64);
    Interleave(sum_cur_f32, sum_tmp, sum_even, sum_odd);

    if constexpr (isUpdate) {
        RegTensor<float> v_sum_old;
        LoadAlign(v_sum_old, sumUb);
        Mul(v_sum_old, v_exp_max_f32, v_sum_old, preg_f);
        Add(sum_cur_f32, v_sum_old, sum_cur_f32, preg_f);
    }
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_cur_f32, preg_f);
}

// =====================================================================================================
// Path 2: 128-wide FP16 Max + ExpSub<float, half> (exact FP32 exp/sum) -> FP8 E4M3 (fp8_e4m3fn_t)
//   srcUb: [256, 64] half (already multiplied by scale * deScaleQ * deScaleK in Cube Fixpipe QF322F16_PRE)
//   dstUb: [64 chunks, 256 bytes] fp8_e4m3fn_t (same 4-row contiguous chunk layout -> fast DataCopy to L1!)
//   indexesUb: 256 bytes idx_4row_fp8
// =====================================================================================================
template <bool isUpdate, uint16_t ubN = 256>
__simd_vf__ inline void ProcessVec1DnF16ToFp8VF(
    __ubuf__ fp8_e4m3fn_t *dstUb,
    __ubuf__ half *srcUb,
    __ubuf__ float *expMaxUb,
    __ubuf__ float *sumUb,
    __ubuf__ half *maxUb,
    __ubuf__ half *scratchUb,
    __ubuf__ uint8_t *indexesUb,
    const uint32_t originN,
    const float lnPScale)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t len64 = 64;
    MaskReg preg_h64 = UpdateMask<half>(len64);

    half minHalf = static_cast<half>(-30000.0f); // safely finite after subtracting any score max
    RegTensor<half> v_min_h;
    Duplicate(v_min_h, minHalf);

    for (uint16_t r = originN; r < ubN; ++r) {
        StoreAlign<half, StoreDist::DIST_NORM_B16>(srcUb + r * 64, v_min_h, preg_h64);
    }
    if (originN < ubN) {
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }

    // Pass 1: 128-wide half Max across 256 rows
    RegTensor<half> m0, m1, m2, m3;
    RegTensor<half> x0, x1, x2, x3;
    Duplicate(m0, minHalf);
    Duplicate(m1, minHalf);
    Duplicate(m2, minHalf);
    Duplicate(m3, minHalf);

    for (uint16_t it = 0; it < uint16_t(ubN / 8); ++it) {
        LoadAlign(x0, srcUb + it * 512);
        LoadAlign(x1, srcUb + it * 512 + 128);
        LoadAlign(x2, srcUb + it * 512 + 256);
        LoadAlign(x3, srcUb + it * 512 + 384);
        Max(m0, m0, x0, preg_h);
        Max(m1, m1, x1, preg_h);
        Max(m2, m2, x2, preg_h);
        Max(m3, m3, x3, preg_h);
    }
    Max(m0, m0, m2, preg_h);
    Max(m1, m1, m3, preg_h);
    Max(m0, m0, m1, preg_h);

    StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb, m0, preg_h);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<half> m_hi;
    LoadAlign(m_hi, scratchUb + 64);
    Max(m0, m0, m_hi, preg_h64);

    RegTensor<half> v_ln_ps;
    Duplicate(v_ln_ps, static_cast<half>(lnPScale));
    Sub(m0, m0, v_ln_ps, preg_h64);

    RegTensor<float> v_exp_max_f32;
    if constexpr (isUpdate) {
        RegTensor<half> m_old;
        LoadAlign(m_old, maxUb);
        Max(m0, m0, m_old, preg_h64);
        RegTensor<float> e_even, e_odd, e_tmp;
        ExpSub<float, half, RegLayout::ZERO>(e_even, m_old, m0, preg_h64);
        ExpSub<float, half, RegLayout::ONE>(e_odd, m_old, m0, preg_h64);
        Interleave(v_exp_max_f32, e_tmp, e_even, e_odd);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(expMaxUb, v_exp_max_f32, preg_f);
    }
    StoreAlign<half, StoreDist::DIST_NORM_B16>(maxUb, m0, preg_h64);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb, m0, preg_h64);
    StoreAlign<half, StoreDist::DIST_NORM_B16>(scratchUb + 64, m0, preg_h64);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    RegTensor<half> max_dup;
    LoadAlign(max_dup, scratchUb); // [m[0..63], m[0..63]]

    // Pass 2: 128-wide LoadAlign(half) + ExpSub<float, half> (0 Muls!) + FP32 sum + Cast<fp8, float> + Gather
    RegTensor<float> se0, so0, se1, so1;
    Duplicate(se0, 0.0f);
    Duplicate(so0, 0.0f);
    Duplicate(se1, 0.0f);
    Duplicate(so1, 0.0f);

    RegTensor<uint8_t> idx_4row;
    LoadAlign(idx_4row, indexesUb);

    RegTensor<float> f0e, f0o, f1e, f1o;
    RegTensor<fp8_e4m3fn_t> p0, p1, p2, p3, p_ord;

    for (uint16_t it = 0; it < uint16_t(ubN / 4); ++it) {
        LoadAlign(x0, srcUb + it * 256);       // rows 4*it,   4*it+1
        LoadAlign(x1, srcUb + it * 256 + 128); // rows 4*it+2, 4*it+3

        ExpSub<float, half, RegLayout::ZERO>(f0e, x0, max_dup, preg_h);
        ExpSub<float, half, RegLayout::ONE>(f0o, x0, max_dup, preg_h);
        ExpSub<float, half, RegLayout::ZERO>(f1e, x1, max_dup, preg_h);
        ExpSub<float, half, RegLayout::ONE>(f1o, x1, max_dup, preg_h);

        Add(se0, se0, f0e, preg_f);
        Add(so0, so0, f0o, preg_f);
        Add(se1, se1, f1e, preg_f);
        Add(so1, so1, f1o, preg_f);

        Cast<fp8_e4m3fn_t, float, castTraitRintZero>(p0, f0e, preg_f);
        Cast<fp8_e4m3fn_t, float, castTraitRintOne>(p1, f0o, preg_f);
        Cast<fp8_e4m3fn_t, float, castTraitRintTwo>(p2, f1e, preg_f);
        Cast<fp8_e4m3fn_t, float, castTraitRintThree>(p3, f1o, preg_f);

        Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
        Or((RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p2, (RegTensor<uint8_t> &)p3, preg_b8);
        Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p2, preg_b8);
        Gather(p_ord, p0, idx_4row);
        StoreAlign<fp8_e4m3fn_t, StoreDist::DIST_NORM_B8>(dstUb + it * 256, p_ord, preg_b8);
    }

    // Reduce se0+se1 (even q of row_even in [0..31], row_odd in [32..63]) and so0+so1
    Add(se0, se0, se1, preg_f);
    Add(so0, so0, so1, preg_f);

    __ubuf__ float *scratchF = reinterpret_cast<__ubuf__ float *>(scratchUb);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(scratchF, se0, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(scratchF + 64, so0, preg_f);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<float> se_hi, so_hi, sum_cur, sum_tmp;
    LoadAlign(se_hi, scratchF + 32); // [32..63] of se0 in [0..31]
    LoadAlign(so_hi, scratchF + 96); // [32..63] of so0 in [0..31]
    Add(se0, se0, se_hi, preg_f);    // [0..31] = total even-q sum
    Add(so0, so0, so_hi, preg_f);    // [0..31] = total odd-q sum
    Interleave(sum_cur, sum_tmp, se0, so0); // exact 64 floats [q=0..63]

    if constexpr (isUpdate) {
        RegTensor<float> v_sum_old;
        LoadAlign(v_sum_old, sumUb);
        Mul(v_sum_old, v_exp_max_f32, v_sum_old, preg_f);
        Add(sum_cur, v_sum_old, sum_cur, preg_f);
    }
    StoreAlign<float, StoreDist::DIST_NORM_B32>(sumUb, sum_cur, preg_f);
}

template <typename T2, bool isUpdate, uint16_t ubN = 256>
__aicore__ inline void ProcessVec1VfDnF16(
    const LocalTensor<T2> &dstTensor,
    const LocalTensor<float> &expSumTensor,
    const LocalTensor<half> &maxTensor,
    const LocalTensor<half> &srcTensor,
    const LocalTensor<float> &expMaxTensor,
    const LocalTensor<uint8_t> &scratchBuf,
    const LocalTensor<uint8_t> &indexesTensor,
    const uint32_t originN,
    const float lnPScale)
{
    __ubuf__ T2 *dstUb = (__ubuf__ T2 *)dstTensor.GetPhyAddr();
    __ubuf__ half *srcUb = (__ubuf__ half *)srcTensor.GetPhyAddr();
    __ubuf__ float *expMaxUb = (__ubuf__ float *)expMaxTensor.GetPhyAddr();
    __ubuf__ float *sumUb = (__ubuf__ float *)expSumTensor.GetPhyAddr();
    __ubuf__ half *maxUb = (__ubuf__ half *)maxTensor.GetPhyAddr();
    __ubuf__ half *scratchUb = (__ubuf__ half *)scratchBuf.GetPhyAddr();
    __ubuf__ uint8_t *indexesUb = (__ubuf__ uint8_t *)indexesTensor.GetPhyAddr();

    if constexpr (IsSameType<T2, hifloat8_t>::value) {
        ProcessVec1DnF16ToHif8VF<isUpdate, ubN>(
            dstUb, srcUb, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, originN, lnPScale);
    } else {
        ProcessVec1DnF16ToFp8VF<isUpdate, ubN>(
            dstUb, srcUb, expMaxUb, sumUb, maxUb, scratchUb, indexesUb, originN, lnPScale);
    }
}

} // namespace FaVectorApi

#endif // VF_SOFTMAX_DN_F16_H_
