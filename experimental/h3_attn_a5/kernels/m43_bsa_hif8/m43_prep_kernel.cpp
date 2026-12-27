// SPDX-License-Identifier: Apache-2.0
// Step 1 (M4.3 v2): Ultra-Fast Pure-Vector 64-AIV QKV Mean + Block-Scale + Direct HiFloat8 + V Perm32
// Uses Cube MatMulV3 for H_128 (10x faster than AIV Gather FWHT!) + linearity (K - k_mean)@H128 = K@H128 - k_mean@H128.
// Target: Ascend 950 DT (Ascend950DT_9582 / dav-3510), D=128, BNSD BF16 -> HiFloat8

#ifndef ASC_DEVKIT_MAJOR
#define ASC_DEVKIT_MAJOR 9
#endif

#include "kernel_operator.h"

#ifdef __CCE_AICORE__
namespace M43Prep {
using namespace AscendC;
using namespace AscendC::MicroAPI;

static constexpr CastTrait castTraitF16ToHif8Zero = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND
};
static constexpr CastTrait castTraitF16ToHif8One = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND
};

// Pure-vector row mean subtraction + amax across [nRows, 128] FP32 in UB (NO Gather, NO scalar loop!)
template <bool doSubMean>
__simd_vf__ inline void SubMeanAndAmaxVecVF(
    __ubuf__ float *bufUb,
    __ubuf__ float *meanUb,
    __ubuf__ float *amaxOutUb,
    const uint32_t nRows)
{
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> m_lo, m_hi;
    if constexpr (doSubMean) {
        LoadAlign(m_lo, meanUb);
        LoadAlign(m_hi, meanUb + 64);
    }
    RegTensor<float> v_amax, lo, hi, a_lo, a_hi;
    LoadAlign(v_amax, amaxOutUb);
    for (uint32_t r = 0; r < nRows; ++r) {
        __ubuf__ float *rowPtr = bufUb + r * 128;
        LoadAlign(lo, rowPtr);
        LoadAlign(hi, rowPtr + 64);
        if constexpr (doSubMean) {
            Sub(lo, lo, m_lo, preg_f);
            Sub(hi, hi, m_hi, preg_f);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(rowPtr, lo, preg_f);
            StoreAlign<float, StoreDist::DIST_NORM_B32>(rowPtr + 64, hi, preg_f);
        }
        Abs(a_lo, lo, preg_f);
        Abs(a_hi, hi, preg_f);
        Max(v_amax, v_amax, a_lo, preg_f);
        Max(v_amax, v_amax, a_hi, preg_f);
    }
    StoreAlign<float, StoreDist::DIST_NORM_B32>(amaxOutUb, v_amax, preg_f);
}

// Read-only sub-mean + amax (Pass 1 for V, no store back to UB!)
__simd_vf__ inline void VPass1AmaxVF(
    __ubuf__ float *bufUb,
    __ubuf__ float *meanUb,
    __ubuf__ float *amaxOutUb,
    const uint32_t nRows)
{
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> m_lo, m_hi, v_amax, lo, hi, a_lo, a_hi;
    LoadAlign(m_lo, meanUb);
    LoadAlign(m_hi, meanUb + 64);
    LoadAlign(v_amax, amaxOutUb);
    for (uint32_t r = 0; r < nRows; ++r) {
        __ubuf__ float *rowPtr = bufUb + r * 128;
        LoadAlign(lo, rowPtr);
        LoadAlign(hi, rowPtr + 64);
        Sub(lo, lo, m_lo, preg_f);
        Sub(hi, hi, m_hi, preg_f);
        Abs(a_lo, lo, preg_f);
        Abs(a_hi, hi, preg_f);
        Max(v_amax, v_amax, a_lo, preg_f);
        Max(v_amax, v_amax, a_hi, preg_f);
    }
    StoreAlign<float, StoreDist::DIST_NORM_B32>(amaxOutUb, v_amax, preg_f);
}

// Pass 2 for V: sub mean + scale in-place
__simd_vf__ inline void SubMeanAndScaleVF(
    __ubuf__ float *bufUb,
    __ubuf__ float *meanUb,
    const float invScale,
    const uint32_t nRows)
{
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> m_lo, m_hi, v_inv, lo, hi;
    LoadAlign(m_lo, meanUb);
    LoadAlign(m_hi, meanUb + 64);
    Duplicate(v_inv, invScale);
    for (uint32_t r = 0; r < nRows; ++r) {
        __ubuf__ float *rowPtr = bufUb + r * 128;
        LoadAlign(lo, rowPtr);
        LoadAlign(hi, rowPtr + 64);
        Sub(lo, lo, m_lo, preg_f);
        Sub(hi, hi, m_hi, preg_f);
        Mul(lo, lo, v_inv, preg_f);
        Mul(hi, hi, v_inv, preg_f);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(rowPtr, lo, preg_f);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(rowPtr + 64, hi, preg_f);
    }
}

// Fast 64-float vector max reduction to scalar in amaxUb[0] (replaces 64-iter scalar loop!)
__simd_vf__ inline void ReduceMax64To8VF(__ubuf__ float *amaxUb)
{
    MaskReg preg_f = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> v;
    LoadAlign(v, amaxUb);
    ReduceDataBlock<ReduceType::MAX>(v, v, preg_f);
    StoreAlign<float, StoreDist::DIST_NORM_B32>(amaxUb, v, preg_f);
}

__aicore__ inline float FinishAmax(LocalTensor<float> &amaxUb, __ubuf__ float *amaxUbPtr)
{
    ReduceMax64To8VF(amaxUbPtr);
    PipeBarrier<PIPE_ALL>();
    float amax = 1e-12f;
    for (uint32_t i = 0; i < 8; ++i) {
        float val = amaxUb.GetValue(i);
        if (val > amax) amax = val;
    }
    return amax;
}

// Convert [nRows, 128] FP16 -> contiguous [nRows, 128] hifloat8_t (2 rows per 256B Gather!)
__simd_vf__ inline void CastF16ToHif8ContigVF(
    __ubuf__ hifloat8_t *dstUb,
    __ubuf__ half *srcUb,
    __ubuf__ uint8_t *deintIdxUb,
    const uint32_t nRows)
{
    MaskReg preg_h = CreateMask<half, MaskPattern::ALL>();
    MaskReg preg_b8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<uint8_t> idx_deint;
    LoadAlign(idx_deint, deintIdxUb);
    RegTensor<half> h0, h1;
    RegTensor<hifloat8_t> p0, p1, p_out;
    const uint32_t nPairs = (nRows + 1) >> 1;
    if (unlikely((nRows & 1U) != 0U)) {
        RegTensor<half> z_h;
        Duplicate(z_h, static_cast<half>(0.0f));
        StoreAlign<half, StoreDist::DIST_NORM_B16>(srcUb + nRows * 128, z_h, preg_h);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    for (uint32_t p = 0; p < nPairs; ++p) {
        LoadAlign(h0, srcUb + (2 * p) * 128);
        LoadAlign(h1, srcUb + (2 * p + 1) * 128);
        Cast<hifloat8_t, half, castTraitF16ToHif8Zero>(p0, h0, preg_h);
        Cast<hifloat8_t, half, castTraitF16ToHif8One>(p1, h1, preg_h);
        Or((RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p0, (RegTensor<uint8_t> &)p1, preg_b8);
        Gather(p_out, p0, idx_deint);
        StoreAlign<hifloat8_t, StoreDist::DIST_NORM_B8>(dstUb + p * 256, p_out, preg_b8);
    }
}

// Permute 32 rows of [32, 128] hifloat8_t in UB: [0,16, 1,17, ..., 15,31]
__simd_vf__ inline void Perm32RowsHif8VF(
    __ubuf__ hifloat8_t *dstUb,
    __ubuf__ hifloat8_t *srcUb,
    const uint32_t nGroups32)
{
    uint32_t len128 = 128;
    MaskReg preg128 = UpdateMask<uint8_t>(len128);
    RegTensor<uint8_t> r_a, r_b;
    for (uint32_t g = 0; g < nGroups32; ++g) {
        __ubuf__ uint8_t *s = reinterpret_cast<__ubuf__ uint8_t *>(srcUb + g * 32 * 128);
        __ubuf__ uint8_t *d = reinterpret_cast<__ubuf__ uint8_t *>(dstUb + g * 32 * 128);
        for (uint32_t k = 0; k < 16; ++k) {
            LoadAlign(r_a, s + k * 128);
            LoadAlign(r_b, s + (k + 16) * 128);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(d + (2 * k) * 128, r_a, preg128);
            StoreAlign<uint8_t, StoreDist::DIST_NORM_B8>(d + (2 * k + 1) * 128, r_b, preg128);
        }
    }
}

} // namespace M43Prep
#endif // __CCE_AICORE__

// Kernel 1: Multi-shard deterministic FP32 mean over S for K_rot and V (64 AIV)
extern "C" __global__ __aicore__ void h3_m43_kv_mean_kernel(
    GM_ADDR kGmAddr, GM_ADDR vGmAddr, GM_ADDR partialsGmAddr,
    uint32_t bhCount, uint32_t sk, uint32_t sShards)
{
#ifdef __CCE_AICORE__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    TPipe pipe;
    TBuf<TPosition::VECCALC> bf16Buf, f32Buf, accBuf;
    pipe.InitBuffer(bf16Buf, 64 * 128 * sizeof(bfloat16_t));
    pipe.InitBuffer(f32Buf,  64 * 128 * sizeof(float));
    pipe.InitBuffer(accBuf,  128 * sizeof(float));

    LocalTensor<bfloat16_t> bf16Ub = bf16Buf.Get<bfloat16_t>();
    LocalTensor<float> f32Ub = f32Buf.Get<float>();
    LocalTensor<float> accUb = accBuf.Get<float>();

    GlobalTensor<bfloat16_t> kGm, vGm;
    GlobalTensor<float> partialsGm;
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kGmAddr));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(vGmAddr));
    partialsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partialsGmAddr));

    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t totalTasks = 2 * bhCount * sShards;
    const uint32_t rowsPerShard = (sk + sShards - 1) / sShards;
    const float invSk = 1.0f / static_cast<float>(sk);

    for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
        const uint32_t isV = task / (bhCount * sShards);
        const uint32_t rem = task - isV * (bhCount * sShards);
        const uint32_t bh = rem / sShards;
        const uint32_t sh = rem - bh * sShards;
        const uint32_t s0 = sh * rowsPerShard;
        const uint32_t s1 = (s0 + rowsPerShard < sk) ? (s0 + rowsPerShard) : sk;

        Duplicate(accUb, 0.0f, 128);
        PipeBarrier<PIPE_V>();

        if (s0 < s1) {
            const GlobalTensor<bfloat16_t> &srcGm = (isV == 0) ? kGm : vGm;
            const uint64_t bhBase = static_cast<uint64_t>(bh) * sk * 128ULL;
            for (uint32_t s = s0; s < s1; s += 64) {
                const uint32_t n = (s + 64 <= s1) ? 64 : (s1 - s);
                DataCopy(bf16Ub, srcGm[bhBase + static_cast<uint64_t>(s) * 128ULL], n * 128);
                PipeBarrier<PIPE_ALL>();
                Cast(f32Ub, bf16Ub, RoundMode::CAST_NONE, n * 128);
                PipeBarrier<PIPE_V>();
                if (likely(n == 64)) {
                    Add(f32Ub, f32Ub, f32Ub[32 * 128], 32 * 128); PipeBarrier<PIPE_V>();
                    Add(f32Ub, f32Ub, f32Ub[16 * 128], 16 * 128); PipeBarrier<PIPE_V>();
                    Add(f32Ub, f32Ub, f32Ub[8  * 128], 8  * 128); PipeBarrier<PIPE_V>();
                    Add(f32Ub, f32Ub, f32Ub[4  * 128], 4  * 128); PipeBarrier<PIPE_V>();
                    Add(f32Ub, f32Ub, f32Ub[2  * 128], 2  * 128); PipeBarrier<PIPE_V>();
                    Add(f32Ub, f32Ub, f32Ub[1  * 128], 1  * 128); PipeBarrier<PIPE_V>();
                    Add(accUb, accUb, f32Ub, 128);
                } else {
                    for (uint32_t r = 0; r < n; ++r) {
                        Add(accUb, accUb, f32Ub[r * 128], 128);
                        PipeBarrier<PIPE_V>();
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            Muls(accUb, accUb, invSk, 128);
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(partialsGm[static_cast<uint64_t>(task) * 128ULL], accUb, 128);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

// Kernel 2: Sum shard partials into final k_mean[BH, 128] & v_mean[BH, 128] FP32
extern "C" __global__ __aicore__ void h3_m43_reduce_mean_kernel(
    GM_ADDR partialsGmAddr, GM_ADDR kMeanGmAddr, GM_ADDR vMeanGmAddr,
    uint32_t bhCount, uint32_t sShards)
{
#ifdef __CCE_AICORE__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, accBuf;
    pipe.InitBuffer(inBuf,  32 * 128 * sizeof(float));
    pipe.InitBuffer(accBuf, 128 * sizeof(float));

    LocalTensor<float> inUb = inBuf.Get<float>();
    LocalTensor<float> accUb = accBuf.Get<float>();

    GlobalTensor<float> partialsGm, kMeanGm, vMeanGm;
    partialsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(partialsGmAddr));
    kMeanGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kMeanGmAddr));
    vMeanGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vMeanGmAddr));

    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    const uint32_t totalHeads = 2 * bhCount;

    for (uint32_t idx = coreIdx; idx < totalHeads; idx += coreNum) {
        const uint32_t isV = idx / bhCount;
        const uint32_t bh = idx - isV * bhCount;
        DataCopy(inUb, partialsGm[static_cast<uint64_t>(idx) * sShards * 128ULL], sShards * 128);
        PipeBarrier<PIPE_ALL>();
        Duplicate(accUb, 0.0f, 128);
        PipeBarrier<PIPE_V>();
        for (uint32_t sh = 0; sh < sShards; ++sh) {
            Add(accUb, accUb, inUb[sh * 128], 128);
            PipeBarrier<PIPE_V>();
        }
        PipeBarrier<PIPE_ALL>();
        if (isV == 0) {
            DataCopy(kMeanGm[static_cast<uint64_t>(bh) * 128ULL], accUb, 128);
        } else {
            DataCopy(vMeanGm[static_cast<uint64_t>(bh) * 128ULL], accUb, 128);
        }
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

// Kernel 3: Pure-Vector 64-AIV QKV Smooth + Block-Scale + Direct HiFloat8 + V Perm32 (ZERO FWHT Gather!)
// Takes q_rot (= Q @ H128), k_rot (= K @ H128), v (raw), k_mean_rot (= mean(k_rot)), v_mean (= mean(v))!
extern "C" __global__ __aicore__ void h3_m43_qkv_fwht_quant_kernel(
    GM_ADDR qGmAddr, GM_ADDR kGmAddr, GM_ADDR vGmAddr,
    GM_ADDR kMeanGmAddr, GM_ADDR vMeanGmAddr,
    GM_ADDR qOutGmAddr, GM_ADDR kOutGmAddr, GM_ADDR vOutGmAddr,
    GM_ADDR dqGmAddr, GM_ADDR dkGmAddr, GM_ADDR dvGmAddr,
    uint32_t bhCount, uint32_t sq, uint32_t sk,
    uint32_t nbQ, uint32_t nbK, uint32_t nbV, uint32_t enablePerm32)
{
#ifdef __CCE_AICORE__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    TPipe pipe;
    TBuf<TPosition::VECCALC> f32Buf, f16Buf, hif8Buf, hif8PermBuf, auxBuf;
    pipe.InitBuffer(f32Buf,      256 * 128 * sizeof(float));      // 128 KB
    pipe.InitBuffer(f16Buf,      128 * 128 * sizeof(half));       // 32 KB
    pipe.InitBuffer(hif8Buf,     128 * 128 * sizeof(hifloat8_t)); // 16 KB
    pipe.InitBuffer(hif8PermBuf, 128 * 128 * sizeof(hifloat8_t)); // 16 KB
    pipe.InitBuffer(auxBuf,      2048);                           // 2 KB (deintIdx + mean + amax + scalar)

    LocalTensor<float> f32Ub = f32Buf.Get<float>();
    LocalTensor<bfloat16_t> bf16Ub = f16Buf.Get<bfloat16_t>();
    LocalTensor<half> f16Ub = f16Buf.Get<half>();
    LocalTensor<hifloat8_t> hif8Ub = hif8Buf.Get<hifloat8_t>();
    LocalTensor<hifloat8_t> hif8PermUb = hif8PermBuf.Get<hifloat8_t>();
    LocalTensor<uint8_t> auxB8 = auxBuf.Get<uint8_t>();

    __ubuf__ uint8_t *deintIdxUb = reinterpret_cast<__ubuf__ uint8_t *>(auxB8.GetPhyAddr());
    __ubuf__ float   *meanUbPtr  = reinterpret_cast<__ubuf__ float *>(auxB8.GetPhyAddr() + 256);
    __ubuf__ float   *amaxUbPtr  = reinterpret_cast<__ubuf__ float *>(auxB8.GetPhyAddr() + 768);

    LocalTensor<float> meanUb = auxBuf.GetWithOffset<float>(128, 256);
    LocalTensor<float> amaxUb = auxBuf.GetWithOffset<float>(64, 768);
    LocalTensor<float> scalarOutUb = auxBuf.GetWithOffset<float>(8, 1024);

    for (uint32_t k = 0; k < 128; ++k) {
        deintIdxUb[k] = static_cast<uint8_t>(2 * k);
        deintIdxUb[128 + k] = static_cast<uint8_t>(2 * k + 1);
    }
    PipeBarrier<PIPE_ALL>();

    GlobalTensor<bfloat16_t> qGm, kGm, vGm;
    GlobalTensor<float> kMeanGm, vMeanGm, dqGm, dkGm, dvGm;
    GlobalTensor<hifloat8_t> qOutGm, kOutGm, vOutGm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(qGmAddr));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(kGmAddr));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(vGmAddr));
    kMeanGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(kMeanGmAddr));
    vMeanGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(vMeanGmAddr));
    qOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ hifloat8_t *>(qOutGmAddr));
    kOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ hifloat8_t *>(kOutGmAddr));
    vOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ hifloat8_t *>(vOutGmAddr));
    dqGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dqGmAddr));
    dkGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dkGmAddr));
    dvGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dvGmAddr));

    const uint32_t qTasks = bhCount * nbQ;
    const uint32_t kTasks = bhCount * nbK;
    const uint32_t vTasks = bhCount * nbV;
    const uint32_t totalTasks = qTasks + kTasks + vTasks;
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    constexpr float QMAX = 16.0f;

    for (uint32_t task = coreIdx; task < totalTasks; task += coreNum) {
        Duplicate(amaxUb, 1e-12f, 64);
        PipeBarrier<PIPE_V>();

        if (task < qTasks) {
            // ================= Q_rot BLOCK (BLK = 128, single GM read!) =================
            const uint32_t bh = task / nbQ;
            const uint32_t blk = task - bh * nbQ;
            const uint32_t s0 = blk * 128;
            const uint32_t nRows = (s0 + 128 <= sq) ? 128 : (sq - s0);
            const uint64_t off = (static_cast<uint64_t>(bh) * sq + s0) * 128ULL;

            DataCopy(bf16Ub, qGm[off], nRows * 128);
            PipeBarrier<PIPE_ALL>();
            Cast(f32Ub, bf16Ub, RoundMode::CAST_NONE, nRows * 128);
            PipeBarrier<PIPE_V>();
            M43Prep::SubMeanAndAmaxVecVF<false>(
                reinterpret_cast<__ubuf__ float *>(f32Ub.GetPhyAddr()),
                meanUbPtr, amaxUbPtr, nRows);
            PipeBarrier<PIPE_V>();

            const float amax = M43Prep::FinishAmax(amaxUb, amaxUbPtr);
            const float invScale = QMAX / amax;
            const float deq = amax / QMAX;
            // Write deq to isolated 32-byte-aligned slot [task * 8] (ZERO cross-core RMW race!)
            scalarOutUb.SetValue(0, deq);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dqGm[static_cast<uint64_t>(task) * 8ULL], scalarOutUb, 8);

            Muls(f32Ub, f32Ub, invScale, nRows * 128);
            PipeBarrier<PIPE_V>();
            Cast(f16Ub, f32Ub, RoundMode::CAST_ROUND, nRows * 128);
            PipeBarrier<PIPE_V>();
            M43Prep::CastF16ToHif8ContigVF(
                reinterpret_cast<__ubuf__ hifloat8_t *>(hif8Ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ half *>(f16Ub.GetPhyAddr()),
                deintIdxUb, nRows);
            PipeBarrier<PIPE_ALL>();
            DataCopy(qOutGm[off], hif8Ub, nRows * 128);
            PipeBarrier<PIPE_ALL>();

        } else if (task < qTasks + kTasks) {
            // ================= K_rot BLOCK (BLK = 256, sub k_mean_rot, single GM read!) =================
            const uint32_t kt = task - qTasks;
            const uint32_t bh = kt / nbK;
            const uint32_t blk = kt - bh * nbK;
            const uint32_t s0 = blk * 256;
            const uint32_t nRows = (s0 + 256 <= sk) ? 256 : (sk - s0);
            const uint32_t n0 = (nRows > 128) ? 128 : nRows;
            const uint32_t n1 = (nRows > 128) ? (nRows - 128) : 0;
            const uint64_t baseOff = (static_cast<uint64_t>(bh) * sk + s0) * 128ULL;

            DataCopy(meanUb, kMeanGm[static_cast<uint64_t>(bh) * 128ULL], 128);
            DataCopy(bf16Ub, kGm[baseOff], n0 * 128);
            PipeBarrier<PIPE_ALL>();
            Cast(f32Ub, bf16Ub, RoundMode::CAST_NONE, n0 * 128);
            PipeBarrier<PIPE_V>();
            M43Prep::SubMeanAndAmaxVecVF<true>(
                reinterpret_cast<__ubuf__ float *>(f32Ub.GetPhyAddr()),
                meanUbPtr, amaxUbPtr, n0);

            if (n1 > 0) {
                PipeBarrier<PIPE_ALL>();
                DataCopy(bf16Ub, kGm[baseOff + 128ULL * 128ULL], n1 * 128);
                PipeBarrier<PIPE_ALL>();
                Cast(f32Ub[128 * 128], bf16Ub, RoundMode::CAST_NONE, n1 * 128);
                PipeBarrier<PIPE_V>();
                M43Prep::SubMeanAndAmaxVecVF<true>(
                    reinterpret_cast<__ubuf__ float *>(f32Ub[128 * 128].GetPhyAddr()),
                    meanUbPtr, amaxUbPtr, n1);
            }
            PipeBarrier<PIPE_V>();

            const float amax = M43Prep::FinishAmax(amaxUb, amaxUbPtr);
            const float invScale = QMAX / amax;
            const float deq = amax / QMAX;
            scalarOutUb.SetValue(0, deq);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dkGm[static_cast<uint64_t>(kt) * 8ULL], scalarOutUb, 8);

            Muls(f32Ub, f32Ub, invScale, n0 * 128);
            PipeBarrier<PIPE_V>();
            Cast(f16Ub, f32Ub, RoundMode::CAST_ROUND, n0 * 128);
            PipeBarrier<PIPE_V>();
            M43Prep::CastF16ToHif8ContigVF(
                reinterpret_cast<__ubuf__ hifloat8_t *>(hif8Ub.GetPhyAddr()),
                reinterpret_cast<__ubuf__ half *>(f16Ub.GetPhyAddr()),
                deintIdxUb, n0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(kOutGm[baseOff], hif8Ub, n0 * 128);

            if (n1 > 0) {
                PipeBarrier<PIPE_ALL>();
                Muls(f32Ub[128 * 128], f32Ub[128 * 128], invScale, n1 * 128);
                PipeBarrier<PIPE_V>();
                Cast(f16Ub, f32Ub[128 * 128], RoundMode::CAST_ROUND, n1 * 128);
                PipeBarrier<PIPE_V>();
                M43Prep::CastF16ToHif8ContigVF(
                    reinterpret_cast<__ubuf__ hifloat8_t *>(hif8Ub.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half *>(f16Ub.GetPhyAddr()),
                    deintIdxUb, n1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(kOutGm[baseOff + 128ULL * 128ULL], hif8Ub, n1 * 128);
            }
            PipeBarrier<PIPE_ALL>();

        } else {
            // ================= V BLOCK (BLK = 512, sub v_mean + Zero-VSELR Perm32) =================
            const uint32_t vt = task - qTasks - kTasks;
            const uint32_t bh = vt / nbV;
            const uint32_t blk = vt - bh * nbV;
            const uint32_t s0 = blk * 512;
            const uint32_t nRows = (s0 + 512 <= sk) ? 512 : (sk - s0);
            const uint64_t baseOff = (static_cast<uint64_t>(bh) * sk + s0) * 128ULL;

            DataCopy(meanUb, vMeanGm[static_cast<uint64_t>(bh) * 128ULL], 128);
            PipeBarrier<PIPE_ALL>();

            for (uint32_t r0 = 0; r0 < nRows; r0 += 128) {
                const uint32_t nc = (r0 + 128 <= nRows) ? 128 : (nRows - r0);
                DataCopy(bf16Ub, vGm[baseOff + static_cast<uint64_t>(r0) * 128ULL], nc * 128);
                PipeBarrier<PIPE_ALL>();
                Cast(f32Ub, bf16Ub, RoundMode::CAST_NONE, nc * 128);
                PipeBarrier<PIPE_V>();
                M43Prep::VPass1AmaxVF(
                    reinterpret_cast<__ubuf__ float *>(f32Ub.GetPhyAddr()),
                    meanUbPtr, amaxUbPtr, nc);
                PipeBarrier<PIPE_ALL>();
            }
            const float amax = M43Prep::FinishAmax(amaxUb, amaxUbPtr);
            const float invScale = QMAX / amax;
            const float deq = amax / QMAX;
            scalarOutUb.SetValue(0, deq);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dvGm[static_cast<uint64_t>(vt) * 8ULL], scalarOutUb, 8);

            for (uint32_t r0 = 0; r0 < nRows; r0 += 128) {
                const uint32_t nc = (r0 + 128 <= nRows) ? 128 : (nRows - r0);
                const uint64_t chunkOff = baseOff + static_cast<uint64_t>(r0) * 128ULL;
                DataCopy(bf16Ub, vGm[chunkOff], nc * 128);
                PipeBarrier<PIPE_ALL>();
                Cast(f32Ub, bf16Ub, RoundMode::CAST_NONE, nc * 128);
                PipeBarrier<PIPE_V>();
                M43Prep::SubMeanAndScaleVF(
                    reinterpret_cast<__ubuf__ float *>(f32Ub.GetPhyAddr()),
                    meanUbPtr, invScale, nc);
                PipeBarrier<PIPE_V>();
                Cast(f16Ub, f32Ub, RoundMode::CAST_ROUND, nc * 128);
                PipeBarrier<PIPE_V>();
                M43Prep::CastF16ToHif8ContigVF(
                    reinterpret_cast<__ubuf__ hifloat8_t *>(hif8Ub.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half *>(f16Ub.GetPhyAddr()),
                    deintIdxUb, nc);
                PipeBarrier<PIPE_ALL>();

                const uint32_t nFull32 = (enablePerm32 != 0) ? (nc >> 5) : 0;
                const uint32_t permRows = nFull32 * 32;
                if (permRows > 0) {
                    M43Prep::Perm32RowsHif8VF(
                        reinterpret_cast<__ubuf__ hifloat8_t *>(hif8PermUb.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ hifloat8_t *>(hif8Ub.GetPhyAddr()),
                        nFull32);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(vOutGm[chunkOff], hif8PermUb, permRows * 128);
                }
                if (nc > permRows) {
                    DataCopy(vOutGm[chunkOff + static_cast<uint64_t>(permRows) * 128ULL],
                             hif8Ub[permRows * 128], (nc - permRows) * 128);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
#endif
}

// Kernel 4: Pack stride-8 32B-isolated deq slots -> contiguous [nQ], [nK], [nV] FP32 (< 1 us in L2!)
extern "C" __global__ __aicore__ void h3_m43_pack_deq_kernel(
    GM_ADDR dqPadAddr, GM_ADDR dkPadAddr, GM_ADDR dvPadAddr,
    GM_ADDR dqOutAddr, GM_ADDR dkOutAddr, GM_ADDR dvOutAddr,
    uint32_t nQ, uint32_t nK, uint32_t nV)
{
#ifdef __CCE_AICORE__
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    const uint32_t bid = GetBlockIdx();
    if (bid >= 3) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, outBuf;
    pipe.InitBuffer(inBuf,  256 * 8 * sizeof(float)); // 8 KB (256 slots * 32B)
    pipe.InitBuffer(outBuf, 256 * sizeof(float));     // 1 KB
    LocalTensor<float> inUb = inBuf.Get<float>();
    LocalTensor<float> outUb = outBuf.Get<float>();

    GlobalTensor<float> srcGm, dstGm;
    uint32_t total = 0;
    if (bid == 0) {
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dqPadAddr));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dqOutAddr));
        total = nQ;
    } else if (bid == 1) {
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dkPadAddr));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dkOutAddr));
        total = nK;
    } else {
        srcGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dvPadAddr));
        dstGm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dvOutAddr));
        total = nV;
    }
    for (uint32_t off = 0; off < total; off += 256) {
        const uint32_t cnt = (off + 256 <= total) ? 256 : (total - off);
        DataCopy(inUb, srcGm[static_cast<uint64_t>(off) * 8ULL], cnt * 8);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < cnt; ++i) {
            outUb.SetValue(i, inUb.GetValue(i * 8));
        }
        PipeBarrier<PIPE_ALL>();
        const uint16_t bytes = static_cast<uint16_t>(cnt * sizeof(float));
        DataCopyPad(dstGm[off], outUb, {1, bytes, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

#ifndef __CCE_KT_TEST__
void h3_m43_pack_deq_do(uint32_t blockDim, void *stream,
    uint8_t *dqPad, uint8_t *dkPad, uint8_t *dvPad,
    uint8_t *dqOut, uint8_t *dkOut, uint8_t *dvOut,
    uint32_t nQ, uint32_t nK, uint32_t nV)
{
    h3_m43_pack_deq_kernel<<<blockDim, nullptr, stream>>>(
        dqPad, dkPad, dvPad, dqOut, dkOut, dvOut, nQ, nK, nV);
}

void h3_m43_kv_mean_do(uint32_t blockDim, void *stream,
    uint8_t *kGm, uint8_t *vGm, uint8_t *partialsGm,
    uint32_t bhCount, uint32_t sk, uint32_t sShards)
{
    h3_m43_kv_mean_kernel<<<blockDim, nullptr, stream>>>(
        kGm, vGm, partialsGm, bhCount, sk, sShards);
}

void h3_m43_reduce_mean_do(uint32_t blockDim, void *stream,
    uint8_t *partialsGm, uint8_t *kMeanGm, uint8_t *vMeanGm,
    uint32_t bhCount, uint32_t sShards)
{
    h3_m43_reduce_mean_kernel<<<blockDim, nullptr, stream>>>(
        partialsGm, kMeanGm, vMeanGm, bhCount, sShards);
}

void h3_m43_qkv_fwht_quant_do(uint32_t blockDim, void *stream,
    uint8_t *qGm, uint8_t *kGm, uint8_t *vGm,
    uint8_t *kMeanGm, uint8_t *vMeanGm,
    uint8_t *qOutGm, uint8_t *kOutGm, uint8_t *vOutGm,
    uint8_t *dqGm, uint8_t *dkGm, uint8_t *dvGm,
    uint32_t bhCount, uint32_t sq, uint32_t sk,
    uint32_t nbQ, uint32_t nbK, uint32_t nbV, uint32_t enablePerm32)
{
    h3_m43_qkv_fwht_quant_kernel<<<blockDim, nullptr, stream>>>(
        qGm, kGm, vGm, kMeanGm, vMeanGm,
        qOutGm, kOutGm, vOutGm, dqGm, dkGm, dvGm,
        bhCount, sq, sk, nbQ, nbK, nbV, enablePerm32);
}
#endif
