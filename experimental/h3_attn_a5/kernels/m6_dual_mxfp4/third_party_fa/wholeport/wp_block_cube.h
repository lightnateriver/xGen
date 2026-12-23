/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_noquant_block_cube.h
 * \brief
 */
#ifndef WP_BLOCK_CUBE_H_
#define WP_BLOCK_CUBE_H_
#include "wp_util_regbase.h"
#include "wp_offset_calculator.h"
#include "../regbase_matmul.h"
#include "wp_fixpipe_out.h"
#include "wp_copyin_l1.h"
#include "wp_mc_copy_gm_to_l1.h"

#include "wp_infer_comm.h"
#include "wp_common_regbase.h"
#include "kernel_operator_list_tensor_intf.h"
using namespace AscendC;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;
using namespace fa_base_matmul;

namespace NoQuantCube {

template <LayOutTypeEnum LAYOUT>
__aicore__ inline constexpr GmFormat GetQueryGmFormat() {
    if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BSH) {
        return GmFormat::BSNGD;
    } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_SBH) {
        return GmFormat::SBNGD;
    } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
        return GmFormat::BNGSD;
    } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
        return GmFormat::TNGD;
    } else {
        return GmFormat::NGTD;
    }
}

template <LayOutTypeEnum LAYOUT>
__aicore__ inline constexpr GmFormat GetKVGmFormat() {
    if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BSH) {
        return GmFormat::BSND;
    } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_SBH) {
        return GmFormat::SBND;
    } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_BNSD) {
        return GmFormat::BNSD;
    } else if constexpr (LAYOUT == LayOutTypeEnum::LAYOUT_TND) {
        return GmFormat::TND;
    } else {
        return GmFormat::NTD;
    }
}

/* ============确定Query的L1类型============= */
template <typename INPUT_T, uint32_t dBaseSize>
struct QL1BuffSel {
    using Type = std::conditional_t<
        std::is_same_v<INPUT_T, float> ||
        (!(std::is_same_v<INPUT_T, fp8_e4m3fn_t> ||
           std::is_same_v<INPUT_T, fp8_e5m2_t> ||
           std::is_same_v<INPUT_T, hifloat8_t>) && dBaseSize > 256),
        BuffersPolicySingleBuffer<BufferType::L1>,
        BuffersPolicyDB<BufferType::L1>>;
};

/* ============确定Key的L1类型============= */
template <typename INPUT_T, uint32_t s2BaseSize, uint32_t dBaseSize>
struct KVL1BuffSel {
    constexpr static bool isFP8DType =
            std::is_same_v<INPUT_T, fp8_e4m3fn_t> ||
           std::is_same_v<INPUT_T, fp8_e5m2_t> ||
           std::is_same_v<INPUT_T, hifloat8_t>;
    using Type = std::conditional_t<
            (isFP8DType && s2BaseSize == 128 && dBaseSize == 576),
            BuffersPolicy4buff<BufferType::L1>,
            std::conditional_t<
                (!(isFP8DType) && s2BaseSize == 256 && dBaseSize > 128),
                BuffersPolicySingleBuffer<BufferType::L1>,
                BuffersPolicyDB<BufferType::L1>
            >
        >;
};

/* ============确定L0A的类型============= */
template <typename INPUT_T>
struct L0ABuffSel {
    using Type = std::conditional_t<
        std::is_same_v<INPUT_T, float>,
        BuffersPolicySingleBuffer<BufferType::L0A>,
        BuffersPolicyDB<BufferType::L0A>>;
};
/* ============确定L0B的类型============= */
template <typename INPUT_T, uint32_t s2BaseSize, uint32_t dBaseSize>
struct L0BBuffSel {
    using Type = std::conditional_t<
        std::is_same_v<INPUT_T, float> || (s2BaseSize == 256 && dBaseSize > 128 &&
        !(std::is_same_v<INPUT_T, fp8_e4m3fn_t> ||
           std::is_same_v<INPUT_T, fp8_e5m2_t> ||
           std::is_same_v<INPUT_T, hifloat8_t>)),
        BuffersPolicySingleBuffer<BufferType::L0B>,
        BuffersPolicyDB<BufferType::L0B>>;
};
/* ============确定L0C的类型============= */
template <typename INPUT_T, uint32_t s1BaseSize, uint32_t s2BaseSize, uint32_t dVBaseSize>
struct L0CBuffSel {
    using Type = std::conditional_t<
        (s1BaseSize * s2BaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4 && s1BaseSize * dVBaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4),
        BuffersPolicy4buff<BufferType::L0C>,
        BuffersPolicyDB<BufferType::L0C>>;
};

/* ============确定bmm2ResBuffer的类型============= */
template <bool useDn, bool isFp8, bool isH3FastPath = false>
struct Bmm2ResBuffSel {
    using Type = std::conditional_t<(useDn && isFp8 && !isH3FastPath),
        BuffersPolicySingleBuffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>,
        BuffersPolicyDB<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>>;
};

}

namespace BaseApi {

TEMPLATES_DEF
class FANoQuantBlockCube {
public:
    /* =================编译期常量的基本块信息================= */
    static constexpr uint32_t s1BaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t dBaseSize = (uint32_t)dTemplateType;
    static constexpr uint32_t dVBaseSize = (uint32_t)dVTemplateType;
    static constexpr uint32_t s2SplitSize = (uint32_t)256;
    static constexpr bool isFp8 = IsSameType<INPUT_T, fp8_e5m2_t>::value ||
                                IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                                IsSameType<INPUT_T, hifloat8_t>::value;
    static constexpr bool isMlaFullQuant = isFp8 && hasRope;
    static constexpr bool splitD = (uint16_t)dVTemplateType > (uint16_t)DTemplateType::Aligned256;
    static constexpr bool isH3FastPath = (implMode == ImplModeEnum::AA_HIGH_PERFORMANCE) && isFp8;
    static constexpr bool useDn = IsDn(((IsSameType<INPUT_T, float>::value) || isFp8), (isFp8 && (s2BaseSize == 256)), pseMode, hasAtten, hasDrop,
                                       s1BaseSize == 64, dTemplateType, hasRope, enableKVPrefix, isInfer,
                                       IsSameType<INPUT_T, hifloat8_t>::value && !isH3FastPath);
    static constexpr bool useNz = IsSameType<INPUT_T, hifloat8_t>::value && !isInfer && !isH3FastPath;
    using ROPE_T = std::conditional_t<isMlaFullQuant, bfloat16_t, INPUT_T>;
    static constexpr TPosition bmm2OutPos = GetC2Position(dVTemplateType,
                                                          UbOutCondition<INPUT_T>(IsSameType<INPUT_T, float>::value, pseMode, hasAtten, hasDrop, hasRope,
                                                                                s1BaseSize == 64), (s2BaseSize == 256 && s1BaseSize == 64), isMlaFullQuant);
    static constexpr bool bmm2Write2Ub = bmm2OutPos == TPosition::VECCALC;
    static constexpr FixpipeConfig BMM2_FIXPIPE_CONFIG = {CO2Layout::ROW_MAJOR, bmm2Write2Ub};
    static constexpr uint32_t l1BaseD = isFp8 ? 256: ((IsSameType<INPUT_T, float>::value) ? (dBaseSize > 128 ? 64 : 128): 128);
    using mm2ResPos = typename std::conditional<bmm2Write2Ub, Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_FORWARD>>::type;

    __aicore__ inline FANoQuantBlockCube() {};
    __aicore__ inline void InitCubeBlock(TPipe *pipe, BufferManager<BufferType::L1> *l1BufferManagerPtr,
        __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *blockTable,
        __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope);
    __aicore__ inline void InitCubeInput(__gm__ uint8_t *key, __gm__ uint8_t *value,
                                         CVSharedParams<isInfer, isPa> *sharedParams, AttenMaskInfo *attenMaskInfo,
                                         __gm__ int64_t *actualSeqQlenAddr, __gm__ int64_t *actualSeqKvlenAddr,
                                         __gm__ uint8_t *keySharedPrefix, __gm__ uint8_t *valueSharedPrefix,
                                         __gm__ uint8_t *actualSharedPrefixLen);
    __aicore__ inline void IterateBmm1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &output,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);

    __aicore__ inline void IterateBmm2(mm2ResPos &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
        ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void InitDequantParams(__gm__ uint8_t *deqScaleQ,
        __gm__ uint8_t *deqScaleK, __gm__ uint8_t *deqScaleV);
#ifdef H3_M6_DUAL_MXFP4
    __aicore__ inline void InitM6ValueParams(__gm__ uint8_t *scaleV, __gm__ uint8_t *vPref);
#endif

private:
    __aicore__ inline void InitLocalBuffer();
    __aicore__ inline void InitGmTensor(CVSharedParams<isInfer, isPa> *sharedParams, __gm__ int64_t *actualSeqQlenAddr,
        __gm__ int64_t *actualSeqKvlenAddr);
    __aicore__ inline void CalcS1Coord(RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void CalcS2Coord(RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void GetKvByTensorList(RunInfo<isInfer> &runInfo, const ConstInfo<isInfer, hasRope> &constInfo,
        GlobalTensor<INPUT_T> &keyValueGm, GlobalTensor<INPUT_T> &tempKeyValueGm);
    __aicore__ inline GlobalTensor<INPUT_T> GetKeyGm(RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline GlobalTensor<INPUT_T> GetValueGm(RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);

    __aicore__ inline void IterateBmm1Nd(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void IterateBmm1Nz(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void IterateBmm2Nz(mm2ResPos &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
        ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void IterateBmm1NdL0Split(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void IterateBmm1NdL1SplitK(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);

    __aicore__ inline void IterateBmm1DnSplitK(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void IterateBmm1Dn(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void IterateBmm1MLAFullQuant(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo);

    // --------------------Bmm2--------------------------
    __aicore__ inline void IterateBmm2L1SplitN(mm2ResPos &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
        ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline void IterateBmm2MLAFullQuant(mm2ResPos &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
        ConstInfo<isInfer, hasRope> &constInfo);
    __aicore__ inline bool IsGS1Merge(ConstInfo<isInfer, hasRope> &constInfo);
    TPipe *tPipe;
    /* =====================GM变量==================== */
    __gm__ uint8_t *currentKey; // pageattention需要
    __gm__ uint8_t *currentValue; // pageattention需要
    __gm__ uint8_t *blocktablePtr; // pageattention需要
    GlobalTensor<int32_t> blockTableGm; // pageattention需要
    static constexpr GmFormat Q_FORMAT = NoQuantCube::GetQueryGmFormat<layout>();
    static constexpr GmFormat KV_FORMAT = NoQuantCube::GetKVGmFormat<layout>();
    FaGmTensor<INPUT_T, Q_FORMAT> queryGm;
    FaGmTensor<INPUT_T, KV_FORMAT> keyGm;
    FaGmTensor<INPUT_T, KV_FORMAT> valueGm;
    FaGmTensor<INPUT_T, KV_FORMAT> keySharedPrefixGm;
    FaGmTensor<INPUT_T, KV_FORMAT> valueSharedPrefixGm;
    FaGmTensor<ROPE_T, Q_FORMAT> queryRopeGm;
    FaGmTensor<ROPE_T, KV_FORMAT> keyRopeGm;
    CopyQueryGmToL1<INPUT_T, Q_FORMAT> copyQueryGmToL1;
    GlobalTensor<float> deScaleQGm;
    GlobalTensor<float> deScaleKGm;
    GlobalTensor<float> deScaleVGm;
    float curDeScaleQ = 1.0f;
#ifdef H3_M5_MXFP4_BMM1
    GlobalTensor<hifloat8_t> qPrefHif8Gm;
    GlobalTensor<hifloat8_t> kPrefHif8Gm;
    GlobalTensor<float> deqQPrefGm;
    GlobalTensor<float> deqKPrefGm;
    bool usePrefixHif8 = false;
#endif
#ifdef H3_M6_DUAL_MXFP4
    GlobalTensor<half> vScaleGmH;
    GlobalTensor<hifloat8_t> vPrefHif8Gm;
#endif

    uint32_t kvCacheBlockSize = 0; // pageattention需要
    uint32_t maxBlockNumPerBatch = 0; // pageattention需要
    KVLAYOUT kvLayout; // pageattention需要

    /* =====================运行时变量==================== */
    CubeCoordInfo coordInfo[3];

    /* =====================LocalBuffer变量==================== */
    BufferManager<BufferType::L1> *l1BufferManagerPtr;
    BufferManager<BufferType::L0A> l0aBufferManager;
    BufferManager<BufferType::L0B> l0bBufferManager;
    BufferManager<BufferType::L0C> l0cBufferManager;

    // D小于等于256 mm1左矩阵Q，GS1循环内左矩阵复用, GS1循环间开pingpong；D大于256使用单块Buffer，S1循环间驻留；fp32场景单块不驻留
    typename NoQuantCube::QL1BuffSel<INPUT_T, dBaseSize>::Type l1QBuffers;
    // mm1右矩阵K
    typename NoQuantCube::KVL1BuffSel<INPUT_T, s2BaseSize, dBaseSize>::Type l1KBuffers;

    // mm2右矩阵V
    typename NoQuantCube::KVL1BuffSel<INPUT_T, s2BaseSize, dBaseSize>::Type l1VBuffers;
    // L0A
    using L0AType = typename NoQuantCube::L0ABuffSel<INPUT_T>::Type;
    L0AType mmL0ABuffers;
    // L0B
    using L0BType = typename NoQuantCube::L0BBuffSel<INPUT_T, s2BaseSize, dBaseSize>::Type;
    L0BType mmL0BBuffers;
    // L0C
    using L0CType = typename NoQuantCube::L0CBuffSel<INPUT_T, s1BaseSize, s2BaseSize, dVBaseSize>::Type;
    L0CType mmL0CBuffers;
};

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::InitCubeBlock(
    TPipe *pipe, BufferManager<BufferType::L1> *l1BuffMgr, __gm__ uint8_t *query,
    __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *blockTable,
    __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope)
{
    if ASCEND_IS_AIC {
        tPipe = pipe;
        l1BufferManagerPtr = l1BuffMgr;
        this->queryGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)query);
        if constexpr (hasRope) {
            this->queryRopeGm.gmTensor.SetGlobalBuffer((__gm__ ROPE_T *)queryRope);
            this->keyRopeGm.gmTensor.SetGlobalBuffer((__gm__ ROPE_T *)keyRope);
        }
#ifdef H3_M5_MXFP4_BMM1
        if (queryRope != nullptr && keyRope != nullptr) {
            this->qPrefHif8Gm.SetGlobalBuffer((__gm__ hifloat8_t *)queryRope);
            this->kPrefHif8Gm.SetGlobalBuffer((__gm__ hifloat8_t *)keyRope);
            this->usePrefixHif8 = true;
        }
#endif
        if constexpr (!isInfer) {
            this->keyGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)key);
            this->valueGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)value);
        }
        if constexpr (isPa) {
            blocktablePtr = blockTable;
        }
        InitLocalBuffer();
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::InitCubeInput(
    __gm__ uint8_t *key, __gm__ uint8_t *value, CVSharedParams<isInfer, isPa> *sharedParams,
    AttenMaskInfo *attenMaskInfo, __gm__ int64_t *actualSeqQlenAddr, __gm__ int64_t *actualSeqKvlenAddr,
    __gm__ uint8_t *keySharedPrefix, __gm__ uint8_t *valueSharedPrefix, __gm__ uint8_t *actualSharedPrefixLen)
{
    if ASCEND_IS_AIC {
        if constexpr (isInfer) {
            if (sharedParams->fromFused) {
                ListTensorDesc keyListTensorDescInit((__gm__ void *)key);
                ListTensorDesc valueListTensorDescInit((__gm__ void *)value);
                currentKey = (__gm__ uint8_t *)keyListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
                currentValue = (__gm__ uint8_t *)valueListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
                if (sharedParams->isKvContinuous == 1) {
                    this->keyGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)currentKey);
                    this->valueGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)currentValue);
                } else {
                    this->keyGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)key);
                    this->valueGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)value);
                }
            } else {
                this->keyGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)key);
                this->valueGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)value);
            }
            if constexpr (enableKVPrefix) {
                this->keySharedPrefixGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)keySharedPrefix);
                this->valueSharedPrefixGm.gmTensor.SetGlobalBuffer((__gm__ INPUT_T *)valueSharedPrefix);
            }
            attenMaskInfo->preTokens = sharedParams->preTokens;
            attenMaskInfo->nextTokens = sharedParams->nextTokens;
            attenMaskInfo->compressMode = sharedParams->compressMode;
            attenMaskInfo->attenMaskS1Size = sharedParams->attenMaskS1Size;
            attenMaskInfo->attenMaskS2Size = sharedParams->attenMaskS2Size;
            if constexpr (isPa) {
                this->blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blocktablePtr);
                this->kvCacheBlockSize = sharedParams->blockSize;
                this->maxBlockNumPerBatch = sharedParams->blockTableDim2;
                if (sharedParams->paLayoutType == 2) { // NZ下paLayoutType == 2
                    kvLayout = KVLAYOUT::NZ;
                } else {
                    kvLayout = sharedParams->paLayoutType == 1 ? KVLAYOUT::BBH : KVLAYOUT::BNBD;
                }
            }
        }
        InitGmTensor(sharedParams, actualSeqQlenAddr, actualSeqKvlenAddr);
#ifdef H3_M5_MXFP4_BMM1
        if (this->usePrefixHif8) {
            this->deqQPrefGm.SetGlobalBuffer((__gm__ float *)keySharedPrefix);
            this->deqKPrefGm.SetGlobalBuffer((__gm__ float *)valueSharedPrefix);
        }
#endif
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::InitLocalBuffer() {
    if constexpr (isMlaFullQuant) {
        constexpr uint32_t dRopeBaseSize = dBaseSize - dVBaseSize;
        constexpr uint32_t mm1QSize = s1BaseSize * dVBaseSize * sizeof(INPUT_T);
        constexpr uint32_t mm1QRopeSize = s1BaseSize * dRopeBaseSize * sizeof(bfloat16_t);
        constexpr uint32_t mm1KSize = dVBaseSize * s2BaseSize * sizeof(INPUT_T);
        constexpr uint32_t mm1KRopeSize =  dRopeBaseSize * s2BaseSize * sizeof(bfloat16_t);
        constexpr uint32_t mm1PSize =  s1BaseSize * s2BaseSize * sizeof(INPUT_T);

        l1QBuffers.Init((*l1BufferManagerPtr), mm1QSize + mm1QRopeSize);
        l1KBuffers.Init((*l1BufferManagerPtr), mm1KSize + mm1KRopeSize);

        l0aBufferManager.Init(tPipe, MLA_L0A_SIZE * KB_TO_BYTES); //MLA_L0A_SIZE =64
        l0bBufferManager.Init(tPipe, MLA_L0B_SIZE * KB_TO_BYTES); //MLA_L0B_SIZE =64
        l0cBufferManager.Init(tPipe, L0C_SIZE *KB_TO_BYTES);
        mmL0ABuffers.Init(l0aBufferManager, (MLA_L0A_SIZE / NUM_2) * KB_TO_BYTES);
        mmL0BBuffers.Init(l0bBufferManager, (MLA_L0B_SIZE / NUM_2) * KB_TO_BYTES);
        mmL0CBuffers.Init(l0cBufferManager, (L0C_SIZE / NUM_2) * KB_TO_BYTES);
    } else {
        if constexpr ((dBaseSize > 256) || IsSameType<INPUT_T, float>::value) {
            /* Float32场景以及D大于256的其他dtype场景，Bmm1左矩阵不开DB + 驻留 + 复用 + L1切K
            Bmm2左矩阵3 Buffer循环，Bmm1右矩阵和Bmm2右矩阵在L1上切D轴，并开启DoubleBuffer
            唯一不同的是D=256场景下的D轴只能切分到96，其余都可以切分到128，原因是D=256场景S1Base是128
            */
            constexpr uint32_t mm1LeftSize = s1BaseSize * dBaseSize * sizeof(INPUT_T);
            /* fp8场景bmm1右矩阵在L1上全载*/
            constexpr uint32_t mm1RightSize = isFp8 ? (dBaseSize * s2BaseSize * sizeof(INPUT_T)) : (s2BaseSize * l1BaseD * sizeof(INPUT_T));
            constexpr uint32_t mm2RightSize = s2BaseSize * l1BaseD * sizeof(INPUT_T);
            l1QBuffers.Init((*l1BufferManagerPtr), mm1LeftSize);
            l1KBuffers.Init((*l1BufferManagerPtr), mm1RightSize);
            l1VBuffers.Init((*l1BufferManagerPtr), mm2RightSize);
        } else {
            constexpr uint32_t mm1LeftSize = s1BaseSize * dBaseSize * sizeof(INPUT_T);
            constexpr uint32_t mm1RightSize = dBaseSize * s2BaseSize * sizeof(INPUT_T);
            constexpr uint32_t mm2RightSize = (uint32_t)dVTemplateType * s2BaseSize * sizeof(INPUT_T);
            l1QBuffers.Init((*l1BufferManagerPtr), mm1LeftSize);
            l1KBuffers.Init((*l1BufferManagerPtr), mm1RightSize);
            l1VBuffers.Init((*l1BufferManagerPtr), mm2RightSize);
        }

        // L0A B C 当前写死，能否通过基础api获取
        l0aBufferManager.Init(tPipe, 65536); // 64 * 1024
        l0bBufferManager.Init(tPipe, 65536); // 64 * 1024
        l0cBufferManager.Init(tPipe, 262144); // 256 * 1024
        // L0A B C当前写死，要改成通过计算获取
        if (IsSameType<INPUT_T, float>::value) {
            mmL0ABuffers.Init(l0aBufferManager, 64 * 1024);
            mmL0BBuffers.Init(l0bBufferManager, 64 * 1024);
        } else {
            mmL0ABuffers.Init(l0aBufferManager, 32 * 1024);
            mmL0BBuffers.Init(l0bBufferManager, 32 * 1024);
        }

        if constexpr (s1BaseSize * s2BaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4 && s1BaseSize * dVBaseSize * FLOAT_BYTES <= (L0C_SIZE * KB_TO_BYTES) / NUM_4) {
            mmL0CBuffers.Init(l0cBufferManager, (L0C_SIZE / NUM_4) * KB_TO_BYTES);
        } else {
            mmL0CBuffers.Init(l0cBufferManager, (L0C_SIZE / NUM_2) * KB_TO_BYTES);
        }
    }
}

/* 初始化GmTensor,设置shape信息并计算strides */
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::InitGmTensor(CVSharedParams<isInfer, isPa> *sharedParams,
    __gm__ int64_t *actualSeqQlenAddr, __gm__ int64_t *actualSeqKvlenAddr)
{
    if constexpr (GmLayoutParams<Q_FORMAT>::CATEGORY == FormatCategory::GM_Q_OUT_BNGSD) {
        this->queryGm.offsetCalculator.Init(sharedParams->bSize, sharedParams->n2Size, sharedParams->gSize,
            sharedParams->s1Size, sharedParams->dSize);
        if constexpr(isInfer) {
            GlobalTensor<uint64_t> actualSeqQLen;
            actualSeqQLen.SetGlobalBuffer((__gm__ uint64_t *)actualSeqQlenAddr);
            this->queryGm.offsetCalculator.actualSeqLensQParser.Init(actualSeqQLen, sharedParams->actualSeqLengthsSize, 0);
        }
        if constexpr (hasRope) {
            this->queryRopeGm.offsetCalculator.Init(sharedParams->bSize, sharedParams->n2Size, sharedParams->gSize,
                sharedParams->s1Size, sharedParams->dSizeRope);
        }
    } else {  // GM_Q_OUT_TND
        GlobalTensor<uint64_t> actualSeqQLen;
        actualSeqQLen.SetGlobalBuffer((__gm__ uint64_t *)actualSeqQlenAddr);
        if constexpr (isInfer) {
            this->queryGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->gSize, sharedParams->dSize,
                actualSeqQLen, sharedParams->actualSeqLengthsSize);
            if constexpr (hasRope) {
                this->queryRopeGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->gSize,
                    sharedParams->dSizeRope, actualSeqQLen, sharedParams->actualSeqLengthsSize);
            }
        } else {
            this->queryGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->gSize, sharedParams->dSize,
                actualSeqQLen, sharedParams->bSize);
            if constexpr (hasRope) {
                this->queryRopeGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->gSize,
                    sharedParams->dSizeRope, actualSeqQLen, sharedParams->bSize);
            }
        }
    }
    if constexpr (GmLayoutParams<KV_FORMAT>::CATEGORY == FormatCategory::GM_KV_BNSD) {
        this->keyGm.offsetCalculator.Init(sharedParams->bSize, sharedParams->n2Size, sharedParams->s2Size,
            sharedParams->dSize);
        this->valueGm.offsetCalculator.Init(sharedParams->bSize, sharedParams->n2Size, sharedParams->s2Size,
            sharedParams->dSizeV);
        if constexpr(isInfer) {
            GlobalTensor<uint64_t> actualSeqKVLen;
            actualSeqKVLen.SetGlobalBuffer((__gm__ uint64_t *)actualSeqKvlenAddr);
            this->keyGm.offsetCalculator.actualSeqLensKVParser.Init(actualSeqKVLen, sharedParams->actualSeqLengthsKVSize, 0);
            this->valueGm.offsetCalculator.actualSeqLensKVParser.Init(actualSeqKVLen, sharedParams->actualSeqLengthsKVSize, 0);
        }
        if constexpr (enableKVPrefix) {
            this->keySharedPrefixGm.offsetCalculator.Init(1, sharedParams->n2Size, sharedParams->kvPrefixSize, sharedParams->dSize);
            this->valueSharedPrefixGm.offsetCalculator.Init(1, sharedParams->n2Size, sharedParams->kvPrefixSize, sharedParams->dSizeV);
        }
        if constexpr (hasRope) {
            this->keyRopeGm.offsetCalculator.Init(sharedParams->bSize, sharedParams->n2Size, sharedParams->s2Size,
                sharedParams->dSizeRope);
        }
    } else { // GM_KV_TND
        GlobalTensor<uint64_t> actualSeqKVLen;
        actualSeqKVLen.SetGlobalBuffer((__gm__ uint64_t *)actualSeqKvlenAddr);
        if constexpr (isInfer) {
            this->keyGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->dSize, actualSeqKVLen,
                sharedParams->actualSeqLengthsKVSize);
            this->valueGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->dSizeV, actualSeqKVLen,
                sharedParams->actualSeqLengthsKVSize);
            if constexpr (hasRope) {
                this->keyRopeGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->dSizeRope, actualSeqKVLen,
                    sharedParams->actualSeqLengthsKVSize);
            }
        } else {
            this->keyGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->dSize, actualSeqKVLen,
                sharedParams->bSize);
            this->valueGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->dSizeV, actualSeqKVLen,
                sharedParams->bSize);
            if constexpr (hasRope) {
                this->keyRopeGm.offsetCalculator.Init(sharedParams->n2Size, sharedParams->dSizeRope, actualSeqKVLen,
                    sharedParams->bSize);
            }
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::CalcS1Coord(RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    // 计算s1方向偏移
    coordInfo[runInfo.taskIdMod3].s1Coord = runInfo.s1oIdx * s1BaseSize;
    if constexpr (isInfer) {
        if (constInfo.isGqa) {
            coordInfo[runInfo.taskIdMod3].s1Coord = runInfo.s1oIdx;
        }
        coordInfo[runInfo.taskIdMod3].s1Coord += runInfo.queryLeftPaddingSize;  // 左padding
        // 推理无效行场景，s1方向起始跳过无效行
        coordInfo[runInfo.taskIdMod3].s1Coord += (runInfo.nextTokensPerBatch < 0) ? -runInfo.nextTokensPerBatch : 0;
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::CalcS2Coord(RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    coordInfo[runInfo.taskIdMod3].s2Coord = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;
    coordInfo[runInfo.taskIdMod3].curBIdx = runInfo.boIdx;
    if constexpr (isInfer) {
        coordInfo[runInfo.taskIdMod3].s2Coord += runInfo.kvLeftPaddingSize;  // 左padding
        if constexpr (isFd) {
            coordInfo[runInfo.taskIdMod3].s2Coord += runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize;
        }
        if (constInfo.isKvContinuous == 0) {
            coordInfo[runInfo.taskIdMod3].curBIdx = 0;
            if constexpr (layout == LayOutTypeEnum::LAYOUT_BNSD) {
                // 更新N2方向stride
                this->keyGm.offsetCalculator.Init(0, constInfo.n2Size, runInfo.s2InCurrentBatch, constInfo.dSize);
                if constexpr (hasRope) {
                    this->keyRopeGm.offsetCalculator.Init(0, constInfo.n2Size, runInfo.s2InCurrentBatch,
                                                          constInfo.dSizeRope);
                }
            }
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    CalcS1Coord(runInfo, constInfo);
    CalcS2Coord(runInfo, constInfo);
    if constexpr (isMlaFullQuant) {
        IterateBmm1MLAFullQuant(outputBuf,  runInfo, constInfo);
    } else {
        if constexpr (isFp8) {
            if constexpr (dBaseSize > 256) {
                IterateBmm1NdL0Split(outputBuf, runInfo, constInfo);
            } else {
                if constexpr (useDn) {
                    IterateBmm1Dn(outputBuf, runInfo, constInfo);
                } else if constexpr (useNz) {
                    IterateBmm1Nz(outputBuf, runInfo, constInfo);
                } else {
                    IterateBmm1Nd(outputBuf, runInfo, constInfo);
                }
            }
        } else {
            if constexpr (dBaseSize > 256 || IsSameType<INPUT_T, float>::value) {
                IterateBmm1NdL1SplitK(outputBuf, runInfo, constInfo);
            } else {
                if constexpr (useDn) {
                    // D > 256 不支持Dn
                    if constexpr (dBaseSize > 128){
                        IterateBmm1DnSplitK(outputBuf, runInfo, constInfo);
                    } else {
                        IterateBmm1Dn(outputBuf, runInfo, constInfo);
                    }
                } else {
                    if constexpr (dBaseSize > 128) {
                        IterateBmm1NdL0Split(outputBuf, runInfo, constInfo);
                    } else {
                        IterateBmm1Nd(outputBuf, runInfo, constInfo);
                    }
                }
            }
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm2L1SplitN(mm2ResPos &outputBuf,
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> mm2A = inputBuf.Get();
    mm2A.WaitCrossCore();

    // dVTemplateType > 256, L1切N, 左矩阵不变，右矩阵每次循环搬运S2 * 128
    if constexpr (bmm2Write2Ub) {
        outputBuf.WaitCrossCore();
    }
    constexpr uint32_t baseN = l1BaseD;
    uint32_t nLoops = ((uint32_t)constInfo.dSizeV + baseN - 1) / baseN; // 尾块处理
    uint32_t realN = baseN;
    for (uint32_t n = 0; n < nLoops; ++n) {
        if (n == nLoops - 1) {
            uint32_t tailSize = (uint32_t)constInfo.dSizeV % baseN;
            realN = tailSize ? tailSize : baseN;
        }
        Buffer<BufferType::L1> mm2B = l1VBuffers.Get();
        mm2B.Wait<HardEvent::MTE1_MTE2>(); // 占用L1B
        LocalTensor<INPUT_T> mm2BTensor = mm2B.GetTensor<INPUT_T>();
        uint64_t gmNOffset = n * baseN;
        if constexpr (isPa) {
            Position startPos;
            startPos.bIdx = runInfo.boIdx;
            startPos.n2Idx = runInfo.n2oIdx;
            if constexpr (isFd) {
                startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                           runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
            } else {
                startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
            }
            startPos.dIdx = n * baseN;
            PAShape shape;
            shape.blockSize = kvCacheBlockSize;
            shape.headNum = constInfo.n2Size;
            shape.headDim = constInfo.dSizeV;
            shape.actHeadDim = realN;
            shape.maxblockNumPerBatch = maxBlockNumPerBatch;
            shape.copyRowNum = runInfo.s2RealSize;
            if constexpr (isFp8) {
                shape.copyRowNumAlign = (runInfo.s2RealSize + 31) >> 5 << 5;
            } else {
                shape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4;
            }
            GlobalTensor<INPUT_T> mm2BGmTensor = GetValueGm(runInfo, constInfo);
            GmCopyInToL1PA<INPUT_T>(mm2BTensor, mm2BGmTensor, blockTableGm, kvLayout, shape, startPos);
        } else {
            if constexpr (enableKVPrefix) {
                if ((runInfo.s2LoopCount + runInfo.s2StartIdx / s2BaseSize) < constInfo.prefixLoopCount) {
                    uint64_t gmOffset = runInfo.prefixOffset;
                    CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, this->valueSharedPrefixGm.gmTensor[gmOffset + gmNOffset], runInfo.s2RealSize, realN, constInfo.mm2Kb);
                } else {
                    uint64_t gmOffset = runInfo.keyOffset;
                    CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, GetValueGm(runInfo, constInfo)[gmOffset + gmNOffset], runInfo.s2RealSize, realN, constInfo.mm2Kb);
                }
            } else {
                uint64_t gmOffset = runInfo.keyOffset;
                if (constInfo.dSize != constInfo.dSizeV) {
                    gmOffset = this->valueGm.offsetCalculator.GetOffset(coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
                }
                CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, GetValueGm(runInfo, constInfo)[gmOffset + gmNOffset], runInfo.s2RealSize, realN, constInfo.mm2Kb);
            }
        }
        mm2B.Set<HardEvent::MTE2_MTE1>(); // 通知

        Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();
        mm2ResL0C.Wait<HardEvent::FIX_M>(); // 占用
        MMParam param = {(uint32_t)s1BaseSize,  // singleM
                          realN, // singleN
                          (uint32_t)runInfo.s2RealSize,  // singleK
                          useDn,    // isLeftTranspose
                          false     // isRightTranspose
                        };
        if constexpr (!useDn) {
            param.realM = (uint32_t)runInfo.s1RealSize;
        }
        mm2B.Wait<HardEvent::MTE2_MTE1>(); // 等待
        MatmulFull<INPUT_T, INPUT_T, T, 128, baseN, 128, ABLayout::MK, ABLayout::KN>(
            mm2A.GetTensor<INPUT_T>(),
            mm2BTensor,
            mmL0ABuffers,
            mmL0BBuffers,
            mm2ResL0C.GetTensor<T>(),
            param);

        mm2B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B
        mm2ResL0C.Set<HardEvent::M_FIX>(); // 通知
        mm2ResL0C.Wait<HardEvent::M_FIX>(); // 等待

        FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB;FixpipeParamsM300:L0C→UB
        if constexpr (bmm2Write2Ub) {
            fixpipeParams.nSize = (realN + 7) >> 3 << 3; // L0C上的bmm1结果矩阵N方向的size大小, 分档计算且vector2中通过mask筛选出实际有效值
        } else {
            fixpipeParams.nSize = realN; // L0C上的bmm1结果矩阵N方向的size大小, 分档计算且vector2中通过mask筛选出实际有效值
        }
        fixpipeParams.mSize = s1BaseSize; // 有效数据不足16行，只需要输出部分行即可; L0C上的bmm1结果矩阵M方向的size大小; 同mmadParams.m
        fixpipeParams.srcStride = ((s1BaseSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔（前面一个数据块的头与后面数据块的头的间隔）
        if constexpr (!useDn) {
            fixpipeParams.mSize = (runInfo.s1RealSize + 1) >> 1 << 1; // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
            fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔（前面一个数据块的头与后面数据块的头的间隔）
            if constexpr (isInfer && Q_FORMAT != GmFormat::BNGSD) {
                bool isS1Odd = (constInfo.s1Size % 2) != 0; // GS1合轴时，若s1为奇数且开启双目标模式，扩展M维度对齐g，避免计算中间块
                if (IsGS1Merge(constInfo) && isS1Odd) {
                    fixpipeParams.mSize = runInfo.s1RealSize + constInfo.gSize;
                }
            }
        }
        if constexpr (bmm2Write2Ub || splitD) {
            fixpipeParams.dstStride = ((uint32_t)dVTemplateType + 15) >> 4 << 4;
        } else {
            fixpipeParams.dstStride = (uint32_t)constInfo.dSizeV; // dstGm 两行之间的间隔
        }
        fixpipeParams.dualDstCtl = 1;
        fixpipeParams.params.ndNum = 1;
        fixpipeParams.params.srcNdStride = 0;
        fixpipeParams.params.dstNdStride = 0;
        Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(outputBuf.template GetTensor<T>()[gmNOffset], mm2ResL0C.GetTensor<T>(),
            fixpipeParams); // 将matmul结果从L0C搬运到UB
        mm2ResL0C.Set<HardEvent::FIX_M>(); // 释放
    }
    outputBuf.SetCrossCore();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm2(mm2ResPos &outputBuf,
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    if constexpr (isMlaFullQuant) {
        IterateBmm2MLAFullQuant(outputBuf, inputBuf, runInfo, constInfo);
    } else if constexpr (useNz) {
        IterateBmm2Nz(outputBuf, inputBuf, runInfo, constInfo);
    } else {
        if constexpr (isInfer && layout == LayOutTypeEnum::LAYOUT_BNSD) {
            if (constInfo.isKvContinuous == 0) {
                this->valueGm.offsetCalculator.Init(0, constInfo.n2Size, runInfo.s2InCurrentBatch, constInfo.dSizeV);
            }
        }
        if constexpr (IsSameType<INPUT_T, float>::value || (uint32_t)dVTemplateType > 256 || (uint32_t)dTemplateType > 256) {
            IterateBmm2L1SplitN(outputBuf, inputBuf, runInfo, constInfo);
        } else {
            Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> mm2A = inputBuf.Get();
            Buffer<BufferType::L1> mm2B = l1VBuffers.Get();
            mm2A.WaitCrossCore();
            mm2B.Wait<HardEvent::MTE1_MTE2>(); // 占用L1B
            LocalTensor<INPUT_T> mm2BTensor = mm2B.GetTensor<INPUT_T>();
            if constexpr (isPa) {
                Position startPos;
                startPos.bIdx = runInfo.boIdx;
                startPos.n2Idx = runInfo.n2oIdx;
                if constexpr (isFd) {
                    startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                            runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
                } else {
                    startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
                }
                startPos.dIdx = 0;
                PAShape shape;
                shape.blockSize = kvCacheBlockSize;
                shape.headNum = constInfo.n2Size;
                shape.headDim = constInfo.dSizeV;
                shape.actHeadDim = constInfo.dSizeV;
                shape.maxblockNumPerBatch = maxBlockNumPerBatch;
                shape.copyRowNum = runInfo.s2RealSize;
                if constexpr (isFp8) {
                    shape.copyRowNumAlign = (runInfo.s2RealSize + 31) >> 5 << 5;
                } else {
                    shape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4;
                }
                GlobalTensor<INPUT_T> mm2BGmTensor = GetValueGm(runInfo, constInfo);
                GmCopyInToL1PA<INPUT_T>(mm2BTensor, mm2BGmTensor, blockTableGm, kvLayout, shape, startPos);
            } else {
                if constexpr (enableKVPrefix) {
                    if ((runInfo.s2LoopCount + runInfo.s2StartIdx / s2BaseSize) < constInfo.prefixLoopCount) {
                        uint64_t gmOffset = runInfo.prefixOffset;
                        CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, this->valueSharedPrefixGm.gmTensor[gmOffset],
                                               runInfo.s2RealSize, constInfo.dSizeV, constInfo.mm2Kb);
                    } else {
                        uint64_t gmOffset = runInfo.keyOffset;
                        CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, GetValueGm(runInfo, constInfo)[gmOffset], runInfo.s2RealSize,
                                               constInfo.dSizeV, constInfo.mm2Kb);
                    }
                } else {
                    uint64_t gmOffset = runInfo.keyOffset;
                    if (constInfo.dSize != constInfo.dSizeV) {
                        gmOffset = this->valueGm.offsetCalculator.GetOffset(coordInfo[runInfo.taskIdMod3].curBIdx,
                                                                            runInfo.n2oIdx,
                                                                            coordInfo[runInfo.taskIdMod3].s2Coord, 0);
                    }
                    CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, GetValueGm(runInfo, constInfo)[gmOffset], runInfo.s2RealSize,
                                           constInfo.dSizeV, constInfo.mm2Kb);
                }
            }
            mm2B.Set<HardEvent::MTE2_MTE1>(); // 通知

            Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();
            mm2ResL0C.Wait<HardEvent::FIX_M>(); // 占用
            MMParam param = {(uint32_t)s1BaseSize,  // singleM 128
                            (uint32_t)constInfo.dSizeV, // singleN 128
                            (uint32_t)runInfo.s2RealSize,  // singleK
                            useDn,    // isLeftTranspose
                            false     // isRightTranspose
                            };
            if constexpr (!useDn) {
                param.realM = (uint32_t)runInfo.s1RealSize;
            }
            mm2B.Wait<HardEvent::MTE2_MTE1>(); // 等待
            if constexpr (isFp8) {
                MatmulFull<INPUT_T, INPUT_T, T, 128, (uint32_t)dVTemplateType, 128, ABLayout::MK, ABLayout::KN>(
                    mm2A.GetTensor<INPUT_T>(),
                    mm2BTensor,
                    mmL0ABuffers,
                    mmL0BBuffers,
                    mm2ResL0C.GetTensor<T>(),
                    param);
            } else {
                if constexpr ((uint32_t)dVTemplateType > 128) {
                    MatmulN<INPUT_T, INPUT_T, T, (uint32_t)s1TemplateType, 128, s2BaseSize, ABLayout::MK, ABLayout::KN>(
                        mm2A.GetTensor<INPUT_T>(),
                        mm2BTensor,
                        mmL0ABuffers,
                        mmL0BBuffers,
                        mm2ResL0C.GetTensor<T>(),
                        param);
                } else {
                    if constexpr (s2BaseSize == 128) {
                        MatmulFull<INPUT_T, INPUT_T, T, 128, (uint32_t)dVTemplateType, 128, ABLayout::MK, ABLayout::KN>(
                            mm2A.GetTensor<INPUT_T>(),
                            mm2BTensor,
                            mmL0ABuffers,
                            mmL0BBuffers,
                            mm2ResL0C.GetTensor<T>(),
                            param);
                    } else {
                        MatmulBase<INPUT_T, INPUT_T, T, 128, (uint32_t)dVTemplateType, 128, ABLayout::MK, ABLayout::KN>(
                            mm2A.GetTensor<INPUT_T>(),
                            mm2BTensor,
                            mmL0ABuffers,
                            mmL0BBuffers,
                            mm2ResL0C.GetTensor<T>(),
                            param);
                    }
                }
            }

            mm2B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B

            mm2ResL0C.Set<HardEvent::M_FIX>(); // 通知
            mm2ResL0C.Wait<HardEvent::M_FIX>(); // 等待

            if constexpr (bmm2Write2Ub) {
                outputBuf.WaitCrossCore();
            }

            FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB;FixpipeParamsM300:L0C→UB
            if constexpr (bmm2Write2Ub) {
                fixpipeParams.nSize = (constInfo.dSizeV + 7) >> 3 << 3; // L0C上的bmm1结果矩阵N方向的size大小
            } else {
                fixpipeParams.nSize = constInfo.dSizeV; // L0C上的bmm1结果矩阵N方向的size大小
            }

            fixpipeParams.mSize = s1BaseSize; // 有效数据不足16行，只需要输出部分行即可; L0C上的bmm1结果矩阵M方向的size大小; 同mmadParams.m
            fixpipeParams.srcStride = ((s1BaseSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔（前面一个数据块的头与后面数据块的头的间隔）
            if constexpr (!useDn) {
                fixpipeParams.mSize = (runInfo.s1RealSize + 1) >> 1 << 1; // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
                fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔（前面一个数据块的头与后面数据块的头的间隔）
                if constexpr (isInfer && Q_FORMAT != GmFormat::BNGSD) {
                    bool isS1Odd = (constInfo.s1Size % 2) != 0; // GS1合轴时，若s1为奇数且开启双目标模式，扩展M维度对齐g，避免计算中间块
                    if (IsGS1Merge(constInfo) && isS1Odd) {
                        fixpipeParams.mSize = runInfo.s1RealSize + constInfo.gSize;
                    }
                }
            }
            if constexpr (bmm2Write2Ub) {
                fixpipeParams.dstStride = ((uint32_t)dVTemplateType + 15) >> 4 << 4;
            } else {
                fixpipeParams.dstStride = (uint32_t)constInfo.dSizeV; // dstGm 两行之间的间隔
            }
            fixpipeParams.dualDstCtl = 1;
            fixpipeParams.params.ndNum = 1;
            fixpipeParams.params.srcNdStride = 0;
            fixpipeParams.params.dstNdStride = 0;
            Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
            mm2ResL0C.Set<HardEvent::FIX_M>(); // 释放
            outputBuf.SetCrossCore();
        }
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::InitDequantParams(
    __gm__ uint8_t *deqScaleQ, __gm__ uint8_t *deqScaleK, __gm__ uint8_t *deqScaleV)
{
    if constexpr (isFp8) {
        deScaleQGm.SetGlobalBuffer((__gm__ float *)deqScaleQ);
        deScaleKGm.SetGlobalBuffer((__gm__ float *)deqScaleK);
        deScaleVGm.SetGlobalBuffer((__gm__ float *)deqScaleV);
    }
}

#ifdef H3_M6_DUAL_MXFP4
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::InitM6ValueParams(
    __gm__ uint8_t *scaleV, __gm__ uint8_t *vPref)
{
    if ASCEND_IS_AIC {
        this->vScaleGmH.SetGlobalBuffer((__gm__ half *)scaleV);
        this->vPrefHif8Gm.SetGlobalBuffer((__gm__ hifloat8_t *)vPref);
    }
}
#endif

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::GetKvByTensorList(RunInfo<isInfer>& runInfo,
    const ConstInfo<isInfer, hasRope> &constInfo,
    GlobalTensor<INPUT_T>& keyValueGm, GlobalTensor<INPUT_T>& tempKeyValueGm)
{
    if (constInfo.isKvContinuous != 0) {
        return;
    }
    ListTensorDesc keyValueListTensorDesc((__gm__ void*)keyValueGm.GetPhyAddr());
    __gm__ uint8_t* tempKeyValueGmPtr =
        (__gm__ uint8_t*)keyValueListTensorDesc.GetDataPtr<__gm__ uint8_t>(runInfo.boIdx);
    tempKeyValueGm.SetGlobalBuffer((__gm__ INPUT_T*)tempKeyValueGmPtr);
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline GlobalTensor<INPUT_T>
FANoQuantBlockCube<TEMPLATE_ARGS>::GetKeyGm(RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    if constexpr (isInfer) {
        GlobalTensor<INPUT_T> tempKeyGm = this->keyGm.gmTensor;
        GetKvByTensorList(runInfo, constInfo, this->keyGm.gmTensor, tempKeyGm);
        return tempKeyGm;
    } else {
        return this->keyGm.gmTensor;
    }
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline GlobalTensor<INPUT_T>
FANoQuantBlockCube<TEMPLATE_ARGS>::GetValueGm(RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    if constexpr (isInfer) {
        GlobalTensor<INPUT_T> tempValueGm = this->valueGm.gmTensor;
        GetKvByTensorList(runInfo, constInfo, this->valueGm.gmTensor, tempValueGm);
        return tempValueGm;
    } else {
        return this->valueGm.gmTensor;
    }
}

/* 针对S1Base=128, S2Base = 128, D > 128场景，L1全载，左矩阵驻留 + L0切D + L0Db*/
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1NdL0Split(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    Buffer<BufferType::L1> mm1A;
    Buffer<BufferType::L1> mm1B;
    // 左矩阵复用 ,s2的第一次循环加载左矩阵
    // 加载左矩阵到L1 当前使用全载方式
    if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本快：搬运0
        mm1A = l1QBuffers.Get();
        mm1A.Wait<HardEvent::MTE1_MTE2>(); // 占用
        LocalTensor<INPUT_T> mm1ATensor = mm1A.GetTensor<INPUT_T>();

        if constexpr (isInfer){
            if (IsGS1Merge(constInfo)) {
                int32_t subMSizeAlign;
                if constexpr (IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                    IsSameType<INPUT_T, hifloat8_t>::value) {
                    subMSizeAlign = (runInfo.s1RealSize + 31) >> 5 << 5; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，32对齐
                } else {
                    subMSizeAlign = (runInfo.s1RealSize + 15) >> 4 << 4; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，16对齐
                }

                FaL1Tensor<INPUT_T, L1Format::NZ> dstTensor {
                    .tensor = mm1ATensor,
                    .rowCount = static_cast<uint32_t>(subMSizeAlign)
                };
                GmCoord gmCoord {
                    .bIdx = static_cast<uint32_t>(runInfo.boIdx),
                    .n2Idx = static_cast<uint32_t>(runInfo.n2oIdx),
                    .gS1Idx = static_cast<uint32_t>(runInfo.gS1Idx),
                    .dIdx = 0,
                    .gS1DealSize = static_cast<uint32_t>(runInfo.s1RealSize),
                    .dDealSize = static_cast<uint32_t>(constInfo.dSize)
                };
                copyQueryGmToL1(dstTensor, this->queryGm, gmCoord);
                if constexpr (hasRope) {
                    dstTensor.tensor = mm1ATensor[subMSizeAlign * constInfo.dSize];
                    gmCoord.dDealSize = (uint32_t)constInfo.dSizeRope;
                    copyQueryGmToL1(dstTensor, this->queryRopeGm, gmCoord);
                }
            } else {
                if constexpr (layout == LayOutTypeEnum::LAYOUT_NTD) {
                    uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
                         coordInfo[runInfo.taskIdMod3].s1Coord, 0);
                    CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
                        constInfo.mm1Ka);
                } else {
                    CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[runInfo.queryOffset], runInfo.s1RealSize, constInfo.dSize,
                        constInfo.mm1Ka);
                }
            }
        } else {
            uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx, coordInfo[runInfo.taskIdMod3].s1Coord, 0);
            CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize, constInfo.mm1Ka);
        }

        if constexpr (hasRope) {
            uint32_t dstNzC0Stride = (runInfo.s1RealSize + 15) >> 4 << 4; // 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数;
            if constexpr (isFp8) {
                dstNzC0Stride = (runInfo.s1RealSize + 31) >> 5 << 5; // fp8场景在L1上M方向32对齐，防止loadL12L0出现地址越界
            }
            uint64_t gmRopeOffset = this->queryRopeGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx,
                runInfo.goIdx, coordInfo[runInfo.taskIdMod3].s1Coord, 0);
            CopyToL1Nd2Nz<INPUT_T>(mm1ATensor[dstNzC0Stride * constInfo.dSize],
                this->queryRopeGm.gmTensor[gmRopeOffset], runInfo.s1RealSize, constInfo.dSizeRope, constInfo.mm1RopeKa);
        }
        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
    } else { // 非s2的第一次循环直接复用Q
        mm1A = l1QBuffers.GetPre();
        // 左矩阵复用时，sinner循环内不需要MTE2同步等待
        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知 // 是否可以省略
    }
    // 加载当前轮的右矩阵到L1
    mm1B = l1KBuffers.Get();
    mm1B.Wait<HardEvent::MTE1_MTE2>(); // 占用
    LocalTensor<INPUT_T> mm1BTensor = mm1B.GetTensor<INPUT_T>();
    if constexpr (isPa) {
        Position startPos;
        startPos.bIdx = runInfo.boIdx;
        startPos.n2Idx = runInfo.n2oIdx;
        if constexpr (isFd) {
            startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                        runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
        } else {
            startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
        }
        startPos.dIdx = 0;
        PAShape shape;
        shape.blockSize = kvCacheBlockSize;
        shape.headNum = constInfo.n2Size;
        shape.headDim = constInfo.dSize;
        shape.actHeadDim = constInfo.dSize;
        shape.maxblockNumPerBatch = maxBlockNumPerBatch;
        shape.copyRowNum = runInfo.s2RealSize;
        if constexpr (isFp8) {
            shape.copyRowNumAlign = (runInfo.s2RealSize + 31) >> 5 << 5;
        } else {
            shape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4;
        }
        GlobalTensor<INPUT_T> mm1BGmTensor = this->keyGm.gmTensor;
        if constexpr (hasRope) {
            PAShape ropeShape = shape;
            ropeShape.headDim = constInfo.dSizeRope;
            ropeShape.actHeadDim = constInfo.dSizeRope;
            uint32_t dstNzC0Stride = shape.copyRowNumAlign;
            LocalTensor<INPUT_T> mm1BRopeTensor = mm1BTensor[dstNzC0Stride * constInfo.dSize];
            GlobalTensor<INPUT_T> mm1BRopeGmTensor = this->keyRopeGm.gmTensor;
            GmCopyInToL1HasRopePA<INPUT_T>(mm1BTensor, mm1BRopeTensor, mm1BGmTensor, mm1BRopeGmTensor, blockTableGm, kvLayout, shape, ropeShape, startPos);
        } else {
            GmCopyInToL1PA<INPUT_T>(mm1BTensor, mm1BGmTensor, blockTableGm, kvLayout, shape, startPos);
        }
    } else {
        if constexpr (enableKVPrefix) {
            if ((runInfo.s2LoopCount + runInfo.s2StartIdx / s2BaseSize) < constInfo.prefixLoopCount) {
                runInfo.prefixOffset = this->keySharedPrefixGm.offsetCalculator.GetOffset(
                    0, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
                CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->keySharedPrefixGm.gmTensor[runInfo.prefixOffset],
                                       runInfo.s2RealSize, constInfo.dSize, constInfo.mm1Kb);
            } else {
                runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
                    coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx,
                    coordInfo[runInfo.taskIdMod3].s2Coord - constInfo.prefixLoopCount * s2BaseSize, 0);
                CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
                                       constInfo.dSize, constInfo.mm1Kb);
            }
        } else {
            runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
                coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
            CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
                                   constInfo.dSize, constInfo.mm1Kb);
        }
        if constexpr (hasRope) {
            uint32_t dstNzC0Stride = (runInfo.s2RealSize + 15) >> 4 << 4; // 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数;
            if constexpr (isFp8) {
                dstNzC0Stride = (runInfo.s2RealSize + 31) >> 5 << 5; // fp8场景在L1上M方向32对齐，防止loadL12L0出现地址越界
            }
            uint64_t gmRopeOffset = this->keyRopeGm.offsetCalculator.GetOffset(runInfo.boIdx,
                runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
            CopyToL1Nd2Nz<INPUT_T>(mm1BTensor[dstNzC0Stride * constInfo.dSize], this->keyRopeGm.gmTensor[gmRopeOffset],
                runInfo.s2RealSize, constInfo.dSizeRope, constInfo.mm1RopeKb);
        }
    }
    mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知

    mm1A.Wait<HardEvent::MTE2_MTE1>(); // 等待L1A
    mm1B.Wait<HardEvent::MTE2_MTE1>(); // 等待L1B

    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
    mm1ResL0C.Wait<HardEvent::FIX_M>(); // 占用
    MMParam param = {(uint32_t)runInfo.s1RealSize,
                     (uint32_t)runInfo.s2RealSize,
                     (uint32_t)(constInfo.dSize + constInfo.dSizeRope), // singleK完整dsize, MatmulK内部会切K
                     0,    // isLeftTranspose
                     1     // isRightTranspose
                    };

    // 这里base M N K不要写死
    if constexpr (s2BaseSize == 256) {
        MatmulN<INPUT_T, INPUT_T, T, 64, 128, 256, ABLayout::MK, ABLayout::KN>(
            mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(),
            mmL0ABuffers, mmL0BBuffers,
            mm1ResL0C.GetTensor<T>(),
            param);
    } else {
        if constexpr (isFp8) {
            MatmulK<INPUT_T, INPUT_T, T, 128, 128, 256, ABLayout::MK, ABLayout::KN>(
                mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(),
                mmL0ABuffers, mmL0BBuffers,
                mm1ResL0C.GetTensor<T>(),
                param);
        } else {
            MatmulK<INPUT_T, INPUT_T, T, 128, 128, 128, ABLayout::MK, ABLayout::KN>(
                mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(),
                mmL0ABuffers, mmL0BBuffers,
                mm1ResL0C.GetTensor<T>(),
                param);
        }
    }
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        mm1A.Set<HardEvent::MTE1_MTE2>();
    }
    mm1B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B
    mm1ResL0C.Set<HardEvent::M_FIX>(); // 通知
    mm1ResL0C.Wait<HardEvent::M_FIX>(); // 等待L0C

    outputBuf.WaitCrossCore();

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C->UB
    fixpipeParams.nSize = (runInfo.s2RealSize + 7) >> 3 << 3; // L0C上的bmm1结果矩阵N方向的size大小；同mmadParams.n；8个元素（32B)对齐
    fixpipeParams.mSize = (runInfo.s1RealSize + 1) >> 1 << 1; // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
    fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16; // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T) //源NZ矩阵中相邻Z排布的起始地址偏移
    fixpipeParams.dstStride = s2BaseSize; // mmResUb上两行之间的间隔，单位：element。 // 128：根据比对dump文件得到，ND方案(S1 * S2)时脏数据用mask剔除
    fixpipeParams.dualDstCtl = 1; // 双目标模式，按M维度拆分， M / 2 * N写入每个UB，M必须为2的倍数
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;

    if constexpr (isInfer && Q_FORMAT != GmFormat::BNGSD) {
        bool isS1Odd = (constInfo.s1Size % 2) != 0; // GS1合轴时，若s1为奇数且开启双目标模式，扩展M维度对齐g，避免计算中间块
        if (IsGS1Merge(constInfo) && isS1Odd) {
            fixpipeParams.mSize = runInfo.s1RealSize + constInfo.gSize;
        }
    }

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放
    outputBuf.SetCrossCore();
}

/* 针对useDn=true, S1Base=128, S2Base = 128, 128 < D <= 256场景，L1全载，左矩阵驻留 + L0切D + L0Db*/
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1DnSplitK(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    Buffer<BufferType::L1> mm1A;
    Buffer<BufferType::L1> mm1B;
    // 右矩阵复用，S2的第一次循环加载右矩阵
    // 加载右矩阵到L1 ,当前使用全载方式
    if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本快：搬运0
        mm1B = l1QBuffers.Get();
        mm1B.Wait<HardEvent::MTE1_MTE2>(); // 占用
        LocalTensor<INPUT_T> mm1BTensor = mm1B.GetTensor<INPUT_T>();
        if constexpr (isInfer) {
            if (IsGS1Merge(constInfo)) {
                int32_t subMSizeAlign;
                if constexpr (IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                    IsSameType<INPUT_T, hifloat8_t>::value) {
                    subMSizeAlign = (runInfo.s1RealSize + 31) >> 5 << 5; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，32对齐
                } else {
                    subMSizeAlign = (runInfo.s1RealSize + 15) >> 4 << 4; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，16对齐
                }

                FaL1Tensor<INPUT_T, L1Format::NZ> dstTensor {
                    .tensor = mm1BTensor,
                    .rowCount = static_cast<uint32_t>(subMSizeAlign)
                };
                GmCoord gmCoord {
                    .bIdx = static_cast<uint32_t>(runInfo.boIdx),
                    .n2Idx = static_cast<uint32_t>(runInfo.n2oIdx),
                    .gS1Idx = static_cast<uint32_t>(runInfo.gS1Idx),
                    .dIdx = 0,
                    .gS1DealSize = static_cast<uint32_t>(runInfo.s1RealSize),
                    .dDealSize = static_cast<uint32_t>(constInfo.dSize)
                };
                copyQueryGmToL1(dstTensor, this->queryGm, gmCoord);
            } else {
                uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
                    coordInfo[runInfo.taskIdMod3].s1Coord, 0);
                if constexpr (layout == LayOutTypeEnum::LAYOUT_NTD) {
                    CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
                        constInfo.mm1Ka);
                } else {
                    CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->queryGm.gmTensor[runInfo.queryOffset], runInfo.s1RealSize, constInfo.dSize,
                    constInfo.mm1Ka);
                }
            }
        } else {
            uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
                coordInfo[runInfo.taskIdMod3].s1Coord, 0);
            CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
                constInfo.mm1Ka);
        }
        mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知
    } else { // 非s2的第一次循环直接复用Q
        mm1B = l1QBuffers.GetPre();
        // 左矩阵复用时，sinner循环内不需要MTE2同步等待
        mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知 // 是否可以省略
    }

    // 加载当前轮的左矩阵到L1
    mm1A = l1KBuffers.Get();
    mm1A.Wait<HardEvent::MTE1_MTE2>(); // 占用
    LocalTensor<INPUT_T> mm1ATensor = mm1A.GetTensor<INPUT_T>();
    if constexpr (isPa) {
        Position startPos;
        startPos.bIdx = runInfo.boIdx;
        startPos.n2Idx = runInfo.n2oIdx;
        if constexpr (isFd) {
            startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                        runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
        } else {
            startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
        }
        startPos.dIdx = 0;
        PAShape shape;
        shape.blockSize = kvCacheBlockSize;
        shape.headNum = constInfo.n2Size;
        shape.headDim = constInfo.dSize;
        shape.actHeadDim = constInfo.dSize;
        shape.maxblockNumPerBatch = maxBlockNumPerBatch;
        shape.copyRowNum = runInfo.s2RealSize;
        shape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4;
        GlobalTensor<INPUT_T> mm1AGmTensor = GetKeyGm(runInfo, constInfo);
        GmCopyInToL1PA<INPUT_T>(mm1ATensor, mm1AGmTensor, blockTableGm, kvLayout, shape, startPos);
    } else {
        runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx,
            coordInfo[runInfo.taskIdMod3].s2Coord, 0);
        CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
            constInfo.dSize, constInfo.mm1Kb);
    }
    mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知

    mm1A.Wait<HardEvent::MTE2_MTE1>(); // 等待L1A
    mm1B.Wait<HardEvent::MTE2_MTE1>(); // 等待L1B

    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
    mm1ResL0C.Wait<HardEvent::FIX_M>(); // 占用
    MMParam param = {(uint32_t)runInfo.s2RealSize,
                     (uint32_t)runInfo.s1RealSize,
                     (uint32_t)(constInfo.dSize), // singleK完整dsize, MatmulK内部会切K
                     0,    // isLeftTranspose
                     1     // isRightTranspose
                    };

    // 这里base M N K不要写死
    MatmulK<INPUT_T, INPUT_T, T, 128, 128, 128, ABLayout::MK, ABLayout::KN>(
        mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(),
        mmL0ABuffers, mmL0BBuffers,
        mm1ResL0C.GetTensor<T>(),
        param);

    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        mm1B.Set<HardEvent::MTE1_MTE2>(); // 释放L1Q
    }
    mm1A.Set<HardEvent::MTE1_MTE2>(); // 释放L1K

    mm1ResL0C.Set<HardEvent::M_FIX>(); // 通知
    mm1ResL0C.Wait<HardEvent::M_FIX>(); //等待L0C

    outputBuf.WaitCrossCore();

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB
    fixpipeParams.nSize = (runInfo.s1RealSize + 31) >> 5 << 5; // L0C上的bmm1结果矩阵N方向的size大小; 同mmadParams.n; 为什么要8个元素对齐(32B对齐) // 128
    fixpipeParams.mSize = runInfo.s2RealSize; // 有效数据不足16行，只需要输出部分行即可; L0C上的bmm1结果矩阵M方向的size大小(必须为偶数) // 128
    fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔(前面一个数据块的头与后面数据块的头的间隔), 单位为16*sizeof(T) // 源Nz矩阵中相邻大Z排布的起始地址偏移
    fixpipeParams.dstStride = fixpipeParams.nSize / 2; // mmResUb上两行之间的间隔，单位：element。 // 128:根据比对dump文件得到, ND方案(S1*S2)时脏数据用mask剔除
    fixpipeParams.dualDstCtl = 2; // 双目标模式，按M维度拆分，M / 2 * N写入每个UB, M必须为2的倍数
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    if constexpr (isH3FastPath) {
        if (unlikely(runInfo.s2LoopCount == 0)) {
            int64_t s1BlockCnt = CeilDiv(constInfo.s1Size, FP8_QUANT_BLOCK_SIZE);
            int64_t deScaleQOffset = runInfo.boIdx * constInfo.n2G * s1BlockCnt +
                runInfo.n2oIdx * constInfo.gSize * s1BlockCnt +
                runInfo.goIdx * s1BlockCnt + runInfo.s1oIdx;
            this->curDeScaleQ = this->deScaleQGm.GetValue(deScaleQOffset);
        }
        int64_t s2BlockCnt = CeilDiv(constInfo.s2Size, (int64_t)256);
        int64_t deScaleKOffset = runInfo.boIdx * constInfo.n2Size * s2BlockCnt +
            runInfo.n2oIdx * s2BlockCnt + (runInfo.s2StartIdx >> 8) + runInfo.s2LoopCount;
        float deqScalarVal = constInfo.scaleValue *
            this->curDeScaleQ * this->deScaleKGm.GetValue(deScaleKOffset);
        uint32_t halfN = fixpipeParams.nSize >> 1;
        fixpipeParams.nSize = halfN;
        fixpipeParams.dualDstCtl = 0; // dav-3510 requires dualDstCtl==0 whenever quantPre!=NoQuant
        fixpipeParams.quantPre = QuantMode_t::QF322F16_PRE;
        fixpipeParams.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deqScalarVal));
        fixpipeParams.subBlockId = 0;
        Fixpipe<half, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<half>(), mm1ResL0C.GetTensor<T>(), fixpipeParams);
        fixpipeParams.subBlockId = 1;
        Fixpipe<half, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<half>(),
            mm1ResL0C.GetTensor<T>()[fixpipeParams.srcStride * halfN], fixpipeParams);
    } else {
        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    }

    mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放L0C
    outputBuf.SetCrossCore();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1Nz(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
#ifdef H3_M5_MXFP4_BMM1
    // M5 / M5.2: Optional 1-Block Prefix-HiFP8 (blk_idx == 0) + MXFP4_E2M1 (blk_idx >= 1, hardware mad_mx)
    Buffer<BufferType::L1> mm1A;
    Buffer<BufferType::L1> mm1B;

    const uint32_t mReal = static_cast<uint32_t>(runInfo.s1RealSize);
    const uint32_t mA16 = (mReal + 15U) >> 4 << 4;
    const uint8_t mStep = static_cast<uint8_t>(mA16 >> 4);
    const uint32_t s2Real = static_cast<uint32_t>(runInfo.s2RealSize);

    // M5.2 1-Block Prefix-HiFP8: compute block 0 (cols 0..min(512,S2)-1) in HiFP8 to protect attention sinks
    if (this->usePrefixHif8 && unlikely(runInfo.s2LoopCount == 0)) {
        mm1A = l1QBuffers.Get();
        mm1A.Wait<HardEvent::MTE1_MTE2>();
        LocalTensor<hifloat8_t> mm1ATensor = mm1A.GetTensor<hifloat8_t>();
        uint64_t qElemOffset = this->queryGm.offsetCalculator.GetOffset(
            runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx, coordInfo[runInfo.taskIdMod3].s1Coord, 0);
        CopyToL1Nd2Nz<hifloat8_t>(mm1ATensor, this->qPrefHif8Gm[qElemOffset],
            runInfo.s1RealSize, constInfo.dSize, constInfo.mm1Ka);
        mm1A.Set<HardEvent::MTE2_MTE1>();

        // Preserve runInfo.keyOffset in 128-elem units so IterateBmm2Nz V_hif8 reads exact offset!
        runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
            coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);

        const int64_t pfS2 = (constInfo.s2Size > 512) ? 512 : constInfo.s2Size;
        const uint64_t kPrefOffset = static_cast<uint64_t>(
            (coordInfo[runInfo.taskIdMod3].curBIdx * constInfo.n2Size + runInfo.n2oIdx) * pfS2 * constInfo.dSize);
        const int64_t l1BOffset = s2SplitSize * constInfo.dSize;
        const int64_t gmSplitOffset = s2SplitSize * constInfo.mm1Kb;

        mm1B = l1KBuffers.Get();
        mm1B.Wait<HardEvent::MTE1_MTE2>();
        LocalTensor<hifloat8_t> mm1BTensor = mm1B.GetTensor<hifloat8_t>();
        if (s2Real > s2SplitSize) {
            CopyToL1Nd2Nz<hifloat8_t>(mm1BTensor, this->kPrefHif8Gm[kPrefOffset],
                s2SplitSize, constInfo.dSize, constInfo.mm1Kb);
            CopyToL1Nd2Nz<hifloat8_t>(mm1BTensor[l1BOffset], this->kPrefHif8Gm[kPrefOffset + gmSplitOffset],
                s2Real - s2SplitSize, constInfo.dSize, constInfo.mm1Kb);
        } else {
            CopyToL1Nd2Nz<hifloat8_t>(mm1BTensor, this->kPrefHif8Gm[kPrefOffset],
                s2Real, constInfo.dSize, constInfo.mm1Kb);
        }
        mm1B.Set<HardEvent::MTE2_MTE1>();

        mm1A.Wait<HardEvent::MTE2_MTE1>();
        mm1B.Wait<HardEvent::MTE2_MTE1>();

        const int64_t s1BlockCnt = CeilDivision(constInfo.s1Size, 128);
        const int64_t deqQOff = runInfo.boIdx * constInfo.n2G * s1BlockCnt +
            runInfo.n2oIdx * constInfo.gSize * s1BlockCnt + runInfo.goIdx * s1BlockCnt + runInfo.s1oIdx;
        const float dqQ = this->deqQPrefGm.GetValue(deqQOff);
        const int64_t pfKBlocks = (pfS2 > 256) ? 2 : 1;
        const int64_t deqKOff = (coordInfo[runInfo.taskIdMod3].curBIdx * constInfo.n2Size + runInfo.n2oIdx) * pfKBlocks;
        float deScaleTile1 = constInfo.scaleValue * dqQ * this->deqKPrefGm.GetValue(deqKOff);
        float deScaleTile2 = (s2Real > s2SplitSize)
            ? (constInfo.scaleValue * dqQ * this->deqKPrefGm.GetValue(deqKOff + 1))
            : deScaleTile1;

        const uint32_t nLoop = (s2Real + 255U) >> 8;
        for (uint32_t n = 0; n < nLoop; n++) {
            Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
            mm1ResL0C.Wait<HardEvent::FIX_M>();
            uint32_t s2LoopSize = (s2Real > s2SplitSize) ? ((n == 0) ? s2SplitSize : (s2Real - s2SplitSize)) : s2Real;
            MMParam param = {mReal, s2LoopSize, static_cast<uint32_t>(constInfo.dSize), 0, 1};
            MatmulFull<hifloat8_t, hifloat8_t, T, 128, 256, 128, ABLayout::MK, ABLayout::KN>(
                mm1ATensor, mm1BTensor[l1BOffset * n],
                mmL0ABuffers, mmL0BBuffers, mm1ResL0C.GetTensor<T>(), param);

            if (n == (nLoop - 1)) {
                mm1A.Set<HardEvent::MTE1_MTE2>(); // Always release HiFP8 Q so s2LoopCount==1 loads MXFP4 Q!
                mm1B.Set<HardEvent::MTE1_MTE2>();
            }

            mm1ResL0C.Set<HardEvent::M_FIX>();
            mm1ResL0C.Wait<HardEvent::M_FIX>();
            if (n == 0) {
                outputBuf.WaitCrossCore<true>();
            }

            const uint32_t s1A16 = mA16;
            const uint32_t s1A32 = (mReal + 31U) >> 5 << 5;
            const uint32_t halfM = s1A32 >> 1;
            const uint32_t m1Size = (s1A16 > halfM) ? (s1A16 - halfM) : 0;
            const float curDs = (n == 0) ? deScaleTile1 : deScaleTile2;
            const uint64_t dsBits = static_cast<uint64_t>(*reinterpret_cast<const uint32_t *>(&curDs));

            FixpipeParamsC310<CO2Layout::NZ> fixpipeParamsVec0;
            fixpipeParamsVec0.nSize = (s2LoopSize + 15U) >> 4 << 4;
            fixpipeParamsVec0.mSize = halfM;
            fixpipeParamsVec0.srcStride = s1A16;
            fixpipeParamsVec0.dstStride = (s1BaseSize >> 1) * 16;
            fixpipeParamsVec0.dualDstCtl = 0;
            fixpipeParamsVec0.unitFlag = 0;
            fixpipeParamsVec0.quantPre = QuantMode_t::QF322F16_PRE;
            fixpipeParamsVec0.deqScalar = dsBits;
            fixpipeParamsVec0.subBlockId = 0;
            Fixpipe<half, T, FA_CFG_NZ_UB>(outputBuf.template GetTensor<half>()[256 * (s1BaseSize >> 1) * n],
                                            mm1ResL0C.GetTensor<T>(), fixpipeParamsVec0);
            if (m1Size > 0) {
                FixpipeParamsC310<CO2Layout::NZ> fixpipeParamsVec1 = fixpipeParamsVec0;
                fixpipeParamsVec1.mSize = m1Size;
                fixpipeParamsVec1.subBlockId = 1;
                Fixpipe<half, T, FA_CFG_NZ_UB>(outputBuf.template GetTensor<half>()[256 * (s1BaseSize >> 1) * n],
                                                mm1ResL0C.GetTensor<T>()[halfM * 16], fixpipeParamsVec1);
            }
            mm1ResL0C.Set<HardEvent::FIX_M>();
        }
        outputBuf.SetCrossCore();
        return;
    }

    constexpr uint32_t kBytes = 64U;    // D=128 FP4 = 64 bytes
    constexpr uint32_t kScaleH = 2U;    // D/32=4 E8M0 bytes = 2 half pairs
    constexpr uint8_t kStep = 2U;       // D/64=2 C0 blocks

    const bool needLoadQ = (!this->usePrefixHif8 && unlikely(runInfo.s2LoopCount == 0)) ||
                           (this->usePrefixHif8 && unlikely(runInfo.s2LoopCount == 1));
    if (needLoadQ) {
        mm1A = l1QBuffers.Get();
        mm1A.Wait<HardEvent::MTE1_MTE2>();
        LocalTensor<uint8_t> mm1ABytes = mm1A.GetTensor<uint8_t>();
        LocalTensor<fp4x2_e2m1_t> l1QData = mm1ABytes.ReinterpretCast<fp4x2_e2m1_t>();
        LocalTensor<half> l1QScaleH = mm1ABytes[8192].ReinterpretCast<half>();

        uint64_t qElemOffset = this->queryGm.offsetCalculator.GetOffset(
            runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx, coordInfo[runInfo.taskIdMod3].s1Coord, 0);
        uint64_t qFp4Offset = qElemOffset >> 1;
        uint64_t qScaleHalfOffset = qElemOffset >> 6;

        GlobalTensor<fp4x2_e2m1_t> qFp4Gm;
        qFp4Gm.SetGlobalBuffer((__gm__ fp4x2_e2m1_t *)(
            (const __gm__ uint8_t *)(this->queryGm.gmTensor.GetPhyAddr()) + qFp4Offset));
        Nd2NzParams pQ;
        pQ.ndNum = 1;
        pQ.nValue = mReal;
        pQ.dValue = kBytes;
        pQ.srcNdMatrixStride = 0;
        pQ.srcDValue = kBytes;
        pQ.dstNzC0Stride = mA16;
        pQ.dstNzNStride = 1;
        pQ.dstNzMatrixStride = 0;
        DataCopy(l1QData, qFp4Gm, pQ);

        GlobalTensor<half> qScaleGmH;
        qScaleGmH.SetGlobalBuffer((__gm__ half *)(this->deScaleQGm.GetPhyAddr()));
        Dn2NzParams psQ;
        psQ.dnNum = 1;
        psQ.dValue = mReal;
        psQ.nValue = kScaleH;
        psQ.srcDnMatrixStride = 0;
        psQ.srcDValue = kScaleH;
        psQ.dstNzC0Stride = kScaleH;
        psQ.dstNzNStride = 1;
        psQ.dstNzMatrixStride = 0;
        DataCopy(l1QScaleH, qScaleGmH[qScaleHalfOffset], psQ);

        mm1A.Set<HardEvent::MTE2_MTE1>();
    } else {
        mm1A = l1QBuffers.GetPre();
        mm1A.Set<HardEvent::MTE2_MTE1>();
    }

    mm1B = l1KBuffers.Get();
    mm1B.Wait<HardEvent::MTE1_MTE2>();
    LocalTensor<uint8_t> mm1BBytes = mm1B.GetTensor<uint8_t>();
    LocalTensor<fp4x2_e2m1_t> l1KData0 = mm1BBytes.ReinterpretCast<fp4x2_e2m1_t>();
    LocalTensor<fp4x2_e2m1_t> l1KData1 = mm1BBytes[16384].ReinterpretCast<fp4x2_e2m1_t>();
    LocalTensor<half> l1KScale0H = mm1BBytes[32768].ReinterpretCast<half>();
    LocalTensor<half> l1KScale1H = mm1BBytes[33792].ReinterpretCast<half>();

    // Preserve runInfo.keyOffset in 128-elem units so IterateBmm2Nz V_hif8 reads exact offset!
    runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
        coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
    uint64_t kFp4Offset = runInfo.keyOffset >> 1;
    uint64_t kScaleHalfOffset = runInfo.keyOffset >> 6;

    const __gm__ uint8_t *kBasePtr = (const __gm__ uint8_t *)(this->keyGm.gmTensor.GetPhyAddr());
    GlobalTensor<fp4x2_e2m1_t> kFp4Gm0;
    kFp4Gm0.SetGlobalBuffer((__gm__ fp4x2_e2m1_t *)(kBasePtr + kFp4Offset));
    GlobalTensor<half> kScaleGmH;
    kScaleGmH.SetGlobalBuffer((__gm__ half *)(this->deScaleKGm.GetPhyAddr()));

    const uint32_t n0 = (s2Real > s2SplitSize) ? s2SplitSize : s2Real;
    const uint32_t n0A16 = (n0 + 15U) >> 4 << 4;

    Nd2NzParams pK0;
    pK0.ndNum = 1;
    pK0.nValue = n0;
    pK0.dValue = kBytes;
    pK0.srcNdMatrixStride = 0;
    pK0.srcDValue = kBytes;
    pK0.dstNzC0Stride = n0A16;
    pK0.dstNzNStride = 1;
    pK0.dstNzMatrixStride = 0;
    DataCopy(l1KData0, kFp4Gm0, pK0);

    Dn2NzParams psK0;
    psK0.dnNum = 1;
    psK0.dValue = n0;
    psK0.nValue = kScaleH;
    psK0.srcDnMatrixStride = 0;
    psK0.srcDValue = kScaleH;
    psK0.dstNzC0Stride = kScaleH;
    psK0.dstNzNStride = 1;
    psK0.dstNzMatrixStride = 0;
    DataCopy(l1KScale0H, kScaleGmH[kScaleHalfOffset], psK0);

    if (s2Real > s2SplitSize) {
        const uint32_t n1 = s2Real - s2SplitSize;
        const uint32_t n1A16 = (n1 + 15U) >> 4 << 4;
        GlobalTensor<fp4x2_e2m1_t> kFp4Gm1;
        kFp4Gm1.SetGlobalBuffer((__gm__ fp4x2_e2m1_t *)(
            kBasePtr + kFp4Offset + static_cast<uint64_t>(s2SplitSize) * kBytes));
        Nd2NzParams pK1;
        pK1.ndNum = 1;
        pK1.nValue = n1;
        pK1.dValue = kBytes;
        pK1.srcNdMatrixStride = 0;
        pK1.srcDValue = kBytes;
        pK1.dstNzC0Stride = n1A16;
        pK1.dstNzNStride = 1;
        pK1.dstNzMatrixStride = 0;
        DataCopy(l1KData1, kFp4Gm1, pK1);

        Dn2NzParams psK1;
        psK1.dnNum = 1;
        psK1.dValue = n1;
        psK1.nValue = kScaleH;
        psK1.srcDnMatrixStride = 0;
        psK1.srcDValue = kScaleH;
        psK1.dstNzC0Stride = kScaleH;
        psK1.dstNzNStride = 1;
        psK1.dstNzMatrixStride = 0;
        DataCopy(l1KScale1H, kScaleGmH[kScaleHalfOffset + static_cast<uint64_t>(s2SplitSize) * kScaleH], psK1);
    }

    mm1B.Set<HardEvent::MTE2_MTE1>();
    mm1A.Wait<HardEvent::MTE2_MTE1>();
    mm1B.Wait<HardEvent::MTE2_MTE1>();

    LocalTensor<uint8_t> l1ABytesUse = mm1A.GetTensor<uint8_t>();
    LocalTensor<fp4x2_e2m1_t> l1QDataUse = l1ABytesUse.ReinterpretCast<fp4x2_e2m1_t>();
    LocalTensor<fp8_e8m0_t> l1QScaleUse = l1ABytesUse[8192].ReinterpretCast<fp8_e8m0_t>();
    LocalTensor<fp8_e8m0_t> l1KScale0 = mm1BBytes[32768].ReinterpretCast<fp8_e8m0_t>();
    LocalTensor<fp8_e8m0_t> l1KScale1 = mm1BBytes[33792].ReinterpretCast<fp8_e8m0_t>();

    float deScaleValue = constInfo.scaleValue;
    uint64_t deScaleBits = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deScaleValue));

    uint32_t nLoop = (s2Real + 255U) >> 8;
    for (uint32_t n = 0; n < nLoop; n++) {
        Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
        mm1ResL0C.Wait<HardEvent::FIX_M>();
        uint32_t s2LoopSize = (s2Real > s2SplitSize) ? ((n == 0) ? s2SplitSize : (s2Real - s2SplitSize)) : s2Real;
        uint32_t nA16 = (s2LoopSize + 15U) >> 4 << 4;
        uint8_t nStep = static_cast<uint8_t>(nA16 >> 4);

        Buffer<BufferType::L0A> l0aBuffer = mmL0ABuffers.Get();
        l0aBuffer.template Wait<HardEvent::M_MTE1>();
        LocalTensor<fp4x2_e2m1_t> l0ATensor = l0aBuffer.template GetTensor<fp4x2_e2m1_t>();
        LoadData2DParamsV2 ldA;
        ldA.mStartPosition = 0;
        ldA.kStartPosition = 0;
        ldA.mStep = mStep;
        ldA.kStep = kStep;
        ldA.srcStride = mStep;
        ldA.dstStride = mStep;
        ldA.ifTranspose = false;
        LoadData2DMxParams ldAMx;
        ldAMx.xStartPosition = 0;
        ldAMx.yStartPosition = 0;
        ldAMx.xStep = mStep;
        ldAMx.yStep = kStep;
        ldAMx.srcStride = kScaleH;
        ldAMx.dstStride = kStep;
        LoadData(l0ATensor, l1QDataUse, l1QScaleUse, ldA, ldAMx);
        l0aBuffer.template Set<HardEvent::MTE1_M>();

        Buffer<BufferType::L0B> l0bBuffer = mmL0BBuffers.Get();
        l0bBuffer.template Wait<HardEvent::M_MTE1>();
        LocalTensor<fp4x2_e2m1_t> l0BTensor = l0bBuffer.template GetTensor<fp4x2_e2m1_t>();
        LoadData2DParamsV2 ldB;
        ldB.mStartPosition = 0;
        ldB.kStartPosition = 0;
        ldB.mStep = nStep;
        ldB.kStep = kStep;
        ldB.srcStride = nStep;
        ldB.dstStride = nStep;
        ldB.ifTranspose = false;
        LoadData2DMxParams ldBMx;
        ldBMx.xStartPosition = 0;
        ldBMx.yStartPosition = 0;
        ldBMx.xStep = nStep;
        ldBMx.yStep = kStep;
        ldBMx.srcStride = kScaleH;
        ldBMx.dstStride = kStep;
        if (n == 0) {
            LoadData(l0BTensor, l1KData0, l1KScale0, ldB, ldBMx);
        } else {
            LoadData(l0BTensor, l1KData1, l1KScale1, ldB, ldBMx);
        }
        l0bBuffer.template Set<HardEvent::MTE1_M>();

        l0aBuffer.template Wait<HardEvent::MTE1_M>();
        l0bBuffer.template Wait<HardEvent::MTE1_M>();

        MmadParams mmParams;
        mmParams.m = (mReal == 1U) ? 16U : mReal;
        mmParams.n = s2LoopSize;
        mmParams.k = 128U;
        mmParams.cmatrixInitVal = true;
        mmParams.cmatrixSource = false;
        mmParams.unitFlag = 0;
        Mmad(mm1ResL0C.GetTensor<T>(), l0ATensor, l0BTensor, mmParams);

        l0aBuffer.template Set<HardEvent::M_MTE1>();
        l0bBuffer.template Set<HardEvent::M_MTE1>();

        if (n == (nLoop - 1)) {
            if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
                mm1A.Set<HardEvent::MTE1_MTE2>();
            }
            mm1B.Set<HardEvent::MTE1_MTE2>();
        }

        mm1ResL0C.Set<HardEvent::M_FIX>();
        mm1ResL0C.Wait<HardEvent::M_FIX>();

        if (n == 0) {
            outputBuf.WaitCrossCore<true>();
        }

        uint32_t s1A16 = mA16;
        uint32_t s1A32 = (mReal + 31U) >> 5 << 5;
        uint32_t halfM = s1A32 >> 1;
        uint32_t m1Size = (s1A16 > halfM) ? (s1A16 - halfM) : 0;

        FixpipeParamsC310<CO2Layout::NZ> fixpipeParamsVec0;
        fixpipeParamsVec0.nSize = nA16;
        fixpipeParamsVec0.mSize = halfM;
        fixpipeParamsVec0.srcStride = s1A16;
        fixpipeParamsVec0.dstStride = (s1BaseSize >> 1) * 16;
        fixpipeParamsVec0.dualDstCtl = 0;
        fixpipeParamsVec0.unitFlag = 0;
        fixpipeParamsVec0.quantPre = QuantMode_t::QF322F16_PRE;
        fixpipeParamsVec0.deqScalar = deScaleBits;
        fixpipeParamsVec0.subBlockId = 0;
        Fixpipe<half, T, FA_CFG_NZ_UB>(outputBuf.template GetTensor<half>()[256 * (s1BaseSize >> 1) * n],
                                        mm1ResL0C.GetTensor<T>(), fixpipeParamsVec0);

        if (m1Size > 0) {
            FixpipeParamsC310<CO2Layout::NZ> fixpipeParamsVec1;
            fixpipeParamsVec1.nSize = nA16;
            fixpipeParamsVec1.mSize = m1Size;
            fixpipeParamsVec1.srcStride = s1A16;
            fixpipeParamsVec1.dstStride = (s1BaseSize >> 1) * 16;
            fixpipeParamsVec1.dualDstCtl = 0;
            fixpipeParamsVec1.unitFlag = 0;
            fixpipeParamsVec1.quantPre = QuantMode_t::QF322F16_PRE;
            fixpipeParamsVec1.deqScalar = deScaleBits;
            fixpipeParamsVec1.subBlockId = 1;
            Fixpipe<half, T, FA_CFG_NZ_UB>(outputBuf.template GetTensor<half>()[256 * (s1BaseSize >> 1) * n],
                                            mm1ResL0C.GetTensor<T>()[halfM * 16], fixpipeParamsVec1);
        }

        mm1ResL0C.Set<HardEvent::FIX_M>();
    }
    outputBuf.SetCrossCore();
    return;
#else
    // 计算key的offset
    Buffer<BufferType::L1> mm1A;
    Buffer<BufferType::L1> mm1B;
    // 左矩阵复用，S2的第一次循环加载左矩阵
    // 加载左矩阵到L1 ,当前使用全载方式
    if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本块：搬运Q
        mm1A = l1QBuffers.Get();
        mm1A.Wait<HardEvent::MTE1_MTE2>(); // 占用L1A
        LocalTensor<INPUT_T> mm1ATensor = mm1A.GetTensor<INPUT_T>();

        uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
            coordInfo[runInfo.taskIdMod3].s1Coord, 0);
        CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
            constInfo.mm1Ka);
        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
    } else { // 非S2的第一次循环直接复用Q
        mm1A = l1QBuffers.GetPre();
        // 左矩阵复用时，sinner循环内不需要MTE2同步等待
        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
    }

    // 加载当前轮的右矩阵到L1
    int64_t L1Boffset = s2SplitSize * constInfo.dSize;
    int64_t gmSplitOffset = s2SplitSize * constInfo.mm1Kb;
    mm1B = l1KBuffers.Get();
    mm1B.Wait<HardEvent::MTE1_MTE2>(); // 占用L1B
    LocalTensor<INPUT_T> mm1BTensor = mm1B.GetTensor<INPUT_T>();

    runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
        coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
    if (runInfo.s2RealSize > s2SplitSize) {
        CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], 256,
                                constInfo.dSize, constInfo.mm1Kb);
        CopyToL1Nd2Nz<INPUT_T>(mm1BTensor[L1Boffset], GetKeyGm(runInfo, constInfo)[runInfo.keyOffset + gmSplitOffset],
                                runInfo.s2RealSize - 256, constInfo.dSize, constInfo.mm1Kb);
    } else {
        CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
                                constInfo.dSize, constInfo.mm1Kb);
    }

    mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知

    mm1A.Wait<HardEvent::MTE2_MTE1>(); // 等待L1A
    mm1B.Wait<HardEvent::MTE2_MTE1>(); // 等待L1B


    float deScaleValueTile1 = 1.0f;
    float deScaleValueTile2 = 1.0f;
    if constexpr (isFp8) {
        int64_t deScaleQOffset = 0;
        int64_t deScaleKvOffset = 0;
        if (unlikely(runInfo.s2LoopCount == 0)) {
            int64_t s1BlockCnt = CeilDivision(constInfo.s1Size, 128);
            deScaleQOffset = runInfo.boIdx * constInfo.n2G * s1BlockCnt +
                             runInfo.n2oIdx * constInfo.gSize * s1BlockCnt +
                             runInfo.goIdx * s1BlockCnt + runInfo.s1oIdx;
            this->curDeScaleQ = this->deScaleQGm.GetValue(deScaleQOffset);
        }
        int64_t s2BlockCnt = CeilDivision(constInfo.s2Size, 256);
        runInfo.deScaleKvOffset = runInfo.boIdx * constInfo.n2Size * s2BlockCnt +
                                runInfo.n2oIdx * s2BlockCnt +
                                (runInfo.s2StartIdx >> 8) + (runInfo.s2LoopCount * 2);
        deScaleKvOffset = runInfo.deScaleKvOffset;
        float deScaleKValue = this->deScaleKGm.GetValue(deScaleKvOffset);
        deScaleValueTile1 = constInfo.scaleValue * this->curDeScaleQ * deScaleKValue;
        if (runInfo.s2RealSize > 256) {
            deScaleValueTile2 = constInfo.scaleValue * this->curDeScaleQ * this->deScaleKGm.GetValue(deScaleKvOffset + 1);
        }
    }

    uint32_t nLoop = (runInfo.s2RealSize + 255) >> 8;
    for (int n = 0; n < nLoop; n++) {
        Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
        mm1ResL0C.Wait<HardEvent::FIX_M>(); // 占用
        uint32_t s2LoopSize;
        if (runInfo.s2RealSize > s2SplitSize) {
            s2LoopSize = (n == 0) ? s2SplitSize : (runInfo.s2RealSize - s2SplitSize);
        } else {
            s2LoopSize = runInfo.s2RealSize;
        }
        MMParam param = {(uint32_t)runInfo.s1RealSize,  // singleM
                            (uint32_t)s2LoopSize,  // singleN
                            (uint32_t)(constInfo.dSize), // singleK
                            0,    // isLeftTranspose
                            1,    // isRightTranspose
        };
        MatmulFull<INPUT_T, INPUT_T, T, 128, 256, 128, ABLayout::MK, ABLayout::KN>(
            mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>()[L1Boffset * n],
            mmL0ABuffers, mmL0BBuffers,
            mm1ResL0C.GetTensor<T>(),
            param);

        if (n == (nLoop - 1)) {
            if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
                mm1A.Set<HardEvent::MTE1_MTE2>(); // 释放L1A
            }
            mm1B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B
        }


        mm1ResL0C.Set<HardEvent::M_FIX>(); // 通知
        mm1ResL0C.Wait<HardEvent::M_FIX>(); //等待L0C

        if (n == 0) {
            outputBuf.WaitCrossCore<true>();
        }

        // s2 = 512 nSize = s2/2 NZ2NZ (16-aligned mSize/nSize for arbitrary unaligned S1/S2)
        uint32_t s1A16 = ((uint32_t)runInfo.s1RealSize + 15) >> 4 << 4;
        uint32_t s1A32 = ((uint32_t)runInfo.s1RealSize + 31) >> 5 << 5;
        uint32_t halfM = s1A32 >> 1;
        uint32_t m1Size = (s1A16 > halfM) ? (s1A16 - halfM) : 0;

        FixpipeParamsC310<CO2Layout::NZ> fixpipeParamsVec0; // L0C->UB
        fixpipeParamsVec0.nSize = (s2LoopSize + 15) >> 4 << 4;
        fixpipeParamsVec0.mSize = halfM;
        fixpipeParamsVec0.srcStride = s1A16;
        fixpipeParamsVec0.dstStride = (s1BaseSize >> 1) * 16;
        fixpipeParamsVec0.dualDstCtl = 0;
        fixpipeParamsVec0.unitFlag = 0;
        fixpipeParamsVec0.quantPre = QuantMode_t::QF322F16_PRE;

        FixpipeParamsC310<CO2Layout::NZ> fixpipeParamsVec1; // L0C->UB
        fixpipeParamsVec1.nSize = (s2LoopSize + 15) >> 4 << 4;
        fixpipeParamsVec1.mSize = m1Size;
        fixpipeParamsVec1.srcStride = s1A16;
        fixpipeParamsVec1.dstStride = (s1BaseSize >> 1) * 16;
        fixpipeParamsVec1.dualDstCtl = 0;
        fixpipeParamsVec1.unitFlag = 0;
        fixpipeParamsVec1.quantPre = QuantMode_t::QF322F16_PRE;

        if (n == 0) {
            fixpipeParamsVec0.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deScaleValueTile1));
            fixpipeParamsVec1.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deScaleValueTile1));
        } else {
            fixpipeParamsVec0.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deScaleValueTile2));
            fixpipeParamsVec1.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deScaleValueTile2));
        }

        // 搬VEC0
        fixpipeParamsVec0.subBlockId = 0;
        Fixpipe<half, T, FA_CFG_NZ_UB>(outputBuf.template GetTensor<half>()[256 * (s1BaseSize >> 1) * n],
                                        mm1ResL0C.GetTensor<T>(), fixpipeParamsVec0);

        // 搬VEC1 (skip when s1RealSize <= 16 where subBlock 1 has 0 rows)
        if (m1Size > 0) {
            fixpipeParamsVec1.subBlockId = 1;
            Fixpipe<half, T, FA_CFG_NZ_UB>(outputBuf.template GetTensor<half>()[256 * (s1BaseSize >> 1) * n],
                                            mm1ResL0C.GetTensor<T>()[halfM * 16], fixpipeParamsVec1);
        }

        mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放L0C
    }
    outputBuf.SetCrossCore();
#endif
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm2Nz(mm2ResPos &outputBuf,
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
#ifdef H3_M6_DUAL_MXFP4
    // M6: blk_idx==0 -> 1-Block Prefix-HiFP8 BMM2; blk_idx>=1 -> MXFP4_E2M1 (P_fp4 x V^T_fp4 via mad_mx, K=256x2)
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> mm2A = inputBuf.Get();
    Buffer<BufferType::L1> mm2B = l1VBuffers.Get();
    mm2A.WaitCrossCore();
    mm2B.Wait<HardEvent::MTE1_MTE2>();

    const uint32_t s1A32 = (static_cast<uint32_t>(runInfo.s1RealSize) + 31U) >> 5 << 5;
    const uint32_t s2Real = static_cast<uint32_t>(runInfo.s2RealSize);

    Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();

    if (unlikely(runInfo.s2LoopCount == 0)) {
        // Block 0: HiFP8 P_0 [s1A32, pfS2] x HiFP8 V_pref [pfS2, 128]
        LocalTensor<hifloat8_t> mm2BTensor = mm2B.GetTensor<hifloat8_t>();
        const int64_t pfS2 = (constInfo.s2Size > 512) ? 512 : constInfo.s2Size;
        const uint64_t vPrefOffset = static_cast<uint64_t>(
            (coordInfo[runInfo.taskIdMod3].curBIdx * constInfo.n2Size + runInfo.n2oIdx) * pfS2 * constInfo.dSizeV);
        const int64_t l1BOffset = s2SplitSize * constInfo.dSizeV;
        const int64_t gmSplitOffset = s2SplitSize * constInfo.mm2Kb;
        if (s2Real > s2SplitSize) {
            CopyToL1Nd2Nz<hifloat8_t>(mm2BTensor, this->vPrefHif8Gm[vPrefOffset],
                s2SplitSize, constInfo.dSizeV, constInfo.mm2Kb);
            CopyToL1Nd2Nz<hifloat8_t>(mm2BTensor[l1BOffset], this->vPrefHif8Gm[vPrefOffset + gmSplitOffset],
                s2Real - s2SplitSize, constInfo.dSizeV, constInfo.mm2Kb);
        } else {
            CopyToL1Nd2Nz<hifloat8_t>(mm2BTensor, this->vPrefHif8Gm[vPrefOffset],
                s2Real, constInfo.dSizeV, constInfo.mm2Kb);
        }
        mm2B.Set<HardEvent::MTE2_MTE1>();
        mm2ResL0C.Wait<HardEvent::FIX_M>();
        mm2B.Wait<HardEvent::MTE2_MTE1>();

        if (s2Real > s2SplitSize) {
            MMParam param0 = {s1A32, (uint32_t)constInfo.dSizeV, s2SplitSize, false, false, true, true};
            MatmulFull<hifloat8_t, hifloat8_t, T, 128, 128, 256, ABLayout::MK, ABLayout::KN>(
                mm2A.GetTensor<hifloat8_t>(), mm2BTensor, mmL0ABuffers, mmL0BBuffers, mm2ResL0C.GetTensor<T>(), param0);
            MMParam param1 = {s1A32, (uint32_t)constInfo.dSizeV, s2Real - s2SplitSize, false, false, false, false};
            MatmulFull<hifloat8_t, hifloat8_t, T, 128, 128, 256, ABLayout::MK, ABLayout::KN>(
                mm2A.GetTensor<hifloat8_t>()[s1A32 * s2SplitSize], mm2BTensor[l1BOffset],
                mmL0ABuffers, mmL0BBuffers, mm2ResL0C.GetTensor<T>(), param1);
        } else {
            MMParam param0 = {s1A32, (uint32_t)constInfo.dSizeV, s2Real, false, false, true, true};
            MatmulFull<hifloat8_t, hifloat8_t, T, 128, 128, 256, ABLayout::MK, ABLayout::KN>(
                mm2A.GetTensor<hifloat8_t>(), mm2BTensor, mmL0ABuffers, mmL0BBuffers, mm2ResL0C.GetTensor<T>(), param0);
        }
        mm2B.Set<HardEvent::MTE1_MTE2>();
    } else {
        // Block >= 1: Dual MXFP4_E2M1 BMM2 (P_fp4 [s1A32, 256] x V^T_fp4 [128, 256]^T, 1 or 2 chunks accumulated in L0C!)
        LocalTensor<uint8_t> mm2BBytes = mm2B.GetTensor<uint8_t>();
        LocalTensor<fp4x2_e2m1_t> l1VData0 = mm2BBytes.ReinterpretCast<fp4x2_e2m1_t>();
        LocalTensor<fp4x2_e2m1_t> l1VData1 = mm2BBytes[16384].ReinterpretCast<fp4x2_e2m1_t>();
        LocalTensor<half> l1VScale0H = mm2BBytes[32768].ReinterpretCast<half>();
        LocalTensor<half> l1VScale1H = mm2BBytes[33792].ReinterpretCast<half>();

        const int64_t nVBlk256 = (constInfo.s2Size + 255) >> 8;
        const int64_t blk256Idx0 = coordInfo[runInfo.taskIdMod3].s2Coord >> 8;
        const uint64_t headBlkBase = static_cast<uint64_t>(
            (coordInfo[runInfo.taskIdMod3].curBIdx * constInfo.n2Size + runInfo.n2oIdx) * nVBlk256);
        const uint64_t vFp4ByteOff0 = (headBlkBase + static_cast<uint64_t>(blk256Idx0)) * 16384ULL;
        const uint64_t vScaleHalfOff0 = (headBlkBase + static_cast<uint64_t>(blk256Idx0)) * 512ULL;

        const __gm__ uint8_t *vBasePtr = (const __gm__ uint8_t *)(this->valueGm.gmTensor.GetPhyAddr());
        const uint32_t k0 = (s2Real > s2SplitSize) ? s2SplitSize : s2Real;
        const uint32_t k0A64 = (k0 + 63U) >> 6 << 6;
        const uint32_t k0Bytes = k0A64 >> 1;

        GlobalTensor<fp4x2_e2m1_t> vFp4Gm0;
        vFp4Gm0.SetGlobalBuffer((__gm__ fp4x2_e2m1_t *)(vBasePtr + vFp4ByteOff0));
        Nd2NzParams pV0;
        pV0.ndNum = 1;
        pV0.nValue = 128U;
        pV0.dValue = k0Bytes;
        pV0.srcNdMatrixStride = 0;
        pV0.srcDValue = 128U;
        pV0.dstNzC0Stride = 128U;
        pV0.dstNzNStride = 1;
        pV0.dstNzMatrixStride = 0;
        DataCopy(l1VData0, vFp4Gm0, pV0);

        Dn2NzParams psV0;
        psV0.dnNum = 1;
        psV0.dValue = 128U;
        psV0.nValue = 4U;
        psV0.srcDnMatrixStride = 0;
        psV0.srcDValue = 4U;
        psV0.dstNzC0Stride = 4U;
        psV0.dstNzNStride = 1;
        psV0.dstNzMatrixStride = 0;
        DataCopy(l1VScale0H, this->vScaleGmH[vScaleHalfOff0], psV0);

        if (s2Real > s2SplitSize) {
            const uint32_t k1 = s2Real - s2SplitSize;
            const uint32_t k1A64 = (k1 + 63U) >> 6 << 6;
            const uint32_t k1Bytes = k1A64 >> 1;
            GlobalTensor<fp4x2_e2m1_t> vFp4Gm1;
            vFp4Gm1.SetGlobalBuffer((__gm__ fp4x2_e2m1_t *)(vBasePtr + vFp4ByteOff0 + 16384ULL));
            Nd2NzParams pV1 = pV0;
            pV1.dValue = k1Bytes;
            DataCopy(l1VData1, vFp4Gm1, pV1);
            DataCopy(l1VScale1H, this->vScaleGmH[vScaleHalfOff0 + 512ULL], psV0);
        }
        mm2B.Set<HardEvent::MTE2_MTE1>();

        mm2ResL0C.Wait<HardEvent::FIX_M>();
        mm2B.Wait<HardEvent::MTE2_MTE1>();

        LocalTensor<uint8_t> mm2ABytes = mm2A.GetTensor<uint8_t>();
        LocalTensor<fp4x2_e2m1_t> l1PData0 = mm2ABytes.ReinterpretCast<fp4x2_e2m1_t>();
        LocalTensor<fp4x2_e2m1_t> l1PData1 = mm2ABytes[16384].ReinterpretCast<fp4x2_e2m1_t>();
        LocalTensor<fp8_e8m0_t> l1PScale0 = mm2ABytes[32768].ReinterpretCast<fp8_e8m0_t>();
        LocalTensor<fp8_e8m0_t> l1PScale1 = mm2ABytes[33792].ReinterpretCast<fp8_e8m0_t>();
        LocalTensor<fp8_e8m0_t> l1VScale0 = mm2BBytes[32768].ReinterpretCast<fp8_e8m0_t>();
        LocalTensor<fp8_e8m0_t> l1VScale1 = mm2BBytes[33792].ReinterpretCast<fp8_e8m0_t>();

        const uint8_t mStep = static_cast<uint8_t>(s1A32 >> 4);
        constexpr uint8_t nStep = 8U;
        const uint32_t kLoop = (s2Real > s2SplitSize) ? 2U : 1U;

        for (uint32_t kIdx = 0; kIdx < kLoop; ++kIdx) {
            const uint32_t kChunk = (kIdx == 0) ? k0 : (s2Real - s2SplitSize);
            const uint32_t kA64 = (kChunk + 63U) >> 6 << 6;
            const uint8_t kStep = static_cast<uint8_t>(kA64 >> 6);

            Buffer<BufferType::L0A> l0aBuffer = mmL0ABuffers.Get();
            l0aBuffer.template Wait<HardEvent::M_MTE1>();
            LocalTensor<fp4x2_e2m1_t> l0ATensor = l0aBuffer.template GetTensor<fp4x2_e2m1_t>();
            LoadData2DParamsV2 ldA;
            ldA.mStartPosition = 0;
            ldA.kStartPosition = 0;
            ldA.mStep = mStep;
            ldA.kStep = kStep;
            ldA.srcStride = mStep;
            ldA.dstStride = mStep;
            ldA.ifTranspose = false;
            LoadData2DMxParams ldAMx;
            ldAMx.xStartPosition = 0;
            ldAMx.yStartPosition = 0;
            ldAMx.xStep = mStep;
            ldAMx.yStep = kStep;
            ldAMx.srcStride = 4U;
            ldAMx.dstStride = kStep;
            if (kIdx == 0) {
                LoadData(l0ATensor, l1PData0, l1PScale0, ldA, ldAMx);
            } else {
                LoadData(l0ATensor, l1PData1, l1PScale1, ldA, ldAMx);
            }
            l0aBuffer.template Set<HardEvent::MTE1_M>();

            Buffer<BufferType::L0B> l0bBuffer = mmL0BBuffers.Get();
            l0bBuffer.template Wait<HardEvent::M_MTE1>();
            LocalTensor<fp4x2_e2m1_t> l0BTensor = l0bBuffer.template GetTensor<fp4x2_e2m1_t>();
            LoadData2DParamsV2 ldB;
            ldB.mStartPosition = 0;
            ldB.kStartPosition = 0;
            ldB.mStep = nStep;
            ldB.kStep = kStep;
            ldB.srcStride = nStep;
            ldB.dstStride = nStep;
            ldB.ifTranspose = false;
            LoadData2DMxParams ldBMx;
            ldBMx.xStartPosition = 0;
            ldBMx.yStartPosition = 0;
            ldBMx.xStep = nStep;
            ldBMx.yStep = kStep;
            ldBMx.srcStride = 4U;
            ldBMx.dstStride = kStep;
            if (kIdx == 0) {
                LoadData(l0BTensor, l1VData0, l1VScale0, ldB, ldBMx);
            } else {
                LoadData(l0BTensor, l1VData1, l1VScale1, ldB, ldBMx);
            }
            l0bBuffer.template Set<HardEvent::MTE1_M>();

            l0aBuffer.template Wait<HardEvent::MTE1_M>();
            l0bBuffer.template Wait<HardEvent::MTE1_M>();

            MmadParams mmParams;
            mmParams.m = s1A32;
            mmParams.n = 128U;
            mmParams.k = kA64;
            mmParams.cmatrixInitVal = (kIdx == 0);
            mmParams.cmatrixSource = false;
            mmParams.unitFlag = 0;
            Mmad(mm2ResL0C.GetTensor<T>(), l0ATensor, l0BTensor, mmParams);

            l0aBuffer.template Set<HardEvent::M_MTE1>();
            l0bBuffer.template Set<HardEvent::M_MTE1>();
        }
        mm2B.Set<HardEvent::MTE1_MTE2>();
    }

    mm2ResL0C.Set<HardEvent::M_FIX>();
    mm2ResL0C.Wait<HardEvent::M_FIX>();
    if constexpr (bmm2Write2Ub) {
        outputBuf.WaitCrossCore();
    }

    // 1 single parallel Fixpipe (NoQuant dualDstCtl=1 -> 2x UB port bandwidth, zero scalar GM read!)
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
    fixpipeParams.nSize = (constInfo.dSizeV + 7) >> 3 << 3;
    fixpipeParams.mSize = s1A32;
    fixpipeParams.srcStride = s1A32;
    fixpipeParams.dstStride = ((uint32_t)dVTemplateType + 15) >> 4 << 4;
    fixpipeParams.dualDstCtl = 1;
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), fixpipeParams);
    mm2ResL0C.Set<HardEvent::FIX_M>();
    outputBuf.SetCrossCore();
    return;
#else
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> mm2A = inputBuf.Get();
    Buffer<BufferType::L1> mm2B = l1VBuffers.Get();
    mm2A.WaitCrossCore();
    mm2B.Wait<HardEvent::MTE1_MTE2>(); // 占用L1B
    LocalTensor<INPUT_T> mm2BTensor = mm2B.GetTensor<INPUT_T>();

    uint64_t gmOffset = runInfo.keyOffset;
    if (constInfo.dSize != constInfo.dSizeV) {
        gmOffset = this->valueGm.offsetCalculator.GetOffset(coordInfo[runInfo.taskIdMod3].curBIdx,
                                                            runInfo.n2oIdx,
                                                            coordInfo[runInfo.taskIdMod3].s2Coord, 0);
    }
    int64_t L1Boffset = s2SplitSize * constInfo.dSizeV;
    int64_t gmSplitOffset = s2SplitSize * constInfo.mm2Kb;
    if (runInfo.s2RealSize > s2SplitSize) {
        CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, GetValueGm(runInfo, constInfo)[gmOffset], s2SplitSize,
                                constInfo.dSizeV, constInfo.mm2Kb);
        CopyToL1Nd2Nz<INPUT_T>(mm2BTensor[L1Boffset], GetValueGm(runInfo, constInfo)[gmOffset + gmSplitOffset],
                                runInfo.s2RealSize - s2SplitSize, constInfo.dSizeV, constInfo.mm2Kb);
    } else {
        CopyToL1Nd2Nz<INPUT_T>(mm2BTensor, GetValueGm(runInfo, constInfo)[gmOffset], runInfo.s2RealSize,
                                constInfo.dSizeV, constInfo.mm2Kb);
    }

    mm2B.Set<HardEvent::MTE2_MTE1>(); // 通知

    Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();
    mm2ResL0C.Wait<HardEvent::FIX_M>(); // 占用
    uint32_t s1A32 = ((uint32_t)runInfo.s1RealSize + 31) >> 5 << 5;
    mm2B.Wait<HardEvent::MTE2_MTE1>(); // 等待

    // Two-chunk MatmulFull accumulating in L0C: each 256-row V chunk has its own NZ layout & srcStride!
    // Using singleM = s1A32 guarantees dualDstCtl=1 splits EXACTLY at halfM = s1A32/2 matching Vec0/Vec1!
    if (runInfo.s2RealSize > s2SplitSize) {
        MMParam param0 = {s1A32, (uint32_t)constInfo.dSizeV, s2SplitSize, false, false, true, true};
        MatmulFull<INPUT_T, INPUT_T, T, 128, 128, 256, ABLayout::MK, ABLayout::KN>(
            mm2A.GetTensor<INPUT_T>(), mm2BTensor, mmL0ABuffers, mmL0BBuffers, mm2ResL0C.GetTensor<T>(), param0);
        MMParam param1 = {s1A32, (uint32_t)constInfo.dSizeV,
                          (uint32_t)(runInfo.s2RealSize - s2SplitSize), false, false, false, false};
        MatmulFull<INPUT_T, INPUT_T, T, 128, 128, 256, ABLayout::MK, ABLayout::KN>(
            mm2A.GetTensor<INPUT_T>()[s1A32 * s2SplitSize], mm2BTensor[L1Boffset],
            mmL0ABuffers, mmL0BBuffers, mm2ResL0C.GetTensor<T>(), param1);
    } else {
        MMParam param0 = {s1A32, (uint32_t)constInfo.dSizeV, (uint32_t)runInfo.s2RealSize, false, false, true, true};
        MatmulFull<INPUT_T, INPUT_T, T, 128, 128, 256, ABLayout::MK, ABLayout::KN>(
            mm2A.GetTensor<INPUT_T>(), mm2BTensor, mmL0ABuffers, mmL0BBuffers, mm2ResL0C.GetTensor<T>(), param0);
    }

    mm2B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B

    mm2ResL0C.Set<HardEvent::M_FIX>(); // 通知
    mm2ResL0C.Wait<HardEvent::M_FIX>(); // 等待
    if constexpr (bmm2Write2Ub) {
        outputBuf.WaitCrossCore();
    }

#ifdef H3_BMM2_BF16_FIXPIPE
    // M5.2 Step 2B: BMM2 Fixpipe QF322BF16_PRE (fuses deScaleV scalar + cuts L0C->UB bytes 64KB -> 32KB)
    int64_t s2BlockCntV = CeilDivision(constInfo.s2Size, 512);
    int64_t deScaleVOffset = runInfo.boIdx * constInfo.n2Size * s2BlockCntV +
        runInfo.n2oIdx * s2BlockCntV + (runInfo.s2StartIdx >> 9) + runInfo.s2LoopCount;
    float deScaleVVal = this->deScaleVGm.GetValue(deScaleVOffset);
    uint64_t deScaleVBits = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deScaleVVal));

    const uint32_t halfM = s1A32 >> 1;
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams;
    fixpipeParams.nSize = (constInfo.dSizeV + 7) >> 3 << 3;
    fixpipeParams.mSize = halfM;
    fixpipeParams.srcStride = s1A32;
    fixpipeParams.dstStride = ((uint32_t)dVTemplateType + 15) >> 4 << 4;
    fixpipeParams.dualDstCtl = 0;
    fixpipeParams.unitFlag = 0;
    fixpipeParams.quantPre = QuantMode_t::QF322BF16_PRE;
    fixpipeParams.deqScalar = deScaleVBits;
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    fixpipeParams.subBlockId = 0;
    Fixpipe<bfloat16_t, T, BMM2_FIXPIPE_CONFIG>(
        outputBuf.template GetTensor<bfloat16_t>(), mm2ResL0C.GetTensor<T>(), fixpipeParams);
    if (runInfo.s1RealSize > 16) {
        fixpipeParams.subBlockId = 1;
        Fixpipe<bfloat16_t, T, BMM2_FIXPIPE_CONFIG>(
            outputBuf.template GetTensor<bfloat16_t>(), mm2ResL0C.GetTensor<T>()[halfM * 16], fixpipeParams);
    }
#else
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C->UB
    if constexpr (bmm2Write2Ub) {
        fixpipeParams.nSize = (constInfo.dSizeV + 7) >> 3 << 3;
    } else {
        fixpipeParams.nSize = constInfo.dSizeV;
    }

    fixpipeParams.mSize = s1A32;
    fixpipeParams.srcStride = s1A32;
    if constexpr (bmm2Write2Ub) {
        fixpipeParams.dstStride = ((uint32_t)dVTemplateType + 15) >> 4 << 4;
    } else {
        fixpipeParams.dstStride = (uint32_t)constInfo.dSizeV; // dstGm 两行之间的间隔
    }
    fixpipeParams.dualDstCtl = 1;
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
#endif
    mm2ResL0C.Set<HardEvent::FIX_M>(); // 释放
    outputBuf.SetCrossCore();
#endif
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1Nd(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    // 计算key的offset
    Buffer<BufferType::L1> mm1A;
    Buffer<BufferType::L1> mm1B;
    // 左矩阵复用，S2的第一次循环加载左矩阵
    // 加载左矩阵到L1 ,当前使用全载方式
    if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本块：搬运Q
        mm1A = l1QBuffers.Get();
        mm1A.Wait<HardEvent::MTE1_MTE2>(); // 占用L1A
        LocalTensor<INPUT_T> mm1ATensor = mm1A.GetTensor<INPUT_T>();

        if constexpr (isInfer) {
            if (IsGS1Merge(constInfo)) {
                int32_t subMSizeAlign;
                if constexpr (IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                    IsSameType<INPUT_T, hifloat8_t>::value) {
                    subMSizeAlign = (runInfo.s1RealSize + 31) >> 5 << 5; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，32对齐
                } else {
                    subMSizeAlign = (runInfo.s1RealSize + 15) >> 4 << 4; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，16对齐
                }

                FaL1Tensor<INPUT_T, L1Format::NZ> dstTensor = {
                    .tensor = mm1ATensor,
                    .rowCount = static_cast<uint32_t>(subMSizeAlign)
                };
                GmCoord gmCoord {
                    .bIdx = static_cast<uint32_t>(runInfo.boIdx),
                    .n2Idx = static_cast<uint32_t>(runInfo.n2oIdx),
                    .gS1Idx = static_cast<uint32_t>(runInfo.gS1Idx),
                    .dIdx = 0,
                    .gS1DealSize = static_cast<uint32_t>(runInfo.s1RealSize),
                    .dDealSize = static_cast<uint32_t>(constInfo.dSize)
                };
                copyQueryGmToL1(dstTensor, this->queryGm, gmCoord);
            } else {
                if constexpr (layout == LayOutTypeEnum::LAYOUT_NTD) {
                     uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
                         coordInfo[runInfo.taskIdMod3].s1Coord, 0);
                     CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
                         constInfo.mm1Ka);
                 } else {
                     CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[runInfo.queryOffset], runInfo.s1RealSize, constInfo.dSize,
                         constInfo.mm1Ka);
                 }
            }
        } else {
            uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
                coordInfo[runInfo.taskIdMod3].s1Coord, 0);
            CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
                constInfo.mm1Ka);
        }

        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
    } else { // 非S2的第一次循环直接复用Q
        mm1A = l1QBuffers.GetPre();
        // 左矩阵复用时，sinner循环内不需要MTE2同步等待
        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
    }

    // 加载当前轮的右矩阵到L1
    mm1B = l1KBuffers.Get();
    mm1B.Wait<HardEvent::MTE1_MTE2>(); // 占用L1B
    LocalTensor<INPUT_T> mm1BTensor = mm1B.GetTensor<INPUT_T>();
    if constexpr (isPa) {
        Position startPos;
        startPos.bIdx = runInfo.boIdx;
        startPos.n2Idx = runInfo.n2oIdx;
        if constexpr (isFd) {
            startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                        runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
        } else {
            startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
        }
        startPos.dIdx = 0;
        PAShape shape;
        shape.blockSize = kvCacheBlockSize;
        shape.headNum = constInfo.n2Size;
        shape.headDim = constInfo.dSize;
        shape.actHeadDim = constInfo.dSize;
        shape.maxblockNumPerBatch = maxBlockNumPerBatch;
        shape.copyRowNum = runInfo.s2RealSize;
        if constexpr (isFp8) {
            shape.copyRowNumAlign = (runInfo.s2RealSize + 31) >> 5 << 5;
        } else {
            shape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4;
        }
        GlobalTensor<INPUT_T> mm1BGmTensor = GetKeyGm(runInfo, constInfo);
        GmCopyInToL1PA<INPUT_T>(mm1BTensor, mm1BGmTensor, blockTableGm, kvLayout, shape, startPos);
    } else {
        if constexpr (enableKVPrefix) {
            if ((runInfo.s2LoopCount + runInfo.s2StartIdx / s2BaseSize) < constInfo.prefixLoopCount) {
                runInfo.prefixOffset = this->keySharedPrefixGm.offsetCalculator.GetOffset(
                    0, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
                CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->keySharedPrefixGm.gmTensor[runInfo.prefixOffset],
                                       runInfo.s2RealSize, constInfo.dSize, constInfo.mm1Kb);
            } else {
                runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
                    coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx,
                    coordInfo[runInfo.taskIdMod3].s2Coord - constInfo.prefixLoopCount * s2BaseSize, 0);
                CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
                                       constInfo.dSize, constInfo.mm1Kb);
            }
        } else {
            runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
                coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
            CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
                                   constInfo.dSize, constInfo.mm1Kb);
        }
    }
    mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知

    mm1A.Wait<HardEvent::MTE2_MTE1>(); // 等待L1A
    mm1B.Wait<HardEvent::MTE2_MTE1>(); // 等待L1B

    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
    mm1ResL0C.Wait<HardEvent::FIX_M>(); // 占用
    MMParam param = {(uint32_t)runInfo.s1RealSize,  // singleM
                        (uint32_t)runInfo.s2RealSize,  // singleN
                        (uint32_t)(constInfo.dSize), // singleK
                        0,    // isLeftTranspose
                        1     // isRightTranspose
    };
    MatmulBase<INPUT_T, INPUT_T, T, 128, 128, dBaseSize, ABLayout::MK, ABLayout::KN>(
        mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(),
        mmL0ABuffers, mmL0BBuffers,
        mm1ResL0C.GetTensor<T>(),
        param);
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        mm1A.Set<HardEvent::MTE1_MTE2>(); // 释放L1A
    }

    mm1B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B

    mm1ResL0C.Set<HardEvent::M_FIX>(); // 通知
    mm1ResL0C.Wait<HardEvent::M_FIX>(); //等待L0C

    outputBuf.WaitCrossCore();

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB
    fixpipeParams.nSize = (runInfo.s2RealSize + 7) >> 3 << 3; // L0C上的bmm1结果矩阵N方向的size大小; 同mmadParams.n; 为什么要8个元素对齐(32B对齐) // 128
    fixpipeParams.mSize = (runInfo.s1RealSize + 1) >> 1 << 1; // 有效数据不足16行，只需要输出部分行即可; L0C上的bmm1结果矩阵M方向的size大小(必须为偶数) // 128
    fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔(前面一个数据块的头与后面数据块的头的间隔), 单位为16*sizeof(T) // 源Nz矩阵中相邻大Z排布的起始地址偏移
    fixpipeParams.dstStride = s2BaseSize; // mmResUb上两行之间的间隔，单位：element。 // 128:根据比对dump文件得到, ND方案(S1*S2)时脏数据用mask剔除
    fixpipeParams.dualDstCtl = 1; // 双目标模式，按M维度拆分，M / 2 * N写入每个UB, M必须为2的倍数
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;

    if constexpr (isInfer && Q_FORMAT != GmFormat::BNGSD) {
        bool isS1Odd = (constInfo.s1Size % 2) != 0; // GS1合轴时，若s1为奇数且开启双目标模式，扩展M维度对齐g，避免计算中间块
        if (IsGS1Merge(constInfo) && isS1Odd) {
            fixpipeParams.mSize = runInfo.s1RealSize + constInfo.gSize;
        }
    }

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放L0C
    outputBuf.SetCrossCore();
}

/* 针对S1Base=128, S2Base = 128, D > 256场景，L1层面切K，且左矩阵单Buffer+驻留，右矩阵每次重新搬运。*/
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1NdL1SplitK(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    constexpr uint32_t baseK = l1BaseD;
    uint32_t kLoops = (constInfo.dSize + baseK - 1) / baseK; // 尾块处理
    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
    mm1ResL0C.Wait<HardEvent::FIX_M>();
    Buffer<BufferType::L1> mm1A;
    uint32_t dstNzC0Stride = ((runInfo.s1RealSize + 15) >> 4 << 4);
    uint64_t l1BaseKOffset = baseK * dstNzC0Stride;
    mm1A = l1QBuffers.Get();
    if (unlikely(runInfo.s2LoopCount == 0)) {
        mm1A.Wait<HardEvent::MTE1_MTE2>();
    }
    uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
        coordInfo[runInfo.taskIdMod3].s1Coord, 0);
    if constexpr (enableKVPrefix) {
        if ((runInfo.s2LoopCount + runInfo.s2StartIdx / s2BaseSize) < constInfo.prefixLoopCount) {
            runInfo.prefixOffset = this->keySharedPrefixGm.offsetCalculator.GetOffset(
                0, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
        } else {
            runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
                coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx,
                coordInfo[runInfo.taskIdMod3].s2Coord - constInfo.prefixLoopCount * s2BaseSize, 0);
        }
    } else {
        runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(
            coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
    }
    int32_t subMSizeAlign;
    if constexpr (isInfer) {
        if constexpr (IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
            IsSameType<INPUT_T, hifloat8_t>::value) {
            subMSizeAlign = (runInfo.s1RealSize + 31) >> 5 << 5; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，32对齐
        } else {
            subMSizeAlign = (runInfo.s1RealSize + 15) >> 4 << 4; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，16对齐
        }
    }
    for (uint32_t k = 0; k < kLoops; k++) {
        Buffer<BufferType::L1> mm1B;
        // 左矩阵复用, 但是每次只加载realK列
        uint32_t realK;
        if (k == kLoops - 1) {
            uint32_t tailSize = constInfo.dSize % baseK;
            realK = tailSize ? tailSize : baseK;
        } else {
            realK = baseK; // 单个ND矩阵的实际列数，单位为元素个数
        }
        if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本快：搬运0
            uint64_t gmKOffset = k * baseK;
            LocalTensor<INPUT_T> mm1ATensor = mm1A.GetTensor<INPUT_T>();

            if constexpr (isInfer) {
                if (IsGS1Merge(constInfo)) { // PFA
                    FaL1Tensor<INPUT_T, L1Format::NZ> dstTensor {
                        .tensor = mm1ATensor[k * l1BaseKOffset],
                        .rowCount = static_cast<uint32_t>(subMSizeAlign)
                    };
                    GmCoord gmCoord {
                        .bIdx = static_cast<uint32_t>(runInfo.boIdx),
                        .n2Idx = static_cast<uint32_t>(runInfo.n2oIdx),
                        .gS1Idx = static_cast<uint32_t>(runInfo.gS1Idx),
                        .dIdx = static_cast<uint32_t>(k * baseK),
                        .gS1DealSize = static_cast<uint32_t>(runInfo.s1RealSize),
                        .dDealSize = static_cast<uint32_t>(realK)
                    };
                    copyQueryGmToL1(dstTensor, this->queryGm, gmCoord);
                } else {
                    if constexpr (layout == LayOutTypeEnum::LAYOUT_NTD) {
                        CopyToL1Nd2Nz<INPUT_T>(mm1ATensor[k * l1BaseKOffset], this->queryGm.gmTensor[gmOffset + gmKOffset], runInfo.s1RealSize, realK,
                            constInfo.mm1Ka);
                    } else {
                        CopyToL1Nd2Nz<INPUT_T>(mm1ATensor[k * l1BaseKOffset], this->queryGm.gmTensor[runInfo.queryOffset + gmKOffset], runInfo.s1RealSize, realK,
                            constInfo.mm1Ka);
                    }
                }
            } else {
                CopyToL1Nd2Nz<INPUT_T>(mm1ATensor[k * l1BaseKOffset], this->queryGm.gmTensor[gmOffset + gmKOffset],
                    runInfo.s1RealSize, realK, constInfo.mm1Ka);
            }

            mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
        } else { // 非s2的第一次循环直接复用Q
            mm1A = l1QBuffers.GetPre();
            // 左矩阵复用时，sinner循环内不需要MTE2同步等待
            mm1A.Set<HardEvent::MTE2_MTE1>();
        }
        // 加载当前轮的右矩阵到L1
        mm1B = l1KBuffers.Get();
        mm1B.Wait<HardEvent::MTE1_MTE2>();
        LocalTensor<INPUT_T> mm1BTensor = mm1B.GetTensor<INPUT_T>();
        if constexpr (isPa) {
            Position startPos;
            startPos.bIdx = runInfo.boIdx;
            startPos.n2Idx = runInfo.n2oIdx;
            if constexpr (isFd) {
                startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                           runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
            } else {
                startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
            }
            startPos.dIdx = k * baseK;
            PAShape shape;
            shape.blockSize = kvCacheBlockSize;
            shape.headNum = constInfo.n2Size;
            shape.headDim = constInfo.dSize;
            shape.actHeadDim = realK;
            shape.maxblockNumPerBatch = maxBlockNumPerBatch;
            shape.copyRowNum = runInfo.s2RealSize;
            shape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4;
            GlobalTensor<INPUT_T> mm1BGmTensor = this->keyGm.gmTensor;
            GmCopyInToL1PA<INPUT_T>(mm1BTensor, mm1BGmTensor, blockTableGm, kvLayout, shape, startPos);
        } else {
            uint64_t gmKBOffset = k * baseK;
            if constexpr (enableKVPrefix) {
                if ((runInfo.s2LoopCount + runInfo.s2StartIdx / s2BaseSize) < constInfo.prefixLoopCount) {
                    CopyToL1Nd2Nz<INPUT_T>(mm1BTensor,
                                           this->keySharedPrefixGm.gmTensor[runInfo.prefixOffset + gmKBOffset],
                                           runInfo.s2RealSize, realK, constInfo.mm1Kb);
                } else {
                    CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset + gmKBOffset],
                                           runInfo.s2RealSize, realK, constInfo.mm1Kb);
                }
            } else {
                CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset + gmKBOffset],
                                       runInfo.s2RealSize, realK, constInfo.mm1Kb);
            }
        }
        mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知
        mm1A.Wait<HardEvent::MTE2_MTE1>(); // 等待L1A
        mm1B.Wait<HardEvent::MTE2_MTE1>(); // 等待L1B

        MMParam param = {(uint32_t)runInfo.s1RealSize,
                         (uint32_t)runInfo.s2RealSize,
                         realK, // singleK = realK
                         0,     // isLeftTranspose
                         1,     // isRightTranspose
                         k == 0,
                         k == 0
                        };

        // 这里base M N K不要写死
        MatmulFull<INPUT_T, INPUT_T, T, 128, 128, baseK, ABLayout::MK, ABLayout::KN>(
            mm1A.GetTensor<INPUT_T>()[k * l1BaseKOffset], mm1BTensor,
            mmL0ABuffers, mmL0BBuffers,
            mm1ResL0C.GetTensor<T>(),
            param);

        mm1B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B
    }
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        mm1A.Set<HardEvent::MTE1_MTE2>();
    }
    mm1ResL0C.Set<HardEvent::M_FIX>(); // 通知
    outputBuf.WaitCrossCore();

    mm1ResL0C.Wait<HardEvent::M_FIX>(); // 等待L0C
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C->UB
    fixpipeParams.nSize = (runInfo.s2RealSize + 7) >> 3 << 3; // L0C上的bmm1结果矩阵N方向的size大小；同mmadParams.n；8个元素（32B)对齐
    fixpipeParams.mSize = (runInfo.s1RealSize + 1) >> 1 << 1; // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
    fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16; // L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T) //源NZ矩阵中相邻Z排布的起始地址偏移
    fixpipeParams.dstStride = s2BaseSize; // mmResUb上两行之间的间隔，单位：element。 // 128：根据比对dump文件得到，ND方案(S1 * S2)时脏数据用mask剔除
    fixpipeParams.dualDstCtl = 1; // 双目标模式，按M维度拆分， M / 2 * N写入每个UB，M必须为2的倍数
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;

    if constexpr (isInfer && Q_FORMAT != GmFormat::BNGSD) {
        bool isS1Odd = (constInfo.s1Size % 2) != 0; // GS1合轴时，若s1为奇数且开启双目标模式，扩展M维度对齐g，避免计算中间块
        if (IsGS1Merge(constInfo) && isS1Odd) {
            fixpipeParams.mSize = runInfo.s1RealSize + constInfo.gSize;
        }
    }

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放
    outputBuf.SetCrossCore();
}

TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1Dn(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    Buffer<BufferType::L1> mm1A;
    Buffer<BufferType::L1> mm1B;
    // 右矩阵复用，S2的第一次循环加载右矩阵
    // 加载右矩阵到L1 ,当前使用全载方式
    if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本块：搬运Q
        mm1B = l1QBuffers.Get();
        mm1B.Wait<HardEvent::MTE1_MTE2>(); // 占用L1A
        LocalTensor<INPUT_T> mm1BTensor = mm1B.GetTensor<INPUT_T>();
        uint64_t gmOffset = this->queryGm.offsetCalculator.GetOffset(runInfo.boIdx, runInfo.n2oIdx, runInfo.goIdx,
                    coordInfo[runInfo.taskIdMod3].s1Coord, 0);
        if constexpr(isInfer) {
            if (IsGS1Merge(constInfo)) {
                int32_t subMSizeAlign;
                if constexpr (IsSameType<INPUT_T, fp8_e5m2_t>::value || IsSameType<INPUT_T, fp8_e4m3fn_t>::value ||
                    IsSameType<INPUT_T, hifloat8_t>::value) {
                    subMSizeAlign = (runInfo.s1RealSize + 31) >> 5 << 5; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，32对齐
                } else {
                    subMSizeAlign = (runInfo.s1RealSize + 15) >> 4 << 4; // NZ矩阵相邻Block起始地址之间的偏移，单位为Block个数，16对齐
                }
                FaL1Tensor<INPUT_T, L1Format::NZ> dstTensor = {
                    .tensor = mm1BTensor,
                    .rowCount = static_cast<uint32_t>(subMSizeAlign)
                };
                GmCoord gmCoord {
                    .bIdx = static_cast<uint32_t>(runInfo.boIdx),
                    .n2Idx = static_cast<uint32_t>(runInfo.n2oIdx),
                    .gS1Idx = static_cast<uint32_t>(runInfo.gS1Idx),
                    .dIdx = 0,
                    .gS1DealSize = static_cast<uint32_t>(runInfo.s1RealSize),
                    .dDealSize = static_cast<uint32_t>(constInfo.dSize)
                };
                copyQueryGmToL1(dstTensor, this->queryGm, gmCoord);
            } else {
                if constexpr (layout == LayOutTypeEnum::LAYOUT_NTD) {
                    CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
                        constInfo.mm1Ka);
                } else {
                    CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->queryGm.gmTensor[runInfo.queryOffset], runInfo.s1RealSize, constInfo.dSize,
                    constInfo.mm1Ka);
                }
            }
        } else {
            CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, this->queryGm.gmTensor[gmOffset], runInfo.s1RealSize, constInfo.dSize,
                constInfo.mm1Ka);
        }
        mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知
    } else { // 非S2的第一次循环直接复用Q
        mm1B = l1QBuffers.GetPre();
        // 左矩阵复用时，sinner循环内不需要MTE2同步等待
        mm1B.Set<HardEvent::MTE2_MTE1>(); // 通知
    }
    // 加载当前轮的左矩阵到L1
    // 计算key的offset
    mm1A = l1KBuffers.Get();
    mm1A.Wait<HardEvent::MTE1_MTE2>(); // 占用L1B
    LocalTensor<INPUT_T> mm1ATensor = mm1A.GetTensor<INPUT_T>();
    if constexpr (isPa) {
        Position startPos;
        startPos.bIdx = runInfo.boIdx;
        startPos.n2Idx = runInfo.n2oIdx;
        if constexpr (isFd) {
            startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                        runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
        } else {
            startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
        }
        startPos.dIdx = 0;
        PAShape shape;
        shape.blockSize = kvCacheBlockSize;
        shape.headNum = constInfo.n2Size;
        shape.headDim = constInfo.dSize;
        shape.actHeadDim = constInfo.dSize;
        shape.maxblockNumPerBatch = maxBlockNumPerBatch;
        shape.copyRowNum = runInfo.s2RealSize;
        shape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4;
        GlobalTensor<INPUT_T> mm1AGmTensor = GetKeyGm(runInfo, constInfo);
        GmCopyInToL1PA<INPUT_T>(mm1ATensor, mm1AGmTensor, blockTableGm, kvLayout, shape, startPos);
    } else {
        runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx,
            coordInfo[runInfo.taskIdMod3].s2Coord, 0);
        CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
            constInfo.dSize, constInfo.mm1Kb);
    }
    mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知

    mm1A.Wait<HardEvent::MTE2_MTE1>(); // 等待L1K
    mm1B.Wait<HardEvent::MTE2_MTE1>(); // 等待L1Q

    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
    mm1ResL0C.Wait<HardEvent::FIX_M>(); // 占用
    MMParam param = {(uint32_t)runInfo.s2RealSize,  // singleM
                     (uint32_t)runInfo.s1RealSize,  // singleN
                     (uint32_t)(constInfo.dSize), // singleK
                     0,    // isLeftTranspose
                     1     // isRightTranspose
    };
    MatmulBase<INPUT_T, INPUT_T, T, 128, 128, dBaseSize, ABLayout::MK, ABLayout::KN>(
        mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(),
        mmL0ABuffers, mmL0BBuffers,
        mm1ResL0C.GetTensor<T>(),
        param);

    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        mm1B.Set<HardEvent::MTE1_MTE2>(); // 释放L1Q
    }
    mm1A.Set<HardEvent::MTE1_MTE2>(); // 释放L1K

    mm1ResL0C.Set<HardEvent::M_FIX>(); // 通知
    mm1ResL0C.Wait<HardEvent::M_FIX>(); //等待L0C

    outputBuf.WaitCrossCore();

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB
    fixpipeParams.nSize = (runInfo.s1RealSize + 31) >> 5 << 5; // L0C上的bmm1结果矩阵N方向的size大小; 同mmadParams.n; 为什么要8个元素对齐(32B对齐) // 128
    fixpipeParams.mSize = runInfo.s2RealSize; // 有效数据不足16行，只需要输出部分行即可; L0C上的bmm1结果矩阵M方向的size大小(必须为偶数) // 128
    fixpipeParams.srcStride = ((fixpipeParams.mSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔(前面一个数据块的头与后面数据块的头的间隔), 单位为16*sizeof(T) // 源Nz矩阵中相邻大Z排布的起始地址偏移
    if constexpr (useDn && isFp8) {
        fixpipeParams.dstStride = 64;
    } else {
        fixpipeParams.dstStride = fixpipeParams.nSize / 2; // mmResUb上两行之间的间隔，单位：element。 // 128:根据比对dump文件得到, ND方案(S1*S2)时脏数据用mask剔除
    }

    fixpipeParams.dualDstCtl = 2; // 双目标模式，按M维度拆分，M / 2 * N写入每个UB, M必须为2的倍数
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    if constexpr (isH3FastPath) {
        if (unlikely(runInfo.s2LoopCount == 0)) {
            int64_t s1BlockCnt = CeilDiv(constInfo.s1Size, FP8_QUANT_BLOCK_SIZE);
            int64_t deScaleQOffset = runInfo.boIdx * constInfo.n2G * s1BlockCnt +
                runInfo.n2oIdx * constInfo.gSize * s1BlockCnt +
                runInfo.goIdx * s1BlockCnt + runInfo.s1oIdx;
            this->curDeScaleQ = this->deScaleQGm.GetValue(deScaleQOffset);
        }
        int64_t s2BlockCnt = CeilDiv(constInfo.s2Size, (int64_t)256);
        int64_t deScaleKOffset = runInfo.boIdx * constInfo.n2Size * s2BlockCnt +
            runInfo.n2oIdx * s2BlockCnt + (runInfo.s2StartIdx >> 8) + runInfo.s2LoopCount;
        float deqScalarVal = constInfo.scaleValue *
            this->curDeScaleQ * this->deScaleKGm.GetValue(deScaleKOffset);
        uint32_t halfN = fixpipeParams.nSize >> 1;
        fixpipeParams.nSize = halfN;
        fixpipeParams.dualDstCtl = 0; // dav-3510 requires dualDstCtl==0 whenever quantPre!=NoQuant
        fixpipeParams.quantPre = QuantMode_t::QF322F16_PRE;
        fixpipeParams.deqScalar = static_cast<uint64_t>(*reinterpret_cast<uint32_t *>(&deqScalarVal));
        fixpipeParams.subBlockId = 0;
        Fixpipe<half, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<half>(), mm1ResL0C.GetTensor<T>(), fixpipeParams);
        fixpipeParams.subBlockId = 1;
        Fixpipe<half, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<half>(),
            mm1ResL0C.GetTensor<T>()[fixpipeParams.srcStride * halfN], fixpipeParams);
    } else {
        Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    }
    mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放L0C
    outputBuf.SetCrossCore();
}

/* 针对MLA的bmm1*/
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm1MLAFullQuant(
    Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    uint32_t dTypeRATIO = sizeof(bfloat16_t)/sizeof(INPUT_T);
    Buffer<BufferType::L1> mm1A;
    Buffer<BufferType::L1> mm1B;
    uint32_t dstNzC0StrideQNope = (runInfo.s1RealSize + 31) >> 5 << 5;
    uint32_t offsetQRopeByElement = dstNzC0StrideQNope * constInfo.dSize / dTypeRATIO; //Rope在mm1A的偏移量（单位：元素）
    // 左矩阵复用 ,s2的第一次循环加载左矩阵
    // 加载左矩阵到L1 当前使用全载方式
    if (unlikely(runInfo.s2LoopCount == 0)) { // sOuter循环第一个基本快：搬运0
        mm1A = l1QBuffers.Get();
        mm1A.Wait<HardEvent::MTE1_MTE2>(); // 占用，MTE2开始
        LocalTensor<INPUT_T> mm1ATensor = mm1A.GetTensor<INPUT_T>();
        CopyToL1Nd2Nz<INPUT_T>(mm1ATensor, this->queryGm.gmTensor[runInfo.queryOffset], runInfo.s1RealSize,
            constInfo.dSize, constInfo.mm1Ka);

        LocalTensor<bfloat16_t> mm1ARopeTensor  = mm1A.GetTensor<bfloat16_t>(offsetQRopeByElement);
        CopyToL1Nd2Nz<bfloat16_t>(mm1ARopeTensor,this->queryRopeGm.gmTensor[runInfo.qRopeOffset], runInfo.s1RealSize,
            constInfo.dSizeRope, constInfo.mm1RopeKa);
        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
    } else { // 非s2的第一次循环直接复用Q
        mm1A = l1QBuffers.GetPre();
        // 左矩阵复用时，s2循环内不需要MTE2同步等待
        mm1A.Set<HardEvent::MTE2_MTE1>(); // 通知
    }
    // 加载当前轮的右矩阵到L1
    mm1B = l1KBuffers.Get();
    mm1B.Wait<HardEvent::MTE1_MTE2>(); // 占用，MTE2开始
    LocalTensor<INPUT_T> mm1BTensor = mm1B.GetTensor<INPUT_T>();
    uint32_t dstNzC0StrideKNope = (runInfo.s2RealSize + 31) >> 5 << 5;
    uint32_t offsetKRopeByElement = dstNzC0StrideKNope * constInfo.dSize / dTypeRATIO; //Rope在mm1A的偏移量（单位：元素）
    LocalTensor<bfloat16_t> mm1BRopeTensor  = mm1B.GetTensor<bfloat16_t>(offsetKRopeByElement);

    if constexpr (isPa) {
        Position startPos;
        startPos.bIdx = runInfo.boIdx;
        startPos.n2Idx = runInfo.n2oIdx;
        if constexpr (isFd) {
            startPos.s2Offset = runInfo.flashDecodeS2Idx * constInfo.sInnerLoopSize +  // FD分片起始
                        runInfo.s2LoopCount * s2BaseSize;  // 核心内循环偏移
        } else {
            startPos.s2Offset = runInfo.s2StartIdx + runInfo.s2LoopCount * s2BaseSize;  // 非FD场景
        }
        startPos.dIdx = 0;
        PAShape nopeShape;//配置KNope的PA搬运参数
        nopeShape.blockSize = kvCacheBlockSize;
        nopeShape.headNum = constInfo.n2Size;
        nopeShape.headDim = constInfo.dSize;
        nopeShape.actHeadDim = constInfo.dSize;
        nopeShape.maxblockNumPerBatch = maxBlockNumPerBatch;
        nopeShape.copyRowNum = runInfo.s2RealSize;
        nopeShape.copyRowNumAlign = (runInfo.s2RealSize + 31) >> 5 << 5; // 31, 5: nope为Fp8，需要对齐到32
        GlobalTensor<INPUT_T> mm1BGmTensor = this->keyGm.gmTensor;
        PAShape ropeShape = nopeShape; //配置KRope的PA搬运参数
        ropeShape.headDim = constInfo.dSizeRope;
        ropeShape.actHeadDim = constInfo.dSizeRope;
        ropeShape.copyRowNumAlign = (runInfo.s2RealSize + 15) >> 4 << 4; // 15, 4: rope为Bf16，需要对齐到16
        GlobalTensor<bfloat16_t> mm1BRopeGmTensor = this->keyRopeGm.gmTensor;
        //先搬运KNope,再搬运Rope
        GmCopyInToL1PA<INPUT_T>(mm1BTensor, mm1BGmTensor, blockTableGm, kvLayout, nopeShape, startPos);
        GmCopyInToL1PA<bfloat16_t>(mm1BRopeTensor, mm1BRopeGmTensor, blockTableGm, kvLayout, ropeShape, startPos);
    } else {
        runInfo.keyOffset = this->keyGm.offsetCalculator.GetOffset(coordInfo[runInfo.taskIdMod3].curBIdx, runInfo.n2oIdx,
            coordInfo[runInfo.taskIdMod3].s2Coord, 0);
        uint64_t gmRopeOffset = this->keyRopeGm.offsetCalculator.GetOffset(runInfo.boIdx,
            runInfo.n2oIdx, coordInfo[runInfo.taskIdMod3].s2Coord, 0);
        //先搬运KNope,再搬运Rope
        CopyToL1Nd2Nz<INPUT_T>(mm1BTensor, GetKeyGm(runInfo, constInfo)[runInfo.keyOffset], runInfo.s2RealSize,
            constInfo.dSize, constInfo.mm1Kb);
        CopyToL1Nd2Nz<bfloat16_t>(mm1BRopeTensor, this->keyRopeGm.gmTensor[gmRopeOffset],
                runInfo.s2RealSize, constInfo.dSizeRope, constInfo.mm1RopeKb);
    }

    mm1B.Set<HardEvent::MTE2_MTE1>(); // MTE2结束，通知

    mm1A.Wait<HardEvent::MTE2_MTE1>(); // 等待L1A，MTE1开始，准备Matmul
    mm1B.Wait<HardEvent::MTE2_MTE1>(); // 等待L1B

    Buffer<BufferType::L0C> mm1ResL0C = mmL0CBuffers.Get();
    mm1ResL0C.Wait<HardEvent::FIX_M>(); // 占用,mmad开始
    // Nope的MatMul;其中，NopeBaseM可优化为s1RealSize
    MMParam param = {(uint32_t)runInfo.s1RealSize,
                     (uint32_t)runInfo.s2RealSize,
                     (uint32_t)(constInfo.dSize), // singleK完整dsize, MatmulK内部会切K
                     0,    // isLeftTranspose
                     1     // isRightTranspose
                    };

    MatmulK<INPUT_T, INPUT_T, T, 64, 128, 256, ABLayout::MK, ABLayout::KN>(
                mm1A.GetTensor<INPUT_T>(), mm1B.GetTensor<INPUT_T>(),
                mmL0ABuffers, mmL0BBuffers,
                mm1ResL0C.GetTensor<T>(),
                param);
    // Rope的MatMul
    MMParam paramRope = {(uint32_t)runInfo.s1RealSize,
                     (uint32_t)runInfo.s2RealSize,
                     (uint32_t)(constInfo.dSizeRope),
                     0,    // isLeftTranspose
                     1,    // isRightTranspose
                     1,
                     0 //累加Nope的L0C
                    };
    MatmulFull<bfloat16_t, bfloat16_t, T, 64, 128, 64, ABLayout::MK, ABLayout::KN>(
                mm1A.GetTensor<bfloat16_t>(offsetQRopeByElement), mm1B.GetTensor<bfloat16_t>(offsetKRopeByElement),
                mmL0ABuffers, mmL0BBuffers,
                mm1ResL0C.GetTensor<T>(),
                paramRope);
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit)) {
        mm1A.Set<HardEvent::MTE1_MTE2>(); //S2循环中，Q常驻L1
    }
    mm1B.Set<HardEvent::MTE1_MTE2>(); // 释放L1B
    mm1ResL0C.Set<HardEvent::M_FIX>(); // 通知
    mm1ResL0C.Wait<HardEvent::M_FIX>(); // 等待L0C

    outputBuf.WaitCrossCore();

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C->UB
    fixpipeParams.nSize = (runInfo.s2RealSize + 7) >> 3 << 3; // L0C上的bmm1结果矩阵N方向的size大小；同mmadParams.n；8个元素（32B)对齐
    fixpipeParams.mSize = (runInfo.s1RealSize + 1) >> 1 << 1; // 有效数据不足16行，只需输出部分行即可;L0C上的bmm1结果矩阵M方向的size大小必须是偶数
    // 源NZ矩阵中相邻Z排布的起始地址偏移
    fixpipeParams.srcStride = (fixpipeParams.mSize + 15) >> 4 << 4; // 15, 4: L0C上matmul结果相邻连续数据片断间隔（前面一个数据块的头与后面数据块的头的间隔），单位为16 *sizeof(T) ，对齐到16
    fixpipeParams.dstStride = s2BaseSize; // mmResUb上两行之间的间隔，单位：element。 // 128：根据比对dump文件得到，ND方案(S1 * S2)时脏数据用mask剔除
    fixpipeParams.dualDstCtl = 1; // 双目标模式，按M维度拆分， M / 2 * N写入每个UB，M必须为2的倍数
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;

    Fixpipe<T, T, PFA_CFG_ROW_MAJOR_UB>(outputBuf.template GetTensor<T>(), mm1ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    mm1ResL0C.Set<HardEvent::FIX_M>(); // 释放
    outputBuf.SetCrossCore();
}

//MLA全量化新增的bmm2,L1上切N
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline void FANoQuantBlockCube<TEMPLATE_ARGS>::IterateBmm2MLAFullQuant(mm2ResPos &outputBuf,
    BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
    ConstInfo<isInfer, hasRope> &constInfo)
{
    Buffer<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> mm2A = inputBuf.Get();
    mm2A.WaitCrossCore();

    if constexpr (bmm2Write2Ub) {
        outputBuf.WaitCrossCore();
    }
    Buffer<BufferType::L1> mm2B = l1KBuffers.GetReused();
    Buffer<BufferType::L0C> mm2ResL0C = mmL0CBuffers.Get();
    mm2ResL0C.Wait<HardEvent::FIX_M>(); // 占用
    MMParam param = {(uint32_t)s1BaseSize,  // singleM
                        (uint32_t)constInfo.dSizeV, // singleN
                        (uint32_t)runInfo.s2RealSize,  // singleK
                        useDn,    // isLeftTranspose
                        false     // isRightTranspose
                    };
    MatmulN<INPUT_T, INPUT_T, T, 128, 256, 128, ABLayout::MK, ABLayout::KN>(
        mm2A.GetTensor<INPUT_T>(),
        mm2B.GetTensor<INPUT_T>(),
        mmL0ABuffers,
        mmL0BBuffers,
        mm2ResL0C.GetTensor<T>(),
        param);

    mm2ResL0C.Set<HardEvent::M_FIX>(); // 通知
    mm2ResL0C.Wait<HardEvent::M_FIX>(); // 等待

    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fixpipeParams; // L0C→UB;FixpipeParamsM300:L0C→UB
    if constexpr (bmm2Write2Ub) {
        fixpipeParams.nSize = ((uint32_t)constInfo.dSizeV + 7) >> 3 << 3; // L0C上的bmm1结果矩阵N方向的size大小, 分档计算且vector2中通过mask筛选出实际有效值
    } else {
        fixpipeParams.nSize = (uint32_t)constInfo.dSizeV; // L0C上的bmm1结果矩阵N方向的size大小, 分档计算且vector2中通过mask筛选出实际有效值
    }
    fixpipeParams.mSize = s1BaseSize; // 有效数据不足16行，只需要输出部分行即可; L0C上的bmm1结果矩阵M方向的size大小; 同mmadParams.m
    fixpipeParams.srcStride = ((s1BaseSize + 15) / 16) * 16; // L0C上bmm1结果相邻连续数据片段间隔（前面一个数据块的头与后面数据块的头的间隔）
    if constexpr (bmm2Write2Ub || splitD) {
        fixpipeParams.dstStride = ((uint32_t)dVTemplateType + 15) >> 4 << 4;
    } else {
        fixpipeParams.dstStride = (uint32_t)constInfo.dSizeV; // dstGm 两行之间的间隔
    }
    fixpipeParams.dualDstCtl = 1;
    fixpipeParams.params.ndNum = 1;
    fixpipeParams.params.srcNdStride = 0;
    fixpipeParams.params.dstNdStride = 0;
    Fixpipe<T, T, BMM2_FIXPIPE_CONFIG>(outputBuf.template GetTensor<T>(), mm2ResL0C.GetTensor<T>(), fixpipeParams); // 将matmul结果从L0C搬运到UB
    mm2ResL0C.Set<HardEvent::FIX_M>(); // 释放

    outputBuf.SetCrossCore();
}

// 判断是否GS1合轴
TEMPLATES_DEF_NO_DEFAULT
__aicore__ inline bool FANoQuantBlockCube<TEMPLATE_ARGS>::IsGS1Merge(ConstInfo<isInfer, hasRope> &constInfo)
{
    return (Q_FORMAT == GmFormat::BSNGD || Q_FORMAT == GmFormat::TNGD || Q_FORMAT == GmFormat::BNGSD) && constInfo.isPfaGS1Merge;
}


TEMPLATES_DEF
class FANoQuantBlockCubeDummy {
public:
    static constexpr bool isFp8 = FANoQuantBlockCube<TEMPLATE_ARGS>::isFp8;
    static constexpr bool isH3FastPath = FANoQuantBlockCube<TEMPLATE_ARGS>::isH3FastPath;
    static constexpr bool splitD = FANoQuantBlockCube<TEMPLATE_ARGS>::splitD;
    static constexpr bool useDn = FANoQuantBlockCube<TEMPLATE_ARGS>::useDn;
    static constexpr bool useNz = FANoQuantBlockCube<TEMPLATE_ARGS>::useNz;
    static constexpr TPosition bmm2OutPos = FANoQuantBlockCube<TEMPLATE_ARGS>::bmm2OutPos;
    static constexpr bool bmm2Write2Ub = FANoQuantBlockCube<TEMPLATE_ARGS>::bmm2Write2Ub;
    __aicore__ inline FANoQuantBlockCubeDummy() {};
    __aicore__ inline void InitCubeBlock(TPipe *pipe, BufferManager<BufferType::L1> *l1BufferManagerPtr,
        __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *blockTable,
        __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope) {}
    __aicore__ inline void InitCubeInput(__gm__ uint8_t *key, __gm__ uint8_t *value,
                                         CVSharedParams<isInfer, isPa> *sharedParams, AttenMaskInfo *attenMaskInfo,
                                         __gm__ int64_t *actualSeqQlenAddr, __gm__ int64_t *actualSeqKvlenAddr,
                                         __gm__ uint8_t *keySharedPrefix, __gm__ uint8_t *valueSharedPrefix,
                                         __gm__ uint8_t *actualSharedPrefixLen) {}
    __aicore__ inline void IterateBmm1(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo) {}
    __aicore__ inline void IterateBmm1Nz(Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH> &outputBuf,
        RunInfo<isInfer> &runInfo, ConstInfo<isInfer, hasRope> &constInfo) {}

    using mm2ResPos = typename std::conditional<bmm2Write2Ub, Buffer<BufferType::UB, SyncType::CROSS_CORE_SYNC_BOTH>,
        Buffer<BufferType::GM, SyncType::CROSS_CORE_SYNC_FORWARD>>::type;
    __aicore__ inline void IterateBmm2(mm2ResPos &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf,RunInfo<isInfer> &runInfo,
        ConstInfo<isInfer, hasRope> &constInfo) {}
    __aicore__ inline void IterateBmm2Nz(mm2ResPos &outputBuf,
        BuffersPolicy3buff<BufferType::L1, SyncType::CROSS_CORE_SYNC_FORWARD> &inputBuf, RunInfo<isInfer> &runInfo,
        ConstInfo<isInfer, hasRope> &constInfo) {}
    __aicore__ inline void InitDequantParams(__gm__ uint8_t *deqScaleQ,
        __gm__ uint8_t *deqScaleK, __gm__ uint8_t *deqScaleV) {}
#ifdef H3_M6_DUAL_MXFP4
    __aicore__ inline void InitM6ValueParams(__gm__ uint8_t *scaleV, __gm__ uint8_t *vPref) {}
#endif
};

template <typename T>
struct CubeBlockTraits;  // 声明

/* 生成CubeBlockTraits */
#define GEN_TRAIT_TYPE(name, ...) using name##_TRAITS = name;
#define GEN_TRAIT_CONST(name, type, ...) static constexpr type name##Traits = name;

#define DEFINE_CUBE_BLOCK_TRAITS(CUBE_BLOCK_CLASS) \
    TEMPLATES_DEF_NO_DEFAULT \
    struct CubeBlockTraits<CUBE_BLOCK_CLASS<TEMPLATE_ARGS>> { \
        CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_TRAIT_TYPE) \
        CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_TRAIT_CONST) \
    };

DEFINE_CUBE_BLOCK_TRAITS(FANoQuantBlockCube);
DEFINE_CUBE_BLOCK_TRAITS(FANoQuantBlockCubeDummy);

// /* 生成Arg Traits, kernel中只需要调用ARGS_TRAITS就可以获取所有CubeBlock中的模板参数 */
#define GEN_ARGS_TYPE(name, ...) using name = typename CubeBlockTraits<CubeBlockType>::name##_TRAITS;
#define GEN_ARGS_CONST(name, type, ...) static constexpr type name = CubeBlockTraits<CubeBlockType>::name##Traits;
#define ARGS_TRAITS \
    CUBE_BLOCK_TRAITS_TYPE_FIELDS(GEN_ARGS_TYPE)\
    CUBE_BLOCK_TRAITS_CONST_FIELDS(GEN_ARGS_CONST)
}
#endif // FLASH_ATTENTION_NOQUANT_BLOCK_CUBE_H_
