/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file wp_fa_entry.h
 * \brief Phase-4 INTEGRATED whole-port entry. Templated flash_attention_score_regbase<...>
 *        modeled on arch35 flash_attention_score_entry_regbase.h INVOKE_FA_OP_IMPL_BASEAPI:
 *        single-TU MIX (g_coreType picks Cube/Vec block + dummy), KERNEL_TYPE_MIX_AIC_1_2,
 *        instantiates FlashAttentionScoreKernelTrain<Cube,Vec>, InitBaseAPI + Process().
 *        RED LINE: NO #include "arch35/", NO aclnn/aclop — wholeport wp_* only.
 *        The host (pybind11.cpp) fills FlashAttentionScoreSimplifiedTilingData and selects
 *        the (dtype,layout,D-bucket) template instantiation via the launcher table.
 */
#ifndef WP_FA_ENTRY_H_
#define WP_FA_ENTRY_H_

#include "wholeport/wp_kernel_train.h"

using namespace AscendC;
using namespace regbaseutil;
using namespace BaseApi;
using namespace optiling;

// Templated integrated kernel body. Compiled once per arch (cube/vec) via build_ascendc.py
// DYNAMIC_MODE; g_coreType resolves the block-type selection at compile time.
template <typename INPUT_T, typename T, typename OUTPUT_T,
          ImplModeEnum implMode, LayOutTypeEnum layout,
          S1TemplateType s1T, S2TemplateType s2T, DTemplateType dT, DTemplateType dvT,
          PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool hasRope>
__aicore__ inline void wp_fa_regbase_impl(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR deqScaleQ = nullptr, GM_ADDR deqScaleK = nullptr,
    GM_ADDR deqScaleV = nullptr, GM_ADDR pScale = nullptr,
    GM_ADDR pse = nullptr, GM_ADDR learnableSink = nullptr,
    GM_ADDR qPrefHif8 = nullptr, GM_ADDR kPrefHif8 = nullptr,
    GM_ADDR deqQPref = nullptr, GM_ADDR deqKPref = nullptr,
    GM_ADDR scaleV_e8m0 = nullptr, GM_ADDR vPrefHif8 = nullptr)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    AscendC::SetSysWorkspaceForce(workspace);
    __gm__ uint8_t *user = GetUserWorkspace(workspace);
    TPipe tPipe;

    using CubeBlockType = typename std::conditional<g_coreType == AscendC::AIC,
        FANoQuantBlockCube<INPUT_T, T, OUTPUT_T, implMode, layout, s1T, s2T, dT, dvT,
            pseMode, hasAtten, hasDrop, hasRope, false, false, false, false, false>,
        FANoQuantBlockCubeDummy<INPUT_T, T, OUTPUT_T, implMode, layout, s1T, s2T, dT, dvT,
            pseMode, hasAtten, hasDrop, hasRope, false, false, false, false, false>>::type;
    using VecBlockType = typename std::conditional<g_coreType == AscendC::AIC,
        FANoQuantBlockVecDummy<INPUT_T, T, OUTPUT_T, implMode, layout, s1T, s2T, dT, dvT,
            pseMode, hasAtten, hasDrop, hasRope, false, false, false, false, false>,
        FANoQuantBlockVecTrain<INPUT_T, T, OUTPUT_T, implMode, layout, s1T, s2T, dT, dvT,
            pseMode, hasAtten, hasDrop, hasRope, false, false, false, false, false>>::type;

    FlashAttentionScoreSimplifiedTilingData tilingLocal;
    const FlashAttentionScoreSimplifiedTilingData *__restrict tilingData = nullptr;
    if ASCEND_IS_AIV {
        __gm__ uint32_t *src = reinterpret_cast<__gm__ uint32_t *>(tiling);
        uint32_t *dst = reinterpret_cast<uint32_t *>(&tilingLocal);
        for (uint32_t i = 0; i < sizeof(FlashAttentionScoreSimplifiedTilingData) / sizeof(uint32_t); ++i) {
            dst[i] = src[i];
        }
        tilingData = &tilingLocal;
    }

    FlashAttentionScoreKernelTrain<CubeBlockType, VecBlockType> op;
    op.InitBaseAPI(query, key, value, /*pse*/ pse, /*dropMask*/ nullptr,
        /*paddingMask*/ nullptr, attenMask, /*prefix*/ nullptr, /*actualSeqLengths*/ nullptr,
        /*actualSeqLengthsKv*/ nullptr, /*blockTable*/ nullptr, /*queryPaddingSize*/ nullptr,
        /*kvPaddingSize*/ nullptr, /*deqScaleQ*/ deqScaleQ, /*deqScaleK*/ deqScaleK,
        /*deqScaleV*/ deqScaleV, /*pScale*/ pScale, /*postQuantScale*/ scaleV_e8m0,
        /*postQuantOffset*/ vPrefHif8, /*keySharedPrefix*/ deqQPref, /*valueSharedPrefix*/ deqKPref,
        /*actualSharedPrefixLen*/ nullptr, /*queryRope*/ qPrefHif8, /*keyRope*/ kPrefHif8,
        /*learnableSink*/ learnableSink, softmaxMax, softmaxSum, softmaxOut, /*softmaxLse*/ nullptr,
        attentionOut, user, tilingData, &tPipe);
    op.Process();
}

#endif // WP_FA_ENTRY_H_
