// SPDX-License-Identifier: Apache-2.0
// M5 (Stage E): MiniMax-H3 MXFP4_E2M1 (UOS) QK + 128-Wide FP16 NZ-512 Softmax + HiFP8 PV
// Target: Ascend 950 DT (Ascend950DT_9582 / dav-3510), BM=128 (64+64 AIV), BN=512 NZ, D=128, BNSD

#ifndef ASC_DEVKIT_MAJOR
#define ASC_DEVKIT_MAJOR 9
#endif
#define H3_M5_MXFP4_BMM1 1
#define H3_BMM2_BF16_FIXPIPE 1

#include "kernel_operator.h"
#ifdef __CCE_AICORE__
#include "third_party_fa/wholeport/wp_fa_entry.h"
#endif

extern "C" __global__ __aicore__ void h3_fa_m5_mxfp4_qk_hif8_pv_nz512_kernel(
    GM_ADDR queryFp4, GM_ADDR keyFp4, GM_ADDR valueHif8,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR scaleQ_e8m0, GM_ADDR scaleK_e8m0, GM_ADDR deqScaleV, GM_ADDR pScale,
    GM_ADDR qPrefHif8, GM_ADDR kPrefHif8, GM_ADDR deqQPref, GM_ADDR deqKPref)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        hifloat8_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned512,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        queryFp4, keyFp4, valueHif8, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, scaleQ_e8m0, scaleK_e8m0, deqScaleV, pScale,
        nullptr, nullptr, qPrefHif8, kPrefHif8, deqQPref, deqKPref);
#endif
}

#ifndef __CCE_KT_TEST__
void h3_fa_m5_mxfp4_qk_hif8_pv_nz512_do(uint32_t blockDim, void* stream,
    uint8_t* queryFp4, uint8_t* keyFp4, uint8_t* valueHif8,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* scaleQ_e8m0, uint8_t* scaleK_e8m0, uint8_t* deqScaleV, uint8_t* pScale,
    uint8_t* qPrefHif8, uint8_t* kPrefHif8, uint8_t* deqQPref, uint8_t* deqKPref)
{
    h3_fa_m5_mxfp4_qk_hif8_pv_nz512_kernel<<<blockDim, nullptr, stream>>>(
        queryFp4, keyFp4, valueHif8, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, scaleQ_e8m0, scaleK_e8m0, deqScaleV, pScale,
        qPrefHif8, kPrefHif8, deqQPref, deqKPref);
}
#endif
