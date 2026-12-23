// SPDX-License-Identifier: Apache-2.0
// M6 (Stage F): MiniMax-H3 Dual MXFP4_E2M1 (QK + PV via hardware mad_mx) + 1-Block Prefix-HiFP8 + NZ-512 FP16 Softmax
// Target: Ascend 950 DT (Ascend950DT_9582 / dav-3510), BM=128 (64+64 AIV), BN=512 NZ, D=128, BNSD

#ifndef ASC_DEVKIT_MAJOR
#define ASC_DEVKIT_MAJOR 9
#endif
#define H3_M5_MXFP4_BMM1 1
#define H3_M6_DUAL_MXFP4 1

#include "kernel_operator.h"
#ifdef __CCE_AICORE__
#include "third_party_fa/wholeport/wp_fa_entry.h"
#endif

extern "C" __global__ __aicore__ void h3_fa_m6_dual_mxfp4_nz512_kernel(
    GM_ADDR queryFp4, GM_ADDR keyFp4, GM_ADDR valueFp4,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR scaleQ_e8m0, GM_ADDR scaleK_e8m0, GM_ADDR deqVPref, GM_ADDR pScale,
    GM_ADDR qPrefHif8, GM_ADDR kPrefHif8, GM_ADDR deqQPref, GM_ADDR deqKPref,
    GM_ADDR scaleV_e8m0, GM_ADDR vPrefHif8)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        hifloat8_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned512,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        queryFp4, keyFp4, valueFp4, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, scaleQ_e8m0, scaleK_e8m0, deqVPref, pScale,
        nullptr, nullptr, qPrefHif8, kPrefHif8, deqQPref, deqKPref,
        scaleV_e8m0, vPrefHif8);
#endif
}

#ifndef __CCE_KT_TEST__
void h3_fa_m6_dual_mxfp4_nz512_do(uint32_t blockDim, void* stream,
    uint8_t* queryFp4, uint8_t* keyFp4, uint8_t* valueFp4,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* scaleQ_e8m0, uint8_t* scaleK_e8m0, uint8_t* deqVPref, uint8_t* pScale,
    uint8_t* qPrefHif8, uint8_t* kPrefHif8, uint8_t* deqQPref, uint8_t* deqKPref,
    uint8_t* scaleV_e8m0, uint8_t* vPrefHif8)
{
    h3_fa_m6_dual_mxfp4_nz512_kernel<<<blockDim, nullptr, stream>>>(
        queryFp4, keyFp4, valueFp4, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, scaleQ_e8m0, scaleK_e8m0, deqVPref, pScale,
        qPrefHif8, kPrefHif8, deqQPref, deqKPref, scaleV_e8m0, vPrefHif8);
}
#endif
