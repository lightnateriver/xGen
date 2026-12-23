// SPDX-License-Identifier: Apache-2.0
// M4 (Stage D): MiniMax-H3 Dual 8-Bit + QF322F16_PRE + 128-Wide FP16 DN Softmax + BMM2 UB Double-Buffer
// Target: Ascend 950 DT (Ascend950DT_9582 / dav-3510), BM=128 (64+64 AIV), BN=256, D=128, BNSD
//
// Instantiated kernels:
//   - hif8_dn_f16sm (mode=0): hifloat8_t,   QF322F16_PRE + 100% 128-wide FP16 DN Softmax (bare vexp + 1-step Cast<hif8,f16>) + BMM2 DB
//   - fp8_dn_f16sm  (mode=1): fp8_e4m3fn_t, QF322F16_PRE + 128-wide FP16 Max + ExpSub<f32,f16> + 4-row pack + BMM2 DB
//   - fp8_dn_base   (mode=2): fp8_e4m3fn_t, stock M3 FP32 DN Softmax (reference for apples-to-apples interleaved A/B)

#ifndef ASC_DEVKIT_MAJOR
#define ASC_DEVKIT_MAJOR 9
#endif

#include "kernel_operator.h"
#ifdef __CCE_AICORE__
#include "third_party_fa/wholeport/wp_fa_entry.h"
#endif

extern "C" __global__ __aicore__ void h3_fa_hif8_dn_f16sm_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR deqScaleQ, GM_ADDR deqScaleK, GM_ADDR deqScaleV, GM_ADDR pScale)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        hifloat8_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PERFORMANCE, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned256,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
#endif
}

extern "C" __global__ __aicore__ void h3_fa_fp8_dn_f16sm_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR deqScaleQ, GM_ADDR deqScaleK, GM_ADDR deqScaleV, GM_ADDR pScale)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        fp8_e4m3fn_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PERFORMANCE, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned256,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
#endif
}

extern "C" __global__ __aicore__ void h3_fa_fp8_dn_base_m4_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR deqScaleQ, GM_ADDR deqScaleK, GM_ADDR deqScaleV, GM_ADDR pScale)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        fp8_e4m3fn_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned256,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
#endif
}

extern "C" __global__ __aicore__ void h3_fa_hif8_nz512_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR deqScaleQ, GM_ADDR deqScaleK, GM_ADDR deqScaleV, GM_ADDR pScale)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        hifloat8_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned512,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
#endif
}

#ifndef __CCE_KT_TEST__
void h3_fa_hif8_dn_f16sm_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale)
{
    h3_fa_hif8_dn_f16sm_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
}

void h3_fa_fp8_dn_f16sm_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale)
{
    h3_fa_fp8_dn_f16sm_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
}

void h3_fa_fp8_dn_base_m4_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale)
{
    h3_fa_fp8_dn_base_m4_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
}

void h3_fa_hif8_nz512_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale)
{
    h3_fa_hif8_nz512_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale);
}
#endif
