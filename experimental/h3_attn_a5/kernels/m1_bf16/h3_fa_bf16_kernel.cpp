// SPDX-License-Identifier: Apache-2.0
// M1 Stage A: MiniMax-H3 Pure BF16 1:2 MIX Cube->UB Regbase FlashAttention Kernel (Ascend 950 DT / dav-3510)
//
// Instantiates H3-specialized pure dense BNSD D=128 templates (zero dropout / PSE / mask / RoPE branches):
//   - s128_hp : BM=128 (64+64 AIV), BN=128, D=128, L0C 4-buff, bmm2Write2Ub=true, HIGH_PRECISION
//   - s128_pf : BM=128 (64+64 AIV), BN=128, D=128, L0C 4-buff, bmm2Write2Ub=true, HIGH_PERFORMANCE
//   - s256_hp : BM=128 (64+64 AIV), BN=256, D=128, L0C 2-buff, bmm2Write2Ub=true, HIGH_PRECISION

#ifndef ASC_DEVKIT_MAJOR
#define ASC_DEVKIT_MAJOR 9
#endif

#include "kernel_operator.h"
#ifdef __CCE_AICORE__
#include "third_party_fa/wholeport/wp_fa_entry.h"
#endif

extern "C" __global__ __aicore__ void h3_fa_bf16_s128_hp_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        bfloat16_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned128,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling);
#endif
}

extern "C" __global__ __aicore__ void h3_fa_bf16_s128_pf_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        bfloat16_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PERFORMANCE, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned128,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling);
#endif
}

extern "C" __global__ __aicore__ void h3_fa_bf16_s256_hp_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        bfloat16_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned256,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling);
#endif
}

#ifndef __CCE_KT_TEST__
void h3_fa_bf16_s128_hp_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling)
{
    h3_fa_bf16_s128_hp_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling);
}

void h3_fa_bf16_s128_pf_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling)
{
    h3_fa_bf16_s128_pf_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling);
}

void h3_fa_bf16_s256_hp_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling)
{
    h3_fa_bf16_s256_hp_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling);
}
#endif
