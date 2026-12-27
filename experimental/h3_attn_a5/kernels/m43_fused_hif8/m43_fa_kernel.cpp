// SPDX-License-Identifier: Apache-2.0
// Step 1 (M4.3): Upgraded Dual-HiFP8 NZ-512 FlashAttention with:
//   - H3_M5_MODE=5: Double-Buffered P-Out + Early bmm1ResBuf.SetCrossCore() + Zero-VSELR + 1-Word V_S Speculative 1-Pass Softmax
//   - Fused v_mean Epilogue (adds v_mean[b, h, 0..127] in UB before BF16 cast — zero extra HBM pass!)

#ifndef ASC_DEVKIT_MAJOR
#define ASC_DEVKIT_MAJOR 9
#endif

#ifndef H3_M5_MODE
#define H3_M5_MODE 3
#endif

#ifndef H3_BMM2_BF16_FIXPIPE
#define H3_BMM2_BF16_FIXPIPE 1
#endif

#ifndef H3_M43_FUSED_VMEAN
#define H3_M43_FUSED_VMEAN 1
#endif

#include "kernel_operator.h"
#ifdef __CCE_AICORE__
#include "third_party_fa/wholeport/wp_fa_entry.h"
#endif

extern "C" __global__ __aicore__ void h3_fa_hif8_nz512_m43_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value,
    GM_ADDR attentionOut, GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR softmaxOut,
    GM_ADDR attenMask, GM_ADDR workspace, GM_ADDR tiling,
    GM_ADDR deqScaleQ, GM_ADDR deqScaleK, GM_ADDR deqScaleV, GM_ADDR pScale,
    GM_ADDR vMean)
{
#ifdef __CCE_AICORE__
    wp_fa_regbase_impl<
        hifloat8_t, float, bfloat16_t,
        ImplModeEnum::AA_HIGH_PRECISION, LayOutTypeEnum::LAYOUT_BNSD,
        S1TemplateType::Aligned128, S2TemplateType::Aligned512,
        DTemplateType::Aligned128, DTemplateType::Aligned128,
        PseTypeEnum::PSE_NONE_TYPE, false, false, false>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale,
        /*pse=reused as vMean*/ vMean, nullptr);
#endif
}

#ifndef __CCE_KT_TEST__
void h3_fa_hif8_nz512_m43_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale,
    uint8_t* vMean)
{
    h3_fa_hif8_nz512_m43_kernel<<<blockDim, nullptr, stream>>>(
        query, key, value, attentionOut, softmaxMax, softmaxSum, softmaxOut,
        attenMask, workspace, tiling, deqScaleQ, deqScaleK, deqScaleV, pScale, vMean);
}
#endif
