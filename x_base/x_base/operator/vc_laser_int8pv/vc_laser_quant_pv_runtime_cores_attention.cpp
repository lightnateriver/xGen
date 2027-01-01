/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MindIE is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "CubeForward.h"
#include "VectorForward.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void vc_laser_quant_pv_runtime_cores_attention(
    __gm__ uint8_t * __restrict__ q_gm,
    __gm__ uint8_t * __restrict__ k_gm,
    __gm__ uint8_t * __restrict__ v_gm,
    __gm__ uint8_t * __restrict__ q_scale_gm,
    __gm__ uint8_t *__restrict__ k_scale_gm, // ???
    __gm__ uint8_t * __restrict__ drop_mask_gm, // ？？？
    __gm__ uint8_t * __restrict__ softmax_log_max_sum_gm,
    __gm__ uint8_t * __restrict__ attention_out_gm,
    __gm__ uint8_t *__restrict__ workspace,
    __gm__ uint8_t *__restrict__ tiling_para_gm)
{
    GET_TILING_DATA(tiling_data_in, tiling_para_gm);
    const VcLaserQuantPvRuntimeCoresAttentionTilingData* __restrict tiling_data = &tiling_data_in;
    SetSysWorkspace(workspace);
    __gm__ uint8_t* user = GetUserWorkspace(workspace);

    int32_t y = tiling_data->coreNumPerGroup;
    int32_t f = tiling_data->coreGroupNum;
    int32_t b = tiling_data->batchSize;
    int32_t n = tiling_data->headNum;
    int32_t s1 = tiling_data->qSeqLength;
    int32_t s2 = tiling_data->kSeqLength;
    int32_t d = tiling_data->headDim;
    int32_t g = tiling_data->headGroupSize;
    int32_t qkTriangle = tiling_data->isTriangle; // 需要换成bool值
    int32_t sparseMode = tiling_data->sparseMode; // sparseMode: 0:dense, 1:sparse
    int32_t windowLen = tiling_data->windowLen; // sparse场景下，滑动窗口的长度
    bool isHighPrecision = true;
    int32_t maskSeqLength = tiling_data->maskSeqLength; // attention mask 的 length
    float scale = tiling_data->scale;
    auto aicNum = y * f;
    // Runtime launch geometry must agree with the host-owned workspace geometry.
    // SP8 consumes 1..7 heads. H3-Image SP1 passes all 56 in the same BNSD layout.
    const bool supported_heads = (n >= 1 && n <= 7) || n == 56;
    const bool tail_wave_enabled = b == 1 && supported_heads && d == 128 && g == 1 &&
        s1 > 0 && s1 % 256 == 0 && s2 >= 4096 && s2 % 256 == 0 && y > 0 && f > 0 &&
        get_block_num() == y * f && qkTriangle == 0 && sparseMode == 0 &&
        windowLen >= 0 && windowLen < 256;
    // One decision controls both Cube bypass and Vector reciprocal export.
    const bool external_final_norm = d == 128 && qkTriangle == 0 && sparseMode == 0 &&
        s1 > 0 && s1 % 256 == 0 && s2 > 0 && s2 % 256 == 0 &&
        windowLen >= 0 && windowLen < 256;

    // Dense INT8-PV mode magic in k_scale_gm[1] (unused slot of row_fast[0]):
    // 0x49505600 | sec_blocks (sec_blocks in {8, 16, 32}; e.g. 8 => 1024-tok sub-sections).
    // When unset, executes 100% untouched FP16-PV path.
    int32_t int8_pv_sec_blocks = 0;
    bool int8_pv_7bit = false;
    bool int8_pv_sink_enabled = false;
    int32_t int8_pv_window_len = windowLen;
    if (k_scale_gm != nullptr && external_final_norm && tiling_data->useExpCast &&
        b == 1 && supported_heads && g == 1 && s2 >= 1024) {
        const uint32_t magic = reinterpret_cast<const __gm__ uint32_t *>(k_scale_gm)[1];
        const uint32_t tag = magic & 0xFFFFFF00u;
        if (tag == 0x49505600u || tag == 0x49505700u) {
            const int32_t sb = static_cast<int32_t>(magic & 0xFFu);
            if ((sb == 8 || sb == 16 || sb == 32) && (s2 % (sb * 128) == 0)) {
                int8_pv_sec_blocks = sb;
                int8_pv_7bit = (tag == 0x49505700u);
                const uint32_t wl_word = reinterpret_cast<const __gm__ uint32_t *>(k_scale_gm)[2];
                if ((wl_word & 0xFFFF0000u) == 0x574C0000u) {
                    const int32_t wl_val = static_cast<int32_t>(wl_word & 0xFFFFu);
                    if (wl_val >= 0 && wl_val < sb * 128 && wl_val < s2) {
                        int8_pv_window_len = wl_val;
                    }
                }
                const uint32_t sink_word = reinterpret_cast<const __gm__ uint32_t *>(k_scale_gm)[3];
                int8_pv_sink_enabled = (sink_word == 0x53494E4Bu);  // "SINK": per-head FP32 sink in rf[..., 4]
            }
        }
    }

    // 尽量限制在192kb以下
    __gm__ float * __restrict__ gm_attention_out = (__gm__ float *__restrict__)attention_out_gm; // cube最后的输出
    __gm__ float* __restrict__ softmax_log_max_sum = (__gm__ float *__restrict__)softmax_log_max_sum_gm; // cube最后的输出

    // 第i个core的rowsum_diag地址 = 起始地址 + core_index * 128 *128* 2 * 2
    __gm__ float * __restrict__ gm_rowmax_diag = (__gm__ float *__restrict__)user;  // 128*128*2 * 2 * aicNum;
    __gm__ float * __restrict__ gm_rowsum_diag =
        (__gm__ float *__restrict__)(gm_rowmax_diag + 256 * 128 * 2 * MAX_SWITCH_TIME * aicNum);
    __gm__ uint8_t * __restrict__ score_gm =
        (__gm__ uint8_t *__restrict__)(gm_rowsum_diag + 256 * 128 * 2 * MAX_SWITCH_TIME* aicNum);

#ifdef __DAV_C220_CUBE__
    CUBE_FORWARD_ONLINE::CubeForward<half, false, half> op;
    op.Init(q_gm, k_gm, v_gm, score_gm, gm_attention_out, gm_rowsum_diag, gm_rowmax_diag, softmax_log_max_sum,
        y, f, b, n, s1, s2, d, g, qkTriangle, sparseMode, windowLen);
    op.SetExternalFinalNorm(external_final_norm);
    op.SetTailWave(tail_wave_enabled);
    op.SetInt8Pv(int8_pv_sec_blocks, q_scale_gm);
    op.Run();
#elif __DAV_C220_VEC__
    VectorForward<half, false, half> op;
    op.Init(q_gm, k_gm, v_gm, nullptr, score_gm, gm_attention_out, softmax_log_max_sum, gm_rowsum_diag,
        gm_rowmax_diag, s1, s2, n, b, y, qkTriangle, windowLen / BASE_BLOCK_SIDE_LEN, maskSeqLength, scale, int8_pv_window_len);
    op.SetQuantScales(q_scale_gm, k_scale_gm);
    op.SetHighPrecision(true);
    op.SetExpCast(tiling_data->useExpCast);
    // Select once for the entire call: sparse history layouts cannot switch per section.
    // windowLen is valid-key padding (0..255) in this dense bridge, not sparsity.
    op.SetRow8Enabled(d == 128 && qkTriangle == 0 && sparseMode == 0 &&
        s1 > 0 && s1 % 256 == 0 &&
        s2 > 0 && s2 % 256 == 0 && windowLen >= 0 && windowLen < 256);
    op.SetExternalFinalNorm(external_final_norm);
    op.SetTailWave(tail_wave_enabled);
    // Vector-local mechanisms do not depend on whether the last wave can split.
    op.SetH7Layout(b == 1 && supported_heads && d == 128 && g == 1 &&
        s1 > 0 && s1 % 256 == 0 && s2 > 0 && s2 % 256 == 0 && y > 0 && f > 0 &&
        get_block_num() == y * f && qkTriangle == 0 && sparseMode == 0 && windowLen >= 0 && windowLen < 256);
    op.SetInt8Pv(int8_pv_sec_blocks, int8_pv_7bit);
    op.SetSinkEnabled(int8_pv_sink_enabled);
    op.Run();
#endif
}