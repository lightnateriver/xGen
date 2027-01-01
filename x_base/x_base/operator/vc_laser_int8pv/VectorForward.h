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
#ifndef __VECTORFORWARD_H__
#define __VECTORFORWARD_H__

#include "matmul_const.h"
#include "AddressMappingVectorForwardOnline.h"
#include "vc_laser_probability.h"
#include "vc_laser_scale_defer.h"
#include "vc_laser_probability_ub_gap.h"
#include "vc_laser_int8pv_vec.h"

#ifdef __DAV_C220_VEC__
#define ROUND_UP_8(x) (((x) + 7) / 8 * 8)

constexpr size_t MASK_BASE = 128;
constexpr size_t MASK_HALF_BASE = 64;

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> class VectorForward {
public:
    __aicore__ inline VectorForward() {};
    // Independent gain-table vendor: these are NOT ordinary Q/K scales.
    __aicore__ inline void SetQuantScales(__gm__ uint8_t *coeff, __gm__ uint8_t *row_fast)
    {
        gain_coefficients_ = reinterpret_cast<__gm__ float *>(coeff);
        gain_row_fast_ = reinterpret_cast<__gm__ float *>(row_fast);
    }
    __aicore__ inline void Init(
        __gm__ uint8_t * __restrict__ a_cube1,  // Q
        __gm__ uint8_t * __restrict__ b_cube1,  // K
        __gm__ uint8_t * __restrict__ b_cube2,  // V
        __gm__ uint8_t * __restrict__ mask_gm,
        __gm__ uint8_t * __restrict__ score_gm,
        __gm__ float * __restrict__ c_cube2,
        __gm__ float * __restrict__ log_sum_gm,
        __gm__ float * __restrict__ diag_rowsum_gm,
        __gm__ float * __restrict__ d_rowmax_gm,
        int32_t qSeqLength,
        int32_t kSeqLength,
        int32_t H,
        int32_t B,
        int32_t Y,
        int32_t qk,
        int32_t windows_block_num,
        int32_t maskSeqLength,
        float scale,
        int32_t windowLen
        // INPUT_T scale
    );
    __aicore__ __inline__ void __set_mask(int32_t len)
    {
        if (len >= 128) {    // 128 is len
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            return;
        }
        int32_t highMask = len - 64 > 0 ? len - 64 : 0;
        int32_t lowMask = len - 64 >= 0 ? 64 : len;
        if (len < MASK_HALF_BASE) {    // 64 is len
            set_vector_mask(0x0, ((uint64_t)1 << lowMask) - 1);
        } else {
            set_vector_mask(((uint64_t)1 << highMask) - 1, 0xffffffffffffffff);
        }
    }

    __aicore__ __inline__ void __set_reverse_mask(int32_t len)
    {
        if (len >= MASK_BASE) {
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            return;
        }
        int32_t lowMask = len - 64 > 0 ? len -64 : 0;
        int32_t highMask = len - 64 >= 0 ? 64 : len;
        if (len < MASK_HALF_BASE) {
            set_vector_mask(0xffffffffffffffff, ~(((uint64_t)1 << highMask) - 1));
        } else {
            set_vector_mask(~(uint64_t)1 << (lowMask - 1), 0x0);
        }
    }

    __aicore__ inline void SetExpCast(bool enabled) { use_expcast_ = enabled; }
    __aicore__ inline void SetRow8Enabled(bool enabled) { row8_enabled_ = enabled; }
    __aicore__ inline void SetH7Layout(bool enabled) { h7_layout_enabled_ = enabled; }
    __aicore__ inline void SetExternalFinalNorm(bool enabled) { external_final_norm_ = enabled; }
    __aicore__ inline void SetTailWave(bool enabled) { address.vc_configure_tail_wave(enabled); }
    __aicore__ inline void SetInt8Pv(int32_t sb, bool is_7bit = false) { int8_pv_sec_blocks_ = sb; int8_pv_7bit_ = is_7bit; }
    __aicore__ inline void SetSinkEnabled(bool enabled) { sink_enabled_ = enabled; }
    __aicore__ inline void Run();
    __aicore__ inline void SetHighPrecision(bool isHighPrecision)
    {
        this->isHighPrecision = isHighPrecision;
    };

    struct UB_FOR_SHORT_LEN_ATTN_SCORE {
        __ubuf__ float* cur_buf_for_vbrcb_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_load_attn_score_fp16;
        __ubuf__ INPUT_T* buf_for_subMaxValueResult_fp16;
        __ubuf__ float* buf_for_diag_fp32;
        __ubuf__ INPUT_T* buf_for_load_one_block_tri_mask_fp16;

        __ubuf__ float* buf_for_cacl_final_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_cacl_final_rowmax_fp16;
        __ubuf__ float* buf_for_cacl_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_cacl_rowmax_fp16;
        __ubuf__ float* buf_for_vbrcb_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_vbrcb_rowmax_fp16;
        __ubuf__ float* buf_for_record_rowmax_fp32;
        __ubuf__ INPUT_T* buf_for_record_rowmax_fp16;
        // ping-pong buffer
        // Score
        __ubuf__ INPUT_T* pp_buf_for_attn_score_fp16[2];

        __ubuf__ INPUT_T* pp_buf_for_load_one_block_tri_mask_fp16[2];

        __ubuf__ INPUT_T* maxJVectorUbAddr;
        __ubuf__ INPUT_T* lastMaxJVectorUbAddr;
        __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr;
        __ubuf__ float* subMaxValueResultVectorUbAddr_fp32;
        __ubuf__ INPUT_T* ljVectorUbAddr;
        __ubuf__ float* ljVectorUbAddr_fp32;
        __ubuf__ float* lastLjVectorUbAddr ;
        __ubuf__ float* diagExpMaxJMatPingUbAddr ;
        __ubuf__ float* diagExpMaxJMatPongUbAddr ;
        __ubuf__ INPUT_T* vscale_gain_fp16;
        __ubuf__ float* vscale_coeff_fp32;
        __ubuf__ INPUT_T* vscale_compact_fp16;
        __ubuf__ float* vscale_row_fast_fp32;
    };

    // One section is one physical Q128, with 1..32 consecutive K128 blocks.
    __aicore__ inline void PrepareQuantScaleSection(int64_t q_index, int64_t k_index,
        int32_t block_count, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
        bool prime_score, __gm__ WORKSPACE_T *first_score)
    {
        static_assert(sizeof(INPUT_T) == 2, "gain table requires FP16 score storage");
        const int64_t k_blocks = k_seq_len / BASE_BLOCK_SIDE_LEN;
        const int64_t k_stride = (k_blocks + 7) / 8 * 8;
        const int64_t column = k_index % k_blocks;
        const int32_t padded_count = (block_count + 7) / 8 * 8;

        // Previous score scaling/Brcb and fallback scalar reads must complete
        // before MTE2 overwrites their coefficient and row-flag storage.
        // EVENT_ID7 is unused by the inherited Vector pipeline. Every new
        // event is consumed in this method; no cross-core handoff is added.
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID7);

        // Kpad is a multiple of256, but a section can start at Kblock14, etc.
        // Copy exactly the valid coefficients, never an aligned-down GM row.
        // These are the dav_c220 float DataCopyPad Ext intrinsics in the
        // target CANN9.0.0 header: blockLen is bytes, padding is float count.
        // UB starts are 32B aligned; no TPipe allocator/events are introduced.
        set_mov_pad_val(0);
        copy_gm_to_ubuf_align_b32(ub_attn.vscale_coeff_fp32,
            gain_coefficients_ + q_index * k_stride + column,
            0, 1, block_count * sizeof(float), 0, padded_count - block_count, 0, 0);
        copy_gm_to_ubuf_align_b32(ub_attn.vscale_row_fast_fp32,
            gain_row_fast_ + q_index * 8, 0, 1, 8 * sizeof(float), 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        if (prime_score) {
            // Both markers follow coefficient/row-flag DMA, but precede score
            // DMA. Waiting on them does not require the score DMA to finish.
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            // Previous section drained both slots. These replace, rather
            // than duplicate, the section driver's initial free tokens.
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
            vc_prefetch_score_batch(ub_attn.pp_buf_for_attn_score_fp16[0],
                first_score, block_count, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        } else {
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        }

        vscale_slow_mask_ = 0;
        if (ub_attn.vscale_row_fast_fp32[0] == 1.0f) {
            // Same default f32->half rounding as the inherited fallback.
            // Only initialized valid/padded coefficients are converted.
            __set_mask(padded_count);
            vconv_f322f16(ub_attn.vscale_compact_fp16, ub_attn.vscale_coeff_fp32,
                1, 1, 1, 4, 8);
            pipe_barrier(PIPE_V);
        } else {
            // Rare unsafe rows keep the original scalar classification and
            // FP32 coefficient; there are no scalar GM reads or gain products.
            for (int32_t block = 0; block < block_count; ++block) {
                const float coefficient = ub_attn.vscale_coeff_fp32[block];
                const float magnitude = coefficient < 0.0f ? -coefficient : coefficient;
                const bool fast = coefficient == 0.0f ||
                    (magnitude >= 0.00006103515625f && magnitude <= 65504.0f);
                if (!fast) {
                    vscale_slow_mask_ |= uint32_t(1) << block;
                }
                ub_attn.vscale_compact_fp16[block] = fast ?
                    static_cast<INPUT_T>(coefficient) : static_cast<INPUT_T>(1.0f);
            }
            for (int32_t block = block_count; block < padded_count; ++block) {
                ub_attn.vscale_compact_fp16[block] = static_cast<INPUT_T>(0.0f);
            }
            // Prior V reads completed transitively before the MTE2->S wait;
            // make newly scalar-written compact coefficients visible to Brcb.
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        }
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        if (row8_enabled_) {
            #pragma unroll
            for (int32_t row = 0; row < 8; ++row) {
                vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(ub_attn.vscale_gain_fp16) + row * 16,
                    reinterpret_cast<__ubuf__ uint16_t *>(ub_attn.vscale_compact_fp16),
                    8, 64, padded_count / 8);
            }
        } else {
        #pragma unroll
        for (int32_t row = 0; row < 4; ++row) {
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(ub_attn.vscale_gain_fp16) + row * 16,
                reinterpret_cast<__ubuf__ uint16_t *>(ub_attn.vscale_compact_fp16),
                4, 32, padded_count / 8);
        }
        }
        pipe_barrier(PIPE_V);
    }

    __aicore__ inline void ApplyQuantScoreScale(__ubuf__ INPUT_T *score,
        int32_t block_count, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn)
    {
        // src1 block stride 0 broadcasts one 32B gain block over all eight
        // score blocks. src1 repeat stride 1 advances to the next packed row.
        if (row8_enabled_) {
            // K32 has256 repeats: never narrow256 into the 8-bit repeat argument.
            const int repeats = block_count * rowPerTime;
            for (int begin = 0; begin < repeats; begin += 128) {
                const int count = repeats - begin < 128 ? repeats - begin : 128;
                vmul(score + vc_ub_gap_offset(begin * 128, block_count),
                    score + vc_ub_gap_offset(begin * 128, block_count),
                    ub_attn.vscale_gain_fp16 + begin * 16, count, 1, 1, 0, 8, 8, 1);
            }
        } else {
        vmul(score, score, ub_attn.vscale_gain_fp16, block_count * rowPerTime,
            1, 1, 0, 8, 8, 1);
        }
        pipe_barrier(PIPE_V);
        if (vscale_slow_mask_ != 0) {
            // The max-reduction scratch is not live until this method returns.
            // One four-row K128 block occupies only 2048 of its 32768 bytes.
            auto scratch = reinterpret_cast<__ubuf__ float *>(ub_attn.buf_for_cacl_rowmax_fp16);
            for (int32_t block = 0; block < block_count; ++block) {
                if ((vscale_slow_mask_ & (uint32_t(1) << block)) == 0) {
                    continue;
                }
                auto values = score + vc_ub_gap_offset(block * rowPerTime * BASE_BLOCK_SIDE_LEN, block_count);
                vconv_f162f32(scratch, values, rowPerTime * 2, 1, 1, 8, 4);
                pipe_barrier(PIPE_V);
                // Load out of UB address space before passing the scalar
                // operand to the raw intrinsic; preserve its FP32 value.
                float scalar_coefficient = ub_attn.vscale_coeff_fp32[block];
                vmuls(scratch, scratch, static_cast<float>(scalar_coefficient),
                    rowPerTime * 2, 1, 1, 8, 8);
                pipe_barrier(PIPE_V);
                vconv_f322f16(values, scratch, rowPerTime * 2, 1, 1, 4, 8);
                pipe_barrier(PIPE_V);
            }
        }
    }

    __aicore__ inline bool CanUseReductionScratch(int32_t actual_blocks, int32_t padding_blocks)
    {
        const int32_t total = actual_blocks + padding_blocks;
        const int32_t tail = total % 16;
        return (rowPerTime == 4 || (row8_enabled_ && rowPerTime == 8)) && actual_blocks > 0 && padding_blocks >= 0 &&
            total >= 2 && total <= 32 && (tail == 0 || tail == 2 || tail == 4 || tail == 8);
    }

    struct UB_FOR_NORMALIZE {
        __ubuf__ float* buf_for_load_O_fp32;            // 装载计算好的O
        __ubuf__ float* buf_for_load_rowsum_fp32;       // 装载计算好的rowsum
        __ubuf__ float* buf_for_brcb_rowsum_fp32;      // 32字节对齐的rowsum

        int32_t o_ping_pong_interval;
        int32_t rowsum_ping_pong_interval;
        int32_t rowsum_brcb_ping_pong_interval;
    };  // UB空间划分，求归一化

    struct PARAM_MEDIUM_SEQ_EXP {
        int32_t block_num_per_step;                 // 当前处理的块数量（对齐MAX_BLOCK_PER_ONE_PROC）
        int32_t block_num_for_last;                 // 最后一次ping-pong（不满MAX_BLOCK_PER_ONE_PROC时）
        int32_t last_padding_block_num;              // 当前需要padding的块数量
        int32_t section_start_line_offset;      // 记录当前行的起始地址
        int32_t section_mask_offset;
        int32_t total_frag_num;                     // 总分段数量
        int32_t cur_frag;                      // 当前分段id
        bool tail_block;
        int32_t tri_matrix_num;              // 三角阵的数量  0-非三角阵；1-三角阵，非unirow；2-三角阵，unirow
        int32_t apply_tri_mask;
        int32_t buf_offset;                 // 存score * scal的偏移
        int32_t record_rowmax_offset;
    };

    struct PARAM_SHORT_SEQ_MAX {
        int32_t section_block_num;
        int32_t section_padding_block_num;
        int32_t section_start_line_offset;          //  attn score 起始地址
        int32_t section_mask_offset;                //  mask的地址 （两个secion的相同）
        int32_t record_rowmax_offset;               // 记录rowmax的偏移
        int32_t apply_tri_mask;
        bool is_head_section;
        bool is_tail_section;
    };

    struct PARAM_LONG_SEQ_EXP {
        int32_t section_block_num;                  // 当前处理的块数量
        int32_t section_padding_block_num;          // 当前需要padding的块数量

        int32_t section_start_line_offset;          //  attn score 起始地址
        int32_t section_mask_offset;                //  mask的地址 （两个secion的相同）

        int32_t total_frag_num;                     // 总分段数量
        int32_t cur_frag;                           // 当前分段id

        int32_t tri_matrix_num;                     // 三角阵的数量  0-非三角阵；1-三角阵，非unirow；2-三角阵，unirow
        int32_t apply_tri_mask;
    };

    struct UB_FOR_LN_ROWSUM {
        __ubuf__ float* ub_buf_for_rowsum;
        __ubuf__ float* ub_buf_for_rowsum_res;
    };

private:
    __gm__ float *gain_coefficients_;
    __gm__ float *gain_row_fast_;
    uint32_t vscale_slow_mask_ = 0;
    __aicore__ __inline__ void initWorkSpace();
    __aicore__ __inline__ void allocate_ubuf_for_norm (UB_FOR_NORMALIZE *ub_norm);
    __aicore__ inline void get_sub_seq_length_per_proc(int32_t k_seq_len,
                                                        int32_t block_num_per_full_line,
                                                        int32_t *sub_seq_length_per_proc);
    __aicore__ __inline__ void get_padding_info_for_row_max(int32_t total_block_num,   // 当前总共需要处理的block数量
                                                            int32_t *padding_block_num);
    __aicore__ __inline__ void padding_for_row_max_or_rowsum(int32_t total_block_num,
                                                    int32_t padding_block_num,
                                                    int32_t ping_pong_flag,
                                                    int32_t paddingType,
                                                    __ubuf__ float * pp_buf_for_attn_score_fp16[]);
    __aicore__ __inline__ void padding_for_row_max_or_rowsum2(int32_t total_block_num,
                                                    int32_t padding_block_num,
                                                    int32_t ping_pong_flag,
                                                    int32_t paddingType,
                                                    __ubuf__ INPUT_T * pp_buf_for_attn_score_fp16[]);
    __aicore__ __inline__ void process_cacl_max(int32_t basic_block_num,
                                            int32_t padding_block_num,
                                            bool pp_first_section,
                                            __ubuf__ INPUT_T * cur_buf_for_attn_score,
                                            __ubuf__ INPUT_T * cur_buf_for_rowmax,
                                            __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16
                                            );
    __aicore__ __inline__ void cacl_max(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num);

    __aicore__ __inline__ void process_calc_sum(int32_t qk_triangle,
                                            PARAM_SHORT_SEQ_MAX param,
                                            int32_t ping_pong_flag,
                                            bool first_line,
                                            __gm__ WORKSPACE_T * attn_score_gm,
                                            __gm__ INPUT_T * attn_mask_gm,
                                            UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
                                            bool sparse_flag,
                                            int32_t lines);

    // The caller enables lookahead only for the audited dense four-row path.
    // MTE3->MTE2 protects the P store; V->MTE2 protects the later row-sum
    // reads. Both must finish before slot reuse. MTE2->V owns load completion.
    // Numeric event IDs 0/1 are independent in these event directions.
    __aicore__ __inline__ void vc_prefetch_score_batch(
        __ubuf__ INPUT_T *dst, __gm__ WORKSPACE_T *src,
        int32_t key_blocks, event_t event_id)
    {
        wait_flag(PIPE_MTE3, PIPE_MTE2, event_id);
        wait_flag(PIPE_V, PIPE_MTE2, event_id);
        vc_ub_gap_load(dst, src, key_blocks);
        set_flag(PIPE_MTE2, PIPE_V, event_id);
    }

    __aicore__ __inline__ void process_line_phase_one_for_short_seq_max(bool is_head_section,
        bool is_tail_section, int32_t qk_triangle, PARAM_SHORT_SEQ_MAX param,
        int32_t ping_pong_flag, bool first_line, __gm__ WORKSPACE_T * attn_score_gm,
        __gm__ INPUT_T * attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool sparse_flag, int32_t lines,
        __ubuf__ INPUT_T* maxJVectorUbAddr, __ubuf__ INPUT_T* lastMaxJVectorUbAddr,
        __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr, int rowsPerDiag, int rowmax_build_step, bool score_preloaded);
    __aicore__ __inline__ void process_line_phase_one_for_short_seq_exp_and_rowsum(int32_t qk_triangle,
                                                                    PARAM_SHORT_SEQ_MAX param,
                                                                    int32_t ping_pong_flag,
                                                                    __gm__ WORKSPACE_T * attn_score_gm,
                                                                    __gm__ INPUT_T * attn_mask_gm,
                                                                     UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
                                                                    int32_t offset,
                                                                    int32_t lines,
                                                                    bool sparse_flag);
    __aicore__ __inline__ void attention_score_short_double_line_one(int32_t sectionLoop, int32_t sectionNum,
        int32_t qk_triangle,  int32_t section_block_nums, int32_t tri_matrix_mask_offset,   // 128*128的三角阵中取第n行
        int32_t each_vector_proc_line_num, int32_t local_section_start_line_offset, bool isa_head_section,
        bool is_tail_section, int32_t diag_offset, __gm__ WORKSPACE_T * __restrict__ attn_score_gm,
        __gm__ INPUT_T * __restrict__ attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
        bool sparse_flag, bool first_score_preloaded);
    __aicore__ __inline__ void backupMaxandSum(__ubuf__ float* ljVectorUbAddr,
                                                __ubuf__ float* lastLjVectorUbAddr,
                                                __ubuf__ INPUT_T* maxJVectorUbAddr,
                                                __ubuf__ INPUT_T* lastMaxJVectorUbAddr);
    __aicore__ __inline__ void updateRowsum(__ubuf__ float* ljVectorUbAddr,
                                            __ubuf__ float* lastLjVectorUbAddr,
                                            __ubuf__ float* subMaxValueResultVectorUbAddr,
                                            __ubuf__ float* tempUbAddr);

    __aicore__ __inline__ void cacl_wrap(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num, int32_t optcode);
    __aicore__ __inline__ void add_max_wrap(__ubuf__ INPUT_T * dest_addr, __ubuf__ INPUT_T * src_addr,
                                            __ubuf__ INPUT_T * src_addr2, int32_t rpt, int32_t dst_stride,
                                            int32_t src_stride, int32_t src_stride2, int32_t dst_rpt_stride,
                                            int32_t src_rpt_stride, int32_t src_rpt_stride2, int32_t optcode);
    __aicore__ __inline__ void process_cacl_wrap(int32_t basic_block_num,
                                            int32_t padding_block_num,
                                            bool pp_first_section,
                                            __ubuf__ INPUT_T * cur_buf_for_attn_score,
                                            __ubuf__ INPUT_T * cur_buf_for_rowmax,
                                            __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16, int32_t optcode);
    __aicore__ __inline__ void get_uni_rowmax_seq_info_per_proc(int32_t block_num_per_full_line,
                                                        int32_t sub_seq_length_per_proc,       // 一次处理处理的长度
                                                        int32_t *ping_block_offset_num,         // ping起始块
                                                        int32_t *pong_block_offset_num,         // pong起始块
                                                        int32_t *tail_block_offset_num,         // tail起始块
                                                        int32_t *tail_block_num,                // tail的块数
                                                        int32_t *ping_pong_times                // pingpang的循环次数
                                                        );
    __aicore__ __inline__ void allocate_ubuf_for_short_seq_attn_score(
        UB_FOR_SHORT_LEN_ATTN_SCORE* ub_attn_score);

    __aicore__ inline void RunInt8Pv();
    __aicore__ inline void RunOAccum(int64_t round_id);
    __aicore__ inline void RunSoftmaxRound(int64_t round_id, UB_FOR_SHORT_LEN_ATTN_SCORE &ub_short_seq_attn);
    __aicore__ inline void SoftmaxInt8Section(int32_t sectionLoop, int32_t section_block_nums,
        int32_t local_section_start_line_offset, bool is_head_section, bool is_tail_section,
        int64_t rowmax_offset, int64_t v_iter, float q_ratio, __gm__ WORKSPACE_T *__restrict__ score_base,
        UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool first_score_preloaded,
        bool has_next_section, int32_t next_section_line_offset, int32_t next_section_blocks,
        bool wait_prev_meta, bool drain_meta, float sink_val = 0.0f);
    __aicore__ __inline__ void form_diagmat(__ubuf__ float * diagmataddr, __ubuf__ float * vecaddr,
        __gm__ float * gm_addr, int step, int rowsPerDiag, int32_t local_section_start_line_offset,
        int32_t ping_pong_flag, int type);

private:
    __gm__ INPUT_T* __restrict__ gm_a_cube1;
    __gm__ INPUT_T* __restrict__ gm_b_cube1;
    __gm__ INPUT_T* __restrict__ gm_b_cube2;
    __gm__ INPUT_T* __restrict__ attn_mask_gm;
    __gm__ WORKSPACE_T* __restrict__ attn_score_gm;
    __gm__ float* __restrict__ gm_c_cube2;
    __gm__ float* __restrict__ log_sum_max_gm;

    // Tag：传入循环中；
    __gm__ float* diag_rowsum_gm;
    __gm__ float* diag_rowmax_gm;
    __ubuf__ float* diagExpMaxJMatUbAddr;
    __ubuf__ float* tempUb;

    __ubuf__ float* __restrict__ ub_for_softsync_flags;
    __ubuf__ float* __restrict__ ub_for_softsync_check;

    // int32_t seq_len;
    int32_t q_seq_len;
    int32_t k_seq_len;
    int32_t head_num;
    int32_t batch_num;
    int32_t y_cube_num_per_line;
    int32_t qk_triangle;
    int32_t V_num;
    int32_t softSyncTimesCount = 0;
    bool use_soft_sync = false;
    bool isHighPrecision = true;
    bool use_expcast_ = false;
    bool external_final_norm_ = false;
    bool row8_enabled_ = false;
    // Gap layout is fixed for the entire call so online-history slots never move.
    bool ub_gap_enabled_ = false;
    bool h7_layout_enabled_ = false;
    int32_t int8_pv_sec_blocks_ = 0;
    bool int8_pv_7bit_ = false;
    bool sink_enabled_ = false;
    __aicore__ inline bool vc_ub_gap_k32(int32_t blocks) const
    { return ub_gap_enabled_ && blocks == 32; }
    __aicore__ inline int32_t vc_ub_gap_offset(int32_t offset, int32_t blocks) const
    { return offset + (vc_ub_gap_k32(blocks) && offset >= 16384 ? 128 : 0); }
    __aicore__ inline uintptr_t vc_ub_gap_high(uintptr_t old_offset) const
    { return old_offset + (ub_gap_enabled_ ? 1536 : 0); }
    __aicore__ inline uintptr_t vc_expcast_constants_addr() const
    { return ub_gap_enabled_ ? uintptr_t(194048) : uintptr_t(192512); }
    __aicore__ inline uintptr_t vc_expcast_bias_addr() const
    { return ub_gap_enabled_ ? uintptr_t(194560) : uintptr_t(193024); }
    __aicore__ inline void vc_ub_gap_load(__ubuf__ INPUT_T *dst,
        __gm__ WORKSPACE_T *src, int32_t blocks)
    {
        if (vc_ub_gap_k32(blocks)) {
            copy_gm_to_ubuf(dst, src, 0, 16, 64, 960, 0);
            copy_gm_to_ubuf(dst + 16384 + 128, src + 16 * BASE_BLOCK_DATA_NUM,
                0, 16, 64, 960, 0);
        } else {
            copy_gm_to_ubuf(dst, src, 0, blocks,
                BASE_BLOCK_SIDE_LEN * rowPerTime / 16,
                (BASE_BLOCK_DATA_NUM - rowPerTime * BASE_BLOCK_SIDE_LEN) / 16, 0);
        }
    }
    __aicore__ inline void vc_ub_gap_store(__gm__ half *dst,
        __ubuf__ half *src, int32_t blocks)
    {
        if (vc_ub_gap_k32(blocks)) {
            copy_ubuf_to_gm(dst, src, 0, 16, 64, 0, 960);
            copy_ubuf_to_gm(dst + 16 * BASE_BLOCK_DATA_NUM, src + 16384 + 128,
                0, 16, 64, 0, 960);
        } else {
            copy_ubuf_to_gm(dst, src, 0, blocks,
                BASE_BLOCK_SIDE_LEN * rowPerTime / 16, 0,
                (BASE_BLOCK_DATA_NUM - rowPerTime * BASE_BLOCK_SIDE_LEN) / 16);
        }
    }

    int32_t maskSeqLength;
    int32_t rowPerTime = 1;
    float SCALE;
    // INPUT_T SCALE;
    INPUT_T FP16_SMALL_NUM = 5.9604644775390625e-8;
    int32_t block_per_core = 64;
    int32_t ky = 2;
    int32_t SIZE_FP32 = 4;
    int32_t SIZE_FP16 = 2;
    int32_t BLOCK_NUM_8 = 8;
    int32_t BYTES_PER_BLOCK = 32;
    int32_t data_num_per_blk = BYTES_PER_BLOCK / SIZE_FP16;
    int32_t windowLen;

    // 注入寻址模块
    Address::AddressMappingVectorForwardOnline address;
};

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ inline void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::Init(
    __gm__ uint8_t * __restrict__ a_cube1,
    __gm__ uint8_t * __restrict__ b_cube1,
    __gm__ uint8_t * __restrict__ b_cube2,
    __gm__ uint8_t * __restrict__ mask_gm,
    __gm__ uint8_t * __restrict__ score_gm,
    __gm__ float * __restrict__ c_cube2,
    __gm__ float * __restrict__ log_sum_gm,
    __gm__ float * __restrict__ d_rowsum_gm,
    __gm__ float * __restrict__ d_rowmax_gm,
    // int32_t S,
    int32_t qSeqLength,
    int32_t kSeqLength,
    int32_t H,
    int32_t B,
    int32_t Y,
    int32_t qk,
    int32_t windows_block_num,
    int32_t maskSeqLength,
    float scale,
    int32_t windowLen
    // INPUT_T scale
)
{
    gm_a_cube1 = (__gm__ INPUT_T *__restrict__)a_cube1;
    gm_b_cube1 = (__gm__ INPUT_T *__restrict__)b_cube1;
    gm_b_cube2 = (__gm__ INPUT_T *__restrict__)b_cube2;
    attn_mask_gm = (__gm__ INPUT_T *__restrict__)mask_gm;
    attn_score_gm = (__gm__ WORKSPACE_T *__restrict__)score_gm;
    gm_c_cube2 = c_cube2;
    log_sum_max_gm = log_sum_gm;

    q_seq_len = qSeqLength;
    k_seq_len = kSeqLength;
    head_num = H;
    batch_num = B;
    y_cube_num_per_line = Y;
    qk_triangle = qk;
    V_num = windows_block_num;
    this->maskSeqLength = maskSeqLength;
    this->SCALE = scale;
    this->windowLen = windowLen;

    // 寻址模块的初始化
    int32_t sparse_mode = this->V_num == 0 ? 0 : 1;
    address.init(this->batch_num, this->head_num,
        this->q_seq_len, this->k_seq_len, this->maskSeqLength, this->qk_triangle, this->V_num, sparse_mode,
        this->block_per_core, this->ky);

    // 寻址模块核组的设置
    int32_t core_num = get_block_num();
    int32_t cur_core_index = get_block_idx();
    int32_t vector_id = get_subblockid(); // 0, 1
    address.set_core_info(core_num, cur_core_index, vector_id);

    diag_rowsum_gm = d_rowsum_gm;
    diag_rowmax_gm = d_rowmax_gm;

    // 寻址模块启动
    address.start();
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ inline void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::Run()
{
    // H1 keeps its existing mapper gate; H7 only opts into Vector-local work.
    ub_gap_enabled_ = (address.vc_tail_wave_active() || h7_layout_enabled_) && external_final_norm_ &&
        row8_enabled_ && use_expcast_;
    if (int8_pv_sec_blocks_ > 0) {
        RunInt8Pv();
        return;
    }
    set_atomic_none();
    set_mask_norm();
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    if (row8_enabled_ && use_expcast_) {
        // Whole-call row8 never changes the UB allocator. All inherited live
        // regions end at192480; this read-only512B cache survives every section.
        static_assert(192512 % 32 == 0 && 192512 >= 192480,
                      "ExpCast constant cache must be disjoint/aligned");
        static_assert(194048 + 512 <= 196352 && 194560 + 256 <= 196352, "ExpCast constants exceed usable UB");
        vc_laser_expcast_prepare_constants(
            reinterpret_cast<__ubuf__ half *>(vc_expcast_constants_addr()));
    }

    bool unirow_mode = false;       // ture: 三角阵，一行统一计算 (还未支持末尾tri mask)；false：一行分两个section计算

    UB_FOR_NORMALIZE ub_norm;
    allocate_ubuf_for_norm(&ub_norm); //  归一化在EXP计算完成之后，这里重新分配UB地址，不会影响rowmax计算
    UB_FOR_SHORT_LEN_ATTN_SCORE ub_short_seq_attn;                        // attention score （取代UB_FOR_EXP）
    int32_t tri_matrix_offset[2] = {0};                   // 三角块的offset

    // 大循环
    for (int times_sync_cube = 0; times_sync_cube < address.get_total_round(); times_sync_cube++) {
        wait_flag_dev(AIC2AIVFLAGID);
        // 开始计算
        int32_t sectionLoopTimes = qk_triangle == 0 ? 1 : 2;
        __ubuf__ float *fp32_test = reinterpret_cast<__ubuf__ float *>((uintptr_t)192 * 1024 - 128 * 4);
        int32_t rowmax_ub_offset = 0;
        int32_t record_rowmax_offset = 0;

        Address::FORWARD_SECTION_INFO section;
        address.get_section_info(times_sync_cube, section);
        // 最简单no_mask  example: section.sectionNum=2
        if (!address.is_running(times_sync_cube))
            section.sectionNum = 0;
        // 1head  section_num : 2    16head:  section_num : 4
        for (int32_t sectionLoop = 0; sectionLoop < section.sectionNum; sectionLoop++) {
            int32_t sectionBlockNum = section.sectionBlockNums[sectionLoop];
            int32_t maxRow = MAX_LENG_PER_UB_PROC / sectionBlockNum / 128;
            if (maxRow >= 32) {
                rowPerTime = 32;
            }
            else if (maxRow >= 16) {
                rowPerTime = 16;
            }
            else if (maxRow >= 8) {
                rowPerTime = 8;
            }
            else if (maxRow >= 4) {
                rowPerTime = 4;
            }
            else if (maxRow >= 2) {
                rowPerTime = 2;
            }
            else {
                rowPerTime = 1;
            }

            while ((128 / (2 * y_cube_num_per_line) / 2 / rowPerTime) == 0){           // 长序列
                rowPerTime /= 2;
            }
            if (section.sparseFlag && rowPerTime > 16) {
                rowPerTime = 16;
            }

            rowPerTime = row8_enabled_ ? 8 : 4;
            allocate_ubuf_for_short_seq_attn_score(&ub_short_seq_attn);
            const bool vc_prime_score = ub_gap_enabled_ && section.isTriangle == 0 &&
                !section.sparseFlag && rowPerTime == 8 && section.processLineNum == 64 &&
                sectionBlockNum > 0 && sectionBlockNum <= 32;
            PrepareQuantScaleSection(section.qScaleBlockIndex[sectionLoop],
                section.kScaleBlockIndex[sectionLoop], sectionBlockNum, ub_short_seq_attn,
                vc_prime_score, attn_score_gm + section.attentionScoreOffset +
                    section.sectionBlockOffset[sectionLoop]);

            diagExpMaxJMatUbAddr = ub_short_seq_attn.diagExpMaxJMatPingUbAddr;

            attention_score_short_double_line_one(sectionLoop, section.sectionNum, section.isTriangle,
                section.sectionBlockNums[sectionLoop], section.matrixMaskOffset, section.processLineNum,
                section.sectionBlockOffset[sectionLoop], section.isHeadSection[sectionLoop],
                section.isTailSection[sectionLoop], section.diagOffset[sectionLoop],
                attn_score_gm + section.attentionScoreOffset, attn_mask_gm, ub_short_seq_attn, section.sparseFlag, vc_prime_score);

            if (section.isTailSection[sectionLoop])
            {
                // ~~~~~~~~~~~~~~~~ ln_rowsum ~~~~~~~~~~~~~~
                __ubuf__ float * ljVectorUbAddr = ub_short_seq_attn.ljVectorUbAddr_fp32;
                __ubuf__ float * buf_for_diag_fp32 = ub_short_seq_attn.buf_for_diag_fp32;
                __ubuf__ float * tempUb = ub_short_seq_attn.buf_for_record_rowmax_fp32;

                __set_mask(64);
                // tempUb
                vector_dup(tempUb,                          // dst
                            (float)1,                                         // scalar
                            1, // repeat  fp16 每次是128数
                            1,                                         // dstBlockStride
                            1,                                         // srcBlockStride
                            8,                                         // dstRepeatStride
                            1);                                        // srcRepeatStride
                pipe_barrier(PIPE_V);

                vdiv(buf_for_diag_fp32, tempUb, ljVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
                if (use_expcast_ && row8_enabled_) {
                    // Every eligible section's numerator has raw-P4096x units.
                    // Denominator/history retain compensated original units.
                    vmuls(buf_for_diag_fp32, buf_for_diag_fp32, 0.000244140625f,
                          1, 1, 1, 8, 8);
                    pipe_barrier(PIPE_V);
                }
                set_vector_mask((uint64_t)-1, (uint64_t)-1);

                set_flag(PIPE_V, PIPE_S, EVENT_ID0);

                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                int32_t vector_id = get_subblockid();

                if (!external_final_norm_) {
                    // The fallback Cube still normalizes. Publish ones so
                    // the public output stage preserves those values.
                    form_diagmat(diagExpMaxJMatUbAddr, buf_for_diag_fp32, diag_rowsum_gm +
                        section.diagOffset[sectionLoop], 0, 64, vector_id, 0, 1);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    __set_mask(64);
                    vector_dup(buf_for_diag_fp32, (float)1, 1, 1, 1, 8, 1);
                    pipe_barrier(PIPE_V);
                    set_vector_mask((uint64_t)-1, (uint64_t)-1);
                }
                // Persistent global row coordinates, never the recycled
                // diagonal workspace ring. Both AIV halves write disjoint64s.
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                copy_ubuf_to_gm(log_sum_max_gm + section.rowmaxOffset[sectionLoop],
                    buf_for_diag_fp32, 0, 1, 8, 0, 0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
        }
        uint64_t mode4 = 2;
        uint64_t config4 = 1 | (mode4 << 4) | (AIV2AICFLAGID << 8);
        ffts_cross_core_sync(PIPE_MTE3, config4);
    }
}


template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::allocate_ubuf_for_short_seq_attn_score(UB_FOR_SHORT_LEN_ATTN_SCORE * ub_attn_score)
{
    if (row8_enabled_) {
        static_assert(sizeof(INPUT_T) == 2, "row8 needs FP16 score storage");
        static_assert(192480 + 1536 <= 194048, "row8 exceeds usable UB");
        const uintptr_t scratch_addr = ub_gap_enabled_ ? uintptr_t(256) : uintptr_t(512);
        const uintptr_t score0_addr = ub_gap_enabled_ ? uintptr_t(33536) : uintptr_t(33280);
        const uintptr_t score1_addr = ub_gap_enabled_ ? uintptr_t(100096) : uintptr_t(98816);
        ub_attn_score->buf_for_cacl_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(scratch_addr);
        ub_attn_score->buf_for_cacl_final_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(scratch_addr);
        ub_attn_score->buf_for_cacl_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>(scratch_addr);
        ub_attn_score->buf_for_cacl_final_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>(scratch_addr);
        ub_attn_score->buf_for_load_attn_score_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(score0_addr);
        ub_attn_score->pp_buf_for_attn_score_fp16[0] = reinterpret_cast<__ubuf__ INPUT_T *>(score0_addr);
        ub_attn_score->pp_buf_for_attn_score_fp16[1] = reinterpret_cast<__ubuf__ INPUT_T *>(score1_addr);
        ub_attn_score->vscale_gain_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(164352));
        ub_attn_score->diagExpMaxJMatPingUbAddr = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(172544));
        ub_attn_score->diagExpMaxJMatPongUbAddr = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(172544));
        ub_attn_score->buf_for_vbrcb_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(180736));
        ub_attn_score->buf_for_record_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(182784));
        ub_attn_score->buf_for_record_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(182784));
        ub_attn_score->cur_buf_for_vbrcb_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(183808));
        ub_attn_score->buf_for_vbrcb_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(183808));
        ub_attn_score->buf_for_diag_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(186880));
        ub_attn_score->maxJVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(187392));
        ub_attn_score->lastMaxJVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(187904));
        ub_attn_score->subMaxValueResultVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(188928));
        ub_attn_score->buf_for_subMaxValueResult_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(188928));
        ub_attn_score->subMaxValueResultVectorUbAddr_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(189440));
        ub_attn_score->ljVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(190464));
        ub_attn_score->ljVectorUbAddr_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(190720));
        ub_attn_score->lastLjVectorUbAddr = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(191232));
        ub_attn_score->vscale_coeff_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(192256));
        ub_attn_score->vscale_compact_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(vc_ub_gap_high(192384));
        ub_attn_score->vscale_row_fast_fp32 = reinterpret_cast<__ubuf__ float *>(vc_ub_gap_high(192448));
        // Unused mask aliases are valid; whole-call dense guard forbids mask DMA.
        ub_attn_score->buf_for_load_one_block_tri_mask_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>(uintptr_t(512));
        ub_attn_score->pp_buf_for_load_one_block_tri_mask_fp16[0] = reinterpret_cast<__ubuf__ INPUT_T *>(uintptr_t(512));
        ub_attn_score->pp_buf_for_load_one_block_tri_mask_fp16[1] = reinterpret_cast<__ubuf__ INPUT_T *>(uintptr_t(2560));
        return;
    }

    int32_t offset = 512;
    int32_t section_num = 8;

    ub_attn_score -> buf_for_cacl_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);      //  32K
    offset += MAX_LENG_PER_UB_PROC * SIZE_FP16;                                                               // 8k*4

    // 2k *4;
    ub_attn_score -> buf_for_vbrcb_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);     //  1K
    offset += BASE_BLOCK_SIDE_LEN * SIZE_FP16 * rowPerTime * 2;

    ub_attn_score -> buf_for_cacl_final_rowmax_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * 2 * rowPerTime * SIZE_FP16 * 2;

    // ub_attn_score -> buf_for_cacl_final_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);

    ub_attn_score -> buf_for_record_rowmax_fp32= reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN/2*ROUND_UP_8(rowPerTime)* SIZE_FP32 * 2;

    //  32K 无pingpong
    ub_attn_score -> cur_buf_for_vbrcb_rowmax_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * rowPerTime * SIZE_FP32;     // 精修

    offset = 512 + MAX_LENG_PER_UB_PROC * SIZE_FP32;
    //  fp16 attention score 32K
    ub_attn_score -> buf_for_load_attn_score_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += MAX_LENG_PER_UB_PROC * SIZE_FP16 * 2;

    ub_attn_score -> buf_for_diag_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN/2 * SIZE_FP32 * 2;

    //  1K
    ub_attn_score -> buf_for_load_one_block_tri_mask_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * rowPerTime * 2 * SIZE_FP16;     // 精修

    // Mj
    ub_attn_score -> maxJVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN/2 * 4 * SIZE_FP16;                                                   //  2K
    ub_attn_score -> lastMaxJVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN/2*section_num* 4 * SIZE_FP16;
    ub_attn_score -> subMaxValueResultVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN/2* 4 * SIZE_FP16;
    ub_attn_score -> subMaxValueResultVectorUbAddr_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN/2* 4 * SIZE_FP32;
    ub_attn_score -> ljVectorUbAddr = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * SIZE_FP16;
    ub_attn_score -> ljVectorUbAddr_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN * SIZE_FP32;
    ub_attn_score -> lastLjVectorUbAddr = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += BASE_BLOCK_SIDE_LEN/2*section_num * SIZE_FP16;
    ub_attn_score -> diagExpMaxJMatPingUbAddr = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);       // 32k
    offset += BASE_BLOCK_SIDE_LEN/2*BASE_BLOCK_SIDE_LEN* SIZE_FP32;

    // Existing dense rowPerTime=4 allocation ends at byte 174848.
    // Gains survive max/exp/rowsum scratch reuse until the section is complete.
    static_assert(174848 + 4096 + 128 <= 192 * 1024, "vscale UB exceeds 192 KiB");
    ub_attn_score -> vscale_gain_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += 32 * 4 * 16 * 2;
    ub_attn_score -> vscale_coeff_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += 32 * 4;
    // Compact half coefficients and one 32B per-Q-row safety record.
    static_assert(179168 <= 192 * 1024, "gain table UB exceeds 192 KiB");
    ub_attn_score -> vscale_compact_fp16 = reinterpret_cast<__ubuf__ INPUT_T *>((uintptr_t)offset);
    offset += 32 * 2;
    ub_attn_score -> vscale_row_fast_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += 8 * 4;

    ub_attn_score -> pp_buf_for_attn_score_fp16[1] = ub_attn_score -> buf_for_load_attn_score_fp16 +
        MAX_LENG_PER_UB_PROC;
    ub_attn_score -> pp_buf_for_attn_score_fp16[0] = ub_attn_score -> buf_for_load_attn_score_fp16;

    ub_attn_score -> pp_buf_for_load_one_block_tri_mask_fp16[1] =
        ub_attn_score -> buf_for_load_one_block_tri_mask_fp16 + BASE_BLOCK_SIDE_LEN * rowPerTime;
    ub_attn_score -> pp_buf_for_load_one_block_tri_mask_fp16[0] = ub_attn_score -> buf_for_load_one_block_tri_mask_fp16;
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::allocate_ubuf_for_norm (UB_FOR_NORMALIZE *ub_norm)
{
    int32_t offset = 512;

    int32_t sizeof_buf_for_load_O_fp32 = MAX_LENG_PER_UB_PROC * 4 * 2;  // ~ 64k        // 8192个FP32 + ping-pong
    int32_t sizeof_buf_for_load_rowsum_fp32 = MAX_LENG_PER_UB_PROC / HEAD_DIM * 4 * 2;      // ~0.5K 128个O对应1个rowsum
    int32_t sizeof_buf_for_brcb_rowsum_fp32 = MAX_LENG_PER_UB_PROC / HEAD_DIM * 2 * 4  * (32 / 4) ;   // 展开成32字节对齐

    ub_norm -> buf_for_load_O_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += sizeof_buf_for_load_O_fp32;

    ub_norm -> buf_for_load_rowsum_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += sizeof_buf_for_load_rowsum_fp32;

    ub_norm -> buf_for_brcb_rowsum_fp32 = reinterpret_cast<__ubuf__ float *>((uintptr_t)offset);
    offset += sizeof_buf_for_brcb_rowsum_fp32;

    ub_norm -> o_ping_pong_interval = MAX_LENG_PER_UB_PROC;
    ub_norm -> rowsum_ping_pong_interval = MAX_LENG_PER_UB_PROC / HEAD_DIM;
    ub_norm -> rowsum_brcb_ping_pong_interval = ub_norm -> rowsum_ping_pong_interval * (32 /4);
}

/**
UB每次处理信号的长度
三角阵拼接后，即使按左右两个section计算，也按最长的预留空间
**/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ inline void VectorForward<INPUT_T,
                                                   IF_BF16, WORKSPACE_T>::get_sub_seq_length_per_proc(int32_t k_seq_len,
                                                   int32_t block_num_per_full_line,
                                                   int32_t *sub_seq_length_per_proc) {

    // 分两个section处理，不会总是2的幂；求max时用折半的方法，就不行
    *sub_seq_length_per_proc = k_seq_len > MAX_LENG_PER_UB_PROC * 1 ? MAX_LENG_PER_UB_PROC: k_seq_len;

    // 序列小于MAX_LENG_PER_UB_PROC, 需要减半以支持ping-pong
    if (*sub_seq_length_per_proc < MAX_LENG_PER_UB_PROC && block_num_per_full_line > 1)
    {
        *sub_seq_length_per_proc = *sub_seq_length_per_proc / 2;   // (256)
    }
}


/***
非2的幂次长度，为了折半求vmax，需要进行padding
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::get_padding_info_for_row_max(int32_t total_block_num,   // 当前总共需要处理的block数量
                                                    int32_t *padding_block_num)
{
    auto tail_num = total_block_num % BLOCK_NUM_FOR_VMAX;  // 满足最大长度倍数的部分不需要padding

    if (tail_num == 0)
    {
        *padding_block_num = 0;
        return;
    }

    int32_t total_block = 2;

    while (total_block < BLOCK_NUM_FOR_VMAX) {
        if (tail_num <= total_block) {
            break;
        }
        total_block *= 2;
    }

    *padding_block_num = total_block - tail_num;
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::padding_for_row_max_or_rowsum(int32_t total_block_num,
    int32_t padding_block_num, int32_t ping_pong_flag, int32_t paddingType,
    __ubuf__ float * pp_buf_for_attn_score_fp16[]
                                           )
{
    if (padding_block_num == 0) {
        return;
    }

    auto tail_num = total_block_num % MAX_BLOCK_PER_ONE_PROC;
    __ubuf__ float *cur_buf_for_attn_score  = pp_buf_for_attn_score_fp16[ping_pong_flag];

    if (paddingType == 0)
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        float(PADDING_FOR_MAX), padding_block_num * rowPerTime * 2, 1, 1, 8, 8);
    else
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        float(0), padding_block_num * rowPerTime * 2, 1, 1, 8, 8);

    pipe_barrier(PIPE_V);
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::padding_for_row_max_or_rowsum2(int32_t total_block_num,
    int32_t padding_block_num, int32_t ping_pong_flag, int32_t paddingType,
    __ubuf__ INPUT_T * pp_buf_for_attn_score_fp16[])
{
    if (padding_block_num == 0) {
        return;
    }

    auto tail_num = total_block_num % MAX_BLOCK_PER_ONE_PROC;
    __ubuf__ INPUT_T *cur_buf_for_attn_score  = pp_buf_for_attn_score_fp16[ping_pong_flag];

    if (paddingType == 0)
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        INPUT_T(PADDING_FOR_MAX2), padding_block_num * rowPerTime, 1, 1, 8, 8);
    else
        vector_dup(cur_buf_for_attn_score + tail_num * BASE_BLOCK_SIDE_LEN * rowPerTime,
        INPUT_T(0), padding_block_num * rowPerTime, 1, 1, 8, 8);

    pipe_barrier(PIPE_V);
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::cacl_max(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num)
{
    // Tag：cur_block_num实际含义是次数，表面对折cur_block_num次后为2个block长度，即2 * 128
    auto cur_block_num = _block_num;


    while (cur_block_num > 1)
    {
        vmax(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * cur_block_num * rowPerTime,
            BASE_BLOCK_SIDE_LEN * cur_block_num * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);  // ~~ fp32
        pipe_barrier(PIPE_V);

        cur_block_num = cur_block_num / 2;
    }

    vmax(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * rowPerTime,
        BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
        1, 1, 1, 8, 8, 8);  // ~~ fp32
    pipe_barrier(PIPE_V);
}


// modi
/**
* 64个基本块以下求max
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::process_cacl_max(int32_t basic_block_num,
                                            int32_t padding_block_num,
                                            bool pp_first_section,
                                            __ubuf__ INPUT_T * cur_buf_for_attn_score,
                                            __ubuf__ INPUT_T * cur_buf_for_rowmax,
                                            __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16
                                            )
{
    // vmax:2k;  1k, 1k -->1k;  512, 512; ... ;64个数-->vcmax
    // vadd:                                            vcadd
    int32_t all_block_num = basic_block_num + padding_block_num;
    int32_t tail_block_num = all_block_num % 16;
    int32_t done_block_num = all_block_num / 16 * 16;
    bool from_buf_for_attn_score = false;

    if (all_block_num == 64)  // 写死就好
    {   // 64 blk to 32 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 32,
            32 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk,  // repeat
            1, 1, 1, 8, 8, 8);

        pipe_barrier(PIPE_V);
        cacl_max(cur_buf_for_rowmax, 16);
    }
    else if (all_block_num >= 48)  // 48(0)\50(2)\52(4)\56(8)
    {   // first 32 blk to 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 16,
            16 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk, // repeat
            1, 1, 1, 8, 8, 8);  // ~~ fp32
        pipe_barrier(PIPE_V);

        // blks between 32 and 48 compare with the previous 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 32,
            16 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);      // ~~ fp32
        pipe_barrier(PIPE_V);

        // comparing the last 8 blks with previous 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 8,
            8 * BASE_BLOCK_SIDE_LEN/ BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);           // ~~ fp32
        pipe_barrier(PIPE_V);

        cacl_max(cur_buf_for_rowmax, 4);
    }
    else if (vc_ub_gap_k32(basic_block_num) && padding_block_num == 0)
    {
        vc_pv_ub_gap::max(reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score),
                          reinterpret_cast<__ubuf__ half *>(cur_buf_for_rowmax));
    }
    else if (all_block_num >= 32)  // 32(0)\34(2)\36(4)\40(8)
    {
        // 32 blk to 16 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + vc_ub_gap_offset(BASE_BLOCK_SIDE_LEN * 16 * rowPerTime, basic_block_num),
            BASE_BLOCK_SIDE_LEN * 16 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);  // ~~ fp32
        pipe_barrier(PIPE_V);
        cacl_max(cur_buf_for_rowmax, 8);
    }
    else if (all_block_num >= 16)   // 16(0)\18(2)\20(4)\24(8)
    {
        // 16 blk to 8 blk
        vmax(cur_buf_for_rowmax,
             cur_buf_for_attn_score,
             cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 8 * rowPerTime,
            BASE_BLOCK_SIDE_LEN * 8 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,        // repeat
            1, 1, 1, 8, 8, 8);   // ~~ fp32
        pipe_barrier(PIPE_V);
        cacl_max(cur_buf_for_rowmax, 4);
    }


    if (tail_block_num == 8)
    {
        if (all_block_num < 16)
        {
            vmax(cur_buf_for_rowmax,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 4) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 4 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);  // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax,
                 cur_buf_for_rowmax,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 2 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                // ~~ fp32
            pipe_barrier(PIPE_V);
        }
        else
        {
            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 4) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 4 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);  // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 3 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                         // ~~ fp32
            pipe_barrier(PIPE_V);


            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 2 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                         // ~~ fp32
            pipe_barrier(PIPE_V);
        }

        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
            BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);                 // ~~ fp32  剩下128个FP32, 2组
        pipe_barrier(PIPE_V);
    }
    else if (tail_block_num == 4)
    {
        if (all_block_num < 16)
        {
            vmax(cur_buf_for_rowmax,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 2) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);  // ~~ fp32
            pipe_barrier(PIPE_V);
        }
        else
        {
            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 2) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 2 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);      // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * 2 * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);                // ~~ fp32
            pipe_barrier(PIPE_V);
        }

        vmax(cur_buf_for_rowmax,
             cur_buf_for_rowmax,
             cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
            BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
            1, 1, 1, 8, 8, 8);                // ~~ fp32
        pipe_barrier(PIPE_V);
    }
    else if (tail_block_num == 2)
    {
        if (all_block_num < 16)
        {
            vmax(cur_buf_for_rowmax,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
	    		 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 1) * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);   // ~~ fp32
            pipe_barrier(PIPE_V);
        }
        else
        {
            vmax(cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowPerTime,
	    		 cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * (done_block_num + 1) * rowPerTime,
                 BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                 1, 1, 1, 8, 8, 8);   // ~~ fp32
            pipe_barrier(PIPE_V);

            vmax(cur_buf_for_rowmax,
                 cur_buf_for_rowmax,
                 cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * rowPerTime,
                BASE_BLOCK_SIDE_LEN * 1 * rowPerTime / BLOCK_NUM_8 / data_num_per_blk,
                1, 1, 1, 8, 8, 8);   // ~~ fp32
            pipe_barrier(PIPE_V);
        }

    } // 没有其他分支了

    auto src_buf = from_buf_for_attn_score ? cur_buf_for_attn_score : cur_buf_for_rowmax;

    if (pp_first_section && buf_for_cacl_final_rowmax_fp16 != src_buf)
    {
        copy_ubuf_to_ubuf(buf_for_cacl_final_rowmax_fp16,
                      src_buf,
                      0,   // sid
                      rowPerTime,   // nBurst
                      128/16,   // lenBurst
                      0,   // srcStride
                      0);  // dstStride
        pipe_barrier(PIPE_V);
    }
}


template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::process_calc_sum(int32_t qk_triangle, PARAM_SHORT_SEQ_MAX param, int32_t ping_pong_flag,
    bool first_line, __gm__ WORKSPACE_T * attn_score_gm,
    __gm__ INPUT_T * attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
    bool sparse_flag, int32_t lines)
// 折半求
{
    // 8192段序列，一定会遇到末尾三角阵
    auto event_id = (ping_pong_flag == 0 ? EVENT_ID0 : EVENT_ID1);

    // 原始atten score;
    __ubuf__ INPUT_T * cur_buf_for_attn_score = ub_attn.pp_buf_for_attn_score_fp16[ping_pong_flag];

    // 这里可以复用，最后的结果存在 buf_for_cacl_short_(second)_final_rowmax_fp16
    __ubuf__ INPUT_T * cur_buf_for_rowmax = ub_attn.buf_for_cacl_rowmax_fp16;

    // 得到最后128个最大值 (section one & tow 会连着存放)
    __ubuf__ INPUT_T * cur_buf_for_final_rowmax = ub_attn.buf_for_cacl_final_rowmax_fp16;
    // Every guarded tree ends in the first four K128 rows of scratch. The
    // final horizontal instruction consumes these same bits in place; its
    // existing completion fence precedes any subsequent scratch overwrite.
    if (CanUseReductionScratch(param.section_block_num, param.section_padding_block_num)) {
        cur_buf_for_final_rowmax = cur_buf_for_rowmax;
    }

    // 存储最大值，最终需要返回到GM上
    __ubuf__ INPUT_T * cur_buf_for_record_rowmax = ub_attn.buf_for_record_rowmax_fp16; // 16ok; 8ok
    __ubuf__ INPUT_T * ljVectorUbAddr=ub_attn.ljVectorUbAddr;

    // 计算section one
    if (param.section_block_num > 0)
    {
        padding_for_row_max_or_rowsum2(param.section_block_num, param.section_padding_block_num, ping_pong_flag,
            PADDING_TYPE_ROWSUM, ub_attn.pp_buf_for_attn_score_fp16);
    }

    // 输出rowPertime*64
    if (vc_ub_gap_k32(param.section_block_num)) {
        vc_pv_ub_gap::sum(reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score),
                          reinterpret_cast<__ubuf__ half *>(cur_buf_for_rowmax));
    } else if (use_expcast_ && row8_enabled_) {
        vc_pv_scale_defer_sum_row8(
            reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score),
            reinterpret_cast<__ubuf__ half *>(cur_buf_for_rowmax),
            reinterpret_cast<__ubuf__ half *>(cur_buf_for_final_rowmax),
            param.section_block_num + param.section_padding_block_num);
    } else {
        process_cacl_wrap(param.section_block_num, param.section_padding_block_num, true,
            cur_buf_for_attn_score, cur_buf_for_rowmax, cur_buf_for_final_rowmax, 1);
    }  // 最后的结果在 cur_buf_for_final_rowmax
    // 保存UB位置offset, 跟lines相关；
    vcadd(ljVectorUbAddr+lines, cur_buf_for_final_rowmax, rowPerTime, 1, 1, 8, false);
    if (!vc_ub_gap_k32(param.section_block_num)) {
        pipe_barrier(PIPE_V);
    }
}


/**
* 8192长度以下的序列计算max
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::process_line_phase_one_for_short_seq_max(bool is_head_section,
    bool is_tail_section, int32_t qk_triangle, PARAM_SHORT_SEQ_MAX param, int32_t ping_pong_flag,
    bool first_line, __gm__ WORKSPACE_T * attn_score_gm, __gm__ INPUT_T * attn_mask_gm,
    UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool sparse_flag,
    int32_t lines, __ubuf__ INPUT_T* maxJVectorUbAddr,
    __ubuf__ INPUT_T* lastMaxJVectorUbAddr,
    __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr,
    int rowsPerDiag,
    int rowmax_build_step, bool score_preloaded)
// 折半求
{
    event_t event_ids[] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6};
    // 8192段序列，一定会遇到末尾三角阵
    auto event_id = (ping_pong_flag == 0 ? EVENT_ID0 : EVENT_ID1);

    // 原始atten score;
    __ubuf__ INPUT_T * cur_buf_for_attn_score_fp16 = ub_attn.pp_buf_for_attn_score_fp16[ping_pong_flag];

    // 这里可以复用，最后的结果存在 buf_for_cacl_short_(second)_final_rowmax_fp16
    __ubuf__ INPUT_T * cur_buf_for_rowmax = ub_attn.buf_for_cacl_rowmax_fp16;

    // 得到最后128个最大值 (section one & tow 会连着存放)
    __ubuf__ INPUT_T * cur_buf_for_final_rowmax = ub_attn.buf_for_cacl_final_rowmax_fp16;
    // Every guarded tree ends in the first four K128 rows of scratch. The
    // final horizontal instruction consumes these same bits in place; its
    // existing completion fence precedes any subsequent scratch overwrite.
    if (CanUseReductionScratch(param.section_block_num, param.section_padding_block_num)) {
        cur_buf_for_final_rowmax = cur_buf_for_rowmax;
    }

    // 32B对齐的最大值
    __ubuf__ INPUT_T *  cur_buf_for_vbrcb_rowmax_fp16 = ub_attn.buf_for_vbrcb_rowmax_fp16;

    // mask
    __ubuf__ INPUT_T * cur_buf_for_mask_fp32 = ub_attn.pp_buf_for_load_one_block_tri_mask_fp16[ping_pong_flag];
    // Tag:
    __ubuf__ INPUT_T * cur_buf_for_mask_fp16 = (ub_attn.pp_buf_for_load_one_block_tri_mask_fp16[ping_pong_flag] +
        64 * rowPerTime);

    __ubuf__ INPUT_T * cur_buf_for_head_mask = ub_attn.pp_buf_for_load_one_block_tri_mask_fp16[ping_pong_flag] +
        256 * rowPerTime;
    __ubuf__ INPUT_T * cur_buf_for_head_mask_fp16 = (__ubuf__ INPUT_T *)(cur_buf_for_head_mask + 64 * rowPerTime);

    // 存储最大值，最终需要返回到GM上
    __ubuf__ float * cur_buf_for_record_rowmax = ub_attn.buf_for_record_rowmax_fp32; // 16ok; 8ok
    __ubuf__ float * cur_buf_for_vbrcb_rowmax_fp32 = ub_attn.cur_buf_for_vbrcb_rowmax_fp32;

    __ubuf__ float * cur_buf_for_score_fp32 = (__ubuf__ float *)ub_attn.buf_for_cacl_rowmax_fp16;
    // 读取Score;

    if (!score_preloaded) {
    vc_ub_gap_load(cur_buf_for_attn_score_fp16,
        attn_score_gm + param.section_start_line_offset, param.section_block_num);
    }

    int32_t cur_core_index = get_block_idx();
    int32_t vector_id = get_subblockid();

    bool sparse_tail_mask_flag =
        sparse_flag && (param.apply_tri_mask == TRI_MATRIX_TAIL || param.apply_tri_mask == TRI_MATRIX_HEAD_AND_TAIL);
    bool sparse_head_mask_flag =
        sparse_flag && (param.apply_tri_mask == TRI_MATRIX_HEAD || param.apply_tri_mask == TRI_MATRIX_HEAD_AND_TAIL);

    // 一个tri matrix
    int32_t srcGap = rowPerTime == 1 ? 0: maskSeqLength - BASE_BLOCK_SIDE_LEN;
    if ((qk_triangle == 1 && is_tail_section) || sparse_tail_mask_flag)
    {
        copy_gm_to_ubuf(
            cur_buf_for_mask_fp16,
            attn_mask_gm + param.section_mask_offset,
            0,
            // sid 一般0
            rowPerTime,
            BASE_BLOCK_SIDE_LEN / 16,               // burst_len 32B unit
            srcGap / 16,     // src stride 即burst stride
            0);
    }
    if (sparse_head_mask_flag) {
        copy_gm_to_ubuf(
            cur_buf_for_head_mask_fp16,
            attn_mask_gm + param.section_mask_offset + 1,
            0,                  // sid 一般0
            rowPerTime,  // repeat times
            BASE_BLOCK_SIDE_LEN / 16,  // burst_len 32B unit  ~~ fp16: 128 * 2 / 32
            srcGap / 16,     // src stride 即burst stride // src gap // gm中连续存储，
            0); // dst stride
    }
    // Prefetched scores were waited for by the section driver. The guarded
    // path has no mask DMA; fallback retains the original score/mask fence.
    if (!score_preloaded) {
        set_flag(PIPE_MTE2, PIPE_V, event_id);
        wait_flag(PIPE_MTE2, PIPE_V, event_id);
    }

    ApplyQuantScoreScale(cur_buf_for_attn_score_fp16, param.section_block_num, ub_attn);

    if ((is_tail_section) && (windowLen != 0))
    {
        int align_size = 256;
        int tailLen = (align_size - windowLen) % BASE_BLOCK_SIDE_LEN;
        int pad_block_num = 1;
        half PADDING_VAL = -60000;
        if (windowLen >= 128) {
            vector_dup(cur_buf_for_attn_score_fp16 + vc_ub_gap_offset(rowPerTime * (param.section_block_num - 1) * BASE_BLOCK_SIDE_LEN, param.section_block_num),
            (INPUT_T)PADDING_VAL,
            rowPerTime,
            1,
            1,
            8,
            1);
            pipe_barrier(PIPE_V);
            pad_block_num = 2;
        }
        if (tailLen != 0) {
            __set_reverse_mask(tailLen);
            vector_dup(cur_buf_for_attn_score_fp16 + vc_ub_gap_offset(rowPerTime *
                (param.section_block_num - pad_block_num) * BASE_BLOCK_SIDE_LEN, param.section_block_num),
                (INPUT_T)PADDING_VAL,
                rowPerTime,
                1,
                1,
                8,
                1);
        }
        pipe_barrier(PIPE_V);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
    }

    // 计算section one
    if (param.section_block_num > 0 && param.section_padding_block_num > 0)
    {
        padding_for_row_max_or_rowsum2(param.section_block_num, param.section_padding_block_num,
            ping_pong_flag, PADDING_TYPE_ROWMAX, ub_attn.pp_buf_for_attn_score_fp16);
    }

    process_cacl_max(param.section_block_num, param.section_padding_block_num, true, cur_buf_for_attn_score_fp16,
        cur_buf_for_rowmax, cur_buf_for_final_rowmax);  // 最后的结果在 cur_buf_for_final_rowmax

    // 4个max;
    vcmax(maxJVectorUbAddr, cur_buf_for_final_rowmax, rowPerTime, 1, 1, 8, (Order_t)0b10);
    pipe_barrier(PIPE_V);

    const bool vc_early_max_signal = use_expcast_ && row8_enabled_ && vc_ub_gap_k32(param.section_block_num);
    if (is_head_section && vc_early_max_signal) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    }

    if (!is_head_section && vc_early_max_signal && rowPerTime == 8) {
        // Interleave subMax chain (mask=8) and broadcast->bias->scratch chain (mask=-1)
        // so 8 serial pipe_barriers collapse to 4 (100% bit-exact, zero extra UB).
        __ubuf__ half *bias_ub = reinterpret_cast<__ubuf__ half *>(vc_expcast_bias_addr());
        __ubuf__ half *scratch_ub = reinterpret_cast<__ubuf__ half *>(ub_attn.buf_for_cacl_rowmax_fp16);
        __ubuf__ half *brcb_ub = reinterpret_cast<__ubuf__ half *>(cur_buf_for_vbrcb_rowmax_fp16);

        __set_mask(8);
        vmax(maxJVectorUbAddr, maxJVectorUbAddr, lastMaxJVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);

        // Stage 1: subMax=lastMax-maxJ (mask=8) || vbrcb(brcb, maxJ) (mask=-1)
        vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr, maxJVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcb_ub),
            reinterpret_cast<__ubuf__ uint16_t *>(maxJVectorUbAddr), 1, 8, 1);
        pipe_barrier(PIPE_V);

        // Stage 2: exp(subMax) (mask=8) || bias = brcb * -1477 (mask=-1)
        __set_mask(8);
        vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 8);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        vmuls(bias_ub, brcb_ub, static_cast<half>(-1477.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Stage 3: subMax += eps (mask=8) || bias += 27600 (mask=-1)
        __set_mask(8);
        vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, FP16_SMALL_NUM, 1, 1, 1, 8, 8);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        vadds(bias_ub, bias_ub, static_cast<half>(27600.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        // Stage 4: subMax_f32 = f162f32(subMax) (mask=8) || tile bias 16x -> scratch (mask=-1)
        __set_mask(8);
        vconv_f162f32(ub_attn.subMaxValueResultVectorUbAddr_fp32 + lines,
                      subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        vadds(scratch_ub, bias_ub, static_cast<half>(0.0f), 16, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    } else if (is_head_section && vc_early_max_signal && rowPerTime == 8) {
        __ubuf__ half *bias_ub = reinterpret_cast<__ubuf__ half *>(vc_expcast_bias_addr());
        __ubuf__ half *scratch_ub = reinterpret_cast<__ubuf__ half *>(ub_attn.buf_for_cacl_rowmax_fp16);
        __ubuf__ half *brcb_ub = reinterpret_cast<__ubuf__ half *>(cur_buf_for_vbrcb_rowmax_fp16);
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcb_ub),
            reinterpret_cast<__ubuf__ uint16_t *>(maxJVectorUbAddr), 1, 8, 1);
        pipe_barrier(PIPE_V);
        vmuls(bias_ub, brcb_ub, static_cast<half>(-1477.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(bias_ub, bias_ub, static_cast<half>(27600.0f), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(scratch_ub, bias_ub, static_cast<half>(0.0f), 16, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    } else {
    if (!is_head_section) {
        // 更新rowmax：
        int BLOCK_SIZE_64=64;
        int BLOCK_SIZE_8=8;
        event_t event_ids[] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6};

        __set_mask(rowPerTime);
        vmax(maxJVectorUbAddr,
            maxJVectorUbAddr,
            lastMaxJVectorUbAddr,
            1, 1, 1, 1,
            BLOCK_SIZE_64 / BLOCK_SIZE_8,
            BLOCK_SIZE_64 / BLOCK_SIZE_8,
            BLOCK_SIZE_64 / BLOCK_SIZE_8);
        pipe_barrier(PIPE_V);

        vsub(subMaxValueResultVectorUbAddr, lastMaxJVectorUbAddr, maxJVectorUbAddr, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vexp(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        vadds(subMaxValueResultVectorUbAddr, subMaxValueResultVectorUbAddr, FP16_SMALL_NUM, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        if (ub_gap_enabled_ && row8_enabled_ && rowPerTime == 8) {
            vconv_f162f32(ub_attn.subMaxValueResultVectorUbAddr_fp32 + lines,
                          subMaxValueResultVectorUbAddr, 1, 1, 1, 8, 4);
            pipe_barrier(PIPE_V);
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
        } else {
            set_vector_mask((uint64_t)-1, (uint64_t)-1);
            set_flag(PIPE_V, PIPE_S, event_ids[rowmax_build_step]);
        }
    }

    if (rowPerTime == 4 || (row8_enabled_ && rowPerTime == 8)) {
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(cur_buf_for_vbrcb_rowmax_fp16),
            reinterpret_cast<__ubuf__ uint16_t *>(maxJVectorUbAddr), 1, 8, 1);
        pipe_barrier(PIPE_V);
    } else {
        vconv_f162f32(cur_buf_for_record_rowmax, maxJVectorUbAddr, 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    
        int32_t vbrcbRepeatTimes = (rowPerTime + 7) / 8;
        __set_mask(rowPerTime);
        // Tag：注意vector指令的src 地址都需要32位对齐！      不然 会报错
        vbrcb((__ubuf__ uint32_t *)cur_buf_for_vbrcb_rowmax_fp32, (__ubuf__ uint32_t *)cur_buf_for_record_rowmax,
            2, 8, vbrcbRepeatTimes);
        pipe_barrier(PIPE_V);
    
        vbrcb((__ubuf__ uint32_t *)cur_buf_for_vbrcb_rowmax_fp32 + 8, (__ubuf__ uint32_t *)cur_buf_for_record_rowmax,
            2, 8, vbrcbRepeatTimes);
        pipe_barrier(PIPE_V);
    
        set_vector_mask((uint64_t)-1, (uint64_t)-1);
    
        vconv_f322f16(cur_buf_for_vbrcb_rowmax_fp16, cur_buf_for_vbrcb_rowmax_fp32, 1, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }
    }
}


template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::process_line_phase_one_for_short_seq_exp_and_rowsum(int32_t qk_triangle,
    PARAM_SHORT_SEQ_MAX param, int32_t ping_pong_flag, __gm__ WORKSPACE_T * attn_score_gm,
    __gm__ INPUT_T * attn_mask_gm, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, int32_t offset, int32_t lines, bool sparse_flag)
{
    auto event_id = (ping_pong_flag == 0 ? EVENT_ID0 : EVENT_ID1);

    __ubuf__ INPUT_T * cur_buf_for_attn_score_fp16 = ub_attn.pp_buf_for_attn_score_fp16[ping_pong_flag];

    __ubuf__ INPUT_T *  cur_buf_for_vbrcb_rowmax_fp16 = ub_attn.buf_for_vbrcb_rowmax_fp16;

    if (use_expcast_ && row8_enabled_ && param.section_block_num == 32) {
        // The frozen row8 allocator ends at192480; immutable constants occupy
        // [192512,193024). This separate row-bias workspace cannot alias either.
        static_assert(193024 % 32 == 0 && 193024 + 256 + 512 <= 196352,
                      "Folded row bias exceeds the disjoint row8 UB reserve");
        if (vc_ub_gap_k32(param.section_block_num)) {
            const int32_t max_lines_round = (lines / rowPerTime) * 16;
            vc_pv_ub_gap::probability(
                reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score_fp16),
                reinterpret_cast<__ubuf__ half *>(cur_buf_for_vbrcb_rowmax_fp16),
                reinterpret_cast<__ubuf__ half *>(vc_expcast_bias_addr()),
                reinterpret_cast<__ubuf__ half *>(vc_expcast_constants_addr()),
                reinterpret_cast<__ubuf__ half *>(ub_attn.buf_for_cacl_rowmax_fp16),
                reinterpret_cast<__ubuf__ half *>(ub_attn.maxJVectorUbAddr + max_lines_round));
        } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
        vc_pv_scale_defer_raw_folded(
            reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score_fp16),
            reinterpret_cast<__ubuf__ half *>(cur_buf_for_vbrcb_rowmax_fp16),
            reinterpret_cast<__ubuf__ half *>(vc_expcast_bias_addr()),
            reinterpret_cast<__ubuf__ float *>(ub_attn.buf_for_cacl_rowmax_fp16),
            param.section_block_num,
            reinterpret_cast<__ubuf__ half *>(vc_expcast_constants_addr()));
        }
    } else {
    // 减去最大值
    //    S-max
    if (rowPerTime < 16) {
        if (rowPerTime == 1) {
            vsub(cur_buf_for_attn_score_fp16, cur_buf_for_attn_score_fp16, cur_buf_for_vbrcb_rowmax_fp16,
            param.section_block_num * 2, 1, 1, 0, 8, 8, 0);
            pipe_barrier(PIPE_V);
        } else {


            if (row8_enabled_) {
                for (int32_t i = 0; i < 8; ++i) {
                    vsub(cur_buf_for_attn_score_fp16 + i * 128,
                        cur_buf_for_attn_score_fp16 + i * 128,
                        cur_buf_for_vbrcb_rowmax_fp16 + i * 16,
                        param.section_block_num, 1, 1, 0, 64, 64, 0);
                }
                pipe_barrier(PIPE_V);
            } else if (rowPerTime == 4) {
                // A row writes [block*512 + row*128, +128). All four rows
                // are disjoint, and their maxima are immutable/read-only.
                // Keep one completion fence before the following native Exp.
                for (int32_t i = 0; i < 4; ++i) {
                    vsub(cur_buf_for_attn_score_fp16 + i * 128,
                        cur_buf_for_attn_score_fp16 + i * 128,
                        cur_buf_for_vbrcb_rowmax_fp16 + i * 16,
                        param.section_block_num,
                        1, 1, 0, 32, 32, 0);
                }
                pipe_barrier(PIPE_V);
            } else {
                for (int32_t i = 0 ;i < rowPerTime; i++){            // 0-128: 0-64 65-128---------  0-7       129-256
                    vsub(cur_buf_for_attn_score_fp16 + i * 128,
                        cur_buf_for_attn_score_fp16 + i * 128,
                        cur_buf_for_vbrcb_rowmax_fp16 + i * 16,
                        param.section_block_num,
                            1, 1, 0, rowPerTime * 8, rowPerTime * 8, 0);
                    pipe_barrier(PIPE_V);
                }
            }
        }
    }
    else {
        for (int32_t i = 0 ;i < param.section_block_num; i++) {
            vsub(cur_buf_for_attn_score_fp16 + i * 128 * rowPerTime,
                    cur_buf_for_attn_score_fp16 + i * 128 * rowPerTime,
                    cur_buf_for_vbrcb_rowmax_fp16,
                    rowPerTime, 1, 1, 0, 16, 16, 1);
            pipe_barrier(PIPE_V);
            vsub(cur_buf_for_attn_score_fp16 + i * 128 * rowPerTime + 64,
                    cur_buf_for_attn_score_fp16 + i * 128 * rowPerTime + 64,
                    cur_buf_for_vbrcb_rowmax_fp16,
                    rowPerTime, 1, 1, 0, 16, 16, 1);
            pipe_barrier(PIPE_V);
        }
    }
    //  128/64=2
    if (use_expcast_) {
    // ExpCast only: reuse completed max-reduction scratch, then rebuild it for row sum.
    static_assert(sizeof(INPUT_T) == 2, "ExpCast requires 16-bit Laser input");
    static_assert(MAX_LENG_PER_UB_PROC * sizeof(INPUT_T) >= 8192 * sizeof(float),
                  "ExpCast needs 32 KiB of existing row-max scratch");
    static_assert(BASE_BLOCK_SIDE_LEN == 128, "ExpCast chunks require 128-element blocks");
    if (row8_enabled_) {
        vc_pv_scale_defer_raw_inplace(
            reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score_fp16),
            reinterpret_cast<__ubuf__ float *>(ub_attn.buf_for_cacl_rowmax_fp16),
            param.section_block_num * rowPerTime * BASE_BLOCK_SIDE_LEN,
            reinterpret_cast<__ubuf__ half *>(vc_expcast_constants_addr()));
    } else {
    vc_laser_expcast_probability(
        reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score_fp16),
        reinterpret_cast<__ubuf__ float *>(ub_attn.buf_for_cacl_rowmax_fp16),
        param.section_block_num * rowPerTime * BASE_BLOCK_SIDE_LEN);
    }
    } else {
    if (row8_enabled_) {
        const int repeats = param.section_block_num * rowPerTime;
        for (int begin = 0; begin < repeats; begin += 128) {
            const int count = repeats - begin < 128 ? repeats - begin : 128;
            vexp(cur_buf_for_attn_score_fp16 + begin * 128,
                cur_buf_for_attn_score_fp16 + begin * 128, count, 1, 1, 8, 8);
        }
    } else {
    vexp(cur_buf_for_attn_score_fp16, cur_buf_for_attn_score_fp16, param.section_block_num * rowPerTime *
        BASE_BLOCK_SIDE_LEN / BLOCK_NUM_8 / data_num_per_blk,   // 5 * 128 * 8   / 64    5 * 2 * 8
        1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    }

    }

    set_flag(PIPE_V, PIPE_MTE3, event_id);
    wait_flag(PIPE_V, PIPE_MTE3, event_id);

    //  一开始total_offset_fp32=0;
    int32_t total_offset_fp16 = param.section_start_line_offset;
    vc_ub_gap_store(reinterpret_cast<__gm__ half *>(attn_score_gm + total_offset_fp16),
        reinterpret_cast<__ubuf__ half *>(cur_buf_for_attn_score_fp16), param.section_block_num);
    process_calc_sum(qk_triangle,
                        param,
                        ping_pong_flag,
                        lines == 0,
                        attn_score_gm,
                        attn_mask_gm,
                        ub_attn,
                        sparse_flag,
                        lines);
}
template<typename INPUT_T, bool IF_BF16, typename WORKSPACE_T
 > __aicore__ __inline__ void VectorForward<INPUT_T, IF_BF16, WORKSPACE_T
 >::add_max_wrap(__ubuf__ INPUT_T * dest_addr, __ubuf__ INPUT_T * src_addr, __ubuf__ INPUT_T * src_addr2, int32_t rpt,
    int32_t dst_stride, int32_t src_stride, int32_t src_stride2, int32_t dst_rpt_stride, int32_t src_rpt_stride,
    int32_t src_rpt_stride2, int32_t optcode) {
        if (optcode==2) {
            vmax(dest_addr, src_addr, src_addr2, rpt, dst_stride, src_stride, src_stride2, dst_rpt_stride,
                src_rpt_stride, src_rpt_stride2);
        }else if (optcode==1) {
            vadd(dest_addr, src_addr, src_addr2, rpt, dst_stride, src_stride, src_stride2, dst_rpt_stride,
                src_rpt_stride, src_rpt_stride2);
        }
    }
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::cacl_wrap(__ubuf__ INPUT_T * buf_for_cacl, int32_t _block_num, int32_t optcode)
{
    auto cur_block_num = _block_num;
    auto repeat_factor = BASE_BLOCK_SIDE_LEN / (256 / SIZE_FP16);
    while (cur_block_num > 1)
    {
        add_max_wrap(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * cur_block_num * rowPerTime,
            cur_block_num * repeat_factor * rowPerTime, 1, 1, 1, 8, 8, 8, optcode);  // ~~ fp32
        pipe_barrier(PIPE_V);

        cur_block_num = cur_block_num / 2;
    }

    add_max_wrap(buf_for_cacl, buf_for_cacl, buf_for_cacl + BASE_BLOCK_SIDE_LEN * rowPerTime,
        repeat_factor * rowPerTime, 1, 1, 1, 8, 8, 8, optcode);  // ~~ fp32
    pipe_barrier(PIPE_V);
}
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>
::process_cacl_wrap(int32_t basic_block_num, int32_t padding_block_num, bool pp_first_section,
                    __ubuf__ INPUT_T * cur_buf_for_attn_score, __ubuf__ INPUT_T * cur_buf_for_rowmax,
                    __ubuf__ INPUT_T * buf_for_cacl_final_rowmax_fp16, int32_t optcode)
{
    int32_t all_block_num = basic_block_num + padding_block_num;
    int32_t tail_block_num = all_block_num % 16;
    int32_t done_block_num = all_block_num / 16 * 16;
    bool from_buf_for_attn_score = false;
    int32_t threshold = 64;
    int32_t sumrep = 0;
    int32_t rowfactor = all_block_num<48 ? rowPerTime : 1;
    if (all_block_num>=16) {
        while (threshold>all_block_num) {
            threshold/=2;
        }
        threshold /= 2;
        sumrep = BASE_BLOCK_SIDE_LEN * threshold / (256 / SIZE_FP16);
        add_max_wrap(cur_buf_for_rowmax, cur_buf_for_attn_score, cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN *
            threshold * rowfactor, sumrep * rowfactor,
            1, 1, 1, 8, 8, 8, optcode);
        pipe_barrier(PIPE_V);
        if (all_block_num>=48&&all_block_num<64) {
            add_max_wrap(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * 32,
            sumrep, 1, 1, 1, 8, 8, 8, optcode);
            pipe_barrier(PIPE_V);
            threshold = 8;
            add_max_wrap(cur_buf_for_rowmax, cur_buf_for_rowmax, cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * threshold,
            16, 1, 1, 1, 8, 8, 8, optcode);
            pipe_barrier(PIPE_V);
        }
        cacl_wrap(cur_buf_for_rowmax, threshold/2, optcode);
    }

    rowfactor=rowPerTime;
    if (tail_block_num>0) {
        int32_t tail_threshold = 8;
        while (tail_threshold>=2) {
            if (tail_threshold==tail_block_num) {
                break;
            }
            tail_threshold /=2;
        }
        if (tail_threshold==1) {
            return;
        }
        tail_threshold /= 2;
        sumrep = BASE_BLOCK_SIDE_LEN * tail_threshold / (256 / SIZE_FP16);
        auto bufstart = cur_buf_for_rowmax + BASE_BLOCK_SIDE_LEN * (int32_t)(all_block_num>=16) * rowfactor;
        auto tailstart = cur_buf_for_attn_score + BASE_BLOCK_SIDE_LEN * done_block_num * rowfactor;
        add_max_wrap(bufstart, tailstart, tailstart + BASE_BLOCK_SIDE_LEN * tail_threshold * rowfactor,
            sumrep * rowfactor, 1, 1, 1, 8, 8, 8, optcode);
        pipe_barrier(PIPE_V);
        tail_threshold /= 2;
        if (tail_threshold>=1) {
            cacl_wrap(bufstart, tail_threshold, optcode);
        }
        pipe_barrier(PIPE_V);
        if (all_block_num>=16) {
            add_max_wrap(cur_buf_for_rowmax, cur_buf_for_rowmax, bufstart, 2 * rowfactor, 1, 1, 1, 8, 8, 8, optcode);
            pipe_barrier(PIPE_V);
        }
    }

    auto src_buf = from_buf_for_attn_score ? cur_buf_for_attn_score : cur_buf_for_rowmax;

    if (buf_for_cacl_final_rowmax_fp16 != src_buf) {
        copy_ubuf_to_ubuf(buf_for_cacl_final_rowmax_fp16,
                        src_buf,
                        0,   // sid
                        rowfactor,   // nBurst
                        128/16,   // lenBurst
                        0,   // srcStride
                        0);  // dstStride
        pipe_barrier(PIPE_V);
    }
}
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::form_diagmat(__ubuf__ float * diagmataddr, __ubuf__ float * vecaddr,
    __gm__ float * gm_addr, int step, int rowsPerDiag, int32_t vector_id, int32_t ping_pong_flag, int type) {
    if (row8_enabled_) {
        event_t event_ids[] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6};
        if (type == 0) {
            const int group = step / 2;
            const int local_row = (step % 2) * 16;
            const bool vc_diag_vector = ub_gap_enabled_ && rowsPerDiag == 16 &&
                step >= 0 && step < 4 && (vector_id == 0 || vector_id == 1);
            if (vc_diag_vector) {
                // Four 16-row slots in diagmataddr are disjoint; caller drains
                // MTE3->V once at section end before the next section's zero-dup.
                set_vector_mask(uint64_t(0), uint64_t(0x8040201008040201ULL));
                vadds(reinterpret_cast<__ubuf__ int32_t *>(
                          diagmataddr + group * 1024 + local_row * 33),
                      reinterpret_cast<__ubuf__ int32_t *>(vecaddr),
                      int32_t(0), 2, 4, 0, 33, 1);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);
                set_flag(PIPE_V, PIPE_MTE3, event_ids[step]);
                wait_flag(PIPE_V, PIPE_MTE3, event_ids[step]);
                copy_ubuf_to_gm(gm_addr + step * 16 * 128 + vector_id * 64 + group * 32,
                    diagmataddr + group * 1024 + local_row * 32, 0, 16, 4, 0, 12);
            } else {
                wait_flag(PIPE_MTE3, PIPE_S, event_ids[step]);
                for (int line = 0; line < rowsPerDiag; ++line) {
                    diagmataddr[group * 1024 + (local_row + line) * 33] = vecaddr[line];
                }
                set_flag(PIPE_S, PIPE_MTE3, event_ids[step]);
                wait_flag(PIPE_S, PIPE_MTE3, event_ids[step]);
                copy_ubuf_to_gm(gm_addr + step * 16 * 128 + vector_id * 64 + group * 32,
                    diagmataddr + group * 1024 + local_row * 32, 0, 16, 4, 0, 12);
                set_flag(PIPE_MTE3, PIPE_S, event_ids[step + 1]);
            }
        } else {
            for (int line = 0; line < rowsPerDiag; ++line) {
                diagmataddr[(line / 32) * 1024 + (line % 32) * 33] = vecaddr[line];
            }
            set_flag(PIPE_S, PIPE_MTE3, event_ids[step]);
            wait_flag(PIPE_S, PIPE_MTE3, event_ids[step]);
            for (int group = 0; group < 2; ++group) {
                copy_ubuf_to_gm(gm_addr + group * 32 * 128 + vector_id * 64 + group * 32,
                    diagmataddr + group * 1024, 0, 32, 4, 0, 12);
            }
        }
        return;
    }

    event_t event_ids[] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6};
    int stepshift=rowsPerDiag*BASE_BLOCK_LENGTH*(step);         // 16*128 32*128

    int init=step*rowsPerDiag+vector_id*BASE_BLOCK_LENGTH/2;    // 对角线上偏移

    // rowmax
    if (type==0) {
        // rowmax diag
        wait_flag(PIPE_MTE3, PIPE_S, event_ids[step]);
        for (int line=0;line<rowsPerDiag;line++) {
                int lineshift=init+(BASE_BLOCK_LENGTH)*line;
                (diagmataddr+stepshift)[lineshift+line]=vecaddr[line];
            }
    }
    else {
        // rowsum diag
        for (int line=0;line<rowsPerDiag;line++) {
                int lineshift=init+(BASE_BLOCK_LENGTH)*line;
                (diagmataddr+stepshift)[lineshift+line]=vecaddr[line];
            }
    }

    set_flag(PIPE_S, PIPE_MTE3, event_ids[step]);
    wait_flag(PIPE_S, PIPE_MTE3, event_ids[step]);

    copy_ubuf_to_gm(gm_addr+stepshift, diagmataddr+stepshift,
        0,
        1,
        BASE_BLOCK_LENGTH*rowsPerDiag*SIZE_FP32/32, 0, 0);
    if (type==0) {
        set_flag(PIPE_MTE3, PIPE_S, event_ids[step + 1]);
    }
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::updateRowsum(__ubuf__ float* ljVectorUbAddr,
                __ubuf__ float* lastLjVectorUbAddr,
                __ubuf__ float* subMaxValueResultVectorUbAddr,
                __ubuf__ float* tempUbAddr)
{
        vmul((__ubuf__ float *)tempUbAddr,  // l_j
                subMaxValueResultVectorUbAddr,
                lastLjVectorUbAddr,  // l_j-1
                1,                   // repeat
                1,
                1,
                1,
                8,
                8,
                8);
        pipe_barrier(PIPE_V);

        vadd(ljVectorUbAddr,
                ljVectorUbAddr,  // row_sum
                tempUbAddr,
                1,  // repeat
                1,
                1,
                1,
                8,
                8,
                8);
        pipe_barrier(PIPE_V);
}
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::backupMaxandSum(__ubuf__ float* ljVectorUbAddr,
                    __ubuf__ float* lastLjVectorUbAddr,
                    __ubuf__ INPUT_T* maxJVectorUbAddr,
                    __ubuf__ INPUT_T* lastMaxJVectorUbAddr)
{
    copy_ubuf_to_ubuf(lastLjVectorUbAddr,
                      ljVectorUbAddr,
                      0,   // sid
                      1,   // nBurst
                      64/8,   // lenBurst
                      0,   // srcStride
                      0);  // dstStride
    pipe_barrier(PIPE_V);

    copy_ubuf_to_ubuf(lastMaxJVectorUbAddr,
                      maxJVectorUbAddr,
                      0,   // sid
                      1,   // nBurst
                      256/16,   // lenBurst //8nums;
                      0,   // srcStride
                      0);  // dstStride
    pipe_barrier(PIPE_V);
}
/**
* 短序列一次拷贝
*/
template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::attention_score_short_double_line_one(int32_t sectionLoop, int32_t sectionNum,
    int32_t qk_triangle,       // 是否倒三角
    int32_t section_block_nums,
    int32_t tri_matrix_mask_offset,   // 128*128的三角阵中取第n行
    int32_t each_vector_proc_line_num,
    int32_t local_section_start_line_offset,
    bool is_head_section,
    bool is_tail_section,
    int32_t diag_offset,
    __gm__ WORKSPACE_T * __restrict__ attn_score_gm,
    __gm__ INPUT_T * __restrict__ attn_mask_gm,
    UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn, bool sparse_flag, bool first_score_preloaded)
{
    event_t event_ids[] = {EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6};

    // 只能支持8192以下的序列，否则没法一次拷贝一个完整行
    PARAM_SHORT_SEQ_MAX param_ping_pong[2] = {0};
    param_ping_pong[0].section_start_line_offset = local_section_start_line_offset;
    param_ping_pong[0].section_block_num = section_block_nums;
    param_ping_pong[0].record_rowmax_offset = 0;

    param_ping_pong[1].section_start_line_offset =
        local_section_start_line_offset + BASE_BLOCK_SIDE_LEN * rowPerTime;  // pong和ping相差rowPerTime行
    param_ping_pong[1].section_block_num = section_block_nums;
    param_ping_pong[1].record_rowmax_offset = 0;

    get_padding_info_for_row_max(param_ping_pong[0].section_block_num, &param_ping_pong[0].section_padding_block_num);
    param_ping_pong[1].section_padding_block_num = param_ping_pong[0].section_padding_block_num;
    param_ping_pong[0].section_mask_offset = tri_matrix_mask_offset;
    param_ping_pong[1].section_mask_offset = tri_matrix_mask_offset + maskSeqLength * rowPerTime;
    if (qk_triangle == 1)
    {
        param_ping_pong[0].section_mask_offset = tri_matrix_mask_offset;
        param_ping_pong[1].section_mask_offset = tri_matrix_mask_offset + maskSeqLength * rowPerTime;
    }

    int32_t ping_pong_flag = 0;

    if (!first_score_preloaded) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);   // 是不是应该放到lines循环上面？ -- 可以最后再看看
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
//  Tag：这里都是同个section;
    int rowsPerDiag=16;
    int rowmax_build_step=0; // 构造对角阵的迭代次数
    int rowsum_build_step=0; // 构造对角阵的迭代次数
    const bool vc_vec_diag_pipe = ub_gap_enabled_ && row8_enabled_ && rowPerTime == 8 &&
        each_vector_proc_line_num == 64;
    if (!vc_vec_diag_pipe) {
        set_flag(PIPE_MTE3, PIPE_S, event_ids[rowmax_build_step]);
    }

    // <64
    int32_t vector_id=get_subblockid();

    __ubuf__ float* lastLjVectorUbAddr = ub_attn.lastLjVectorUbAddr + (sectionLoop % 2) * 64;
    __ubuf__ INPUT_T* ljVectorUbAddr = ub_attn.ljVectorUbAddr;
    __ubuf__ float* ljVectorUbAddr_fp32 = ub_attn.ljVectorUbAddr_fp32;
    __ubuf__ INPUT_T* subMaxValueResultVectorUbAddr = ub_attn.subMaxValueResultVectorUbAddr;
    __ubuf__ float* tempUbAddr = ub_attn.buf_for_record_rowmax_fp32;
    __ubuf__ INPUT_T* maxJVectorUbAddr = ub_attn.maxJVectorUbAddr;
    __ubuf__ INPUT_T* lastMaxJVectorUbAddr = ub_attn.lastMaxJVectorUbAddr + (sectionLoop % 2) * 128 * 2;
    __ubuf__ float* subMaxValueResultVectorUbAddr_fp32 = ub_attn.subMaxValueResultVectorUbAddr_fp32;

    // UB清零 每次256/4=64数；
    vector_dup(maxJVectorUbAddr, 0, 2, 1, 1, 8, 1);
    pipe_barrier(PIPE_V);
    vector_dup(ljVectorUbAddr, 0, 1, 1, 1, 8, 1);
    pipe_barrier(PIPE_V);
    vector_dup(diagExpMaxJMatUbAddr, 0, row8_enabled_ ? 32 : BASE_BLOCK_SIDE_LEN/2*BASE_BLOCK_SIDE_LEN/64, 1, 1, 8, 1);
    pipe_barrier(PIPE_V);

    // Padding via windowLen is applied to each loaded score batch below;
    // it is independent of triangular/sparse mask DMA and remains enabled.
    // Mask scratch slots overlap in the pinned kernel, so never prefetch masks.
    const bool vc_score_prefetch = qk_triangle == 0 && !sparse_flag &&
        (rowPerTime == 4 || (row8_enabled_ && rowPerTime == 8)) && each_vector_proc_line_num == 64 &&
        section_block_nums > 0 && section_block_nums <= 32;
    if (vc_score_prefetch && !first_score_preloaded) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        vc_prefetch_score_batch(ub_attn.pp_buf_for_attn_score_fp16[0],
            attn_score_gm + param_ping_pong[0].section_start_line_offset,
            section_block_nums, EVENT_ID0);
    }

    for (int32_t lines = 0; lines < each_vector_proc_line_num; lines+=rowPerTime)
    {
        auto event_id = (ping_pong_flag == 0 ? EVENT_ID0 : EVENT_ID1);
        param_ping_pong[0].apply_tri_mask = TRI_MATRIX_NONE; // TRI_MATRIX_NONE = 0
        param_ping_pong[1].apply_tri_mask = TRI_MATRIX_NONE;
        if (qk_triangle) // 非三角阵不用
        {
            param_ping_pong[ping_pong_flag].apply_tri_mask = TRI_MATRIX_TAIL;
        }
        if (sparse_flag) {
            param_ping_pong[ping_pong_flag].apply_tri_mask = TRI_MATRIX_HEAD_AND_TAIL;
        }
        // 输出4个max； 输入4*2k;  maxJVectorUbAddr(64行；) 地址偏移 去保存；
        // 抽取: process_score()
        // step1: xzj ok

        int linesRound = lines / rowPerTime * 16;
        if (vc_score_prefetch) {
            wait_flag(PIPE_MTE2, PIPE_V, event_id);
            if (lines + rowPerTime < each_vector_proc_line_num) {
                const int32_t next_slot = 1 - ping_pong_flag;
                const auto next_event = next_slot == 0 ? EVENT_ID0 : EVENT_ID1;
                // Opposite-slot params already identify the next four rows:
                // each consumed slot advances by eight rows at loop end.
                // Its source rows differ from the current in-place P store.
                vc_prefetch_score_batch(ub_attn.pp_buf_for_attn_score_fp16[next_slot],
                    attn_score_gm + param_ping_pong[next_slot].section_start_line_offset,
                    section_block_nums, next_event);
            }
        } else {
            wait_flag(PIPE_MTE3, PIPE_MTE2, event_id);
        }
        process_line_phase_one_for_short_seq_max(is_head_section, is_tail_section, qk_triangle,
                                                param_ping_pong[ping_pong_flag],
                                                ping_pong_flag,
                                                lines == 0,
                                                attn_score_gm,
                                                attn_mask_gm,
                                                ub_attn,
                                                sparse_flag,
                                                lines,
                                                maxJVectorUbAddr + linesRound,               // 后期维护偏移
                                                lastMaxJVectorUbAddr + linesRound,
                                                subMaxValueResultVectorUbAddr + linesRound,
                                                rowsPerDiag,
                                                rowmax_build_step, vc_score_prefetch);

        int32_t offset = lines * 128;
        // //Step3:算P值and Rowsum
        process_line_phase_one_for_short_seq_exp_and_rowsum(qk_triangle,
                                                param_ping_pong[ping_pong_flag],
                                                ping_pong_flag,
                                                attn_score_gm,
                                                attn_mask_gm,
                                                ub_attn,
                                                offset, lines, sparse_flag
                                                );

        if (vc_score_prefetch) {
            // process_calc_sum runs after the P DMA and still reads this slot.
            set_flag(PIPE_V, PIPE_MTE2, event_id);
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, event_id);

        if (!is_head_section && !vc_vec_diag_pipe) {
            wait_flag(PIPE_V, PIPE_S, event_ids[rowmax_build_step]);

            for (int i=0; i < rowPerTime; i++) {
                (subMaxValueResultVectorUbAddr + lines)[i] = (subMaxValueResultVectorUbAddr + linesRound)[i];
            }
            set_flag(PIPE_S, PIPE_V, event_ids[rowmax_build_step]);
            wait_flag(PIPE_S, PIPE_V, event_ids[rowmax_build_step]);
        }

        // Step2,&& 构造max对角阵;
        if ((lines+rowPerTime)%rowsPerDiag ==0 && !is_head_section)
        {
            // Tag:exp(mj-mj_1); Tag：第一次迭代没有max对角阵,因为没有mj-1
            int offset=((lines+rowPerTime)-rowsPerDiag);

            if (!vc_vec_diag_pipe) {
                __set_mask(rowsPerDiag);
                vconv_f162f32(subMaxValueResultVectorUbAddr_fp32 + offset,
                    subMaxValueResultVectorUbAddr + offset, 1, 1, 1, 8, 4);
                set_vector_mask((uint64_t)-1, (uint64_t)-1);

                set_flag(PIPE_V, PIPE_S, event_ids[rowmax_build_step]);
                wait_flag(PIPE_V, PIPE_S, event_ids[rowmax_build_step]);
            }

            form_diagmat(diagExpMaxJMatUbAddr, subMaxValueResultVectorUbAddr_fp32+offset,
                diag_rowmax_gm+ diag_offset, rowmax_build_step, rowsPerDiag, vector_id, ping_pong_flag, 0);
            rowmax_build_step+=1;
        }


        param_ping_pong[ping_pong_flag].section_start_line_offset += BASE_BLOCK_SIZE_DOUBLE * rowPerTime;
        param_ping_pong[ping_pong_flag].section_mask_offset += maskSeqLength  * 2 * rowPerTime;
        ping_pong_flag = 1 - ping_pong_flag;
    }
    if (vc_vec_diag_pipe) {
        if (rowmax_build_step > 0) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
    } else {
        wait_flag(PIPE_MTE3, PIPE_S, event_ids[rowmax_build_step]);
    }
    pipe_barrier(PIPE_V);
    __set_mask(64);
    vconv_f162f32(ljVectorUbAddr_fp32, ljVectorUbAddr, 1, 1, 1, 8, 4);
    set_vector_mask((uint64_t)-1, (uint64_t)-1);
    pipe_barrier(PIPE_V);

    if (!is_head_section)
    {
        updateRowsum(ljVectorUbAddr_fp32, lastLjVectorUbAddr, subMaxValueResultVectorUbAddr_fp32, tempUbAddr);
    }

    // Step6:备份(此时是完整64数；max, sum)

    if (!is_tail_section) {
        backupMaxandSum(ljVectorUbAddr_fp32, lastLjVectorUbAddr, maxJVectorUbAddr, lastMaxJVectorUbAddr);
    }

    if (vc_score_prefetch) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T> __aicore__ __inline__ void VectorForward<INPUT_T,
    IF_BF16, WORKSPACE_T>::get_uni_rowmax_seq_info_per_proc(int32_t block_num_per_full_line,
    int32_t sub_seq_length_per_proc,       // 一次处理处理的长度
    int32_t *ping_block_offset_num,         // ping起始块
    int32_t *pong_block_offset_num,         // pong起始块
    int32_t *tail_block_offset_num,         // tail起始块
    int32_t *tail_block_num,                // tail的块数
    int32_t *ping_pong_times                // pingpang的循环次数
    )
{
    *tail_block_num = block_num_per_full_line % 2;                              // 完整行块的剩余尾块：pingpong需要偶数
    *tail_block_offset_num = block_num_per_full_line - *tail_block_num;        // (4)    --  如果y_num_cube_per_line = 3

    *ping_block_offset_num = 0;                                             // (0)
    *pong_block_offset_num = (*tail_block_offset_num) / 2;                  // 一定可以整除 (2)

    auto _total_size = *pong_block_offset_num * BASE_BLOCK_SIDE_LEN;

    *ping_pong_times = _total_size / sub_seq_length_per_proc * 2;  // ping和pong各算一次循环 （2）

    // 分2个Section处理时，不是2的幂，未必能整除
    if (_total_size % sub_seq_length_per_proc > 0)
    {
        *ping_pong_times += 2;   // 并非是尾块  (尾块只有一个block )
    }
}


template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T>
__aicore__ inline void VectorForward<INPUT_T, IF_BF16, WORKSPACE_T>::RunOAccum(int64_t round_id)
{
    if (!address.is_running(round_id)) {
        return;
    }
    Address::ForWardAddrOnline faddr[Address::MAX_SWITCH_TIME];
    int64_t src_len = 0;
    address.get_int8_forward_addr(round_id, faddr, src_len);

    const int64_t core_idx = get_block_idx();
    const int64_t vector_id = get_subblockid();
    __gm__ half *o_sub_slot = reinterpret_cast<__gm__ half *>(diag_rowsum_gm + core_idx * (524288)) +
        (round_id & 3) * (8 * 16384);
    __gm__ float *meta_core_base = diag_rowsum_gm + core_idx * (524288) + 262144;
    const int64_t n_sec_per_head = k_seq_len / (int8_pv_sec_blocks_ * 128);

    int32_t sec_loop = 0;
    int32_t sub_slot = 0;
    for (int64_t idx = 0; idx < src_len; ++idx) {
        const int64_t b = faddr[idx].b;
        const int64_t n = faddr[idx].n;
        const int64_t ir = faddr[idx].iR;
        const int64_t ic = faddr[idx].iC;
        const int32_t Kx = faddr[idx].kx;
        const int32_t Ky = faddr[idx].ky;
        const int32_t G_idx = Kx / int8_pv_sec_blocks_;
        const bool is_head = (ic == 0);
        const int64_t sec_idx_0 = ic / int8_pv_sec_blocks_;

        __gm__ uint8_t *v_head_u8 = reinterpret_cast<__gm__ uint8_t *>(gm_b_cube2) +
            (b * head_num + n) * static_cast<int64_t>(k_seq_len) * 256;
        // v_mean_f16[N_sec, 128] at S2*128 + N_sec*1024; v_bias_f16[N_sec, 128] at S2*128 + N_sec*1280.
        __gm__ half *v_mean_f16_ptr =
            reinterpret_cast<__gm__ half *>(v_head_u8 + static_cast<int64_t>(k_seq_len) * 128 + n_sec_per_head * 1024) +
            sec_idx_0 * 128;
        __gm__ half *v_bias_f16_ptr =
            reinterpret_cast<__gm__ half *>(v_head_u8 + static_cast<int64_t>(k_seq_len) * 128 + n_sec_per_head * 1280) +
            sec_idx_0 * 128;

        for (int32_t j = 0; j < Ky; ++j) {
            __gm__ float *o_gm_ptr = gm_c_cube2 +
                ((b * head_num + n) * static_cast<int64_t>(q_seq_len) + (ir + j) * 128 + vector_id * 64) * 128;
            __gm__ half *o_sub_ptr = o_sub_slot + (sub_slot * 2 + j) * 16384 + vector_id * 8192;
            __gm__ float *meta_ptr = meta_core_base + ((round_id & 3) * 8 + sec_loop * 2 + vector_id) * 384;

            const bool is_first_sec = (idx == 0 && j == 0);
            const bool is_last_sec = (idx == src_len - 1 && j == Ky - 1);
            vc_int8pv::o_accum_half_section_f16(
                o_gm_ptr, o_sub_ptr, meta_ptr, v_mean_f16_ptr, v_bias_f16_ptr, G_idx, is_head, int8_pv_7bit_,
                !is_first_sec, is_last_sec);
            ++sec_loop;
        }
        sub_slot += G_idx;
    }
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T>
__aicore__ inline void VectorForward<INPUT_T, IF_BF16, WORKSPACE_T>::SoftmaxInt8Section(
    int32_t sectionLoop, int32_t section_block_nums, int32_t local_section_start_line_offset,
    bool is_head_section, bool is_tail_section, int64_t rowmax_offset, int64_t v_iter, float q_ratio,
    __gm__ WORKSPACE_T *__restrict__ score_base, UB_FOR_SHORT_LEN_ATTN_SCORE ub_attn,
    bool first_score_preloaded, bool has_next_section, int32_t next_section_line_offset,
    int32_t next_section_blocks, bool wait_prev_meta, bool drain_meta, float sink_val)
{
    const int64_t core_idx = get_block_idx();
    const int64_t vector_id = get_subblockid();
    const bool has_gap = vc_ub_gap_k32(section_block_nums);
    const int32_t G = section_block_nums / int8_pv_sec_blocks_;

    const int64_t core_local_score_off =
        static_cast<int64_t>(local_section_start_line_offset) - core_idx * 64 * 16384;
    __gm__ int8_t *p_s8_dst = reinterpret_cast<__gm__ int8_t *>(diag_rowmax_gm) +
        core_idx * (2 * 64 * 16384) + (v_iter & 1) * (64 * 16384) + core_local_score_off;
    __gm__ float *meta_dst = diag_rowsum_gm + core_idx * (524288) + 262144 +
        ((v_iter & 3) * 8 + sectionLoop * 2 + vector_id) * 384;

    __ubuf__ float *meta_ub         = ub_attn.diagExpMaxJMatPingUbAddr;
    __ubuf__ float *meta_exp_old    = meta_ub;
    __ubuf__ float *meta_exp_cur64  = meta_ub + 64;
    __ubuf__ half  *meta_exp_rel_h  = reinterpret_cast<__ubuf__ half *>(meta_ub + 128);
    __ubuf__ half  *meta_l_w_h      = reinterpret_cast<__ubuf__ half *>(meta_ub + 256);

    __ubuf__ float *l_sub_f32       = meta_ub + 512;
    __ubuf__ float *m_sub_f32       = meta_ub + 768;
    __ubuf__ float *exp_rel_f32     = meta_ub + 1024;
    __ubuf__ float *m_sec_f32       = meta_ub + 1280;
    __ubuf__ float *exp_cur_f32     = meta_ub + 1344;
    __ubuf__ half  *l_sub_f16_tmp   = reinterpret_cast<__ubuf__ half *>(meta_ub + 1408);
    __ubuf__ half  *m_sub_f16       = reinterpret_cast<__ubuf__ half *>(meta_ub + 1472);
    __ubuf__ float *l_sub_f32_tmp   = meta_ub + 1536;

    __ubuf__ float *m_new_f32       = reinterpret_cast<__ubuf__ float *>(ub_attn.maxJVectorUbAddr);
    __ubuf__ float *last_m_f32      = reinterpret_cast<__ubuf__ float *>(ub_attn.lastMaxJVectorUbAddr) + (sectionLoop % 2) * 64;
    __ubuf__ float *l_new_f32       = ub_attn.ljVectorUbAddr_fp32;
    __ubuf__ float *last_l_f32      = ub_attn.lastLjVectorUbAddr + (sectionLoop % 2) * 64;
    __ubuf__ float *tmp_f32         = ub_attn.buf_for_record_rowmax_fp32;
    __ubuf__ half  *const_ub        = reinterpret_cast<__ubuf__ half *>(vc_expcast_constants_addr());
    __ubuf__ half  *brcb_ub         = reinterpret_cast<__ubuf__ half *>(ub_attn.buf_for_vbrcb_rowmax_fp16);
    __ubuf__ half  *scratch_ub      = reinterpret_cast<__ubuf__ half *>(ub_attn.buf_for_cacl_rowmax_fp16);

    const float gain_val = 1477.0f * q_ratio;
    half neg_gain_h = static_cast<half>(-gain_val);
    half bias_h = static_cast<half>(int8_pv_7bit_ ? vc_int8pv::kInt8PvBias7 : vc_int8pv::kInt8PvBias);
    half zero_h = static_cast<half>(0.0f);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(const_ub, static_cast<half>(gain_val), 1, 1, 1, 8, 1);
    pipe_barrier(PIPE_V);

    int32_t line_off[2] = {
        local_section_start_line_offset,
        local_section_start_line_offset + BASE_BLOCK_SIDE_LEN * 8
    };
    if (!first_score_preloaded) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        vc_prefetch_score_batch(ub_attn.pp_buf_for_attn_score_fp16[0],
            score_base + line_off[0], section_block_nums, EVENT_ID0);
    }

    const int32_t tot_lo = section_block_nums > 16 ? 16 : section_block_nums;
    int32_t ping_pong_flag = 0;
    for (int32_t lines = 0; lines < 64; lines += 8) {
        const event_t ev = ping_pong_flag == 0 ? EVENT_ID0 : EVENT_ID1;
        const event_t nxt_ev = ping_pong_flag == 0 ? EVENT_ID1 : EVENT_ID0;
        __ubuf__ half *score_ub = ub_attn.pp_buf_for_attn_score_fp16[ping_pong_flag];

        wait_flag(PIPE_MTE2, PIPE_V, ev);
        if (lines + 8 < 64) {
            vc_prefetch_score_batch(ub_attn.pp_buf_for_attn_score_fp16[1 - ping_pong_flag],
                score_base + line_off[1 - ping_pong_flag], section_block_nums, nxt_ev);
        } else if (has_next_section) {
            // Note: on lines == 56, ping_pong_flag == 1, so 1 - ping_pong_flag == 0 (EVENT_ID0)!
            // Prefetch batch 0 of the NEXT section directly into pp_buf[0] while processing lines == 56!
            vc_prefetch_score_batch(ub_attn.pp_buf_for_attn_score_fp16[0],
                score_base + next_section_line_offset, next_section_blocks, EVENT_ID0);
        }

        // 1. Tail mask for valid keys < S_real (windowLen = S2 - S_real in [0, sb*128)).
        if (is_tail_section && windowLen > 0) {
            half pad_val = static_cast<half>(-65504.0f);
            const int32_t full_pad_blks = windowLen / BASE_BLOCK_SIDE_LEN;
            const int32_t rem_pad_cols = windowLen - full_pad_blks * BASE_BLOCK_SIDE_LEN;
            if (full_pad_blks > 0) {
                set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
                for (int32_t pb = 0; pb < full_pad_blks; ++pb) {
                    vector_dup(score_ub + vc_ub_gap_offset(8 * (section_block_nums - 1 - pb) * 128, section_block_nums),
                        pad_val, 8, 1, 1, 8, 1);
                }
            }
            if (rem_pad_cols > 0) {
                const int32_t valid_cols = BASE_BLOCK_SIDE_LEN - rem_pad_cols; // 1..127
                uint64_t mask_lo = 0ULL;
                uint64_t mask_hi = 0ULL;
                if (valid_cols < 64) {
                    mask_lo = ~((1ULL << valid_cols) - 1ULL);
                    mask_hi = ~0ULL;
                } else {
                    mask_lo = 0ULL;
                    mask_hi = ~((1ULL << (valid_cols - 64)) - 1ULL);
                }
                set_vector_mask(mask_hi, mask_lo);
                vector_dup(score_ub + vc_ub_gap_offset(8 * (section_block_nums - 1 - full_pad_blks) * 128, section_block_nums),
                    pad_val, 8, 1, 1, 8, 1);
            }
            pipe_barrier(PIPE_V);
            set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        }

        // 2. Per-sub-section rowmax m_sub_f16[g*8 + 0..7] -> signal PIPE_S immediately!
        vc_int8pv::max_subsecs(score_ub, scratch_ub, m_sub_f16,
            section_block_nums, int8_pv_sec_blocks_, has_gap);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);

        // 3. SPECULATIVELY enqueue m_sub_f32 save + folded bias tiling on PIPE_V BEFORE waiting PIPE_S!
        set_vector_mask(0x0ULL, (1ULL << (G * 8)) - 1ULL);
        vconv_f162f32(l_sub_f32_tmp, m_sub_f16, 1, 1, 1, 8, 4);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcb_ub),
              reinterpret_cast<__ubuf__ uint16_t *>(m_sub_f16), 1, 8, static_cast<uint8_t>(G));
        pipe_barrier(PIPE_V);
        for (int32_t g = 0; g < G; ++g) {
            copy_ubuf_to_ubuf(m_sub_f32 + g * 64 + lines, l_sub_f32_tmp + g * 8, 0, 1, 1, 0, 0);
        }
        vmuls(brcb_ub, brcb_ub, neg_gain_h, static_cast<uint8_t>(G), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(brcb_ub, brcb_ub, bias_h, static_cast<uint8_t>(G), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        if (G == 1) {
            vadds(scratch_ub, brcb_ub, zero_h, static_cast<uint8_t>(tot_lo), 1, 1, 8, 0);
        } else {
            for (int32_t g = 0; g < G; ++g) {
                vadds(scratch_ub + g * int8_pv_sec_blocks_ * 128, brcb_ub + g * 128, zero_h,
                      static_cast<uint8_t>(int8_pv_sec_blocks_), 1, 1, 8, 0);
            }
        }
        pipe_barrier(PIPE_V);

        // 4. Unified 2-instruction vmaddrelu + vconv_f162s16r (zero PIPE_V bubble!).
        vc_int8pv::probability_local_subsecs_fast(score_ub, brcb_ub, const_ub, scratch_ub,
            m_sub_f16, q_ratio, section_block_nums, int8_pv_sec_blocks_, has_gap);

        if (int8_pv_7bit_) {
            // 5+6 (v6 7-bit fast path): fused sum + ZERO-vadds p_s8 store overlapped with Levels 2..5!
            vc_int8pv::sum_and_store_p7(p_s8_dst + lines * 128, score_ub, scratch_ub,
                l_sub_f16_tmp, l_sub_f32_tmp, l_sub_f32,
                section_block_nums, int8_pv_sec_blocks_, has_gap, lines, ev);
        } else {
            // 5. Overflow-proof per-sub-section rowsums l_sub[0..G-1].
            vc_int8pv::sum_subsecs(score_ub, scratch_ub, l_sub_f16_tmp, l_sub_f32_tmp,
                l_sub_f32, section_block_nums, int8_pv_sec_blocks_, has_gap, lines);

            // 6. Bank-separated out-of-place vadds(-125) + vconv_f162s8r + DMA to p_s8_dst!
            vc_int8pv::quant_and_store_p_s8(p_s8_dst + lines * 128, score_ub, scratch_ub,
                section_block_nums, has_gap, ev);
        }

        set_flag(PIPE_V, PIPE_MTE2, ev);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);

        line_off[ping_pong_flag] += BASE_BLOCK_SIZE_DOUBLE * 8;
        ping_pong_flag = 1 - ping_pong_flag;
    }

    if (!has_next_section) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }

    if (wait_prev_meta) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }

    // 7. Hoisted 64-row online softmax state update (fast path for G == 1!).
    __set_mask(64);
    if (q_ratio != 1.0f) {
        vmuls(m_sub_f32, m_sub_f32, q_ratio, static_cast<uint8_t>(G), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }

    if (G == 1) {
        if (is_head_section) {
            vadds(m_new_f32, m_sub_f32, 0.0f, 1, 1, 1, 8, 8);
            vector_dup(meta_exp_old, 0.0f, 1, 1, 1, 8, 1);
            vector_dup(meta_exp_cur64, 64.0f, 1, 1, 1, 8, 1);
            vadds(l_new_f32, l_sub_f32, 0.0f, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        } else {
            vmax(m_new_f32, last_m_f32, m_sub_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(meta_exp_old, last_m_f32, m_new_f32, 1, 1, 1, 1, 8, 8, 8);
            vsub(exp_cur_f32,  m_sub_f32,  m_new_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vexp(meta_exp_old, meta_exp_old, 1, 1, 1, 8, 8);
            vexp(exp_cur_f32,  exp_cur_f32,  1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(meta_exp_cur64, exp_cur_f32, 64.0f, 1, 1, 1, 8, 8);
            vmul(l_new_f32, l_sub_f32, exp_cur_f32, 1, 1, 1, 1, 8, 8, 8);
            vmul(tmp_f32, last_l_f32, meta_exp_old, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(l_new_f32, l_new_f32, tmp_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vmuls(l_sub_f32, l_sub_f32, 0.015625f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f16(meta_l_w_h, l_sub_f32, 1, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    } else {
        vadds(m_sec_f32, m_sub_f32, 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t g = 1; g < G; ++g) {
            vmax(m_sec_f32, m_sec_f32, m_sub_f32 + g * 64, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        for (int32_t g = 0; g < G; ++g) {
            vsub(exp_rel_f32 + g * 64, m_sub_f32 + g * 64, m_sec_f32, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vexp(exp_rel_f32, exp_rel_f32, static_cast<uint8_t>(G), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);

        if (is_head_section) {
            vadds(m_new_f32, m_sec_f32, 0.0f, 1, 1, 1, 8, 8);
            vector_dup(meta_exp_old, 0.0f, 1, 1, 1, 8, 1);
            vector_dup(exp_cur_f32, 1.0f, 1, 1, 1, 8, 1);
            vector_dup(meta_exp_cur64, 64.0f, 1, 1, 1, 8, 1);
            pipe_barrier(PIPE_V);
        } else {
            vmax(m_new_f32, last_m_f32, m_sec_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vsub(meta_exp_old, last_m_f32, m_new_f32, 1, 1, 1, 1, 8, 8, 8);
            vsub(exp_cur_f32,  m_sec_f32,  m_new_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vexp(meta_exp_old, meta_exp_old, 1, 1, 1, 8, 8);
            vexp(exp_cur_f32,  exp_cur_f32,  1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(meta_exp_cur64, exp_cur_f32, 64.0f, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
        }

        vmul(l_sub_f32, l_sub_f32, exp_rel_f32, static_cast<uint8_t>(G), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadds(l_new_f32, l_sub_f32, 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        for (int32_t g = 1; g < G; ++g) {
            vadd(l_new_f32, l_new_f32, l_sub_f32 + g * 64, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vmul(l_new_f32, l_new_f32, exp_cur_f32, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        if (!is_head_section) {
            vmul(tmp_f32, last_l_f32, meta_exp_old, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(l_new_f32, l_new_f32, tmp_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }

        vmuls(l_sub_f32, l_sub_f32, 0.015625f, static_cast<uint8_t>(G), 1, 1, 8, 8);
        vconv_f322f16(meta_exp_rel_h, exp_rel_f32, static_cast<uint8_t>(G), 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f16(meta_l_w_h, l_sub_f32, static_cast<uint8_t>(G), 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
    }

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(meta_dst, meta_ub, 0, 1, 48, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

    if (!is_tail_section) {
        copy_ubuf_to_ubuf(last_l_f32, l_new_f32, 0, 1, 8, 0, 0);
        copy_ubuf_to_ubuf(last_m_f32, m_new_f32, 0, 1, 8, 0, 0);
        pipe_barrier(PIPE_V);
    } else {
        __set_mask(64);
        if (sink_enabled_) {
            // Exact MAGI-2 FP32 attention sink: both O_accum and l_new are scaled by 125/128 (0.9765625f),
            // so adding 0.9765625f * exp(min(sink - m_new, 80.0f)) to l_new yields exact out * sigmoid(lse - sink).
            vector_dup(tmp_f32, sink_val, 1, 1, 1, 8, 1);
            vector_dup(ub_attn.buf_for_diag_fp32, 80.0f, 1, 1, 1, 8, 1);
            pipe_barrier(PIPE_V);
            vsub(tmp_f32, tmp_f32, m_new_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vmin(tmp_f32, tmp_f32, ub_attn.buf_for_diag_fp32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            vexp(tmp_f32, tmp_f32, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vmuls(tmp_f32, tmp_f32, 0.9765625f, 1, 1, 1, 8, 8);
            pipe_barrier(PIPE_V);
            vadd(l_new_f32, l_new_f32, tmp_f32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        vector_dup(tmp_f32, 1.0f, 1, 1, 1, 8, 1);
        pipe_barrier(PIPE_V);
        vdiv(ub_attn.buf_for_diag_fp32, tmp_f32, l_new_f32, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
        copy_ubuf_to_gm(log_sum_max_gm + rowmax_offset, ub_attn.buf_for_diag_fp32, 0, 1, 8, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }
    if (drain_meta) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T>
__aicore__ inline void VectorForward<INPUT_T, IF_BF16, WORKSPACE_T>::RunSoftmaxRound(
    int64_t round_id, UB_FOR_SHORT_LEN_ATTN_SCORE &ub_short_seq_attn)
{
    const int64_t k_blocks = k_seq_len / BASE_BLOCK_SIDE_LEN;
    const int64_t k_stride = (k_blocks + 7) / 8 * 8;
    Address::FORWARD_SECTION_INFO section;
    address.get_section_info(round_id, section);
    if (!address.is_running(round_id)) {
        return;
    }
    Address::ForWardAddrOnline faddr[Address::MAX_SWITCH_TIME];
    int64_t f_len = 0;
    address.get_int8_forward_addr(round_id, faddr, f_len);
    int32_t total_sec = 0;
    for (int64_t idx = 0; idx < f_len; ++idx) {
        total_sec += faddr[idx].ky;
    }
    int32_t sec_loop = 0;
    for (int64_t idx = 0; idx < f_len; ++idx) {
        const int32_t Ky = faddr[idx].ky;
        const int64_t col0 = faddr[idx].iC;
        const int64_t q0_idx = section.qScaleBlockIndex[sec_loop];
        const float c0 = gain_coefficients_[q0_idx * k_stride + col0];
        for (int32_t j = 0; j < Ky; ++j) {
            float q_ratio = 1.0f;
            if (j == 1) {
                const int64_t q1_idx = section.qScaleBlockIndex[sec_loop];
                const float c1 = gain_coefficients_[q1_idx * k_stride + col0];
                q_ratio = (c0 != 0.0f) ? (c1 / c0) : 1.0f;
            }
            const int32_t sb_num = section.sectionBlockNums[sec_loop];
            const bool is_first = (sec_loop == 0);
            const bool is_last = (sec_loop == total_sec - 1);
            const int32_t nxt_off = is_last ? 0 : section.sectionBlockOffset[sec_loop + 1];
            const int32_t nxt_blks = is_last ? 0 : section.sectionBlockNums[sec_loop + 1];
            const int64_t q_cur_idx = section.qScaleBlockIndex[sec_loop];
            const float sink_val = (sink_enabled_ && section.isTailSection[sec_loop])
                ? gain_row_fast_[q_cur_idx * 8 + 4] : 0.0f;
            SoftmaxInt8Section(sec_loop, sb_num, section.sectionBlockOffset[sec_loop],
                section.isHeadSection[sec_loop], section.isTailSection[sec_loop],
                section.rowmaxOffset[sec_loop], round_id, q_ratio,
                attn_score_gm + section.attentionScoreOffset, ub_short_seq_attn,
                !is_first, !is_last, nxt_off, nxt_blks,
                !is_first, is_last, sink_val);
            ++sec_loop;
        }
    }
}

template <typename INPUT_T, bool IF_BF16, typename WORKSPACE_T>
__aicore__ inline void VectorForward<INPUT_T, IF_BF16, WORKSPACE_T>::RunInt8Pv()
{
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vc_int8pv::prepare_constants(reinterpret_cast<__ubuf__ half *>(vc_expcast_constants_addr()), int8_pv_7bit_);

    UB_FOR_SHORT_LEN_ATTN_SCORE ub_short_seq_attn;
    rowPerTime = 8;
    allocate_ubuf_for_short_seq_attn_score(&ub_short_seq_attn);

    const int64_t Z = address.get_total_round();

    if (Z == 1) {
        wait_flag_dev(AIC2AIVFLAGID);
        RunSoftmaxRound(0, ub_short_seq_attn);
        uint64_t config4 = 1 | (2ULL << 4) | (AIV2AICFLAGID << 8);
        ffts_cross_core_sync(PIPE_MTE3, config4);

        wait_flag_dev(AIC2AIVFLAGID);
        RunOAccum(0);
        return;
    }

    for (int64_t v_iter = 0; v_iter < Z + 2; ++v_iter) {
        wait_flag_dev(AIC2AIVFLAGID);
        if (v_iter < Z) {
            RunSoftmaxRound(v_iter, ub_short_seq_attn);
            uint64_t config4 = 1 | (2ULL << 4) | (AIV2AICFLAGID << 8);
            ffts_cross_core_sync(PIPE_MTE3, config4);
        }
        if (v_iter >= 2) {
            RunOAccum(v_iter - 2);
        }
    }
}

#endif

#endif // __VECTORFORWARD_H__
