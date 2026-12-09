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
#ifndef __CUBEFORWARD_H__
#define __CUBEFORWARD_H__

#include <cstdint>
#include <limits>
#include "matmul_const.h"
#include "AddressMappingForwardOnline.h"
#include "kernel_operator.h"

#ifdef __DAV_C220_CUBE__
#include "vc_history_diag_l0.h"
namespace CUBE_FORWARD_ONLINE {

constexpr int32_t SIZE_16 = 16;
constexpr int32_t SIZE_32 = 32;
constexpr int32_t SIZE_256 = 256;
constexpr int32_t SIZE_128 = 128;


struct Addr_Matmul_Fp32 {
    __gm__ float *left;
    __gm__ float *right;
    __gm__ float *out;
};


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
class CubeForward {
public:
    __aicore__ inline CubeForward(){};
    __aicore__ inline void Init(__gm__ uint8_t *__restrict__ gm_Q, __gm__ uint8_t *__restrict__ gm_K,
        __gm__ uint8_t *__restrict__ gm_V, __gm__ uint8_t *__restrict__ gm_S, __gm__ float *__restrict__ gm_O,
        __gm__ float *__restrict__ gm_rowsum_diag, __gm__ float *__restrict__ gm_rowmax_diag,
        __gm__ float *__restrict__ gm_rowsum, int32_t Y, int32_t F, int32_t B,
        int32_t N, int32_t S1, int32_t S2, int32_t D, int32_t nG, int32_t qk_triangle, int32_t sparseMode,
        int32_t window_length);
    __aicore__ inline void SetExternalFinalNorm(bool enabled) { external_final_norm_ = enabled; }
    __aicore__ inline void SetTailWave(bool enabled) { address.vc_configure_tail_wave(enabled); }
    __aicore__ inline void SetInt8Pv(int32_t sb, __gm__ uint8_t *coeff_gm = nullptr) {
        int8_pv_sec_blocks_ = sb;
        gain_coeff_gm_ = reinterpret_cast<const __gm__ float *>(coeff_gm);
    }
    __aicore__ inline void Run();
    __aicore__ inline void PresetFlag();
    __aicore__ inline void ClearFlag();

private:
    // CUBE1
    template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
    __aicore__ __inline__ void cube1_matmul_op(
        const Address::PhyAddrForwardCube1Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len);

    __aicore__ __inline__ void cube1_base_matmul(__cbuf__ int8_t *l1_a, __cbuf__ int8_t *l1_b, __gm__ TYPE *gm_out,
        int32_t ky, int32_t out_put_matrix_line_strid, bool upper_right_flag,
        bool load_q, bool acquire_q = true, bool release_q = true);

    __aicore__ __inline__ void matmul_fp32(Addr_Matmul_Fp32 addr, int32_t ping_flag, bool copy_out, int32_t ky_idx, bool history_pair,
        bool prefetch_pv = false, __gm__ TYPE *pv_v_gm = nullptr, __gm__ TYPE *pv_p0_gm = nullptr,
        __gm__ TYPE *pv_p1_gm = nullptr, bool pv_has_p1 = false);

    __aicore__ __inline__ void diag_matmul(__gm__ float *gm_base, __gm__ float *gm_diag, int32_t ky, bool copy_out,
        bool skip_fix_drain = false, bool prefetch_pv = false,
        __gm__ TYPE *pv_v_gm = nullptr, __gm__ TYPE *pv_p0_gm = nullptr,
        __gm__ TYPE *pv_p1_gm = nullptr, bool pv_has_p1 = false);

    template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
    __aicore__ __inline__ void cube2_matmul_op(
        const Address::PhyAddrForwardCube2Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len,
        int64_t vcore_num_per_head, int64_t roundId);
    __aicore__ __inline__ void cube2_int8_matmul_op(int64_t roundId);
    __aicore__ __inline__ void cube1_int8_matmul_op(int64_t roundId);
    // CUBE2

private:
    __gm__ int8_t *__restrict__  gm_Q; // gm_a_cube1;
    __gm__ int8_t *__restrict__  gm_K; // gm_b_cube1;
    __gm__ TYPE *__restrict__  gm_V; // gm_b_cube2;
    __gm__ TYPE *__restrict__ gm_S ; // gm_c_cube1;
    __gm__ float *__restrict__ gm_O;
    __gm__ TYPE *__restrict__ gm_ones;

    __gm__ float *__restrict__ rowsum_gm;
    __gm__ float *__restrict__ rowsum_diag;
    __gm__ float *__restrict__ rowmax_diag;
    // L1_base for CUBE1 + CUBE2
    __cbuf__ TYPE *l1_base_b_cube1 = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(128 * 1024));  // 128 KB
    __cbuf__ TYPE *l1_base_a_cube2 = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(256 * 1024));  // 26 KB
    __cbuf__ TYPE *l1_base_b_cube2 = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(384 * 1024));  // 208 KB

    __cbuf__ TYPE *l1_a_ping_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)0);                    // 64 KB
    __cbuf__ TYPE *l1_a_pong_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(64 * 1024));         // 64 KB
    __cbuf__ TYPE *l1_b_ping_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)128 * 1024);           // 64 KB
    __cbuf__ TYPE *l1_b_pong_ = reinterpret_cast<__cbuf__ TYPE *>((uintptr_t)(192 * 1024));         // 64 KB

    __cbuf__ float * l1_local_diag_ping_      = reinterpret_cast<__cbuf__ float *>(256 * 1024); // 64 KB
    __cbuf__ float * l1_local_diag_pong_      = reinterpret_cast<__cbuf__ float *>(320 * 1024); // 64 KB
    __cbuf__ float * l1_local_attention_ping_ = reinterpret_cast<__cbuf__ float *>(384 * 1024); // 64 KB
    __cbuf__ float * l1_local_attention_pong_ = reinterpret_cast<__cbuf__ float *>(448 * 1024); // 64 KB

    uint32_t l1_a_ping_pong_flag_ = 0;
    uint32_t l1_b_ping_pong_flag_ = 0;

    __ca__ TYPE *l0_a_ping_ = reinterpret_cast<__ca__ TYPE *>((uintptr_t)0);
    __ca__ TYPE *l0_a_pong_ = reinterpret_cast<__ca__ TYPE *>((uintptr_t)(32 * 1024));
    __cb__ TYPE *l0_b_ping_ = reinterpret_cast<__cb__ TYPE *>((uintptr_t)0);
    __cb__ TYPE *l0_b_pong_ = reinterpret_cast<__cb__ TYPE *>((uintptr_t)(32 * 1024));
    __cc__ float *l0_c_ping_ = reinterpret_cast<__cc__ float *>((uintptr_t)0);
    __cc__ float *l0_c_pong_ = reinterpret_cast<__cc__ float *>((uintptr_t)(64 * 1024));

    __ca__ float* l0a_diag = reinterpret_cast<__ca__ float *>((uintptr_t)0);
    __cb__ float* l0b_out = reinterpret_cast<__cb__ float *>((uintptr_t)0);
    __cc__ float* l0c_base = reinterpret_cast<__cc__ float *>((uintptr_t)0);

    uint32_t l0_a_ping_pong_flag_ = 0;
    uint32_t l0_b_ping_pong_flag_ = 0;
    uint32_t l0_c_ping_pong_flag_ = 0;

    uint32_t ping_pong_flag_l1_a_ = 0;
    uint32_t ping_pong_flag_l1_b_ = 0;
    uint32_t ping_pong_flag_l0_a_ = 0;
    uint32_t ping_pong_flag_l0_b_ = 0;
    uint32_t ping_pong_flag_l0_c_ = 0;
    // L0A L0B for CUBE1 + CUBE2   公用
    __ca__ TYPE *l0a_base = reinterpret_cast<__ca__ TYPE *>((uintptr_t)0);
    __cb__ TYPE *l0b_base = reinterpret_cast<__cb__ TYPE *>((uintptr_t)0);
    __cc__ float *l0c_buf = reinterpret_cast<__cc__ float *>((uintptr_t)0);

    // Y个core处理一个完整行，所有core分成 F 组， block_dim = F * Y
    int32_t Y;
    int32_t F;

    // Q K V shape : [B,N,S,D] 其中 D 固定为128
    int32_t B;
    int32_t N;
    int32_t S1;  // 256 - 128k (256的倍数) 方阵的行
    int32_t S2;  // 256 - 128k (256的倍数) 方阵的行
    int32_t D;
    int32_t nG;
    int32_t G;              // GQA 场景  k v shape [B,G,S,D]
    int32_t qk_triangle;    // GQA 场景  k v shape [B,G,S,D]
    int32_t sparseMode;     // sparseMode: 0:dense, 1:sparse
    int32_t window_length;  // sparse场景下，滑动窗口的长度

    int32_t H1;
    int32_t H2;
    int32_t L;  // 负责均衡
    int32_t W;
    int32_t Cols;
    int32_t Remain;

    int32_t cur_core_index;
    int32_t local_block_index;  // 组内 core id [0, Y-1], 组内第几个 0
    int32_t core_group_index;   // [0, F-1], 第几组

    int32_t row_per_batch;
    int32_t column_per_core;
    int32_t column_remain;

    bool defer_terminal_joins_ = false;
    bool external_final_norm_ = false;
    bool prev_o_fix_pending_ = false;
    int32_t int8_pv_sec_blocks_ = 0;
    const __gm__ float *gain_coeff_gm_ = nullptr;
    bool isHighPrecision = true;
    bool is_syn = false;
    int32_t last_idx = 0;

    // 注入前向寻址模块
    Address::AddressMappingForwardOnline<TYPE> address;
};


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void  CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::cube2_matmul_op(
    const Address::PhyAddrForwardCube2Online<T_LEFT, T_RIGHT, T_OUTPUT> *src,
    int64_t src_len, int64_t vcore_num_per_head, int64_t roundId) {
    int64_t l1_m = CUBE2_LENGTH_M;               // 128
    int64_t l1_k = CUBE2_LENGTH_K;               // 128
    int64_t l1_n = CUBE2_LENGTH_N;               // 128
    int64_t l0_k = BASE_BLOCK_LENGTH;            // 128
    int64_t l0_m = BASE_BLOCK_LENGTH;            // 128
    int64_t l0_n = BASE_BLOCK_LENGTH;            // 128
    int64_t l0_k_block_num = l0_k / BLOCK_SIZE;  // 16
    int64_t l0_n_block_num = l0_n / BLOCK_SIZE;  // 16

    int64_t SIZE_256 = 256;
    int64_t SIZE_128 = 128;
    int64_t SIZE_16 = 16;
    auto n_ = 128;
    auto n0_ = 128;
    auto m0_ = 128;
    auto k0_ = 128;

    bool o_fix_waited_this_round = false;
    if (prev_o_fix_pending_) {
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID6);
        prev_o_fix_pending_ = false;
        o_fix_waited_this_round = true;
    }
    bool wrote_non_terminal_o = false;
    for (int32_t idx = 0; idx < src_len; ++idx) {
        // 寻址的参数
        auto left_start_addr = src[idx].left;
        auto right_start_addr = src[idx].right;
        auto result_gm = src[idx].out;
        int32_t Ky = src[idx].ky;
        int32_t Kx = src[idx].kx;
        int32_t line_stride = src[idx].lineStride;
        bool upper_right = src[idx].upperRight;
        bool lower_left = false;

        const int32_t diag_slot_ky = address.vc_tail_wave_active() ? 2 : Ky;
        auto curr_rowmax = rowmax_diag + ((roundId % 2)* MAX_SWITCH_TIME+idx)*BASE_BLOCK_SIZE*diag_slot_ky;
        auto curr_rowsum = rowsum_diag + ((roundId % 2)* MAX_SWITCH_TIME+idx)*BASE_BLOCK_SIZE*diag_slot_ky;

        // PV V lookahead: both P slots and diagonal scratch are disjoint.
        const bool pv_v_prefetch = D == 128 && sizeof(TYPE) == 2 && (Ky == 2 || (address.vc_tail_wave_active() && Ky == 1)) &&
            l1_m == 128 && l1_k == 128 && l1_n == 128 && qk_triangle == 0 &&
            sparseMode == 0 && !upper_right && vcore_num_per_head == 1 && Kx > 0;
        const int32_t diag_ky = address.vc_tail_wave_active() ? Ky : 2;
        const bool pv_in_diag = (!src[idx].onStartSection) && pv_v_prefetch && external_final_norm_ && (diag_ky == 2);
        const bool has_p1 = (!address.vc_tail_wave_active() || Ky > 1);
        if (!src[idx].onStartSection) {
            diag_matmul(result_gm, curr_rowmax, diag_ky, false,
                o_fix_waited_this_round, pv_in_diag,
                right_start_addr, (__gm__ TYPE *)(left_start_addr),
                (__gm__ TYPE *)(left_start_addr + line_stride), has_p1);
        }

        if (pv_v_prefetch && !pv_in_diag) {
            auto pv_first_v = ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            copy_gm_to_cbuf_multi_nd2nz_b16(pv_first_v, right_start_addr,
                0, 1, l1_k, l1_n, 0, n_, l1_k, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);

            auto pv_first_p = ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
            copy_gm_to_cbuf_multi_nd2nz_b16(pv_first_p,
                (__gm__ TYPE *)(left_start_addr),
                0, 1, l1_m, l1_k, 128 * 128 * 2, l1_k, l1_m, 1, 128 * BLOCK_SIZE);
            if (!address.vc_tail_wave_active() || Ky > 1) {
                copy_gm_to_cbuf_multi_nd2nz_b16(pv_first_p + SIZE_128 * SIZE_128,
                    (__gm__ TYPE *)(left_start_addr + line_stride),
                    0, 1, l1_m, l1_k, 128 * 128 * 2, l1_k, l1_m, 1, 128 * BLOCK_SIZE);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
        }

        // 外循环按x方向遍历
        for (int32_t i = 0; i < Kx; i++) {
            bool l1_skip_flag = (upper_right && i == Kx - 1);
            bool last_k = (i >= Kx - 1);
            int l0_c_init_flag =   (i == 0 &&  src[idx].onStartSection) ? 1 : 0;
            // pingpong设置
            auto l1_a_buf = ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_;
            auto l1_b_buf = ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_;

            if (!pv_v_prefetch) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
                wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);

                if (!l1_skip_flag) {
                    copy_gm_to_cbuf_multi_nd2nz_b16(l1_a_buf,
                        (__gm__ TYPE *)(left_start_addr + i * l1_m * l1_k),
                        0, vcore_num_per_head, l1_m / vcore_num_per_head, l1_k,
                        128 / vcore_num_per_head * 128 * 2, l1_k, l1_m, 1,
                        128 * BLOCK_SIZE / vcore_num_per_head);
                }

                if (!address.vc_tail_wave_active() || Ky > 1) {
                    copy_gm_to_cbuf_multi_nd2nz_b16(l1_a_buf + SIZE_128 * SIZE_128,
                        (__gm__ TYPE *)(left_start_addr + i * l1_k * l1_m + line_stride),
                        0, vcore_num_per_head, l1_m / vcore_num_per_head, l1_k,
                        128 / vcore_num_per_head * 128 * 2, l1_k, l1_m, 1,
                        128 * BLOCK_SIZE / vcore_num_per_head);
                }

                copy_gm_to_cbuf_multi_nd2nz_b16(l1_b_buf,
                    right_start_addr + i * l1_k * n_,
                    0, 1, l1_k, l1_n, 0, n_, l1_k, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
                wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
                set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
                wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
            } else {
                // Only wait for V[i] here; P[i] is waited after V[i]->L0B + next(V,P) prefetch issue.
                wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            }

            for (int32_t n_offset = 0; n_offset < l1_n; n_offset += SIZE_128) {
                auto l0_b_buf = ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_;
                // 右矩阵L0B常驻：
                wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
                for (int nn = 0; nn < k0_ / SIZE_16; nn++) {
                    load_cbuf_to_cb(l0_b_buf + nn * n0_ * SIZE_16,
                        l1_b_buf + n_offset * l1_k + nn * SIZE_256,
                        0,               // baseIdx
                        n0_ / SIZE_16,   // repeat
                        l1_k / SIZE_16,  // srcStride  连续读为1
                        0,               // dstStride  连续写为0
                        0,               // sid
                        true,            // transpose
                        inc              // addr_cal_mode_t
                    );
                }
                set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
                wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);

                if (pv_v_prefetch) {
                    // MTE1 has consumed all current V fragments. Free this L1
                    // slot now and prefetch BOTH V[i+1] and P[i+1] in parallel
                    // with the current P[i]->L0A + MAD(j=0, j=1) execution!
                    set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
                    if (i + 1 < Kx) {
                        const uint32_t pv_next_v_slot = 1 - ping_pong_flag_l1_b_;
                        auto pv_next_v = pv_next_v_slot ? l1_b_pong_ : l1_b_ping_;
                        wait_flag(PIPE_MTE1, PIPE_MTE2, pv_next_v_slot);
                        copy_gm_to_cbuf_multi_nd2nz_b16(pv_next_v,
                            right_start_addr + (i + 1) * l1_k * n_,
                            0, 1, l1_k, l1_n, 0, n_, l1_k, 1, 0);
                        set_flag(PIPE_MTE2, PIPE_MTE1, pv_next_v_slot);

                        const uint32_t pv_next_p_slot = 1 - ping_pong_flag_l1_a_;
                        auto pv_next_p = pv_next_p_slot ? l1_a_pong_ : l1_a_ping_;
                        wait_flag(PIPE_MTE1, PIPE_MTE2, pv_next_p_slot + 2);
                        copy_gm_to_cbuf_multi_nd2nz_b16(pv_next_p,
                            (__gm__ TYPE *)(left_start_addr + (i + 1) * l1_m * l1_k),
                            0, 1, l1_m, l1_k, 128 * 128 * 2, l1_k, l1_m, 1, 128 * BLOCK_SIZE);
                        if (!address.vc_tail_wave_active() || Ky > 1) {
                            copy_gm_to_cbuf_multi_nd2nz_b16(pv_next_p + SIZE_128 * SIZE_128,
                                (__gm__ TYPE *)(left_start_addr + (i + 1) * l1_k * l1_m + line_stride),
                                0, 1, l1_m, l1_k, 128 * 128 * 2, l1_k, l1_m, 1, 128 * BLOCK_SIZE);
                        }
                        set_flag(PIPE_MTE2, PIPE_MTE1, pv_next_p_slot + 2);
                    }
                    wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
                }


                // 内循环按y方向遍历
                for (int32_t j = 0; j < Ky; j++) {
                    bool l0_skip_flag = (l1_skip_flag && j == 0);
                    bool last_k = (i == Kx - 1 && j != 0) || (i == Kx - 1 && j == 0 && !upper_right) ||
                                  (upper_right && i == Kx - 2 && j == 0);  // 控制搬出的标志
                    auto l0_a_buf = ping_pong_flag_l0_a_ ? l0_a_pong_ : l0_a_ping_;
                    auto l0_c_buf = j == 0 ? l0_c_pong_ : l0_c_ping_; // ping_pong_flag_l0_c_

                    // 左矩阵pingpong
                    wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                    if (!l0_skip_flag) {
                        for (int32_t jj = 0; jj < m0_ / SIZE_16; jj++) {
                            load_cbuf_to_ca(l0_a_buf + jj * k0_ * SIZE_16,
                                l1_a_buf + j * SIZE_128 * SIZE_128 + jj * SIZE_256,
                                0,               // baseIdx
                                k0_ / SIZE_16,   // repeat
                                l1_m / SIZE_16,  // srcStride
                                0,               // dstStride
                                0,               // sid
                                false,           // transpose
                                inc              // addr_cal_mode_t
                            );
                        }
                    }
                    set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                    // matmual
                    wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                    mad(l0_c_buf,
                        l0_a_buf,
                        l0_b_buf,
                        m0_,              // m
                        k0_,              // k
                        n0_,              // n
                        last_k ? 3 : 2,   // unitFlag
                        0,                // kDirectionAlign  fp32矩阵乘相关配置
                        0,                // cmatrixSource   l0c地址模式，默认1
                        l0_c_init_flag);  // cmatrixInitVal  1 l0c初始为0

                    if (last_k) {
                        // 无法判断那个核先算完，只能将GM初始为0，全部做atomic add
                        copy_matrix_cc_to_gm(result_gm + j * SIZE_128 * n_ + n_offset,
                            l0_c_buf,
                            0,        // sid
                            n0_,      // NSize  结果矩阵的列
                            m0_,      // MSize  结果矩阵的行
                            n_,       // dstStride_dst_D  结果大矩阵的列
                            m0_,      // srcStride
                            3,        // UnitFlagMode
                            NoQuant,  // QuantPRE
                            0,        // ReLUPRE
                            false,    // channelSplit
                            true      // NZ2ND_EN
                        );
                        if (!defer_terminal_joins_) {
                            set_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
                            wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
                        }
                    }

                    set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                    ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
                    ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
                }
                set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
                ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            }
            if (!pv_v_prefetch) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);

            ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
            ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
        }
        if (src[idx].onEndSection) {
            if (external_final_norm_) {
                // This completed query has no further in-kernel O consumer.
                // Eligible calls join once after ClearFlag; all slot, history
                // and cross-core dependencies remain at their original sites.
                if (!defer_terminal_joins_) {
                    set_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
                    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
                }
            } else {
                diag_matmul(src[idx].out, curr_rowsum, src[idx].ky, true);
            }
        }
        if (!src[idx].onEndSection) {
            wrote_non_terminal_o = true;
        }
        last_idx = src_len-1;
    }
    if (wrote_non_terminal_o && external_final_norm_) {
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID6);
        prev_o_fix_pending_ = true;
    }
}


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::matmul_fp32(Addr_Matmul_Fp32 addr,
    int32_t ping_flag, bool copy_out, int32_t ky_idx, bool history_pair,
    bool prefetch_pv, __gm__ TYPE *pv_v_gm, __gm__ TYPE *pv_p0_gm,
    __gm__ TYPE *pv_p1_gm, bool pv_has_p1)
{
    auto l0_c_buf = ky_idx == 0 ? l0_c_pong_ : l0_c_ping_;
    __cbuf__ float *l1a_buf = ping_flag ? l1_local_diag_ping_ : l1_local_diag_pong_;
    __cbuf__ float *l1b_buf = ping_flag ? l1_local_attention_ping_ : l1_local_attention_pong_;

    const bool gain_diag32 = D == 128 && qk_triangle == 0 && sparseMode == 0 &&
        (ky_idx == 0 || ky_idx == 1);
    if (!history_pair || ky_idx == 0) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        if (gain_diag32) {
            // One selective multi-ND2NZ request: four 32x32 diagonal A blocks.
            // Preserve the original sparse NZ addresses consumed by BM32 loads.
            // GM=4128*r+128*i+j; L1=4352*r+1024*(j/8)+8*i+j%8.
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                l1a_buf, addr.left, 0, 4, 32, 32, 4128, 128, 128, 1, 4352);
        } else {
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                l1a_buf,
                addr.left,
                0,
                1,
                128,
                128,
                0,
                128,
                128,
                1,
                0
            );
        }
        constexpr int R0 = 16;
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1b_buf,
            addr.right,
            0,
            128 / 16,
            R0,
            128,
            R0 * 128,
            128,
            R0,
            1,
            R0 * 128
        );
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    } else {
        // Half1 was issued to its disjoint L1 regions while half0 computed.
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        if (prefetch_pv) {
            // L1 [0..256KB) (l1_a/l1_b) is 100% disjoint from L1 [256..512KB) (diag/attn).
            // Prefetch V[0] & P[0] on MTE2 overlapped with y=1 DoubleBufferDiagonal FP32 MAD!
            auto pv_first_v = ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            copy_gm_to_cbuf_multi_nd2nz_b16(pv_first_v, pv_v_gm,
                0, 1, 128, 128, 0, 128, 128, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);

            auto pv_first_p = ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
            copy_gm_to_cbuf_multi_nd2nz_b16(pv_first_p, pv_p0_gm,
                0, 1, 128, 128, 128 * 128 * 2, 128, 128, 1, 128 * BLOCK_SIZE);
            if (pv_has_p1) {
                copy_gm_to_cbuf_multi_nd2nz_b16(pv_first_p + SIZE_128 * SIZE_128, pv_p1_gm,
                    0, 1, 128, 128, 128 * 128 * 2, 128, 128, 1, 128 * BLOCK_SIZE);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
        }
    }
    if (history_pair && ky_idx == 0) {
        // Existing history entry joins cover old-O FIX completion. ID4 only
        // gates the later L1 consumer; it does not stall current-half MTE1/M.
        if (gain_diag32) {
            // One selective multi-ND2NZ request: four 32x32 diagonal A blocks.
            // Preserve the original sparse NZ addresses consumed by BM32 loads.
            // GM=4128*r+128*i+j; L1=4352*r+1024*(j/8)+8*i+j%8.
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                l1_local_diag_pong_, (addr.left + BASE_BLOCK_SIZE), 0, 4, 32, 32, 4128, 128, 128, 1, 4352);
        } else {
            copy_gm_to_cbuf_multi_nd2nz_b32s(
                l1_local_diag_pong_,
                (addr.left + BASE_BLOCK_SIZE),
                0,
                1,
                128,
                128,
                0,
                128,
                128,
                1,
                0
            );
        }
        constexpr int R0 = 16;
        copy_gm_to_cbuf_multi_nd2nz_b32s(
            l1_local_attention_pong_,
            (addr.right + BASE_BLOCK_SIZE),
            0,
            128 / 16,
            R0,
            128,
            R0 * 128,
            128,
            R0,
            1,
            R0 * 128
        );
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }
    int32_t ca_loops = 128 / 16;
    if (!(gain_diag32 && !copy_out)) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    }

    // Only the dense D128 diagonal path uses compact BM32 operands.
    // Sparse A addresses, full B and full-M128 L0C/FIX layout are retained.
    if (gain_diag32 && !copy_out) {
        // The true FP16 PV consumer retains the original full L0C layout.
        vc_history_diag_l0::DoubleBufferDiagonal<false>(
            l1a_buf, l1b_buf, l0a_diag, l0b_out, l0_c_buf);
    } else if (gain_diag32) {
        constexpr int diagBlockM = 32;
#pragma unroll 1
        for (int diagRow = 0; diagRow < 4; ++diagRow) {
            if (diagRow != 0) {
                // The first group uses the existing fence above. Each later
                // group reuses A/B only after all eight previous MAD readers.
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
            }
            // L1 FP32 C0 is8; compact A is32x32, compact B is32x128.
            for (int local = 0; local < 2; ++local) {
                load_cbuf_to_ca(l0a_diag + local * 512,
                    l1a_buf + diagRow * 4352 + local * 128,
                    0, 4, 8, 0, 0, false, inc);
            }
            for (int local = 0; local < 2; ++local) {
                load_cbuf_to_cb_transpose(l0b_out + local * 256,
                    l1b_buf + (diagRow * 2 + local) * 2048,
                    0, 8, 1, 3, inc, 0);
            }
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
            for (int column = 0; column < 8; ++column) {
                // L0C C0 is16. Each 32x16 strip occupies its original
                // full-M128 address; all32 strips cover the original C tile.
                mad(l0_c_buf + column * 2048 + diagRow * 512,
                    l0a_diag, l0b_out + column * 512,
                    diagBlockM, diagBlockM, 16, copy_out ? 0b11 : 0b10,
                    0, 0, true);
            }
        }
    } else {
        for (int32_t row = 0; row < ca_loops; row++) {
            load_cbuf_to_ca(
                l0a_diag + row * 16 * 16 * 8,
                l1a_buf + row * 16 * 8,
                0,
                16,
                8,
                0,
                0,
                false,
                inc
            );
        }

        for (int32_t row = 0; row < 8; row++) {
            load_cbuf_to_cb_transpose(
                l0b_out + row * 16 * 16 * 8,  // dst,
                l1b_buf + row * 16 * 16 * 8, // src,
                0,                             // indexID,
                8,                             // repeat,
                1,                             // srcStride,
                0,                             // dstStride,
                inc,                           // addrmode,
                7                              // dstFracStride
            );
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

        mad(
            l0_c_buf,
            l0a_diag,
            l0b_out,
            128,
            128,
            128,
            copy_out ? 0b11 : 0b10,
            0,
            0,
            true // y == 0 ? true : false
        );
    }

    if (copy_out) {
        copy_matrix_cc_to_gm(
            addr.out,
            l0_c_buf,
            0,
            128,
            128,
            128,
            128,
            0b11,
            NoQuant,
            0,
            false,
            true
        );
    }

    if (!(gain_diag32 && !copy_out)) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    }
}


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::diag_matmul(__gm__ float *gm_base,
   __gm__ float *gm_diag, int32_t ky, bool copy_out, bool skip_fix_drain,
   bool prefetch_pv, __gm__ TYPE *pv_v_gm, __gm__ TYPE *pv_p0_gm,
   __gm__ TYPE *pv_p1_gm, bool pv_has_p1) {
        const bool history_pair = external_final_norm_ && ky == 2 && !copy_out;
        int32_t ping_flag = 1;
        if (!skip_fix_drain) {
            set_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);

            set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
        }

        for (int32_t y = 0; y < ky; y++) {
            Addr_Matmul_Fp32 addr;
            int32_t offset = y * BASE_BLOCK_SIZE;
            addr.left = gm_diag + offset;
            addr.right = gm_base + offset;
            addr.out = gm_base + offset;
            matmul_fp32(addr, ping_flag, copy_out, y, history_pair,
                prefetch_pv && (y == 1), pv_v_gm, pv_p0_gm, pv_p1_gm, pv_has_p1);
            ping_flag = 1 - ping_flag;
        }
}


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
template <typename T_LEFT, typename T_RIGHT, typename T_OUTPUT>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::cube1_matmul_op(
    const Address::PhyAddrForwardCube1Online<T_LEFT, T_RIGHT, T_OUTPUT> *src, int64_t src_len)
{
    for (int32_t idx = 0; idx < src_len; ++idx) {
        auto kx = src[idx].kx;
        auto ky = src[idx].ky;
        auto line_stride = src[idx].lineStride;
        int32_t m_loop = 1;   // 512/ 512 = 1
        int32_t n_loop = kx;  // 512/128 = 4
        auto l1_m_size_ = ky * 128;
        auto l1_k_size_ = 128;
        auto l1_n_size_ = 128;
        auto k_ = 128;
        auto n_ = 128;

        auto gm_a = src[idx].left;
        auto gm_b = src[idx].right;
        auto gm_c = src[idx].out;
        bool upper_right = src[idx].upperRight;
        bool lower_left = src[idx].lowerLeft;

        for (int m_index = 0; m_index < m_loop; m_index++) {
            // Load A (Q) to L1 and immediately issue K[0] prefetch on MTE2
            auto l1_a = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
            copy_gm_to_cbuf_multi_nd2nz_b8(l1_a,
                gm_a, 0, 1, l1_m_size_, l1_k_size_, 0, l1_k_size_, l1_m_size_, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);

            if (n_loop > 0) {
                auto l1_b0 = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_);
                wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
                copy_gm_to_cbuf_multi_nd2nz_b8(l1_b0,
                    gm_b, 0, 1, l1_k_size_, l1_n_size_, 0, l1_n_size_, l1_k_size_, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            }
            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);

            for (int n_index = 0; n_index < n_loop; n_index++) {
                bool upper_right_flag = (upper_right && n_index == n_loop - 1);
                auto l1_b = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_);

                wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);

                if (n_index + 1 < n_loop) {
                    const uint32_t next_b_slot = 1 - ping_pong_flag_l1_b_;
                    auto next_l1_b = reinterpret_cast<__cbuf__ int8_t *>(next_b_slot ? l1_b_pong_ : l1_b_ping_);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, next_b_slot);
                    copy_gm_to_cbuf_multi_nd2nz_b8(next_l1_b,
                        gm_b + (n_index + 1) * l1_n_size_ * k_,
                        0, 1, l1_k_size_, l1_n_size_, 0, l1_n_size_, l1_k_size_, 1, 0);
                    set_flag(PIPE_MTE2, PIPE_MTE1, next_b_slot);
                }

                const bool load_q_now = (address.vc_tail_wave_active() && ky == 1) ? (n_index < 2) : (n_index == 0 || ky != 2);
                const bool acquire_q_now = (ky != 2) || (n_index == 0);
                const bool release_q_now = (ky != 2) || (n_index == n_loop - 1);
                cube1_base_matmul(l1_a, l1_b, gm_c, ky, line_stride, upper_right_flag, load_q_now, acquire_q_now, release_q_now);

                set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
                ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
                gm_c += SIZE_128 * SIZE_128;
            }

            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
            ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
        }
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::cube1_base_matmul(
    __cbuf__ int8_t *l1_a, __cbuf__ int8_t *l1_b,
    __gm__ TYPE *gm_out, int32_t ky, int32_t out_put_matrix_line_strid, bool upper_right_flag,
    bool load_q, bool acquire_q, bool release_q)
{
    auto l1_n_size_ = 128;
    auto l1_m_size_ = ky * 128;
    auto k0_ = 128;
    auto n0_ = 128;
    auto m0_ = 128;

    auto n_ = 128;

    for (int n_offset = 0; n_offset < l1_n_size_; n_offset += SIZE_128) {
        // Load b to L0
        auto l0_b = reinterpret_cast<__cb__ int8_t *>(ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_);
        wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
        // INT8 fractal is 16 x 32 bytes; no transpose on Load2D.
        load_cbuf_to_cb(l0_b, l1_b, 0, k0_ * n0_ / 512, 1, 0, 0, false, inc);

        set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
        wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);

        for (int m_offset = 0; m_offset < l1_m_size_; m_offset += SIZE_128) {
            bool l0_skip_flag = (upper_right_flag && m_offset == 0);
            auto l0_a = reinterpret_cast<__ca__ int8_t *>(ping_pong_flag_l0_a_ ? l0_a_pong_ : l0_a_ping_);
            auto l0_c = reinterpret_cast<__cc__ int32_t *>(ping_pong_flag_l0_c_ ? l0_c_pong_ : l0_c_ping_);

            if (acquire_q) {
                wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                if (!l0_skip_flag && load_q) {
                    for (int32_t i = 0; i < m0_ / SIZE_16; i++) {
                        load_cbuf_to_ca(l0_a + i * k0_ * SIZE_16,
                            l1_a + m_offset * SIZE_32 + i * 512,
                            0, k0_ / SIZE_32, l1_m_size_ / SIZE_16, 0, 0, false, inc);
                    }
                }
                set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
            }
            if (!l0_skip_flag) {
                mad(l0_c, l0_a, l0_b, m0_, k0_, n0_, 3, 0, 0, 1);
            }
            if (release_q) {
                set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
            }

            auto out_offset = (m_offset / 128) * out_put_matrix_line_strid + n_offset;
            if (!l0_skip_flag) {
                copy_matrix_cc_to_gm(gm_out + out_offset,  // m_offset * n_ + n_offset
                    l0_c,
                    0,        // sid
                    n0_,      // NSize  结果矩阵的列
                    m0_,      // MSize  结果矩阵的行
                    n_,       // dstStride_dst_D  结果大矩阵的列
                    m0_,      // srcStride
                    3,        // UnitFlagMode
                    DEQF16,   // INT32 QK -> FP16 transport, fixed factor 1/64
                    0,        // ReLUPRE
                    false,    // channelSplit
                    true      // NZ2ND_EN
                );
            }
            ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
            ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
        }

        set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
        ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
    }
}



template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::cube2_int8_matmul_op(int64_t roundId) {
    Address::ForWardAddrOnline faddr[MAX_SWITCH_TIME];
    int64_t src_len = 0;
    address.addrMapping_int8_cube2(faddr, src_len, roundId);

    // Zero-realloc workspace map (2.0 MB each per core):
    // rowmax_diag => p_s8_gm: 2 ping-pong slots x 64 blocks x 16384 B
    // rowsum_diag => o_sub_f16_gm (first 512 KB): 2 ping-pong slots x 8 blocks x 16384 half (256 KB/slot!)
    __gm__ int8_t *p_s8_slot =
        reinterpret_cast<__gm__ int8_t *>(rowmax_diag) + (roundId & 1) * (64 * 16384);
    __gm__ half *o_sub_slot =
        reinterpret_cast<__gm__ half *>(rowsum_diag) + (roundId & 3) * (8 * 16384);

    const int64_t gqa_g = address.get_gqa_group_num();
    const int64_t n_heads = address.get_head_num();
    if (gqa_g == 0 || n_heads == 0) {
        return;
    }
    const int64_t heads_per_group = n_heads / gqa_g;

    // L1 [256KB..320KB) (`l1_local_diag_ping_`) is 100% unused by Cube1/Cube2 INT8!
    // Use it as L1 staging buffer for VDEQF16 per-channel dequant scales (G * 1024 B <= 4 KB).
    __cbuf__ uint64_t *l1_deq_base = reinterpret_cast<__cbuf__ uint64_t *>(l1_local_diag_ping_);
    __fbuf__ uint64_t *fb0_deq = reinterpret_cast<__fbuf__ uint64_t *>(uintptr_t(0));

    int32_t p_blk_off = 0;
    int32_t sub_slot = 0;
    for (int32_t idx = 0; idx < src_len; ++idx) {
        const int64_t b = faddr[idx].b;
        const int64_t n = faddr[idx].n;
        const int64_t ic = faddr[idx].iC;
        const int32_t Kx = faddr[idx].kx;
        const int32_t Ky = faddr[idx].ky;
        const int64_t g_index = n / heads_per_group;
        const int32_t G_idx = Kx / int8_pv_sec_blocks_;
        const int64_t sec_idx_0 = ic / int8_pv_sec_blocks_;

        __gm__ uint8_t *v_head_u8 = reinterpret_cast<__gm__ uint8_t *>(gm_V) +
            (b * gqa_g + g_index) * static_cast<int64_t>(S2) * 256;
        __gm__ int8_t *v_base = reinterpret_cast<__gm__ int8_t *>(v_head_u8) + ic * 16384;
        // v_scale_u64[N_sec, 128] sits at byte offset S2*128 (each uint64 has fp32(v_scale/8192) in bits[31:0]).
        __gm__ uint64_t *v_deq_gm =
            reinterpret_cast<__gm__ uint64_t *>(v_head_u8 + static_cast<int64_t>(S2) * 128) + sec_idx_0 * 128;

        __gm__ int8_t *p0_base = p_s8_slot + p_blk_off * 16384;
        __gm__ int8_t *p1_base = p0_base + Kx * 16384;

        // Preload ALL G_idx deq scale tables (G_idx * 1024 B = G_idx * 32 blocks of 32B) to L1 in ONE DMA!
        copy_gm_to_cbuf(l1_deq_base, v_deq_gm, (int8_t)0, 1, static_cast<uint16_t>(G_idx * 32), 0, 0, (pad_t)0);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);

        if (Kx > 0) {
            auto l1_b0 = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            copy_gm_to_cbuf_multi_nd2nz_b8(l1_b0, v_base, 0, 1, 128, 128, 0, 128, 128, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);

            auto l1_a0 = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
            copy_gm_to_cbuf_multi_nd2nz_b8(l1_a0, p0_base, 0, 1, 128, 128, 0, 128, 128, 1, 0);
            if (Ky > 1) {
                copy_gm_to_cbuf_multi_nd2nz_b8(l1_a0 + 16384, p1_base, 0, 1, 128, 128, 0, 128, 128, 1, 0);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
        }

        bool deq_waited = false;
        for (int32_t i = 0; i < Kx; ++i) {
            const int32_t i_in_sub = i % int8_pv_sec_blocks_;
            const int32_t first_in_sub = (i_in_sub == 0) ? 1 : 0;
            const bool last_in_sub = (i_in_sub == int8_pv_sec_blocks_ - 1);
            const int32_t g_local = i / int8_pv_sec_blocks_;
            const int32_t cur_sub = sub_slot + g_local;

            auto l1_b = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_);
            auto l1_a = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_);

            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            auto l0_b = reinterpret_cast<__cb__ int8_t *>(ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_);
            wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            load_cbuf_to_cb(l0_b, l1_b, 0, 128 * 128 / 512, 1, 0, 0, false, inc);
            set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
            wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);

            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            if (i + 1 < Kx) {
                const uint32_t next_b = 1 - ping_pong_flag_l1_b_;
                auto l1_b_nxt = reinterpret_cast<__cbuf__ int8_t *>(next_b ? l1_b_pong_ : l1_b_ping_);
                wait_flag(PIPE_MTE1, PIPE_MTE2, next_b);
                copy_gm_to_cbuf_multi_nd2nz_b8(l1_b_nxt, v_base + (i + 1) * 16384,
                    0, 1, 128, 128, 0, 128, 128, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, next_b);

                const uint32_t next_a = 1 - ping_pong_flag_l1_a_;
                auto l1_a_nxt = reinterpret_cast<__cbuf__ int8_t *>(next_a ? l1_a_pong_ : l1_a_ping_);
                wait_flag(PIPE_MTE1, PIPE_MTE2, next_a + 2);
                copy_gm_to_cbuf_multi_nd2nz_b8(l1_a_nxt, p0_base + (i + 1) * 16384,
                    0, 1, 128, 128, 0, 128, 128, 1, 0);
                if (Ky > 1) {
                    copy_gm_to_cbuf_multi_nd2nz_b8(l1_a_nxt + 16384, p1_base + (i + 1) * 16384,
                        0, 1, 128, 128, 0, 128, 128, 1, 0);
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, next_a + 2);
            }

            if (last_in_sub) {
                if (!deq_waited) {
                    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                    deq_waited = true;
                }
                // Load 128 x uint64 (1024 B = 8 bursts of 128B) from L1 -> FB0 ONCE for both j=0,1!
                copy_cbuf_to_fbuf(fb0_deq, l1_deq_base + g_local * 128, 1, 8, 0, 0);
                set_fpc(0ULL);
                pipe_barrier(PIPE_FIX);
            }

            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
            for (int32_t j = 0; j < Ky; ++j) {
                auto l0_a = reinterpret_cast<__ca__ int8_t *>(ping_pong_flag_l0_a_ ? l0_a_pong_ : l0_a_ping_);
                auto l0_c = reinterpret_cast<__cc__ int32_t *>(j == 0 ? l0_c_pong_ : l0_c_ping_);
                auto l1_a_j = l1_a + j * 16384;

                wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                for (int32_t r = 0; r < 8; ++r) {
                    load_cbuf_to_ca(l0_a + r * 128 * 16,
                        l1_a_j + r * 512,
                        0, 128 / 32, 128 / 16, 0, 0, false, inc);
                }
                set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);

                mad(l0_c, l0_a, l0_b, 128, 128, 128, last_in_sub ? 3 : 2, 0, 0, first_in_sub);

                if (last_in_sub) {
                    copy_matrix_cc_to_gm(o_sub_slot + (cur_sub * 2 + j) * 16384,
                        l0_c,
                        0,        // sid
                        128,      // NSize
                        128,      // MSize
                        128,      // dstStride_dst_D (half elements)
                        128,      // srcStride
                        3,        // UnitFlagMode
                        VDEQF16,  // Hardware per-channel INT32 -> FP16 dequantization!
                        0,        // ReLUPRE
                        false,    // channelSplit
                        true      // NZ2ND_EN
                    );
                }

                set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
            }

            set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
            ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
            ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
        }

        // Release L1 deq buffer after all copy_cbuf_to_fbuf reads finish.
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);

        p_blk_off += Ky * Kx;
        sub_slot += G_idx;
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ __inline__ void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::cube1_int8_matmul_op(int64_t roundId) {
    Address::PhyAddrForwardCube1Online<int8_t, int8_t, WORKSPACE_TYPE> src[16];
    int64_t src_len = 0;
    address.addrMapping_cube1(gm_Q, gm_K, gm_S, src, src_len, roundId);

    Address::ForWardAddrOnline faddr[MAX_SWITCH_TIME];
    int64_t f_len = 0;
    address.addrMapping_int8_cube2(faddr, f_len, roundId);

    const int64_t k_blocks = S2 / 128;
    const int64_t k_stride = (k_blocks + 7) / 8 * 8;
    const int64_t q_blocks = S1 / 128;

    uint32_t last_deq_bits = 0xFFFFFFFFu;
    for (int32_t idx = 0; idx < src_len; ++idx) {
        const auto kx = src[idx].kx;
        const auto ky = src[idx].ky;
        const auto line_stride = src[idx].lineStride;
        const auto l1_m_size_ = ky * 128;
        const int64_t q_base = (faddr[idx].b * N + faddr[idx].n) * q_blocks + faddr[idx].iR;
        const int64_t k_col0 = faddr[idx].iC;
        const __gm__ float *coeff_row0 = gain_coeff_gm_ + q_base * k_stride + k_col0;

        auto gm_a = src[idx].left;
        auto gm_b = src[idx].right;
        auto gm_c = src[idx].out;

        auto l1_a = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_a_ ? l1_a_pong_ : l1_a_ping_);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
        copy_gm_to_cbuf_multi_nd2nz_b8(l1_a, gm_a, 0, 1, l1_m_size_, 128, 0, 128, l1_m_size_, 1, 0);
        set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);

        if (kx > 0) {
            auto l1_b0 = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            copy_gm_to_cbuf_multi_nd2nz_b8(l1_b0, gm_b, 0, 1, 128, 128, 0, 128, 128, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);

        for (int32_t n_index = 0; n_index < kx; ++n_index) {
            auto l1_b = reinterpret_cast<__cbuf__ int8_t *>(ping_pong_flag_l1_b_ ? l1_b_pong_ : l1_b_ping_);
            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);

            if (n_index + 1 < kx) {
                const uint32_t next_b = 1 - ping_pong_flag_l1_b_;
                auto next_l1_b = reinterpret_cast<__cbuf__ int8_t *>(next_b ? l1_b_pong_ : l1_b_ping_);
                wait_flag(PIPE_MTE1, PIPE_MTE2, next_b);
                copy_gm_to_cbuf_multi_nd2nz_b8(next_l1_b, gm_b + (n_index + 1) * 16384,
                    0, 1, 128, 128, 0, 128, 128, 1, 0);
                set_flag(PIPE_MTE2, PIPE_MTE1, next_b);
            }

            // Set DEQF16 ONCE per K-block using row0's coeff (deduped when k_scale is constant across blocks!).
            // For j=1, AIV folds the constant scalar ratio = coeff_row1[0] / coeff_row0[0] = q_s1 / q_s0 into GAIN!
            union { float f; uint32_t u; } d0;
            d0.f = coeff_row0[n_index] * 0.015625f;
            if (d0.u != last_deq_bits) {
                set_quant_pre(static_cast<uint64_t>(d0.u));
                last_deq_bits = d0.u;
            }

            const bool load_q = (address.vc_tail_wave_active() && ky == 1) ? (n_index < 2) : (n_index == 0 || ky != 2);
            const bool acquire_q = (ky != 2) || (n_index == 0);
            const bool release_q = (ky != 2) || (n_index == kx - 1);

            auto l0_b = reinterpret_cast<__cb__ int8_t *>(ping_pong_flag_l0_b_ ? l0_b_pong_ : l0_b_ping_);
            wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            load_cbuf_to_cb(l0_b, l1_b, 0, 32, 1, 0, 0, false, inc);
            set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
            wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);

            for (int32_t j = 0; j < ky; ++j) {
                const int32_t m_offset = j * 128;
                auto l0_a = reinterpret_cast<__ca__ int8_t *>(ping_pong_flag_l0_a_ ? l0_a_pong_ : l0_a_ping_);
                auto l0_c = reinterpret_cast<__cc__ int32_t *>(ping_pong_flag_l0_c_ ? l0_c_pong_ : l0_c_ping_);

                if (acquire_q) {
                    wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                    if (load_q) {
                        for (int32_t r = 0; r < 8; ++r) {
                            load_cbuf_to_ca(l0_a + r * 2048,
                                l1_a + m_offset * 32 + r * 512,
                                0, 4, l1_m_size_ / 16, 0, 0, false, inc);
                        }
                    }
                    set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                    wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                }

                mad(l0_c, l0_a, l0_b, 128, 128, 128, 3, 0, 0, 1);

                if (release_q) {
                    set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_);
                }

                copy_matrix_cc_to_gm(gm_c + j * line_stride,
                    l0_c, 0, 128, 128, 128, 128, 3, DEQF16, 0, false, true);

                ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
                ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
            }

            set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2);
            ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
            gm_c += 16384;
        }

        set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
        ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
    }
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::Run() {
    // Exact power of two: even D128 dot(-128, -128)/64 is finite FP16.
    // PV and diagonal stores use NoQuant and do not update this register.
    set_quant_pre(static_cast<uint64_t>(0x3c800000u));  // 1/64
    pipe_barrier(PIPE_FIX);
    set_padding(0);
    uint64_t config = 0x1;
    set_nd_para(config);

    uint64_t mode;
    uint64_t sync_config;
    is_syn = true;
    auto Z = address.get_total_rounds();
    defer_terminal_joins_ = external_final_norm_;
    PresetFlag();

    if (int8_pv_sec_blocks_ > 0) {
        if (Z == 1) {
            if (address.is_running(0)) {
                cube1_int8_matmul_op(0);
            }
            if (is_syn) {
                mode = 2;
                sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                ffts_cross_core_sync(PIPE_FIX, sync_config);
                wait_flag_dev(AIV2AICFLAGID);
            }
            if (address.is_running(0)) {
                cube2_int8_matmul_op(0);
            }
            if (is_syn) {
                mode = 2;
                sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                ffts_cross_core_sync(PIPE_FIX, sync_config);
            }
        } else {
            // Prologue: Cube1(0) -> send AIC2AIV(#0), Cube1(1)
            for (int64_t roundId = 0; roundId < 2; roundId++) {
                if (address.is_running(roundId)) {
                    cube1_int8_matmul_op(roundId);
                }
                if (is_syn && roundId == 0) {
                    mode = 2;
                    sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                    ffts_cross_core_sync(PIPE_FIX, sync_config);
                }
            }
            // Steady state: wait AIV2AIC(r-2), send AIC2AIV(r-1), Cube2_int8(r-2) + Cube1(r)
            for (int64_t roundId = 2; roundId < Z; roundId++) {
                if (is_syn) {
                    wait_flag_dev(AIV2AICFLAGID);
                    mode = 2;
                    sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                    ffts_cross_core_sync(PIPE_FIX, sync_config);
                }
                if (address.is_running(roundId - 2)) {
                    cube2_int8_matmul_op(roundId - 2);
                }
                if (address.is_running(roundId)) {
                    cube1_int8_matmul_op(roundId);
                }
            }
            // Epilogue: Cube2_int8(Z-2) and Cube2_int8(Z-1), sending AIC2AIV for AIV v_iter Z-1, Z, Z+1
            for (int64_t e = 0; e < 2; e++) {
                if (is_syn) {
                    wait_flag_dev(AIV2AICFLAGID);
                    mode = 2;
                    sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                    ffts_cross_core_sync(PIPE_FIX, sync_config);
                }
                if (address.is_running(e + Z - 2)) {
                    cube2_int8_matmul_op(e + Z - 2);
                }
            }
            if (is_syn) {
                mode = 2;
                sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                ffts_cross_core_sync(PIPE_FIX, sync_config);
            }
        }
    } else if (Z == 1) {
        for (int64_t roundId = 0; roundId < Z; roundId++) {
            if (address.is_running(roundId)) {
                Address::PhyAddrForwardCube1Online<int8_t, int8_t, WORKSPACE_TYPE> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube1(gm_Q, gm_K, gm_S,  src, src_len, roundId);
                cube1_matmul_op(src, src_len);
            }
            if (is_syn) {
                mode = 2;
                sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                ffts_cross_core_sync(PIPE_FIX, sync_config);

                wait_flag_dev(AIV2AICFLAGID);
            }

            if (address.is_running(roundId)) {
                Address::PhyAddrForwardCube2Online<WORKSPACE_TYPE, TYPE, float> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube2(gm_S, gm_V, gm_O, src, src_len, roundId);
                cube2_matmul_op(src, src_len, 1, roundId);
            }
        }
    } else {

        for (int64_t roundId = 0; roundId < 2; roundId++) {

            if (address.is_running(roundId)) {
                Address::PhyAddrForwardCube1Online<int8_t, int8_t, WORKSPACE_TYPE> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube1(gm_Q, gm_K, gm_S,  src, src_len, roundId);
                cube1_matmul_op(src, src_len);
            }

            if (is_syn) {
                if (roundId == 0) {
                    mode = 2;  // inner-group aic/aiv sync
                    sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                    ffts_cross_core_sync(PIPE_FIX, sync_config);
                }
            }
        }
        // /**** cube2 + cube3 + cube1 ****/
        for (int64_t roundId = 2; roundId < Z; roundId++) {

            if (is_syn) {
                wait_flag_dev(AIV2AICFLAGID);
                mode = 2;  // inner-group aic/aiv sync
                sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                ffts_cross_core_sync(PIPE_FIX, sync_config);
            }

            if (address.is_running(roundId - 2)) {

                Address::PhyAddrForwardCube2Online<WORKSPACE_TYPE, TYPE, float> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube2(gm_S, gm_V, gm_O, src, src_len, roundId - 2);
                cube2_matmul_op(src, src_len, 1, roundId - 2);
            }

            if (address.is_running(roundId)) {
                Address::PhyAddrForwardCube1Online<int8_t, int8_t, WORKSPACE_TYPE> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube1(gm_Q, gm_K, gm_S,  src, src_len, roundId);
                cube1_matmul_op(src, src_len);
            }
        }

        /**** (cube2 + cube3) * 2 ****/
        for (int64_t roundId = 0; roundId < 2; roundId++) {
            if (is_syn) {
                wait_flag_dev(AIV2AICFLAGID);
                if (roundId == 0) {
                    mode = 2;  // inner-group aic/aiv sync
                    sync_config = 1 | (mode << 4) | (AIC2AIVFLAGID << 8);
                    ffts_cross_core_sync(PIPE_FIX, sync_config);
                }
            }

            if (address.is_running(roundId + Z - 2)) {
                Address::PhyAddrForwardCube2Online<WORKSPACE_TYPE, TYPE, float> src[16];
                int64_t src_len = 0;
                address.addrMapping_cube2(gm_S, gm_V, gm_O, src, src_len, roundId + Z - 2);
                cube2_matmul_op(src, src_len, 1, roundId + Z - 2);
            }
        }
    }

    if (prev_o_fix_pending_) {
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID6);
        prev_o_fix_pending_ = false;
    }
    ClearFlag();
    if (defer_terminal_joins_) {
        // Preserve every original completion type, once per Run. In
        // particular, do not return while the final FIX output is pending.
        set_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    }
}


template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::Init(__gm__ uint8_t *__restrict__ gm_Q,
        __gm__ uint8_t *__restrict__ gm_K,
        __gm__ uint8_t *__restrict__ gm_V, __gm__ uint8_t *__restrict__ gm_S, __gm__ float *__restrict__ gm_O,
        __gm__ float *__restrict__ gm_rowsum_diag, __gm__ float *__restrict__ gm_rowmax_diag,
        __gm__ float *__restrict__ gm_rowsum, int32_t Y, int32_t F, int32_t B,
        int32_t N, int32_t S1, int32_t S2, int32_t D, int32_t nG, int32_t qk_triangle, int32_t sparseMode,
        int32_t window_length)
{
    this->gm_Q = (__gm__ int8_t *__restrict__)gm_Q;
    this->gm_K = (__gm__ int8_t *__restrict__)gm_K;
    this->gm_V = (__gm__ TYPE *__restrict__)gm_V;
    this->gm_S = (__gm__ TYPE *__restrict__)gm_S;
    this->gm_O = gm_O;

    this->Y = Y;
    if (this->Y == 0) {
        return;
    }
    this->F = F;
    this->B = B;
    this->N = N;
    this->S1 = S1;
    this->S2 = S2;
    this->D = D;
    this->nG = nG;
    if (this->nG == 0) {
        return;
    }
    this->G = N / nG;

    this->qk_triangle = qk_triangle;
    this->sparseMode = sparseMode;
    this->window_length = window_length;

    // 无mask
    if (qk_triangle == 0) {
        H1 = S1 / 128;
        H2 = S2 / 128;
        L = H1;  // 负责均衡
        column_per_core = H2 / Y;
        column_remain = H2 % Y;
    }
    // 有mask
    else {
        H1 = S1 / 128;
        H2 = S2 / 128;
        L = H1 / 2;  // 负责均衡
        column_per_core = (H2 + 1) / Y;
        column_remain = (H2 + 1) % Y;

        // sparse场景：行数、列数以及尾块需要重新设置 update
        if (this->sparseMode == 1) {
            H1 = S1 / 128;
            H2 = S2 / 128;
            W = this->window_length / 128;
            L = H1 - W / 2;
            column_per_core = (W + 1) / Y;
            column_remain = (W + 1) % Y;
        }
    }

    cur_core_index = get_block_idx();
    core_group_index = cur_core_index / Y;
    local_block_index = cur_core_index % Y;
    if (N < 0 || L < 0) {
        return;
    }
    if (N > std::numeric_limits<int32_t>::max() / L) {
        return;
    }
    row_per_batch = N * L;
    this->rowsum_gm = gm_rowsum;
    this->rowsum_diag = gm_rowsum_diag + cur_core_index * BASE_BLOCK_SIZE * 2 * MAX_SWITCH_TIME * 2;
    this->rowmax_diag = gm_rowmax_diag + cur_core_index * BASE_BLOCK_SIZE * 2 * MAX_SWITCH_TIME * 2;

    // 寻址模块的初始化
    address.init(this->B, this->N, this->S1, this->S2, 128,  this->G, this->qk_triangle,
        this->sparseMode, this->window_length);
    // 设置寻址模块核组信息
    address.set_tiling(this->Y * this->F, cur_core_index, 64, 2);      // A3
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::PresetFlag()
{
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
}

template <typename TYPE, bool IF_BF16, typename WORKSPACE_TYPE>
__aicore__ inline void CubeForward<TYPE, IF_BF16, WORKSPACE_TYPE>::ClearFlag()
{
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
}

} // namespace

#endif

#endif  // __CUBEFORWARD_H__
