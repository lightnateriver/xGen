// Exact row8 layout adaptation of the pinned MindIE-SD reduction tree.
// Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. Mulan PSL v2.
// See LICENSE.MindIE.md. New provider only; no parent helper is replaced.
#pragma once
#ifdef __DAV_C220_VEC__
namespace vc_pv_ub_gap {
constexpr int kGapHalf = 128;

// Bank-conflict-free 32->1 FP16 max reduction tree (100% bit-exact pairing).
// scratch sits at UB 256 (256 mod 2048); B0 = scratch + 8192 + 128 sits at 512 mod 2048.
// Every level pairs src0 (256 mod 2048) with src1 (512 mod 2048).
__aicore__ inline void max(__ubuf__ half *score, __ubuf__ half *scratch)
{
    __ubuf__ half *a0 = scratch;
    __ubuf__ half *b0 = scratch + 8192 + kGapHalf;
    vmax(a0, score, score + 16384 + kGapHalf, 64, 1, 1, 1, 8, 8, 8);
    vmax(b0, score + 8192, score + 16384 + kGapHalf + 8192, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(a0, a0, b0, 32, 1, 1, 1, 8, 8, 8);
    vmax(b0 + 4096, a0 + 4096, b0 + 4096, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(a0, a0, b0 + 4096, 16, 1, 1, 1, 8, 8, 8);
    vmax(b0 + 6144, a0 + 2048, b0 + 6144, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(a0, a0, b0 + 6144, 8, 1, 1, 1, 8, 8, 8);
    vmax(b0 + 7168, a0 + 1024, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(a0, a0, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// Caller already set PIPE_V->PIPE_S EVENT_ID7 immediately after maxJ was written
// (before vsub/vexp/vadds/vconv/vbrcb). We enqueue speculative folded bias+tiling
// on PIPE_V first, then wait EVENT_ID7 and inspect contiguous maxJ[0..7] on PIPE_S
// with zero PIPE_V bubble. Both folded and !folded paths are 100% bit-exact.
__aicore__ inline bool probability(__ubuf__ half *score, __ubuf__ half *broadcast,
    __ubuf__ half *bias, __ubuf__ half *constants, __ubuf__ half *scratch,
    __ubuf__ half *max_vec)
{
    // Folded bias & 16x scratch tile were already enqueued interleaved with subMax.
    (void)bias;
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    bool folded = true;
    const volatile __ubuf__ half *guard = max_vec;
    #pragma unroll
    for (int row = 0; row < 8; ++row) {
        const float maximum = static_cast<float>(guard[row]);
        folded = folded && maximum >= -25.65625f && maximum <= 44.34375f;
    }
    if (!folded) {
        // Rare extreme-range fallback: tile broadcast into scratch and run
        // sequential stride-8 vsub + vmaddrelu (zero stride-64 bank conflict).
        vadds(scratch, broadcast, static_cast<half>(0.0f), 16, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        vsub(score, score, scratch, 128, 1, 1, 0, 8, 8, 1);
        vsub(score + 16384 + kGapHalf, score + 16384 + kGapHalf, scratch, 128, 1, 1, 0, 8, 8, 1);
        pipe_barrier(PIPE_V);
        vmaddrelu(score, constants, constants + 128, 128, 1, 0, 0, 8, 0, 0);
        vmaddrelu(score + 16384 + kGapHalf, constants, constants + 128,
                  128, 1, 0, 0, 8, 0, 0);
        pipe_barrier(PIPE_V);
    } else {
        vmaddrelu(score, constants, scratch, 128, 1, 0, 0, 8, 0, 1);
        vmaddrelu(score + 16384 + kGapHalf, constants, scratch, 128, 1, 0, 0, 8, 0, 1);
        pipe_barrier(PIPE_V);
    }
    vconv_f162s16r(reinterpret_cast<__ubuf__ int16_t *>(score), score, 128, 1, 1, 8, 8);
    vconv_f162s16r(reinterpret_cast<__ubuf__ int16_t *>(score + 16384 + kGapHalf),
                  score + 16384 + kGapHalf, 128, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return folded;
}

// Same FP16 tree and 2^-12 scaling point, split across disjoint bank groups
// a0 (256 mod 2048) and b0 (512 mod 2048). Reads upper 8 blocks first to avoid
// UB contention with concurrent MTE3 P-store starting at block 0.
__aicore__ inline void sum(__ubuf__ half *score, __ubuf__ half *scratch)
{
    __ubuf__ half *a0 = scratch;
    __ubuf__ half *b0 = scratch + 8192 + kGapHalf;
    vadd(b0, score + 8192, score + 16384 + kGapHalf + 8192, 64, 1, 1, 1, 8, 8, 8);
    vadd(a0, score, score + 16384 + kGapHalf, 64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(a0, a0, b0, 32, 1, 1, 1, 8, 8, 8);
    vadd(b0 + 4096, a0 + 4096, b0 + 4096, 32, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(a0, a0, b0 + 4096, 16, 1, 1, 1, 8, 8, 8);
    vadd(b0 + 6144, a0 + 2048, b0 + 6144, 16, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(a0, a0, b0 + 6144, 8, 1, 1, 1, 8, 8, 8);
    vadd(b0 + 7168, a0 + 1024, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(a0, a0, static_cast<half>(0.000244140625f), 8, 1, 1, 8, 8);
    vmuls(b0 + 7168, b0 + 7168, static_cast<half>(0.000244140625f), 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(a0, a0, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}
} // namespace vc_pv_ub_gap
#endif
