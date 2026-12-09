#pragma once
#ifdef __DAV_C220_VEC__

namespace vc_int8pv {

constexpr float kInt8PvBias = 23504.0f;
constexpr float kInt8PvBias7 = 22480.0f;

__aicore__ inline void prepare_constants(__ubuf__ half *constants, bool is_7bit = false)
{
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    vector_dup(constants, static_cast<half>(1477.0f), 1, 1, 1, 8, 1);
    vector_dup(constants + 128, static_cast<half>(is_7bit ? kInt8PvBias7 : kInt8PvBias), 1, 1, 1, 8, 1);
    pipe_barrier(PIPE_V);
}

// Compute per-sub-section rowmax m_sub_f16[g * 8 + row] for g in [0, G), row in [0, 8).
__aicore__ inline void max_subsecs(
    __ubuf__ half *score, __ubuf__ half *scratch,
    __ubuf__ half *m_sub_f16,
    int32_t blocks, int32_t sec_blocks, bool has_gap)
{
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const int32_t G = blocks / sec_blocks;
    __ubuf__ half *a0 = scratch;                // 256 mod 2048
    __ubuf__ half *b0 = scratch + 8192 + 128;   // 512 mod 2048

    if (sec_blocks == 32 && blocks == 32 && has_gap) {
        vmax(a0, score, score + 16384 + 128, 64, 1, 1, 1, 8, 8, 8);
        vmax(b0, score + 8192, score + 16384 + 128 + 8192, 64, 1, 1, 1, 8, 8, 8);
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
    } else if (sec_blocks == 8 && blocks == 32 && has_gap) {
        vmax(a0 + 0,    score + 0,                score + 4096,             16, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 0,    score + 2048,             score + 6144,             16, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 2048, score + 8192,             score + 12288,            16, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 2048, score + 10240,            score + 14336,            16, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 4096, score + 16384 + 128,      score + 20480 + 128,      16, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 4096, score + 18432 + 128,      score + 22528 + 128,      16, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 6144, score + 24576 + 128,      score + 28672 + 128,      16, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 6144, score + 26624 + 128,      score + 30720 + 128,      16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmax(a0 + 0,    a0 + 0,    b0 + 0,    8, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 0,    a0 + 1024, b0 + 1024, 8, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 1024, a0 + 2048, b0 + 2048, 8, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 1024, a0 + 3072, b0 + 3072, 8, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 2048, a0 + 4096, b0 + 4096, 8, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 2048, a0 + 5120, b0 + 5120, 8, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 3072, a0 + 6144, b0 + 6144, 8, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 3072, a0 + 7168, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vmax(a0, a0, b0, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else if (sec_blocks == 16 && blocks == 32 && has_gap) {
        vmax(a0 + 0,    score + 0,           score + 8192,        32, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 0,    score + 4096,        score + 12288,       32, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 4096, score + 16384 + 128, score + 24576 + 128, 32, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 4096, score + 20480 + 128, score + 28672 + 128, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(a0 + 0,    a0 + 0,    b0 + 0,    16, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 0,    a0 + 2048, b0 + 2048, 16, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 2048, a0 + 4096, b0 + 4096, 16, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 2048, a0 + 6144, b0 + 6144, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(a0 + 0,    a0 + 0,    b0 + 0,    8, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 0,    a0 + 1024, b0 + 1024, 8, 1, 1, 1, 8, 8, 8);
        vmax(a0 + 1024, a0 + 2048, b0 + 2048, 8, 1, 1, 1, 8, 8, 8);
        vmax(b0 + 1024, a0 + 3072, b0 + 3072, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmax(a0, a0, b0, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        __ubuf__ half *tmp = b0;
        for (int32_t g = 0; g < G; ++g) {
            const int32_t b0_i = g * sec_blocks;
            const int32_t half_sb = sec_blocks / 2;
            const int32_t off0 = b0_i * 1024 + ((has_gap && b0_i >= 16) ? 128 : 0);
            const int32_t off1 = (b0_i + half_sb) * 1024 + ((has_gap && (b0_i + half_sb) >= 16) ? 128 : 0);
            vmax(tmp, score + off0, score + off1, static_cast<uint8_t>(half_sb * 8), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            int32_t rem = half_sb;
            while (rem > 2) {
                rem >>= 1;
                vmax(tmp, tmp, tmp + rem * 1024, static_cast<uint8_t>(rem * 8), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vmax(a0 + g * 1024, tmp, tmp + 1024, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    vcmax(m_sub_f16, a0, static_cast<uint8_t>(G * 8), 1, 1, 8, (Order_t)0b10);
    pipe_barrier(PIPE_V);
}

// v5c: Speculative folded bias tiling + unified 2-instruction 128-repeat vmaddrelu for ALL G in {1, 2, 4}!
// Caller already set PIPE_V->PIPE_S EVENT_ID7 immediately after vcmax(m_sub_f16) and enqueued
// speculative bias tiling in `scratch` BEFORE calling this function!
__aicore__ inline void probability_local_subsecs_fast(
    __ubuf__ half *score, __ubuf__ half *brcb_ub,
    __ubuf__ half *constants, __ubuf__ half *scratch,
    __ubuf__ half *m_sub_f16, float q_ratio,
    int32_t blocks, int32_t sec_blocks, bool has_gap)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    const int32_t G = blocks / sec_blocks;
    const volatile __ubuf__ half *guard = m_sub_f16;
    bool all_folded = true;
    for (int32_t i = 0; i < G * 8; ++i) {
        const float scaled_max = static_cast<float>(guard[i]) * q_ratio;
        all_folded = all_folded && scaled_max >= -28.0f && scaled_max <= 44.0f;
    }

    const int32_t tot_lo = blocks > 16 ? 16 : blocks;
    const int32_t tot_hi = blocks > 16 ? (blocks - 16) : 0;
    const uint8_t lo_rep = static_cast<uint8_t>(tot_lo * 8);
    const uint8_t hi_rep = static_cast<uint8_t>(tot_hi * 8);
    const int32_t hi_off = 16384 + (has_gap ? 128 : 0);

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    if (all_folded) {
        // scratch[0..2047] holds bias tiles for blocks 0..15;
        // for G==1, blocks 16..31 reuse scratch[0..2047]; for G in {2,4}, blocks 16..31 use scratch[2048..4095]!
        const int32_t hi_scratch_off = (G == 1) ? 0 : 2048;
        vmaddrelu(score, constants, scratch, lo_rep, 1, 0, 0, 8, 0, 1);
        if (hi_rep > 0) {
            vmaddrelu(score + hi_off, constants, scratch + hi_scratch_off, hi_rep, 1, 0, 0, 8, 0, 1);
        }
        pipe_barrier(PIPE_V);
    } else {
        // Rare extreme-range fallback: re-broadcast m_sub_f16 into brcb_ub, tile into scratch, vsub + vmaddrelu!
        half zero_h = static_cast<half>(0.0f);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(brcb_ub),
              reinterpret_cast<__ubuf__ uint16_t *>(m_sub_f16), 1, 8, static_cast<uint8_t>(G));
        pipe_barrier(PIPE_V);
        if (G == 1) {
            vadds(scratch, brcb_ub, zero_h, static_cast<uint8_t>(tot_lo), 1, 1, 8, 0);
        } else {
            for (int32_t g = 0; g < G; ++g) {
                vadds(scratch + g * sec_blocks * 128, brcb_ub + g * 128, zero_h,
                      static_cast<uint8_t>(sec_blocks), 1, 1, 8, 0);
            }
        }
        pipe_barrier(PIPE_V);
        const int32_t hi_scratch_off = (G == 1) ? 0 : 2048;
        vsub(score, score, scratch, lo_rep, 1, 1, 0, 8, 8, 1);
        if (hi_rep > 0) {
            vsub(score + hi_off, score + hi_off, scratch + hi_scratch_off, hi_rep, 1, 1, 0, 8, 8, 1);
        }
        pipe_barrier(PIPE_V);
        vmaddrelu(score, constants, constants + 128, lo_rep, 1, 0, 0, 8, 0, 0);
        if (hi_rep > 0) {
            vmaddrelu(score + hi_off, constants, constants + 128, hi_rep, 1, 0, 0, 8, 0, 0);
        }
        pipe_barrier(PIPE_V);
    }

    // Out-of-place vconv_f162s16r? Keep in-place here (score needs both halves intact for sum_subsecs).
    vconv_f162s16r(reinterpret_cast<__ubuf__ int16_t *>(score), score, lo_rep, 1, 1, 8, 8);
    if (hi_rep > 0) {
        vconv_f162s16r(reinterpret_cast<__ubuf__ int16_t *>(score + hi_off),
                       score + hi_off, hi_rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

// Overflow-proof bank-conflict-free sub-section sum reduction (divides by 256 BEFORE vcadd!).
__aicore__ inline void sum_subsecs(
    __ubuf__ half *score, __ubuf__ half *scratch,
    __ubuf__ half *l_sub_f16, __ubuf__ float *l_sub_f32_tmp,
    __ubuf__ float *l_sub_out_base,
    int32_t blocks, int32_t sec_blocks, bool has_gap, int32_t lines)
{
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const int32_t G = blocks / sec_blocks;
    __ubuf__ half *a0 = scratch;                // 256 mod 2048
    __ubuf__ half *b0 = scratch + 8192 + 128;   // 512 mod 2048

    if (sec_blocks == 32 && blocks == 32 && has_gap) {
        vadd(a0, score, score + 16384 + 128, 64, 1, 1, 1, 8, 8, 8);
        vadd(b0, score + 8192, score + 16384 + 128 + 8192, 64, 1, 1, 1, 8, 8, 8);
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
        vadd(a0, a0, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else if (sec_blocks == 8 && blocks == 32 && has_gap) {
        vadd(a0 + 0,    score + 0,                score + 4096,             16, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 0,    score + 2048,             score + 6144,             16, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 2048, score + 8192,             score + 12288,            16, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 2048, score + 10240,            score + 14336,            16, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 4096, score + 16384 + 128,      score + 20480 + 128,      16, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 4096, score + 18432 + 128,      score + 22528 + 128,      16, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 6144, score + 24576 + 128,      score + 28672 + 128,      16, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 6144, score + 26624 + 128,      score + 30720 + 128,      16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(a0 + 0,    a0 + 0,    b0 + 0,    8, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 0,    a0 + 1024, b0 + 1024, 8, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 1024, a0 + 2048, b0 + 2048, 8, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 1024, a0 + 3072, b0 + 3072, 8, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 2048, a0 + 4096, b0 + 4096, 8, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 2048, a0 + 5120, b0 + 5120, 8, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 3072, a0 + 6144, b0 + 6144, 8, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 3072, a0 + 7168, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        vadd(a0, a0, b0, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else if (sec_blocks == 16 && blocks == 32 && has_gap) {
        vadd(a0 + 0,    score + 0,           score + 8192,        32, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 0,    score + 4096,        score + 12288,       32, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 4096, score + 16384 + 128, score + 24576 + 128, 32, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 4096, score + 20480 + 128, score + 28672 + 128, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(a0 + 0,    a0 + 0,    b0 + 0,    16, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 0,    a0 + 2048, b0 + 2048, 16, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 2048, a0 + 4096, b0 + 4096, 16, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 2048, a0 + 6144, b0 + 6144, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(a0 + 0,    a0 + 0,    b0 + 0,    8, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 0,    a0 + 1024, b0 + 1024, 8, 1, 1, 1, 8, 8, 8);
        vadd(a0 + 1024, a0 + 2048, b0 + 2048, 8, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 1024, a0 + 3072, b0 + 3072, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(a0, a0, b0, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        __ubuf__ half *tmp = b0;
        for (int32_t g = 0; g < G; ++g) {
            const int32_t b0_i = g * sec_blocks;
            const int32_t half_sb = sec_blocks / 2;
            const int32_t off0 = b0_i * 1024 + ((has_gap && b0_i >= 16) ? 128 : 0);
            const int32_t off1 = (b0_i + half_sb) * 1024 + ((has_gap && (b0_i + half_sb) >= 16) ? 128 : 0);
            vadd(tmp, score + off0, score + off1, static_cast<uint8_t>(half_sb * 8), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            int32_t rem = half_sb;
            while (rem > 2) {
                rem >>= 1;
                vadd(tmp, tmp, tmp + rem * 1024, static_cast<uint8_t>(rem * 8), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            vadd(a0 + g * 1024, tmp, tmp + 1024, 8, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }

    half inv256_h = static_cast<half>(0.00390625f);
    vmuls(a0, a0, inv256_h, static_cast<uint8_t>(G * 8), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vcadd(l_sub_f16, a0, static_cast<uint8_t>(G * 8), 1, 1, 8, false);
    pipe_barrier(PIPE_V);

    set_vector_mask(0x0ULL, (1ULL << (G * 8)) - 1ULL);
    vconv_f162f32(l_sub_f32_tmp, l_sub_f16, 1, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));

    for (int32_t g = 0; g < G; ++g) {
        copy_ubuf_to_ubuf(l_sub_out_base + g * 64 + lines, l_sub_f32_tmp + g * 8, 0, 1, 1, 0, 0);
    }
}

// v5c: Out-of-place UB-bank-separated vadds(-125.0h) + vconv_f162s8r via scratch (32 KB, 256 mod 2048)!
// Eliminates same-bank R/W stall on both vadds and vconv_f162s8r!
__aicore__ inline void quant_and_store_p_s8(
    __gm__ int8_t *p_s8_dst,
    __ubuf__ half *score,
    __ubuf__ half *scratch,
    int32_t blocks, bool has_gap, event_t event_id)
{
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const int32_t lo_blocks = blocks > 16 ? 16 : blocks;
    const int32_t hi_blocks = blocks > 16 ? (blocks - 16) : 0;
    const uint8_t lo_rep = static_cast<uint8_t>(lo_blocks * 8);
    const uint8_t hi_rep = static_cast<uint8_t>(hi_blocks * 8);
    const int32_t hi_off = 16384 + (has_gap ? 128 : 0);

    half neg125_h = static_cast<half>(-125.0f);
    // lo half: score (768/1792 mod 2048) -> scratch (256 mod 2048) -> score int8[0..16383]
    vadds(scratch, score, neg125_h, lo_rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t *>(score), scratch, lo_rep, 1, 1, 4, 8);
    if (hi_rep > 0) {
        pipe_barrier(PIPE_V);
        // hi half: score+hi_off (1024/0 mod 2048) -> scratch (256 mod 2048) -> score int8[16384..32767]
        vadds(scratch, score + hi_off, neg125_h, hi_rep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t *>(score) + 16384, scratch, hi_rep, 1, 1, 4, 8);
    }

    set_flag(PIPE_V, PIPE_MTE3, event_id);
    wait_flag(PIPE_V, PIPE_MTE3, event_id);
    copy_ubuf_to_gm(p_s8_dst, reinterpret_cast<__ubuf__ int8_t *>(score),
                    0, static_cast<uint16_t>(blocks), 32, 0, 480);
}

// v6 Ultra-fast 7-bit P [0..125] fused sum + quant_and_store with MTE3 overlapped behind Levels 2..5!
// Eliminates vadds(-125.0h) completely AND overlaps 32 KB p_s8 MTE3 store with Levels 2..5 + vcadd + vconv!
__aicore__ inline void sum_and_store_p7(
    __gm__ int8_t *p_s8_dst,
    __ubuf__ half *score, __ubuf__ half *scratch,
    __ubuf__ half *l_sub_f16, __ubuf__ float *l_sub_f32_tmp,
    __ubuf__ float *l_sub_out_base,
    int32_t blocks, int32_t sec_blocks, bool has_gap, int32_t lines, event_t event_id)
{
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    const int32_t G = blocks / sec_blocks;
    __ubuf__ half *a0 = scratch;                // 256 mod 2048
    __ubuf__ half *b0 = scratch + 8192 + 128;   // 512 mod 2048
    const int32_t lo_blocks = blocks > 16 ? 16 : blocks;
    const int32_t hi_blocks = blocks > 16 ? (blocks - 16) : 0;
    const uint8_t lo_rep = static_cast<uint8_t>(lo_blocks * 8);
    const uint8_t hi_rep = static_cast<uint8_t>(hi_blocks * 8);
    const int32_t hi_off = 16384 + (has_gap ? 128 : 0);

    if (sec_blocks == 32 && blocks == 32 && has_gap) {
        // Level 1 reads `score` for the LAST time in sum_subsecs!
        vadd(a0, score, score + 16384 + 128, 64, 1, 1, 1, 8, 8, 8);
        vadd(b0, score + 8192, score + 16384 + 128 + 8192, 64, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        // Immediately convert score [0..125] -> int8 in-place (ZERO vadds!) and kick off MTE3 DMA!
        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t *>(score), score, 128, 1, 1, 4, 8);
        pipe_barrier(PIPE_V);
        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t *>(score) + 16384, score + 16384 + 128, 128, 1, 1, 4, 8);
        set_flag(PIPE_V, PIPE_MTE3, event_id);
        wait_flag(PIPE_V, PIPE_MTE3, event_id);
        copy_ubuf_to_gm(p_s8_dst, reinterpret_cast<__ubuf__ int8_t *>(score), 0, 32, 32, 0, 480);

        // Run Levels 2..5 + vmuls(1/128) + vcadd + vconv IN PARALLEL with the 32 KB MTE3 store!
        vadd(a0, a0, b0, 32, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 4096, a0 + 4096, b0 + 4096, 32, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(a0, a0, b0 + 4096, 16, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 6144, a0 + 2048, b0 + 6144, 16, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(a0, a0, b0 + 6144, 8, 1, 1, 1, 8, 8, 8);
        vadd(b0 + 7168, a0 + 1024, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(a0, a0, b0 + 7168, 8, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);

        half inv128_h = static_cast<half>(0.0078125f);
        vmuls(a0, a0, inv128_h, 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vcadd(l_sub_f16, a0, 8, 1, 1, 8, false);
        pipe_barrier(PIPE_V);
        set_vector_mask(0x0ULL, 0xFFULL);
        vconv_f162f32(l_sub_f32_tmp, l_sub_f16, 1, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
        copy_ubuf_to_ubuf(l_sub_out_base + lines, l_sub_f32_tmp, 0, 1, 1, 0, 0);
        return;
    }

    // Generic 7-bit path for sb=8, 16, or tail sections
    sum_subsecs(score, scratch, l_sub_f16, l_sub_f32_tmp, l_sub_out_base, blocks, sec_blocks, has_gap, lines);
    // Note: sum_subsecs ends with copy_ubuf_to_ubuf(l_sub_out_base) without trailing PIPE_V barrier!
    pipe_barrier(PIPE_V);
    // Note: sum_subsecs scaled by 1/256; for 7-bit (128x), multiply l_sub by 2.0f!
    set_vector_mask(0x0ULL, 0xFFULL);
    for (int32_t g = 0; g < G; ++g) {
        vmuls(l_sub_out_base + g * 64 + lines, l_sub_out_base + g * 64 + lines, 2.0f, 1, 1, 1, 8, 8);
    }
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    pipe_barrier(PIPE_V);
    vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t *>(score), score, lo_rep, 1, 1, 4, 8);
    if (hi_rep > 0) {
        pipe_barrier(PIPE_V);
        vconv_f162s8r(reinterpret_cast<__ubuf__ int8_t *>(score) + 16384, score + hi_off, hi_rep, 1, 1, 4, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, event_id);
    wait_flag(PIPE_V, PIPE_MTE3, event_id);
    copy_ubuf_to_gm(p_s8_dst, reinterpret_cast<__ubuf__ int8_t *>(score),
                    0, static_cast<uint16_t>(blocks), 32, 0, 480);
}

// v6 VDEQF16 + FP16 O_accum with dedicated G==1 and 7-bit fast paths!
__aicore__ inline void o_accum_half_section_f16(
    __gm__ float *o_gm_ptr,
    __gm__ half *o_sub_base_ptr,
    __gm__ float *meta_ptr,
    __gm__ half *v_mean_f16_ptr,
    __gm__ half *v_bias_f16_ptr,
    int32_t G_idx,
    bool is_head,
    bool is_7bit,
    bool wait_prev_store,
    bool drain_store)
{
    __ubuf__ float *ub_o_acc_f32  = reinterpret_cast<__ubuf__ float *>(uintptr_t(0));       // 32 KB, 0 mod 2048
    __ubuf__ float *ub_o_old_f32  = reinterpret_cast<__ubuf__ float *>(uintptr_t(33024));   // 32 KB, 256 mod 2048
    __ubuf__ half  *ub_o_acc_f16  = reinterpret_cast<__ubuf__ half  *>(uintptr_t(66048));   // 16 KB, 512 mod 2048
    __ubuf__ half  *ub_o_sub[2]   = {
        reinterpret_cast<__ubuf__ half *>(uintptr_t(82688)),                                // 16 KB, 768 mod 2048
        reinterpret_cast<__ubuf__ half *>(uintptr_t(99328))                                 // 16 KB, 1024 mod 2048
    };
    __ubuf__ float *ub_meta       = reinterpret_cast<__ubuf__ float *>(uintptr_t(115968));  // 1536 B, 1280 mod 2048
    __ubuf__ half  *ub_meta_f16   = reinterpret_cast<__ubuf__ half  *>(uintptr_t(115968));
    __ubuf__ half  *ub_v_mean_f16 = reinterpret_cast<__ubuf__ half  *>(uintptr_t(118272));  // 1024 B, 1536 mod 2048
    __ubuf__ half  *ub_v_bias_f16 = reinterpret_cast<__ubuf__ half  *>(uintptr_t(120832));  // 1024 B, 0 mod 2048
    __ubuf__ half  *ub_brcb_exp   = reinterpret_cast<__ubuf__ half  *>(uintptr_t(122624));  // 2048 B, 1792 mod 2048
    __ubuf__ float *ub_brcb_f32   = reinterpret_cast<__ubuf__ float *>(uintptr_t(122624));  // 2048 B, 1792 mod 2048
    __ubuf__ half  *ub_brcb_l     = reinterpret_cast<__ubuf__ half  *>(uintptr_t(126208));  // 2048 B, 1280 mod 2048

    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

    copy_gm_to_ubuf(ub_meta, meta_ptr, 0, 1, 48, 0, 0);
    copy_gm_to_ubuf(ub_v_mean_f16, v_mean_f16_ptr, 0, 1, static_cast<uint16_t>(G_idx * 8), 0, 0);
    if (!is_7bit) {
        copy_gm_to_ubuf(ub_v_bias_f16, v_bias_f16_ptr, 0, 1, static_cast<uint16_t>(G_idx * 8), 0, 0);
    }
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    copy_gm_to_ubuf(ub_o_sub[0], o_sub_base_ptr, 0, 1, 512, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (!is_head) {
        copy_gm_to_ubuf(ub_o_old_f32, o_gm_ptr, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }

    if (G_idx == 1) {
        // Fast path for sb=32 (G==1): exp_rel[0] == 1.0 identically!
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(ub_brcb_l),
              reinterpret_cast<__ubuf__ uint16_t *>(ub_meta_f16 + 512), 1, 8, 8);
        if (!is_7bit) {
            vadd(ub_o_sub[0], ub_o_sub[0], ub_v_bias_f16, 64, 1, 1, 1, 8, 8, 0);
        }
        pipe_barrier(PIPE_V);
        vmul(ub_o_acc_f16, ub_v_mean_f16, ub_brcb_l, 64, 1, 1, 0, 8, 0, 1);
        pipe_barrier(PIPE_V);
        vadd(ub_o_acc_f16, ub_o_acc_f16, ub_o_sub[0], 64, 1, 1, 1, 8, 8, 8);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        pipe_barrier(PIPE_V);
    } else {
        for (int32_t g = 0; g < G_idx; ++g) {
            const int32_t cur_pp = g & 1;
            const int32_t nxt_pp = 1 - cur_pp;
            const event_t cur_ev = cur_pp == 0 ? EVENT_ID0 : EVENT_ID1;
            const event_t nxt_ev = nxt_pp == 0 ? EVENT_ID0 : EVENT_ID1;

            wait_flag(PIPE_MTE2, PIPE_V, cur_ev);
            if (g + 1 < G_idx) {
                wait_flag(PIPE_V, PIPE_MTE2, nxt_ev);
                copy_gm_to_ubuf(ub_o_sub[nxt_pp], o_sub_base_ptr + (g + 1) * (2 * 16384), 0, 1, 512, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, nxt_ev);
            }

            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(ub_brcb_exp),
                  reinterpret_cast<__ubuf__ uint16_t *>(ub_meta_f16 + 256 + g * 64), 1, 8, 8);
            vbrcb(reinterpret_cast<__ubuf__ uint16_t *>(ub_brcb_l),
                  reinterpret_cast<__ubuf__ uint16_t *>(ub_meta_f16 + 512 + g * 64), 1, 8, 8);

            __ubuf__ half *vb = ub_v_bias_f16 + g * 128;
            __ubuf__ half *vm = ub_v_mean_f16 + g * 128;
            if (!is_7bit) {
                vadd(ub_o_sub[cur_pp], ub_o_sub[cur_pp], vb, 64, 1, 1, 1, 8, 8, 0);
            }
            pipe_barrier(PIPE_V);

            if (g == 0) {
                vmul(ub_o_acc_f16, vm, ub_brcb_l, 64, 1, 1, 0, 8, 0, 1);
                pipe_barrier(PIPE_V);
                vmla(ub_o_acc_f16, ub_o_sub[0], ub_brcb_exp, 64, 1, 1, 0, 8, 8, 1);
            } else {
                vmla(ub_o_acc_f16, ub_o_sub[cur_pp], ub_brcb_exp, 64, 1, 1, 0, 8, 8, 1);
                pipe_barrier(PIPE_V);
                vmla(ub_o_acc_f16, vm, ub_brcb_l, 64, 1, 1, 0, 8, 0, 1);
            }
            set_flag(PIPE_V, PIPE_MTE2, cur_ev);
            pipe_barrier(PIPE_V);
        }
    }

    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);

    if (wait_prev_store) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }

    vconv_f162f32(ub_o_acc_f32, ub_o_acc_f16, 128, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    if (is_head) {
        vmuls(ub_o_acc_f32, ub_o_acc_f32, 64.0f, 128, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(ub_brcb_f32),
              reinterpret_cast<__ubuf__ uint32_t *>(ub_meta + 64), 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(ub_o_acc_f32,      ub_o_acc_f32,      ub_brcb_f32, 64, 1, 1, 0, 16, 16, 1);
        vmul(ub_o_acc_f32 + 64, ub_o_acc_f32 + 64, ub_brcb_f32, 64, 1, 1, 0, 16, 16, 1);
        pipe_barrier(PIPE_V);

        vbrcb(reinterpret_cast<__ubuf__ uint32_t *>(ub_brcb_f32),
              reinterpret_cast<__ubuf__ uint32_t *>(ub_meta), 1, 8, 8);
        pipe_barrier(PIPE_V);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        vmla(ub_o_acc_f32,      ub_o_old_f32,      ub_brcb_f32, 64, 1, 1, 0, 16, 16, 1);
        vmla(ub_o_acc_f32 + 64, ub_o_old_f32 + 64, ub_brcb_f32, 64, 1, 1, 0, 16, 16, 1);
        pipe_barrier(PIPE_V);
    }

    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(o_gm_ptr, ub_o_acc_f32, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    if (drain_store) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID3);
    }
}

} // namespace vc_int8pv
#endif
