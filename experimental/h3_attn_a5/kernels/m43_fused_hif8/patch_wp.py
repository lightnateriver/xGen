
import pathlib

p = pathlib.Path("/work/xGen_loop1/experimental/h3_attn_a5/kernels/m43_fused_hif8/third_party_fa/wholeport/wp_block_vec_base.h")
txt = p.read_text(encoding="utf-8")

# 1. Add vMeanGm member (zero extra UB — reuses m5POutBuf during final Bmm2DataCopyOut!)
old1 = "    TBuf<> mm2InBuf;"
new1 = """    TBuf<> mm2InBuf;
#if defined(H3_M43_FUSED_VMEAN)
    GlobalTensor<float> vMeanGm;
    bool hasVMean = false;
#endif"""
assert old1 in txt, "old1 not found"
txt = txt.replace(old1, new1, 1)

# 2. Bind vMeanGm from unused pse pointer when !hasPse
old2 = """        if constexpr (hasPse) {
            pseGm.SetGlobalBuffer((__gm__ pseShiftType *)pse);
            pseSlope = pse;
        }"""
new2 = """        if constexpr (hasPse) {
            pseGm.SetGlobalBuffer((__gm__ pseShiftType *)pse);
            pseSlope = pse;
        }
#if defined(H3_M43_FUSED_VMEAN)
        else {
            if (pse != nullptr) {
                vMeanGm.SetGlobalBuffer((__gm__ float *)pse);
                hasVMean = true;
            } else {
                hasVMean = false;
            }
        }
#endif"""
assert old2 in txt, "old2 not found"
txt = txt.replace(old2, new2, 1)

# 3. Bmm2DataCopyOut: add fused v_mean epilogue reusing m5POutBuf (zero extra UB!)
old4 = """        if constexpr (!POST_QUANT) {
            RowInvalid(vec2ResUb, vec2S1Idx, runInfo, constInfo, dSizeAligned64);
            Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, vec2CalcSize);
        }"""
new4 = """        if constexpr (!POST_QUANT) {
            RowInvalid(vec2ResUb, vec2S1Idx, runInfo, constInfo, dSizeAligned64);
#if defined(H3_M43_FUSED_VMEAN) && defined(H3_M5_MODE) && (H3_M5_MODE >= 1)
            if constexpr (IsSameType<VEC2_RES_T, float>::value && useNz) {
                if (this->hasVMean) {
                    WaitFlag<HardEvent::MTE3_V>(mte3ToVId[1]);
                    LocalTensor<float> vmUb = this->m5POutBuf.template Get<float>();
                    const int64_t vmOff = (runInfo.boIdx * constInfo.n2Size + runInfo.n2oIdx) * 128;
                    DataCopy(vmUb, this->vMeanGm[vmOff], 128);
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t r = 0; r < static_cast<uint32_t>(runInfo.vec2S1RealSize); ++r) {
                        Add(vec2ResUb[r * dSizeAligned64], vec2ResUb[r * dSizeAligned64], vmUb, 128);
                    }
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::MTE3_V>(mte3ToVId[1]);
                }
            }
#endif
            Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, vec2CalcSize);
        }"""
assert old4 in txt, "old4 not found"
txt = txt.replace(old4, new4, 1)

p.write_text(txt, encoding="utf-8")
print("PATCHED m5-derived wp_block_vec_base.h OK!")
