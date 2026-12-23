// SPDX-License-Identifier: Apache-2.0
// Host pybind11 wrapper for M4 (Stage D) FP16 DN Softmax + QF322F16_PRE + BMM2 UB DB FlashAttention on Ascend 950 DT.

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>

#include "third_party_fa/wholeport/wp_tiling_regbase.h"
#include "third_party_fa/wp_fa_host_tiling.h"
#include "third_party_fa/wp_fa_host_cache.h"

extern void h3_fa_hif8_dn_f16sm_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale);

extern void h3_fa_fp8_dn_f16sm_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale);

extern void h3_fa_fp8_dn_base_m4_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale);

extern void h3_fa_hif8_nz512_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale);

namespace {

struct AuxEntry {
    torch::Tensor sm_max;
    torch::Tensor sm_sum;
};

AuxEntry& get_aux_buffers(int64_t B, int64_t H, int64_t S1, c10::Device dev) {
    static std::unordered_map<uint64_t, AuxEntry> aux_cache;
    uint64_t key = (static_cast<uint64_t>(B) << 44) ^ (static_cast<uint64_t>(H) << 28) ^ static_cast<uint64_t>(S1);
    auto it = aux_cache.find(key);
    if (it != aux_cache.end()) {
        return it->second;
    }
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    AuxEntry e{
        torch::empty({B, H, S1, 8}, opts),
        torch::empty({B, H, S1, 8}, opts),
    };
    aux_cache[key] = e;
    return aux_cache[key];
}

torch::Tensor get_scalar_f32_buf(float val, c10::Device dev) {
    static std::unordered_map<uint64_t, torch::Tensor> scalar_cache;
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    uint64_t key = (static_cast<uint64_t>(dev.index()) << 32) | static_cast<uint64_t>(bits);
    auto it = scalar_cache.find(key);
    if (it != scalar_cache.end()) {
        return it->second;
    }
    auto t = torch::tensor({val}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    scalar_cache[key] = t;
    return t;
}

// mode: 0 = hif8_dn_f16sm (HiFP8 + QF322F16_PRE + 100% 128-wide FP16 DN Softmax + BMM2 DB)
//       1 = fp8_dn_f16sm  (FP8 E4M3 + QF322F16_PRE + 128-wide FP16 Max + ExpSub<f32,f16> + BMM2 DB)
//       2 = fp8_dn_base   (M3 stock FP8 DN FP32 Softmax reference)
torch::Tensor h3_fa_m4_forward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& deq_scale_q,
    const torch::Tensor& deq_scale_k,
    const torch::Tensor& deq_scale_v,
    double p_scale,
    double scale_value,
    int64_t mode,
    int64_t core_num)
{
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "Expected BNSD 4D tensors");
    TORCH_CHECK(q.element_size() == 1 && k.element_size() == 1 && v.element_size() == 1,
                "Expected 1-byte FP8/HiFP8 Q/K/V tensors");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "Q/K/V must be contiguous BNSD");
    TORCH_CHECK(deq_scale_q.scalar_type() == torch::kFloat32 && deq_scale_q.is_contiguous(), "deq_scale_q must be contiguous fp32");
    TORCH_CHECK(deq_scale_k.scalar_type() == torch::kFloat32 && deq_scale_k.is_contiguous(), "deq_scale_k must be contiguous fp32");
    TORCH_CHECK(deq_scale_v.scalar_type() == torch::kFloat32 && deq_scale_v.is_contiguous(), "deq_scale_v must be contiguous fp32");
    TORCH_CHECK(p_scale > 0.0, "p_scale must be positive");

    const int64_t B = q.size(0);
    const int64_t H = q.size(1);
    const int64_t S1 = q.size(2);
    const int64_t D = q.size(3);
    const int64_t S2 = k.size(2);
    TORCH_CHECK(D == 128, "M4 H3 specialized kernel requires D=128, got ", D);
    TORCH_CHECK(k.size(0) == B && k.size(1) == H && k.size(3) == D, "K shape mismatch");
    TORCH_CHECK(v.size(0) == B && v.size(1) == H && v.size(2) == S2 && v.size(3) == D, "V shape mismatch");

    const int64_t aic_num = (core_num > 0) ? core_num : 32;
    const int64_t l2_bytes = 192LL * 1024 * 1024;
    const int64_t s1_basic = 128;

    auto st = wp_fa_host::ComputeSparseTiling(
        static_cast<int64_t>(wp_fa_host::SparseMode::NO_MASK), S1, S2, 2147483647LL, 2147483647LL);
    auto mc = wp_fa_host::SetMultiCoreParamsRegbase(B, H, 1, S1, s1_basic, aic_num);
    int64_t threshold = wp_fa_host::CalcThresholdForS2Size(B, H, 1, S1, D, 0, 1, mc.actualUsedCoreNum, l2_bytes);
    auto scm = wp_fa_host::SetSplitCoreModeParam(
        static_cast<int64_t>(wp_fa_host::SparseMode::NO_MASK), S1, S2,
        st.preTokens, st.nextTokens, s1_basic, mc.s1OuterSize, threshold, false);
    int64_t total_ws_bytes = wp_fa_host::CalcWorkspaceSize(D, 128, mc.actualUsedCoreNum, true);

    optiling::FlashAttentionScoreSimplifiedTilingData td;
    std::memset(&td, 0, sizeof(td));

    auto& ip = td.inputParamsRegbase;
    ip.bSize = B;
    ip.n2Size = H;
    ip.gSize = 1;
    ip.s1Size = S1;
    ip.s2Size = S2;
    ip.alignedS2 = wp_fa_host::AlignUp(S2, 32);
    ip.dSize = D;
    ip.dSizeV = D;
    ip.dSizeRope = 0;
    ip.keepProb = 1.0f;
    ip.scaleValue = static_cast<float>(scale_value);
    ip.preTokens = st.preTokens;
    ip.nextTokens = st.nextTokens;
    ip.layoutType = 3;  // LAYOUT_BNSD
    ip.attenMaskCompressMode = static_cast<uint8_t>(st.compressMode);
    ip.implMode = (mode == 2 || mode == 3) ? 0 : 1;  // 0=HIGH_PRECISION (M3 base / NZ512), 1=HIGH_PERFORMANCE (M4 f16sm)
    ip.sparseType = static_cast<uint8_t>(st.sparseType);
    ip.s1SparseValidSize = st.s1SparseValidSize;
    ip.s2SparseValidSize = st.s2SparseValidSize;
    ip.isActualSeqLengthsNull = 1;
    ip.isActualSeqLengthsKVNull = 1;
    ip.isActualSharedPrefixLenNull = 1;
    ip.isKvContinuous = 1;
    ip.headNumRatio = 1;

    auto& mcp = td.multiCoreParamsRegbase;
    mcp.coreNum = static_cast<int32_t>(mc.actualUsedCoreNum);
    mcp.totalSize = mc.totalSize;
    mcp.s1OuterSize = mc.s1OuterSize;
    mcp.splitFactorSize = mc.splitFactorSize;
    mcp.splitFactorTailSize = mc.splitFactorTailSize;
    mcp.firstFullLoadS1OuterIdx = scm.firstFullLoadS1OuterIdx;
    mcp.splitCoreMode = static_cast<uint8_t>(scm.splitCoreMode);

    auto out = torch::empty({B, H, S1, D}, torch::TensorOptions().dtype(torch::kBFloat16).device(q.device()));
    auto& aux = get_aux_buffers(B, H, S1, q.device());
    auto hp = wp_fa_host_cache::get(&td, sizeof(td), total_ws_bytes, q.device());

    // Fast paths (mode 0/1/3) expect precomputed ln(pScale) in pScaleGm[0]; stock M3 (mode 2) expects raw pScale
    float ps_val = (mode == 2) ? static_cast<float>(p_scale) : std::log(static_cast<float>(p_scale));
    auto ps_tensor = get_scalar_f32_buf(ps_val, q.device());

    void* stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t block_dim = static_cast<uint32_t>(mc.actualUsedCoreNum);

    auto* q_ptr = reinterpret_cast<uint8_t*>(q.data_ptr());
    auto* k_ptr = reinterpret_cast<uint8_t*>(k.data_ptr());
    auto* v_ptr = reinterpret_cast<uint8_t*>(v.data_ptr());
    auto* o_ptr = reinterpret_cast<uint8_t*>(out.data_ptr());
    auto* sm_max_ptr = reinterpret_cast<uint8_t*>(aux.sm_max.data_ptr());
    auto* sm_sum_ptr = reinterpret_cast<uint8_t*>(aux.sm_sum.data_ptr());
    auto* ws_ptr = reinterpret_cast<uint8_t*>(hp.first);
    auto* td_ptr = reinterpret_cast<uint8_t*>(hp.second);
    auto* dq_ptr = reinterpret_cast<uint8_t*>(deq_scale_q.data_ptr());
    auto* dk_ptr = reinterpret_cast<uint8_t*>(deq_scale_k.data_ptr());
    auto* dv_ptr = reinterpret_cast<uint8_t*>(deq_scale_v.data_ptr());
    auto* ps_ptr = reinterpret_cast<uint8_t*>(ps_tensor.data_ptr());

    if (mode == 0) {
        h3_fa_hif8_dn_f16sm_do(block_dim, stream, q_ptr, k_ptr, v_ptr, o_ptr, sm_max_ptr, sm_sum_ptr,
                               nullptr, nullptr, ws_ptr, td_ptr, dq_ptr, dk_ptr, dv_ptr, ps_ptr);
    } else if (mode == 1) {
        h3_fa_fp8_dn_f16sm_do(block_dim, stream, q_ptr, k_ptr, v_ptr, o_ptr, sm_max_ptr, sm_sum_ptr,
                              nullptr, nullptr, ws_ptr, td_ptr, dq_ptr, dk_ptr, dv_ptr, ps_ptr);
    } else if (mode == 2) {
        h3_fa_fp8_dn_base_m4_do(block_dim, stream, q_ptr, k_ptr, v_ptr, o_ptr, sm_max_ptr, sm_sum_ptr,
                                nullptr, nullptr, ws_ptr, td_ptr, dq_ptr, dk_ptr, dv_ptr, ps_ptr);
    } else if (mode == 3) {
        h3_fa_hif8_nz512_do(block_dim, stream, q_ptr, k_ptr, v_ptr, o_ptr, sm_max_ptr, sm_sum_ptr,
                            nullptr, nullptr, ws_ptr, td_ptr, dq_ptr, dk_ptr, dv_ptr, ps_ptr);
    } else {
        TORCH_CHECK(false, "Unknown M4 mode: ", mode);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(h3_fa_m4_ext, m) {
    m.def("forward", &h3_fa_m4_forward,
          "M4 H3 Dual 8-Bit + QF322F16_PRE + 128-Wide FP16 DN Softmax + BMM2 DB FlashAttention (BNSD, D=128)",
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("deq_scale_q"), py::arg("deq_scale_k"), py::arg("deq_scale_v"),
          py::arg("p_scale") = 16.0, py::arg("scale") = 0.08838834764831845,
          py::arg("mode") = 0, py::arg("core_num") = 32);
}
