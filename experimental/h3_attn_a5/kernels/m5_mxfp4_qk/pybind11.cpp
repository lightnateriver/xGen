// SPDX-License-Identifier: Apache-2.0
// Host pybind11 wrapper for M5: MXFP4_E2M1 QK x HiFP8 PV (BN=512 NZ) FlashAttention on Ascend 950 DT.

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>

#include "third_party_fa/wholeport/wp_tiling_regbase.h"
#include "third_party_fa/wp_fa_host_tiling.h"
#include "third_party_fa/wp_fa_host_cache.h"

extern void h3_fa_m5_mxfp4_qk_hif8_pv_nz512_do(uint32_t blockDim, void* stream,
    uint8_t* queryFp4, uint8_t* keyFp4, uint8_t* valueHif8,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* scaleQ_e8m0, uint8_t* scaleK_e8m0, uint8_t* deqScaleV, uint8_t* pScale,
    uint8_t* qPrefHif8, uint8_t* kPrefHif8, uint8_t* deqQPref, uint8_t* deqKPref);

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

torch::Tensor h3_fa_m5_forward_impl(
    const torch::Tensor& q_fp4,
    const torch::Tensor& q_scale,
    const torch::Tensor& k_fp4,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_hif8,
    const torch::Tensor& deq_scale_v,
    uint8_t* q_pref_ptr,
    uint8_t* k_pref_ptr,
    uint8_t* deq_q_pref_ptr,
    uint8_t* deq_k_pref_ptr,
    double p_scale,
    double scale_value,
    int64_t core_num)
{
    TORCH_CHECK(q_fp4.dim() == 4 && k_fp4.dim() == 4 && v_hif8.dim() == 4, "Expected BNSD 4D tensors");
    TORCH_CHECK(q_fp4.element_size() == 1 && k_fp4.element_size() == 1 && v_hif8.element_size() == 1,
                "Expected packed 1-byte fp4x2 Q/K and 1-byte HiFP8 V");
    TORCH_CHECK(q_fp4.is_contiguous() && k_fp4.is_contiguous() && v_hif8.is_contiguous(), "Q/K/V must be contiguous");
    TORCH_CHECK(q_scale.element_size() == 1 && q_scale.is_contiguous(), "q_scale must be contiguous uint8/e8m0");
    TORCH_CHECK(k_scale.element_size() == 1 && k_scale.is_contiguous(), "k_scale must be contiguous uint8/e8m0");
    TORCH_CHECK(deq_scale_v.scalar_type() == torch::kFloat32 && deq_scale_v.is_contiguous(), "deq_scale_v must be contiguous fp32");
    TORCH_CHECK(p_scale > 0.0, "p_scale must be positive");

    const int64_t B = q_fp4.size(0);
    const int64_t H = q_fp4.size(1);
    const int64_t S1 = q_fp4.size(2);
    const int64_t S2 = k_fp4.size(2);
    const int64_t D = v_hif8.size(3);
    TORCH_CHECK(D == 128 && q_fp4.size(3) == 64 && k_fp4.size(3) == 64,
                "M5 H3 kernel requires D=128 (q/k last dim=64 packed fp4x2), got D=", D);
    TORCH_CHECK(q_scale.numel() == B * H * S1 * 4, "q_scale numel mismatch");
    TORCH_CHECK(k_scale.numel() == B * H * S2 * 4, "k_scale numel mismatch");
    TORCH_CHECK(k_fp4.size(0) == B && k_fp4.size(1) == H, "K batch/head mismatch");
    TORCH_CHECK(v_hif8.size(0) == B && v_hif8.size(1) == H && v_hif8.size(2) == S2, "V shape mismatch");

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
    ip.implMode = 0;    // HIGH_PRECISION -> NZ512 path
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

    auto out = torch::empty({B, H, S1, D}, torch::TensorOptions().dtype(torch::kBFloat16).device(q_fp4.device()));
    auto& aux = get_aux_buffers(B, H, S1, q_fp4.device());
    auto hp = wp_fa_host_cache::get(&td, sizeof(td), total_ws_bytes, q_fp4.device());

    float ps_val = std::log(static_cast<float>(p_scale));
    auto ps_tensor = get_scalar_f32_buf(ps_val, q_fp4.device());

    void* stream = c10_npu::getCurrentNPUStream().stream();
    uint32_t block_dim = static_cast<uint32_t>(mc.actualUsedCoreNum);

    h3_fa_m5_mxfp4_qk_hif8_pv_nz512_do(
        block_dim, stream,
        reinterpret_cast<uint8_t*>(q_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(k_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(v_hif8.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(aux.sm_max.data_ptr()),
        reinterpret_cast<uint8_t*>(aux.sm_sum.data_ptr()),
        nullptr, nullptr,
        reinterpret_cast<uint8_t*>(hp.first),
        reinterpret_cast<uint8_t*>(hp.second),
        reinterpret_cast<uint8_t*>(q_scale.data_ptr()),
        reinterpret_cast<uint8_t*>(k_scale.data_ptr()),
        reinterpret_cast<uint8_t*>(deq_scale_v.data_ptr()),
        reinterpret_cast<uint8_t*>(ps_tensor.data_ptr()),
        q_pref_ptr, k_pref_ptr, deq_q_pref_ptr, deq_k_pref_ptr);
    return out;
}

torch::Tensor h3_fa_m5_forward(
    const torch::Tensor& q_fp4,
    const torch::Tensor& q_scale,
    const torch::Tensor& k_fp4,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_hif8,
    const torch::Tensor& deq_scale_v,
    double p_scale,
    double scale_value,
    int64_t core_num)
{
    return h3_fa_m5_forward_impl(
        q_fp4, q_scale, k_fp4, k_scale, v_hif8, deq_scale_v,
        nullptr, nullptr, nullptr, nullptr, p_scale, scale_value, core_num);
}

torch::Tensor h3_fa_m5_forward_prefix(
    const torch::Tensor& q_fp4,
    const torch::Tensor& q_scale,
    const torch::Tensor& k_fp4,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_hif8,
    const torch::Tensor& deq_scale_v,
    const torch::Tensor& q_pref_hif8,
    const torch::Tensor& k_pref_hif8,
    const torch::Tensor& deq_q_pref,
    const torch::Tensor& deq_k_pref,
    double p_scale,
    double scale_value,
    int64_t core_num)
{
    TORCH_CHECK(q_pref_hif8.is_contiguous() && k_pref_hif8.is_contiguous(), "Prefix Q/K must be contiguous");
    TORCH_CHECK(deq_q_pref.scalar_type() == torch::kFloat32 && deq_q_pref.is_contiguous(), "deq_q_pref must be fp32");
    TORCH_CHECK(deq_k_pref.scalar_type() == torch::kFloat32 && deq_k_pref.is_contiguous(), "deq_k_pref must be fp32");
    return h3_fa_m5_forward_impl(
        q_fp4, q_scale, k_fp4, k_scale, v_hif8, deq_scale_v,
        reinterpret_cast<uint8_t*>(q_pref_hif8.data_ptr()),
        reinterpret_cast<uint8_t*>(k_pref_hif8.data_ptr()),
        reinterpret_cast<uint8_t*>(deq_q_pref.data_ptr()),
        reinterpret_cast<uint8_t*>(deq_k_pref.data_ptr()),
        p_scale, scale_value, core_num);
}

}  // namespace

PYBIND11_MODULE(h3_fa_m5_ext, m) {
    m.def("forward", &h3_fa_m5_forward,
          py::arg("q_fp4"), py::arg("q_scale"),
          py::arg("k_fp4"), py::arg("k_scale"),
          py::arg("v_hif8"), py::arg("deq_scale_v"),
          py::arg("p_scale") = 16.0, py::arg("scale_value") = 0.08838834764831845,
          py::arg("core_num") = 32);
    m.def("forward_prefix", &h3_fa_m5_forward_prefix,
          py::arg("q_fp4"), py::arg("q_scale"),
          py::arg("k_fp4"), py::arg("k_scale"),
          py::arg("v_hif8"), py::arg("deq_scale_v"),
          py::arg("q_pref_hif8"), py::arg("k_pref_hif8"),
          py::arg("deq_q_pref"), py::arg("deq_k_pref"),
          py::arg("p_scale") = 16.0, py::arg("scale_value") = 0.08838834764831845,
          py::arg("core_num") = 32);
}
