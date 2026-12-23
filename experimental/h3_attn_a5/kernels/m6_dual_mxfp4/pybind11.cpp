// SPDX-License-Identifier: Apache-2.0
// Host pybind11 wrapper for M6: Dual MXFP4_E2M1 (QK + PV) + 1-Block Prefix-HiFP8 (BN=512 NZ) on Ascend 950 DT.

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>

#include "third_party_fa/wholeport/wp_tiling_regbase.h"
#include "third_party_fa/wp_fa_host_tiling.h"
#include "third_party_fa/wp_fa_host_cache.h"

extern void h3_fa_m6_dual_mxfp4_nz512_do(uint32_t blockDim, void* stream,
    uint8_t* queryFp4, uint8_t* keyFp4, uint8_t* valueFp4,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* scaleQ_e8m0, uint8_t* scaleK_e8m0, uint8_t* deqVPref, uint8_t* pScale,
    uint8_t* qPrefHif8, uint8_t* kPrefHif8, uint8_t* deqQPref, uint8_t* deqKPref,
    uint8_t* scaleV_e8m0, uint8_t* vPrefHif8);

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

torch::Tensor h3_fa_m6_forward(
    const torch::Tensor& q_fp4,
    const torch::Tensor& q_scale,
    const torch::Tensor& k_fp4,
    const torch::Tensor& k_scale,
    const torch::Tensor& v_fp4,
    const torch::Tensor& v_scale,
    const torch::Tensor& q_pref_hif8,
    const torch::Tensor& k_pref_hif8,
    const torch::Tensor& v_pref_hif8,
    const torch::Tensor& deq_q_pref,
    const torch::Tensor& deq_k_pref,
    const torch::Tensor& deq_v_pref,
    double p_scale,
    double scale_value,
    int64_t core_num)
{
    TORCH_CHECK(q_fp4.dim() == 4 && k_fp4.dim() == 4, "Expected BNSD 4D Q/K tensors");
    TORCH_CHECK(v_fp4.dim() == 5, "Expected chunked 5D v_fp4 [B, H, nBlk256, 128, 128]");
    TORCH_CHECK(q_fp4.is_contiguous() && k_fp4.is_contiguous() && v_fp4.is_contiguous(), "Q/K/V fp4 must be contiguous");
    TORCH_CHECK(q_scale.is_contiguous() && k_scale.is_contiguous() && v_scale.is_contiguous(), "Q/K/V scales must be contiguous");
    TORCH_CHECK(q_pref_hif8.is_contiguous() && k_pref_hif8.is_contiguous() && v_pref_hif8.is_contiguous(), "Prefix HiFP8 must be contiguous");
    TORCH_CHECK(deq_q_pref.scalar_type() == torch::kFloat32 && deq_q_pref.is_contiguous(), "deq_q_pref must be fp32");
    TORCH_CHECK(deq_k_pref.scalar_type() == torch::kFloat32 && deq_k_pref.is_contiguous(), "deq_k_pref must be fp32");
    TORCH_CHECK(deq_v_pref.scalar_type() == torch::kFloat32 && deq_v_pref.is_contiguous(), "deq_v_pref must be fp32");

    const int64_t B = q_fp4.size(0);
    const int64_t H = q_fp4.size(1);
    const int64_t S1 = q_fp4.size(2);
    const int64_t S2 = k_fp4.size(2);
    const int64_t D = 128;
    const int64_t n_v_blk = (S2 + 255) / 256;
    TORCH_CHECK(q_fp4.size(3) == 64 && k_fp4.size(3) == 64, "Expected D=128 (64 packed fp4x2 bytes)");
    TORCH_CHECK(v_fp4.size(0) == B && v_fp4.size(1) == H && v_fp4.size(2) == n_v_blk &&
                v_fp4.size(3) == 128 && v_fp4.size(4) == 128, "v_fp4 shape mismatch");
    TORCH_CHECK(v_scale.numel() == B * H * n_v_blk * 128 * 8, "v_scale numel mismatch");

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

    h3_fa_m6_dual_mxfp4_nz512_do(
        block_dim, stream,
        reinterpret_cast<uint8_t*>(q_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(k_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(v_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(aux.sm_max.data_ptr()),
        reinterpret_cast<uint8_t*>(aux.sm_sum.data_ptr()),
        nullptr, nullptr,
        reinterpret_cast<uint8_t*>(hp.first),
        reinterpret_cast<uint8_t*>(hp.second),
        reinterpret_cast<uint8_t*>(q_scale.data_ptr()),
        reinterpret_cast<uint8_t*>(k_scale.data_ptr()),
        reinterpret_cast<uint8_t*>(deq_v_pref.data_ptr()),
        reinterpret_cast<uint8_t*>(ps_tensor.data_ptr()),
        reinterpret_cast<uint8_t*>(q_pref_hif8.data_ptr()),
        reinterpret_cast<uint8_t*>(k_pref_hif8.data_ptr()),
        reinterpret_cast<uint8_t*>(deq_q_pref.data_ptr()),
        reinterpret_cast<uint8_t*>(deq_k_pref.data_ptr()),
        reinterpret_cast<uint8_t*>(v_scale.data_ptr()),
        reinterpret_cast<uint8_t*>(v_pref_hif8.data_ptr()));
    return out;
}

}  // namespace

PYBIND11_MODULE(h3_fa_m6_ext, m) {
    m.def("forward", &h3_fa_m6_forward,
          py::arg("q_fp4"), py::arg("q_scale"),
          py::arg("k_fp4"), py::arg("k_scale"),
          py::arg("v_fp4"), py::arg("v_scale"),
          py::arg("q_pref_hif8"), py::arg("k_pref_hif8"), py::arg("v_pref_hif8"),
          py::arg("deq_q_pref"), py::arg("deq_k_pref"), py::arg("deq_v_pref"),
          py::arg("p_scale") = 16.0, py::arg("scale_value") = 0.08838834764831845,
          py::arg("core_num") = 32);
}
