// SPDX-License-Identifier: Apache-2.0
// Host pybind11 wrapper for M3 Dual 8-Bit (FP8 E4M3 & HiFP8) H3 FlashAttention on Ascend 950 DT.

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>

#include "third_party_fa/wholeport/wp_tiling_regbase.h"
#include "third_party_fa/wp_fa_host_tiling.h"
#include "third_party_fa/wp_fa_host_cache.h"

extern void h3_fa_fp8_dn_base_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale);

extern void h3_fa_fp8_dn_fixdeq_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale);

extern void h3_fa_hif8_dn_fixdeq_do(uint32_t blockDim, void* stream,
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

// mode: 0 = fp8_e4m3_dn_base   (stock FP8 DN, AIV Muls dScale, pScale from tensor)
//       1 = fp8_e4m3_dn_fixdeq (FP8 DN + Cube Fixpipe QF322F32_PRE deqScalar + skip sm copyout)
//       2 = hif8_dn_fixdeq     (HiFP8 DN + Cube Fixpipe QF322F32_PRE deqScalar + skip sm copyout)
torch::Tensor h3_fa_fp8_forward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& deq_scale_q,
    const torch::Tensor& deq_scale_k,
    const torch::Tensor& deq_scale_v,
    const torch::Tensor& p_scale,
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
    TORCH_CHECK(p_scale.scalar_type() == torch::kFloat32 && p_scale.is_contiguous(), "p_scale must be contiguous fp32");

    const int64_t B = q.size(0);
    const int64_t H = q.size(1);
    const int64_t S1 = q.size(2);
    const int64_t D = q.size(3);
    const int64_t S2 = k.size(2);
    TORCH_CHECK(D == 128, "M3 H3 specialized kernel requires D=128, got ", D);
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
    ip.implMode = (mode == 0) ? 0 : 1;  // 0=HIGH_PRECISION, 1=HIGH_PERFORMANCE (fixdeq)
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
    auto* ps_ptr = reinterpret_cast<uint8_t*>(p_scale.data_ptr());

    if (mode == 0) {
        h3_fa_fp8_dn_base_do(block_dim, stream, q_ptr, k_ptr, v_ptr, o_ptr, sm_max_ptr, sm_sum_ptr,
                             nullptr, nullptr, ws_ptr, td_ptr, dq_ptr, dk_ptr, dv_ptr, ps_ptr);
    } else if (mode == 1) {
        h3_fa_fp8_dn_fixdeq_do(block_dim, stream, q_ptr, k_ptr, v_ptr, o_ptr, sm_max_ptr, sm_sum_ptr,
                               nullptr, nullptr, ws_ptr, td_ptr, dq_ptr, dk_ptr, dv_ptr, ps_ptr);
    } else if (mode == 2) {
        h3_fa_hif8_dn_fixdeq_do(block_dim, stream, q_ptr, k_ptr, v_ptr, o_ptr, sm_max_ptr, sm_sum_ptr,
                                nullptr, nullptr, ws_ptr, td_ptr, dq_ptr, dk_ptr, dv_ptr, ps_ptr);
    } else {
        TORCH_CHECK(false, "Unknown M3 mode: ", mode);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(h3_fa_fp8_ext, m) {
    m.def("forward", &h3_fa_fp8_forward,
          "M3 H3 Dual 8-Bit (FP8 E4M3 / HiFP8) 1:2 MIX Cube->UB FlashAttention (BNSD, D=128)",
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("deq_scale_q"), py::arg("deq_scale_k"), py::arg("deq_scale_v"),
          py::arg("p_scale"), py::arg("scale"), py::arg("mode") = 0, py::arg("core_num") = 32);
}
