// SPDX-License-Identifier: Apache-2.0
// Step 1 (M4.3): Single-Call C++ Pybind Bridge for Fused QKV Prep + Speculative Zero-VSELR HiF8 NZ-512 FA + Fused v_mean Epilogue

#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "acl/acl.h"
#include <cstdio>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "third_party_fa/wholeport/wp_tiling_regbase.h"
#include "third_party_fa/wp_fa_host_tiling.h"
#include "third_party_fa/wp_fa_host_cache.h"

extern void h3_m43_kv_mean_do(uint32_t blockDim, void* stream,
    uint8_t* kGm, uint8_t* vGm, uint8_t* partialsGm,
    uint32_t bhCount, uint32_t sk, uint32_t sShards);

extern void h3_m43_reduce_mean_do(uint32_t blockDim, void* stream,
    uint8_t* partialsGm, uint8_t* kMeanGm, uint8_t* vMeanGm,
    uint32_t bhCount, uint32_t sShards);

extern void h3_m43_qkv_fwht_quant_do(uint32_t blockDim, void* stream,
    uint8_t* qGm, uint8_t* kGm, uint8_t* vGm,
    uint8_t* kMeanGm, uint8_t* vMeanGm,
    uint8_t* qOutGm, uint8_t* kOutGm, uint8_t* vOutGm,
    uint8_t* dqGm, uint8_t* dkGm, uint8_t* dvGm,
    uint32_t bhCount, uint32_t sq, uint32_t sk,
    uint32_t nbQ, uint32_t nbK, uint32_t nbV, uint32_t enablePerm32);

extern void h3_m43_pack_deq_do(uint32_t blockDim, void* stream,
    uint8_t* dqPad, uint8_t* dkPad, uint8_t* dvPad,
    uint8_t* dqOut, uint8_t* dkOut, uint8_t* dvOut,
    uint32_t nQ, uint32_t nK, uint32_t nV);

extern void h3_fa_hif8_nz512_m43_do(uint32_t blockDim, void* stream,
    uint8_t* query, uint8_t* key, uint8_t* value,
    uint8_t* attentionOut, uint8_t* softmaxMax, uint8_t* softmaxSum, uint8_t* softmaxOut,
    uint8_t* attenMask, uint8_t* workspace, uint8_t* tiling,
    uint8_t* deqScaleQ, uint8_t* deqScaleK, uint8_t* deqScaleV, uint8_t* pScale,
    uint8_t* vMean);

namespace {

struct ScratchPool {
    int64_t cap_q = 0;
    int64_t cap_k = 0;
    int64_t cap_bh = 0;
    int64_t cap_nbq = 0;
    int64_t cap_nbk = 0;
    int64_t cap_nbv = 0;
    torch::Tensor q_q;
    torch::Tensor k_q;
    torch::Tensor v_q;
    torch::Tensor dq, dq_pad;
    torch::Tensor dk, dk_pad;
    torch::Tensor dv, dv_pad;
    torch::Tensor kv_partials;
    torch::Tensor k_mean;
    torch::Tensor v_mean;
};

ScratchPool& get_scratch(int64_t BH, int64_t S1, int64_t S2, int64_t nbQ, int64_t nbK, int64_t nbV, int64_t sShards, c10::Device dev) {
    static std::unordered_map<int, ScratchPool> pools;
    auto& p = pools[dev.index()];
    auto u8_opts = torch::TensorOptions().dtype(torch::kUInt8).device(dev);
    auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    const int64_t need_q = BH * S1 * 128;
    const int64_t need_k = BH * S2 * 128;
    if (need_q > p.cap_q) {
        p.q_q = torch::empty({need_q}, u8_opts);
        p.cap_q = need_q;
    }
    if (need_k > p.cap_k) {
        p.k_q = torch::zeros({need_k + BH * 64 * 128}, u8_opts);
        p.v_q = torch::zeros({need_k + BH * 64 * 128}, u8_opts);
        p.cap_k = need_k;
    }
    if (BH > p.cap_bh) {
        p.kv_partials = torch::empty({2 * BH * 32 * 128}, f32_opts);
        p.k_mean = torch::empty({BH, 128}, f32_opts);
        p.v_mean = torch::empty({BH, 128}, f32_opts);
        p.cap_bh = BH;
    }
    if (BH * nbQ > p.cap_nbq) {
        p.dq = torch::empty({BH * nbQ + 64}, f32_opts);
        p.dq_pad = torch::empty({(BH * nbQ + 64) * 8}, f32_opts);
        p.cap_nbq = BH * nbQ;
    }
    if (BH * nbK > p.cap_nbk) {
        p.dk = torch::empty({BH * nbK + 64}, f32_opts);
        p.dk_pad = torch::empty({(BH * nbK + 64) * 8}, f32_opts);
        p.cap_nbk = BH * nbK;
    }
    if (BH * nbV > p.cap_nbv) {
        p.dv = torch::empty({BH * nbV + 64}, f32_opts);
        p.dv_pad = torch::empty({(BH * nbV + 64) * 8}, f32_opts);
        p.cap_nbv = BH * nbV;
    }
    (void)sShards;
    return p;
}

struct AuxEntry {
    torch::Tensor sm_max;
    torch::Tensor sm_sum;
};

AuxEntry& get_aux_buffers(int64_t B, int64_t H, int64_t S1, c10::Device dev) {
    static std::unordered_map<uint64_t, AuxEntry> aux_cache;
    uint64_t key = (static_cast<uint64_t>(dev.index()) << 56)
                 ^ (static_cast<uint64_t>(B) << 44)
                 ^ (static_cast<uint64_t>(H) << 28)
                 ^ static_cast<uint64_t>(S1);
    auto it = aux_cache.find(key);
    if (it != aux_cache.end()) return it->second;
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    AuxEntry e{torch::empty({B, H, S1, 8}, opts), torch::empty({B, H, S1, 8}, opts)};
    aux_cache[key] = e;
    return aux_cache[key];
}

torch::Tensor get_scalar_f32_buf(float val, c10::Device dev) {
    static std::unordered_map<uint64_t, torch::Tensor> scalar_cache;
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    uint64_t key = (static_cast<uint64_t>(dev.index()) << 32) | static_cast<uint64_t>(bits);
    auto it = scalar_cache.find(key);
    if (it != scalar_cache.end()) return it->second;
    auto t = torch::tensor({val}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    scalar_cache[key] = t;
    return t;
}

torch::Tensor get_h128_bf16(c10::Device dev) {
    static std::unordered_map<int, torch::Tensor> h_cache;
    auto it = h_cache.find(dev.index());
    if (it != h_cache.end()) return it->second;
    auto mat = torch::ones({1, 1}, torch::kFloat32);
    for (int i = 0; i < 7; ++i) {
        auto top = torch::cat({mat, mat}, 1);
        auto bot = torch::cat({mat, -mat}, 1);
        mat = torch::cat({top, bot}, 0);
    }
    auto h = (mat / std::sqrt(128.0f)).to(torch::kBFloat16).to(dev).contiguous();
    h_cache[dev.index()] = h;
    return h;
}

// One-call Fused M4.3 v2 Forward: Cube H_128 + Pure-Vector 64-AIV QKV Quant + Speculative Zero-VSELR NZ512 FA + Fused v_mean!
torch::Tensor h3_fa_m43_forward_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double scale_value,
    int64_t core_num,
    bool debug_sync)
{
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "Expected BNSD 4D BF16 tensors");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16 && v.scalar_type() == torch::kBFloat16,
                "Expected BF16 Q/K/V");
    auto h128 = get_h128_bf16(q.device());
    // Cube MatMulV3 for H_128 (10x faster than AIV Gather FWHT!) + linearity (K-km)@H = K@H - mean(K@H)!
    auto q_c = torch::matmul(q, h128);
    if (!q_c.is_contiguous()) q_c = q_c.contiguous();
    auto k_c = torch::matmul(k, h128);
    if (!k_c.is_contiguous()) k_c = k_c.contiguous();
    auto v_c = v.is_contiguous() ? v : v.contiguous();

    const int64_t B = q_c.size(0);
    const int64_t H = q_c.size(1);
    const int64_t S1 = q_c.size(2);
    const int64_t D = q_c.size(3);
    const int64_t S2 = k_c.size(2);
    TORCH_CHECK(D == 128, "M4.3 requires D=128");
    const int64_t BH = B * H;
    const int64_t nbQ = (S1 + 127) / 128;
    const int64_t nbK = (S2 + 255) / 256;
    const int64_t nbV = (S2 + 511) / 512;

    const int64_t aic_num = (core_num > 0) ? core_num : 32;
    const int64_t aiv_num = aic_num * 2;
    int64_t sShards = 1;
    if (2 * BH < aiv_num) {
        sShards = std::min<int64_t>(32, std::max<int64_t>(1, aiv_num / (2 * BH)));
        if (S2 / sShards < 128) sShards = std::max<int64_t>(1, S2 / 128);
    }

    auto& pool = get_scratch(BH, S1, S2, nbQ, nbK, nbV, sShards, q_c.device());
    void* stream = c10_npu::getCurrentNPUStream().stream();

    // 1. Deterministic multi-shard K & V mean
    uint32_t mean_dim = static_cast<uint32_t>(std::min<int64_t>(aiv_num, 2 * BH * sShards));
    h3_m43_kv_mean_do(
        mean_dim, stream,
        reinterpret_cast<uint8_t*>(k_c.data_ptr()),
        reinterpret_cast<uint8_t*>(v_c.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.kv_partials.data_ptr()),
        static_cast<uint32_t>(BH), static_cast<uint32_t>(S2), static_cast<uint32_t>(sShards));
    if (debug_sync) { auto rc = aclrtSynchronizeStream(stream); std::fprintf(stderr, "[DBG] kv_mean rc=%d\n", (int)rc); }

    uint32_t red_dim = static_cast<uint32_t>(std::min<int64_t>(aiv_num, 2 * BH));
    h3_m43_reduce_mean_do(
        red_dim, stream,
        reinterpret_cast<uint8_t*>(pool.kv_partials.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.k_mean.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.v_mean.data_ptr()),
        static_cast<uint32_t>(BH), static_cast<uint32_t>(sShards));
    if (debug_sync) { auto rc = aclrtSynchronizeStream(stream); std::fprintf(stderr, "[DBG] reduce_mean rc=%d\n", (int)rc); }

    // 2. Single-launch 64-AIV Fused Q@H128->HiF8, (K-km)@H128->HiF8, perm32(V-vm)->HiF8
    uint32_t prep_dim = static_cast<uint32_t>(std::min<int64_t>(aiv_num, BH * (nbQ + nbK + nbV)));
    h3_m43_qkv_fwht_quant_do(
        prep_dim, stream,
        reinterpret_cast<uint8_t*>(q_c.data_ptr()),
        reinterpret_cast<uint8_t*>(k_c.data_ptr()),
        reinterpret_cast<uint8_t*>(v_c.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.k_mean.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.v_mean.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.q_q.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.k_q.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.v_q.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dq_pad.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dk_pad.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dv_pad.data_ptr()),
        static_cast<uint32_t>(BH), static_cast<uint32_t>(S1), static_cast<uint32_t>(S2),
        static_cast<uint32_t>(nbQ), static_cast<uint32_t>(nbK), static_cast<uint32_t>(nbV), 1U);
    h3_m43_pack_deq_do(
        3U, stream,
        reinterpret_cast<uint8_t*>(pool.dq_pad.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dk_pad.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dv_pad.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dq.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dk.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dv.data_ptr()),
        static_cast<uint32_t>(BH * nbQ), static_cast<uint32_t>(BH * nbK), static_cast<uint32_t>(BH * nbV));
    if (debug_sync) { auto rc = aclrtSynchronizeStream(stream); std::fprintf(stderr, "[DBG] qkv_prep rc=%d\n", (int)rc); }

    // 3. Upgraded Dual-HiFP8 NZ-512 FA (H3_M5_MODE=5 Spec 1-Pass + Zero-VSELR + DB P-Out + Fused v_mean Epilogue!)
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
    ip.bSize = B; ip.n2Size = H; ip.gSize = 1; ip.s1Size = S1; ip.s2Size = S2;
    ip.alignedS2 = wp_fa_host::AlignUp(S2, 32);
    ip.dSize = D; ip.dSizeV = D; ip.dSizeRope = 0;
    ip.keepProb = 1.0f;
    ip.scaleValue = static_cast<float>(scale_value);
    ip.preTokens = st.preTokens; ip.nextTokens = st.nextTokens;
    ip.layoutType = 3;
    ip.attenMaskCompressMode = static_cast<uint8_t>(st.compressMode);
    ip.implMode = 0;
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

    auto out = torch::empty({B, H, S1, D}, torch::TensorOptions().dtype(torch::kBFloat16).device(q_c.device()));
    auto& aux = get_aux_buffers(B, H, S1, q_c.device());
    auto hp = wp_fa_host_cache::get(&td, sizeof(td), total_ws_bytes, q_c.device());
    auto ps_tensor = get_scalar_f32_buf(std::log(16.0f), q_c.device());

    h3_fa_hif8_nz512_m43_do(
        static_cast<uint32_t>(mc.actualUsedCoreNum), stream,
        reinterpret_cast<uint8_t*>(pool.q_q.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.k_q.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.v_q.data_ptr()),
        reinterpret_cast<uint8_t*>(out.data_ptr()),
        reinterpret_cast<uint8_t*>(aux.sm_max.data_ptr()),
        reinterpret_cast<uint8_t*>(aux.sm_sum.data_ptr()),
        nullptr, nullptr,
        reinterpret_cast<uint8_t*>(hp.first),
        reinterpret_cast<uint8_t*>(hp.second),
        reinterpret_cast<uint8_t*>(pool.dq.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dk.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.dv.data_ptr()),
        reinterpret_cast<uint8_t*>(ps_tensor.data_ptr()),
        reinterpret_cast<uint8_t*>(pool.v_mean.data_ptr()));
    if (debug_sync) { auto rc = aclrtSynchronizeStream(stream); std::fprintf(stderr, "[DBG] fa_m43 rc=%d\n", (int)rc); }
    return out;
}

torch::Tensor h3_fa_m43_forward_fused(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double scale_value,
    int64_t core_num)
{
    return h3_fa_m43_forward_impl(q, k, v, scale_value, core_num, false);
}

torch::Tensor h3_fa_m43_forward_debug(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double scale_value,
    int64_t core_num)
{
    return h3_fa_m43_forward_impl(q, k, v, scale_value, core_num, true);
}

std::vector<double> h3_fa_m43_bench_parts(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    double scale_value,
    int64_t core_num,
    int64_t iters)
{
    auto h128 = get_h128_bf16(q.device());
    auto q_c = torch::matmul(q, h128).contiguous(), k_c = torch::matmul(k, h128).contiguous(), v_c = v.contiguous();
    const int64_t B = q_c.size(0), H = q_c.size(1), S1 = q_c.size(2), D = q_c.size(3), S2 = k_c.size(2);
    const int64_t BH = B * H, nbQ = (S1 + 127) / 128, nbK = (S2 + 255) / 256, nbV = (S2 + 511) / 512;
    const int64_t aic_num = (core_num > 0) ? core_num : 32, aiv_num = aic_num * 2;
    int64_t sShards = 1;
    if (2 * BH < aiv_num) {
        sShards = std::min<int64_t>(32, std::max<int64_t>(1, aiv_num / (2 * BH)));
        if (S2 / sShards < 128) sShards = std::max<int64_t>(1, S2 / 128);
    }
    auto& pool = get_scratch(BH, S1, S2, nbQ, nbK, nbV, sShards, q_c.device());
    void* stream = c10_npu::getCurrentNPUStream().stream();

    // Warmup full call
    for (int i = 0; i < 3; ++i) h3_fa_m43_forward_impl(q_c, k_c, v_c, scale_value, core_num, false);
    aclrtSynchronizeStream(stream);

    auto time_fn = [&](auto fn) -> double {
        aclrtSynchronizeStream(stream);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int64_t i = 0; i < iters; ++i) fn();
        aclrtSynchronizeStream(stream);
        auto t1 = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    uint32_t mean_dim = static_cast<uint32_t>(std::min<int64_t>(aiv_num, 2 * BH * sShards));
    uint32_t red_dim = static_cast<uint32_t>(std::min<int64_t>(aiv_num, 2 * BH));
    uint32_t prep_dim = static_cast<uint32_t>(std::min<int64_t>(aiv_num, BH * (nbQ + nbK + nbV)));

    double ms_mean = time_fn([&]() {
        h3_m43_kv_mean_do(mean_dim, stream, reinterpret_cast<uint8_t*>(k_c.data_ptr()),
            reinterpret_cast<uint8_t*>(v_c.data_ptr()), reinterpret_cast<uint8_t*>(pool.kv_partials.data_ptr()),
            BH, S2, sShards);
        h3_m43_reduce_mean_do(red_dim, stream, reinterpret_cast<uint8_t*>(pool.kv_partials.data_ptr()),
            reinterpret_cast<uint8_t*>(pool.k_mean.data_ptr()), reinterpret_cast<uint8_t*>(pool.v_mean.data_ptr()),
            BH, sShards);
    });
    double ms_prep = time_fn([&]() {
        h3_m43_qkv_fwht_quant_do(prep_dim, stream,
            reinterpret_cast<uint8_t*>(q_c.data_ptr()), reinterpret_cast<uint8_t*>(k_c.data_ptr()), reinterpret_cast<uint8_t*>(v_c.data_ptr()),
            reinterpret_cast<uint8_t*>(pool.k_mean.data_ptr()), reinterpret_cast<uint8_t*>(pool.v_mean.data_ptr()),
            reinterpret_cast<uint8_t*>(pool.q_q.data_ptr()), reinterpret_cast<uint8_t*>(pool.k_q.data_ptr()), reinterpret_cast<uint8_t*>(pool.v_q.data_ptr()),
            reinterpret_cast<uint8_t*>(pool.dq_pad.data_ptr()), reinterpret_cast<uint8_t*>(pool.dk_pad.data_ptr()), reinterpret_cast<uint8_t*>(pool.dv_pad.data_ptr()),
            BH, S1, S2, nbQ, nbK, nbV, 1U);
        h3_m43_pack_deq_do(3U, stream,
            reinterpret_cast<uint8_t*>(pool.dq_pad.data_ptr()), reinterpret_cast<uint8_t*>(pool.dk_pad.data_ptr()), reinterpret_cast<uint8_t*>(pool.dv_pad.data_ptr()),
            reinterpret_cast<uint8_t*>(pool.dq.data_ptr()), reinterpret_cast<uint8_t*>(pool.dk.data_ptr()), reinterpret_cast<uint8_t*>(pool.dv.data_ptr()),
            BH * nbQ, BH * nbK, BH * nbV);
    });
    double ms_total = time_fn([&]() {
        h3_fa_m43_forward_impl(q_c, k_c, v_c, scale_value, core_num, false);
    });
    return {ms_mean, ms_prep, ms_total - ms_mean - ms_prep, ms_total};
}

}  // namespace

PYBIND11_MODULE(h3_fa_m43_ext, m) {
    m.def("forward_fused", &h3_fa_m43_forward_fused,
          "M4.3 Fused QKV-FWHT-HiF8 Prep + Speculative Zero-VSELR NZ512 FA + Fused v_mean Epilogue (BNSD, D=128)",
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("scale") = 0.08838834764831845,
          py::arg("core_num") = 32);
    m.def("forward_debug", &h3_fa_m43_forward_debug,
          "Debug sync after each kernel launch",
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("scale") = 0.08838834764831845,
          py::arg("core_num") = 32);
    m.def("bench_parts", &h3_fa_m43_bench_parts,
          "Return [ms_mean, ms_qkv_prep, ms_fa_est, ms_total]",
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("scale") = 0.08838834764831845,
          py::arg("core_num") = 32, py::arg("iters") = 30);
}
