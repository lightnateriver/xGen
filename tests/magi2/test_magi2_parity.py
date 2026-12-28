# SPDX-License-Identifier: Apache-2.0
"""Unit, isolation, topology, and numerical parity tests for MAGI-2 Preview on xGen.

Run on CPU or Ascend 950 DT:
    PYTHONPATH=x_base:x_diffusers pytest -q tests/magi2/test_magi2_parity.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Zero-impact isolation checks (run even without torch!)
# ---------------------------------------------------------------------------

def test_zero_reference_in_existing_xgen_entries() -> None:
    """Existing xGen models, adaptors, and entry points must not reference magi2."""
    guarded_files = [
        REPO_ROOT / "example/diffusers/infer.py",
        REPO_ROOT / "example/diffusers/infer_batch.py",
        REPO_ROOT / "example/diffusers/infer_minimax_h3_image.py",
        REPO_ROOT / "x_diffusers/x_diffusers/adaptor/config.py",
        REPO_ROOT / "x_diffusers/x_diffusers/adaptor/load_pipe.py",
        REPO_ROOT / "x_diffusers/x_diffusers/adaptor/infer_tools.py",
        REPO_ROOT / "x_diffusers/x_diffusers/adaptor/runtime_env.py",
        REPO_ROOT / "x_diffusers/x_diffusers/framework/__init__.py",
    ]
    for path in guarded_files:
        text = path.read_text(encoding="utf-8")
        assert "magi2" not in text.lower(), f"Unexpected magi2 coupling in existing file: {path}"


def test_importing_x_diffusers_does_not_load_magi2() -> None:
    sys.modules.pop("x_diffusers.framework.magi2", None)
    import x_diffusers  # noqa: F401

    assert "x_diffusers.framework.magi2" not in sys.modules


# ---------------------------------------------------------------------------
# 2. Torch-backed topology, packing, math, and NPU 950 DT parity tests
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch")


def _tiny_config():
    from x_diffusers.framework.magi2.configuration import Magi2MHCConfig, Magi2MoEConfig, Magi2PreviewConfig

    return Magi2PreviewConfig(
        num_layers=4,
        hidden_size=128,
        head_dim=32,
        num_query_groups=4,
        video_in_channels=16,
        audio_in_channels=12,
        text_in_channels=32,
        intermediate_factor=2.0,
        multimodal_layers=(0, 3),
        params_dtype=torch.float32,
        mhc=Magi2MHCConfig(enabled=True, num_streams=4, sinkhorn_iterations=10),
        moe=Magi2MoEConfig(
            num_heads=4,
            num_experts=8,
            top_k=2,
            expert_intermediate_size=64,
            shared_expert_intermediate_size=64,
            modality_shared_expert_intermediate_size=64,
            layers=(1, 2),
        ),
    )


def test_950dt_topology_validation(monkeypatch) -> None:
    from x_diffusers.framework.magi2.configuration import Magi2RuntimeConfig
    from x_diffusers.framework.magi2.parallel import validate_magi2_topology

    monkeypatch.setenv("XGEN_DEVICE", "npu")

    # Recommended 8-card 950 DT: CFG=2 x SP=4 (768 experts <= 1024)
    validate_magi2_topology(
        Magi2RuntimeConfig(model_path="/tmp/m", cfg_parallel_size=2, ulysses_degree=4, tensor_parallel_size=1, text_encoder_tp_size=8),
        world_size=8,
    )
    # 4-card 950 DT: SP=4
    validate_magi2_topology(
        Magi2RuntimeConfig(model_path="/tmp/m", cfg_parallel_size=1, ulysses_degree=4, tensor_parallel_size=1, text_encoder_tp_size=4),
        world_size=4,
    )
    # 8-card alternate: TP=4 x SP=2
    validate_magi2_topology(
        Magi2RuntimeConfig(model_path="/tmp/m", cfg_parallel_size=1, ulysses_degree=2, tensor_parallel_size=4, text_encoder_tp_size=8),
        world_size=8,
    )
    # Invalid: TP=2 x SP=4 -> 6 local MoE heads x 256 = 1536 > 1024!
    with pytest.raises(ValueError, match="1024"):
        validate_magi2_topology(
            Magi2RuntimeConfig(model_path="/tmp/m", cfg_parallel_size=1, ulysses_degree=4, tensor_parallel_size=2, text_encoder_tp_size=8),
            world_size=8,
        )
    # Invalid by default: SP=8 -> 12 MoE heads not divisible by 8
    with pytest.raises(ValueError, match="not divisible"):
        validate_magi2_topology(
            Magi2RuntimeConfig(model_path="/tmp/m", cfg_parallel_size=1, ulysses_degree=8, tensor_parallel_size=1, text_encoder_tp_size=8),
            world_size=8,
        )


def test_swiglu7_layout_equivalence() -> None:
    from x_diffusers.framework.magi2.layers.native import (
        swiglu7_native,
        swiglu7_pair_native,
        swiglu7_split_native,
    )

    torch.manual_seed(0)
    gate = torch.randn(17, 64, dtype=torch.bfloat16) * 5.0
    up = torch.randn(17, 64, dtype=torch.bfloat16) * 5.0
    interleaved = torch.stack((gate, up), dim=-1).reshape(17, 128)
    split = torch.cat((gate, up), dim=-1)

    y_inter = swiglu7_native(interleaved)
    y_pair = swiglu7_pair_native(gate, up)
    y_split = swiglu7_split_native(split)
    assert torch.equal(y_inter, y_pair)
    assert torch.equal(y_inter, y_split)


def test_lse_sink_correction_exact() -> None:
    from x_diffusers.framework.magi2.layers.native import (
        correct_out_lse_with_sink,
        torch_varlen_attention_with_sink,
    )

    torch.manual_seed(1)
    T, H, D = 24, 4, 16
    q = torch.randn(T, H, D, dtype=torch.float32)
    k = torch.randn(T, H, D, dtype=torch.float32)
    v = torch.randn(T, H, D, dtype=torch.float32)
    sink = torch.randn(2, H, dtype=torch.float32)
    cu = torch.tensor([0, T], dtype=torch.int32)

    ref = torch_varlen_attention_with_sink(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, sink=sink)
    scores = torch.einsum("qhd,khd->hqk", q, k) * (D**-0.5)
    lse = torch.logsumexp(scores, dim=-1)  # [H, T]
    out_nosink = torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)
    corrected, _ = correct_out_lse_with_sink(out_nosink, lse, sink)
    assert torch.allclose(corrected, ref, atol=1e-5, rtol=1e-5)


def test_mhc_doubly_stochastic() -> None:
    from x_diffusers.framework.magi2.layers.native import sinkhorn_knopp

    torch.manual_seed(2)
    logits = torch.randn(11, 4, 4, dtype=torch.float32)
    mat = sinkhorn_knopp(logits, iterations=20, epsilon=1e-12)
    assert torch.allclose(mat.sum(dim=-1), torch.ones(11, 4), atol=1e-5)
    assert torch.allclose(mat.sum(dim=-2), torch.ones(11, 4), atol=1e-5)


def test_tiny_transformer_step_cache_parity_and_sampler() -> None:
    from x_diffusers.framework.magi2.data_proxy import Magi2DataProxy, ModelInput
    from x_diffusers.framework.magi2.loader import init_magi2_transformer_deterministic
    from x_diffusers.framework.magi2.modeling import Magi2PreviewTransformer
    from x_diffusers.framework.magi2.parallel import Magi2ParallelContext
    from x_diffusers.framework.magi2.sampler import CFGConfig, Magi2PreviewSampler, SamplerInput, build_magi2_preview_schedulers

    cfg = _tiny_config()
    with torch.device("meta"):
        model = Magi2PreviewTransformer(cfg, Magi2ParallelContext.single_rank())
    init_magi2_transformer_deterministic(model, seed=1234, device="cpu")

    proxy = Magi2DataProxy()
    torch.manual_seed(7)
    x_t = torch.randn(2, 16, 2, 2, 2)
    a_t = torch.randn(2, 5, 12)
    txt = torch.randn(2, 6, 32)
    mi = ModelInput(
        x_t=x_t,
        audio_x_t=a_t,
        audio_feat_len=[5, 5],
        txt_feat=txt,
        txt_feat_len=[6, 4],
        t=torch.tensor([0.5, 0.5]),
        per_token_video_t=torch.full((2, 1, 2, 2, 2), 0.5),
        per_token_audio_t=torch.full((2, 5, 1), 0.5),
    )

    packed_nocache = proxy.process_input(mi)
    out_nocache = model(*packed_nocache.model_args)

    cache = {}
    packed_c0 = proxy.process_input(mi, step_cache=cache)
    out_c0 = model(*packed_c0.model_args, step_cache=cache, step_index=0)
    packed_c1 = proxy.process_input(mi, step_cache=cache)
    out_c1 = model(*packed_c1.model_args, step_cache=cache, step_index=1)

    assert torch.equal(out_nocache, out_c0)
    assert torch.equal(out_nocache, out_c1)
    assert packed_c0.varlen_handler.video_token_counts == (8, 8)

    # Full 2-step FlowUniPC sampler run
    v_sched, a_sched = build_magi2_preview_schedulers(2, device="cpu", shift=7.0)
    sampler = Magi2PreviewSampler(model, proxy, cache_step_metadata=True)
    vl, al = sampler.sample(
        SamplerInput(
            video_t_list=v_sched.timesteps,
            audio_t_list=a_sched.timesteps,
            latent=x_t[:1],
            audio_latent=a_t[:1],
            txt_feat=txt[:1],
            null_txt_feat=txt[1:],
            ref_audio_feat=torch.zeros(1, 0, 12),
            ref_video_feat=None,
            video_scheduler=v_sched,
            audio_scheduler=a_sched,
            cfg_config=CFGConfig(),
        )
    )
    assert vl.shape == x_t[:1].shape and torch.isfinite(vl).all()
    assert al.shape == a_t[:1].shape and torch.isfinite(al).all()


def test_prompt_json_markdown_and_audio_key_conversion() -> None:
    from x_diffusers.framework.magi2.audio_decoder import convert_stable_audio_decoder_key
    from x_diffusers.framework.magi2.conditioning import normalize_prompt

    assert normalize_prompt("plain prompt") == "plain prompt"
    structured = '{"global_layer": {"context": "snowy forest", "description": "a fox walks"}}'
    md = normalize_prompt(structured)
    assert "context: snowy forest" in md and "a fox walks" in md

    assert convert_stable_audio_decoder_key("pretransform.model.decoder.layers.0.weight_v") == "conv1.weight_v"
    assert (
        convert_stable_audio_decoder_key("pretransform.model.decoder.layers.1.layers.0.alpha")
        == "block.0.snake1.alpha"
    )
    assert (
        convert_stable_audio_decoder_key("pretransform.model.decoder.layers.2.layers.2.layers.1.weight_g")
        == "block.1.res_unit1.conv1.weight_g"
    )
    assert convert_stable_audio_decoder_key("pretransform.model.decoder.layers.7.bias") == "conv2.bias"
    assert convert_stable_audio_decoder_key("pretransform.model.encoder.layers.0.weight") is None


@pytest.mark.skipif(not (hasattr(torch, "npu") and torch.npu.is_available()), reason="Requires Ascend NPU")
def test_npu_950dt_triton_kernels_parity() -> None:
    from x_diffusers.framework.magi2.layers.native import (
        compute_topk_probs_and_indices_native,
        native_mhc_mix,
        native_mhc_post_residual,
        swiglu7_native,
        swiglu7_split_native,
    )
    from x_diffusers.framework.magi2.layers.npu_950_triton import (
        try_mhc_mix_950,
        try_mhc_post_residual_950,
        try_moe_router_topk_950,
        try_swiglu7_interleaved_950,
        try_swiglu7_split_950,
    )

    dev = torch.device("npu:0")
    torch.manual_seed(42)

    # 1. SwiGLU7 split & interleaved
    x_split = torch.randn(512, 2560, device=dev, dtype=torch.bfloat16)
    out_split = try_swiglu7_split_950(x_split)
    if out_split is not None:
        assert torch.allclose(out_split.float(), swiglu7_split_native(x_split).float(), atol=2e-2, rtol=2e-2)

    out_inter = try_swiglu7_interleaved_950(x_split)
    if out_inter is not None:
        assert torch.allclose(out_inter.float(), swiglu7_native(x_split).float(), atol=2e-2, rtol=2e-2)

    # 2. mHC Sinkhorn + Mix
    packed = torch.randn(256, 24, device=dev, dtype=torch.float32)
    post_l, res_l = packed[:, 4:8], packed[:, 8:].view(256, 4, 4)
    ap, bp = torch.tensor([0.01], device=dev), torch.randn(4, device=dev)
    ar, br = torch.tensor([0.01], device=dev), torch.randn(4, 4, device=dev)
    ref_p, ref_r = native_mhc_post_residual(post_l, res_l, ap, bp, ar, br, scale=1 / 110.0, out_dtype=torch.bfloat16)
    tri_pr = try_mhc_post_residual_950(post_l, res_l, ap, bp, ar, br, scale=1 / 110.0, out_dtype=torch.bfloat16)
    if tri_pr is not None:
        assert torch.allclose(tri_pr[0].float(), ref_p.float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(tri_pr[1].float(), ref_r.float(), atol=2e-2, rtol=2e-2)

    streams = torch.randn(256, 4, 3072, device=dev, dtype=torch.bfloat16)
    branch = torch.randn(256, 3072, device=dev, dtype=torch.bfloat16)
    ref_mix = native_mhc_mix(streams, branch, ref_p, ref_r)
    tri_mix = try_mhc_mix_950(streams, branch, ref_p, ref_r)
    if tri_mix is not None:
        assert torch.allclose(tri_mix.float(), ref_mix.float(), atol=3e-2, rtol=2e-2)

    # 3. MoE Router Top-K
    logits = torch.randn(3, 512, 256, device=dev, dtype=torch.float32)
    bias = torch.randn(3, 256, device=dev, dtype=torch.float32) * 0.05
    ref_probs, ref_ids = compute_topk_probs_and_indices_native(logits, 6, expert_bias=bias)
    tri_route = try_moe_router_topk_950(logits, 6, expert_bias=bias)
    if tri_route is not None:
        assert torch.equal(tri_route[1], ref_ids)
        assert torch.allclose(tri_route[0], ref_probs, atol=1e-4, rtol=1e-4)
