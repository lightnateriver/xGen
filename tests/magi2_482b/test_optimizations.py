"""CPU unit tests for MAGI-2 (482B) 910B3 optimization modules (quant, fused_ops, vclaser, parallel, mHC)."""

from __future__ import annotations

import os
import pytest
import torch

from x_diffusers.framework.magi2_482b import fused_ops, parallel, vclaser_attn
from x_diffusers.framework.magi2_482b.magi2 import (
    ForwardContext,
    HyperConnection,
    MultiHeadMoE,
)
from x_diffusers.framework.magi2_482b.magi2_config import MoEConfig
from x_diffusers.framework.magi2_482b.quant import QUANT_LINEAR_ATTRS


def test_quant_linear_attrs_protect_sensitive_and_audio_paths():
    """Never include FP32 adapters, router, mHC, linear_g, or Audio VAE in quantizable linears."""
    forbidden = {"linear_g", "proj", "router", "video_embedder", "audio_embedder", "final_linear_audio"}
    assert QUANT_LINEAR_ATTRS.isdisjoint(forbidden)
    assert {"linear_qkv", "linear_proj", "split_linear", "merge_linear"}.issubset(QUANT_LINEAR_ATTRS)


def test_vclaser_step_gating_and_magic_encoding(monkeypatch):
    monkeypatch.delenv("MAGI2_VCLASER_ATTN", raising=False)
    vclaser_attn.set_current_step(5)
    assert not vclaser_attn.is_enabled_for_current_step()

    monkeypatch.setenv("MAGI2_VCLASER_ATTN", "1")
    monkeypatch.setenv("MAGI2_VCLASER_MIN_STEP", "1")
    vclaser_attn.set_current_step(0)
    assert not vclaser_attn.is_enabled_for_current_step()
    vclaser_attn.set_current_step(1)
    assert vclaser_attn.is_enabled_for_current_step()
    vclaser_attn.set_current_step(0)


def test_fused_ops_disabled_by_default_and_cpu_safe(monkeypatch):
    monkeypatch.delenv("MAGI2_CUSTOM_FUSED_OPS", raising=False)
    x = torch.zeros((4, 4096), dtype=torch.bfloat16)
    assert not fused_ops.is_enabled(x)
    assert not fused_ops.clipped_swiglu_quant_beneficial(x)
    monkeypatch.setenv("MAGI2_CUSTOM_FUSED_OPS", "1")
    # Still False on CPU tensors
    assert not fused_ops.is_enabled(x)


def test_parallel_async_single_rank_identity():
    x = torch.randn((8, 16, 4))
    assert torch.equal(parallel.seq_to_head_async(x)(), x)
    assert torch.equal(parallel.head_to_seq_async(x)(), x)


def test_mhc_post_res_transposed_exact_parity():
    torch.manual_seed(0)
    T, n, c = 12, 4, 64
    s = torch.randn((T, n, c), dtype=torch.bfloat16)
    out = torch.randn((T, c), dtype=torch.bfloat16)
    h_post = torch.rand((T, n), dtype=torch.float32) * 2.0
    h_res = torch.softmax(torch.randn((T, n, n), dtype=torch.float32), dim=-1)
    y_std = HyperConnection.post(s, out, h_post, h_res, res_transposed=False)
    y_tr = HyperConnection.post(s, out, h_post, h_res.transpose(-1, -2).contiguous(), res_transposed=True)
    assert torch.equal(y_std, y_tr)


def test_forward_context_perm_inv_perm():
    modality = torch.tensor([2, 0, 1, 0, 2, 1, 0, 0], dtype=torch.long)
    ctx = ForwardContext(modality, valid=7)
    assert ctx.sizes == [4, 2, 2]
    reordered = modality[ctx.perm]
    assert reordered.tolist() == [0, 0, 0, 0, 1, 1, 2, 2]
    assert torch.equal(reordered[ctx.inv_perm], modality)


def test_moe_route_shapes_and_probabilities():
    torch.manual_seed(7)
    cfg = MoEConfig(num_experts=8, top_k=2, num_heads=2, expert_intermediate_size=16, route_scale=2.5)
    moe = MultiHeadMoE(32, cfg)
    with torch.no_grad():
        moe.router.weight.normal_(0, 0.1)
        moe.router.expert_bias.zero_()
    x = torch.randn((5, 2, 16), dtype=torch.bfloat16)
    probs, ids = moe._route(x)
    assert probs.shape == (2, 5, 2)
    assert ids.shape == (2, 5, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.full((2, 5), 2.5), atol=1e-4)
