# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""Pure-PyTorch reference layers for MAGI-2 Preview (oracle & CPU/fallback path)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common_layers import MHCTensorTuple, ModalityDispatcher
from ..parallel import Magi2ParallelGroup, ep_dispatch, ep_undispatch

RoutingScore = Literal["softmax", "sigmoid"]


# ---------------------------------------------------------------------------
# SwiGLU7 (GPT-OSS-style clamped SwiGLU: alpha=1.702, limit=7.0)
# ---------------------------------------------------------------------------

_SWIGLU_CHUNK_NUMEL = 32 * 1024 * 1024  # Chunk >32M elems (~128 MiB FP32) to prevent 30+ GiB 540p MoE HBM spikes


def swiglu7_native(
    x: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Interleaved ``[..., gate_0, up_0, gate_1, up_1, ...]`` SwiGLU7."""
    target = x.dtype if out_dtype is None else out_dtype
    if x.numel() <= _SWIGLU_CHUNK_NUMEL:
        x_f32 = x.to(torch.float32)
        gate, linear = x_f32[..., ::2], x_f32[..., 1::2]
        gate = gate.clamp(max=limit)
        linear = linear.clamp(min=-limit, max=limit)
        return (gate * torch.sigmoid(alpha * gate) * (linear + 1.0)).to(target)

    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    x_2d = x.reshape(-1, x.shape[-1])
    out = torch.empty(out_shape, device=x.device, dtype=target)
    out_2d = out.reshape(-1, out_shape[-1])
    rows = x_2d.shape[0]
    chunk_rows = max(1, _SWIGLU_CHUNK_NUMEL // max(1, x_2d.shape[-1]))
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        sl = x_2d[start:end]
        g = sl[:, ::2].float().clamp_(max=limit)
        u = sl[:, 1::2].float().clamp_(min=-limit, max=limit)
        sig = torch.sigmoid(g * alpha)
        g.mul_(sig).mul_(u.add_(1.0))
        out_2d[start:end].copy_(g.to(target))
    return out


def swiglu7_pair_native(
    gate: torch.Tensor,
    up: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    dtype = gate.dtype
    if gate.numel() <= _SWIGLU_CHUNK_NUMEL:
        g = gate.float().clamp(max=limit)
        u = up.float().clamp(min=-limit, max=limit)
        return (g * torch.sigmoid(alpha * g) * (u + 1.0)).to(dtype)

    gate_2d = gate.reshape(-1, gate.shape[-1])
    up_2d = up.reshape(-1, up.shape[-1])
    out = torch.empty_like(gate)
    out_2d = out.reshape(-1, gate.shape[-1])
    rows = gate_2d.shape[0]
    chunk_rows = max(1, _SWIGLU_CHUNK_NUMEL // max(1, gate_2d.shape[-1]))
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        g = gate_2d[start:end].float().clamp_(max=limit)
        u = up_2d[start:end].float().clamp_(min=-limit, max=limit)
        sig = torch.sigmoid(g * alpha)
        g.mul_(sig).mul_(u.add_(1.0))
        out_2d[start:end].copy_(g.to(dtype))
    return out


def swiglu7_split_native(
    gate_up: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """Split-halves ``[..., :I] = gate, [..., I:] = up`` SwiGLU7."""
    gate, up = gate_up.chunk(2, dim=-1)
    return swiglu7_pair_native(gate, up, alpha=alpha, limit=limit)


# ---------------------------------------------------------------------------
# MultiModalityRMSNorm (zero-delta: weight + 1.0)
# ---------------------------------------------------------------------------

class MultiModalityRMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        eps: float = 1e-6,
        num_modality: int = 1,
        num_patterns: int = 1,
        out_dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.num_modality = num_modality
        self.num_patterns = num_patterns
        self.out_dtype = out_dtype
        self.weight = nn.Parameter(
            torch.zeros(num_patterns * dim * num_modality, dtype=torch.float32, device=device)
        )

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        original_dtype = tensor.dtype
        split = tensor.shape[-1] != self.dim
        if split and (tensor.ndim < 2 or tensor.shape[-2] * tensor.shape[-1] != self.dim or self.num_patterns != 1):
            raise ValueError(f"cannot normalize {tuple(tensor.shape)} over {self.dim} features")
        feature_shape = tuple(tensor.shape[-2:]) if split else (self.num_patterns, self.dim)
        normalized = tensor.float()
        reduce_dims = (-2, -1) if split else -1
        normalized = normalized * torch.rsqrt(normalized.square().mean(dim=reduce_dims, keepdim=True) + self.eps)
        if self.num_modality == 1:
            weight = self.weight.view(feature_shape) + 1.0
            result = normalized * weight
        else:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for multimodal RMSNorm")
            inputs = modality_dispatcher.dispatch(normalized)
            weights = self.weight.view(self.num_modality, *feature_shape)
            result = modality_dispatcher.undispatch(
                *(part * (weights[index] + 1.0) for index, part in enumerate(inputs))
            )
        return result.to(self.out_dtype or original_dtype)


# ---------------------------------------------------------------------------
# Partial RoPE
# ---------------------------------------------------------------------------

def rotate_half(x: torch.Tensor, interleaved: bool = False) -> torch.Tensor:
    if not interleaved:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
) -> torch.Tensor:
    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > x.shape[-1]:
        raise ValueError(f"RoPE dimension {rotary_dim} exceeds head dimension {x.shape[-1]}")
    if interleaved:
        cos_t = cos.unsqueeze(-2).repeat_interleave(2, dim=-1)
        sin_t = sin.unsqueeze(-2).repeat_interleave(2, dim=-1)
    else:
        cos_t = torch.cat((cos, cos), dim=-1).unsqueeze(-2)
        sin_t = torch.cat((sin, sin), dim=-1).unsqueeze(-2)
    rotated = x[..., :rotary_dim] * cos_t + rotate_half(x[..., :rotary_dim], interleaved) * sin_t
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


# ---------------------------------------------------------------------------
# Manifold-Constrained Hyper-Connections (mHC)
# ---------------------------------------------------------------------------

def sinkhorn_knopp(matrix_logits: torch.Tensor, iterations: int, epsilon: float) -> torch.Tensor:
    matrix = torch.exp(matrix_logits - matrix_logits.amax(dim=(-2, -1), keepdim=True))
    for _ in range(iterations):
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + epsilon)
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + epsilon)
    return matrix


def native_mhc_post_residual(
    post_logits: torch.Tensor,
    residual_logits: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_residual: torch.Tensor,
    bias_residual: torch.Tensor,
    *,
    scale: float,
    iterations: int = 20,
    epsilon: float = 1e-12,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    post = 2.0 * torch.sigmoid(alpha_post * scale * post_logits + bias_post.unsqueeze(0))
    residual = sinkhorn_knopp(
        alpha_residual * scale * residual_logits.float() + bias_residual.unsqueeze(0).float(),
        iterations,
        epsilon,
    )
    return post.to(out_dtype), residual.to(out_dtype)


def native_mhc_mix(
    streams: torch.Tensor,
    branch_output: torch.Tensor,
    post_coefficients: torch.Tensor,
    residual_matrix: torch.Tensor,
) -> torch.Tensor:
    branch = torch.einsum("tn,tc->tnc", post_coefficients, branch_output)
    mixed = torch.einsum("tij,tjc->tic", residual_matrix, streams)
    return mixed + branch


class MHCHandler:
    """Exact four-stream manifold-constrained hyper-connection math."""

    def __init__(
        self,
        num_streams: int,
        hidden_size: int,
        *,
        sinkhorn_iterations: int = 20,
        sinkhorn_epsilon: float = 1e-12,
        dtype: torch.dtype = torch.float32,
        fused_mhc: bool = False,
    ) -> None:
        self.num_streams = num_streams
        self.hidden_size = hidden_size
        self.sinkhorn_iterations = sinkhorn_iterations
        self.sinkhorn_epsilon = sinkhorn_epsilon
        self.dtype = dtype
        self.matmul_scale = 1.0 / math.sqrt(float(num_streams * hidden_size))
        self.fused_mhc = fused_mhc

    def flatten(self, tensor: torch.Tensor) -> torch.Tensor:
        self._check_multi(tensor)
        return tensor.view(tensor.shape[0], -1)

    def compute_logits(
        self,
        flattened: torch.Tensor,
        norm: Callable[[torch.Tensor], torch.Tensor],
        phi_fused: torch.Tensor,
    ) -> MHCTensorTuple:
        if flattened.ndim != 2 or flattened.shape[-1] != self.num_streams * self.hidden_size:
            raise ValueError("invalid flattened mHC shape")
        fused = norm(flattened).to(self.dtype) @ phi_fused
        pre, post, residual = torch.split(
            fused,
            (self.num_streams, self.num_streams, self.num_streams**2),
            dim=-1,
        )
        return pre, post, residual.view(-1, self.num_streams, self.num_streams)

    def apply_pre(
        self,
        streams: torch.Tensor,
        alpha_bias_logits: MHCTensorTuple,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        self._check_multi(streams)
        alpha, bias, logits = alpha_bias_logits
        coefficients = torch.sigmoid(alpha * self.matmul_scale * logits + bias.unsqueeze(0))
        coefficients = coefficients.to(out_dtype or streams.dtype)
        return torch.einsum("tn,tnc->tc", coefficients, streams)

    def compute_post_residual(
        self,
        post: MHCTensorTuple,
        residual: MHCTensorTuple,
        *,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha_post, bias_post, post_logits = post
        alpha_residual, bias_residual, residual_logits = residual
        if self.fused_mhc and post_logits.device.type == "npu":
            from .npu_950_triton import try_mhc_post_residual_950

            res = try_mhc_post_residual_950(
                post_logits,
                residual_logits,
                alpha_post,
                bias_post,
                alpha_residual,
                bias_residual,
                scale=self.matmul_scale,
                iterations=self.sinkhorn_iterations,
                epsilon=self.sinkhorn_epsilon,
                out_dtype=out_dtype,
            )
            if res is not None:
                return res
        return native_mhc_post_residual(
            post_logits,
            residual_logits,
            alpha_post,
            bias_post,
            alpha_residual,
            bias_residual,
            scale=self.matmul_scale,
            iterations=self.sinkhorn_iterations,
            epsilon=self.sinkhorn_epsilon,
            out_dtype=out_dtype,
        )

    def hyper_connect(
        self,
        residual_streams: torch.Tensor,
        branch_output: torch.Tensor,
        post_coefficients: torch.Tensor,
        residual_matrix: torch.Tensor,
    ) -> torch.Tensor:
        self._check_multi(residual_streams)
        if branch_output.ndim != 2 or branch_output.shape[-1] != self.hidden_size:
            raise ValueError("invalid mHC branch-output shape")
        if self.fused_mhc and residual_streams.device.type == "npu":
            from .npu_950_triton import try_mhc_mix_950

            res = try_mhc_mix_950(residual_streams, branch_output, post_coefficients, residual_matrix)
            if res is not None:
                return res
        return native_mhc_mix(residual_streams, branch_output, post_coefficients, residual_matrix)

    def _check_multi(self, tensor: torch.Tensor) -> None:
        expected = (self.num_streams, self.hidden_size)
        if tensor.ndim != 3 or tensor.shape[1:] != expected:
            raise ValueError(f"expected mHC tensor [tokens,{expected[0]},{expected[1]}], got {tuple(tensor.shape)}")


# ---------------------------------------------------------------------------
# Packed Attention with Learned Sink
# ---------------------------------------------------------------------------

def correct_out_lse_with_sink(
    out: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold zero-value sink logits into ``(out[T,H,D], lse[H,T])`` exactly."""
    if sink is None or sink.numel() == 0:
        return out, lse
    if out.ndim != 3 or lse.ndim != 2 or sink.ndim != 2:
        raise ValueError(
            f"expected out[T,H,D], lse[H,T], sink[num_sink,H], got {tuple(out.shape)}, {tuple(lse.shape)}, {tuple(sink.shape)}"
        )
    old_lse = lse.float().transpose(0, 1)  # [T, H]
    sink_lse = torch.logsumexp(sink.float(), dim=0).unsqueeze(0)  # [1, H]
    if old_lse.shape[-1] != sink_lse.shape[-1]:
        raise ValueError("attention sink and FlashAttention head counts differ")
    new_lse = torch.logaddexp(old_lse, sink_lse)
    delta = old_lse - new_lse
    delta = torch.where(torch.isfinite(delta), delta, torch.full_like(delta, -torch.inf))
    corrected = out * torch.exp(delta).unsqueeze(-1).to(out.dtype)
    return corrected, new_lse.transpose(0, 1).contiguous()


def _repeat_kv_heads(tensor: torch.Tensor, query_heads: int) -> torch.Tensor:
    kv_heads = tensor.shape[1]
    if kv_heads == query_heads:
        return tensor
    if query_heads % kv_heads:
        raise ValueError(f"query heads {query_heads} must divide KV heads {kv_heads}")
    return tensor.repeat_interleave(query_heads // kv_heads, dim=1)


def torch_varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
    query_chunk_size: int = 512,
) -> torch.Tensor:
    output = torch.empty_like(q)
    scale = q.shape[-1] ** -0.5
    cu_q = cu_seqlens_q.cpu().tolist()
    cu_k = cu_seqlens_k.cpu().tolist()
    for b in range(len(cu_q) - 1):
        qs, qe = int(cu_q[b]), int(cu_q[b + 1])
        ks, ke = int(cu_k[b]), int(cu_k[b + 1])
        q_part = q[qs:qe].float()
        k_part = _repeat_kv_heads(k[ks:ke], q.shape[1]).float()
        v_part = _repeat_kv_heads(v[ks:ke], q.shape[1]).float()
        for off in range(0, max(1, q_part.shape[0]), query_chunk_size):
            q_chunk = q_part[off : off + query_chunk_size]
            if q_chunk.shape[0] == 0:
                continue
            scores = torch.einsum("qhd,khd->hqk", q_chunk, k_part) * scale
            if softcap > 0:
                scores = softcap * torch.tanh(scores / softcap)
            if sink is not None and sink.numel() > 0:
                sink_scores = sink.float().transpose(0, 1).unsqueeze(1).expand(-1, q_chunk.shape[0], -1)
                probs = torch.softmax(torch.cat((scores, sink_scores), dim=-1), dim=-1)[..., : k_part.shape[0]]
            else:
                probs = torch.softmax(scores, dim=-1)
            output[qs + off : qs + off + q_chunk.shape[0]] = torch.einsum(
                "hqk,khd->qhd", probs, v_part
            ).to(output.dtype)
    return output


def varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int | None = None,
    max_seqlen_k: int | None = None,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
    **_kwargs,
) -> torch.Tensor:
    del max_seqlen_q, max_seqlen_k
    return torch_varlen_attention_with_sink(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        softcap=softcap,
        sink=sink,
    )


# ---------------------------------------------------------------------------
# Multi-Head MoE (Native Reference)
# ---------------------------------------------------------------------------

def compute_topk_probs_and_indices_native(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    score_func: RoutingScore = "sigmoid",
    expert_bias: torch.Tensor | None = None,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    if score_func == "sigmoid":
        router_scores = torch.sigmoid(router_logits)
    elif score_func == "softmax":
        router_scores = torch.softmax(router_logits, dim=-1)
    else:
        raise ValueError(f"unsupported routing score function {score_func!r}")
    selection_scores = router_scores
    if expert_bias is not None:
        selection_scores = selection_scores + expert_bias.view(router_logits.shape[0], 1, -1)
    topk_indices = torch.topk(selection_scores, top_k, dim=-1).indices
    topk_probs = router_scores.gather(-1, topk_indices)
    if route_norm:
        topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=norm_eps)
    return topk_probs, topk_indices


def global_sort_routes(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    heads, sequence, top_k = topk_indices.shape
    device = topk_indices.device
    head_offset = torch.arange(heads, device=device).view(heads, 1, 1) * num_experts
    flattened_experts = (topk_indices + head_offset).reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_tokens = torch.arange(sequence, device=device).view(1, sequence, 1).expand(heads, sequence, top_k).reshape(-1)
    order = flattened_experts.argsort(stable=True)
    gather_ids = flat_tokens[order].to(torch.int32)
    sorted_probs = flat_probs[order].float()
    counts = torch.bincount(flattened_experts, minlength=heads * num_experts)
    offsets = torch.zeros(heads * num_experts + 1, device=device, dtype=torch.long)
    offsets[1:] = counts.cumsum(0)
    return gather_ids, sorted_probs, offsets


def torch_mh_moe_forward(
    x: torch.Tensor,
    gather_ids: torch.Tensor,
    probs: torch.Tensor,
    expert_offsets: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    output = torch.zeros_like(x)
    experts_per_head = (expert_offsets.numel() - 1) // x.shape[1]
    for flat_expert in range(expert_offsets.numel() - 1):
        begin = int(expert_offsets[flat_expert].item())
        end = int(expert_offsets[flat_expert + 1].item())
        if begin == end:
            continue
        head = flat_expert // experts_per_head
        token_ids = gather_ids[begin:end].long()
        expert_input = x.index_select(0, token_ids)[:, head]
        gate = expert_input @ w_gate[flat_expert]
        up = expert_input @ w_up[flat_expert]
        hidden = swiglu7_pair_native(gate, up)
        expert_output = hidden @ w_down[flat_expert]
        expert_output = expert_output * probs[begin:end, None].to(expert_output.dtype)
        output[:, head].index_add_(0, token_ids, expert_output)
    return output


@dataclass(frozen=True)
class Magi2MultiHeadMoEConfig:
    hidden_size: int
    num_heads: int
    num_experts: int
    top_k: int
    expert_intermediate_size: int
    params_dtype: torch.dtype
    score_func: RoutingScore = "sigmoid"
    route_norm: bool = True
    route_scale: float = 1.0
    router_bias_source: str = "ema"
    fuse_w13: bool = False
    fused_swiglu7: bool = False
    fused_router: bool = False


class Magi2MultiHeadMoE(nn.Module):
    """Checkpoint-compatible head-routed MoE with zero-sync EP split forwarding."""

    _EP_SHARDED_PARAMETER_NAMES = frozenset(
        {"gate", "W_gate", "W_up", "W_down", "router.expert_bias", "router.expert_bias_ema"}
    )

    def __init__(
        self,
        config: Magi2MultiHeadMoEConfig,
        *,
        ep_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__()
        if config.hidden_size % config.num_heads:
            raise ValueError("hidden_size must be divisible by the number of MoE heads")
        self.config = config
        self.num_heads = config.num_heads
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.d_head = config.hidden_size // config.num_heads
        self.d_expert = config.expert_intermediate_size
        self.ep_group = ep_group or Magi2ParallelGroup(None, 1, 0, (0,), False)
        self.padded_num_heads = math.ceil(self.num_heads / self.ep_group.world_size) * self.ep_group.world_size
        self.local_num_heads = self.padded_num_heads // self.ep_group.world_size
        self.local_flatten_num_experts = self.local_num_heads * self.num_experts
        self.ep_pad_heads = self.padded_num_heads - self.num_heads
        self.local_head_start = self.ep_group.rank * self.local_num_heads
        self.has_real_moe_heads = self.local_head_start < self.num_heads

        self.gate = nn.Parameter(torch.empty(self.local_flatten_num_experts, self.d_head, dtype=torch.float32))
        self.W_gate = nn.Parameter(
            torch.empty(self.local_flatten_num_experts, self.d_head, self.d_expert, dtype=config.params_dtype)
        )
        self.W_up = nn.Parameter(
            torch.empty(self.local_flatten_num_experts, self.d_head, self.d_expert, dtype=config.params_dtype)
        )
        self.W_down = nn.Parameter(
            torch.empty(self.local_flatten_num_experts, self.d_expert, self.d_head, dtype=config.params_dtype)
        )
        self.router = nn.Module()
        self.router.expert_bias = nn.Parameter(
            torch.zeros(self.local_flatten_num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        self.router.expert_bias_ema = nn.Parameter(
            torch.zeros(self.local_flatten_num_experts, dtype=torch.float32),
            requires_grad=False,
        )

    def prepare_weights_post_load(self) -> None:
        """Hook overridden by NPU backend to build zero-overhead fused W13 bank."""

    def ep_slice(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        if checkpoint_tensor.shape[0] == self.local_flatten_num_experts:
            return checkpoint_tensor
        start = self.local_head_start * self.num_experts
        end = min(start + self.local_flatten_num_experts, checkpoint_tensor.shape[0])
        if start >= checkpoint_tensor.shape[0]:
            return torch.zeros(
                (self.local_flatten_num_experts, *checkpoint_tensor.shape[1:]),
                dtype=checkpoint_tensor.dtype,
                device=checkpoint_tensor.device,
            )
        local = checkpoint_tensor[start:end]
        if local.shape[0] < self.local_flatten_num_experts:
            pad = torch.zeros(
                (self.local_flatten_num_experts - local.shape[0], *local.shape[1:]),
                dtype=local.dtype,
                device=local.device,
            )
            local = torch.cat((local, pad), dim=0)
        return local

    def _compute_topk(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return compute_topk_probs_and_indices_native(
            logits,
            self.top_k,
            score_func=self.config.score_func,
            expert_bias=bias,
            route_norm=self.config.route_norm,
        )

    def _route(self, x_heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate = self.gate.view(self.local_num_heads, self.num_experts, self.d_head).float()
        x_route = x_heads.transpose(0, 1).to(torch.float32, memory_format=torch.contiguous_format)
        logits = torch.einsum("hsd,hed->hse", x_route, gate)
        bias_tensor = (
            self.router.expert_bias if self.config.router_bias_source == "main" else self.router.expert_bias_ema
        )
        bias = bias_tensor.view(self.local_num_heads, self.num_experts)
        probs, indices = self._compute_topk(logits, bias)
        return probs * self.config.route_scale, indices

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        probabilities, indices = self._route(x_heads)
        gather_ids, sorted_probs, offsets = global_sort_routes(probabilities, indices, self.num_experts)
        return torch_mh_moe_forward(x_heads, gather_ids, sorted_probs, offsets, self.W_gate, self.W_up, self.W_down)

    def forward(
        self,
        x: torch.Tensor,
        sequence_split_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        if self.ep_group.world_size > 1 and self.ep_group.replicated_sequence:
            local_hidden_size = self.local_num_heads * self.d_head
            if x.shape[-1] != local_hidden_size:
                raise ValueError(f"TP-local MAGI MoE input width {x.shape[-1]}, expected {local_hidden_size}")
            local = x.view(-1, self.local_num_heads, self.d_head)
            output = self._local_forward(local) if self.has_real_moe_heads else torch.zeros_like(local)
            return output.reshape(-1, local_hidden_size)

        x_heads = x.view(-1, self.num_heads, self.d_head)
        if self.ep_pad_heads:
            padding = x_heads.new_zeros((x_heads.shape[0], self.ep_pad_heads, self.d_head))
            x_heads = torch.cat((x_heads, padding), dim=1)
        resolved_splits = sequence_split_sizes
        if self.ep_group.world_size > 1:
            # P1 optimization: reuse precomputed cp_split_sizes from Magi2SequenceDispatcher
            # to eliminate 36 x 100 = 3,600 blocking all_gather + .item() syncs per video!
            x_heads, resolved_splits = ep_dispatch(x_heads, self.ep_group, resolved_splits)
        output = self._local_forward(x_heads) if self.has_real_moe_heads else torch.zeros_like(x_heads)
        if self.ep_group.world_size > 1:
            assert resolved_splits is not None
            output = ep_undispatch(output, self.ep_group, resolved_splits)
        if self.ep_pad_heads:
            output = output[:, : self.num_heads]
        return output.reshape(-1, self.num_heads * self.d_head)
