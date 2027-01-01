# Adapted for xGen from SandAI-org/MAGI-2 @ 7d76568. See docs/MAGI2-482B.md for changes.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE in this package.

"""The MAGI-2 diffusion transformer.

One sequence of tokens (video, audio, text, references) runs through ``num_layers`` layers. Every layer keeps
``num_stream`` residual streams (manifold-constrained hyper-connections, mHC) and has

* attention: dense grouped-query attention over every valid token, with a sigmoid output gate and attention sinks;
* an MLP: a dense SwiGLU MLP in the first and last layers, a multi-head MoE in the others.

Layers listed in ``mm_layers`` keep one weight per modality (video, audio, text) for their norms and projections.

Parallelism (see :mod:`inference.infra.parallel`): every rank holds an even share of the rows; attention gathers
every row of its share of the heads (Ulysses), the MoE gathers every row of its share of the MoE heads (expert
parallel). Parameter names follow the released checkpoints.
"""

from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from . import parallel
from .attention import attention_with_sinks
from .magi2_config import ModelConfig, MoEConfig

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3

_ONES_GAMMA_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def _npu_fused_enabled(tensor: torch.Tensor) -> bool:
    return tensor.device.type == "npu" and os.environ.get("MAGI2_NPU_FUSED_KERNELS", "1") != "0"


def _async_overlap_enabled(tensor: torch.Tensor) -> bool:
    return (
        tensor.device.type == "npu"
        and parallel.world_size() > 1
        and os.environ.get("MAGI2_ASYNC_OVERLAP", "1") != "0"
    )


def _ones_gamma(dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (dim, device, dtype)
    g = _ONES_GAMMA_CACHE.get(key)
    if g is None:
        g = torch.ones(dim, device=device, dtype=dtype)
        _ONES_GAMMA_CACHE[key] = g
    return g


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class ForwardContext:
    """This rank's rows of one forward. Inside the layers the rows are sorted by modality (video, audio, text), so a
    per-modality weight applies to a contiguous slice; ``sizes`` are the slice lengths. The first ``valid`` rows of
    the whole sequence are tokens, the rest padding."""

    def __init__(self, modality: torch.Tensor, valid: int, rope: Optional[torch.Tensor] = None) -> None:
        if modality.device.type == "npu":
            # Avoid int64 ArgSort AICPU fallback (modality is in {0, 1, 2}, exact in FP32).
            self.perm = torch.argsort(modality.float(), stable=True)
            self.inv_perm = torch.empty_like(self.perm)
            self.inv_perm[self.perm] = torch.arange(self.perm.numel(), device=self.perm.device, dtype=self.perm.dtype)
        else:
            self.perm = torch.argsort(modality, stable=True)
            self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid
        self.rope_cos_4d: Optional[torch.Tensor] = None
        self.rope_sin_4d: Optional[torch.Tensor] = None
        if rope is not None and _npu_fused_enabled(rope):
            half = rope.shape[-1] // 2
            sin_r = rope.float()[:, :half]
            cos_r = rope.float()[:, half:]
            self.rope_cos_4d = torch.cat([cos_r, cos_r], dim=-1).view(1, rope.shape[0], 1, 2 * half).contiguous()
            self.rope_sin_4d = torch.cat([sin_r, sin_r], dim=-1).view(1, rope.shape[0], 1, 2 * half).contiguous()


def rms_norm(
    x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """RMSNorm over the last dim, unscaled if ``weight`` is None; a weight of several modalities [E * dim] applies to
    the modality-sorted rows of ``x`` by ``sizes``."""
    if _npu_fused_enabled(x) and x.shape[0] > 0:
        import torch_npu

        dim = x.shape[-1]
        # Compute in FP32 when FP32 output is requested (e.g. q_norm/k_norm/PostAdapter/mHC);
        # otherwise npu_rms_norm on BF16 computes variance in FP32 internally (~6.6x faster).
        use_fp32 = out_dtype == torch.float32 or x.dtype == torch.float32
        inp = x.float() if use_fp32 else x
        g_dtype = inp.dtype
        if weight is None:
            out = torch_npu.npu_rms_norm(inp, _ones_gamma(dim, inp.device, g_dtype), epsilon=eps)[0]
            return out if out.dtype == out_dtype else out.to(out_dtype)
        w = weight.view(-1, dim)
        if w.shape[0] == 1:
            g = w[0] if w.dtype == g_dtype else w[0].to(g_dtype)
            out = torch_npu.npu_rms_norm(inp, g, epsilon=eps)[0]
            return out if out.dtype == out_dtype else out.to(out_dtype)
        # Per-modality contiguous slices (zero repeat_interleave overhead)
        w_cast = w if w.dtype == g_dtype else w.to(g_dtype)
        out = inp.new_empty(inp.shape)
        for i, (rows, out_rows) in enumerate(zip(inp.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                out_rows.copy_(torch_npu.npu_rms_norm(rows, w_cast[i], epsilon=eps)[0])
        return out if out.dtype == out_dtype else out.to(out_dtype)

    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return t.to(out_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.num_modality, self.out_dtype, self.eps = num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """A bias-free linear with one weight per modality ([E * out, in]) over modality-sorted rows."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features, self.out_features, self.num_modality = in_features, out_features, num_modality
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                torch.mm(rows, weight[i].t(), out=out_rows)
        return out


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU, in fp32."""
    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


def swiglu7(x: torch.Tensor, *, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """:func:`swiglu7_pair` of [gate | linear] features."""
    if _npu_fused_enabled(x) and x.shape[0] > 0:
        import torch_npu

        # CANN 9.1 fused clipped SwiGLU: cos=1.000000 vs fp32 reference, ~15x faster on 910B3.
        y = torch_npu.npu_clipped_swiglu(x, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=False)
        return y if (out_dtype is None or y.dtype == out_dtype) else y.to(out_dtype)
    y = swiglu7_pair(*x.chunk(2, dim=-1))
    return y if out_dtype is None else y.to(out_dtype)


def apply_rope(
    x: torch.Tensor,
    rope: torch.Tensor,
    *,
    cos_4d: Optional[torch.Tensor] = None,
    sin_4d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rotate the first ``rope.shape[-1]`` features of ``x`` [rows, heads, head_dim] by each row's [sin | cos]."""
    half = rope.shape[-1] // 2
    rot_dim = 2 * half
    if _npu_fused_enabled(x) and x.ndim == 3 and x.shape[0] > 0:
        import torch_npu

        if cos_4d is None or sin_4d is None:
            sin_r = rope.float()[:, :half]
            cos_r = rope.float()[:, half:]
            cos_4d = torch.cat([cos_r, cos_r], dim=-1).view(1, rope.shape[0], 1, rot_dim).contiguous()
            sin_4d = torch.cat([sin_r, sin_r], dim=-1).view(1, rope.shape[0], 1, rot_dim).contiguous()
        if x.shape[-1] == rot_dim:
            return torch_npu.npu_rotary_mul(x.unsqueeze(0), cos_4d, sin_4d)[0].bfloat16()
        rotated = torch_npu.npu_rotary_mul(x[..., :rot_dim].contiguous().unsqueeze(0), cos_4d, sin_4d)[0]
        return torch.cat([rotated, x[..., rot_dim:]], dim=-1).bfloat16()
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q, self.num_heads_kv, self.head_dim = config.num_heads_q, config.num_heads_kv, D
        self.q_size, self.kv_size = self.num_heads_q * D, self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        x = self.pre_norm(x, ctx.sizes)
        g = self.linear_g(x.float(), ctx.sizes)
        q, k, v = self.linear_qkv(x, ctx.sizes).split([self.q_size, self.kv_size, self.kv_size], dim=1)
        if _async_overlap_enabled(x):
            # 1. Fire V All-to-All immediately (needs no norm/RoPE) -> hidden behind K & Q norm+RoPE!
            finish_v = parallel.seq_to_head_async(v.reshape(rows, G, D)[ctx.inv_perm])
            # 2. Compute K (8x smaller than Q) & fire K All-to-All -> hidden behind Q norm+RoPE!
            k = apply_rope(
                self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm],
                rope,
                cos_4d=ctx.rope_cos_4d,
                sin_4d=ctx.rope_sin_4d,
            )
            finish_k = parallel.seq_to_head_async(k)
            # 3. Compute Q norm+RoPE (overlaps V and K HCCS transfers!) then fire Q All-to-All!
            q = apply_rope(
                self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm],
                rope,
                cos_4d=ctx.rope_cos_4d,
                sin_4d=ctx.rope_sin_4d,
            )
            finish_q = parallel.seq_to_head_async(q)
            # 4. While Q All-to-All flies over HCCS, compute sigmoid(g) and pre-quantize K / pack V for VcLaser!
            gate = torch.sigmoid(g).view(rows, H)
            k = finish_k()
            v = finish_v()
            sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
            from . import vclaser_attn

            out_seq = None
            if vclaser_attn.is_enabled_for_current_step():
                scale = D**-0.5
                kv_prep = vclaser_attn.prep_kv_for_vclaser(
                    k[: ctx.valid], v[: ctx.valid], h_q=H // parallel.world_size()
                )
                q = finish_q()
                if kv_prep is not None:
                    out_seq = vclaser_attn.vclaser_attention_pipelined_head_to_seq(
                        q, k, v, sinks, ctx.valid, scale=scale, kv_prep=kv_prep
                    )
            else:
                q = finish_q()
            if out_seq is None:
                out_seq = parallel.head_to_seq(attention_with_sinks(q, k, v, sinks, ctx.valid))
            from . import fused_ops

            if fused_ops.is_enabled(out_seq) and out_seq.dtype == torch.bfloat16 and D == 128:
                out = fused_ops.attn_gate_unperm(out_seq, ctx.perm, gate.float())
            else:
                out = (out_seq[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
            return self.linear_proj(out, ctx.sizes)

        # Norms run in the modality order, RoPE and attention in the sequence order.
        q = apply_rope(
            self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm],
            rope,
            cos_4d=ctx.rope_cos_4d,
            sin_4d=ctx.rope_sin_4d,
        )
        k = apply_rope(
            self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm],
            rope,
            cos_4d=ctx.rope_cos_4d,
            sin_4d=ctx.rope_sin_4d,
        )
        v = v.reshape(rows, G, D)[ctx.inv_perm]

        q, k, v = parallel.seq_to_head(q), parallel.seq_to_head(k), parallel.seq_to_head(v)
        sinks = self.sinks.chunk(parallel.world_size(), dim=-1)[parallel.rank()]
        out = parallel.head_to_seq(attention_with_sinks(q, k, v, sinks, ctx.valid))

        gate = torch.sigmoid(g).view(rows, H)
        out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        return self.linear_proj(out, ctx.sizes)


# ---------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        gate_up = self.gate_up_proj(x, ctx.sizes)
        if hasattr(self.down_proj, "forward_after_swiglu7"):
            return self.down_proj.forward_after_swiglu7(gate_up, ctx.sizes)
        return self.down_proj(swiglu7(gate_up).to(x.dtype), ctx.sizes)


class MultiHeadMoE(nn.Module):
    """Routed experts: the input [rows, hidden] is split into ``num_heads`` heads of ``d_head`` features; each head
    picks ``top_k`` of its own ``num_experts`` experts by a sigmoid router (an expert bias steers the choice, not the
    weights) and sums their SwiGLU outputs.

    Expert parallel: the heads, padded with zero heads to a multiple of the world size, are split over the ranks; the
    router holds every head, the expert weights only this rank's heads."""

    def __init__(self, hidden: int, config: MoEConfig) -> None:
        super().__init__()
        ws, r = parallel.world_size(), parallel.rank()
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.num_heads, self.num_experts, self.top_k = config.num_heads, config.num_experts, config.top_k
        self.route_scale = config.route_scale
        self.d_head, self.d_expert = hidden // config.num_heads, config.expert_intermediate_size
        self.padded_heads = math.ceil(self.num_heads / ws) * ws
        self.local_heads = self.padded_heads // ws
        self.head_start = r * self.local_heads

        E, lE, d, f = self.num_experts, self.local_heads * self.num_experts, self.d_head, self.d_expert
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.padded_heads * E, d, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.padded_heads * E, dtype=torch.float32))
        # Per expert: gate rows, then up rows.
        self.W_gate_up = nn.Parameter(torch.empty(lE, 2 * f, d, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(lE, d, f, dtype=torch.bfloat16))

    def _expert_weights(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(gate [d, f], up [d, f], down [f, d]) of local expert ``i``."""
        f = self.d_expert
        return self.W_gate_up[i, :f].t(), self.W_gate_up[i, f:].t(), self.W_down[i].t()

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x [S, lH, d] -> per local head the top-k (probs, expert ids), each [lH, S, top_k]."""
        lH, E = self.local_heads, self.num_experts
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, self.d_head).float()
        if _npu_fused_enabled(x):
            # Direct FP32 bmm avoids einsum layout overhead.
            scores = torch.sigmoid(torch.bmm(x.transpose(0, 1).contiguous().float(), gate.transpose(1, 2).contiguous()))
        else:
            scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), gate))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Weighted sum of every token's routed experts. One GEMM per expert: the place to plug in a grouped GEMM."""
        S, lH, d = x.shape
        out = torch.zeros(S, lH, d, dtype=torch.float32, device=x.device)
        for h in range(lH):
            if self.head_start + h >= self.num_heads:
                continue
            flat = ids[h].flatten()
            order = torch.argsort(flat, stable=True)
            tokens = order // self.top_k
            weights = probs[h].flatten()[order]
            inputs = x[:, h].index_select(0, tokens)
            outputs = torch.empty_like(inputs)
            start = 0
            for e, n in enumerate(torch.bincount(flat, minlength=self.num_experts).tolist()):
                if n:
                    w_gate, w_up, w_down = self._expert_weights(h * self.num_experts + e)
                    rows = inputs[start : start + n]
                    hidden = swiglu7_pair(rows @ w_gate, rows @ w_up).to(x.dtype)
                    outputs[start : start + n] = hidden @ w_down
                    start += n
            out[:, h].index_add_(0, tokens, outputs.float() * weights[:, None])
        return out.to(x.dtype)

    def _grouped_experts(self, x: torch.Tensor, gmm, chunk_rows=4096) -> torch.Tensor:
        """Local BF16 groups on 910B. Keep routing, SwiGLU7 and mixture accumulation high-precision."""
        use_fused = _npu_fused_enabled(x)
        use_custom_fused = False
        if use_fused:
            import torch_npu
            from . import fused_ops

            use_custom_fused = fused_ops.is_enabled(x) and x.dtype == torch.bfloat16
            base_chunk = int(os.environ.get("MAGI2_MOE_CHUNK_ROWS", "32768"))
            # Avoid tiny tail chunks (e.g. 135,039 = 4*32768 + 3,967 -> 4 even chunks of 33,760 saves 20% MoE launches!).
            if len(x) > base_chunk:
                rem = len(x) % base_chunk
                if 0 < rem <= base_chunk // 3:
                    n_chunks = len(x) // base_chunk
                    chunk_rows = (len(x) + n_chunks - 1) // n_chunks
                else:
                    chunk_rows = base_chunk
            else:
                chunk_rows = base_chunk
        output = torch.zeros_like(x)
        for start in range(0, len(x), chunk_rows):
            chunk = x[start : start + chunk_rows]
            probs, ids = self._route(chunk)
            for h in range(min(self.local_heads, self.num_heads - self.head_start)):
                bank = slice(h * self.num_experts, (h + 1) * self.num_experts)
                if use_fused:
                    ids_i32 = ids[h].to(torch.int32)
                    rows, sorted_indices = torch_npu.npu_moe_token_permute(chunk[:, h].contiguous(), ids_i32)
                    ends = torch.histc(
                        ids_i32.flatten().float(), bins=self.num_experts, min=0, max=self.num_experts - 1
                    ).cumsum(0).long()
                    opts = dict(group_list=ends, split_item=2, group_type=0, group_list_type=0)
                    if self.W_gate_up.dtype == torch.int8:
                        rows_q, rows_s = torch_npu.npu_dynamic_quant(rows)
                        del rows
                        gate_up = gmm(
                            x=[rows_q],
                            weight=[self.W_gate_up[bank]],
                            scale=[self.W_gate_up_scale[bank]],
                            per_token_scale=[rows_s],
                            output_dtype=x.dtype,
                            **opts,
                        )[0]
                        del rows_q, rows_s
                        if use_custom_fused and (gate_up.shape[1] // 2) >= 8192:
                            hid_q, hid_s = fused_ops.clipped_swiglu_quant(gate_up)
                            del gate_up
                        else:
                            hidden = torch_npu.npu_clipped_swiglu(
                                gate_up, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=False
                            )
                            del gate_up
                            hid_q, hid_s = torch_npu.npu_dynamic_quant(hidden)
                            del hidden
                        values = gmm(
                            x=[hid_q],
                            weight=[self.W_down[bank]],
                            scale=[self.W_down_scale[bank]],
                            per_token_scale=[hid_s],
                            output_dtype=x.dtype,
                            **opts,
                        )[0]
                        del hid_q, hid_s
                    else:
                        gate_up = gmm(x=[rows], weight=[self.W_gate_up[bank].transpose(1, 2)], **opts)[0]
                        del rows
                        hidden = torch_npu.npu_clipped_swiglu(
                            gate_up, dim=-1, alpha=1.702, limit=7.0, bias=1.0, interleaved=False
                        )
                        del gate_up
                        values = gmm(x=[hidden], weight=[self.W_down[bank].transpose(1, 2)], **opts)[0]
                        del hidden
                    # FP32 probs give bit-exact (0.000000 max_diff) reduction on 910B3!
                    output[start : start + len(chunk), h] = torch_npu.npu_moe_token_unpermute(
                        values, sorted_indices, probs=probs[h]
                    )
                    del values
                else:
                    flat = ids[h].flatten()
                    # Expert ids are in [0, 255] (exact in FP32); casting avoids int64 ArgSort AICPU fallback on 910B.
                    order = torch.argsort(flat.float()) if flat.device.type == "npu" else torch.argsort(flat)
                    rows = chunk[:, h].index_select(0, order // self.top_k)
                    ends = torch.bincount(flat, minlength=self.num_experts).cumsum(0).long()
                    opts = dict(group_list=ends, split_item=2, group_type=0, group_list_type=0)
                    gate_up = gmm(x=[rows], weight=[self.W_gate_up[bank].transpose(1, 2)], **opts)[0]
                    hidden = swiglu7(gate_up).to(x.dtype)
                    del gate_up
                    values = gmm(x=[hidden], weight=[self.W_down[bank].transpose(1, 2)], **opts)[0]
                    # O(N) inverse permutation avoids a second int64 AICPU ArgSort on NPU.
                    inv_order = torch.empty_like(order)
                    inv_order[order] = torch.arange(order.numel(), device=order.device, dtype=order.dtype)
                    values = values.index_select(0, inv_order).view(len(chunk), self.top_k, -1)
                    output[start : start + len(chunk), h] = (values.float() * probs[h, :, :, None]).sum(1).to(x.dtype)
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat([heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1)
        heads = parallel.seq_to_head(heads)
        if heads.device.type == "npu" and getattr(self, "use_grouped_experts", False):
            import torch_npu

            out = self._grouped_experts(heads, torch_npu.npu_grouped_matmul)
        else:
            out = self._experts(heads, *self._route(heads))
        out = parallel.head_to_seq(out)
        return out[:, : self.num_heads].reshape(s, -1)


class MoELayer(nn.Module):
    """Routed experts (between ``split_linear`` and ``merge_linear``) plus a shared expert and a per-modality shared
    expert."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe)
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        x = self.pre_norm(x, ctx.sizes)
        if _async_overlap_enabled(x):
            sp = self.split_linear(x)
            s = sp.shape[0]
            mm = self.moe_mlp
            heads = sp.view(s, mm.num_heads, mm.d_head)
            if mm.padded_heads > mm.num_heads:
                heads = torch.cat([heads, heads.new_zeros(s, mm.padded_heads - mm.num_heads, mm.d_head)], dim=1)
            finish_in = parallel.seq_to_head_async(heads)
            # Overlap shared MLP compute with MoE input All-to-All over HCCS SDMA!
            sh_gu = self.shared_gate_up_proj(x)
            if hasattr(self.shared_down_proj, "forward_after_swiglu7"):
                shared = self.shared_down_proj.forward_after_swiglu7(sh_gu)
            else:
                shared = self.shared_down_proj(swiglu7(sh_gu).to(x.dtype))
            del sh_gu
            heads_in = finish_in()
            del sp, heads
            if heads_in.device.type == "npu" and getattr(mm, "use_grouped_experts", False):
                import torch_npu

                moe_out = mm._grouped_experts(heads_in, torch_npu.npu_grouped_matmul)
            else:
                moe_out = mm._experts(heads_in, *mm._route(heads_in))
            del heads_in
            finish_out = parallel.head_to_seq_async(moe_out)
            # Overlap modality-specific MLP compute with MoE output All-to-All over HCCS SDMA!
            sp_gu = self.modality_gate_up_proj(x, ctx.sizes)
            if hasattr(self.modality_down_proj, "forward_after_swiglu7"):
                specific = self.modality_down_proj.forward_after_swiglu7(sp_gu, ctx.sizes)
            else:
                specific = self.modality_down_proj(swiglu7(sp_gu).to(x.dtype), ctx.sizes)
            del sp_gu
            routed_raw = finish_out()[:, : mm.num_heads].reshape(s, -1)
            del moe_out
            routed = self.merge_linear(routed_raw)
            return routed + (shared + specific)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x)).to(x.dtype))
        specific = swiglu7(self.modality_gate_up_proj(x, ctx.sizes)).to(x.dtype)
        return routed + (shared + self.modality_down_proj(specific, ctx.sizes))


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------


class HyperConnection(nn.Module):
    """mHC around one branch: the ``n`` residual streams are mixed into the branch input (pre), and the branch output
    is spread back over them while the streams mix (post, res). One fp32 linear of the RMS-normalized streams gives
    the pre [n], post [n] and res [n * n] logits; res becomes a doubly stochastic mixing matrix by Sinkhorn."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Streams s [T, n, c] -> (h_post [T, n], h_res [T, n, n], branch input [T, c]), all in s's dtype."""
        T, n = s.shape[0], self.n
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(T, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        if _npu_fused_enabled(s) and s.shape[0] > 0:
            # Avoid allocating [T, 4, 6144] FP32 tensor (1.4 GiB) + slow einsum on 910B3.
            pre_w = torch.sigmoid(pre).to(s.dtype).unsqueeze(-1)
            mixed = (s * pre_w).sum(dim=1)
            return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    def pre_fused(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fused Ascend C mHC pre: exact rms_norm(s) @ W^T = rstd(s) * (s @ W^T) + Sinkhorn-20 + 4-stream mix."""
        from . import fused_ops

        s_flat = s.flatten(1)
        if os.environ.get("MAGI2_MHC_FAST_RSTD", "1") != "0" and s_flat.dtype == torch.bfloat16 and s_flat.shape[1] % 64 == 0:
            # Exact algebraic identity: rms_norm(s, weight=None) @ W^T == rstd(s) * (s @ W^T).
            # Use two-term compensated BF16 split W = W_hi + W_lo (~15-bit mantissa -> near-FP32 accuracy!)
            # packed into a single [2*24, 24576] BF16 matmul (same bandwidth-bound latency as [24, 24576]!).
            rstd = fused_ops.row_rstd_bf16(s_flat, eps=1e-6)
            w_fp32 = self.proj.weight
            w_hi = w_fp32.to(s_flat.dtype)
            w_lo = (w_fp32 - w_hi.float()).to(s_flat.dtype)
            if self.proj.num_modality == 1:
                w_pair = torch.cat([w_hi, w_lo], dim=0)
                h_pair = F.linear(s_flat, w_pair)
                h_hi, h_lo = h_pair.chunk(2, dim=-1)
                h_raw = h_hi.float() + h_lo.float()
                del w_pair, h_pair, h_hi, h_lo
            else:
                m_cnt, out_f, in_f = self.proj.num_modality, self.proj.out_features, self.proj.in_features
                w_hi_m = w_hi.view(m_cnt, out_f, in_f)
                w_lo_m = w_lo.view(m_cnt, out_f, in_f)
                h_raw = s_flat.new_empty((s_flat.shape[0], out_f), dtype=torch.float32)
                for i, (rows, out_rows) in enumerate(zip(s_flat.split(ctx.sizes), h_raw.split(ctx.sizes))):
                    if rows.shape[0]:
                        hp = torch.mm(rows, torch.cat([w_hi_m[i], w_lo_m[i]], dim=0).t())
                        hh, hl = hp.chunk(2, dim=-1)
                        out_rows.copy_(hh.float() + hl.float())
            h = h_raw * rstd[:, None] + self.bias
            del rstd, h_raw, w_hi, w_lo
        else:
            x = rms_norm(s_flat, None, [], 1e-6, torch.float32)
            h = self.proj(x, ctx.sizes) + self.bias
            del x
        return fused_ops.mhc_sinkhorn_pre_mix(s, h, sinkhorn_iters=self.SINKHORN_ITERS)

    @staticmethod
    def post(
        s: torch.Tensor,
        out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
        *,
        res_transposed: bool = False,
    ) -> torch.Tensor:
        if _npu_fused_enabled(s) and s.shape[0] > 0 and s.shape[-1] >= 64:
            import torch_npu

            # npu_mhc_post computes s @ h_res_T + h_post * out (8.18x faster on 910B3, 1-ULP parity).
            h_res_t = h_res if (res_transposed and h_res.dtype == torch.float32) else h_res.transpose(-1, -2).contiguous().float()
            h_post_f = h_post if h_post.dtype == torch.float32 else h_post.float()
            return torch_npu.npu_mhc_post(s, h_res_t, out, h_post_f)
        h_res_f = h_res.transpose(-1, -2).float() if res_transposed else h_res.float()
        spread = torch.einsum("tn,tc->tnc", h_post.float(), out.float())
        return (torch.einsum("tij,tjc->tic", h_res_f, s.float()) + spread).to(s.dtype)


class TransformerLayer(nn.Module):
    """Attention and MLP, each wrapped by a :class:`HyperConnection`."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.n = n
        self.attention = Attention(config, num_modality)
        if layer_idx in config.moe_config.moe_layers:
            self.mlp = MoELayer(config)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        from . import fused_ops

        s = x.view(x.shape[0], self.n, -1)
        if fused_ops.is_enabled(s) and self.n == 4 and s.dtype == torch.bfloat16 and s.shape[-1] % 64 == 0:
            h_post, h_res_t, inp = self.mhc_attn.pre_fused(s, ctx)
            s = HyperConnection.post(s, self.attention(inp, rope, ctx), h_post, h_res_t, res_transposed=True)
            h_post, h_res_t, inp = self.mhc_mlp.pre_fused(s, ctx)
            s = HyperConnection.post(s, self.mlp(inp, ctx), h_post, h_res_t, res_transposed=True)
            return s.reshape(x.shape[0], -1)
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx)
        s = HyperConnection.post(s, self.attention(inp, rope, ctx), h_post, h_res)
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
        s = HyperConnection.post(s, self.mlp(inp, ctx), h_post, h_res)
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64).to(torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    """[sin | cos] RoPE features of every row's coordinates.

    3-axis coords [L, 9]: (t, h, w, T, H, W, ref_T, ref_H, ref_W); 4-axis (multimodal) coords [L, 10] put a text-order
    position first. h and w are centred on the grid and every axis is rescaled from the grid size (T, H, W) to the
    reference size; the text position is used raw."""

    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim, self.multimodal = head_dim, multimodal
        self.register_buffer("bands", _freq_bands(head_dim // 8), persistent=False)

    def reset_buffers(self) -> None:
        self.bands = _freq_bands(self.head_dim // 8).to(self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw, sizes, refs = coords[:, first : first + 3], coords[:, first + 3 : first + 6], coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    """Embeds every row by its modality into the ``num_stream * hidden`` wide residual (fp32 projections)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(self, x: torch.Tensor, text: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        """x [L, C] latent rows, text [n, text_in_channels] the features of the n TEXT rows in row order."""
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        out[modality == TEXT] = self.text_embedder(text.float()).to(out.dtype)
        for m, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == m).nonzero().flatten()
            out[rows] = linear(x[rows, : linear.in_features].float()).to(out.dtype)
        return out


class PostAdapter(nn.Module):
    """RMS-normalized video and audio rows through their final linears; other rows output zeros."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for m, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == m).nonzero().flatten()
            y = F.linear(rms_norm(x[rows], None, [], 1e-6, torch.float32), linear.weight.float())
            out[rows, : linear.out_features] = y
        return out


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config, i) for i in range(config.num_layers)])


class Magi2Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_heads_kv % parallel.world_size():
            raise ValueError(
                f"attention splits its {config.num_heads_kv} key / value heads over the ranks: run on a number of "
                f"GPUs that divides {config.num_heads_kv}, not {parallel.world_size()}"
            )
        self.config = config
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config)
        self.prefetch = None

    def close(self):
        if self.prefetch is not None:
            self.prefetch.close()
            self.prefetch = None

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """One denoising forward on the whole sequence (the same on every rank): x [L, 64] fp32 video / audio latent
        rows (zeros elsewhere), text [n, text_in_channels] the features of the n TEXT rows in row order (zeros for
        padding), coords [L, 9 or 10], modality [L], time_features [L, time_channel_dim] written over the first
        channels of the embedding; the first ``valid`` rows are tokens, the rest padding. Returns [L, 64] fp32 (video
        rows use the first ``video_in_channels``)."""
        start, end = parallel.row_range(x.shape[0])
        is_text = modality == TEXT
        text = text[int(is_text[:start].sum()) : int(is_text[:end].sum())]
        x, coords, modality, time_features = (t[start:end] for t in (x, coords, modality, time_features))
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality)
        hidden[:, : time_features.shape[-1]] = time_features.to(hidden.dtype)

        ctx = ForwardContext(modality, valid, rope=rope)
        hidden = hidden[ctx.perm]
        stream = self.prefetch
        if stream is not None:
            stream.begin_step()
        is_npu = hidden.device.type == "npu"
        queue_lag = int(os.environ.get("MAGI2_NPU_QUEUE_LAG", "2")) if is_npu else 0
        lag_events = [None] * queue_lag if queue_lag > 0 else []
        try:
            for li, layer in enumerate(self.block.layers):
                if queue_lag > 0:
                    prev_ev = lag_events[li % queue_lag]
                    if prev_ev is not None:
                        prev_ev.synchronize()
                hidden = layer(hidden, rope, ctx)
                if queue_lag > 0:
                    ev = torch.npu.Event()
                    ev.record()
                    lag_events[li % queue_lag] = ev
        finally:
            if stream is not None:
                stream.end_step()
        hidden = hidden[ctx.inv_perm]
        return parallel.gather_rows(self.post_adapter(hidden, modality))

    def reset_buffers(self) -> None:
        """Recompute the non-persistent buffers (after building on the meta device)."""
        self.pre_adapter.rope.reset_buffers()
