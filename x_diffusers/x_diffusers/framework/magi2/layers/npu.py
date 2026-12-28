# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""Ascend NPU CANN operator overrides + 950 DT P1/P2 fast-path hooks for MAGI-2."""

from __future__ import annotations

import logging

import torch
import torch_npu

from ..common_layers import ModalityDispatcher
from ..parallel import ASCEND_GROUPED_MATMUL_MAX_EXPERTS, Magi2ParallelGroup
from .native import (
    Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
    MultiModalityRMSNorm as NativeMultiModalityRMSNorm,
    apply_rotary_emb as native_apply_rotary_emb,
    native_mhc_mix,
    native_mhc_post_residual,
    swiglu7_native,
    swiglu7_pair_native,
    swiglu7_split_native,
    varlen_attention_with_sink as native_varlen_attention_with_sink,
)

logger = logging.getLogger("xgen.magi2.npu")


# ---------------------------------------------------------------------------
# SwiGLU7 dispatch (P1 64-AIV Triton-Ascend on 950 DT with native fallback)
# ---------------------------------------------------------------------------

def swiglu7(
    x: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
    out_dtype: torch.dtype | None = None,
    *,
    use_triton_950: bool = False,
) -> torch.Tensor:
    if use_triton_950 and x.device.type == "npu":
        from .npu_950_triton import try_swiglu7_interleaved_950

        res = try_swiglu7_interleaved_950(x, alpha=alpha, limit=limit, out_dtype=out_dtype)
        if res is not None:
            return res
    return swiglu7_native(x, alpha=alpha, limit=limit, out_dtype=out_dtype)


def swiglu7_split(
    gate_up: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
    *,
    use_triton_950: bool = False,
) -> torch.Tensor:
    if use_triton_950 and gate_up.device.type == "npu":
        from .npu_950_triton import try_swiglu7_split_950

        res = try_swiglu7_split_950(gate_up, alpha=alpha, limit=limit)
        if res is not None:
            return res
    return swiglu7_split_native(gate_up, alpha=alpha, limit=limit)


def swiglu7_pair(
    gate: torch.Tensor,
    up: torch.Tensor,
    alpha: float = 1.702,
    limit: float = 7.0,
    *,
    use_triton_950: bool = False,
) -> torch.Tensor:
    if use_triton_950 and gate.device.type == "npu":
        from .npu_950_triton import try_swiglu7_pair_950

        res = try_swiglu7_pair_950(gate, up, alpha=alpha, limit=limit)
        if res is not None:
            return res
    return swiglu7_pair_native(gate, up, alpha=alpha, limit=limit)


# ---------------------------------------------------------------------------
# mHC dispatch hooks
# ---------------------------------------------------------------------------

def npu_mhc_post_residual(*args, **kwargs):
    return native_mhc_post_residual(*args, **kwargs)


def npu_mhc_mix(*args, **kwargs):
    return native_mhc_mix(*args, **kwargs)


# ---------------------------------------------------------------------------
# MultiModalityRMSNorm (CANN npu_rms_norm + cached weight + 1.0)
# ---------------------------------------------------------------------------

class MultiModalityRMSNorm(NativeMultiModalityRMSNorm):
    """CANN ``npu_rms_norm`` with cached ``weight + 1.0`` (zero extra checkpoint state)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cached_gamma: torch.Tensor | None = None
        self._cached_gamma_key: tuple | None = None

    def _get_gamma(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        w = self.weight
        ver = None if w.is_inference() else w._version
        key = (w.data_ptr(), ver, dtype, device)
        if self._cached_gamma is None or self._cached_gamma_key != key:
            with torch.no_grad():
                self._cached_gamma = (w.view(self.num_modality, self.dim) + 1.0).to(
                    device=device, dtype=dtype
                ).contiguous()
            self._cached_gamma_key = key
        return self._cached_gamma

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        if tensor.device.type != "npu" or self.num_patterns != 1 or tensor.shape[-1] != self.dim:
            return super().forward(tensor, modality_dispatcher)

        original_dtype = tensor.dtype
        compute = tensor.float()
        weights = self._get_gamma(compute.dtype, compute.device)
        if self.num_modality == 1:
            result = torch_npu.npu_rms_norm(compute, gamma=weights[0], epsilon=self.eps)[0]
        else:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for multimodal RMSNorm")
            inputs = modality_dispatcher.dispatch(compute)
            outputs = [
                part if part.shape[0] == 0 else torch_npu.npu_rms_norm(part, gamma=weights[index], epsilon=self.eps)[0]
                for index, part in enumerate(inputs)
            ]
            result = modality_dispatcher.undispatch(*outputs)
        return result.to(self.out_dtype or original_dtype)


# ---------------------------------------------------------------------------
# Partial RoPE (CANN npu_rotary_mul) & 950 DT Fused QKV Hook
# ---------------------------------------------------------------------------

def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    interleaved: bool = False,
) -> torch.Tensor:
    shared_angles = cos.ndim in (2, 3) and sin.ndim == cos.ndim
    if shared_angles and cos.ndim == 3:
        shared_angles = cos.shape[0] == sin.shape[0] == 1
    if x.device.type != "npu" or x.ndim != 4 or interleaved or not shared_angles:
        return native_apply_rotary_emb(x, cos, sin, interleaved=interleaved)

    rotary_dim = cos.shape[-1] * 2
    if rotary_dim > x.shape[-1]:
        raise ValueError(f"RoPE dimension {rotary_dim} exceeds head dimension {x.shape[-1]}")

    cos_4d = cos.unsqueeze(0).unsqueeze(2) if cos.ndim == 2 else cos.unsqueeze(2)
    sin_4d = sin.unsqueeze(0).unsqueeze(2) if sin.ndim == 2 else sin.unsqueeze(2)
    cos_full = torch.cat((cos_4d, cos_4d), dim=-1).to(x.dtype)
    sin_full = torch.cat((sin_4d, sin_4d), dim=-1).to(x.dtype)
    rotated = torch_npu.npu_rotary_mul(x[..., :rotary_dim].contiguous(), cos_full, sin_full)
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


def try_fused_qkv_950(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    dispatcher: ModalityDispatcher,
    q_norm: MultiModalityRMSNorm,
    k_norm: MultiModalityRMSNorm,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    from .npu_950_triton import try_fused_qkv_norm_rope_950

    return try_fused_qkv_norm_rope_950(qkv, rope, dispatcher, q_norm, k_norm, dtype)


# ---------------------------------------------------------------------------
# Packed Varlen Attention with Sink (CANN npu_fused_infer_attention_score_v2 + P2 BSA)
# ---------------------------------------------------------------------------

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
    attn_mode: str = "fia",
    video_token_counts: tuple[int, ...] | None = None,
    step_index: int = -1,
    bsa_sparsity: float = 0.50,
    bsa_local_radius: int = 1,
    bsa_skip_steps: int = 4,
    bsa_min_seqlen: int = 4096,
) -> torch.Tensor:
    if q.device.type != "npu" or softcap > 0:
        return native_varlen_attention_with_sink(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softcap=softcap,
            sink=sink,
        )

    if attn_mode == "bsa":
        from .npu_950_opt import try_npu950_bsa_varlen_attention_with_sink

        bsa_out = try_npu950_bsa_varlen_attention_with_sink(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            sink=sink,
            video_token_counts=video_token_counts,
            step_index=step_index,
            sparsity=bsa_sparsity,
            local_radius=bsa_local_radius,
            skip_steps=bsa_skip_steps,
            min_seqlen=bsa_min_seqlen,
        )
        if bsa_out is not None:
            return bsa_out

    del max_seqlen_q, max_seqlen_k
    actual_q = cu_seqlens_q.tolist()[1:] if isinstance(cu_seqlens_q, torch.Tensor) else list(cu_seqlens_q)[1:]
    actual_kv = cu_seqlens_k.tolist()[1:] if isinstance(cu_seqlens_k, torch.Tensor) else list(cu_seqlens_k)[1:]
    learnable_sink = None
    if sink is not None and sink.numel() > 0:
        if sink.ndim != 2 or sink.shape[-1] != q.shape[1]:
            raise ValueError(
                f"attention sink must be [num_sink,query_heads], got {tuple(sink.shape)} for {q.shape[1]} heads"
            )
        learnable_sink = torch.logsumexp(sink.float(), dim=0).to(device=q.device, dtype=torch.bfloat16).contiguous()

    output, _ = torch_npu.npu_fused_infer_attention_score_v2(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        actual_seq_qlen=actual_q,
        actual_seq_kvlen=actual_kv,
        learnable_sink=learnable_sink,
        num_query_heads=q.shape[1],
        num_key_value_heads=k.shape[1],
        softmax_scale=q.shape[-1] ** -0.5,
        input_layout="TND",
        sparse_mode=0,
        return_softmax_lse=False,
    )
    return output


# ---------------------------------------------------------------------------
# Ascend GroupedMatmul Multi-Head MoE (with P1 W13 owned bank + cached offsets + P2 quant hook)
# ---------------------------------------------------------------------------

class Magi2MultiHeadMoE(NativeMagi2MultiHeadMoE):
    """Ascend NPU MH-MoE with zero-overhead split-halves W13 bank & 950 DT fast paths."""

    def __init__(
        self,
        config: Magi2MultiHeadMoEConfig,
        *,
        ep_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__(config, ep_group=ep_group)
        self._owned_w13: torch.Tensor | None = None
        self._cached_head_offsets: torch.Tensor | None = None
        # Optional P2 quantized expert bank installed by npu_950_opt.quantize_magi2_transformer_950
        self._quant_moe_backend = None

    def prepare_weights_post_load(self) -> None:
        """Pack W_gate + W_up into one contiguous split-halves W13 bank [E, D, 2*I].

        Rebinds W_gate.data and W_up.data as views into W13 so zero extra HBM is held.
        Split-halves layout lets Ascend 950 AIV load gate and up contiguously (no stride-2).
        """
        if not self.config.fuse_w13:
            return
        if self.W_gate.device.type != "npu" or self.W_gate.dtype != torch.bfloat16:
            return
        if self._owned_w13 is not None and self._owned_w13.device == self.W_gate.device:
            return
        with torch.no_grad():
            w13 = torch.empty(
                (self.local_flatten_num_experts, self.d_head, 2 * self.d_expert),
                dtype=self.W_gate.dtype,
                device=self.W_gate.device,
            )
            w13[:, :, : self.d_expert].copy_(self.W_gate)
            w13[:, :, self.d_expert :].copy_(self.W_up)
            self.W_gate.data = w13[:, :, : self.d_expert]
            self.W_up.data = w13[:, :, self.d_expert :]
            self._owned_w13 = w13

    def _get_head_offsets(self, heads: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        buf = self._cached_head_offsets
        if buf is None or buf.device != device or buf.dtype != dtype or buf.shape[1] != heads:
            buf = torch.arange(heads, device=device, dtype=dtype).view(1, heads, 1).mul(self.num_experts)
            self._cached_head_offsets = buf
        return buf

    def _compute_topk(
        self,
        logits: torch.Tensor,
        bias: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.fused_router and logits.device.type == "npu":
            from .npu_950_triton import try_moe_router_topk_950

            res = try_moe_router_topk_950(
                logits,
                self.top_k,
                score_func=self.config.score_func,
                expert_bias=bias,
                route_norm=self.config.route_norm,
            )
            if res is not None:
                return res
        return super()._compute_topk(logits, bias)

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        if x_heads.device.type != "npu":
            return super()._local_forward(x_heads)

        sequence, heads, head_dim = x_heads.shape
        num_flat_experts = heads * self.num_experts
        if num_flat_experts > ASCEND_GROUPED_MATMUL_MAX_EXPERTS:
            raise ValueError(
                f"Ascend grouped MatMul supports at most {ASCEND_GROUPED_MATMUL_MAX_EXPERTS} local expert groups; "
                f"got {heads} heads x {self.num_experts} experts. Use SP/TP head sharding."
            )

        probabilities, indices = self._route(x_heads)
        top_k = indices.shape[-1]
        flat_x = x_heads.reshape(sequence * heads, head_dim).contiguous()
        head_offsets = self._get_head_offsets(heads, x_heads.device, indices.dtype)
        flat_ids = (indices.permute(1, 0, 2).contiguous() + head_offsets).reshape(sequence * heads, top_k)
        flat_ids = flat_ids.to(torch.int32).contiguous()
        flat_probs = probabilities.permute(1, 0, 2).contiguous().reshape(sequence * heads, top_k)

        routed = torch_npu.npu_moe_init_routing_v2(
            flat_x,
            flat_ids,
            scale=None,
            active_num=flat_x.shape[0] * top_k,
            expert_num=num_flat_experts,
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            active_expert_range=[0, num_flat_experts],
            quant_mode=-1,
            row_idx_type=0,
        )
        sorted_hidden, expanded_row_idx, expert_tokens = routed[:3]
        del routed, flat_x, flat_ids, probabilities, indices
        group_list = expert_tokens.to(torch.int64)

        if self._quant_moe_backend is not None:
            sorted_output = self._quant_moe_backend(
                sorted_hidden, group_list, use_triton_swiglu=self.config.fused_swiglu7
            )
            del sorted_hidden
        else:
            grouped_kwargs = {
                "split_item": 2,
                "group_list_type": 0,
                "group_type": 0,
                "group_list": group_list,
            }
            if (
                self._owned_w13 is not None
                and self._owned_w13.device == sorted_hidden.device
                and self._owned_w13.dtype == sorted_hidden.dtype
            ):
                gate_up = torch_npu.npu_grouped_matmul(
                    x=[sorted_hidden],
                    weight=[self._owned_w13],
                    **grouped_kwargs,
                )[0]
                del sorted_hidden
                hidden = swiglu7_split(gate_up, use_triton_950=self.config.fused_swiglu7)
                del gate_up
            else:
                gate = torch_npu.npu_grouped_matmul(
                    x=[sorted_hidden],
                    weight=[self.W_gate],
                    **grouped_kwargs,
                )[0]
                up = torch_npu.npu_grouped_matmul(
                    x=[sorted_hidden],
                    weight=[self.W_up],
                    **grouped_kwargs,
                )[0]
                del sorted_hidden
                hidden = swiglu7_pair(gate, up, use_triton_950=self.config.fused_swiglu7)
                del gate, up

            sorted_output = torch_npu.npu_grouped_matmul(
                x=[hidden],
                weight=[self.W_down],
                **grouped_kwargs,
            )[0]
            del hidden

        output = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=sorted_output,
            sorted_indices=torch.abs(expanded_row_idx),
            probs=flat_probs.to(sorted_output.dtype),
        )
        del sorted_output, expanded_row_idx, flat_probs
        return output.view_as(x_heads)
