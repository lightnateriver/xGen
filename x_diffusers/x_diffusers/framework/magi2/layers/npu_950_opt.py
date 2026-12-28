# SPDX-License-Identifier: Apache-2.0
"""P2/P3 Ascend 950 DT opt-in optimizations for MAGI-2 Preview (default OFF).

1. Native ND low-bit quantization for ``Magi2GroupedLinear`` (INT8 / MXFP8 / MXFP4 UOS)
   and ``Magi2MultiHeadMoE`` (MXFP8 / INT8 GroupedMatmul), strictly skipping sensitive
   FP32/BF16 modules (router gate, mHC, adapters, attention gating, sinks).
2. 540p Block-Sparse Attention via ``torch_npu.npu_block_sparse_attention`` (TND + int8
   128x128 mask) with TAIL non-video protection (MAGI-2 packs VIDEO -> AUDIO -> TEXT -> RefImage!)
   plus exact ``correct_out_lse_with_sink`` post-correction.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from ..common_layers import Magi2GroupedLinear, ModalityDispatcher
from ..runtime_950 import is_ascend_950
from .native import correct_out_lse_with_sink

logger = logging.getLogger("xgen.magi2.npu950_opt")

NPU_QUANT_MATMUL_MAX_OUT = 65535


def _ensure_mx_scale_3d(scale: torch.Tensor) -> torch.Tensor:
    """Normalize CANN 9.3 MX scale tensor to 3D ``(N, ceil(K/64), 2)`` uint8."""
    if scale.ndim == 3 and scale.shape[-1] == 2:
        return scale
    n, k_groups = scale.shape
    if k_groups % 2 == 1:
        scale = torch.cat([scale, torch.zeros(n, 1, dtype=scale.dtype, device=scale.device)], dim=1)
    return scale.reshape(n, -1, 2)


# ---------------------------------------------------------------------------
# P2: Quantized Magi2GroupedLinear (INT8 / MXFP8 / MXFP4 UOS, ND-only)
# ---------------------------------------------------------------------------

class QuantizedMagi2GroupedLinear950(nn.Module):
    """Drop-in quantized replacement for ``Magi2GroupedLinear`` on Ascend 950 DT."""

    def __init__(self, src: Magi2GroupedLinear, mode: str) -> None:
        super().__init__()
        import torch_npu

        if mode not in ("int8", "mxfp8", "mxfp4_uos"):
            raise ValueError(f"unsupported 950DT quant mode: {mode!r}")
        self.mode = mode
        self.in_features = src.in_features
        self.out_features = src.out_features
        self.local_in_features = src.local_in_features
        self.local_out_features = src.local_out_features
        self.num_experts = src.num_experts
        self.parallel_mode = src.parallel_mode
        self.tp_group = src.tp_group

        w_grouped = src.weight.detach().view(self.num_experts, self.local_out_features, self.local_in_features)
        q_weights: list[torch.Tensor] = []
        q_scales: list[torch.Tensor] = []
        for e in range(self.num_experts):
            we = w_grouped[e].contiguous()
            if we.dtype not in (torch.bfloat16, torch.float16):
                we = we.to(torch.bfloat16)
            if mode == "int8":
                wq, ws = torch_npu.npu_dynamic_quant(we)
                q_weights.append(wq.contiguous())
                q_scales.append(ws.contiguous())
            elif mode == "mxfp8":
                wq, ws_raw = torch_npu.npu_dynamic_mx_quant(we, dst_type=torch_npu.float8_e4m3fn)
                ws = _ensure_mx_scale_3d(ws_raw).transpose(0, 1).contiguous()
                q_weights.append(wq.transpose(0, 1).contiguous())
                q_scales.append(ws)
            else:  # mxfp4_uos (scale_alg=2, dst_type_max=7.25)
                wq, ws_raw = torch_npu.npu_dynamic_mx_quant(
                    we,
                    dst_type=torch_npu.float4_e2m1fn_x2,
                    axis=-1,
                    block_size=32,
                    round_mode="rint",
                    scale_alg=2,
                    dst_type_max=7.25,
                )
                ws = _ensure_mx_scale_3d(ws_raw).contiguous()
                q_weights.append(wq.contiguous())
                q_scales.append(ws)

        self.register_parameter("weight", nn.Parameter(torch.stack(q_weights, dim=0), requires_grad=False))
        self.register_parameter("weight_scale", nn.Parameter(torch.stack(q_scales, dim=0), requires_grad=False))
        if src.bias is not None:
            bias_features = self.local_out_features if self.parallel_mode == "column" else self.out_features
            b = src.bias.detach().to(device=self.weight.device, dtype=torch.float32).view(self.num_experts, bias_features)
            self.register_parameter("bias", nn.Parameter(b.contiguous(), requires_grad=False))
        else:
            self.register_parameter("bias", None)

    def _matmul_single(self, x: torch.Tensor, expert_idx: int, bias: torch.Tensor | None) -> torch.Tensor:
        import torch_npu

        ori_shape = x.shape
        ori_dtype = x.dtype
        x2d = x.reshape(-1, ori_shape[-1])
        if x2d.shape[0] == 0:
            return x.new_empty((*ori_shape[:-1], self.local_out_features))
        if x2d.dtype not in (torch.bfloat16, torch.float16):
            x2d = x2d.to(torch.bfloat16)
            ori_dtype = torch.bfloat16

        if self.mode == "int8":
            x_q, x_s = torch_npu.npu_dynamic_quant(x2d)
            out = torch_npu.npu_quant_matmul(
                x_q,
                self.weight[expert_idx].t(),
                self.weight_scale[expert_idx],
                bias=bias,
                pertoken_scale=x_s,
                output_dtype=ori_dtype,
            )
        elif self.mode == "mxfp8":
            x_q, x_s = torch_npu.npu_dynamic_mx_quant(x2d, dst_type=torch_npu.float8_e4m3fn)
            out = torch_npu.npu_quant_matmul(
                x_q,
                self.weight[expert_idx],
                self.weight_scale[expert_idx],
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale=x_s,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                bias=bias,
                output_dtype=ori_dtype,
                group_sizes=[1, 1, 32],
            )
        else:
            x_q, x_s = torch_npu.npu_dynamic_mx_quant(
                x2d,
                dst_type=torch_npu.float4_e2m1fn_x2,
                axis=-1,
                block_size=32,
                round_mode="rint",
                scale_alg=2,
                dst_type_max=7.25,
            )
            out = torch_npu.npu_quant_matmul(
                x_q,
                self.weight[expert_idx].transpose(0, 1),
                self.weight_scale[expert_idx].transpose(0, 1),
                scale_dtype=torch_npu.float8_e8m0fnu,
                x1_dtype=torch_npu.float4_e2m1fn_x2,
                x2_dtype=torch_npu.float4_e2m1fn_x2,
                pertoken_scale=x_s,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                bias=bias,
                output_dtype=ori_dtype,
                group_sizes=[1, 1, 32],
            )
        return out.reshape(*ori_shape[:-1], self.local_out_features)

    def forward(
        self,
        tensor: torch.Tensor,
        modality_dispatcher: ModalityDispatcher | None = None,
    ) -> torch.Tensor:
        linear_bias = None if self.parallel_mode == "row" else self.bias
        if self.num_experts == 1:
            output = self._matmul_single(tensor, 0, None if linear_bias is None else linear_bias[0])
        else:
            if modality_dispatcher is None:
                raise ValueError("modality_dispatcher is required for grouped linear")
            inputs = modality_dispatcher.dispatch(tensor)
            outputs = [
                self._matmul_single(part, idx, None if linear_bias is None else linear_bias[idx])
                for idx, part in enumerate(inputs)
            ]
            output = torch.cat(outputs, dim=0)

        if self.parallel_mode == "row" and self.tp_group.world_size > 1:
            dist.all_reduce(output, group=self.tp_group.group)
        if self.parallel_mode == "row" and self.bias is not None:
            if self.num_experts == 1:
                output = output + self.bias[0].to(output.dtype)
            else:
                assert modality_dispatcher is not None
                outputs = [
                    part + self.bias[idx].to(part.dtype)
                    for idx, part in enumerate(modality_dispatcher.dispatch(output))
                ]
                output = torch.cat(outputs, dim=0)
        return output


# ---------------------------------------------------------------------------
# P2: Quantized Multi-Head MoE GroupedMatmul Backend (INT8 / MXFP8)
# ---------------------------------------------------------------------------

class QuantizedMoEBackend950(nn.Module):
    """Online quantized ``npu_grouped_matmul`` backend for MAGI-2 routed MoE."""

    def __init__(self, w_gate: torch.Tensor, w_up: torch.Tensor, w_down: torch.Tensor, mode: str) -> None:
        super().__init__()
        import torch_npu

        if mode not in ("int8", "mxfp8"):
            raise ValueError(f"QuantizedMoEBackend950 currently supports int8 or mxfp8, got {mode!r}")
        self.mode = mode
        # Pack W13 = [E, K, 2*I] -> transpose to [E, 2*I, K] for quantization along K.
        e, k, i = w_gate.shape
        w13 = torch.cat((w_gate.detach(), w_up.detach()), dim=2).contiguous()  # [E, K, 2I]
        w_down_c = w_down.detach().contiguous()  # [E, I, K]

        if mode == "int8":
            # Quantize per-channel along K: transpose to [E, N, K] -> quant -> transpose back to [E, K, N]
            w13_q, w13_s = torch_npu.npu_dynamic_quant(w13.transpose(1, 2).contiguous().view(-1, k))
            w13_q = w13_q.view(e, 2 * i, k).transpose(1, 2).contiguous()
            w13_s = w13_s.view(e, 2 * i).contiguous()

            wd_q, wd_s = torch_npu.npu_dynamic_quant(w_down_c.transpose(1, 2).contiguous().view(-1, i))
            wd_q = wd_q.view(e, k, i).transpose(1, 2).contiguous()
            wd_s = wd_s.view(e, k).contiguous()
        else:  # mxfp8
            w13_q, w13_s_raw = torch_npu.npu_dynamic_mx_quant(
                w13.transpose(1, 2).contiguous().view(-1, k),
                dst_type=torch_npu.float8_e4m3fn,
            )
            w13_q = w13_q.view(e, 2 * i, k).transpose(1, 2).contiguous()
            w13_s = _ensure_mx_scale_3d(w13_s_raw).view(e, 2 * i, -1, 2).transpose(1, 2).contiguous()

            wd_q, wd_s_raw = torch_npu.npu_dynamic_mx_quant(
                w_down_c.transpose(1, 2).contiguous().view(-1, i),
                dst_type=torch_npu.float8_e4m3fn,
            )
            wd_q = wd_q.view(e, k, i).transpose(1, 2).contiguous()
            wd_s = _ensure_mx_scale_3d(wd_s_raw).view(e, k, -1, 2).transpose(1, 2).contiguous()

        self.register_parameter("w13", nn.Parameter(w13_q, requires_grad=False))
        self.register_parameter("w13_scale", nn.Parameter(w13_s, requires_grad=False))
        self.register_parameter("w_down", nn.Parameter(wd_q, requires_grad=False))
        self.register_parameter("w_down_scale", nn.Parameter(wd_s, requires_grad=False))

    def forward(
        self,
        sorted_hidden: torch.Tensor,
        group_list: torch.Tensor,
        *,
        use_triton_swiglu: bool = False,
    ) -> torch.Tensor:
        import torch_npu
        from .npu import swiglu7_split

        ori_dtype = sorted_hidden.dtype
        if sorted_hidden.shape[0] == 0:
            return sorted_hidden.new_empty((0, self.w_down.shape[2]))

        if self.mode == "int8":
            x_q, x_s = torch_npu.npu_dynamic_quant(sorted_hidden)
            gate_up = torch_npu.npu_grouped_matmul(
                x=[x_q],
                weight=[self.w13],
                scale=[self.w13_scale],
                per_token_scale=[x_s],
                split_item=2,
                group_list_type=0,
                group_type=0,
                group_list=group_list,
                output_dtype=ori_dtype,
            )[0]
            del x_q, x_s
            hidden = swiglu7_split(gate_up, use_triton_950=use_triton_swiglu)
            del gate_up
            h_q, h_s = torch_npu.npu_dynamic_quant(hidden)
            del hidden
            out = torch_npu.npu_grouped_matmul(
                x=[h_q],
                weight=[self.w_down],
                scale=[self.w_down_scale],
                per_token_scale=[h_s],
                split_item=2,
                group_list_type=0,
                group_type=0,
                group_list=group_list,
                output_dtype=ori_dtype,
            )[0]
            del h_q, h_s
            return out

        x_q, x_s = torch_npu.npu_dynamic_mx_quant(sorted_hidden, dst_type=torch_npu.float8_e4m3fn)
        gate_up = torch_npu.npu_grouped_matmul(
            x=[x_q],
            weight=[self.w13],
            scale=[self.w13_scale],
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale=[x_s],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_list_type=0,
            group_type=0,
            group_list=group_list,
            output_dtype=ori_dtype,
        )[0]
        del x_q, x_s
        hidden = swiglu7_split(gate_up, use_triton_950=use_triton_swiglu)
        del gate_up
        h_q, h_s = torch_npu.npu_dynamic_mx_quant(hidden, dst_type=torch_npu.float8_e4m3fn)
        del hidden
        out = torch_npu.npu_grouped_matmul(
            x=[h_q],
            weight=[self.w_down],
            scale=[self.w_down_scale],
            scale_dtype=torch_npu.float8_e8m0fnu,
            per_token_scale=[h_s],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_list_type=0,
            group_type=0,
            group_list=group_list,
            output_dtype=ori_dtype,
        )[0]
        del h_q, h_s
        return out


def quantize_magi2_transformer_950(
    transformer: nn.Module,
    *,
    mode: str,
    quant_moe: bool = False,
) -> tuple[int, int]:
    """Quantize eligible Magi2GroupedLinear (and optionally routed MoE) on Ascend 950 DT.

    Sensitive modules (``linear_g`` attention gate, router ``gate``, ``mhc_*``,
    ``pre_adapter``, ``post_adapter``, ``sinks``) are ALWAYS skipped.
    """
    if mode == "none":
        return 0, 0
    if not is_ascend_950():
        logger.warning("quant_mode=%s requested outside Ascend 950; skipping quantization", mode)
        return 0, 0

    from .npu import Magi2MultiHeadMoE as NpuMoE

    dense_replaced = 0
    for name, module in list(transformer.named_modules()):
        if not isinstance(module, Magi2GroupedLinear):
            continue
        # Keep tiny attention gating linear_g (out=24) in BF16.
        if name.endswith(".linear_g") or module.local_out_features < 64:
            continue
        if module.local_out_features > NPU_QUANT_MATMUL_MAX_OUT:
            continue
        if mode in ("mxfp8", "mxfp4_uos") and (module.local_in_features % 64 != 0):
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = transformer.get_submodule(parent_name) if parent_name else transformer
        setattr(parent, child_name, QuantizedMagi2GroupedLinear950(module, mode))
        dense_replaced += 1

    moe_replaced = 0
    if quant_moe:
        moe_mode = "mxfp8" if mode == "mxfp4_uos" else mode
        for name, module in transformer.named_modules():
            if not isinstance(module, NpuMoE):
                continue
            backend = QuantizedMoEBackend950(module.W_gate, module.W_up, module.W_down, moe_mode)
            module._quant_moe_backend = backend
            # Release original BF16 expert weights to reclaim HBM!
            module._owned_w13 = None
            module.W_gate.data = torch.empty(0, device=backend.w13.device, dtype=module.W_gate.dtype)
            module.W_up.data = torch.empty(0, device=backend.w13.device, dtype=module.W_up.dtype)
            module.W_down.data = torch.empty(0, device=backend.w13.device, dtype=module.W_down.dtype)
            moe_replaced += 1

    if hasattr(torch, "npu"):
        torch.npu.empty_cache()
    logger.info(
        "Ascend 950 DT quantization (%s): replaced %d Magi2GroupedLinear and %d MoE layers",
        mode,
        dense_replaced,
        moe_replaced,
    )
    return dense_replaced, moe_replaced


# ---------------------------------------------------------------------------
# P2: 540p Block-Sparse Attention (Tail Non-Video Protection + LSE Sink Fix)
# ---------------------------------------------------------------------------

_BSA_DIAG_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _get_diag_mask(nb: int, radius: int, device: torch.device) -> torch.Tensor:
    key = (nb, radius, str(device))
    mask = _BSA_DIAG_CACHE.get(key)
    if mask is None:
        idx = torch.arange(nb, device=device)
        mask = (idx[:, None] - idx[None, :]).abs() <= radius
        _BSA_DIAG_CACHE[key] = mask
    return mask


def try_npu950_bsa_varlen_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    sink: torch.Tensor | None = None,
    video_token_counts: tuple[int, ...] | None = None,
    step_index: int = -1,
    sparsity: float = 0.50,
    local_radius: int = 1,
    skip_steps: int = 4,
    min_seqlen: int = 4096,
) -> torch.Tensor | None:
    """Block-sparse TND attention for 540p MAGI-2 with tail non-video protection & sink fix.

    Only engages for single-sample packed sequences (standard under ``CFG=2 x SP=4``)
    when ``seqlen >= min_seqlen`` and ``step_index >= skip_steps``. Falls back cleanly
    to ``npu_fused_infer_attention_score_v2`` otherwise.
    """
    import torch_npu

    if not is_ascend_950(q.device) or not hasattr(torch_npu, "npu_block_sparse_attention"):
        return None
    if sparsity <= 0.0 or (skip_steps > 0 and 0 <= step_index < skip_steps):
        return None
    if q.dtype not in (torch.bfloat16, torch.float16) or q.shape[1] != k.shape[1]:
        return None

    cu_q = cu_seqlens_q.tolist() if isinstance(cu_seqlens_q, torch.Tensor) else list(cu_seqlens_q)
    cu_k = cu_seqlens_k.tolist() if isinstance(cu_seqlens_k, torch.Tensor) else list(cu_seqlens_k)
    # Single-sample fast path (exact match for CFG=2 x SP=4, S ~ 58,000, H = 6, D = 128).
    if len(cu_q) != 2 or cu_q != cu_k:
        return None
    seq_len = int(cu_q[1])
    if seq_len < min_seqlen or seq_len != q.shape[0]:
        return None

    block_size = 128
    nb = (seq_len + block_size - 1) // block_size
    pad_l = nb * block_size - seq_len
    H, D = q.shape[1], q.shape[2]

    # MAGI-2 packs VIDEO -> AUDIO -> TEXT -> RefImage, so non-video tokens live at the TAIL!
    video_tokens = video_token_counts[0] if (video_token_counts and len(video_token_counts) == 1) else seq_len
    tail_start_block = min(nb, max(0, video_tokens // block_size))
    tail_blocks = nb - tail_start_block

    min_keep = min(nb, tail_blocks + 2 * local_radius + 1)
    k_keep = min(nb, max(min_keep, int(round((1.0 - sparsity) * nb))))
    if k_keep >= nb:
        return None

    # Block-128 mean pooling for content-adaptive importance scores
    q_hsd = q.transpose(0, 1).unsqueeze(0)  # [1, H, S, D]
    k_hsd = k.transpose(0, 1).unsqueeze(0)
    if pad_l > 0:
        q_hsd = F.pad(q_hsd, (0, 0, 0, pad_l))
        k_hsd = F.pad(k_hsd, (0, 0, 0, pad_l))
    q_blk = q_hsd.reshape(1, H, nb, block_size, D).mean(dim=3)
    k_blk = k_hsd.reshape(1, H, nb, block_size, D).mean(dim=3)

    scores = torch.matmul(q_blk, k_blk.transpose(-1, -2))  # [1, H, nb, nb]
    if tail_start_block < nb:
        scores[:, :, tail_start_block:, :] = 1e4
        scores[:, :, :, tail_start_block:] = 1e4
    if local_radius >= 0:
        diag = _get_diag_mask(nb, local_radius, q.device)
        scores.masked_fill_(diag[None, None], 1e4)

    _, topk_idx = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False)
    block_mask = torch.zeros((1, H, nb, nb), dtype=torch.int8, device=q.device)
    block_mask.scatter_(-1, topk_idx, 1)

    res = torch_npu.npu_block_sparse_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        block_mask,
        [block_size, block_size],
        q_input_layout="TND",
        kv_input_layout="TND",
        num_key_value_heads=H,
        scale_value=1.0 / math.sqrt(D),
        inner_precise=0,
        actual_seq_lengths=[seq_len],
        actual_seq_lengths_kv=[seq_len],
    )
    out = res[0]
    if sink is not None and sink.numel() > 0:
        lse = res[1] if len(res) > 1 and isinstance(res[1], torch.Tensor) else None
        if lse is None:
            return None
        # Normalize returned LSE layout to [H, T]
        if lse.ndim == 3 and lse.shape[0] == seq_len and lse.shape[1] == H:
            lse_ht = lse[..., 0].transpose(0, 1)
        elif lse.ndim == 2 and lse.shape == (seq_len, H):
            lse_ht = lse.transpose(0, 1)
        elif lse.ndim == 2 and lse.shape == (H, seq_len):
            lse_ht = lse
        elif lse.ndim == 3 and lse.shape[0] == 1 and lse.shape[1] == H and lse.shape[2] == seq_len:
            lse_ht = lse[0]
        else:
            return None
        out, _ = correct_out_lse_with_sink(out, lse_ht, sink)
    return out
