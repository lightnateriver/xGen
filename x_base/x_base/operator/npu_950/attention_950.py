# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT (CANN 9.3+) native attention backends:
- npu_fa:       torch_npu.npu_fusion_attention (dense BF16/FP16 FlashAttention)
- npu_quant_fa: torch_npu.npu_quant_fusion_attention / Laser-VC-v6 inspired MXFP8/INT8-PV
- npu_bsa:      torch_npu.npu_block_sparse_attention (block-sparse with dense prefix protection)
"""

from __future__ import annotations

import logging
import math
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger("xgen.npu_950.attention")


def npu950_fusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Native Ascend 950 DT dense FlashAttention via torch_npu.npu_fusion_attention.

    Input layout from xGen attention_manager is BNSD: [B, H, S, D].
    Mode controlled via ``XGEN_950_FA_MODE``:
      - ``fa`` (default): ``npu_fusion_attention`` (inner_precise controlled by XGEN_950_FA_PRECISE, default 0)
      - ``fa_v3``: ``npu_fusion_attention_v3``
      - ``fia``: ``npu_fused_infer_attention_score``
    """
    import torch_npu

    if attn_mask is not None or dropout_p != 0.0 or query.dtype not in (torch.bfloat16, torch.float16):
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    B, N, Sq, D = query.shape
    attn_scale = float(scale) if scale is not None else (1.0 / math.sqrt(D))
    mode = os.environ.get("XGEN_950_FA_MODE", "fa").strip().lower()
    inner_precise = int(os.environ.get("XGEN_950_FA_PRECISE", "0"))
    sparse_mode = 2 if is_causal else 0
    next_tokens = 0 if is_causal else 2147483647

    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()

    if mode == "fia":
        out = torch_npu.npu_fused_infer_attention_score(
            q,
            k,
            v,
            num_heads=N,
            num_key_value_heads=key.shape[1],
            input_layout="BNSD",
            scale=attn_scale,
            pre_tokens=2147483647,
            next_tokens=next_tokens,
            sparse_mode=sparse_mode,
            inner_precise=inner_precise,
        )[0]
        return out

    if mode == "fa_v3" and hasattr(torch_npu, "npu_fusion_attention_v3"):
        out = torch_npu.npu_fusion_attention_v3(
            q,
            k,
            v,
            N,
            "BNSD",
            scale=attn_scale,
            keep_prob=1.0,
            pre_tockens=2147483647,
            next_tockens=next_tokens,
            inner_precise=inner_precise,
            sparse_mode=sparse_mode,
        )[0]
        return out

    out = torch_npu.npu_fusion_attention(
        q,
        k,
        v,
        N,
        "BNSD",
        scale=attn_scale,
        keep_prob=1.0,
        pre_tockens=2147483647,
        next_tockens=next_tokens,
        inner_precise=inner_precise,
        sparse_mode=sparse_mode,
    )[0]
    return out
