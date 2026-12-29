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
      - ``h3_bf16`` / ``h3_bf16_pf`` / ``h3_fp8`` / ``h3_fp8_f16sm`` / ``h3_hif8_f16sm`` / ``h3_hif8_nz512``:
        opt-in custom Ascend C 1:2 MIX Cube->UB kernels under ``experimental/h3_attn_a5/``
    """
    import torch_npu

    if attn_mask is not None or dropout_p != 0.0 or query.dtype not in (torch.bfloat16, torch.float16):
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    B, N, Sq, D = query.shape
    attn_scale = float(scale) if scale is not None else (1.0 / math.sqrt(D))
    mode = os.environ.get("XGEN_950_FA_MODE", "fa").strip().lower()
    if mode.startswith("h3_"):
        from .h3_ascendc_attention_950 import npu950_h3_ascendc_attention

        return npu950_h3_ascendc_attention(
            query, key, value, mode=mode, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )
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


_BSA_DIAG_CACHE: dict[tuple[int, int, str], torch.Tensor] = {}


def _get_diag_mask(nb: int, radius: int, device: torch.device) -> torch.Tensor:
    key = (nb, radius, str(device))
    mask = _BSA_DIAG_CACHE.get(key)
    if mask is None:
        idx = torch.arange(nb, device=device)
        mask = (idx[:, None] - idx[None, :]).abs() <= radius
        _BSA_DIAG_CACHE[key] = mask
    return mask


_BSA_STEP_COUNTER = [-999, 0]

def npu950_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
    used_len: int | None = None,
    prefix_len: int = 0,
    t_idx: int = -1,
) -> torch.Tensor:
    """Ascend 950 DT CANN 9.3 native block-sparse attention (block_shape=[128, 128]).

    Selects content-adaptive top-k 128x128 blocks from mean-pooled Q/K block
    representatives while keeping the multimodal prefix ([text | ref | audio])
    and local diagonal neighborhood 100% dense.
    """
    if os.environ.get("XGEN_950_BSA_FAST", "0") == "1":
        from .bsa_fast_950 import npu950_block_sparse_attention_fast
        if t_idx != _BSA_STEP_COUNTER[0]:
            _BSA_STEP_COUNTER[0] = t_idx
            _BSA_STEP_COUNTER[1] = 0
        cid = _BSA_STEP_COUNTER[1]
        _BSA_STEP_COUNTER[1] += 1
        return npu950_block_sparse_attention_fast(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
            is_causal=is_causal, scale=scale, used_len=used_len,
            prefix_len=prefix_len, t_idx=t_idx, cache_key_id=cid,
        )
    import torch_npu

    B, H, Sq, D = query.shape
    _, Hk, Sk, _ = key.shape
    min_seqlen = int(os.environ.get("XGEN_950_BSA_MIN_SEQLEN", "2048"))
    skip_steps = int(os.environ.get("XGEN_950_BSA_SKIP_STEPS", "0"))
    sparsity = float(os.environ.get("XGEN_950_BSA_SPARSITY", "0.50"))
    local_radius = int(os.environ.get("XGEN_950_BSA_LOCAL_RADIUS", "1"))
    extra_prefix = int(os.environ.get("XGEN_950_BSA_PREFIX_EXTRA", "1024"))

    if (
        attn_mask is not None
        or dropout_p != 0.0
        or is_causal
        or Sq != Sk
        or H != Hk
        or Sq < min_seqlen
        or sparsity <= 0.0
        or (skip_steps > 0 and 0 <= t_idx < skip_steps)
        or query.dtype not in (torch.bfloat16, torch.float16)
    ):
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    L = int(used_len) if (used_len is not None and 0 < int(used_len) < Sq) else Sq
    if L < min_seqlen:
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    q_use = query[:, :, :L, :] if L < Sq else query
    k_use = key[:, :, :L, :] if L < Sq else key
    v_use = value[:, :, :L, :] if L < Sq else value

    block_size = 128
    nb = (L + block_size - 1) // block_size
    pad_l = nb * block_size - L

    max_prefix_ratio = float(os.environ.get("XGEN_950_BSA_MAX_PREFIX_RATIO", "0.15"))
    prefix_blocks = min(nb, (max(int(prefix_len), 0) + max(extra_prefix, 0) + block_size - 1) // block_size)
    if max_prefix_ratio > 0.0:
        prefix_blocks = min(prefix_blocks, max(1, int(math.floor(max_prefix_ratio * nb))))
    min_keep = min(nb, prefix_blocks + 2 * local_radius + 1)
    k_keep = max(min_keep, int(round((1.0 - sparsity) * nb)))
    k_keep = min(nb, k_keep)
    if k_keep >= nb:
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    # 1. Fast block-128 mean pooling for content-adaptive block importance
    if pad_l > 0:
        q_pad = F.pad(q_use, (0, 0, 0, pad_l))
        k_pad = F.pad(k_use, (0, 0, 0, pad_l))
    else:
        q_pad = q_use
        k_pad = k_use
    q_blk = q_pad.reshape(B, H, nb, block_size, D).mean(dim=3)
    k_blk = k_pad.reshape(B, H, nb, block_size, D).mean(dim=3)

    # [B, H, nb, nb] block similarity scores
    scores = torch.matmul(q_blk, k_blk.transpose(-1, -2))
    if prefix_blocks > 0:
        scores[:, :, :prefix_blocks, :] = 1e4
        scores[:, :, :, :prefix_blocks] = 1e4
    if local_radius >= 0:
        diag_mask = _get_diag_mask(nb, local_radius, query.device)
        scores.masked_fill_(diag_mask[None, None], 1e4)

    _, topk_idx = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False)
    block_mask = torch.zeros((B, H, nb, nb), dtype=torch.int8, device=query.device)
    block_mask.scatter_(-1, topk_idx, 1)

    # 2. Dispatch CANN 9.3 native npu_block_sparse_attention (TND layout, int8 mask)
    attn_scale = float(scale) if scale is not None else (1.0 / math.sqrt(D))
    q_tnd = q_use.transpose(1, 2).reshape(B * L, H, D).contiguous()
    k_tnd = k_use.transpose(1, 2).reshape(B * L, H, D).contiguous()
    v_tnd = v_use.transpose(1, 2).reshape(B * L, H, D).contiguous()
    seq_lens = [L * (i + 1) for i in range(B)]

    out_tnd = torch_npu.npu_block_sparse_attention(
        q_tnd,
        k_tnd,
        v_tnd,
        block_mask,
        [block_size, block_size],
        q_input_layout="TND",
        kv_input_layout="TND",
        num_key_value_heads=H,
        scale_value=attn_scale,
        inner_precise=0,
        actual_seq_lengths=seq_lens,
        actual_seq_lengths_kv=seq_lens,
    )[0]
    out = out_tnd.reshape(B, L, H, D).transpose(1, 2)

    if L < Sq:
        padded = torch.zeros((B, H, Sq, D), dtype=out.dtype, device=out.device)
        padded[:, :, :L, :] = out
        return padded
    return out


def npu950_quant_fusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Ascend 950 DT Laser-VC-v6 inspired MXFP8 / INT8-PV quantized attention."""
    from .vc_mxfp8_attention_950 import npu950_vc_quant_attention

    return npu950_vc_quant_attention(
        query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
    )
