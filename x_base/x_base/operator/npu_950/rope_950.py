# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT fused QK-RMSNorm + partial rotate-half RoPE (persistent 64-AIV Triton-Ascend).

Loads each head's 128 channels as three 100% contiguous slices ([0:48], [48:96], [96:128]),
eliminating indirect scatter/gather DMA and reusing cos/sin across all 56 heads per token.
"""

from __future__ import annotations

import logging
import torch

logger = logging.getLogger("xgen.npu_950.rope")

_NPU950_AIV_CORES = 64

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _pers_qk_rms_partial_rope96_kernel(
        x_ptr,
        w_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        S,
        H: tl.constexpr,
        eps: tl.constexpr,
        NPROGS: tl.constexpr,
    ):
        """Persistent 64-AIV kernel for D=128, rotary_dim=96 (MiniMax-H3 exact geometry)."""
        pid = tl.program_id(0)
        c48 = tl.arange(0, 64)
        m48 = c48 < 48
        c32 = tl.arange(0, 32)
        h = tl.arange(0, 64)
        mh = h < H
        m0 = mh[:, None] & m48[None, :]
        m2 = mh[:, None] & (c32[None, :] < 32)

        w0 = tl.load(w_ptr + c48, mask=m48, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 48 + c48, mask=m48, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 96 + c32).to(tl.float32)

        for seq in range(pid, S, NPROGS):
            c0 = tl.load(cos_ptr + seq * 96 + c48, mask=m48, other=0.0).to(tl.float32)
            c1 = tl.load(cos_ptr + seq * 96 + 48 + c48, mask=m48, other=0.0).to(tl.float32)
            s0 = tl.load(sin_ptr + seq * 96 + c48, mask=m48, other=0.0).to(tl.float32)
            s1 = tl.load(sin_ptr + seq * 96 + 48 + c48, mask=m48, other=0.0).to(tl.float32)

            base = (seq * H + h) * 128
            x0 = tl.load(x_ptr + base[:, None] + c48[None, :], mask=m0, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base[:, None] + 48 + c48[None, :], mask=m0, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base[:, None] + 96 + c32[None, :], mask=m2, other=0.0).to(tl.float32)

            ssq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
            inv = tl.rsqrt(ssq / 128.0 + eps)[:, None]

            n0 = (x0 * inv * w0[None, :]).to(tl.bfloat16).to(tl.float32)
            n1 = (x1 * inv * w1[None, :]).to(tl.bfloat16).to(tl.float32)
            n2 = (x2 * inv * w2[None, :]).to(tl.bfloat16)

            o0 = (n0 * c0[None, :] - n1 * s0[None, :]).to(tl.bfloat16)
            o1 = (n1 * c1[None, :] + n0 * s1[None, :]).to(tl.bfloat16)

            tl.store(out_ptr + base[:, None] + c48[None, :], o0, mask=m0)
            tl.store(out_ptr + base[:, None] + 48 + c48[None, :], o1, mask=m0)
            tl.store(out_ptr + base[:, None] + 96 + c32[None, :], n2, mask=m2)


def try_npu950_qk_rms_rope(query, key, norm_q, norm_k, rotary_emb=None):
    """Fused Q/K RMSNorm + partial rotate-half RoPE on Ascend 950 DT (D=128, rotary=96)."""
    if (
        not HAS_TRITON
        or torch.is_grad_enabled()
        or query.device.type not in ("npu", "privateuseone")
        or query.dtype != torch.bfloat16
        or query.ndim != 4
        or query.shape[0] != 1
        or query.shape[2] > 64
        or query.shape[3] != 128
        or query.shape != key.shape
        or key.dtype != query.dtype
        or not query.is_contiguous()
        or not key.is_contiguous()
        or query.device != key.device
        or rotary_emb is None
        or type(norm_q) is not torch.nn.RMSNorm
        or type(norm_k) is not torch.nn.RMSNorm
        or norm_q.eps is None
        or norm_k.eps is None
        or norm_q.weight is None
        or norm_k.weight is None
    ):
        return None

    _, seq_len, heads, _ = query.shape
    cos, sin = rotary_emb
    if (
        cos.ndim != 2
        or cos.shape != sin.shape
        or cos.shape != (seq_len, 96)
        or cos.device != query.device
        or sin.device != query.device
    ):
        return None

    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    wq = norm_q.weight.contiguous()
    wk = norm_k.weight.contiguous()

    q_out = torch.empty_like(query)
    k_out = torch.empty_like(key)
    nprogs = min(_NPU950_AIV_CORES, seq_len)
    _pers_qk_rms_partial_rope96_kernel[(nprogs,)](
        query, wq, cos_c, sin_c, q_out, seq_len, heads, float(norm_q.eps), nprogs
    )
    _pers_qk_rms_partial_rope96_kernel[(nprogs,)](
        key, wk, cos_c, sin_c, k_out, seq_len, heads, float(norm_k.eps), nprogs
    )
    return q_out, k_out
