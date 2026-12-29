# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT fast BSA block-mask, Step 2 Hybrid Early/Late Dense M4.3, and Step 3 Block-Sparse M4.3 HiF8.

Env vars (all opt-in, 100% backward compatible):
- XGEN_950_BSA_SPARSITY        : Target block sparsity for video Q-blocks (default 0.50)
- XGEN_950_BSA_SKIP_STEPS      : Early dense steps t_idx < skip_steps (default 0)
- XGEN_950_BSA_END_STEP        : Late dense cutoff: t_idx >= end_step runs dense (default -1 = disabled)
- XGEN_950_BSA_DENSE_BACKEND   : Dense backend for early/late/short steps ("sdpa" default, or "h3_hif8_m43")
- XGEN_950_BSA_BACKEND         : Sparse backend ("npu_bsa" default, or "h3_m43_bsa" Step 3 Ascend C HiF8 NZ-512)
- XGEN_950_BSA_LOCAL_RADIUS    : Local diagonal neighborhood radius in blocks (default 1)
- XGEN_950_BSA_PREFIX_EXTRA    : Extra prefix tokens protected alongside [text|ref|audio] (default 1024)
- XGEN_950_BSA_MAX_PREFIX_RATIO: Upper bound on forced-dense KV block fraction (default 0.15; 0 disables cap)
- XGEN_950_BSA_MASK_REUSE      : Temporal block-mask reuse steps (default 1 = no reuse)
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

_NPU950_AIV_CORES = 64
_BSA_BIAS_CACHE: dict[tuple[int, int, int, str, torch.dtype], torch.Tensor] = {}
_BSA512_BIAS_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
_BSA512_BUF_CACHE: dict[tuple, torch.Tensor] = {}
_BSA_MASK_STEP_CACHE: dict[tuple[int, int, int, int], tuple[int, torch.Tensor]] = {}
_BSA512_STEP_CACHE: dict[tuple[int, int, int, int, int], tuple[int, torch.Tensor, torch.Tensor]] = {}


if HAS_TRITON:

    @triton.jit
    def _pers_qk_blk128_mean_kernel(
        q_ptr,
        k_ptr,
        qb_ptr,
        kb_ptr,
        stride_q_bh,
        stride_q_s,
        stride_k_bh,
        stride_k_s,
        L,
        NB,
        TOTAL_TASKS,
        NPROGS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d = tl.arange(0, 128)
        r64 = tl.arange(0, 64)
        inv128 = 1.0 / 128.0

        for task in range(pid, TOTAL_TASKS, NPROGS):
            bh = task // NB
            blk = task - bh * NB
            s0 = blk * 128

            rows0 = s0 + r64
            m0 = (rows0 < L)[:, None]
            q_off0 = bh * stride_q_bh + rows0[:, None] * stride_q_s + d[None, :]
            k_off0 = bh * stride_k_bh + rows0[:, None] * stride_k_s + d[None, :]
            q0 = tl.load(q_ptr + q_off0, mask=m0, other=0.0).to(tl.float32)
            k0 = tl.load(k_ptr + k_off0, mask=m0, other=0.0).to(tl.float32)

            rows1 = s0 + 64 + r64
            m1 = (rows1 < L)[:, None]
            q_off1 = bh * stride_q_bh + rows1[:, None] * stride_q_s + d[None, :]
            k_off1 = bh * stride_k_bh + rows1[:, None] * stride_k_s + d[None, :]
            q1 = tl.load(q_ptr + q_off1, mask=m1, other=0.0).to(tl.float32)
            k1 = tl.load(k_ptr + k_off1, mask=m1, other=0.0).to(tl.float32)

            qm = (tl.sum(q0, axis=0) + tl.sum(q1, axis=0)) * inv128
            km = (tl.sum(k0, axis=0) + tl.sum(k1, axis=0)) * inv128

            out_off = task * 128 + d
            tl.store(qb_ptr + out_off, qm.to(tl.bfloat16))
            tl.store(kb_ptr + out_off, km.to(tl.bfloat16))


def _get_bsa_bias(nb: int, prefix_blocks: int, local_radius: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (nb, prefix_blocks, local_radius, str(device), dtype)
    bias = _BSA_BIAS_CACHE.get(key)
    if bias is None:
        m = torch.zeros((nb, nb), dtype=torch.bool, device=device)
        if prefix_blocks > 0:
            m[:prefix_blocks, :] = True
            m[:, :prefix_blocks] = True
        if local_radius >= 0:
            idx = torch.arange(nb, device=device)
            m |= (idx[:, None] - idx[None, :]).abs() <= local_radius
        bias = torch.where(m, torch.tensor(1e4, dtype=dtype, device=device), torch.tensor(0.0, dtype=dtype, device=device))
        bias = bias.view(1, 1, nb, nb).contiguous()
        _BSA_BIAS_CACHE[key] = bias
    return bias


def _resolve_bsa_budget(
    L: int,
    nbq: int,
    nbv: int,
    prefix_len: int,
    extra_prefix: int,
    local_radius: int,
    sparsity: float,
    protected_spans: tuple[tuple[int, int], ...] | None = None,
    max_prefix_ratio: float | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Resolve (dense_q_blocks, dense_v_blocks, k_keep) without starving adaptive video Top-K.

    On multi-reference / video-reference Ref2VA, a naive full prefix (text + all refs + audio)
    can reach 45%-65% of L. If forced-dense KV blocks >= (1 - sparsity) * nbv, k_keep clamps
    to pref_v + 2*r + 1 and leaves ZERO content-adaptive video-to-video Top-K blocks, causing
    severe temporal flicker/cloning and collapsing sparsity.
    """
    if max_prefix_ratio is None:
        max_prefix_ratio = float(os.environ.get("XGEN_950_BSA_MAX_PREFIX_RATIO", "0.15"))
    v_cap = nbv if max_prefix_ratio <= 0.0 else max(1, int(math.floor(max_prefix_ratio * nbv)))
    q_cap = nbq if max_prefix_ratio <= 0.0 else max(1, int(math.floor(max_prefix_ratio * nbq)))

    if protected_spans:
        dq_set: set[int] = set()
        dv_set: set[int] = set()
        for raw_s, raw_e in protected_spans:
            s = max(0, min(L, int(raw_s)))
            e = max(s, min(L, int(raw_e)))
            if e <= s:
                continue
            dq_set.update(range(s // 128, min(nbq, (e + 127) // 128)))
            dv_set.update(range(s // 512, min(nbv, (e + 511) // 512)))
        dv_set.add(0)
        dense_v = tuple(sorted(dv_set))
        dense_q = tuple(sorted(dq_set))
        if len(dense_v) > v_cap:
            keep_tail = min(max(1, v_cap // 3), len(dense_v))
            keep_head = max(1, v_cap - keep_tail)
            dense_v = tuple(sorted(set(dense_v[:keep_head]) | set(dense_v[-keep_tail:])))
        if len(dense_q) > q_cap:
            keep_tail = min(max(1, q_cap // 3), len(dense_q))
            keep_head = max(1, q_cap - keep_tail)
            dense_q = tuple(sorted(set(dense_q[:keep_head]) | set(dense_q[-keep_tail:])))
    else:
        prot_tok = max(int(prefix_len), 0) + max(int(extra_prefix), 0)
        pref_q = min(nbq, (prot_tok + 127) // 128)
        pref_v = min(nbv, max(1, (prot_tok + 511) // 512))
        if pref_v > v_cap:
            pref_v = v_cap
        if pref_q > q_cap:
            pref_q = q_cap
        dense_q = tuple(range(pref_q))
        dense_v = tuple(range(pref_v))

    min_keep = min(nbv, len(dense_v) + 2 * max(local_radius, 0) + 1)
    k_keep = min(nbv, max(min_keep, int(round((1.0 - sparsity) * nbv))))
    return dense_q, dense_v, k_keep


def _get_bsa512_bias_and_arange(
    nbq: int,
    nbv: int,
    dense_q: tuple[int, ...],
    dense_v: tuple[int, ...],
    local_radius: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    key = (nbq, nbv, dense_q, dense_v, local_radius, str(device), dtype)
    val = _BSA512_BIAS_CACHE.get(key)
    if val is None:
        m = torch.zeros((nbq, nbv), dtype=torch.bool, device=device)
        if dense_v:
            if dense_v == tuple(range(len(dense_v))):
                m[:, :len(dense_v)] = True
            else:
                v_sel = torch.tensor(dense_v, dtype=torch.long, device=device)
                m[:, v_sel] = True
        if local_radius >= 0:
            q_vblk = torch.arange(nbq, device=device) // 4
            v_idx = torch.arange(nbv, device=device)
            m |= (q_vblk[:, None] - v_idx[None, :]).abs() <= local_radius
        bias = torch.where(m, torch.tensor(1e4, dtype=dtype, device=device), torch.tensor(0.0, dtype=dtype, device=device))
        # Always boost block 0 to +2e4 so attention-sink block 0 is guaranteed selected first!
        bias[:, 0] = 2e4
        bias = bias.view(1, 1, nbq, nbv).contiguous()
        all_v = torch.arange(nbv, dtype=torch.int32, device=device).view(1, 1, 1, nbv).contiguous()
        is_contig = dense_q == tuple(range(len(dense_q)))
        dense_q_idx = None if (not dense_q or is_contig) else torch.tensor(dense_q, dtype=torch.long, device=device)
        val = (bias, all_v, dense_q_idx)
        _BSA512_BIAS_CACHE[key] = val
    return val


def clear_bsa_step_cache():
    _BSA_MASK_STEP_CACHE.clear()
    _BSA512_STEP_CACHE.clear()


def _run_dense_fallback(query, key, value, attn_mask, dropout_p, is_causal, scale):
    dense_backend = os.environ.get("XGEN_950_BSA_DENSE_BACKEND", "sdpa").strip().lower()
    if dense_backend.startswith("h3_") and attn_mask is None and dropout_p == 0.0 and not is_causal:
        from .h3_ascendc_attention_950 import npu950_h3_ascendc_attention
        return npu950_h3_ascendc_attention(
            query, key, value, mode=dense_backend,
            attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
        )
    return F.scaled_dot_product_attention(
        query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
    )


def _compute_qk_blk128(q_use: torch.Tensor, k_use: torch.Tensor, L: int, nb: int):
    B, H, _, D = q_use.shape
    if HAS_TRITON and D == 128 and q_use.dtype == torch.bfloat16 and q_use.stride(-1) == 1 and k_use.stride(-1) == 1:
        q_bh = q_use.reshape(B * H, L, D)
        k_bh = k_use.reshape(B * H, L, D)
        q_blk = torch.empty((B, H, nb, D), dtype=torch.bfloat16, device=q_use.device)
        k_blk = torch.empty((B, H, nb, D), dtype=torch.bfloat16, device=q_use.device)
        total_tasks = B * H * nb
        nprogs = min(_NPU950_AIV_CORES, total_tasks)
        _pers_qk_blk128_mean_kernel[(nprogs,)](
            q_bh, k_bh, q_blk, k_blk,
            q_bh.stride(0), q_bh.stride(1),
            k_bh.stride(0), k_bh.stride(1),
            L, nb, total_tasks, NPROGS=nprogs,
        )
        return q_blk, k_blk
    pad_l = nb * 128 - L
    q_pad = F.pad(q_use, (0, 0, 0, pad_l)) if pad_l > 0 else q_use
    k_pad = F.pad(k_use, (0, 0, 0, pad_l)) if pad_l > 0 else k_use
    return q_pad.reshape(B, H, nb, 128, D).mean(dim=3), k_pad.reshape(B, H, nb, 128, D).mean(dim=3)


def _run_m43_bsa_512(
    q_use: torch.Tensor,
    k_use: torch.Tensor,
    v_use: torch.Tensor,
    L: int,
    prefix_len: int,
    extra_prefix: int,
    local_radius: int,
    sparsity: float,
    attn_scale: float,
    t_idx: int,
    skip_steps: int,
    cache_key_id: int,
    mask_reuse: int | None = None,
    protected_spans: tuple[tuple[int, int], ...] | None = None,
) -> torch.Tensor:
    from .h3_ascendc_attention_950 import _load_ext

    B, H, _, D = q_use.shape
    nbq = (L + 127) // 128
    nbv = (L + 511) // 512
    dense_q, dense_v, k_keep = _resolve_bsa_budget(
        L, nbq, nbv, prefix_len, extra_prefix, local_radius, sparsity, protected_spans=protected_spans
    )

    ext = _load_ext("h3_fa_m43_bsa_ext", "m43_bsa_hif8")
    cores = int(os.environ.get("XGEN_950_H3_ATTN_CORES", "32"))
    if k_keep >= nbv:
        return ext.forward_dense(q_use, k_use, v_use, attn_scale, cores)

    if mask_reuse is None:
        mask_reuse = int(os.environ.get("XGEN_950_BSA_MASK_REUSE", "1"))
    mkey = (cache_key_id, B, H, nbq, nbv)
    bsa_idx = None
    bsa_cnt = None
    if mask_reuse > 1 and t_idx >= skip_steps:
        cached = _BSA512_STEP_CACHE.get(mkey)
        if cached is not None and 0 < (t_idx - cached[0]) < mask_reuse:
            bsa_idx, bsa_cnt = cached[1], cached[2]

    if bsa_idx is None:
        q_blk128, k_blk128 = _compute_qk_blk128(q_use, k_use, L, nbq)
        pad_4 = nbv * 4 - nbq
        k_b4 = F.pad(k_blk128, (0, 0, 0, pad_4)) if pad_4 > 0 else k_blk128
        k_blk512 = k_b4.view(B, H, nbv, 4, D).mean(dim=3)

        scores = torch.matmul(q_blk128, k_blk512.transpose(-1, -2))
        bias, all_v, dense_q_idx = _get_bsa512_bias_and_arange(
            nbq, nbv, dense_q, dense_v, local_radius, q_use.device, scores.dtype
        )
        scores.add_(bias)

        _, topk_idx = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False)
        topk_i32 = topk_idx.to(torch.int32)

        n_dense_q = len(dense_q)
        if 0 < n_dense_q < nbq:
            # Protected control/audio Q-blocks attend 100% DENSELY to all nbv KV blocks!
            # No torch.sort needed: Ascend C M4.3-BSA online softmax is permutation-invariant (max_diff<=0.006)!
            ckey = (B, H, nbq, nbv, dense_q, k_keep, str(q_use.device))
            bsa_cnt = _BSA512_BUF_CACHE.get(ckey)
            if bsa_cnt is None:
                bsa_cnt = torch.full((B, H, nbq), k_keep, dtype=torch.int32, device=q_use.device)
                if dense_q_idx is None:
                    bsa_cnt[:, :, :n_dense_q] = nbv
                else:
                    bsa_cnt[:, :, dense_q_idx] = nbv
                _BSA512_BUF_CACHE[ckey] = bsa_cnt
            bsa_idx = torch.empty((B, H, nbq, nbv), dtype=torch.int32, device=q_use.device)
            if dense_q_idx is None:
                bsa_idx[:, :, :n_dense_q, :] = all_v
                bsa_idx[:, :, n_dense_q:, :k_keep] = topk_i32[:, :, n_dense_q:, :]
            else:
                bsa_idx[:, :, :, :k_keep] = topk_i32
                bsa_idx[:, :, dense_q_idx, :] = all_v
        else:
            bsa_idx = topk_i32.contiguous()
            ckey = (B, H, nbq, k_keep, (), k_keep, str(q_use.device))
            bsa_cnt = _BSA512_BUF_CACHE.get(ckey)
            if bsa_cnt is None:
                bsa_cnt = torch.full((B, H, nbq), k_keep, dtype=torch.int32, device=q_use.device)
                _BSA512_BUF_CACHE[ckey] = bsa_cnt

        if mask_reuse > 1 and t_idx >= skip_steps:
            _BSA512_STEP_CACHE[mkey] = (t_idx, bsa_idx, bsa_cnt)

    return ext.forward_bsa(q_use, k_use, v_use, bsa_idx, bsa_cnt, attn_scale, cores)


def npu950_block_sparse_attention_fast(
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
    cache_key_id: int = 0,
) -> torch.Tensor:
    import torch_npu

    B, H, Sq, D = query.shape
    _, Hk, Sk, _ = key.shape
    min_seqlen = int(os.environ.get("XGEN_950_BSA_MIN_SEQLEN", "2048"))
    skip_steps = int(os.environ.get("XGEN_950_BSA_SKIP_STEPS", "0"))
    end_step = int(os.environ.get("XGEN_950_BSA_END_STEP", "-1"))
    sparsity = float(os.environ.get("XGEN_950_BSA_SPARSITY", "0.50"))
    local_radius = int(os.environ.get("XGEN_950_BSA_LOCAL_RADIUS", "1"))
    extra_prefix = int(os.environ.get("XGEN_950_BSA_PREFIX_EXTRA", "1024"))

    in_early_dense = (skip_steps > 0 and 0 <= t_idx < skip_steps)
    in_late_dense = (end_step > 0 and t_idx >= end_step)

    if (
        attn_mask is not None
        or dropout_p != 0.0
        or is_causal
        or Sq != Sk
        or H != Hk
        or Sq < min_seqlen
        or sparsity <= 0.0
        or in_early_dense
        or in_late_dense
        or query.dtype not in (torch.bfloat16, torch.float16)
    ):
        return _run_dense_fallback(query, key, value, attn_mask, dropout_p, is_causal, scale)

    L = int(used_len) if (used_len is not None and 0 < int(used_len) < Sq) else Sq
    if L < min_seqlen:
        return _run_dense_fallback(query, key, value, attn_mask, dropout_p, is_causal, scale)

    q_use = query[:, :, :L, :] if L < Sq else query
    k_use = key[:, :, :L, :] if L < Sq else key
    v_use = value[:, :, :L, :] if L < Sq else value
    attn_scale = float(scale) if scale is not None else (1.0 / math.sqrt(D))

    # Step 3: Custom Ascend C Block-Sparse M4.3 HiF8 NZ-512!
    bsa_backend = os.environ.get("XGEN_950_BSA_BACKEND", "npu_bsa").strip().lower()
    if bsa_backend == "h3_m43_bsa" and D == 128 and query.dtype == torch.bfloat16:
        out = _run_m43_bsa_512(
            q_use, k_use, v_use, L, prefix_len, extra_prefix, local_radius,
            sparsity, attn_scale, t_idx, skip_steps, cache_key_id,
        )
        if L < Sq:
            padded = torch.zeros((B, H, Sq, D), dtype=out.dtype, device=out.device)
            padded[:, :, :L, :] = out
            return padded
        return out

    # Step 2: Native CANN 9.3 BF16 Block-Sparse Attention (128x128)
    block_size = 128
    nb = (L + block_size - 1) // block_size
    max_prefix_ratio = float(os.environ.get("XGEN_950_BSA_MAX_PREFIX_RATIO", "0.15"))
    prefix_blocks = min(nb, (max(int(prefix_len), 0) + max(extra_prefix, 0) + block_size - 1) // block_size)
    if max_prefix_ratio > 0.0:
        prefix_blocks = min(prefix_blocks, max(1, int(math.floor(max_prefix_ratio * nb))))
    min_keep = min(nb, prefix_blocks + 2 * local_radius + 1)
    k_keep = min(nb, max(min_keep, int(round((1.0 - sparsity) * nb))))
    if k_keep >= nb:
        return _run_dense_fallback(query, key, value, attn_mask, dropout_p, is_causal, scale)

    mask_reuse = int(os.environ.get("XGEN_950_BSA_MASK_REUSE", "1"))
    block_mask = None
    mkey = (cache_key_id, B, H, nb)
    if mask_reuse > 1 and t_idx >= skip_steps:
        cached = _BSA_MASK_STEP_CACHE.get(mkey)
        if cached is not None and 0 < (t_idx - cached[0]) < mask_reuse:
            block_mask = cached[1]

    if block_mask is None:
        q_blk, k_blk = _compute_qk_blk128(q_use, k_use, L, nb)
        scores = torch.matmul(q_blk, k_blk.transpose(-1, -2))
        bias = _get_bsa_bias(nb, prefix_blocks, local_radius, query.device, scores.dtype)
        scores.add_(bias)

        _, topk_idx = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False)
        block_mask = torch.zeros((B, H, nb, nb), dtype=torch.int8, device=query.device)
        block_mask.scatter_(-1, topk_idx, 1)
        if mask_reuse > 1 and t_idx >= skip_steps:
            _BSA_MASK_STEP_CACHE[mkey] = (t_idx, block_mask)

    q_c = q_use if q_use.is_contiguous() else q_use.contiguous()
    k_c = k_use if k_use.is_contiguous() else k_use.contiguous()
    v_c = v_use if v_use.is_contiguous() else v_use.contiguous()
    out = torch_npu.npu_block_sparse_attention(
        q_c,
        k_c,
        v_c,
        block_mask,
        [block_size, block_size],
        q_input_layout="BNSD",
        kv_input_layout="BNSD",
        num_key_value_heads=H,
        scale_value=attn_scale,
        inner_precise=0,
    )[0]

    if L < Sq:
        padded = torch.zeros((B, H, Sq, D), dtype=out.dtype, device=out.device)
        padded[:, :, :L, :] = out
        return padded
    return out
