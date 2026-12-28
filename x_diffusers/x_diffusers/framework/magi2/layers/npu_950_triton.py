# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT (A5 / dav-3510) 64-AIV persistent Triton-Ascend kernels for MAGI-2.

Implements four high-ROI fused kernels tailored for Ascend 950 DT's 64 AIVs & 248 KiB UB:
  1. ``try_fused_qkv_norm_rope_950``: QKV inverse_permute + FP32 QK-RMSNorm (Dekker) + Partial-RoPE(96) + V reorder
  2. ``try_swiglu7_{split,pair,interleaved}_950``: clamped SwiGLU7 with int64 indexing (safe for 540p >2.1B elems)
  3. ``try_mhc_post_residual_950`` & ``try_mhc_mix_950``: 20-iter Sinkhorn-Knopp + 4-stream hyper-connection mix
  4. ``try_moe_router_topk_950``: single-pass sigmoid + EMA bias + top-6 + L1-norm (256 experts = 4 VRegs)

All kernels fail closed (return ``None``) on unsupported devices, layouts, or deterministic mode.
"""

from __future__ import annotations

import logging
import math

import torch

from ..common_layers import ModalityDispatcher
from ..runtime_950 import get_ascend_num_aiv, is_ascend_950

logger = logging.getLogger("xgen.magi2.triton950")

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_cann = getattr(getattr(tl, "extra", None), "cann", None) if HAS_TRITON else None
_extension = getattr(_cann, "extension", None)
_extract_slice = getattr(_extension, "extract_slice", None)
_insert_slice = getattr(_extension, "insert_slice", None)

_FAILED_KERNELS: set[str] = set()


def _has_ascend_triton() -> bool:
    if not HAS_TRITON:
        return False
    backends = getattr(getattr(triton, "backends", None), "backends", {})
    return "ascend" in backends


def _has_cann_slice_intrinsics() -> bool:
    return _has_ascend_triton() and _extract_slice is not None and _insert_slice is not None


def _can_run_950_triton(tensor: torch.Tensor, kernel_name: str) -> bool:
    if (
        kernel_name in _FAILED_KERNELS
        or not _has_ascend_triton()
        or tensor.device.type != "npu"
        or torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or not is_ascend_950(tensor.device)
    ):
        return False
    return True


if HAS_TRITON:
    # =========================================================================
    # 1. Persistent 64-AIV QKV inverse_permute + FP32 QK-RMSNorm + RoPE(96) + V
    # =========================================================================

    @triton.jit
    def _dekker_residual(a, b, c):
        ah = ((a.to(tl.int32, bitcast=True) + 2048) & -4096).to(tl.float32, bitcast=True)
        bh = ((b.to(tl.int32, bitcast=True) + 2048) & -4096).to(tl.float32, bitcast=True)
        al = a - ah
        bl = b - bh
        return (((ah * bh - c) + ah * bl) + al * bh) + al * bl

    @triton.jit
    def _norm_rotate_24x128(x_ptr, w_ptr, y_ptr, sin, cos, eps: tl.constexpr):
        d = tl.arange(0, 128)
        offsets = tl.arange(0, 24)[:, None] * 128 + d[None, :]
        x = tl.load(x_ptr + offsets).to(tl.float32)
        gamma = tl.load(w_ptr + d).to(tl.float32) + 1.0
        s = tl.sum(x * x, axis=1) / 128.0 + eps
        r = 1.0 / s
        y0 = tl.sqrt(r)
        sigma = -0.5 * _dekker_residual(s, r, tl.full((24,), 1.0, tl.float32))
        tau = _dekker_residual(y0, y0, r)
        inv = y0 + y0 * (sigma - 0.5 * s * tau)
        z = (x * inv[:, None]) * gamma[None, :]
        a = _extract_slice(z, offsets=(0, 0), sizes=(24, 48), strides=(1, 1))
        b = _extract_slice(z, offsets=(0, 48), sizes=(24, 48), strides=(1, 1))
        lo = a * cos[None, :] - b * sin[None, :]
        hi = b * cos[None, :] + a * sin[None, :]
        y = _insert_slice(z, lo, offsets=(0, 0), sizes=(24, 48), strides=(1, 1))
        y = _insert_slice(y, hi, offsets=(0, 48), sizes=(24, 48), strides=(1, 1))
        tl.store(y_ptr + offsets, y.to(tl.bfloat16))

    @triton.jit
    def _magi2_norm_rope_persistent_kernel(
        x_ptr,
        wq_ptr,
        wk_ptr,
        rope_ptr,
        inv_ptr,
        mods_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        num_tokens,
        num_progs,
        multi: tl.constexpr,
        eps: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, 48)
        vi = tl.arange(0, 3072)
        t = pid
        while t < num_tokens:
            src = tl.load(inv_ptr + t).to(tl.int64)
            src = tl.where((src >= 0) & (src < num_tokens), src, 0)
            m = 0
            if multi:
                m = tl.load(mods_ptr + t).to(tl.int32)
                m = tl.where((m >= 0) & (m < 3), m, 0)
            sin = tl.load(rope_ptr + t * 96 + j)
            cos = tl.load(rope_ptr + t * 96 + 48 + j)
            x = x_ptr + src * 9216
            _norm_rotate_24x128(x, wq_ptr + m * 128, q_ptr + t * 3072, sin, cos, eps)
            _norm_rotate_24x128(x + 3072, wk_ptr + m * 128, k_ptr + t * 3072, sin, cos, eps)
            tl.store(v_ptr + t * 3072 + vi, tl.load(x + 6144 + vi))
            t += num_progs

    # =========================================================================
    # 2. Persistent 64-AIV SwiGLU7 (split-halves, pair, interleaved; int64 safe!)
    # =========================================================================

    @triton.jit
    def _swiglu7_split_persistent_kernel(
        gate_up_ptr,
        out_ptr,
        num_rows,
        inter_size: tl.constexpr,
        num_progs,
        alpha: tl.constexpr,
        limit: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        total_row_blocks = (num_rows + BLOCK_M - 1) // BLOCK_M
        r_offs = tl.arange(0, BLOCK_M).to(tl.int64)
        c_offs = tl.arange(0, BLOCK_N).to(tl.int64)
        stride_in = 2 * inter_size
        rb = pid
        while rb < total_row_blocks:
            rows = rb * BLOCK_M + r_offs
            rmask = rows < num_rows
            in_base = rows[:, None] * stride_in
            out_base = rows[:, None] * inter_size
            col_off = 0
            while col_off < inter_size:
                cols = col_off + c_offs
                mask = rmask[:, None] & (cols[None, :] < inter_size)
                g = tl.load(gate_up_ptr + in_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                u = tl.load(gate_up_ptr + in_base + inter_size + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                g = tl.where(g > limit, limit, g)
                u = tl.where(u < -limit, -limit, tl.where(u > limit, limit, u))
                res = g * tl.sigmoid(alpha * g) * (u + 1.0)
                tl.store(out_ptr + out_base + cols[None, :], res.to(out_ptr.dtype.element_ty), mask=mask)
                col_off += BLOCK_N
            rb += num_progs

    @triton.jit
    def _swiglu7_pair_persistent_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        numel,
        num_progs,
        alpha: tl.constexpr,
        limit: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        total_tiles = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        offs_base = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        tile = pid
        while tile < total_tiles:
            idx = tile * BLOCK_SIZE + offs_base
            mask = idx < numel
            g = tl.load(gate_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(up_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            g = tl.where(g > limit, limit, g)
            u = tl.where(u < -limit, -limit, tl.where(u > limit, limit, u))
            res = g * tl.sigmoid(alpha * g) * (u + 1.0)
            tl.store(out_ptr + idx, res, mask=mask)
            tile += num_progs

    @triton.jit
    def _swiglu7_interleaved_persistent_kernel(
        x_ptr,
        out_ptr,
        numel,
        num_progs,
        alpha: tl.constexpr,
        limit: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        total_tiles = (numel + BLOCK_SIZE - 1) // BLOCK_SIZE
        offs_base = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        tile = pid
        while tile < total_tiles:
            idx = tile * BLOCK_SIZE + offs_base
            mask = idx < numel
            g = tl.load(x_ptr + 2 * idx, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(x_ptr + 2 * idx + 1, mask=mask, other=0.0).to(tl.float32)
            g = tl.where(g > limit, limit, g)
            u = tl.where(u < -limit, -limit, tl.where(u > limit, limit, u))
            res = g * tl.sigmoid(alpha * g) * (u + 1.0)
            tl.store(out_ptr + idx, res, mask=mask)
            tile += num_progs

    # =========================================================================
    # 3. Persistent 64-AIV mHC (20-iter Sinkhorn-Knopp & 4-stream Mix)
    # =========================================================================

    @triton.jit
    def _mhc_post_residual_persistent_kernel(
        post_ptr,
        residual_ptr,
        alpha_post_ptr,
        bias_post_ptr,
        alpha_residual_ptr,
        bias_residual_ptr,
        post_out_ptr,
        residual_out_ptr,
        num_tokens,
        post_stride,
        residual_stride,
        num_progs,
        scale,
        epsilon,
        iterations: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        idx = tl.arange(0, 4)
        mat_offs = idx[:, None] * 4 + idx[None, :]
        ap = tl.load(alpha_post_ptr)
        bp = tl.load(bias_post_ptr + idx)
        ar = tl.load(alpha_residual_ptr)
        br = tl.load(bias_residual_ptr + mat_offs)

        while tok < num_tokens:
            post = tl.load(post_ptr + tok * post_stride + idx)
            post = 2.0 * tl.sigmoid(ap * scale * post + bp)

            matrix = tl.load(residual_ptr + tok * residual_stride + mat_offs)
            matrix = ar * scale * matrix + br
            has_nan = tl.sum(tl.sum((matrix != matrix).to(tl.int32), axis=0), axis=0) != 0
            maximum = tl.max(tl.max(matrix, axis=0), axis=0)
            maximum = tl.where(has_nan, float("nan"), maximum)
            matrix = tl.exp(matrix - maximum)
            for _ in tl.static_range(iterations):
                matrix = matrix / (tl.sum(matrix, axis=0)[None, :] + epsilon)
                matrix = matrix / (tl.sum(matrix, axis=1)[:, None] + epsilon)

            tl.store(post_out_ptr + tok * 4 + idx, post)
            tl.store(residual_out_ptr + tok * 16 + mat_offs, matrix)
            tok += num_progs

    @triton.jit
    def _mhc_mix_persistent_kernel(
        streams_ptr,
        branch_ptr,
        post_ptr,
        matrix_ptr,
        out_ptr,
        num_tokens,
        hidden,
        num_progs,
        BLOCK_C: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        stream_ids = tl.arange(0, 4)
        c_offs = tl.arange(0, BLOCK_C)
        while tok < num_tokens:
            post = tl.load(post_ptr + tok * 4 + stream_ids).to(tl.float32)
            # Load all 4x4 residual weights once per token
            w0 = tl.load(matrix_ptr + tok * 16 + stream_ids * 4 + 0).to(tl.float32)
            w1 = tl.load(matrix_ptr + tok * 16 + stream_ids * 4 + 1).to(tl.float32)
            w2 = tl.load(matrix_ptr + tok * 16 + stream_ids * 4 + 2).to(tl.float32)
            w3 = tl.load(matrix_ptr + tok * 16 + stream_ids * 4 + 3).to(tl.float32)
            c_base = 0
            while c_base < hidden:
                ch = c_base + c_offs
                valid = ch < hidden
                x0 = tl.load(streams_ptr + (tok * 4 + 0) * hidden + ch, mask=valid, other=0.0).to(tl.float32)
                x1 = tl.load(streams_ptr + (tok * 4 + 1) * hidden + ch, mask=valid, other=0.0).to(tl.float32)
                x2 = tl.load(streams_ptr + (tok * 4 + 2) * hidden + ch, mask=valid, other=0.0).to(tl.float32)
                x3 = tl.load(streams_ptr + (tok * 4 + 3) * hidden + ch, mask=valid, other=0.0).to(tl.float32)
                mixed = (
                    w0[:, None] * x0[None, :]
                    + w1[:, None] * x1[None, :]
                    + w2[:, None] * x2[None, :]
                    + w3[:, None] * x3[None, :]
                )
                br = tl.load(branch_ptr + tok * hidden + ch, mask=valid, other=0.0).to(tl.float32)
                br_scaled = post[:, None] * br[None, :]
                mixed = mixed.to(out_ptr.dtype.element_ty).to(tl.float32)
                br_scaled = br_scaled.to(out_ptr.dtype.element_ty).to(tl.float32)
                tl.store(
                    out_ptr + (tok * 4 + stream_ids[:, None]) * hidden + ch[None, :],
                    mixed + br_scaled,
                    mask=valid[None, :],
                )
                c_base += BLOCK_C
            tok += num_progs

    # =========================================================================
    # 4. Persistent 64-AIV MoE Top-K Sigmoid + EMA Bias + L1-Norm Router
    #    (256 experts fits in 4 x 256B FP32 VRegs on Ascend 950 DT!)
    # =========================================================================

    @triton.jit
    def _moe_router_topk_persistent_kernel(
        logits_ptr,
        bias_ptr,
        probs_ptr,
        indices_ptr,
        total_rows,
        num_tokens,
        stride_h,
        stride_s,
        num_progs,
        top_k: tl.constexpr,
        top_k_pad: tl.constexpr,
        num_experts: tl.constexpr,
        experts_pad: tl.constexpr,
        has_bias: tl.constexpr,
        route_norm: tl.constexpr,
        norm_eps: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        e_offs = tl.arange(0, experts_pad)
        e_mask = e_offs < num_experts
        k_offs = tl.arange(0, top_k_pad)
        while row < total_rows:
            head = row // num_tokens
            tok = row % num_tokens
            base = head * stride_h + tok * stride_s
            logits = tl.load(logits_ptr + base + e_offs, mask=e_mask, other=0.0).to(tl.float32)
            scores = tl.sigmoid(logits)
            if has_bias:
                bias = tl.load(bias_ptr + head * num_experts + e_offs, mask=e_mask, other=0.0).to(tl.float32)
                sel = scores + bias
            else:
                sel = scores
            sel = tl.where(e_mask, sel, float("-inf"))

            topk_p = tl.zeros((top_k_pad,), dtype=tl.float32)
            topk_i = tl.zeros((top_k_pad,), dtype=tl.int32)
            l1 = 0.0
            for r in tl.static_range(top_k):
                best_val = tl.max(sel, axis=0)
                best_id = tl.min(tl.where(sel == best_val, e_offs, experts_pad), axis=0)
                picked = e_offs == best_id
                prob = tl.sum(tl.where(picked, scores, 0.0), axis=0)
                is_r = k_offs == r
                topk_p = tl.where(is_r, prob, topk_p)
                topk_i = tl.where(is_r, best_id.to(tl.int32), topk_i)
                sel = tl.where(picked, float("-inf"), sel)
                l1 += tl.abs(prob)
            if route_norm:
                denom = tl.maximum(l1, norm_eps)
                topk_p = topk_p / denom
            out_base = row * top_k
            k_mask = k_offs < top_k
            tl.store(probs_ptr + out_base + k_offs, topk_p, mask=k_mask)
            tl.store(indices_ptr + out_base + k_offs, topk_i.to(tl.int64), mask=k_mask)
            row += num_progs


# ---------------------------------------------------------------------------
# Python launch wrappers with safe fail-closed fallbacks
# ---------------------------------------------------------------------------

def try_fused_qkv_norm_rope_950(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    dispatcher: ModalityDispatcher,
    q_norm,
    k_norm,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if not _can_run_950_triton(qkv, "norm_rope") or not _has_cann_slice_intrinsics():
        return None
    import torch_npu

    inv, mods = dispatcher.inv_permute_mapping, dispatcher.modality_mapping
    wq, wk = q_norm.weight, k_norm.weight
    n = qkv.size(0)
    if not (
        n > 0
        and qkv.ndim == 2
        and qkv.shape == (n, 9216)
        and qkv.dtype == dtype == torch.bfloat16
        and rope.shape == (n, 96)
        and rope.dtype == wq.dtype == wk.dtype == torch.float32
        and inv.shape == mods.shape == (n,)
        and inv.dtype in (torch.int32, torch.int64)
        and mods.dtype in (torch.int32, torch.int64)
        and dispatcher.num_modalities == 3
        and q_norm.num_patterns == k_norm.num_patterns == 1
        and q_norm.dim == k_norm.dim == 128
        and q_norm.out_dtype == k_norm.out_dtype == torch.float32
        and q_norm.num_modality == k_norm.num_modality in (1, 3)
        and q_norm.eps == k_norm.eps
        and math.isfinite(q_norm.eps)
        and q_norm.eps > 0
        and all(
            t.device == qkv.device and t.is_contiguous() and torch_npu.get_npu_format(t) == 2
            for t in (qkv, rope, inv, mods, wq, wk)
        )
    ):
        return None

    num_progs = min(n, get_ascend_num_aiv(64))
    q, k, v = (qkv.new_empty((n, 24, 128)) for _ in range(3))
    try:
        with torch.npu.device(qkv.device):
            _magi2_norm_rope_persistent_kernel[(num_progs,)](
                qkv, wq, wk, rope, inv, mods, q, k, v, n, num_progs, q_norm.num_modality == 3, q_norm.eps
            )
        return q, k, v
    except Exception as exc:
        logger.warning("950DT fused QKV norm+rope failed, falling back to CANN path: %r", exc)
        _FAILED_KERNELS.add("norm_rope")
        return None


def try_swiglu7_split_950(
    gate_up: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor | None:
    if not _can_run_950_triton(gate_up, "swiglu7_split"):
        return None
    if gate_up.ndim < 2 or gate_up.shape[-1] % 2 != 0 or not gate_up.is_contiguous():
        return None
    if gate_up.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    inter = gate_up.shape[-1] // 2
    rows = gate_up.numel() // gate_up.shape[-1]
    if rows == 0:
        return gate_up.new_empty((*gate_up.shape[:-1], inter))
    out = gate_up.new_empty((*gate_up.shape[:-1], inter))
    if inter == 1280:
        block_m, block_n = 8, 1280
    elif inter >= 1024:
        block_m, block_n = 8, 1024
    else:
        block_m, block_n = 8, triton.next_power_of_2(inter)
    total_rb = (rows + block_m - 1) // block_m
    num_progs = min(total_rb, get_ascend_num_aiv(64))
    try:
        with torch.npu.device(gate_up.device):
            _swiglu7_split_persistent_kernel[(num_progs,)](
                gate_up, out, rows, inter, num_progs, alpha, limit, BLOCK_M=block_m, BLOCK_N=block_n
            )
        return out
    except Exception as exc:
        logger.warning("950DT fused swiglu7_split failed, falling back to native: %r", exc)
        _FAILED_KERNELS.add("swiglu7_split")
        return None


def try_swiglu7_pair_950(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor | None:
    if not _can_run_950_triton(gate, "swiglu7_pair"):
        return None
    if gate.shape != up.shape or gate.dtype != up.dtype or not (gate.is_contiguous() and up.is_contiguous()):
        return None
    numel = gate.numel()
    out = torch.empty_like(gate)
    if numel == 0:
        return out
    block = 2048
    num_progs = min((numel + block - 1) // block, get_ascend_num_aiv(64))
    try:
        with torch.npu.device(gate.device):
            _swiglu7_pair_persistent_kernel[(num_progs,)](
                gate, up, out, numel, num_progs, alpha, limit, BLOCK_SIZE=block
            )
        return out
    except Exception as exc:
        logger.warning("950DT fused swiglu7_pair failed, falling back to native: %r", exc)
        _FAILED_KERNELS.add("swiglu7_pair")
        return None


def try_swiglu7_interleaved_950(
    x: torch.Tensor,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    if not _can_run_950_triton(x, "swiglu7_interleaved"):
        return None
    target = x.dtype if out_dtype is None else out_dtype
    if x.ndim == 0 or x.shape[-1] % 2 != 0 or not x.is_contiguous():
        return None
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    out = torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=target)
    numel = out.numel()
    if numel == 0:
        return out
    block = 1024
    num_progs = min((numel + block - 1) // block, get_ascend_num_aiv(64))
    try:
        with torch.npu.device(x.device):
            _swiglu7_interleaved_persistent_kernel[(num_progs,)](
                x, out, numel, num_progs, alpha, limit, BLOCK_SIZE=block
            )
        return out
    except Exception as exc:
        logger.warning("950DT fused swiglu7_interleaved failed, falling back to native: %r", exc)
        _FAILED_KERNELS.add("swiglu7_interleaved")
        return None


def try_mhc_post_residual_950(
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
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _can_run_950_triton(post_logits, "mhc_post_residual"):
        return None
    tensors = (post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual)
    if not (
        post_logits.ndim == 2
        and post_logits.shape[1] == 4
        and residual_logits.shape == (post_logits.shape[0], 4, 4)
        and post_logits.stride(1) == 1
        and residual_logits.stride()[1:] == (4, 1)
        and all(t.dtype == torch.float32 and t.device == post_logits.device for t in tensors)
        and all(t.is_contiguous() for t in tensors[2:])
        and out_dtype in (torch.float32, torch.bfloat16, torch.float16)
        and 0 <= iterations <= 64
    ):
        return None
    tokens = post_logits.shape[0]
    post_out = torch.empty((tokens, 4), device=post_logits.device, dtype=out_dtype)
    res_out = torch.empty((tokens, 4, 4), device=post_logits.device, dtype=out_dtype)
    if tokens == 0:
        return post_out, res_out
    num_progs = min(tokens, get_ascend_num_aiv(64))
    try:
        with torch.npu.device(post_logits.device):
            _mhc_post_residual_persistent_kernel[(num_progs,)](
                *tensors,
                post_out,
                res_out,
                tokens,
                post_logits.stride(0),
                residual_logits.stride(0),
                num_progs,
                float(scale),
                float(epsilon),
                iterations=iterations,
            )
        return post_out, res_out
    except Exception as exc:
        logger.warning("950DT fused mhc_post_residual failed, falling back to native: %r", exc)
        _FAILED_KERNELS.add("mhc_post_residual")
        return None


def try_mhc_mix_950(
    streams: torch.Tensor,
    branch_output: torch.Tensor,
    post_coefficients: torch.Tensor,
    residual_matrix: torch.Tensor,
) -> torch.Tensor | None:
    if not _can_run_950_triton(streams, "mhc_mix"):
        return None
    tensors = (streams, branch_output, post_coefficients, residual_matrix)
    if not (
        streams.ndim == 3
        and streams.shape[1] == 4
        and branch_output.shape == (streams.shape[0], streams.shape[2])
        and post_coefficients.shape == (streams.shape[0], 4)
        and residual_matrix.shape == (streams.shape[0], 4, 4)
        and all(t.is_contiguous() and t.device == streams.device and t.dtype == streams.dtype for t in tensors)
        and streams.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return None
    tokens, _, hidden = streams.shape
    out = torch.empty_like(streams)
    if tokens == 0:
        return out
    num_progs = min(tokens, get_ascend_num_aiv(64))
    block_c = 1024 if hidden >= 1024 else triton.next_power_of_2(hidden)
    try:
        with torch.npu.device(streams.device):
            _mhc_mix_persistent_kernel[(num_progs,)](
                *tensors, out, tokens, hidden, num_progs, BLOCK_C=block_c
            )
        return out
    except Exception as exc:
        logger.warning("950DT fused mhc_mix failed, falling back to native: %r", exc)
        _FAILED_KERNELS.add("mhc_mix")
        return None


def try_moe_router_topk_950(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    score_func: str = "sigmoid",
    expert_bias: torch.Tensor | None = None,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _can_run_950_triton(router_logits, "moe_router") or score_func != "sigmoid":
        return None
    if router_logits.ndim != 3 or router_logits.dtype != torch.float32 or router_logits.stride(-1) != 1:
        return None
    heads, num_tokens, num_experts = router_logits.shape
    if num_tokens == 0 or triton.next_power_of_2(num_experts) > 1024:
        return None
    bias_dense = None
    if expert_bias is not None:
        bias_dense = expert_bias.view(heads, -1).expand(heads, num_experts).to(torch.float32).contiguous()
    probs = torch.empty((heads, num_tokens, top_k), device=router_logits.device, dtype=torch.float32)
    indices = torch.empty((heads, num_tokens, top_k), device=router_logits.device, dtype=torch.int64)
    total_rows = heads * num_tokens
    num_progs = min(total_rows, get_ascend_num_aiv(64))
    try:
        with torch.npu.device(router_logits.device):
            _moe_router_topk_persistent_kernel[(num_progs,)](
                router_logits,
                bias_dense if bias_dense is not None else router_logits,
                probs,
                indices,
                total_rows,
                num_tokens,
                router_logits.stride(0),
                router_logits.stride(1),
                num_progs,
                top_k=top_k,
                top_k_pad=triton.next_power_of_2(top_k),
                num_experts=num_experts,
                experts_pad=triton.next_power_of_2(num_experts),
                has_bias=bias_dense is not None,
                route_norm=route_norm,
                norm_eps=norm_eps,
            )
        return probs, indices
    except Exception as exc:
        logger.warning("950DT fused MoE router failed, falling back to native: %r", exc)
        _FAILED_KERNELS.add("moe_router")
        return None
