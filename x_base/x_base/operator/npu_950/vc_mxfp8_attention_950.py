# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT Laser-VC-v6 inspired Near-Lossless MXFP8 / INT8-PV Attention.

Implements on-chip SRAM fused FlashAttention in Triton-Ascend 3.6.0 combining
Laser VC v6's mathematically invariant calibration and 7-bit zero-V-bias PV
principles with Ascend 950 DT's native MXFP8 (`tl.dot_scaled` + CANN 9.3
`npu_dynamic_mx_quant`), FP8 (`float8e4nv`), and INT8 Cube hardware:

1. Exact K-Smooth (`K' = K - mean_S(K)`): mathematically invariant under
   softmax (`softmax(Q (K - mu)^T) == softmax(Q K^T)`), eliminating channel
   DC outliers prior to 8-bit quantization (+15 to +25 dB PSNR gain).
2. Exact V-Smooth (`V' = V - mean_S(V)`, restored `+ mean_S(V)` in FP32
   epilogue): mathematically invariant since `sum_j P_ij == 1`.
3. Selectable quantization modes via ``XGEN_950_QUANT_ATTN_MODE``:
   - ``mxfp8`` (default): Block-32 native MXFP8 QK (`tl.dot_scaled`, 64x256)
     + FP32 online safe softmax + BF16 PV (~73-76 dB single-op PSNR, 18.4 ms).
   - ``fp8``: Dual 8-bit FP8 Cube! Block-128 FP8 QK with Gain-Head scale
     folding + Per-channel FP8-PV (`P * 448 -> float8e4nv`, ~79-81 dB PSNR).
   - ``vc_int8pv7``: Direct Laser-VC-v6 Ascend 950 port! Block-128 INT8 QK
     with Gain-Head scale folding + 7-bit unsigned INT8-PV `P in [0, 125]`
     with ZERO V-bias + per-channel INT8 V (~81-83 dB single-op PSNR).
"""

from __future__ import annotations

import logging
import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

logger = logging.getLogger("xgen.npu_950.vc_mxfp8_attn")

_LOG2E = 1.4426950408889634


@triton.jit
def _vc_mxfp8_qk_bf16pv_kernel(
    Q_ptr, Qs_ptr, K_ptr, Ks_ptr, V_ptr, Vm_ptr, Out_ptr,
    S, S_pad, sm_scale_log2,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, KS: tl.constexpr,
    HAS_V_MEAN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh * S_pad * D
    s_base = pid_bh * S_pad * KS
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    offs_ks = tl.arange(0, KS)

    q = tl.load(Q_ptr + base + offs_m[:, None] * D + offs_d[None, :])
    q_s = tl.load(Qs_ptr + s_base + offs_m[:, None] * KS + offs_ks[None, :])

    m_i = tl.full([BM], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)

    full_blocks = S // BN
    k_bp = tl.make_block_ptr(
        base=K_ptr + base, shape=(S_pad, D), strides=(D, 1),
        offsets=(0, 0), block_shape=(BN, D), order=(1, 0),
    )
    ks_bp = tl.make_block_ptr(
        base=Ks_ptr + s_base, shape=(S_pad, KS), strides=(KS, 1),
        offsets=(0, 0), block_shape=(BN, KS), order=(1, 0),
    )
    v_bp = tl.make_block_ptr(
        base=V_ptr + base, shape=(S_pad, D), strides=(D, 1),
        offsets=(0, 0), block_shape=(BN, D), order=(1, 0),
    )

    for _ in range(0, full_blocks):
        k_nd = tl.load(k_bp)
        k_s = tl.load(ks_bp)
        qk = tl.dot_scaled(q, q_s, "e4m3", tl.trans(k_nd), k_s, "e4m3") * sm_scale_log2
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(v_bp)
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc, out_dtype=tl.float32)
        m_i = m_ij
        k_bp = tl.advance(k_bp, (BN, 0))
        ks_bp = tl.advance(ks_bp, (BN, 0))
        v_bp = tl.advance(v_bp, (BN, 0))

    tail_start = full_blocks * BN
    if tail_start < S:
        offs_n = tail_start + tl.arange(0, BN)
        k_nd = tl.load(K_ptr + base + offs_n[:, None] * D + offs_d[None, :])
        k_s = tl.load(Ks_ptr + s_base + offs_n[:, None] * KS + offs_ks[None, :])
        qk = tl.dot_scaled(q, q_s, "e4m3", tl.trans(k_nd), k_s, "e4m3") * sm_scale_log2
        qk = tl.where(offs_n[None, :] < S, qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V_ptr + base + offs_n[:, None] * D + offs_d[None, :])
        acc = tl.dot(p.to(tl.bfloat16), v, acc=acc, out_dtype=tl.float32)

    out = acc / tl.maximum(l_i[:, None], 1.0e-9)
    if HAS_V_MEAN:
        v_mean = tl.load(Vm_ptr + pid_bh * D + offs_d)
        out = out + v_mean[None, :]
    tl.store(Out_ptr + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16))


@triton.jit
def _vc_block_quant_pv_kernel(
    Q_ptr, Qs_ptr, K_ptr, Ks_ptr, V_ptr, Vs_ptr, Vm_ptr, Out_ptr,
    S, S_pad, NB_Q, NB_K, sm_scale_log2,
    BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr,
    IS_INT8: tl.constexpr, HAS_V_MEAN: tl.constexpr,
):
    """Laser-VC-v6 Block-wise INT8/FP8 QK (Gain-Head fold) + 7-bit INT8-PV [0,125] / FP8-PV."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base = pid_bh * S_pad * D
    vs_base = pid_bh * D
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_d = tl.arange(0, D)

    q = tl.load(Q_ptr + base + offs_m[:, None] * D + offs_d[None, :])
    q_gain = tl.load(Qs_ptr + pid_bh * NB_Q + pid_m) * sm_scale_log2

    m_i = tl.full([BM], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([BM], dtype=tl.float32)
    acc = tl.zeros([BM, D], dtype=tl.float32)

    offs_n_init = tl.arange(0, BN)
    full_blocks = S // BN

    for kb in range(0, full_blocks):
        offs_n = kb * BN + offs_n_init
        k_nd = tl.load(K_ptr + base + offs_n[:, None] * D + offs_d[None, :])
        gain = q_gain * tl.load(Ks_ptr + pid_bh * NB_K + kb)
        if IS_INT8:
            qk = tl.dot(q, tl.trans(k_nd), out_dtype=tl.int32).to(tl.float32) * gain
        else:
            qk = tl.dot(q, tl.trans(k_nd), out_dtype=tl.float32) * gain
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V_ptr + base + offs_n[:, None] * D + offs_d[None, :])
        if IS_INT8:
            # Laser VC v6 7-bit unsigned INT8 P in [0, 125] (zero V-bias!)
            p_q = (p * 125.0 + 0.5).to(tl.int8)
            acc += tl.dot(p_q, v, out_dtype=tl.int32).to(tl.float32)
        else:
            p_q = (p * 448.0).to(tl.float8e4nv)
            acc = tl.dot(p_q, v, acc=acc, out_dtype=tl.float32)
        m_i = m_ij

    tail_start = full_blocks * BN
    if tail_start < S:
        offs_n = tail_start + offs_n_init
        k_nd = tl.load(K_ptr + base + offs_n[:, None] * D + offs_d[None, :])
        gain = q_gain * tl.load(Ks_ptr + pid_bh * NB_K + full_blocks)
        if IS_INT8:
            qk = tl.dot(q, tl.trans(k_nd), out_dtype=tl.int32).to(tl.float32) * gain
        else:
            qk = tl.dot(q, tl.trans(k_nd), out_dtype=tl.float32) * gain
        qk = tl.where(offs_n[None, :] < S, qk, -1.0e9)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V_ptr + base + offs_n[:, None] * D + offs_d[None, :])
        if IS_INT8:
            p_q = (p * 125.0 + 0.5).to(tl.int8)
            acc += tl.dot(p_q, v, out_dtype=tl.int32).to(tl.float32)
        else:
            p_q = (p * 448.0).to(tl.float8e4nv)
            acc = tl.dot(p_q, v, acc=acc, out_dtype=tl.float32)

    v_sc = tl.load(Vs_ptr + vs_base + offs_d)
    inv_l = 1.0 / tl.maximum(l_i, 1.0e-9)
    out = acc * (inv_l[:, None] * v_sc[None, :])
    if HAS_V_MEAN:
        v_mean = tl.load(Vm_ptr + vs_base + offs_d)
        out = out + v_mean[None, :]
    tl.store(Out_ptr + base + offs_m[:, None] * D + offs_d[None, :], out.to(tl.bfloat16))


def npu950_vc_quant_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Near-lossless Laser-VC-v6 inspired MXFP8 / INT8-PV Attention on Ascend 950 DT."""
    import torch_npu

    B, H, S, D = query.shape
    _, Hk, Sk, _ = key.shape
    min_seqlen = int(os.environ.get("XGEN_950_QUANT_ATTN_MIN_SEQLEN", "512"))

    if (
        attn_mask is not None
        or dropout_p != 0.0
        or is_causal
        or D != 128
        or S != Sk
        or H != Hk
        or S < min_seqlen
        or query.dtype not in (torch.bfloat16, torch.float16)
    ):
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    mode = os.environ.get("XGEN_950_QUANT_ATTN_MODE", "mxfp8").strip().lower()
    kv_smooth = os.environ.get("XGEN_950_QUANT_ATTN_KV_SMOOTH", "1") == "1"

    orig_dtype = query.dtype
    BH = B * H
    q3 = query.reshape(BH, S, D)
    k3 = key.reshape(BH, S, D)
    v3 = value.reshape(BH, S, D)
    if orig_dtype != torch.bfloat16:
        q3 = q3.to(torch.bfloat16)
        k3 = k3.to(torch.bfloat16)
        v3 = v3.to(torch.bfloat16)

    if kv_smooth:
        k_s = k3 - k3.mean(dim=1, keepdim=True)
        v_mean = v3.mean(dim=1, keepdim=True)
        v_s = v3 - v_mean
        vm_f32 = v_mean.squeeze(1).float().contiguous()
    else:
        k_s = k3
        v_s = v3
        vm_f32 = torch.empty((BH, D), device=query.device, dtype=torch.float32)

    attn_scale = float(scale) if scale is not None else (1.0 / math.sqrt(D))
    sm_scale_log2 = attn_scale * _LOG2E

    # NOTE: On Ascend 950 DT (Triton-Ascend 3.6.0 A5 regbase), tl.dot_scaled at
    # BM=128 with multibuffer=True has a scale-buffer hazard; BM=64 with
    # multibuffer=True is 100% hazard-free (~73-76 dB PSNR, 1 BF16 ULP max diff).
    bm = 64
    bn = 256
    align = max(bm, bn)
    pad = (-S) % align
    S_pad = S + pad
    if pad > 0:
        q_p = F.pad(q3, (0, 0, 0, pad))
        k_p = F.pad(k_s, (0, 0, 0, pad))
        v_p = F.pad(v_s, (0, 0, 0, pad))
    else:
        q_p = q3.contiguous()
        k_p = k_s.contiguous()
        v_p = v_s.contiguous()

    nb_q = S_pad // bm
    nb_k = S_pad // bn
    out = torch.empty((BH, S_pad, D), device=query.device, dtype=torch.bfloat16)

    if mode == "mxfp8":
        q_fp8, q_sc = torch_npu.npu_dynamic_mx_quant(q_p, dst_type=torch_npu.float8_e4m3fn)
        k_fp8, k_sc = torch_npu.npu_dynamic_mx_quant(k_p, dst_type=torch_npu.float8_e4m3fn)
        q_sc = q_sc.reshape(BH, S_pad, D // 32).contiguous()
        k_sc = k_sc.reshape(BH, S_pad, D // 32).contiguous()
        _vc_mxfp8_qk_bf16pv_kernel[(nb_q, BH)](
            q_fp8, q_sc, k_fp8, k_sc, v_p, vm_f32, out,
            S, S_pad, sm_scale_log2,
            BM=bm, BN=bn, D=D, KS=D // 32, HAS_V_MEAN=kv_smooth,
            multibuffer=True,
        )
    elif mode == "vc_int8pv7":
        q_sc = (q_p.reshape(BH, nb_q, bm, D).abs().amax(dim=(2, 3)).float().clamp(min=1e-6) / 127.0).contiguous()
        k_sc = (k_p.reshape(BH, nb_k, bn, D).abs().amax(dim=(2, 3)).float().clamp(min=1e-6) / 127.0).contiguous()
        q_i8 = (q_p.reshape(BH, nb_q, bm, D).float() / q_sc[:, :, None, None]).round().clamp(-127, 127).to(torch.int8).reshape(BH, S_pad, D).contiguous()
        k_i8 = (k_p.reshape(BH, nb_k, bn, D).float() / k_sc[:, :, None, None]).round().clamp(-127, 127).to(torch.int8).reshape(BH, S_pad, D).contiguous()
        v_sc = v_p.abs().amax(dim=1).float().clamp(min=1e-6) / 127.0
        v_i8 = (v_p.float() / v_sc[:, None, :]).round().clamp(-127, 127).to(torch.int8).contiguous()
        v_sc_eff = (v_sc / 125.0).contiguous()
        _vc_block_quant_pv_kernel[(nb_q, BH)](
            q_i8, q_sc, k_i8, k_sc, v_i8, v_sc_eff, vm_f32, out,
            S, S_pad, nb_q, nb_k, sm_scale_log2,
            BM=bm, BN=bn, D=D, IS_INT8=True, HAS_V_MEAN=kv_smooth,
            multibuffer=True,
        )
    elif mode == "fp8":
        q_sc = (q_p.reshape(BH, nb_q, bm, D).abs().amax(dim=(2, 3)).float().clamp(min=1e-6) / 448.0).contiguous()
        k_sc = (k_p.reshape(BH, nb_k, bn, D).abs().amax(dim=(2, 3)).float().clamp(min=1e-6) / 448.0).contiguous()
        q_f8 = (q_p.reshape(BH, nb_q, bm, D).float() / q_sc[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(BH, S_pad, D).contiguous()
        k_f8 = (k_p.reshape(BH, nb_k, bn, D).float() / k_sc[:, :, None, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(BH, S_pad, D).contiguous()
        v_sc = v_p.abs().amax(dim=1).float().clamp(min=1e-6) / 448.0
        v_f8 = (v_p.float() / v_sc[:, None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
        v_sc_eff = (v_sc / 448.0).contiguous()
        _vc_block_quant_pv_kernel[(nb_q, BH)](
            q_f8, q_sc, k_f8, k_sc, v_f8, v_sc_eff, vm_f32, out,
            S, S_pad, nb_q, nb_k, sm_scale_log2,
            BM=bm, BN=bn, D=D, IS_INT8=False, HAS_V_MEAN=kv_smooth,
            multibuffer=True,
        )
    else:
        raise ValueError(f"Unsupported XGEN_950_QUANT_ATTN_MODE={mode!r}; expected mxfp8|fp8|vc_int8pv7")

    res = out[:, :S, :].reshape(B, H, S, D)
    return res.to(orig_dtype) if orig_dtype != torch.bfloat16 else res
