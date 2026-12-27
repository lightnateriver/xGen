# SPDX-License-Identifier: Apache-2.0
"""Opt-in Ascend C (dav-3510 1:2 MIX Cube->UB) H3 Attention bridge for xGen.

Keeps xGen core untouched: only activated when ``--atten npu_fa`` is paired with
``XGEN_950_FA_MODE`` in:
  - ``h3_bf16``        : M1 Pure BF16 1:2 MIX Cube->UB (mode=0, 12.46 ms / 415 TF/s, 240 dB bit-exact)
  - ``h3_bf16_pf``     : M1 Pure BF16 HIGH_PERFORMANCE (mode=1)
  - ``h3_fp8``         : M3/M4 Dual FP8 E4M3 + FP32 DN Softmax (qmax=448, pScale=256, 9.21 ms / 562 TF/s)
  - ``h3_fp8_f16sm``   : M4.1 Dual FP8 E4M3 + FP16 Max/ExpSub (qmax=448, pScale=256, 8.84 ms / 586 TF/s)
  - ``h3_hif8_f16sm``  : M4.1 Dual HiFP8 + 128-wide FP16 DN Softmax (qmax=16, pScale=16, 8.75 ms / 592 TF/s)
  - ``h3_hif8_nz512``  : M4.2 Dual HiFP8 + NZ-512 (qmax=16, pScale=16, v_block=512, 7.05 ms / 734 TF/s, 34.62 dB)
  - ``h3_m5_mxfp4_qk`` : M5.3 MXFP4_E2M1 UOS QK x HiFP8 PV + 1-Blk Prefix-HiFP8 + Spec 1-Pass (6.66 ms / 778 TF/s, 27.18 dB)
  - ``h3_m6_dual_mxfp4``: M6 Dual MXFP4_E2M1 + 1-Blk Prefix-HiFP8 + Zero-VSELR + Spec 1-Pass (5.95-6.19 ms / 837-874 TF/s, 24.62 dB)

Optional env vars:
  - ``XGEN_950_H3_ATTN_SO_DIR``      : Override directory containing built ``h3_fa_*_ext*.so``.
  - ``XGEN_950_H3_ATTN_CALIB``       : ``1`` (default) enables K/V-Smooth + H_128 for 8-bit modes; ``0`` disables.
  - ``XGEN_950_H3_ATTN_MIN_SEQLEN``  : Minimum sequence length to dispatch custom kernel (default ``512``).
  - ``XGEN_950_H3_ATTN_CORES``       : AIC core count (default ``32`` for Ascend950DT_9582).
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger("xgen.npu_950.h3_ascendc_attn")

H3_ASCENDC_FA_MODES = frozenset({
    "h3_bf16",
    "h3_bf16_pf",
    "h3_fp8",
    "h3_fp8_f16sm",
    "h3_hif8_f16sm",
    "h3_hif8_nz512",
    "h3_hif8_m43",
    "h3_m5_mxfp4_qk",
    "h3_m6_dual_mxfp4",
})

_EXT_CACHE: dict[str, Any] = {}
_H128_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def _candidate_build_dirs(subdir: str) -> list[Path]:
    dirs: list[Path] = []
    for env_key in ("XGEN_950_H3_ATTN_SO_DIR", "XGEN_OMNI_950_BUNDLE"):
        env_dir = os.environ.get(env_key, "").strip()
        if env_dir:
            p = Path(env_dir)
            dirs.extend([p, p / subdir / "build", p / "kernels" / subdir / "build"])
    parents = Path(__file__).resolve().parents
    if len(parents) > 1:
        dirs.append(parents[1] / "npu_950")
    if len(parents) > 4:
        dirs.append(parents[4] / "experimental" / "h3_attn_a5" / "kernels" / subdir / "build")
    dirs.append(Path.cwd() / "experimental" / "h3_attn_a5" / "kernels" / subdir / "build")
    return dirs


def _load_ext(mod_name: str, subdir: str):
    if mod_name in _EXT_CACHE:
        return _EXT_CACHE[mod_name]
    for d in _candidate_build_dirs(subdir):
        if d.is_dir():
            s = str(d)
            if s not in sys.path:
                sys.path.insert(0, s)
            try:
                mod = importlib.import_module(mod_name)
                _EXT_CACHE[mod_name] = mod
                logger.info("Loaded Ascend C H3 attention extension %s from %s", mod_name, d)
                return mod
            except ImportError:
                pass
    try:
        mod = importlib.import_module(mod_name)
        _EXT_CACHE[mod_name] = mod
        return mod
    except ImportError as exc:
        raise RuntimeError(
            f"Ascend C extension '{mod_name}' not built or not found on PYTHONPATH. "
            f"Build it on Ascend 950 DT via:\n"
            f"  cd experimental/h3_attn_a5/kernels/{subdir} && mkdir -p build && cd build && "
            f"cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16\n"
            f"Or point XGEN_950_H3_ATTN_SO_DIR to the directory containing {mod_name}*.so."
        ) from exc


def _get_h128(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (str(device), dtype)
    h = _H128_CACHE.get(key)
    if h is None:
        mat = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(7):  # 2^7 = 128
            mat = torch.cat([torch.cat([mat, mat], dim=1), torch.cat([mat, -mat], dim=1)], dim=0)
        h = (mat / math.sqrt(128.0)).to(device=device, dtype=dtype).contiguous()
        _H128_CACHE[key] = h
    return h


def _quantize_block_8bit(
    x: torch.Tensor,
    block_size: int,
    qmax: float,
    *,
    use_hif8: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if use_hif8 and os.environ.get("XGEN_950_M42_FAST_QUANT", "0") == "1" and x.shape[-1] == 128 and block_size in (128, 256, 512):
        from .h3_m42_fast_quant_950 import quantize_block_hif8_fast_950
        return quantize_block_hif8_fast_950(x, block_size, qmax)
    import torch_npu

    B, H, S, D = x.shape
    nb = (S + block_size - 1) // block_size
    pad = nb * block_size - S
    if pad > 0:
        x_pad = torch.cat([x, torch.zeros((B, H, pad, D), dtype=x.dtype, device=x.device)], dim=2)
    else:
        x_pad = x
    x_blk = x_pad.view(B, H, nb, block_size, D)
    amax = x_blk.abs().amax(dim=(3, 4), keepdim=True).float().clamp(min=1e-12)
    deq_scale = (amax / qmax).view(B, H, nb, 1).contiguous()
    inv_scale = (qmax / amax).float()
    x_scaled = (x_blk.float() * inv_scale).view(B, H, nb * block_size, D)[:, :, :S, :].contiguous()
    if use_hif8:
        x_q = torch_npu.npu_dtype_cast(x_scaled, torch_npu.hifloat8).contiguous()
    else:
        x_q = x_scaled.clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
    return x_q, deq_scale


def npu950_h3_ascendc_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mode: str,
    attn_mask=None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Dispatch BNSD attention to custom Ascend 950 DT Ascend C kernels (D=128)."""
    B, H, Sq, D = query.shape
    _, Hk, Sk, Dk = key.shape
    _, Hv, Sv, Dv = value.shape
    min_seqlen = int(os.environ.get("XGEN_950_H3_ATTN_MIN_SEQLEN", "512"))
    if (
        attn_mask is not None
        or dropout_p != 0.0
        or is_causal
        or D != 128
        or Dk != 128
        or Dv != 128
        or H != Hk
        or H != Hv
        or Sk != Sv
        or Sq < min_seqlen
        or Sk < min_seqlen
        or query.dtype != torch.bfloat16
    ):
        return F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale
        )

    attn_scale = float(scale) if scale is not None else (1.0 / math.sqrt(D))
    cores = int(os.environ.get("XGEN_950_H3_ATTN_CORES", "32"))
    if mode == "h3_hif8_m43":
        ext = _load_ext("h3_fa_m43_ext", "m43_fused_hif8")
        return ext.forward_fused(query, key, value, attn_scale, cores)

    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()

    if mode in ("h3_bf16", "h3_bf16_pf"):
        ext = _load_ext("h3_fa_bf16_ext", "m1_bf16")
        k_mode = 0 if mode == "h3_bf16" else 1
        return ext.forward(q, k, v, attn_scale, k_mode, cores)

    use_calib = os.environ.get("XGEN_950_H3_ATTN_CALIB", "1") == "1"
    v_mean = None
    if use_calib:
        k_mean = k.float().mean(dim=2, keepdim=True).to(k.dtype)
        v_mean = v.float().mean(dim=2, keepdim=True).to(v.dtype)
        k = k - k_mean
        v = v - v_mean
        h128 = _get_h128(q.device, q.dtype)
        q = torch.matmul(q, h128)
        k = torch.matmul(k, h128)

    if mode == "h3_hif8_f16sm":
        ext = _load_ext("h3_fa_m4_ext", "m4_fp8_f16sm")
        q_q, dq = _quantize_block_8bit(q, 128, 16.0, use_hif8=True)
        k_q, dk = _quantize_block_8bit(k, 256, 16.0, use_hif8=True)
        v_q, dv = _quantize_block_8bit(v, 256, 16.0, use_hif8=True)
        out = ext.forward(q_q, k_q, v_q, dq, dk, dv, 16.0, attn_scale, 0, cores)
    elif mode == "h3_fp8_f16sm":
        ext = _load_ext("h3_fa_m4_ext", "m4_fp8_f16sm")
        q_q, dq = _quantize_block_8bit(q, 128, 448.0, use_hif8=False)
        k_q, dk = _quantize_block_8bit(k, 256, 448.0, use_hif8=False)
        v_q, dv = _quantize_block_8bit(v, 256, 448.0, use_hif8=False)
        out = ext.forward(q_q, k_q, v_q, dq, dk, dv, 256.0, attn_scale, 1, cores)
    elif mode == "h3_hif8_nz512":
        ext = _load_ext("h3_fa_m4_ext", "m4_fp8_f16sm")
        q_q, dq = _quantize_block_8bit(q, 128, 16.0, use_hif8=True)
        k_q, dk = _quantize_block_8bit(k, 256, 16.0, use_hif8=True)
        v_q, dv = _quantize_block_8bit(v, 512, 16.0, use_hif8=True)
        out = ext.forward(q_q, k_q, v_q, dq, dk, dv, 16.0, attn_scale, 3, cores)
    elif mode == "h3_m5_mxfp4_qk":
        import torch_npu
        ext = _load_ext("h3_fa_m5_ext", "m5_mxfp4_qk")
        q_fp4, q_s = torch_npu.npu_dynamic_mx_quant(
            q, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=2, dst_type_max=7.25)
        k_fp4, k_s = torch_npu.npu_dynamic_mx_quant(
            k, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=2, dst_type_max=7.25)
        # Match M5.3 default zero-VSELR output order [0,16, 1,17, ..., 15,31] on full 32-row chunks
        v_in = v
        if os.environ.get("H3_M5_V_PERM32", "1") == "1":
            n_full32 = Sk // 32
            if n_full32 > 0:
                perm32 = torch.empty(32, dtype=torch.long, device=v.device)
                perm32[0::2] = torch.arange(0, 16, device=v.device)
                perm32[1::2] = torch.arange(16, 32, device=v.device)
                v_main = v[:, :, :n_full32 * 32, :].view(B, H, n_full32, 32, D)[:, :, :, perm32, :].reshape(B, H, n_full32 * 32, D)
                v_in = torch.cat([v_main, v[:, :, n_full32 * 32:, :]], dim=2).contiguous() if n_full32 * 32 < Sk else v_main.contiguous()
        v_q, dv = _quantize_block_8bit(v_in, 512, 16.0, use_hif8=True)
        pf_s2 = min(512, Sk)
        q_pref, dq_pref = _quantize_block_8bit(q, 128, 16.0, use_hif8=True)
        k_pref, dk_pref = _quantize_block_8bit(k[:, :, :pf_s2, :].contiguous(), 256, 16.0, use_hif8=True)
        out = ext.forward_prefix(
            q_fp4.contiguous(), q_s.contiguous(), k_fp4.contiguous(), k_s.contiguous(),
            v_q, dv, q_pref, k_pref, dq_pref, dk_pref, 16.0, attn_scale, cores)
    elif mode == "h3_m6_dual_mxfp4":
        import torch_npu
        ext = _load_ext("h3_fa_m6_ext", "m6_dual_mxfp4")
        q_fp4, q_s = torch_npu.npu_dynamic_mx_quant(
            q, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=2, dst_type_max=7.25)
        k_fp4, k_s = torch_npu.npu_dynamic_mx_quant(
            k, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=2, dst_type_max=7.25)
        n_v_blk = (Sk + 255) // 256
        s2_pad = n_v_blk * 256
        v_pad = F.pad(v, (0, 0, 0, s2_pad - Sk)) if s2_pad > Sk else v
        v_blk_t = v_pad.view(B, H, n_v_blk, 256, D).transpose(-1, -2).contiguous()
        if os.environ.get("H3_M6_V_PERM64", "1") == "1":
            perm64 = torch.tensor(
                [q_i * 16 + 2 * b_i + p_i for b_i in range(8) for q_i in range(4) for p_i in range(2)],
                dtype=torch.long, device=v_blk_t.device)
            v_blk_t = v_blk_t.view(B, H, n_v_blk, D, 4, 64)[..., perm64].reshape(B, H, n_v_blk, D, 256).contiguous()
        v_fp4, v_s = torch_npu.npu_dynamic_mx_quant(
            v_blk_t, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=2, dst_type_max=7.25)
        pf_s2 = min(512, Sk)
        q_pref, dq_pref = _quantize_block_8bit(q, 128, 16.0, use_hif8=True)
        k_pref, dk_pref = _quantize_block_8bit(k[:, :, :pf_s2, :].contiguous(), 256, 16.0, use_hif8=True)
        v_pref, dv_pref = _quantize_block_8bit(v[:, :, :pf_s2, :].contiguous(), 512, 16.0, use_hif8=True)
        out = ext.forward(
            q_fp4.contiguous(), q_s.contiguous(), k_fp4.contiguous(), k_s.contiguous(),
            v_fp4.contiguous(), v_s.contiguous(), q_pref, k_pref, v_pref,
            dq_pref, dk_pref, dv_pref, 16.0, attn_scale, cores)
    elif mode == "h3_fp8":
        q_q, dq = _quantize_block_8bit(q, 128, 448.0, use_hif8=False)
        k_q, dk = _quantize_block_8bit(k, 256, 448.0, use_hif8=False)
        v_q, dv = _quantize_block_8bit(v, 256, 448.0, use_hif8=False)
        try:
            ext = _load_ext("h3_fa_m4_ext", "m4_fp8_f16sm")
            out = ext.forward(q_q, k_q, v_q, dq, dk, dv, 256.0, attn_scale, 2, cores)
        except RuntimeError:
            ext = _load_ext("h3_fa_fp8_ext", "m3_fp8")
            ps = torch.tensor([256.0], dtype=torch.float32, device=q.device)
            out = ext.forward(q_q, k_q, v_q, dq.squeeze(-1), dk.squeeze(-1), dv.squeeze(-1), ps, attn_scale, 0, cores)
    else:
        raise ValueError(f"Unsupported Ascend C H3 FA mode: {mode!r}")

    if v_mean is not None:
        out = out + v_mean
    return out
