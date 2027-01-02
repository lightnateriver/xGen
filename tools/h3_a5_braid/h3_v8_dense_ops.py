"""Dense-only Ascend 950DT v8 ops: UB-resident AdaLN v2 + m43_fused_hif8.

Strictly 100% Dense FA ONLY (never touches sparse/BSA kernels).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch_npu
import triton

_HERE = Path(__file__).resolve().parent
_OPS_DIR = os.environ.get("H3_NPU950_OPS_DIR", str(_HERE / "ops"))
_SO_DIR = os.environ.get("H3_DENSE_FA_SO_DIR", str(_HERE / "kernels" / "dense_fa" / "build"))
_EXTS: dict[str, Any] = {}
_MOD_V2: Any = None


def _load_mod_v2():
    global _MOD_V2
    if _MOD_V2 is None:
        if _OPS_DIR not in sys.path:
            sys.path.insert(0, _OPS_DIR)
        _MOD_V2 = importlib.import_module("indexed_modulation_950_v2")
    return _MOD_V2


def load_dense_ext(name: str, so_dir: str = _SO_DIR):
    if name in _EXTS:
        return _EXTS[name]
    if so_dir not in sys.path:
        sys.path.insert(0, so_dir)
    ext = importlib.import_module(name)
    _EXTS[name] = ext
    return ext


def adaln_indexed_triton_ub_v2(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    idx: torch.Tensor,
    eps: float = 1e-5,
    nprogs: int = 64,
) -> torch.Tensor:
    """Single-pass UB-resident exact RMSNorm + Indexed AdaLN (H=5376, BF16)."""
    mod = _load_mod_v2()
    x2 = x.reshape(-1, 5376).contiguous()
    rows = x2.shape[0]
    out = torch.empty_like(x2)
    idx_c = idx.reshape(rows).contiguous()
    nw_c = norm_w.contiguous()
    sh_c = shift.reshape(-1, 5376).contiguous()
    sc_c = scale.reshape(-1, 5376).contiguous()
    mod._pers_rms_norm_indexed_5376_v2[(nprogs,)](
        out, x2, nw_c, sh_c, sc_c, idx_c,
        rows, float(eps), x2.stride(0), sh_c.stride(0), sc_c.stride(0), NPROGS=nprogs,
    )
    return out.view_as(x)


def gate_rms_norm_indexed_triton_ub_v2(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate: torch.Tensor,
    norm_w: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    idx: torch.Tensor,
    eps: float = 1e-5,
    nprogs: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cross-block fused Residual+Gate + RMSNorm + Indexed AdaLN (H=5376, BF16)."""
    mod = _load_mod_v2()
    r2 = residual.reshape(-1, 5376).contiguous()
    b2 = branch.reshape(-1, 5376).contiguous()
    rows = r2.shape[0]
    ro, mo = torch.empty_like(r2), torch.empty_like(r2)
    idx_c = idx.reshape(rows).contiguous()
    g_c = gate.reshape(-1, 5376).contiguous()
    nw_c = norm_w.contiguous()
    sh_c = shift.reshape(-1, 5376).contiguous()
    sc_c = scale.reshape(-1, 5376).contiguous()
    mod._pers_gate_rms_norm_indexed_5376_v2[(nprogs,)](
        ro, mo, r2, g_c, b2, nw_c, sh_c, sc_c, idx_c,
        rows, float(eps), r2.stride(0), g_c.stride(0), b2.stride(0),
        sh_c.stride(0), sc_c.stride(0), NPROGS=nprogs,
    )
    return ro.view_as(residual), mo.view_as(residual)


def dense_attention_v8(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    head_num: int,
    backend: str = "m43_dense_hif8",
    step_idx: Optional[int] = None,
    block_idx: Optional[int] = None,
    eval_steps: int = 50,
    bf16_anchor_blocks: Tuple[int, ...] = (),
    bf16_tail_steps: int = 0,
    stem_h128_blocks: Tuple[int, ...] = (),
    cores: int = 32,
) -> torch.Tensor:
    """100% Dense FA dispatch: m43_fused_hif8 primary path with native BF16 FA fallback."""
    B, H, Sq, D = q.shape
    Skv = k.shape[2]
    is_anchor = block_idx is not None and block_idx in bf16_anchor_blocks
    is_tail = step_idx is not None and bf16_tail_steps > 0 and step_idx >= (eval_steps - bf16_tail_steps)
    if backend == "bf16" or is_anchor or is_tail or B != 1 or D != 128 or min(Sq, Skv) < 512:
        out = torch_npu.npu_fusion_attention(q, k, v, head_num, "BNSD", scale=scale)
        return (out[0] if isinstance(out, (tuple, list)) else out)[:, :, :Sq, :]
    if "m43" in backend:
        ext = load_dense_ext("h3_fa_m43_ext")
        return ext.forward_fused(q.contiguous(), k.contiguous(), v.contiguous(), float(scale), int(cores))
    from h3_a5_braid_ops import dense_attention_braid
    return dense_attention_braid(
        q, k, v, scale=scale, head_num=head_num, mode="fp8_e4m3",
        step_idx=step_idx, block_idx=block_idx, eval_steps=eval_steps,
        bf16_anchor_blocks=bf16_anchor_blocks, bf16_tail_steps=bf16_tail_steps,
        stem_h128_blocks=stem_h128_blocks,
    )
