"""Loader & Python bindings for MAGI-2 custom Ascend C fused vector kernels (`libmagi2_fused_ops.so`).

Kernels (Ascend 910B3 / dav-2201, 40 AIV cores):
- `clipped_swiglu_quant`: fuses ClippedSwiGLU (alpha=1.702, limit=7.0, bias=1.0) + per-row INT8 dynamic quant
- `mhc_sinkhorn_pre_mix`: fuses mHC softmax + 20-iter Sinkhorn + sigmoid/2*sigmoid + 4-stream weighted sum
- `quant_q_b128`: fuses VcLaser Q transpose [S_real, H, 128] -> [1, H, S_pad, 128] + zero-pad + block-128 INT8 quant
- `attn_gate_unperm`: fuses out_seq[perm] * sigmoid(g) -> [S, H*128] BF16

Controlled via `MAGI2_CUSTOM_FUSED_OPS=1` (default OFF so baseline/earlier steps remain untouched).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch

_LOADED: bool = False
_LOAD_FAILED: bool = False
_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_LIB_CANDIDATES = (
    str(_REPO_ROOT / "build/magi2-npu/libmagi2_fused_ops.so"),
    str(_REPO_ROOT / "x_base/x_base/operator/npu_fusion/magi2_ops/build/libmagi2_fused_ops.so"),
)


def is_enabled(tensor: Optional[torch.Tensor] = None) -> bool:
    if os.environ.get("MAGI2_CUSTOM_FUSED_OPS", "0") != "1":
        return False
    if tensor is not None and tensor.device.type != "npu":
        return False
    return _ensure_loaded()


def _ensure_loaded() -> bool:
    global _LOADED, _LOAD_FAILED
    if _LOADED:
        return True
    if _LOAD_FAILED:
        return False
    try:
        if hasattr(torch.ops, "magi2_fused_ops") and hasattr(torch.ops.magi2_fused_ops, "clipped_swiglu_quant"):
            _LOADED = True
            return True
        env_path = os.environ.get("MAGI2_FUSED_OPS_LIB", "").strip()
        ops_dir = os.environ.get("XGEN_MAGI2_OPS_DIR", "").strip()
        candidates = []
        if env_path:
            candidates.append(env_path)
        if ops_dir:
            candidates.append(str(Path(ops_dir) / "libmagi2_fused_ops.so"))
        candidates.extend(_DEFAULT_LIB_CANDIDATES)
        lib_path = next((p for p in candidates if p and Path(p).is_file()), None)
        if lib_path is None:
            raise FileNotFoundError(f"libmagi2_fused_ops.so not found in {candidates}")
        torch.ops.load_library(lib_path)
        _LOADED = True
        return True
    except Exception as exc:
        _LOAD_FAILED = True
        print(f"[magi2][fused_ops] disabled (load failed): {type(exc).__name__}: {exc}", flush=True)
        return False


def _blocks() -> int:
    return int(os.environ.get("MAGI2_FUSED_OPS_BLOCKS", "40"))


def clipped_swiglu_quant_beneficial(x: torch.Tensor) -> bool:
    """Fused clipped_swiglu_quant beats CANN at large F>=8192 (dense F=16384); at F=2048 CANN built-ins win."""
    return is_enabled(x) and x.dtype == torch.bfloat16 and x.ndim == 2 and (x.shape[1] // 2) >= 8192


def clipped_swiglu_quant(
    x: torch.Tensor, *, alpha: float = 1.702, limit: float = 7.0, bias: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.magi2_fused_ops.clipped_swiglu_quant(
        x.contiguous(), float(alpha), float(limit), float(bias), _blocks()
    )


def mhc_sinkhorn_pre_mix(
    s: torch.Tensor, h: torch.Tensor, *, sinkhorn_iters: int = 20
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.magi2_fused_ops.mhc_sinkhorn_pre_mix(
        s.contiguous(), h.contiguous(), int(sinkhorn_iters), _blocks()
    )


def quant_q_b128(q_valid: torch.Tensor, s_pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.magi2_fused_ops.quant_q_b128(q_valid.contiguous(), int(s_pad), _blocks())


def attn_gate_unperm(out_seq: torch.Tensor, perm: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return torch.ops.magi2_fused_ops.attn_gate_unperm(
        out_seq.contiguous(), perm.contiguous(), gate.contiguous(), _blocks()
    )


def row_rstd_bf16(x: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    return torch.ops.magi2_fused_ops.row_rstd_bf16(x.contiguous(), float(eps), _blocks())
