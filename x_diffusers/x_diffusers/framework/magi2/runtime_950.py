# SPDX-License-Identifier: Apache-2.0
"""Self-contained Ascend 950 DT runtime and environment initialization for MAGI-2.

Kept strictly inside ``framework/magi2`` so existing xGen hardware paths,
entry points, and ``runtime_env.py`` stay byte-for-byte untouched.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist

logger = logging.getLogger("xgen.magi2.runtime")

_SOC_NAME_CACHE: dict[int, str] = {}
_IS_950_CACHE: dict[int, bool] = {}


def magi2_device_type() -> str:
    backend = os.environ.get("XGEN_DEVICE", "npu").strip().lower()
    if backend not in ("npu", "cuda", "cpu"):
        raise ValueError(f"XGEN_DEVICE must be npu, cuda, or cpu; got {backend!r}")
    return backend


def get_ascend_soc_name(device: torch.device | int | None = None) -> str:
    """Return Ascend SoC name (e.g. 'Ascend950DT_9582') without forcing init."""
    if magi2_device_type() != "npu":
        return ""
    env_soc = (
        os.environ.get("XGEN_ASCEND_SOC", "").strip()
        or os.environ.get("SOC_VERSION", "").strip()
        or os.environ.get("ASCEND_SOC_VERSION", "").strip()
    )
    try:
        if hasattr(torch, "npu") and torch.npu.is_initialized():
            if isinstance(device, int):
                idx = device
            elif isinstance(device, torch.device) and device.index is not None:
                idx = device.index
            else:
                idx = torch.npu.current_device()
            cached = _SOC_NAME_CACHE.get(idx)
            if cached is not None:
                return cached
            name = str(torch.npu.get_device_name(idx) or "")
            if name:
                _SOC_NAME_CACHE[idx] = name
                return name
    except Exception:
        pass
    if env_soc:
        return env_soc
    try:
        if hasattr(torch, "npu"):
            name = str(torch.npu.get_device_name(0) or "")
            if name:
                _SOC_NAME_CACHE[0] = name
                return name
    except Exception:
        pass
    return ""


def is_ascend_950(device: torch.device | int | None = None) -> bool:
    """Detect Ascend 950 / 950DT / 950PR / Atlas A5 (dav-3510)."""
    if magi2_device_type() != "npu":
        return False
    override = os.environ.get("XGEN_FORCE_ASCEND_950", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False
    idx = 0
    if isinstance(device, int):
        idx = device
    elif isinstance(device, torch.device) and device.index is not None:
        idx = int(device.index)
    cached = _IS_950_CACHE.get(idx)
    if cached is not None:
        return cached
    soc = get_ascend_soc_name(device).lower()
    if soc:
        res = ("950" in soc) or ("3510" in soc) or ("a5" in soc.split("_"))
        _IS_950_CACHE[idx] = res
        return res
    try:
        from vllm_ascend.utils import is_950 as _vllm_is_950

        res = bool(_vllm_is_950())
        _IS_950_CACHE[idx] = res
        return res
    except Exception:
        return False


def get_ascend_num_aiv(default: int = 64) -> int:
    """Query AIV core count without hardcoding across Ascend 950 SKUs (PRC-ARCH-002)."""
    env_val = os.environ.get("MAGI2_950_NUM_AIV", "").strip()
    if env_val:
        return max(1, int(env_val))
    try:
        import torch_npu

        props = torch_npu.npu.get_device_properties(torch_npu.npu.current_device())
        for attr in ("vector_core_num", "aiv_core_num", "cube_core_num"):
            val = int(getattr(props, attr, 0) or 0)
            if val > 0:
                return val * 2 if attr == "cube_core_num" else val
    except Exception:
        pass
    return default


def get_npu_total_memory_gib(device: torch.device | int | None = None) -> float:
    if magi2_device_type() != "npu":
        return 0.0
    try:
        if hasattr(torch, "npu"):
            if isinstance(device, int):
                idx = device
            elif isinstance(device, torch.device) and device.index is not None:
                idx = int(device.index)
            elif torch.npu.is_initialized():
                idx = torch.npu.current_device()
            else:
                idx = 0
            props = torch.npu.get_device_properties(idx)
            total = int(getattr(props, "total_memory", 0) or 0)
            if total > 0:
                return total / float(1 << 30)
    except Exception:
        pass
    return 0.0


def set_ascend_allow_internal_format(enabled: bool) -> None:
    """Safely toggle ALLOW_INTERNAL_FORMAT (write-only descriptor in torch_npu 2.13+)."""
    if magi2_device_type() != "npu":
        return
    try:
        torch.npu.config.allow_internal_format = bool(enabled)
    except Exception:
        pass


def patch_torch213_npu_capability() -> None:
    """Guard PyTorch 2.13 distributed_c10d.broadcast against torch_npu returning None."""
    if magi2_device_type() != "npu":
        return
    try:
        import torch_npu
    except ImportError:
        return
    orig = getattr(torch_npu.npu, "get_device_capability", None)
    if not callable(orig) or getattr(orig, "_magi2_patched", False):
        return

    fallback_str = os.environ.get("TORCH_NPU_DEVICE_CAPABILITY", "8,0")
    parts = [int(p.strip()) for p in fallback_str.replace(".", ",").split(",") if p.strip()]
    fallback = (parts[0], parts[1]) if len(parts) >= 2 else (8, 0)

    def _safe_cap(device=None):
        cap = orig(device)
        return cap if cap is not None else fallback

    _safe_cap._magi2_patched = True  # type: ignore[attr-defined]
    torch_npu.npu.get_device_capability = _safe_cap
    if hasattr(torch, "npu"):
        torch.npu.get_device_capability = _safe_cap
    if hasattr(torch, "cuda"):
        torch.cuda.get_device_capability = _safe_cap


def synchronize_device(device: torch.device | str | None = None) -> None:
    backend = magi2_device_type()
    if backend == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize(device)
    elif backend == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def empty_device_cache() -> None:
    backend = magi2_device_type()
    if backend == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    elif backend == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def max_memory_allocated_bytes() -> int:
    backend = magi2_device_type()
    if backend == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        return int(torch.npu.max_memory_allocated())
    if backend == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def max_memory_reserved_bytes() -> int:
    backend = magi2_device_type()
    if backend == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        return int(torch.npu.max_memory_reserved())
    if backend == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_reserved())
    return 0


def reset_peak_memory_stats() -> None:
    backend = magi2_device_type()
    if backend == "npu" and hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.reset_peak_memory_stats()
    elif backend == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def init_magi2_env(*, num_threads: int | None = None) -> torch.device:
    """Initialize standalone NPU/CUDA/CPU distributed environment for MAGI-2.

    Does NOT call ``x_diffusers.framework.initialize_framework()`` or touch any
    existing xGen global manager.
    """
    backend = magi2_device_type()
    threads = num_threads or int(os.environ.get("MAGI2_CPU_THREADS", "16"))
    torch.set_num_threads(threads)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    if backend == "npu":
        import torch_npu  # noqa: F401

        patch_torch213_npu_capability()
        torch.npu.set_device(local_rank)

        # Ascend 950DT dual 4-NPU UB domain guard: prevents EI0006 timeout in HCCL.
        if is_ascend_950(local_rank) and os.environ.get("HCCL_NPU_SOCKET_PORT_RANGE", "").lower() == "auto":
            logger.warning(
                "Ascend 950 detected: unsetting HCCL_NPU_SOCKET_PORT_RANGE=auto to avoid dual-UB EI0006"
            )
            os.environ.pop("HCCL_NPU_SOCKET_PORT_RANGE", None)

        # Ascend 950DT is hardware ND-only (FRACTAL_NZ causes matmul format errors).
        set_ascend_allow_internal_format(False)
        torch.npu.set_compile_mode(jit_compile=False)

        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(backend="hccl", init_method="env://", world_size=world_size, rank=rank)
        return torch.device("npu", local_rank)

    if backend == "cuda":
        torch.cuda.set_device(local_rank)
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://", world_size=world_size, rank=rank)
        return torch.device("cuda", local_rank)

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="gloo", init_method="env://", world_size=world_size, rank=rank)
    return torch.device("cpu")
