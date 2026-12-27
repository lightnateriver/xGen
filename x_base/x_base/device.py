"""Process-wide accelerator selection and Ascend SoC capability helpers."""
import os

_SOC_NAME_CACHE: dict[int, str] = {}
_IS_950_CACHE: dict[int, bool] = {}


def device_type():
    backend = os.environ.get("XGEN_DEVICE", "npu")
    if backend not in ("npu", "cuda"):
        raise ValueError("XGEN_DEVICE must be npu or cuda")
    return backend


def get_ascend_soc_name(device=None) -> str:
    """Return Ascend SoC name (e.g. 'Ascend950DT_9582', 'Ascend910B3') without forcing NPU init."""
    if device_type() != "npu":
        return ""
    env_soc = (
        os.environ.get("XGEN_ASCEND_SOC", "").strip()
        or os.environ.get("SOC_VERSION", "").strip()
        or os.environ.get("ASCEND_SOC_VERSION", "").strip()
    )
    try:
        import torch

        if hasattr(torch, "npu") and torch.npu.is_initialized():
            if device is None or getattr(device, "type", None) not in ("npu", "privateuseone"):
                idx = torch.npu.current_device()
            else:
                idx = device.index if device.index is not None else torch.npu.current_device()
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
        import torch

        if hasattr(torch, "npu"):
            name = str(torch.npu.get_device_name(0) or "")
            if name:
                _SOC_NAME_CACHE[0] = name
                return name
    except Exception:
        pass
    return ""


def is_ascend_950(device=None) -> bool:
    """Return True when running on Ascend 950 / 950DT / 950PR / Atlas A5 (SoC contains 950 or 3510)."""
    if device_type() != "npu":
        return False
    override = os.environ.get("XGEN_FORCE_ASCEND_950", "").strip().lower()
    if override in ("1", "true", "yes"):
        return True
    if override in ("0", "false", "no"):
        return False
    idx = 0
    if device is not None and getattr(device, "index", None) is not None:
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


def get_npu_total_memory_gib(device=None) -> float:
    """Return total device HBM in GiB when NPU is available, else 0.0."""
    if device_type() != "npu":
        return 0.0
    try:
        import torch

        if hasattr(torch, "npu"):
            idx = 0
            if device is not None and getattr(device, "index", None) is not None:
                idx = int(device.index)
            elif torch.npu.is_initialized():
                idx = torch.npu.current_device()
            props = torch.npu.get_device_properties(idx)
            total = int(getattr(props, "total_memory", 0) or 0)
            if total > 0:
                return total / float(1 << 30)
    except Exception:
        pass
    return 0.0


def get_ascend_allow_internal_format() -> bool:
    """Safely read ALLOW_INTERNAL_FORMAT across torch_npu 2.10 and 2.13+ (write-only descriptor)."""
    if device_type() != "npu":
        return False
    try:
        import torch
        import torch_npu

        try:
            val = getattr(torch.npu.config, "allow_internal_format")
            if isinstance(val, bool):
                return val
        except (AttributeError, TypeError):
            pass
        if hasattr(torch_npu, "_C") and hasattr(torch_npu._C, "_npu_getOption"):
            opt = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
            if isinstance(opt, bytes):
                opt = opt.decode("utf-8", errors="ignore")
            return str(opt).strip().lower() in ("1", "true", "enable", "enabled")
    except Exception:
        pass
    return False


def set_ascend_allow_internal_format(enabled: bool) -> bool:
    """Set ALLOW_INTERNAL_FORMAT and return the previous boolean value."""
    prev = get_ascend_allow_internal_format()
    if device_type() != "npu":
        return prev
    try:
        import torch

        torch.npu.config.allow_internal_format = bool(enabled)
    except Exception:
        pass
    return prev
