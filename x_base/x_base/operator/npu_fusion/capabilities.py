"""Implementation limits, independent of task duration or reference count.

Widths are bounded by the current UB/reduction implementations. PHAA geometry
is fixed by the layout kernels. Unsupported calls must use native operators.
"""
import os

SWIGLU_MAX_INNER = 14336
NORM_MAX_WIDTH = 6144
ROPE_HEAD_DIM = 128
ROPE_ROTARY_DIM = 96
PHAA_SP = 4
PHAA_CHUNKS = 7
PHAA_HEADS = 56
PHAA_HEAD_DIM = 128
PHAA_CHUNK_HEADS = 2
MERGE_MAX_SEQUENCE = 1 << 20
VECTOR_BLOCKS = 40
MAX_VECTOR_BLOCKS = 64

_VECTOR_BLOCKS_CACHE: dict[int, int] = {}


def get_vector_blocks(device=None) -> int:
    """Return AIV core count for the active Ascend chip (40 on 910B3, 48 on 910B1/B2/910C).

    Never initializes the NPU runtime when called from Meta/CPU unit tests.
    """
    env_val = os.environ.get("H3_NPU_VECTOR_BLOCKS", "").strip()
    if env_val:
        try:
            n = int(env_val)
            if 1 <= n <= MAX_VECTOR_BLOCKS:
                return n
        except ValueError:
            pass
    try:
        import torch

        if hasattr(torch, "npu") and torch.npu.is_initialized():
            if device is None or getattr(device, "type", None) not in ("npu", "privateuseone"):
                idx = torch.npu.current_device()
            else:
                idx = device.index if device.index is not None else torch.npu.current_device()
            cached = _VECTOR_BLOCKS_CACHE.get(idx)
            if cached is not None:
                return cached
            props = torch.npu.get_device_properties(idx)
            v = int(getattr(props, "vector_core_num", 0) or 0)
            if v <= 0:
                c = int(getattr(props, "cube_core_num", 0) or 0)
                if c > 0:
                    v = c * 2
            if v <= 0:
                nm = str(torch.npu.get_device_name(idx)).lower()
                if any(k in nm for k in ("950", "3510")):
                    v = 64
                elif any(k in nm for k in ("910b1", "910b2", "910_93", "939", "938", "937", "936")):
                    v = 48
                else:
                    v = VECTOR_BLOCKS
            v = max(1, min(MAX_VECTOR_BLOCKS, v))
            _VECTOR_BLOCKS_CACHE[idx] = v
            return v
    except Exception:
        pass
    return VECTOR_BLOCKS
