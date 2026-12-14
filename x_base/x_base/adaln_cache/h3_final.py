"""MiniMax-H3 Base video output AdaLN, matching the Omni NPU W8A8 projection.

Only the projection is quantized. Its output is stored as BF16, independently
of the storage quantization used for the main schedule cache.
"""
import json
import logging
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .cache import open_adaln_tables

logger = logging.getLogger(__name__)

_TIMES = "final_w8a8_timesteps"
_ROWS = "final_w8a8_rows"


def _load_weights(source, device):
    from safetensors import safe_open

    index = Path(source) / "diffusion_pytorch_model.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(
            f"Need original MiniMax-H3 weights at {index} to upgrade the legacy AdaLN table. "
            "Prepare a dual table with prepare_h3_base_cache.py or use --h3_final_adaln bf16."
        )
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]

    def read(key, dtype):
        with safe_open(str(index.parent / mapping[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(device=device, dtype=dtype)

    # Do not load the DiT shards into RAM or use the pruned linear layers.
    w1, b1, w2, b2 = (
        read(f"time_embedder.linear_{i}.{key}", torch.float32)
        for i in (1, 2) for key in ("weight", "bias")
    )
    return w1, b1, w2, b2, read("norm_out.linear.weight", torch.bfloat16), read(
        "norm_out.linear.bias", torch.bfloat16
    )


@torch.no_grad()
def prepare_final_rows(source, schedules, device="npu"):
    """Run once at cache preparation or on first use of a legacy file."""
    import torch_npu

    times = torch.unique(torch.cat(schedules).cpu().float(), sorted=True)
    w1, b1, w2, b2, weight, bias = _load_weights(source, device)
    # H3 uses FP32 for the time MLP. Casting before SiLU changes quantization bins.
    half = w1.shape[1] // 2
    freq = torch.exp(-math.log(10000.) * torch.arange(half, device=device, dtype=torch.float32) / half)
    phase = times.to(device)[:, None] * freq[None]
    hidden = F.linear(torch.cat((phase.cos(), phase.sin()), dim=-1), w1, b1)
    activation = F.silu(F.linear(F.silu(hidden), w2, b2)).bfloat16()
    wq, sw = torch_npu.npu_dynamic_quant(weight)
    xq, sx = torch_npu.npu_dynamic_quant(activation)
    rows = torch_npu.npu_quant_matmul(
        xq, wq.t().contiguous(), sw, bias=bias, pertoken_scale=sx, output_dtype=torch.bfloat16
    )
    return {_TIMES: times, _ROWS: rows.cpu().contiguous()}


def load_final_rows(cache_file, source, schedules, device):
    """Gather per-step rows in the exact order used by the installed schedule."""
    with open_adaln_tables(cache_file) as f:
        if _TIMES in f.keys() or _ROWS in f.keys():
            times, rows = f.get_tensor(_TIMES), f.get_tensor(_ROWS)
            logger.info("H3 final AdaLN loaded W8A8 rows from %s", cache_file)
        else:
            data = prepare_final_rows(source, schedules, device)
            times, rows = data[_TIMES], data[_ROWS]
            logger.info("H3 final AdaLN prepared W8A8 rows from %s", source)
    if (times.ndim != 1 or times.dtype != torch.float32 or rows.dtype != torch.bfloat16
            or rows.ndim != 2 or rows.shape[0] != times.numel()
            or not torch.all(times[1:] > times[:-1])):
        raise ValueError("Malformed W8A8 final AdaLN table")
    target = torch.cat(schedules)
    indices = torch.searchsorted(times, target)
    if torch.any(indices >= len(times)) or not torch.equal(times[indices], target):
        raise ValueError("W8A8 final AdaLN table does not cover this schedule")
    return rows.index_select(0, indices).to(device).split([len(t) for t in schedules])
