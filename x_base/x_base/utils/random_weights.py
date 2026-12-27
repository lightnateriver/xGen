"""Deterministic, variance-preserving random weight initialization for benchmarking.

Used ONLY when ``XGEN_H3_RANDOM_WEIGHTS_SEED`` is explicitly set, allowing full
end-to-end architecture benchmarks on new Ascend hardware before checkpoint
weights finish downloading while guaranteeing bit-identical initial weights
across all ranks and across BF16 / fused / quantized runs.
"""
import hashlib
import logging
import os

import torch

logger = logging.getLogger("xgen.random_weights")


def get_random_weights_seed() -> int | None:
    raw = os.environ.get("XGEN_H3_RANDOM_WEIGHTS_SEED", "").strip()
    if not raw:
        return None
    return int(raw)


def _param_seed(base_seed: int, key: str) -> int:
    digest = hashlib.blake2b(f"{base_seed}:{key}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFFFFFFFFFFFFFF


def _choose_std(name: str, param: torch.Tensor) -> float | None:
    """Return normal std for parameter, or None for special norm/bias init."""
    low = name.lower()
    if param.ndim <= 1:
        if "norm" in low and ("weight" in low or low.endswith(".gamma")):
            return None  # fill 1.0
        return 0.0  # bias / 1D -> 0.0
    if "adaln" in low or "norm_out.linear" in low:
        return 0.002
    if any(k in low for k in ("to_out", "net.2", "fc2", "o_proj", "down_proj", "proj_out")):
        return 0.005
    if any(k in low for k in ("embed", "proj_in", "context_embedder", "time_embedder")):
        return 0.02
    return 0.015


@torch.no_grad()
def init_module_deterministic(
    module: torch.nn.Module,
    base_seed: int,
    *,
    prefix: str = "",
    dtype: torch.dtype | None = None,
    gen_device: str | torch.device | None = None,
) -> int:
    """Fill every parameter of ``module`` deterministically by canonical name.

    When ``gen_device`` is an NPU device, random generation runs on NPU (taking
    milliseconds per 500 MB tensor) and copies back to the parameter's target
    device (CPU or NPU), keeping initialization both fast and bit-identical
    across all ranks.
    """
    use_dev = torch.device(gen_device) if gen_device is not None else None
    count = 0
    for name, param in module.named_parameters():
        full_key = f"{prefix}.{name}" if prefix else name
        target_dtype = dtype if (dtype is not None and param.is_floating_point()) else param.dtype
        std = _choose_std(full_key, param)
        if std is None:
            val = torch.ones(param.shape, dtype=target_dtype, device=param.device)
            param.data.copy_(val)
        elif std == 0.0:
            param.data.zero_()
        else:
            pseed = _param_seed(base_seed, full_key)
            if use_dev is not None and param.numel() >= 65536:
                gen = torch.Generator(device=use_dev)
                gen.manual_seed(pseed)
                buf = torch.empty(param.shape, dtype=torch.float32, device=use_dev)
                buf.normal_(mean=0.0, std=std, generator=gen)
                if target_dtype != torch.float32:
                    buf = buf.to(target_dtype)
                if param.device != use_dev:
                    param.data.copy_(buf.to(param.device))
                else:
                    param.data.copy_(buf)
                del buf
            else:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(pseed)
                buf = torch.empty(param.shape, dtype=torch.float32, device="cpu")
                buf.normal_(mean=0.0, std=std, generator=gen)
                if target_dtype != torch.float32:
                    buf = buf.to(target_dtype)
                param.data.copy_(buf.to(param.device))
                del buf
        count += 1
    return count
