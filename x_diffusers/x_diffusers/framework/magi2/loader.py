# SPDX-License-Identifier: Apache-2.0
"""Streaming shard-wise safetensors loader & deterministic random initializer for MAGI-2.

Prevents 8-rank host OOM (8 x 212 GiB = 1.7 TiB > 1.5 TiB host RAM on 950 DT nodes)
by instantiating ``Magi2PreviewTransformer`` on ``meta`` device and streaming each
safetensors shard via ``safe_open``, slicing TP / MoE-head shards before copying
directly into rank-local device parameters.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import torch
import torch.nn as nn

from .layers.native import Magi2MultiHeadMoE
from .modeling import Magi2PreviewTransformer

logger = logging.getLogger("xgen.magi2.loader")


def _set_param_on_module(root: nn.Module, param_name: str, tensor: torch.Tensor) -> None:
    parent_name, _, attr_name = param_name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    old_param = getattr(parent, attr_name)
    requires_grad = False
    new_param = nn.Parameter(tensor, requires_grad=requires_grad)
    # Preserve any transform attributes if needed for diagnostics.
    for attr in ("checkpoint_weight_transform",):
        if hasattr(old_param, attr):
            setattr(new_param, attr, getattr(old_param, attr))
    setattr(parent, attr_name, new_param)


def _moe_module_for_name(root: nn.Module, name: str, module_map: dict[str, nn.Module]) -> Magi2MultiHeadMoE | None:
    if ".moe_mlp." not in name:
        return None
    mod_name = name.split(".moe_mlp.", 1)[0] + ".moe_mlp"
    mod = module_map.get(mod_name)
    return mod if isinstance(mod, Magi2MultiHeadMoE) else None


def load_magi2_transformer_streaming(
    transformer: Magi2PreviewTransformer,
    preview_dir: str | Path,
    *,
    device: torch.device | str,
    router_bias_source: str = "ema",
) -> set[str]:
    """Stream-load ``preview/`` safetensors directly onto ``device`` with per-rank slicing."""
    from safetensors import safe_open

    t0 = time.perf_counter()
    preview_path = Path(preview_dir)
    index_path = preview_path / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing MAGI-2 Preview safetensors index: {index_path}")

    with index_path.open("r", encoding="utf-8") as fh:
        index_data = json.load(fh)
    weight_map: dict[str, str] = index_data["weight_map"]

    # Group keys by shard file so each file is opened exactly once.
    shard_to_keys: dict[str, list[str]] = {}
    for raw_key, shard_file in weight_map.items():
        shard_to_keys.setdefault(shard_file, []).append(raw_key)

    target_params = dict(transformer.named_parameters())
    module_map = dict(transformer.named_modules())
    ep_suffixes = transformer._EP_SHARDED_SUFFIXES
    target_device = torch.device(device)

    loaded: set[str] = set()
    for shard_idx, (shard_file, raw_keys) in enumerate(sorted(shard_to_keys.items())):
        shard_path = preview_path / shard_file
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing MAGI-2 shard file: {shard_path}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for raw_key in raw_keys:
                name = raw_key.removeprefix("transformer.")
                if name.startswith("layers."):
                    name = f"block.{name}"
                if name not in target_params:
                    raise ValueError(f"Unexpected MAGI-2 preview checkpoint weight: {raw_key!r}")
                target = target_params[name]
                ckpt_tensor = f.get_tensor(raw_key)

                transform = getattr(target, "checkpoint_weight_transform", None)
                moe = _moe_module_for_name(transformer, name, module_map)
                if callable(transform):
                    ckpt_tensor = transform(ckpt_tensor)
                elif moe is not None and name.endswith(ep_suffixes):
                    ckpt_tensor = moe.ep_slice(ckpt_tensor)

                if tuple(ckpt_tensor.shape) != tuple(target.shape):
                    raise ValueError(
                        f"MAGI-2 weight {name!r} shape mismatch: got {tuple(ckpt_tensor.shape)}, "
                        f"expected {tuple(target.shape)}"
                    )

                materialized = ckpt_tensor.to(device=target_device, dtype=target.dtype).contiguous()
                if target.is_meta:
                    _set_param_on_module(transformer, name, materialized)
                else:
                    with torch.no_grad():
                        if target.device != target_device:
                            _set_param_on_module(transformer, name, materialized)
                        else:
                            target.copy_(materialized)
                loaded.add(name)

        if (shard_idx + 1) % 10 == 0 or (shard_idx + 1) == len(shard_to_keys):
            logger.info(
                "Rank %d loaded MAGI-2 preview shards %d/%d (%.1fs)",
                transformer.parallel_ctx.global_rank,
                shard_idx + 1,
                len(shard_to_keys),
                time.perf_counter() - t0,
            )

    # Mirror vLLM-Omni bias handling: copy expert_bias_ema -> expert_bias unless "main" requested.
    if router_bias_source != "main":
        for mod_name, mod in transformer.named_modules():
            if isinstance(mod, Magi2MultiHeadMoE):
                ema = mod.router.expert_bias_ema
                if mod.router.expert_bias.is_meta:
                    _set_param_on_module(transformer, f"{mod_name}.router.expert_bias", ema.detach().clone())
                else:
                    with torch.no_grad():
                        mod.router.expert_bias.copy_(ema)
                loaded.add(f"{mod_name}.router.expert_bias")

    missing = set(target_params) - loaded
    if missing:
        raise ValueError(f"MAGI-2 preview checkpoint missing {len(missing)} weights: {sorted(missing)[:8]}")

    # Post-load layout preparation (e.g. zero-overhead split-halves W13 packing on NPU).
    for mod in transformer.modules():
        if isinstance(mod, Magi2MultiHeadMoE):
            mod.prepare_weights_post_load()

    transformer.eval().requires_grad_(False)
    logger.info(
        "Rank %d finished streaming MAGI-2 Preview (%d params) in %.2fs",
        transformer.parallel_ctx.global_rank,
        len(loaded),
        time.perf_counter() - t0,
    )
    return loaded


def _seed_for_param(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


def init_magi2_transformer_deterministic(
    transformer: Magi2PreviewTransformer,
    *,
    seed: int,
    device: torch.device | str,
) -> None:
    """Deterministically materialize random weights on ``device`` (no checkpoint needed).

    Ensures TP/EP-replicated parameters get identical values across all ranks while
    sharded parameters get deterministic per-shard slices so multi-rank tests and
    single-rank oracles remain directly comparable.
    """
    target_device = torch.device(device)
    target_params = dict(transformer.named_parameters())
    module_map = dict(transformer.named_modules())
    ep_suffixes = transformer._EP_SHARDED_SUFFIXES

    for name, param in target_params.items():
        p_seed = _seed_for_param(seed, name)
        gen = torch.Generator(device="cpu").manual_seed(p_seed)

        if name.endswith(".bands"):
            # Keep deterministic Fourier frequency bands exact!
            bands = 1.0 / (10000.0 ** (torch.arange(param.shape[0], dtype=torch.float32) / param.shape[0]))
            tensor = bands.to(device=target_device, dtype=param.dtype)
        elif "mhc_alpha" in name:
            tensor = torch.full(param.shape, 0.01, dtype=param.dtype, device=target_device)
        elif "norm.weight" in name or name.endswith("expert_bias") or name.endswith("expert_bias_ema"):
            tensor = torch.zeros(param.shape, dtype=param.dtype, device=target_device)
        elif name.endswith(".sinks"):
            tensor = torch.randn(param.shape, generator=gen, dtype=torch.float32).mul_(0.1).to(
                device=target_device, dtype=param.dtype
            )
        else:
            # Generate directly at local shape (fast on 114B); use rank-aware seed for sharded weights.
            moe = _moe_module_for_name(transformer, name, module_map)
            is_ep = moe is not None and name.endswith(ep_suffixes)
            is_tp = callable(getattr(param, "checkpoint_weight_transform", None))
            if is_ep and moe is not None and moe.ep_group.world_size > 1:
                gen = torch.Generator(device="cpu").manual_seed(_seed_for_param(seed, f"{name}:ep{moe.ep_group.rank}"))
            elif is_tp and transformer.parallel_ctx.tp_group.world_size > 1:
                gen = torch.Generator(device="cpu").manual_seed(
                    _seed_for_param(seed, f"{name}:tp{transformer.parallel_ctx.tp_group.rank}")
                )
            # Generate on target device when possible for speed on 114B MoE!
            try:
                dev_gen = torch.Generator(device=target_device).manual_seed(gen.initial_seed())
                tensor = torch.empty(param.shape, dtype=param.dtype, device=target_device).normal_(
                    0.0, 0.02, generator=dev_gen
                )
            except Exception:
                tensor = torch.randn(param.shape, generator=gen, dtype=torch.float32).mul_(0.02).to(
                    device=target_device, dtype=param.dtype
                )

        if param.is_meta or param.device != target_device:
            _set_param_on_module(transformer, name, tensor.contiguous())
        else:
            with torch.no_grad():
                param.copy_(tensor)

    for mod in transformer.modules():
        if isinstance(mod, Magi2MultiHeadMoE):
            mod.prepare_weights_post_load()

    transformer.eval().requires_grad_(False)
