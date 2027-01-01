# Adapted for xGen from SandAI-org/MAGI-2 @ 7d76568. See docs/MAGI2-482B.md for changes.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE in this package.

"""Building a MAGI-2 model from a released checkpoint.

A checkpoint is a directory of ``*.safetensors`` shards holding every tensor whole, under the model's parameter names,
and the ``model.safetensors.index.json`` mapping each name to its shard. The MoE expert tensors hold every head,
head-major ([num_heads * num_experts, ...]); each rank reads only its heads' rows
(:class:`inference.model.magi2.MultiHeadMoE`), and the heads padded for expert parallelism are zeros.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from . import parallel
from .logger import print_rank_0
from .magi2 import Magi2Transformer, MultiHeadMoE
from .magi2_config import EvaluationConfig, ModelConfig

INDEX_FILE = "model.safetensors.index.json"
_EXPERT_WEIGHTS = ("W_gate_up", "W_down")
_ROUTER_ROWS = ("router.weight", "router.expert_bias")


def _checkpoint_index(ckpt_dir: str) -> dict[str, str]:
    path = os.path.join(ckpt_dir, INDEX_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {INDEX_FILE} under {ckpt_dir}")
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    if not all(
        isinstance(s, str) and Path(s).name == s and s.endswith(".safetensors") for s in weight_map.values()
    ):
        raise ValueError("Expected local MAGI-2 safetensors shard filenames")
    return {name: os.path.join(ckpt_dir, shard) for name, shard in weight_map.items()}


def validate_assets(ec: EvaluationConfig) -> None:
    """Check local prerequisites before trying to allocate a resident transformer."""
    files = [
        Path(ec.model_path) / INDEX_FILE,
        Path(ec.audio_latent_stats_path),
        Path(ec.vae_model_path),
        Path(ec.txt_model_path) / "config.json",
        Path(ec.audio_vae_model_path) / "pretrained_weight" / "ear_vae_44k.pyt",
    ]
    if ec.video_decoder == "turbo":
        files.extend(Path(ec.turbo_vae_model_path) / f for f in ("config.json", "model.safetensors"))
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("MAGI-2 482B expects base/ (not preview/). Missing: " + ", ".join(missing))
    text_root = Path(ec.txt_model_path)
    if not (text_root / "model.safetensors").is_file():
        text_weights = set(_checkpoint_index(ec.txt_model_path).values())
        if not text_weights or not all(Path(p).is_file() for p in text_weights):
            raise FileNotFoundError(f"Incomplete Qwen3.5-27B checkpoint at {text_root}")


def _moe_owner(model: Magi2Transformer, name: str) -> tuple[MultiHeadMoE, str] | None:
    """The MoE a parameter name belongs to and its name inside it, if any."""
    prefix, sep, local = name.partition(".moe_mlp.")
    if not sep:
        return None
    return model.get_submodule(prefix + ".moe_mlp"), local


def checkpoint_layout(model: Magi2Transformer) -> dict[str, tuple[tuple[int, ...], str]]:
    """Global on-disk shapes, even when this process holds only a subset of expert heads."""
    layout = {}
    for name, tensor in model.state_dict().items():
        shape = tuple(tensor.shape)
        owner = _moe_owner(model, name)
        if owner and owner[1] in _EXPERT_WEIGHTS + _ROUTER_ROWS:
            moe, _ = owner
            shape = (moe.num_heads * moe.num_experts, *shape[1:])
        layout[name] = (shape, {torch.bfloat16: "BF16", torch.float32: "F32"}[tensor.dtype])
    return layout


def validate_shards(model: Magi2Transformer, ckpt_dir: str) -> dict[str, list[str]]:
    """Inspect only headers. A truncated bank must never silently turn into zero-padded experts."""
    index = _checkpoint_index(ckpt_dir)
    layout = checkpoint_layout(model)
    missing = sorted(set(layout) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} MAGI-2 tensors missing from {ckpt_dir}, e.g. {missing[:5]}")
    by_file = defaultdict(list)
    for name in layout:
        by_file[index[name]].append(name)
    for path, names in by_file.items():
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        with safe_open(path, framework="pt", device="cpu") as f:
            for name in names:
                view = f.get_slice(name)
                actual = (tuple(view.get_shape()), view.get_dtype())
                if actual != layout[name]:
                    raise ValueError(f"{name}: checkpoint {actual}, expected {layout[name]}")
    return dict(by_file)


def describe_model(config: ModelConfig, ranks: int, ckpt_dir: str | None = None, *, block_prefetch=False) -> dict:
    """CPU-only preflight in a single process. Compute storage, not peak runtime memory."""
    if parallel.world_size() != 1:
        raise ValueError("Use a single process for offline inspection")
    if ranks <= 0 or config.num_heads_kv % ranks or config.moe_config.num_heads % ranks:
        raise ValueError("Rank count must divide both KV heads and MoE heads")
    with torch.device("meta"):
        model = Magi2Transformer(config)
    weights = model.state_dict()
    routed = sum(t.nbytes for key, t in weights.items() if key.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")))
    total = sum(t.nbytes for t in weights.values())
    report = {
        "parameters": sum(t.numel() for t in model.parameters()),
        "tensors": len(weights),
        "dit_bytes": total,
        "expert_bytes": routed,
        "replicated_bytes": total - routed,
        "world_size": ranks,
        "dit_resident_gib_per_rank": round((total - routed + routed // ranks) / 2**30, 3),
        "shards_checked": len(validate_shards(model, ckpt_dir)) if ckpt_dir is not None else 0,
    }
    if block_prefetch:
        from .prefetch import prefetch_layout

        report["block_prefetch_per_rank"] = prefetch_layout(model, expert_shards=ranks)
    return report


def _read(f, model: Magi2Transformer, name: str, target: torch.Tensor) -> torch.Tensor:
    owner = _moe_owner(model, name)
    if owner is None or not (owner[1] in _EXPERT_WEIGHTS or owner[1] in _ROUTER_ROWS):
        return f.get_tensor(name)
    moe, local = owner
    E = moe.num_experts
    if local in _ROUTER_ROWS:
        first, last = 0, moe.num_heads
    else:
        first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
    rows = f.get_slice(name)[first * E : max(first, last) * E]
    if rows.shape[0] < target.shape[0]:
        rows = torch.cat([rows, rows.new_zeros(target.shape[0] - rows.shape[0], *rows.shape[1:])])
    return rows


@torch.no_grad()
def load_model(config: ModelConfig, ckpt_dir: str, device: torch.device, *,
               block_prefetch: bool = False, pin_memory: bool = True) -> Magi2Transformer:
    """Build the model on ``device`` and fill it from ``ckpt_dir``; every parameter and buffer must be found."""
    with torch.device("meta"):
        model = Magi2Transformer(config)
    by_file = validate_shards(model, ckpt_dir)
    if device.type != "cpu" and not block_prefetch:
        required = sum(t.nbytes for t in model.state_dict().values())
        free, _ = torch.get_device_module(device).mem_get_info(device)
        if required > free:
            raise RuntimeError(
                f"Resident 482B DiT alone needs {required / 2**30:.2f} GiB on {device}, "
                f"only {free / 2**30:.2f} GiB free. No expert offload or quantization is enabled."
            )
    # Prefetch uses read-only, rank-local safetensors views. Never allocate a second
    # full set of CPU weights or materialize the whole model on the accelerator.
    host = torch.device("cpu")
    if block_prefetch:
        model.pre_adapter.to_empty(device=host)
    else:
        model.to_empty(device=device)
    model.reset_buffers()

    stream_quant_moe = (
        block_prefetch
        and device.type == "npu"
        and os.environ.get("MAGI2_QUANT_MOE", "off").strip().lower() == "w8a8"
    )
    stream_quant_linear = (
        block_prefetch
        and device.type == "npu"
        and os.environ.get("MAGI2_QUANT_LINEAR", "off").strip().lower() == "w8a8"
    )
    skip_dense_linear = os.environ.get("MAGI2_QUANT_SKIP_DENSE_LAYERS", "0") == "1"
    dense_layer_set = set(range(config.num_layers)) - set(config.moe_config.moe_layers)
    if stream_quant_moe or stream_quant_linear:
        import torch_npu
        from .magi2 import GroupedLinear
        from .quant import QUANT_LINEAR_ATTRS, QuantGroupedLinearW8A8, quantize_expert_tensor_w8a8

    def _quantizable_linear_owner(tensor_name: str):
        if not stream_quant_linear or not tensor_name.startswith("block.layers.") or not tensor_name.endswith(".weight"):
            return None
        mod_path = tensor_name[: -len(".weight")]
        parent_path, _, attr = mod_path.rpartition(".")
        if attr not in QUANT_LINEAR_ATTRS:
            return None
        if skip_dense_linear:
            parts = mod_path.split(".")
            if len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) in dense_layer_set:
                return None
        mod = model.get_submodule(mod_path)
        if isinstance(mod, GroupedLinear) and mod.weight.dtype == torch.bfloat16:
            return parent_path, attr, mod
        return None

    targets = model.state_dict()
    quant_scales: dict[str, tuple[MultiHeadMoE, str, torch.Tensor]] = {}
    quant_linears: dict[str, tuple[str, str, torch.nn.Module]] = {}
    shard_items = sorted(by_file.items())
    for shard_i, (path, names) in enumerate(shard_items, 1):
        with safe_open(path, framework="pt") as f:
            for name in names:
                target = targets[name]
                tensor = _read(f, model, name, target)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, model {tuple(target.shape)} {target.dtype}"
                    )
                lin_owner = _quantizable_linear_owner(name)
                if stream_quant_moe and name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                    owner = _moe_owner(model, name)
                    assert owner is not None
                    moe_mod, local_name = owner
                    wq_t, ws_bf16 = quantize_expert_tensor_w8a8(tensor, device)
                    del tensor
                    targets[name] = wq_t
                    quant_scales[name] = (moe_mod, local_name + "_scale", ws_bf16)
                elif lin_owner is not None:
                    parent_path, attr, tmpl = lin_owner
                    qmod = QuantGroupedLinearW8A8.from_weight_tensor(tensor, tmpl, device)
                    del tensor
                    targets.pop(name)
                    quant_linears[name] = (parent_path, attr, qmod)
                elif block_prefetch:
                    targets[name] = tensor
                else:
                    target.copy_(tensor)
        if stream_quant_moe or stream_quant_linear:
            # Keep all 8 ranks locked on the same 24 GiB shard so Linux page cache never thrashes!
            parallel.barrier()
            if shard_i == 1 or shard_i % 10 == 0 or shard_i == len(shard_items):
                print_rank_0(f"[magi2] streamed & W8A8-quantized shard {shard_i}/{len(shard_items)}")
    n_targets = len(targets) + len(quant_linears)
    if block_prefetch:
        from .prefetch import install_prefetch
        from .quant import quantize_model_for_npu

        if stream_quant_moe or stream_quant_linear:
            # Replace quantized modules/parameters before load_state_dict(assign=True).
            for name, (moe_mod, scale_name, ws_bf16) in quant_scales.items():
                local_name = scale_name[: -len("_scale")]
                setattr(moe_mod, local_name, torch.nn.Parameter(targets.pop(name), requires_grad=False))
                moe_mod.register_buffer(scale_name, ws_bf16)
                moe_mod.quant_mode = "w8a8"
            quant_scales.clear()
            for parent_path, attr, qmod in quant_linears.values():
                setattr(model.get_submodule(parent_path), attr, qmod)
            n_lin_streamed = len(quant_linears)
            quant_linears.clear()
            torch.npu.empty_cache()
            model.load_state_dict(targets, strict=False, assign=True)
            print_rank_0(
                f"[magi2] streaming shard W8A8 done (moe={stream_quant_moe}, linear={n_lin_streamed}, "
                f"audio slices BF16, mHC/router/sinks/adapters FP32)"
            )
        else:
            model.load_state_dict(targets, strict=True, assign=True)
        del targets
        model.requires_grad_(False)
        quantize_model_for_npu(model, device)
        install_prefetch(model, device, pin_memory=pin_memory)
    print_rank_0(f"[magi2] loaded {n_targets} tensors from {ckpt_dir}")
    return model.eval().requires_grad_(False)
