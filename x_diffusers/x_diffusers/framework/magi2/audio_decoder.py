# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Native Stable Audio Open (Oobleck) decoder for MAGI-2 Preview."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from diffusers import AutoencoderOobleck
from safetensors import safe_open

_CHECKPOINT_PREFIX = "pretransform.model.decoder."
_BLOCK_COMPONENTS = {0: "snake1", 1: "conv_t1"}
_RESIDUAL_COMPONENTS = {0: "snake1", 1: "conv1", 2: "snake2", 3: "conv2"}


def convert_stable_audio_decoder_key(key: str) -> str | None:
    if not key.startswith(_CHECKPOINT_PREFIX):
        return None
    parts = key[len(_CHECKPOINT_PREFIX) :].split(".")
    if len(parts) < 3 or parts[0] != "layers":
        raise ValueError(f"Unsupported Stable Audio decoder key: {key}")
    layer = int(parts[1])
    tail = parts[2:]
    if layer == 0 and len(tail) == 1:
        return f"conv1.{tail[0]}"
    if 1 <= layer <= 5:
        block = layer - 1
        if len(tail) == 3 and tail[0] == "layers":
            return f"block.{block}.{_BLOCK_COMPONENTS[int(tail[1])]}.{tail[2]}"
        if len(tail) == 5 and tail[0] == "layers" and tail[2] == "layers":
            residual = int(tail[1]) - 1
            if residual not in (1, 2, 3):
                raise ValueError(f"Unsupported Stable Audio residual key: {key}")
            return f"block.{block}.res_unit{residual}.{_RESIDUAL_COMPONENTS[int(tail[3])]}.{tail[4]}"
    if layer == 6 and len(tail) == 1:
        return f"snake1.{tail[0]}"
    if layer == 7 and len(tail) == 1:
        return f"conv2.{tail[0]}"
    raise ValueError(f"Unsupported Stable Audio decoder key: {key}")


def convert_stable_audio_decoder_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        target = convert_stable_audio_decoder_key(key)
        if target is None:
            continue
        if target in converted:
            raise ValueError(f"Duplicate converted Stable Audio key: {target}")
        if target.endswith((".alpha", ".beta")):
            value = value.reshape(1, -1, 1)
        converted[target] = value
    return converted


def _load_oobleck_config(model_path: Path) -> tuple[dict[str, Any], int]:
    with (model_path / "model_config.json").open(encoding="utf-8") as fh:
        full_cfg = json.load(fh)
    pre = full_cfg["model"]["pretransform"]
    cfg = pre["config"]
    dec_cfg = cfg["decoder"]["config"]
    sample_rate = int(full_cfg["sample_rate"])
    strides = list(dec_cfg["strides"])
    downsampling_ratio = int(cfg["downsampling_ratio"])
    kwargs = {
        "encoder_hidden_size": int(cfg["encoder"]["config"]["channels"]),
        "downsampling_ratios": strides,
        "channel_multiples": list(dec_cfg["c_mults"]),
        "decoder_channels": int(dec_cfg["channels"]),
        "decoder_input_channels": int(dec_cfg["latent_dim"]),
        "audio_channels": int(dec_cfg["out_channels"]),
        "sampling_rate": sample_rate,
    }
    return kwargs, downsampling_ratio


class Magi2AudioDecoder(nn.Module):
    """Decodes MAGI-2 64-ch audio latents to 44.1 kHz stereo waveforms."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        model_path = Path(model_path)
        oobleck_kwargs, self.downsampling_ratio = _load_oobleck_config(model_path)
        self.sample_rate = int(oobleck_kwargs["sampling_rate"])
        autoencoder = AutoencoderOobleck(**oobleck_kwargs)
        self.decoder = autoencoder.decoder.to(device=device, dtype=dtype)
        del autoencoder

        selected: dict[str, torch.Tensor] = {}
        with safe_open(str(model_path / "model.safetensors"), framework="pt", device="cpu") as ckpt:
            for key in ckpt.keys():
                if key.startswith(_CHECKPOINT_PREFIX):
                    selected[key] = ckpt.get_tensor(key)
        converted = {
            k: v.to(device=device, dtype=dtype) for k, v in convert_stable_audio_decoder_state_dict(selected).items()
        }
        self.decoder.load_state_dict(converted, strict=True)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        param = next(self.decoder.parameters())
        return self.decoder(latents.to(device=param.device, dtype=param.dtype))

    forward = decode
