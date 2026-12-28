# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""MAGI-2 TurboVAED video decoder with multi-rank temporal tile parallelism on 950 DT."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from einops import rearrange

from .parallel import Magi2ParallelGroup

_WAN22_LATENT_MEAN = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
_WAN22_LATENT_STD = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)

_MINDIESD_NORM_ACT = None
_MINDIESD_CHECKED = False


def _try_mindiesd_norm_act(x: torch.Tensor, eps: float, activation: nn.Module | None) -> torch.Tensor | None:
    global _MINDIESD_NORM_ACT, _MINDIESD_CHECKED
    if not _MINDIESD_CHECKED:
        _MINDIESD_CHECKED = True
        try:
            from mindiesd import channel_rms_norm_act

            _MINDIESD_NORM_ACT = channel_rms_norm_act
        except ImportError:
            _MINDIESD_NORM_ACT = None
    if _MINDIESD_NORM_ACT is None:
        return None
    act = {nn.SiLU: "silu", nn.ReLU: "relu"}.get(type(activation))
    if activation is not None and act is None:
        return None
    return _MINDIESD_NORM_ACT(x, eps, act, fused=None)


def turbo_unpatchify(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    if patch_size == 1:
        return x
    batch, patched_c, frames, h, w = x.shape
    c = patched_c // (patch_size * patch_size)
    x = x.view(batch, c, patch_size, patch_size, frames, h, w)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    return x.view(batch, c, frames, h * patch_size, w * patch_size)


class _RMSNorm(nn.Module):
    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, activation: nn.Module | None = None) -> torch.Tensor:
        if x.device.type == "npu" and not torch.is_grad_enabled():
            fused = _try_mindiesd_norm_act(x, self.eps, activation)
            if fused is not None:
                return fused
        variance = x.float().pow(2).mean(1, keepdim=True)
        y = (x * torch.rsqrt(variance + self.eps)).to(x.dtype)
        return y if activation is None else activation(y)


class _CausalConv3d(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size: int | tuple[int, int, int] = 3, stride: int | tuple[int, int, int] = 1, *, is_causal: bool = False):
        super().__init__()
        if is_causal:
            raise ValueError("Released MAGI-2 TurboVAED is non-causal")
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size,) * 3
        stride = stride if isinstance(stride, tuple) else (stride,) * 3
        self.conv = nn.Conv3d(in_c, out_c, self.kernel_size, stride=stride, padding=(0, self.kernel_size[1] // 2, self.kernel_size[2] // 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tpad = (self.kernel_size[0] - 1) // 2
        if tpad:
            x = torch.cat([x[:, :, :1].repeat(1, 1, tpad, 1, 1), x, x[:, :, -1:].repeat(1, 1, tpad, 1, 1)], dim=2)
        return self.conv(x)


class _ResNetBlock3d(nn.Module):
    def __init__(self, in_c: int, out_c: int | None = None, *, is_upsampler_modified: bool = False, is_causal: bool = False):
        super().__init__()
        out_c = out_c or in_c
        self.nonlinearity = nn.SiLU()
        self.replace_nonlinearity = nn.ReLU()
        self.is_upsampler_modified = is_upsampler_modified
        self.norm1 = _RMSNorm()
        self.conv1 = _CausalConv3d(in_c, out_c, is_causal=is_causal)
        self.norm2 = _RMSNorm()
        self.conv2 = _CausalConv3d(out_c, out_c, is_causal=is_causal)
        self.norm3 = _RMSNorm(eps=1e-6) if in_c != out_c else None
        self.conv_shortcut = _CausalConv3d(in_c, out_c, kernel_size=1, is_causal=is_causal) if in_c != out_c else None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        act = self.replace_nonlinearity if self.is_upsampler_modified else self.nonlinearity
        x = self.conv2(self.norm2(self.conv1(self.norm1(inputs, act)), self.nonlinearity))
        res = self.norm3(inputs) if self.norm3 is not None else inputs
        if self.conv_shortcut is not None:
            res = self.conv_shortcut(res)
        return x + res


class _WanUpsample(nn.Upsample):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.float()).type_as(x)


class _WanResample(nn.Module):
    def __init__(self, channels: int, mode: str) -> None:
        super().__init__()
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(_WanUpsample(scale_factor=(2.0, 2.0), mode="nearest-exact"), nn.Conv2d(channels, channels, 3, padding=1))
        else:
            self.resample = nn.Identity()
        if mode == "upsample3d":
            self.time_conv = _CausalConv3d(channels, channels * 2, (3, 1, 1))

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        batch = x.shape[0]
        if self.mode == "upsample3d":
            x = rearrange(self.time_conv(x), "b (split c) t h w -> b c (t split) h w", split=2)
            if is_first_chunk:
                x = x[:, :, 1:]
        x = self.resample(rearrange(x, "b c t h w -> (b t) c h w"))
        return rearrange(x, "(b t) c h w -> b c t h w", b=batch)


class _MidBlock3d(nn.Module):
    def __init__(self, channels: int, num_layers: int, *, is_causal: bool):
        super().__init__()
        self.resnets = nn.ModuleList([_ResNetBlock3d(channels, is_causal=is_causal) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x)
        return x


class _UpBlock3d(nn.Module):
    def __init__(self, in_c: int, out_c: int, num_layers: int, *, spatio_temporal_scale: bool, spatio_only: bool, is_causal: bool):
        super().__init__()
        self.conv_in = _ResNetBlock3d(in_c, out_c, is_causal=is_causal) if in_c != out_c else None
        self.upsamplers = (
            nn.ModuleList([_WanResample(out_c, "upsample2d" if spatio_only else "upsample3d")])
            if spatio_temporal_scale
            else None
        )
        self.resnets = nn.ModuleList(
            [_ResNetBlock3d(out_c, is_upsampler_modified=spatio_temporal_scale, is_causal=is_causal) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        if self.conv_in is not None:
            x = self.conv_in(x)
        if self.upsamplers is not None:
            for up in self.upsamplers:
                x = up(x, is_first_chunk=is_first_chunk)
        for resnet in self.resnets:
            x = resnet(x)
        return x


class _TurboDecoder3d(nn.Module):
    def __init__(self, *, latent_channels: int, out_channels: int, block_out_channels: tuple[int, ...], layers_per_block: tuple[int, ...], spatio_temporal_scaling: tuple[bool, ...], spatio_only: tuple[bool, ...], patch_size: int, decoder_causal: bool, use_unpatchify: bool):
        super().__init__()
        if patch_size != 2 or not use_unpatchify:
            raise ValueError("MAGI-2 TurboVAED requires patch_size=2 and use_unpatchify=true")
        self.patch_size = patch_size
        blocks = tuple(reversed(block_out_channels))
        scaling = tuple(reversed(spatio_temporal_scaling))
        layers = tuple(reversed(layers_per_block))
        spatial_only = tuple(reversed(spatio_only))
        cur = blocks[0]
        self.conv_in = _CausalConv3d(latent_channels, cur, is_causal=decoder_causal)
        self.mid_block = _MidBlock3d(cur, layers[0], is_causal=decoder_causal)
        self.up_blocks = nn.ModuleList()
        for idx, out_c in enumerate(blocks):
            self.up_blocks.append(
                _UpBlock3d(cur, out_c, layers[idx + 1], spatio_temporal_scale=scaling[idx], spatio_only=spatial_only[idx], is_causal=decoder_causal)
            )
            cur = out_c
        self.norm_out = _RMSNorm()
        self.conv_act = nn.SiLU()
        self.conv_out = _CausalConv3d(cur, out_channels * patch_size * patch_size, is_causal=decoder_causal)

    def forward(self, x: torch.Tensor, *, is_first_chunk: bool) -> torch.Tensor:
        x = self.mid_block(self.conv_in(x))
        for block in self.up_blocks:
            x = block(x, is_first_chunk=is_first_chunk)
        return turbo_unpatchify(self.conv_out(self.norm_out(x, self.conv_act)), self.patch_size)


def extract_turbo_decoder_state_dict(checkpoint: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    state: Any = checkpoint.get("ema_state_dict") or checkpoint.get("state_dict") or checkpoint
    if not isinstance(state, dict):
        raise ValueError("TurboVAED checkpoint has no state dictionary")
    result = {}
    for k, v in state.items():
        target = k[7:] if k.startswith("module.") else k
        if target.startswith("decoder."):
            result[target] = v
    if not result:
        raise ValueError("TurboVAED checkpoint contains no decoder tensors")
    return result


class Magi2TurboVAEDecoder(nn.Module):
    """Distilled TurboVAED video decoder with built-in multi-rank temporal tile parallelism."""

    def __init__(
        self,
        config_path: str | Path,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        vae_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__()
        with Path(config_path).open(encoding="utf-8") as fh:
            cfg = json.load(fh)
        self.z_dim = int(cfg["latent_channels"])
        self.first_chunk_size = int(cfg["first_chunk_size"])
        self.step_size = int(cfg["step_size"])
        self.temporal_compression_ratio = int(cfg["temporal_compression_ratio"])
        self.spatial_compression_ratio = int(cfg["spatial_compression_ratio"])
        self.vae_group = vae_group or Magi2ParallelGroup(None, 1, 0, (0,), False)

        self.decoder = _TurboDecoder3d(
            latent_channels=self.z_dim,
            out_channels=int(cfg["out_channels"]),
            block_out_channels=tuple(cfg["decoder_block_out_channels"]),
            layers_per_block=tuple(cfg["decoder_layers_per_block"]),
            spatio_temporal_scaling=tuple(cfg["decoder_spatio_temporal_scaling"]),
            spatio_only=tuple(cfg["decoder_spatio_only"]),
            patch_size=int(cfg["patch_size"]),
            decoder_causal=bool(cfg["decoder_causal"]),
            use_unpatchify=bool(cfg["use_unpatchify"]),
        ).to(device=device, dtype=dtype)
        self.register_buffer("latent_mean", torch.tensor(_WAN22_LATENT_MEAN, dtype=torch.float32, device=device), persistent=False)
        self.register_buffer("latent_std", torch.tensor(_WAN22_LATENT_STD, dtype=torch.float32, device=device), persistent=False)

        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True, mmap=True)
        self.load_state_dict(extract_turbo_decoder_state_dict(ckpt), strict=True)
        self.eval().requires_grad_(False)

    def _prepare_latent(self, z: torch.Tensor) -> tuple[torch.Tensor, int]:
        dev = next(self.decoder.parameters()).device
        dtype = next(self.decoder.parameters()).dtype
        z = z.to(device=dev)
        z = z * self.latent_std.to(dev).view(1, self.z_dim, 1, 1, 1) + self.latent_mean.to(dev).view(1, self.z_dim, 1, 1, 1)
        z = z.to(dtype)
        first, step = self.first_chunk_size, self.step_size
        frames = z.shape[2]
        if frames < first:
            pad = first - frames
        elif (frames - first) % step:
            pad = step - (frames - first) % step
        else:
            pad = 0
        if pad:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        return z, pad

    def _descriptors(self, frames: int) -> list[tuple[int, int, bool, int, int]]:
        first, step, overlap = self.first_chunk_size, self.step_size, self.temporal_compression_ratio
        if frames == first:
            return [(0, frames, True, 0, 0)]
        desc = [(0, first + 1, True, 0, overlap)]
        for idx in range(first, frames, step):
            last = (idx + step) == frames
            desc.append((idx - 1, idx + step if last else idx + step + 1, False, overlap, 0 if last else overlap))
        return desc

    def _decode_one(self, z: torch.Tensor, left: int, right: int, is_first: bool, crop_l: int, crop_r: int) -> torch.Tensor:
        out = self.decoder(z[:, :, left:right], is_first_chunk=is_first)
        end = out.shape[2] - crop_r if crop_r else out.shape[2]
        return out[:, :, crop_l:end].contiguous()

    @torch.inference_mode()
    def decode(self, z: torch.Tensor, *, output_offload: bool = False) -> torch.Tensor | None:
        z, pad = self._prepare_latent(z)
        descs = self._descriptors(z.shape[2])

        if self.vae_group.world_size > 1 and dist.is_available() and dist.is_initialized():
            # P1: distribute temporal chunks across all 4/8 ranks and gather to rank 0!
            world = self.vae_group.world_size
            rank = self.vae_group.rank
            my_chunks: dict[int, torch.Tensor] = {}
            for chunk_idx, (l, r, is_first, cl, cr) in enumerate(descs):
                if chunk_idx % world == rank:
                    my_chunks[chunk_idx] = self._decode_one(z, l, r, is_first, cl, cr)

            # Collect on rank 0 using P2P send/recv (chunks have different frame counts: first vs step).
            dst_global = dist.get_global_rank(self.vae_group.group, 0)
            all_chunks: list[torch.Tensor | None] = [None] * len(descs)
            for chunk_idx, (l, r, is_first, cl, cr) in enumerate(descs):
                owner = chunk_idx % world
                src_global = dist.get_global_rank(self.vae_group.group, owner)
                if owner == 0:
                    if rank == 0:
                        t = my_chunks[chunk_idx]
                        all_chunks[chunk_idx] = t.cpu() if output_offload else t
                elif rank == owner:
                    tensor = my_chunks[chunk_idx]
                    shape_t = torch.tensor(list(tensor.shape), dtype=torch.int64, device=tensor.device)
                    dist.send(shape_t, dst=dst_global, group=self.vae_group.group)
                    dist.send(tensor, dst=dst_global, group=self.vae_group.group)
                elif rank == 0:
                    shape_t = torch.empty(5, dtype=torch.int64, device=z.device)
                    dist.recv(shape_t, src=src_global, group=self.vae_group.group)
                    recv_buf = torch.empty(tuple(int(v) for v in shape_t.tolist()), dtype=z.dtype, device=z.device)
                    dist.recv(recv_buf, src=src_global, group=self.vae_group.group)
                    all_chunks[chunk_idx] = recv_buf.cpu() if output_offload else recv_buf
            if rank != 0:
                return None
            out = torch.cat([c for c in all_chunks if c is not None], dim=2)
        else:
            chunks = []
            for l, r, is_first, cl, cr in descs:
                t = self._decode_one(z, l, r, is_first, cl, cr)
                chunks.append(t.cpu() if output_offload else t)
            out = torch.cat(chunks, dim=2)

        if pad:
            out = out[:, :, : -pad * self.temporal_compression_ratio]
        return out

    forward = decode
