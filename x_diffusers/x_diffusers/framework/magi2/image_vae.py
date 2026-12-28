# SPDX-License-Identifier: Apache-2.0
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Self-contained Wan2.2 VAE (``vae/Wan2.2_VAE.pth``) for MAGI-2 I2VA reference encoding."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

logger = logging.getLogger("xgen.magi2.image_vae")

CACHE_T = 2

_WAN22_LATENT_MEAN: tuple[float, ...] = (
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557,
    -0.1382, 0.0542, 0.2813, 0.0891, 0.1570, -0.0098, 0.0375, -0.1825,
    -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502,
    -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230,
    -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520, 0.3748,
    0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
)
_WAN22_LATENT_STD: tuple[float, ...] = (
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013,
    0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165, 0.8454, 0.4978,
    0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093,
    0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887,
    0.3971, 1.0600, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
)


class _CausalConv3d(nn.Conv3d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._padding = (
            self.padding[2],
            self.padding[2],
            self.padding[1],
            self.padding[1],
            2 * self.padding[0],
            0,
        )
        self.padding = (0, 0, 0)

    def forward(self, x, cache_x=None):
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        return super().forward(F.pad(x, padding))


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, channel_first: bool = True, images: bool = True, bias: bool = False):
        super().__init__()
        broadcast = (1, 1, 1) if not images else (1, 1)
        shape = (dim, *broadcast) if channel_first else (dim,)
        self.channel_first = channel_first
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(shape))
        self.bias = nn.Parameter(torch.zeros(shape)) if bias else 0.0

    def forward(self, x):
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias


class _Upsample(nn.Upsample):
    def forward(self, x):
        return super().forward(x.float()).type_as(x)


class _Resample(nn.Module):
    def __init__(self, dim: int, mode: str):
        super().__init__()
        self.mode = mode
        if mode in ("upsample2d", "upsample3d"):
            self.resample = nn.Sequential(
                _Upsample(scale_factor=(2.0, 2.0), mode="nearest-exact"),
                nn.Conv2d(dim, dim, 3, padding=1),
            )
            if mode == "upsample3d":
                self.time_conv = _CausalConv3d(dim, dim * 2, (3, 1, 1), padding=(1, 0, 0))
        elif mode in ("downsample2d", "downsample3d"):
            self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), nn.Conv2d(dim, dim, 3, stride=(2, 2)))
            if mode == "downsample3d":
                self.time_conv = _CausalConv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1), padding=(0, 0, 0))
        else:
            self.resample = nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        b, c, t, h, w = x.size()
        if self.mode == "upsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = "Rep"
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] != "Rep":
                    cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                if cache_x.shape[2] < 2 and feat_cache[idx] == "Rep":
                    cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)
                x = self.time_conv(x) if feat_cache[idx] == "Rep" else self.time_conv(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
                x = x.reshape(b, 2, c, t, h, w)
                x = torch.stack((x[:, 0], x[:, 1]), 3).reshape(b, c, t * 2, h, w)
        t = x.shape[2]
        x = rearrange(self.resample(rearrange(x, "b c t h w -> (b t) c h w")), "(b t) c h w -> b c t h w", t=t)
        if self.mode == "downsample3d" and feat_cache is not None:
            idx = feat_idx[0]
            if feat_cache[idx] is None:
                feat_cache[idx] = x.clone()
                feat_idx[0] += 1
            else:
                cache_x = x[:, :, -1:, :, :].clone()
                x = self.time_conv(torch.cat([feat_cache[idx][:, :, -1:, :, :], x], 2))
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
        return x


class _ResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.residual = nn.Sequential(
            _RMSNorm(in_dim, images=False),
            nn.SiLU(),
            _CausalConv3d(in_dim, out_dim, 3, padding=1),
            _RMSNorm(out_dim, images=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            _CausalConv3d(out_dim, out_dim, 3, padding=1),
        )
        self.shortcut = _CausalConv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        h = self.shortcut(x)
        for layer in self.residual:
            if isinstance(layer, _CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x + h


class _AttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = _RMSNorm(dim)
        self.to_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)
        nn.init.zeros_(self.proj.weight)

    def forward(self, x):
        identity = x
        b, c, t, h, w = x.size()
        x = self.norm(rearrange(x, "b c t h w -> (b t) c h w"))
        q, k, v = self.to_qkv(x).reshape(b * t, 1, c * 3, -1).permute(0, 1, 3, 2).contiguous().chunk(3, dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        x = self.proj(x.squeeze(1).permute(0, 2, 1).reshape(b * t, c, h, w))
        return rearrange(x, "(b t) c h w -> b c t h w", t=t) + identity


class _AvgDown3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.out_channels = out_c
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.factor = factor_t * factor_s * factor_s
        self.group_size = in_c * self.factor // out_c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad_t = (self.factor_t - x.shape[2] % self.factor_t) % self.factor_t
        x = F.pad(x, (0, 0, 0, 0, pad_t, 0))
        b, c, t, h, w = x.shape
        x = x.view(b, c, t // self.factor_t, self.factor_t, h // self.factor_s, self.factor_s, w // self.factor_s, self.factor_s)
        x = x.permute(0, 1, 3, 5, 7, 2, 4, 6).contiguous()
        x = x.view(b, self.out_channels, self.group_size, t // self.factor_t, h // self.factor_s, w // self.factor_s)
        return x.mean(dim=2)


class _DupUp3D(nn.Module):
    def __init__(self, in_c: int, out_c: int, factor_t: int, factor_s: int = 1):
        super().__init__()
        self.out_channels = out_c
        self.factor_t = factor_t
        self.factor_s = factor_s
        self.repeats = out_c * factor_t * factor_s * factor_s // in_c

    def forward(self, x: torch.Tensor, first_chunk: bool = False) -> torch.Tensor:
        x = x.repeat_interleave(self.repeats, dim=1)
        x = x.view(x.size(0), self.out_channels, self.factor_t, self.factor_s, self.factor_s, x.size(2), x.size(3), x.size(4))
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4).contiguous()
        x = x.view(x.size(0), self.out_channels, x.size(2) * self.factor_t, x.size(4) * self.factor_s, x.size(6) * self.factor_s)
        return x[:, :, self.factor_t - 1 :] if first_chunk else x


class _DownResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temperal_downsample=False, down_flag=False):
        super().__init__()
        self.avg_shortcut = _AvgDown3D(in_dim, out_dim, factor_t=2 if temperal_downsample else 1, factor_s=2 if down_flag else 1)
        mods = []
        for _ in range(mult):
            mods.append(_ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        if down_flag:
            mods.append(_Resample(out_dim, mode="downsample3d" if temperal_downsample else "downsample2d"))
        self.downsamples = nn.Sequential(*mods)

    def forward(self, x, feat_cache=None, feat_idx=None):
        x_copy = x.clone()
        for mod in self.downsamples:
            x = mod(x, feat_cache, feat_idx)
        return x + self.avg_shortcut(x_copy)


class _UpResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, mult, temporal_upsample=False, up_flag=False):
        super().__init__()
        self.avg_shortcut = _DupUp3D(in_dim, out_dim, factor_t=2 if temporal_upsample else 1, factor_s=2 if up_flag else 1) if up_flag else None
        mods = []
        for _ in range(mult):
            mods.append(_ResidualBlock(in_dim, out_dim, dropout))
            in_dim = out_dim
        if up_flag:
            mods.append(_Resample(out_dim, mode="upsample3d" if temporal_upsample else "upsample2d"))
        self.upsamples = nn.Sequential(*mods)

    def forward(self, x, feat_cache=None, feat_idx=None, first_chunk=False):
        x_main = x.clone()
        for mod in self.upsamples:
            x_main = mod(x_main, feat_cache, feat_idx)
        return x_main + self.avg_shortcut(x, first_chunk) if self.avg_shortcut is not None else x_main


class _Encoder3d(nn.Module):
    def __init__(self, dim=160, z_dim=96, dim_mult=(1, 2, 4, 4), num_res_blocks=2, temperal_downsample=(False, True, True), dropout=0.0):
        super().__init__()
        dims = [dim * u for u in [1] + list(dim_mult)]
        self.conv1 = _CausalConv3d(12, dims[0], 3, padding=1)
        self.downsamples = nn.Sequential(
            *[
                _DownResidualBlock(in_d, out_d, dropout, num_res_blocks, temperal_downsample[i] if i < len(temperal_downsample) else False, i != len(dim_mult) - 1)
                for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:]))
            ]
        )
        out_dim = dims[-1]
        self.middle = nn.Sequential(_ResidualBlock(out_dim, out_dim, dropout), _AttentionBlock(out_dim), _ResidualBlock(out_dim, out_dim, dropout))
        self.head = nn.Sequential(_RMSNorm(out_dim, images=False), nn.SiLU(), _CausalConv3d(out_dim, z_dim, 3, padding=1))

    def forward(self, x, feat_cache=None, feat_idx=None):
        if feat_idx is None:
            feat_idx = [0]
        if feat_cache is not None:
            idx = feat_idx[0]
            cache_x = x[:, :, -CACHE_T:, :, :].clone()
            if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
            x = self.conv1(x, feat_cache[idx])
            feat_cache[idx] = cache_x
            feat_idx[0] += 1
        else:
            x = self.conv1(x)
        for layer in self.downsamples:
            x = layer(x, feat_cache, feat_idx) if feat_cache is not None else layer(x)
        for layer in self.middle:
            x = layer(x, feat_cache, feat_idx) if (isinstance(layer, _ResidualBlock) and feat_cache is not None) else layer(x)
        for layer in self.head:
            if isinstance(layer, _CausalConv3d) and feat_cache is not None:
                idx = feat_idx[0]
                cache_x = x[:, :, -CACHE_T:, :, :].clone()
                if cache_x.shape[2] < 2 and feat_cache[idx] is not None:
                    cache_x = torch.cat([feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
                x = layer(x, feat_cache[idx])
                feat_cache[idx] = cache_x
                feat_idx[0] += 1
            else:
                x = layer(x)
        return x


class _Decoder3d(nn.Module):
    def __init__(self, dim=256, z_dim=48, dim_mult=(1, 2, 4, 4), num_res_blocks=2, temporal_upsample=(True, True, False), dropout=0.0):
        super().__init__()
        dims = [dim * u for u in [dim_mult[-1]] + list(dim_mult)[::-1]]
        self.conv1 = _CausalConv3d(z_dim, dims[0], 3, padding=1)
        self.middle = nn.Sequential(_ResidualBlock(dims[0], dims[0], dropout), _AttentionBlock(dims[0]), _ResidualBlock(dims[0], dims[0], dropout))
        self.upsamples = nn.Sequential(
            *[
                _UpResidualBlock(in_d, out_d, dropout, num_res_blocks + 1, temporal_upsample[i] if i < len(temporal_upsample) else False, i != len(dim_mult) - 1)
                for i, (in_d, out_d) in enumerate(zip(dims[:-1], dims[1:]))
            ]
        )
        self.head = nn.Sequential(_RMSNorm(dims[-1], images=False), nn.SiLU(), _CausalConv3d(dims[-1], 12, 3, padding=1))


class _WanVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.z_dim = 48
        self.encoder = _Encoder3d(160, 96, (1, 2, 4, 4), 2, (False, True, True), 0.0)
        self.conv1 = _CausalConv3d(96, 96, 1)
        self.conv2 = _CausalConv3d(48, 48, 1)
        self.decoder = _Decoder3d(256, 48, (1, 2, 4, 4), 2, (True, True, False), 0.0)

    def encode(self, x, scale):
        n_enc = sum(1 for m in self.encoder.modules() if isinstance(m, _CausalConv3d))
        feat_map = [None] * n_enc
        x = rearrange(x, "b c f (h q) (w r) -> b (c r q) f h w", q=2, r=2)
        t = x.shape[2]
        out = None
        for i in range(1 + (t - 1) // 4):
            idx = [0]
            sl = x[:, :, :1] if i == 0 else x[:, :, 1 + 4 * (i - 1) : 1 + 4 * i]
            part = self.encoder(sl, feat_cache=feat_map, feat_idx=idx)
            out = part if out is None else torch.cat([out, part], dim=2)
        mu, log_var = self.conv1(out).chunk(2, dim=1)
        mu = (mu - scale[0].view(1, self.z_dim, 1, 1, 1)) * scale[1].view(1, self.z_dim, 1, 1, 1)
        return mu, log_var


class Magi2WanImageVAE(nn.Module):
    """Loads ``vae/Wan2.2_VAE.pth`` natively for MAGI-2 I2VA reference image encoding."""

    def __init__(self, vae_path: str, *, dtype: torch.dtype = torch.float32, device: str | torch.device = "cpu"):
        super().__init__()
        model = _WanVAE()
        state = torch.load(vae_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
        self.model = model.to(device=device, dtype=dtype).eval()
        self.model.requires_grad_(False)
        self.register_buffer("_latent_mean", torch.tensor(_WAN22_LATENT_MEAN, dtype=dtype, device=device), persistent=False)
        self.register_buffer("_latent_inv_std", torch.tensor([1.0 / s for s in _WAN22_LATENT_STD], dtype=dtype, device=device), persistent=False)

    @torch.inference_mode()
    def encode_video(self, video: torch.Tensor, *, use_sample: bool = False) -> torch.Tensor:
        w = self.model.encoder.conv1.weight
        video = video.to(device=w.device, dtype=w.dtype)
        mu, log_var = self.model.encode(video, [self._latent_mean.to(w.device), self._latent_inv_std.to(w.device)])
        if use_sample:
            std = torch.exp(0.5 * log_var)
            mu = mu + std * torch.randn_like(std)
        return mu
