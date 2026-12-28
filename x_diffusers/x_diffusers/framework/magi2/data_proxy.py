# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Native packing helpers for the MAGI-2 Preview transformer.

Tokens per sample follow VIDEO -> AUDIO -> TEXT -> (optional RefImage special+image pairs).
NPU-optimized: ``cu_seqlens`` stays on CPU and static coords/modality mappings are
optionally cached across all denoising steps via ``step_cache``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from typing import Any, Literal

import torch
import torch.nn.functional as F
from einops import rearrange

from .attention import VarlenHandler
from .modeling import Modality
from .runtime_950 import magi2_device_type


@dataclass(frozen=True)
class Magi2PreviewDataProxyConfig:
    t_patch_size: int = 1
    patch_size: int = 1
    spatial_rope_interpolation: Literal["inter", "extra"] = "extra"
    add_time_token: bool = False
    time_channel_dim: int = 64
    time_aligned_rope: bool = False
    audio_latent_fps: float = 25.0
    time_pos_fps: float = 3.125
    vae_first_latent_is_image: bool = True
    video_fps: float = 25.0


@dataclass
class ModelInput:
    x_t: torch.Tensor
    audio_x_t: torch.Tensor
    audio_feat_len: torch.Tensor | Sequence[int]
    txt_feat: torch.Tensor
    txt_feat_len: torch.Tensor | Sequence[int]
    t: torch.Tensor
    ref_audio_feat: torch.Tensor | None = None
    ref_audio_feat_len: torch.Tensor | Sequence[int] | None = None
    ref_video_feat: torch.Tensor | None = None
    ref_video_feat_len: torch.Tensor | Sequence[int] | None = None
    per_token_video_t: torch.Tensor | None = None
    per_token_audio_t: torch.Tensor | None = None
    ref_image_feat: torch.Tensor | None = None
    ref_image_feat_len: torch.Tensor | None = None
    ref_image_special_token_embedding: torch.Tensor | None = None


def _to_int(value: int | torch.Tensor) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().reshape(-1)[0].item())
    return int(value)


def _length_at(value: torch.Tensor | Sequence[int], index: int) -> int:
    if isinstance(value, torch.Tensor) and value.ndim == 0:
        if index:
            raise IndexError("scalar length only describes one sample")
        return _to_int(value)
    return _to_int(value[index])


def _pad_cat(tensors: list[torch.Tensor], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if not tensors:
        return torch.empty(0, 0, device=device, dtype=dtype)
    max_channel = max(t.shape[-1] for t in tensors)
    return torch.cat(
        [F.pad(t.to(device=device, dtype=dtype), (0, max_channel - t.shape[-1])) for t in tensors],
        dim=0,
    )


def _segment_paint(
    values: list[int],
    seqlens: list[int],
    *,
    dtype: torch.dtype,
    device: torch.device,
    output_size: int,
) -> torch.Tensor:
    mapping = torch.empty(output_size, dtype=dtype, device=device)
    offset = 0
    for val, seqlen in zip(values, seqlens, strict=True):
        mapping[offset : offset + seqlen] = int(val)
        offset += seqlen
    if offset != output_size:
        raise ValueError(f"segment lengths total {offset}, expected {output_size}")
    return mapping


def _seqlens_to_cu_seqlens(seqlens: list[int], device: torch.device | None = None) -> torch.Tensor:
    lengths = torch.tensor(seqlens, dtype=torch.int32, device=device)
    return F.pad(torch.cumsum(lengths, dim=0), (1, 0))


def _len_to_list(value: torch.Tensor) -> list[int]:
    return [int(item) for item in value.detach().to(torch.long).reshape(-1).tolist()]


def get_coords(
    shape: tuple[int, int, int],
    ref_feat_shape: tuple[int, int, int],
    offset_thw: tuple[int, int, int] = (0, 0, 0),
    *,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    time_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    ori_t, ori_h, ori_w = shape
    ref_t, ref_h, ref_w = ref_feat_shape
    offset_t, offset_h, offset_w = offset_thw
    if time_positions is None:
        time_range = torch.arange(ori_t, device=device, dtype=dtype) + offset_t
    else:
        time_range = time_positions.to(device=device, dtype=dtype) + offset_t
    height_range = torch.arange(ori_h, device=device, dtype=dtype) + offset_h
    width_range = torch.arange(ori_w, device=device, dtype=dtype) + offset_w
    tg, hg, wg = torch.meshgrid(time_range, height_range, width_range, indexing="ij")
    coords = torch.stack((tg, hg, wg), dim=-1).reshape(-1, 3)
    metadata = torch.tensor((ori_t, ori_h, ori_w, ref_t, ref_h, ref_w), device=device, dtype=dtype)
    return torch.cat((coords, metadata.expand(coords.shape[0], -1)), dim=-1)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.to(torch.float32) * 1000.0
    half = dim // 2
    frequencies = torch.exp(
        -math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=position.device) / half
    )
    arguments = position[:, None].float() * frequencies[None]
    embedding = torch.cat((torch.cos(arguments), torch.sin(arguments)), dim=-1)
    if dim % 2:
        embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=-1)
    return embedding


def _patchify_3d(x: torch.Tensor, t_patch_size: int, patch_size: int) -> torch.Tensor:
    kernel = (t_patch_size, patch_size, patch_size)
    if x.ndim != 5:
        raise ValueError(f"expected [B,C,T,H,W], got {tuple(x.shape)}")
    if not all(s >= k for s, k in zip(x.shape[2:], kernel, strict=True)):
        return torch.empty(x.shape[0], 0, x.shape[1] * math.prod(kernel), device=x.device, dtype=x.dtype)
    patches = x.unfold(2, t_patch_size, t_patch_size).unfold(3, patch_size, patch_size).unfold(4, patch_size, patch_size)
    patches = patches.permute(0, 2, 3, 4, 1, 5, 6, 7).contiguous()
    return patches.reshape(x.shape[0], -1, x.shape[1] * math.prod(kernel))


@dataclass
class SingleData:
    video_x_t: torch.Tensor
    audio_x_t: torch.Tensor
    audio_feat_len: int
    txt_feat: torch.Tensor
    txt_feat_len: int
    t: int
    h: int
    w: int
    patch_size: int
    t_patch_size: int
    spatial_rope_interpolation: Literal["inter", "extra"]
    diffusion_t: torch.Tensor | None = None
    per_token_video_t: torch.Tensor | None = None
    per_token_audio_t: torch.Tensor | None = None
    time_channel_dim: int = 0
    vae_first_latent_is_image: bool = True
    video_fps: float = 25.0
    time_pos_fps: float = 3.125
    ref_image_feats: list[torch.Tensor] | None = None
    ref_image_feat_lens: list[list[int]] | None = None
    ref_image_special_tokens: list[torch.Tensor] | None = None

    def __post_init__(self) -> None:
        self.video_token_num = self.video_x_t.shape[0]
        self.origin_audio_feat_len = self.audio_x_t.shape[0]
        self.audio_x_t = self.audio_x_t[: self.audio_feat_len]
        self.txt_feat = self.txt_feat[: self.txt_feat_len]
        if self.per_token_audio_t is not None:
            self.per_token_audio_t = self.per_token_audio_t[: self.audio_feat_len]
        self.ref_image_feats = self.ref_image_feats or []
        self.ref_image_feat_lens = self.ref_image_feat_lens or []
        self.ref_image_special_tokens = self.ref_image_special_tokens or []
        self.ref_image_token_nums = [math.prod(fl) for fl in self.ref_image_feat_lens]
        self.ref_image_feats = [
            f[:tn] for f, tn in zip(self.ref_image_feats, self.ref_image_token_nums, strict=True)
        ]
        self.num_ref_images = len(self.ref_image_feats)
        self.total_ref_image_feat_len = sum(self.ref_image_token_nums)
        self.video_channel = self.video_x_t.shape[-1]
        self.audio_channel = self.audio_x_t.shape[-1]

    @property
    def device(self) -> torch.device:
        return self.video_x_t.device

    @property
    def default_dtype(self) -> torch.dtype:
        return self.video_x_t.dtype

    @property
    def add_time_token(self) -> bool:
        return self.diffusion_t is not None

    @property
    def total_token_num(self) -> int:
        total = self.video_token_num + self.audio_feat_len + self.txt_feat_len
        total += self.total_ref_image_feat_len + self.num_ref_images
        return total + int(self.add_time_token)

    @property
    def feat_to_cat(self) -> list[torch.Tensor]:
        tensors = [self.video_x_t, self.audio_x_t, self.txt_feat]
        for idx in range(self.num_ref_images):
            tensors.append(self.ref_image_special_tokens[idx])
            tensors.append(self.ref_image_feats[idx])
        if self.add_time_token:
            assert self.diffusion_t is not None
            tensors.append(self.diffusion_t.to(device=self.device, dtype=self.default_dtype).reshape(1, 1))
        return tensors

    @property
    def modality_map_seqlens(self) -> tuple[list[int], list[int]]:
        seqlens = [self.video_token_num, self.audio_feat_len, self.txt_feat_len]
        modalities = [int(Modality.VIDEO), int(Modality.AUDIO), int(Modality.TEXT)]
        for idx in range(self.num_ref_images):
            seqlens.extend((1, self.ref_image_token_nums[idx]))
            modalities.extend((int(Modality.TEXT), int(Modality.VIDEO)))
        if self.add_time_token:
            seqlens.append(1)
            modalities.append(int(Modality.TIME))
        return seqlens, modalities

    @property
    def coords_to_cat(self) -> list[torch.Tensor]:
        t_steps = self.t // self.t_patch_size
        h_steps = self.h // self.patch_size
        w_steps = self.w // self.patch_size
        video_h_ref, video_w_ref = (32, 32) if self.spatial_rope_interpolation == "inter" else (h_steps, w_steps)
        video_coords = get_coords(
            (t_steps, h_steps, w_steps),
            (t_steps, video_h_ref, video_w_ref),
            device=self.device,
            dtype=self.default_dtype,
        )
        magic_audio_ref_t = (self.audio_feat_len - 1) // 8 + 1
        audio_coords = get_coords(
            (self.audio_feat_len, 1, 1),
            (magic_audio_ref_t // self.t_patch_size, 1, 1),
            device=self.device,
            dtype=self.default_dtype,
        )
        coords = [
            video_coords,
            audio_coords,
            get_coords(
                (self.txt_feat_len, 1, 1),
                (1, 1, 1),
                offset_thw=(-self.txt_feat_len, 0, 0),
                device=self.device,
                dtype=self.default_dtype,
            ),
        ]
        for idx in range(self.num_ref_images):
            token_len = self.ref_image_token_nums[idx]
            if len(self.ref_image_feat_lens[idx]) >= 2:
                image_h, image_w = self.ref_image_feat_lens[idx][:2]
            else:
                image_h = image_w = math.ceil(math.sqrt(token_len))
            time_offset = t_steps + 2 + idx
            coords.append(
                torch.tensor(
                    [[time_offset, -1, -1, 1, image_h, image_w, 1, image_h, image_w]],
                    device=self.device,
                    dtype=self.default_dtype,
                )
            )
            coords.append(
                get_coords(
                    (1, image_h, image_w),
                    (1, image_h, image_w),
                    offset_thw=(time_offset, 0, 0),
                    device=self.device,
                    dtype=self.default_dtype,
                )[:token_len]
            )
        if self.add_time_token:
            coords.append(get_coords((1, 1, 1), (1, 1, 1), device=self.device, dtype=self.default_dtype)[:1])
        return coords

    @property
    def time_token_sequence(self) -> torch.Tensor:
        if self.time_channel_dim == 0:
            return torch.empty(self.total_token_num, 0, device=self.device)
        assert self.per_token_video_t is not None and self.per_token_audio_t is not None
        parts = [
            self.per_token_video_t.squeeze(-1),
            self.per_token_audio_t.squeeze(-1),
            torch.zeros(self.txt_feat_len, device=self.device),
        ]
        for idx in range(self.num_ref_images):
            parts.append(torch.zeros(1, device=self.device))
            parts.append(torch.zeros(self.ref_image_token_nums[idx], device=self.device))
        if self.add_time_token and self.diffusion_t is not None:
            parts.append(self.diffusion_t.reshape(1).to(self.device))
        raw_t = torch.cat(parts, dim=0)
        if self.time_channel_dim == 1:
            return raw_t.unsqueeze(-1)
        return sinusoidal_embedding_1d(self.time_channel_dim, raw_t)


@dataclass
class SimplePackedData:
    items: list[SingleData]

    def __post_init__(self) -> None:
        if not self.items:
            raise ValueError("SimplePackedData must contain at least one item")
        self._total_token_num_list = [item.total_token_num for item in self.items]
        self._total_token_num_sum = sum(self._total_token_num_list)
        self._total_token_num_max = max(self._total_token_num_list)
        self._total_token_cu_seqlens = _seqlens_to_cu_seqlens(self._total_token_num_list)

    @property
    def device(self) -> torch.device:
        return self.items[0].device

    @property
    def default_dtype(self) -> torch.dtype:
        return self.items[0].default_dtype

    @property
    def token_sequence(self) -> torch.Tensor:
        tensors = list(chain.from_iterable(item.feat_to_cat for item in self.items))
        return _pad_cat(tensors, self.device, self.default_dtype)

    @property
    def modality_mapping(self) -> torch.Tensor:
        seqlens: list[int] = []
        modalities: list[int] = []
        for item in self.items:
            s, m = item.modality_map_seqlens
            seqlens.extend(s)
            modalities.extend(m)
        return _segment_paint(
            modalities, seqlens, dtype=torch.int32, device=self.device, output_size=self.total_token_num
        )

    @property
    def coords_mapping(self) -> torch.Tensor:
        coords = list(chain.from_iterable(item.coords_to_cat for item in self.items))
        return torch.cat(coords, dim=0)

    @property
    def time_token_sequence(self) -> torch.Tensor:
        return torch.cat([item.time_token_sequence for item in self.items], dim=0)

    @property
    def total_token_num(self) -> int:
        return self._total_token_num_sum

    @property
    def cu_seqlen(self) -> torch.Tensor:
        return self._total_token_cu_seqlens.clone()

    @property
    def max_seqlen(self) -> int:
        return self._total_token_num_max

    @property
    def video_token_counts(self) -> tuple[int, ...]:
        return tuple(item.video_token_num for item in self.items)

    def depack_token_sequence(self, token_sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if token_sequence.shape[0] != self.total_token_num:
            raise ValueError(f"model returned {token_sequence.shape[0]} tokens, expected {self.total_token_num}")
        videos: list[torch.Tensor] = []
        audios: list[torch.Tensor] = []
        token_slices = torch.split(token_sequence, self._total_token_num_list, dim=0)
        for item, token_slice in zip(self.items, token_slices, strict=True):
            video_flat = token_slice[: item.video_token_num, : item.video_channel]
            out_channels = item.video_channel // (item.t_patch_size * item.patch_size * item.patch_size)
            video = rearrange(
                video_flat,
                "(T H W) (pT pH pW C) -> C (T pT) (H pH) (W pW)",
                T=item.t // item.t_patch_size,
                H=item.h // item.patch_size,
                W=item.w // item.patch_size,
                pT=item.t_patch_size,
                pH=item.patch_size,
                pW=item.patch_size,
                C=out_channels,
            ).contiguous()
            audio = torch.zeros(
                item.origin_audio_feat_len,
                item.audio_channel,
                device=token_sequence.device,
                dtype=token_sequence.dtype,
            )
            audio[: item.audio_feat_len] = token_slice[
                item.video_token_num : item.video_token_num + item.audio_feat_len,
                : item.audio_channel,
            ]
            videos.append(video)
            audios.append(audio)
        return torch.stack(videos, dim=0), torch.stack(audios, dim=0)


@dataclass(frozen=True)
class PackedModelInput:
    token_sequence: torch.Tensor
    coords_mapping: torch.Tensor
    modality_mapping: torch.Tensor
    varlen_handler: VarlenHandler
    time_token_sequence: torch.Tensor
    output_layout: SimplePackedData

    @property
    def model_args(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, VarlenHandler, torch.Tensor]:
        return (
            self.token_sequence,
            self.coords_mapping,
            self.modality_mapping,
            self.varlen_handler,
            self.time_token_sequence,
        )


class Magi2DataProxy:
    """Stateless packer with optional per-request ``step_cache`` for static metadata."""

    def __init__(self, config: Magi2PreviewDataProxyConfig | None = None) -> None:
        self.config = config or Magi2PreviewDataProxyConfig()
        self.patch_size = self.config.patch_size
        self.t_patch_size = self.config.t_patch_size

    def img2tokens(self, x_t: torch.Tensor) -> torch.Tensor:
        return _patchify_3d(x_t, self.t_patch_size, self.patch_size)

    def process_input(
        self,
        data: ModelInput,
        *,
        step_cache: dict[str, Any] | None = None,
    ) -> PackedModelInput:
        batch_size, _, video_t, video_h, video_w = data.x_t.shape
        video_tokens = self.img2tokens(data.x_t)
        audio_tokens = data.audio_x_t.contiguous()
        text_tokens = data.txt_feat.contiguous()

        per_token_video_tokens = None
        per_token_audio = None
        if self.config.time_channel_dim > 0 and data.per_token_video_t is not None:
            per_token_video_tokens = self.img2tokens(data.per_token_video_t)[:, :, :1]
            per_token_audio = data.per_token_audio_t

        has_ref_image = data.ref_image_feat is not None
        num_ref_images = data.ref_image_feat.shape[1] if has_ref_image else 0
        ref_device, ref_dtype = text_tokens.device, text_tokens.dtype

        items: list[SingleData] = []
        for b in range(batch_size):
            ref_feats: list[torch.Tensor] = []
            ref_lens: list[list[int]] = []
            ref_specials: list[torch.Tensor] = []
            for m in range(num_ref_images):
                assert data.ref_image_feat is not None
                assert data.ref_image_feat_len is not None
                assert data.ref_image_special_token_embedding is not None
                feat = self.img2tokens(data.ref_image_feat[b, m].unsqueeze(0)).squeeze(0)
                ref_feats.append(feat)
                ref_lens.append(_len_to_list(data.ref_image_feat_len[b, m]))
                ref_specials.append(
                    data.ref_image_special_token_embedding[b, m].to(device=ref_device, dtype=ref_dtype).unsqueeze(0)
                )
            diff_t = data.t if (isinstance(data.t, torch.Tensor) and data.t.ndim == 0) else data.t[b]
            items.append(
                SingleData(
                    video_x_t=video_tokens[b],
                    audio_x_t=audio_tokens[b],
                    audio_feat_len=_length_at(data.audio_feat_len, b),
                    txt_feat=text_tokens[b],
                    txt_feat_len=_length_at(data.txt_feat_len, b),
                    t=video_t,
                    h=video_h,
                    w=video_w,
                    patch_size=self.patch_size,
                    t_patch_size=self.t_patch_size,
                    spatial_rope_interpolation=self.config.spatial_rope_interpolation,
                    diffusion_t=diff_t if self.config.add_time_token else None,
                    per_token_video_t=per_token_video_tokens[b] if per_token_video_tokens is not None else None,
                    per_token_audio_t=per_token_audio[b] if per_token_audio is not None else None,
                    time_channel_dim=self.config.time_channel_dim,
                    time_pos_fps=self.config.time_pos_fps,
                    vae_first_latent_is_image=self.config.vae_first_latent_is_image,
                    video_fps=self.config.video_fps,
                    ref_image_feats=ref_feats,
                    ref_image_feat_lens=ref_lens,
                    ref_image_special_tokens=ref_specials,
                )
            )

        packed = SimplePackedData(items)
        layout_sig = tuple(
            (it.video_token_num, it.audio_feat_len, it.txt_feat_len, tuple(it.ref_image_token_nums)) for it in items
        )
        cached = step_cache.get("proxy_static") if step_cache is not None else None
        if cached is not None and cached["sig"] == layout_sig:
            coords_mapping = cached["coords_mapping"]
            modality_mapping = cached["modality_mapping"]
            varlen_handler = cached["varlen_handler"]
        else:
            cu_dev = torch.device("cpu") if magi2_device_type() == "npu" else data.x_t.device
            cu_seqlens = packed.cu_seqlen.to(device=cu_dev, dtype=torch.int32)
            varlen_handler = VarlenHandler(
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=packed.max_seqlen,
                max_seqlen_k=packed.max_seqlen,
                video_token_counts=packed.video_token_counts,
            )
            coords_mapping = packed.coords_mapping
            modality_mapping = packed.modality_mapping
            if step_cache is not None:
                step_cache["proxy_static"] = {
                    "sig": layout_sig,
                    "coords_mapping": coords_mapping,
                    "modality_mapping": modality_mapping,
                    "varlen_handler": varlen_handler,
                }

        return PackedModelInput(
            token_sequence=packed.token_sequence,
            coords_mapping=coords_mapping,
            modality_mapping=modality_mapping,
            varlen_handler=varlen_handler,
            time_token_sequence=packed.time_token_sequence,
            output_layout=packed,
        )

    @staticmethod
    def process_output(x: torch.Tensor, output_layout: SimplePackedData) -> tuple[torch.Tensor, torch.Tensor]:
        return output_layout.depack_token_sequence(x)
