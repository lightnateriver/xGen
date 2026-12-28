# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Native MAGI-2 Preview dual-modality CFG sampler with CFG=2 x SP=4 parallelism."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .data_proxy import Magi2DataProxy, ModelInput
from .parallel import Magi2ParallelGroup
from .scheduler import FlowUniPCMultistepScheduler


def _pad_or_trim(tensor: torch.Tensor, target_size: int, dim: int, pad_value: float = 0.0) -> tuple[torch.Tensor, int]:
    current_size = tensor.size(dim)
    if current_size < target_size:
        padding = [0] * (2 * tensor.dim())
        padding[2 * (tensor.dim() - 1 - dim) + 1] = target_size - current_size
        return F.pad(tensor, tuple(padding), "constant", pad_value), current_size
    slices = [slice(None)] * tensor.dim()
    slices[dim] = slice(0, target_size)
    return tensor[tuple(slices)], current_size


@dataclass(frozen=True)
class CFGConfig:
    use_cfg_trick: bool = False
    cfg_trick_start_frame: int = 13
    cfg_trick_value: float = 2.0
    use_dynamic_cfg: bool = False
    dynamic_cfg_start_t: int = 500
    dynamic_cfg_cutoff_value: float = 2.0
    video_txt_guidance_scale: float = 5.0
    audio_txt_guidance_scale: float = 7.0
    use_ref_for_uncond: bool = True
    use_skimmed_cfg_linear: bool = False
    skimmed_cfg_scale: float = 3.0
    cfg_rescale: float = 0.0


@dataclass
class SamplerInput:
    video_t_list: Sequence[torch.Tensor]
    audio_t_list: Sequence[torch.Tensor]
    latent: torch.Tensor  # [B, C, T, H, W]
    audio_latent: torch.Tensor  # [B, L, C]
    txt_feat: torch.Tensor  # [B, L, D]
    null_txt_feat: torch.Tensor  # [B, L, D]
    ref_audio_feat: torch.Tensor | None
    ref_video_feat: torch.Tensor | None
    video_scheduler: FlowUniPCMultistepScheduler
    audio_scheduler: FlowUniPCMultistepScheduler
    cfg_config: CFGConfig
    ref_image_feat: torch.Tensor | None = None
    ref_image_feat_len: torch.Tensor | None = None
    ref_image_special_token_embedding: torch.Tensor | None = None


def build_magi2_preview_schedulers(
    num_inference_steps: int,
    *,
    device: torch.device | str,
    shift: float = 7.0,
) -> tuple[FlowUniPCMultistepScheduler, FlowUniPCMultistepScheduler]:
    if num_inference_steps <= 0:
        raise ValueError("num_inference_steps must be positive")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError(f"shift must be positive and finite, got {shift}")
    video_scheduler = FlowUniPCMultistepScheduler()
    audio_scheduler = FlowUniPCMultistepScheduler()
    video_scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
    audio_scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
    return video_scheduler, audio_scheduler


class Magi2PreviewSampler:
    """Joint video/audio FlowUniPC sampler supporting CFG=1 packed and CFG=2 parallel."""

    def __init__(
        self,
        model: torch.nn.Module,
        data_proxy: Magi2DataProxy | None = None,
        *,
        cfg_group: Magi2ParallelGroup | None = None,
        cache_step_metadata: bool = True,
    ) -> None:
        self.model = model
        self.data_proxy = data_proxy or Magi2DataProxy()
        self.cfg_group = cfg_group or Magi2ParallelGroup(None, 1, 0, (0,), False)
        self.cache_step_metadata = cache_step_metadata

    @torch.inference_mode()
    def forward(
        self,
        model_input: ModelInput,
        *,
        step_cache: dict[str, Any] | None = None,
        step_index: int = -1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed = self.data_proxy.process_input(model_input, step_cache=step_cache)
        model_output = self.model(*packed.model_args, step_cache=step_cache, step_index=step_index)
        return self.data_proxy.process_output(model_output, packed.output_layout)

    @torch.inference_mode()
    def sample(self, sampler_input: SamplerInput) -> tuple[torch.Tensor, torch.Tensor]:
        video_timesteps = list(sampler_input.video_t_list)
        audio_timesteps = list(sampler_input.audio_t_list)
        if not video_timesteps or len(video_timesteps) != len(audio_timesteps):
            raise ValueError("video and audio schedules must be non-empty and equal length")

        video_cfgs, audio_cfgs = self.precalculate_cfg(
            video_timesteps,
            sampler_input.latent.shape[2],
            sampler_input.cfg_config,
            device=sampler_input.latent.device,
        )
        latent = sampler_input.latent.clone()
        audio_latent = sampler_input.audio_latent.clone()
        step_cache: dict[str, Any] | None = {} if self.cache_step_metadata else None

        for step_index, (timestep, video_cfg, audio_cfg) in enumerate(
            zip(video_timesteps, video_cfgs, audio_cfgs, strict=True)
        ):
            model_input = self.prepare_model_input(
                latent=latent,
                audio_latent=audio_latent,
                txt_feat=sampler_input.txt_feat,
                null_txt_feat=sampler_input.null_txt_feat,
                ref_audio_feat=sampler_input.ref_audio_feat,
                ref_video_feat=sampler_input.ref_video_feat,
                ref_image_feat=sampler_input.ref_image_feat,
                ref_image_feat_len=sampler_input.ref_image_feat_len,
                ref_image_special_token_embedding=sampler_input.ref_image_special_token_embedding,
                t=timestep,
                cfg_config=sampler_input.cfg_config,
            )

            if self.cfg_group.world_size == 2:
                # 8x Ascend 950 DT primary mode: CFG rank 0 (UB domain 0-3) computes cond,
                # CFG rank 1 (UB domain 4-7) computes uncond; exchange tiny latent outputs once/step.
                pos_input, neg_input = self._split_cfg_model_input(model_input)
                branch_input = pos_input if self.cfg_group.rank == 0 else neg_input
                local_video, local_audio = self.forward(
                    branch_input, step_cache=step_cache, step_index=step_index
                )
                video_list = [torch.empty_like(local_video) for _ in range(2)]
                audio_list = [torch.empty_like(local_audio) for _ in range(2)]
                dist.all_gather(video_list, local_video.contiguous(), group=self.cfg_group.group)
                dist.all_gather(audio_list, local_audio.contiguous(), group=self.cfg_group.group)
                model_pred = (
                    torch.cat((video_list[0], video_list[1]), dim=0),
                    torch.cat((audio_list[0], audio_list[1]), dim=0),
                )
            else:
                model_pred = self.forward(model_input, step_cache=step_cache, step_index=step_index)

            latent, audio_latent = self.step(
                model_pred,
                latent,
                audio_latent,
                video_cfg,
                audio_cfg,
                sampler_input.video_scheduler,
                sampler_input.audio_scheduler,
                timestep,
                cfg_config=sampler_input.cfg_config,
            )
        return latent, audio_latent

    def prepare_model_input(
        self,
        latent: torch.Tensor,
        audio_latent: torch.Tensor,
        txt_feat: torch.Tensor,
        null_txt_feat: torch.Tensor,
        ref_audio_feat: torch.Tensor | None = None,
        ref_video_feat: torch.Tensor | None = None,
        ref_image_feat: torch.Tensor | None = None,
        ref_image_feat_len: torch.Tensor | None = None,
        ref_image_special_token_embedding: torch.Tensor | None = None,
        t: torch.Tensor | float | None = None,
        cfg_config: CFGConfig | None = None,
    ) -> ModelInput:
        batch_size = latent.shape[0]
        audio_latent_len = audio_latent.shape[1]
        txt_feat_len = txt_feat.shape[1]
        null_txt_feat_len = null_txt_feat.shape[1]
        target_length = max(txt_feat_len, null_txt_feat_len)
        txt_feat, _ = _pad_or_trim(txt_feat, target_length, 1)
        null_txt_feat, _ = _pad_or_trim(null_txt_feat, target_length, 1)

        if ref_audio_feat is None:
            ref_audio_feat = audio_latent.new_empty(batch_size, 0, audio_latent.shape[-1])
        ref_audio_feat_len = ref_audio_feat.shape[1]

        if ref_video_feat is None:
            ref_video_feat = latent[:, :, :0]
            ref_video_feat_len = 0
        else:
            ref_video_feat_len = (ref_video_feat.shape[3] * ref_video_feat.shape[4]) // 4

        ref_img_cfg, ref_len_cfg, ref_sp_cfg = self._prepare_ref_image_cfg(
            ref_image_feat, ref_image_feat_len, ref_image_special_token_embedding, cfg_config
        )

        if t is None:
            t_val = torch.tensor(0.0, device=latent.device, dtype=latent.dtype)
        elif isinstance(t, torch.Tensor):
            t_val = t.reshape(-1)[0].to(device=latent.device, dtype=latent.dtype)
        else:
            t_val = torch.tensor(float(t), device=latent.device, dtype=latent.dtype)
        cfg_batch = batch_size * 2
        t_batch = (t_val / 1000.0).expand(cfg_batch)

        _, _, video_t, video_h, video_w = latent.shape
        audio_t = audio_latent.shape[1]
        per_token_video_t = t_batch.view(-1, 1, 1, 1, 1).expand(cfg_batch, 1, video_t, video_h, video_w)
        per_token_audio_t = t_batch.view(-1, 1, 1).expand(cfg_batch, audio_t, 1)

        return ModelInput(
            x_t=torch.cat((latent, latent), dim=0),
            audio_x_t=torch.cat((audio_latent, audio_latent), dim=0),
            audio_feat_len=[audio_latent_len] * cfg_batch,
            txt_feat=torch.cat((txt_feat, null_txt_feat), dim=0),
            txt_feat_len=[txt_feat_len] * batch_size + [null_txt_feat_len] * batch_size,
            t=t_batch,
            per_token_video_t=per_token_video_t,
            per_token_audio_t=per_token_audio_t,
            ref_audio_feat=torch.cat((ref_audio_feat, torch.zeros_like(ref_audio_feat)), dim=0),
            ref_audio_feat_len=[ref_audio_feat_len] * cfg_batch,
            ref_video_feat=torch.cat((ref_video_feat, torch.zeros_like(ref_video_feat)), dim=0),
            ref_video_feat_len=[ref_video_feat_len] * cfg_batch,
            ref_image_feat=ref_img_cfg,
            ref_image_feat_len=ref_len_cfg,
            ref_image_special_token_embedding=ref_sp_cfg,
        )

    @staticmethod
    def _split_cfg_model_input(model_input: ModelInput) -> tuple[ModelInput, ModelInput]:
        batch = model_input.x_t.shape[0]
        half = batch // 2

        def split(val):
            if val is None:
                return None, None
            return val[:half], val[half:]

        fields = (
            "x_t",
            "audio_x_t",
            "audio_feat_len",
            "txt_feat",
            "txt_feat_len",
            "t",
            "ref_audio_feat",
            "ref_audio_feat_len",
            "ref_video_feat",
            "ref_video_feat_len",
            "per_token_video_t",
            "per_token_audio_t",
            "ref_image_feat",
            "ref_image_feat_len",
            "ref_image_special_token_embedding",
        )
        pairs = {name: split(getattr(model_input, name)) for name in fields}
        return (
            ModelInput(**{k: v[0] for k, v in pairs.items()}),
            ModelInput(**{k: v[1] for k, v in pairs.items()}),
        )

    @staticmethod
    def _prepare_ref_image_cfg(
        ref_image_feat: torch.Tensor | None,
        ref_image_feat_len: torch.Tensor | None,
        ref_image_special_token_embedding: torch.Tensor | None,
        cfg_config: CFGConfig | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        if ref_image_feat is None:
            return None, None, None
        assert ref_image_feat_len is not None and ref_image_special_token_embedding is not None
        keep_ref = bool(cfg_config is not None and cfg_config.use_ref_for_uncond)
        uncond = ref_image_feat if keep_ref else torch.zeros_like(ref_image_feat)
        return (
            torch.cat((ref_image_feat, uncond), dim=0),
            torch.cat((ref_image_feat_len, ref_image_feat_len), dim=0),
            torch.cat((ref_image_special_token_embedding, ref_image_special_token_embedding), dim=0),
        )

    def precalculate_cfg(
        self,
        t_list: Sequence[torch.Tensor],
        latent_length: int,
        cfg_config: CFGConfig,
        *,
        device: torch.device | str,
    ) -> tuple[list[torch.Tensor], list[float]]:
        if cfg_config.use_cfg_trick:
            base = torch.tensor(cfg_config.video_txt_guidance_scale, device=device).expand(1, 1, latent_length, 1, 1).clone()
            base[:, :, : cfg_config.cfg_trick_start_frame] = min(
                cfg_config.cfg_trick_value, cfg_config.video_txt_guidance_scale
            )
        else:
            base = torch.tensor([cfg_config.video_txt_guidance_scale], device=device)

        video_cfgs, audio_cfgs = [], []
        for ts in t_list:
            v_cfg = base.clone()
            if cfg_config.use_dynamic_cfg and float(ts.detach().reshape(-1)[0].item()) < cfg_config.dynamic_cfg_start_t:
                v_cfg[v_cfg > cfg_config.dynamic_cfg_cutoff_value] = cfg_config.dynamic_cfg_cutoff_value
            video_cfgs.append(v_cfg)
            audio_cfgs.append(cfg_config.audio_txt_guidance_scale)
        return video_cfgs, audio_cfgs

    def cfg_velocity(
        self,
        model_output: tuple[torch.Tensor, torch.Tensor],
        video_scale: torch.Tensor | float,
        audio_scale: torch.Tensor | float,
        cfg_config: CFGConfig | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cfg_config
        v_all, a_all = model_output
        vb = v_all.shape[0] // 2
        ab = a_all.shape[0] // 2
        v_cond, v_uncond = v_all[:vb], v_all[vb:]
        a_cond, a_uncond = a_all[:ab], a_all[ab:]
        cfg_video = v_uncond + video_scale * (v_cond - v_uncond)
        cfg_audio = a_uncond + audio_scale * (a_cond - a_uncond)
        return cfg_video, cfg_audio

    def step(
        self,
        model_output: tuple[torch.Tensor, torch.Tensor],
        latent: torch.Tensor,
        audio_latent: torch.Tensor,
        video_scale: torch.Tensor | float,
        audio_scale: torch.Tensor | float,
        video_scheduler: FlowUniPCMultistepScheduler,
        audio_scheduler: FlowUniPCMultistepScheduler,
        t: torch.Tensor,
        cfg_config: CFGConfig | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg_video, cfg_audio = self.cfg_velocity(model_output, video_scale, audio_scale, cfg_config)
        latent = video_scheduler.step(cfg_video, t, latent, return_dict=False)[0]
        audio_latent = audio_scheduler.step(cfg_audio, t, audio_latent, return_dict=False)[0]
        return latent, audio_latent
