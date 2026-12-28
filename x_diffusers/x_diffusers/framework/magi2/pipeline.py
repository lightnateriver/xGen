# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""End-to-end native MAGI-2 Preview pipeline for xGen on 8x Ascend 950 DT."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image

from .audio_decoder import Magi2AudioDecoder
from .conditioning import Magi2Qwen35TextEncoder
from .configuration import (
    MAGI2_GENERATION_CONFIG,
    MAGI2_PREVIEW_CONFIG,
    MAGI2_RESOLUTION_PRESETS,
    Magi2PreviewConfig,
    Magi2RuntimeConfig,
)
from .data_proxy import Magi2DataProxy
from .image_vae import Magi2WanImageVAE
from .loader import init_magi2_transformer_deterministic, load_magi2_transformer_streaming
from .media import resize_video, resizepad
from .modeling import Magi2PreviewTransformer
from .parallel import Magi2ParallelContext, build_magi2_parallel_context
from .runtime_950 import (
    empty_device_cache,
    max_memory_allocated_bytes,
    max_memory_reserved_bytes,
    reset_peak_memory_stats,
    synchronize_device,
)
from .sampler import CFGConfig, Magi2PreviewSampler, SamplerInput, build_magi2_preview_schedulers
from .stager import Magi2StagedComponent
from .turbo_vae import Magi2TurboVAEDecoder

logger = logging.getLogger("xgen.magi2.pipeline")

_REQUIRED_CHECKPOINT_PATHS = (
    "preview/model.safetensors.index.json",
    "text_encoder/model.safetensors.index.json",
    "vae/Wan2.2_VAE.pth",
    "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json",
    "turbo_vae/checkpoint.ckpt",
    "stable-audio-open-1.0/model_config.json",
    "stable-audio-open-1.0/model.safetensors",
)

DEFAULT_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards, low quality, worst quality, poor "
    "quality, noise, background noise, hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, "
    "digital clipping, distortion, muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow "
    "sound, distant, washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, "
    "over-compressed, abrupt cut, jarring transition, sudden silence, looping artifact, music, instrumental, sirens, "
    "alarms, crowd noise, unrelated sound effects, chaotic, disorganized, messy, cheap sound, emotionless, flat "
    "delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, undynamic, boring, "
    "reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly "
    "dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, stammering, "
    "mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky voice, mouth clicks, lip "
    "smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, coughing, clearing throat, "
    "sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural pauses, awkward silence, choppy, "
    "disconnected, multiple speakers, two voices, background talking, out of tune, off-key, autotune artifacts"
)


@dataclass
class Magi2GenerationResult:
    video: np.ndarray | None
    audio: np.ndarray | None
    video_latent: torch.Tensor
    audio_latent: torch.Tensor
    fps: float
    sample_rate: int
    timings: dict[str, float]
    peak_allocated_gib: float
    peak_reserved_gib: float


def _validate_checkpoint_root(model_path: str) -> Path:
    root = Path(model_path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"MAGI-2 checkpoint directory does not exist: {root}")
    missing = [rel for rel in _REQUIRED_CHECKPOINT_PATHS if not (root / rel).is_file()]
    if missing:
        raise ValueError(f"Incomplete MAGI-2 checkpoint at {root}; missing: {', '.join(missing)}")
    return root


def _ensure_figure_token(prompt: str) -> str:
    try:
        value = json.loads(prompt)
        if not isinstance(value, dict):
            raise ValueError
        value["reference_layer"] = ["The first frame refers to <Figure 1>"]
        return json.dumps(value, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError, ValueError):
        return prompt + "\nreference_layer:The first frame refers to <Figure 1>"


def _seed_request(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


class Magi2PreviewPipeline(nn.Module):
    """Isolated MAGI-2 Preview T2VA / I2VA pipeline for Ascend 950 DT."""

    def __init__(
        self,
        runtime: Magi2RuntimeConfig,
        *,
        device: torch.device | str,
        model_config: Magi2PreviewConfig = MAGI2_PREVIEW_CONFIG,
        parallel_ctx: Magi2ParallelContext | None = None,
    ) -> None:
        super().__init__()
        self.runtime = runtime
        self.model_config = model_config
        self.model_config.validate()
        self.device = torch.device(device)
        self.dtype = runtime.dtype

        # Only set process-wide deterministic flag when explicitly requested (zero side-effect by default).
        if runtime.deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)

        self.parallel_ctx = parallel_ctx or build_magi2_parallel_context(runtime, model_config)
        self.is_output_rank = self.parallel_ctx.replica_group.rank == 0
        self.text_encoder_tp = self.parallel_ctx.text_encoder_tp_group.world_size
        self.distributed_video_decode = self.parallel_ctx.vae_group.world_size > 1

        # 1. Construct Preview DiT on meta device (avoids 8 x 212 GiB CPU RAM explosion!)
        with torch.device("meta"):
            self.transformer = Magi2PreviewTransformer(
                self.model_config,
                self.parallel_ctx,
                runtime=self.runtime,
            )
        self.transformer.requires_grad_(False)

        if runtime.random_weights_seed is not None:
            init_magi2_transformer_deterministic(
                self.transformer, seed=runtime.random_weights_seed, device=self.device
            )
            self.checkpoint_root: Path | None = None
        else:
            self.checkpoint_root = _validate_checkpoint_root(runtime.model_path)
            load_magi2_transformer_streaming(
                self.transformer,
                self.checkpoint_root / "preview",
                device=self.device,
                router_bias_source=runtime.router_bias_source,
            )

        # Optional P2 Ascend 950 DT quantization (default OFF).
        if runtime.quant_mode != "none":
            from .layers.npu_950_opt import quantize_magi2_transformer_950

            quantize_magi2_transformer_950(
                self.transformer,
                mode=runtime.quant_mode,
                quant_moe=runtime.quant_moe,
            )

        self.data_proxy = Magi2DataProxy()
        self.sampler = Magi2PreviewSampler(
            self.transformer,
            self.data_proxy,
            cfg_group=self.parallel_ctx.cfg_group,
            cache_step_metadata=runtime.cache_step_metadata,
        )

        # 2. Auxiliary components (skip in synthetic/benchmark DiT-only mode)
        text_encoder: nn.Module = nn.Identity()
        image_vae: nn.Module = nn.Identity()
        video_decoder: nn.Module = nn.Identity()
        audio_decoder: nn.Module = nn.Identity()

        if not runtime.skip_aux_models and self.checkpoint_root is not None:
            root = self.checkpoint_root
            if self.is_output_rank or self.text_encoder_tp > 1:
                text_encoder = Magi2Qwen35TextEncoder(
                    str(root / "text_encoder"),
                    dtype=self.dtype,
                    tp_group=self.parallel_ctx.text_encoder_tp_group,
                )
            if self.is_output_rank:
                image_vae = Magi2WanImageVAE(str(root / "vae" / "Wan2.2_VAE.pth"), dtype=torch.float32, device="cpu")
                audio_decoder = Magi2AudioDecoder(root / "stable-audio-open-1.0", device="cpu", dtype=torch.float32)
            if self.is_output_rank or self.distributed_video_decode:
                video_decoder = Magi2TurboVAEDecoder(
                    root / "turbo_vae" / "TurboV3-Wan22-TinyShallow_7_7.json",
                    root / "turbo_vae" / "checkpoint.ckpt",
                    device="cpu",
                    dtype=self.dtype,
                    vae_group=self.parallel_ctx.vae_group,
                )

        # On 8x 950 DT with text_encoder_tp=4/8, Qwen3.5 takes only 13.5/6.8 GiB/card and
        # co-resides comfortably with the 60.1 GiB BF16 DiT (zero DiT CPU swap!).
        te_resident = bool(runtime.text_encoder_resident and self.text_encoder_tp >= 4)
        self.text_encoder = Magi2StagedComponent(
            text_encoder, self.device, resident=te_resident, pin_memory=runtime.pin_cpu_memory
        )
        self.image_vae = Magi2StagedComponent(
            image_vae, self.device, resident=False, pin_memory=runtime.pin_cpu_memory
        )
        self.video_decoder = Magi2StagedComponent(
            video_decoder, self.device, resident=False, pin_memory=runtime.pin_cpu_memory
        )
        self.audio_decoder = Magi2StagedComponent(
            audio_decoder, self.device, resident=False, pin_memory=runtime.pin_cpu_memory
        )

    @contextmanager
    def _component_on_device(self, component: Magi2StagedComponent):
        component.load_to_device()
        try:
            yield component.module
        finally:
            component.offload_to_cpu()

    @contextmanager
    def _conditioning_memory_window(self):
        # Only swap DiT out on rank 0 when Qwen3.5-27B (~54 GiB) is NOT TP-sharded.
        need_swap = self.is_output_rank and self.text_encoder_tp == 1 and not isinstance(
            self.text_encoder.module, nn.Identity
        )
        if need_swap:
            self.transformer.to("cpu")
            empty_device_cache()
        try:
            yield
        finally:
            if need_swap:
                self.transformer.to(self.device)

    def _broadcast_tensor(self, tensor: torch.Tensor | None) -> torch.Tensor:
        group = self.parallel_ctx.replica_group
        if group.world_size == 1:
            assert tensor is not None
            return tensor.to(self.device)
        src_global = dist.get_global_rank(group.group, 0)
        meta: list[tuple[tuple[int, ...], torch.dtype] | None] = [
            (tuple(tensor.shape), tensor.dtype) if group.rank == 0 and tensor is not None else None
        ]
        dist.broadcast_object_list(meta, src=src_global, group=group.group, device=self.device)
        assert meta[0] is not None
        shape, dtype = meta[0]
        if group.rank == 0:
            assert tensor is not None
            out = tensor.to(device=self.device, dtype=dtype).contiguous()
        else:
            out = torch.empty(shape, device=self.device, dtype=dtype)
        dist.broadcast(out, src=src_global, group=group.group)
        return out

    def _encode_prompts(self, prompts: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
        if isinstance(self.text_encoder.module, nn.Identity) and self.runtime.skip_aux_models:
            # Synthetic text features for benchmark-only DiT profiling.
            return tuple(
                torch.randn(1, 128, self.model_config.text_in_channels, device=self.device, dtype=self.dtype)
                for _ in prompts
            )
        if self.text_encoder_tp > 1:
            with self._component_on_device(self.text_encoder) as te:
                if self.text_encoder_tp == self.parallel_ctx.world_size:
                    return tuple(te.encode(p).to(self.dtype) for p in prompts)
                # Sub-world TP (e.g. te_tp=4 on 8 cards): group 0 encodes & broadcasts.
                in_first_te = self.parallel_ctx.global_rank < self.text_encoder_tp
                encoded = [te.encode(p).to(self.dtype) if in_first_te else None for p in prompts]
            return tuple(self._broadcast_tensor(v) for v in encoded)

        encoded_r0: list[torch.Tensor | None] = [None] * len(prompts)
        if self.is_output_rank:
            with self._component_on_device(self.text_encoder) as te:
                encoded_r0 = [te.encode(p).to(self.dtype) for p in prompts]
        return tuple(self._broadcast_tensor(v) for v in encoded_r0)

    def _encode_reference_image(
        self,
        image: str | Path | Image.Image,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent: torch.Tensor | None = None
        if self.is_output_rank:
            pil = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
            max_len = max(height, width)
            if pil.width > pil.height:
                tw, th = max_len, int(pil.height * max_len / pil.width)
            else:
                th, tw = max_len, int(pil.width * max_len / pil.height)
            padded = resizepad(pil, th, tw)
            arr = np.asarray(padded, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
            pixels = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # [1, 3, 1, H, W]
            with self._component_on_device(self.image_vae) as vae:
                latent = vae.encode_video(pixels.to(self.device), use_sample=False)
        latent = self._broadcast_tensor(latent)
        feat = latent.unsqueeze(1)
        lengths = torch.tensor([[[latent.shape[-2], latent.shape[-1]]]], dtype=torch.long, device=latent.device)
        return feat, lengths

    def _pool_figure_token(self, prompt: str, context: torch.Tensor) -> torch.Tensor:
        special: torch.Tensor | None = None
        if self.is_output_rank:
            special = self.text_encoder.module.pool_figure_tokens(prompt, ["<Figure 1>"], context).unsqueeze(0)
        return self._broadcast_tensor(special)

    def _decode_video(self, latent: torch.Tensor) -> np.ndarray | None:
        if isinstance(self.video_decoder.module, nn.Identity):
            return None
        if not self.is_output_rank and not self.distributed_video_decode:
            return None
        with self._component_on_device(self.video_decoder) as dec:
            decoded = dec.decode(latent.to(self.device, dtype=self.dtype), output_offload=True)
        if not self.is_output_rank or decoded is None:
            return None
        video = decoded[0].float().mul_(0.5).add_(0.5).clamp_(0, 1)
        return video.permute(1, 2, 3, 0).mul_(255).byte().cpu().numpy()

    def _decode_audio(self, latent: torch.Tensor) -> np.ndarray | None:
        if not self.is_output_rank or isinstance(self.audio_decoder.module, nn.Identity):
            return None
        from scipy.signal import resample

        with self._component_on_device(self.audio_decoder) as dec:
            wav = dec.decode(latent.transpose(1, 2).to(self.device))
        audio = wav.squeeze(0).transpose(0, 1).float().cpu().numpy()
        target_length = int(audio.shape[0] * 441 / 512)
        return resample(audio, target_length)

    @torch.inference_mode()
    def generate(
        self,
        *,
        prompt: str,
        image: str | Path | Image.Image | None = None,
        resolution: str = "540p",
        num_inference_steps: int = MAGI2_GENERATION_CONFIG.preview_steps,
        seed: int = 42,
        negative_prompt: str | None = None,
        video_guidance_scale: float = MAGI2_GENERATION_CONFIG.video_guidance_scale,
        audio_guidance_scale: float = MAGI2_GENERATION_CONFIG.audio_guidance_scale,
        output_width: int | None = None,
        output_height: int | None = None,
    ) -> Magi2GenerationResult:
        res_key = resolution.lower()
        if res_key not in MAGI2_RESOLUTION_PRESETS:
            raise ValueError(f"Unsupported MAGI-2 Preview resolution {resolution!r}; choose from {sorted(MAGI2_RESOLUTION_PRESETS)}")
        if (output_width is None) != (output_height is None):
            raise ValueError("output_width and output_height must be supplied together")
        width, height = MAGI2_RESOLUTION_PRESETS[res_key]

        _seed_request(seed)
        reset_peak_memory_stats()
        timings: dict[str, float] = {}
        synchronize_device(self.device)
        t_e2e = time.perf_counter()

        # 1. Reference image encoding (I2VA)
        ref_img_feat = None
        ref_img_len = None
        if image is not None:
            t0 = time.perf_counter()
            ref_img_feat, ref_img_len = self._encode_reference_image(image, height, width)
            prompt = _ensure_figure_token(prompt)
            synchronize_device(self.device)
            timings["image_encode_s"] = time.perf_counter() - t0

        # 2. Prompt encoding (Qwen3.5-27B)
        neg = negative_prompt if negative_prompt is not None else os.environ.get("MAGI2_NEGATIVE_PROMPT", DEFAULT_NEGATIVE_PROMPT)
        t0 = time.perf_counter()
        with self._conditioning_memory_window():
            context, context_null = self._encode_prompts((prompt, neg))
            special = self._pool_figure_token(prompt, context) if ref_img_feat is not None else None
        synchronize_device(self.device)
        timings["text_encode_s"] = time.perf_counter() - t0

        # 3. Initial latents (parity-critical draw order: video noise precedes audio noise)
        cfg = MAGI2_GENERATION_CONFIG
        latent_h = height // cfg.video_vae_stride[1]
        latent_w = width // cfg.video_vae_stride[2]
        internal_frames = cfg.output_frames * 2  # 25 fps internal timeline -> 12.5 fps output
        latent_t = (internal_frames - 1) // cfg.video_vae_stride[0] + 1
        audio_t = int(round(cfg.duration_seconds * cfg.audio_latent_fps))

        latent = torch.randn(1, cfg.video_latent_channels, latent_t, latent_h, latent_w, device=self.device, dtype=torch.float32)
        audio_latent = torch.randn(1, audio_t, cfg.audio_latent_channels, device=self.device, dtype=torch.float32)
        ref_audio = torch.zeros(1, 0, cfg.audio_latent_channels, device=self.device, dtype=torch.float32)

        video_sched, audio_sched = build_magi2_preview_schedulers(num_inference_steps, device=self.device, shift=cfg.shift)
        sampler_input = SamplerInput(
            video_t_list=video_sched.timesteps,
            audio_t_list=audio_sched.timesteps,
            latent=latent,
            audio_latent=audio_latent,
            txt_feat=context,
            null_txt_feat=context_null,
            ref_audio_feat=ref_audio,
            ref_video_feat=None,
            video_scheduler=video_sched,
            audio_scheduler=audio_sched,
            cfg_config=CFGConfig(
                video_txt_guidance_scale=video_guidance_scale,
                audio_txt_guidance_scale=audio_guidance_scale,
            ),
            ref_image_feat=ref_img_feat,
            ref_image_feat_len=ref_img_len,
            ref_image_special_token_embedding=special,
        )

        # 4. Joint Video+Audio Denoising Loop
        t0 = time.perf_counter()
        video_latent, audio_latent = self.sampler.sample(sampler_input)
        synchronize_device(self.device)
        timings["dit_sample_s"] = time.perf_counter() - t0
        timings["dit_ms_per_step"] = timings["dit_sample_s"] * 1000.0 / max(1, num_inference_steps)

        # 5. Decode Video & Audio
        t0 = time.perf_counter()
        video = self._decode_video(video_latent)
        synchronize_device(self.device)
        timings["video_decode_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        audio = self._decode_audio(audio_latent)
        synchronize_device(self.device)
        timings["audio_decode_s"] = time.perf_counter() - t0

        if video is not None and output_width is not None and output_height is not None:
            video = resize_video(video, output_width, output_height)

        synchronize_device(self.device)
        timings["e2e_s"] = time.perf_counter() - t_e2e

        peak_alloc = max_memory_allocated_bytes() / float(1 << 30)
        peak_resv = max_memory_reserved_bytes() / float(1 << 30)
        if dist.is_available() and dist.is_initialized() and self.parallel_ctx.world_size > 1:
            stats = torch.tensor([peak_alloc, peak_resv], device=self.device, dtype=torch.float32)
            dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=self.parallel_ctx.replica_group.group)
            peak_alloc, peak_resv = float(stats[0].item()), float(stats[1].item())

        return Magi2GenerationResult(
            video=video,
            audio=audio,
            video_latent=video_latent,
            audio_latent=audio_latent,
            fps=cfg.fps,
            sample_rate=cfg.audio_sample_rate,
            timings=timings,
            peak_allocated_gib=peak_alloc,
            peak_reserved_gib=peak_resv,
        )
