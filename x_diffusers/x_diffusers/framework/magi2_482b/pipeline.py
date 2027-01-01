# Adapted for xGen from SandAI-org/MAGI-2 @ 7d76568. See docs/MAGI2-482B.md for changes.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE in this package.

"""MAGI-2 end to end: prompt (+ first frame, + references) -> video and audio latents -> mp4.

Every rank holds its share of the transformer and runs every denoising step. Rank 0 alone holds the text encoder and
the VAEs: it encodes the request, broadcasts the conditions, and decodes and saves the result.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from functools import cached_property
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from PIL import Image

from . import parallel
from .checkpoint import load_model, validate_assets
from .data_proxy import References, Sequence
from .enhancer import PE_RESPONSE_MODES, PEConfig, enhance_prompt as run_prompt_enhancement
from .logger import print_mem_info_rank_0, print_rank_0
from .magi2 import Magi2Transformer
from .magi2_config import Magi2Config
from .references import (
    FFMPEG,
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)

# Generated (width, height) per resolution and aspect ratio.
SIZES = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}
ASPECT_RATIOS = tuple(SIZES["720p"])
FRAME_RATES = (25.0, 12.5)
# Frames of the uint8 conversion per GPU chunk after the decode.
_DECODE_CHUNK = 16


@dataclass
class Request:
    prompt: str
    # First frame (image-to-video); None for text-to-video.
    image: Optional[str] = None
    # Reference media, in slot order: [{"image_path"|"video_path"|"audio_path": path}, ...] (or the JSON of it).
    reference_groups: list = field(default_factory=list)
    seconds: float = 10.0
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    fps: float = 25.0
    seed: int = 42
    enhance_prompt: bool = False
    pe_config: Optional[PEConfig] = None


def infer_task_type(request: Request) -> str:
    """Resolve canonical MAGI-2 task mode from a Request: t2va, i2va, or r2va."""
    groups = parse_groups(request.reference_groups)
    if groups:
        return "r2va"
    if request.image:
        return "i2va"
    return "t2va"


def validate_sp_topology(sp: int, config: Magi2Config, world_size: Optional[int] = None) -> None:
    """Validate MAGI-2 Ulysses Attention SP + EP topology (e.g., SP8 on 8x 910B3)."""
    arch = config.arch_config
    if sp <= 0 or arch.num_heads_kv % sp or arch.moe_config.num_heads % sp:
        raise ValueError(
            f"Unsupported MAGI-2 SP={sp}: must divide num_heads_kv={arch.num_heads_kv} "
            f"and moe.num_heads={arch.moe_config.num_heads} (allowed: 1, 2, 4, 8)"
        )
    ws = parallel.world_size() if world_size is None else world_size
    if ws != sp:
        raise ValueError(
            f"MAGI-2 DiT attention SP={sp} requires world_size={sp} ranks, got world_size={ws}"
        )


def groups_fingerprint(groups: list[dict]) -> str:
    """Deterministic fingerprint for reference_groups file paths and sizes."""
    normalized = []
    for group in groups:
        entry = {}
        for k, p in sorted(group.items()):
            st = os.stat(p)
            entry[k] = {"path": os.path.abspath(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        normalized.append(entry)
    return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Geometry and media
# ---------------------------------------------------------------------------


def _snap(frames: float) -> float:
    """A frame count within 1e-6 of an integer counts as that integer."""
    return round(frames) if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6) else frames


def tail_frames(fps: float) -> int:
    """Copies of the last decoded frame that end a clip: one at 25 fps, none at 12.5 fps."""
    return 1 if fps == 25.0 else 0


def latent_lengths(seconds: float, fps: float, stride: int) -> tuple[int, int]:
    """(video, audio) latent frames of a ``seconds`` request at ``fps``. The video VAE decodes 1 + stride * k frames,
    and the ``tail_frames`` after them make the clip at least ``seconds`` long (10 s at 25 fps: 63 latents, 249
    decoded frames, 250 saved; at 12.5 fps: 32 latents, 125 frames); the audio (44.1 kHz / 1024) covers the clip."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("the duration must be positive and finite")
    tail = tail_frames(fps)
    video = max(1, math.ceil((_snap(seconds * fps) - 1 - tail) / stride) + 1)
    clip = (1 + stride * (video - 1) + tail) / fps
    return video, max(1, math.ceil(clip * 44100 / 1024))


def resizecrop(image: Image.Image, th: int, tw: int) -> Image.Image:
    """Center-crop ``image`` to the th:tw aspect ratio."""
    w, h = image.size
    if w == tw and h == th:
        return image
    if h / w > th / tw:
        new_w, new_h = int(w), int(int(w) * th / tw)
    else:
        new_w, new_h = int(int(h) * tw / th), int(h)
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, (w + new_w) / 2, (h + new_h) / 2))


def _vae_input(frames: np.ndarray, device) -> torch.Tensor:
    """[T, H, W, 3] uint8 -> [1, 3, T, H, W] fp32 in [-1, 1]."""
    value = torch.as_tensor(frames).to(device).permute(3, 0, 1, 2).unsqueeze(0)
    return value.to(torch.float32).div_(127.5).sub_(1)


def save_video(path: str, frames: np.ndarray, fps: float, audio=None, sample_rate=44100):
    """Write [T, H, W, 3] uint8 ``frames`` as H.264 at ``fps``, with the [S, 2] ``audio`` as AAC."""
    T, H, W, _ = frames.shape
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [FFMPEG, "-y", "-loglevel", "error"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "pipe:"]
        if audio is not None:
            wav = os.path.join(tmp, "audio.wav")
            sf.write(wav, audio, sample_rate)
            cmd += ["-i", wav]
        preset = os.environ.get("MAGI2_FFMPEG_PRESET", "medium")
        cmd += ["-c:v", "libx264", "-crf", "17", "-preset", preset, "-pix_fmt", "yuv420p", "-bf", "0"]
        if audio is not None:
            cmd += ["-c:a", "aac", "-shortest"]
        # Written aside and moved in whole, so an interrupted run leaves no partial mp4 at ``path``.
        staged = os.path.join(tmp, "video.mp4")
        subprocess.run(cmd + [staged], input=np.ascontiguousarray(frames).tobytes(), check=True)
        shutil.move(staged, path)


# ---------------------------------------------------------------------------
# Denoising: Euler on a shifted schedule, no classifier-free guidance
# ---------------------------------------------------------------------------


def sample_noise(shape, *, seed: int, stream: str, device) -> torch.Tensor:
    """fp32 standard normal noise of one stream ("base_video", "base_audio") of a request seed, drawn on the host from
    the stream's own generator: the same on every GPU."""
    digest = hashlib.sha256(f"{seed}:{stream}".encode()).digest()
    generator = torch.Generator("cpu").manual_seed(int.from_bytes(digest[:8], "little") & ((1 << 63) - 1))
    return torch.randn(shape, generator=generator).to(device)


def _shift(t: torch.Tensor, shift: float) -> torch.Tensor:
    return shift * t / (1 + (shift - 1) * t)


@torch.no_grad()
def denoise(
    model: Magi2Transformer,
    seq: Sequence,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    first_frame: Optional[torch.Tensor],
    steps: int,
    video_shift: float,
    audio_shift: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Euler from noise video [C, T, H, W] / audio [A, 64] on the shifted schedules, every step
    x <- x - v(x, t) (t - t_next). ``first_frame`` [C, 1, H, W] (image-to-video) is held clean at time 0."""
    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, video_shift), _shift(schedule, audio_shift)
    T = video.shape[1]

    def hold(x: torch.Tensor) -> torch.Tensor:
        return x if first_frame is None else torch.cat([first_frame.to(x), x[:, 1:]], dim=1)

    from . import vclaser_attn

    for i in range(steps):
        vclaser_attn.set_current_step(i)
        started = time.perf_counter()
        video = hold(video)
        video_t = video_ts[i].repeat(T)
        if first_frame is not None:
            video_t[0] = 0
        v_video, v_audio = seq.forward(model, video, video_t, audio, audio_t=float(audio_ts[i]))
        video = hold(video - v_video * (video_ts[i] - video_ts[i + 1]).to(video.device))
        audio = audio - v_audio * (audio_ts[i] - audio_ts[i + 1]).to(audio.device)
        print_rank_0(f"[magi2] step {i + 1}/{steps} wall={time.perf_counter()-started:.3f}s", flush=True)
    return video, audio


# ---------------------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------------------


def read_prompt_features(path, prompt, groups):
    """Accept offline, prompt-bound (and optionally reference-group-bound) Qwen3.5-27B text features."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (meta.get("model") != "Qwen3.5-27B"
                or meta.get("prompt_sha256") != hashlib.sha256(prompt.encode()).hexdigest()):
            raise ValueError("Cached Qwen features do not match the request")
        if groups:
            if not meta.get("groups_sha256"):
                raise ValueError("Cached text does not encode reference groups")
            expected_fp = groups_fingerprint(groups)
            if meta.get("groups_sha256") != expected_fp:
                raise ValueError("Cached text does not encode reference groups")
        elif meta.get("groups_sha256"):
            raise ValueError("Cached text was encoded with reference groups but request has none")
        text = f.get_tensor("text")
    if (text.ndim != 2 or text.shape[1] != 5120 or not len(text) or text.dtype != torch.bfloat16
            or not text.isfinite().all() or not text.count_nonzero()):
        raise ValueError("Invalid Qwen features")
    return text


TEXT_ENCODER_MODES = ("auto", "npu-stream", "cpu", "device")


class Magi2BasePipeline:
    text_features = None
    save_latents = False
    qwen_tp = False
    vae_parallel = False

    def __init__(self, config: Magi2Config, device: torch.device, *, block_prefetch=False,
                 pin_memory=True, text_features=None, save_latents=False,
                 text_encoder_mode: str = "auto") -> None:
        if text_encoder_mode not in TEXT_ENCODER_MODES:
            raise ValueError(f"text_encoder_mode must be one of {TEXT_ENCODER_MODES}, got {text_encoder_mode!r}")
        ec = config.evaluation_config
        self.config, self.ec, self.device = config, ec, device
        self.text_encoder_mode = text_encoder_mode

        validate_assets(ec)
        print_rank_0(
            f"[magi2] loading the transformer (world_size={parallel.world_size()}, "
            f"dit_attn_sp={parallel.world_size()}, block_prefetch={block_prefetch})"
        )
        self.text_features = text_features
        self.save_latents = save_latents
        self.model = load_model(config.arch_config, ec.model_path, device,
                                block_prefetch=block_prefetch, pin_memory=pin_memory)

        self.qwen_tp = (
            text_features is None
            and parallel.world_size() > 1
            and device.type != "cpu"
            and os.environ.get("MAGI2_QWEN_TP", "0") == "1"
            and text_encoder_mode != "cpu"
        )
        self.vae_parallel = (
            ec.video_decoder == "turbo"
            and parallel.world_size() > 1
            and device.type != "cpu"
            and os.environ.get("MAGI2_VAE_PARALLEL", "0") == "1"
        )
        self.text_encoder = None
        if self.qwen_tp:
            from .text_encoder import JointTextEncoder

            self.text_encoder = JointTextEncoder(
                ec.txt_model_path,
                device,
                offload=True,
                layer_offload=False,
                tp_parallel=True,
            )
        if self.vae_parallel:
            from .turbo_vaed import get_turbo_vaed

            # Keep on CPU (~200 MB) during denoise; move to NPU only for the 1s parallel decode.
            self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, "cpu", torch.bfloat16)

        if parallel.is_main():
            from .ear_vae import AudioVAE
            from .text_encoder import JointTextEncoder

            if text_features is None and not self.qwen_tp:
                if text_encoder_mode == "cpu" or device.type == "cpu":
                    te_device, te_offload, te_layer_offload = "cpu", False, False
                elif text_encoder_mode == "npu-stream" or (text_encoder_mode == "auto" and block_prefetch):
                    # Stream each of the 64 Qwen3.5-27B layers through the accelerator (~4-6 GiB peak HBM).
                    te_device, te_offload, te_layer_offload = device, False, True
                else:
                    te_device, te_offload, te_layer_offload = device, ec.offload_text_encoder, False
                self.text_encoder = JointTextEncoder(
                    ec.txt_model_path,
                    te_device,
                    offload=te_offload,
                    layer_offload=te_layer_offload,
                )
            if ec.video_decoder == "turbo" and not self.vae_parallel:
                from .turbo_vaed import get_turbo_vaed

                self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
            self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device)
        parallel.barrier()
        print_mem_info_rank_0("[magi2] models loaded", device)

    def close(self) -> None:
        stream = getattr(self.model, "prefetch", None)
        if stream is not None:
            stream.close()

    @cached_property
    def vae(self):
        from .vae2_2 import get_vae2_2

        return get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32)

    # Rank 0: encoders

    @torch.no_grad()
    def _encode_image(self, path: str, width: int, height: int) -> torch.Tensor:
        """First frame -> [C, 1, h, w] latent: center-cropped to the aspect ratio, then lanczos-resized."""
        image = resizecrop(load_image(path), height, width).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        pixels = (2.0 * pixels - 1.0).to(self.device, torch.bfloat16)
        return self.vae.encode(pixels[None, :, None].float())[0]

    @torch.no_grad()
    def _encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        return self.vae.encode(_vae_input(frames, self.device))[0]

    @torch.no_grad()
    def _encode_ref_media_parallel(self, images: list[str], videos: list[str]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Encode reference images and videos in parallel across ranks via Wan2.2 VAE (then offload VAE to CPU)."""
        t0 = time.perf_counter()
        ws, r = parallel.world_size(), parallel.rank()
        tasks: list[tuple[str, int, str]] = (
            [("image", i, p) for i, p in enumerate(images)]
            + [("video", i, p) for i, p in enumerate(videos)]
        )
        my_tasks = [t for idx, t in enumerate(tasks) if idx % ws == r]
        local_results: list[tuple[str, int, torch.Tensor]] = []
        if my_tasks:
            vae = self.vae
            vae.to(self.device)
            try:
                for kind, idx, path in my_tasks:
                    frames = prepare_reference_image(path) if kind == "image" else prepare_reference_video(path)
                    lat = vae.encode(_vae_input(frames, self.device))[0].cpu()
                    local_results.append((kind, idx, lat))
            finally:
                vae.to("cpu")
                if torch.device(self.device).type != "cpu":
                    torch.get_device_module(self.device).empty_cache()
        gathered = [None] * ws
        dist.all_gather_object(gathered, local_results)
        img_out: list[Optional[torch.Tensor]] = [None] * len(images)
        vid_out: list[Optional[torch.Tensor]] = [None] * len(videos)
        for rank_items in gathered:
            for kind, idx, lat in rank_items:
                if kind == "image":
                    img_out[idx] = lat
                else:
                    vid_out[idx] = lat
        print_rank_0(
            f"[magi2] Wan2.2 VAE parallel encoded {len(images)} ref_images + {len(videos)} ref_videos "
            f"across {min(ws, len(tasks))} ranks in {time.perf_counter() - t0:.2f}s (offloaded to CPU)"
        )
        return img_out, vid_out  # type: ignore[return-value]

    @torch.no_grad()
    def _encode_conditions(
        self,
        request: Request,
        width: int,
        height: int,
        *,
        precomputed_text: Optional[torch.Tensor] = None,
        precomputed_ref_images: Optional[list[torch.Tensor]] = None,
        precomputed_ref_videos: Optional[list[torch.Tensor]] = None,
    ) -> dict:
        """Everything the denoising needs from the request, on the host."""
        groups = parse_groups(request.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        prompt = request.prompt
        if precomputed_text is not None:
            text = precomputed_text
        else:
            if request.enhance_prompt:
                if groups:
                    print_rank_0("[magi2] skipping prompt enhancement for R2VA (reference_groups provided)")
                else:
                    prompt = run_prompt_enhancement(prompt, request.image, pe_config=request.pe_config)
                    print_rank_0(f"[magi2] prompt enhanced ({len(prompt)} chars)")
            text = (self.text_encoder.encode(prompt, groups) if self.text_features is None
                    else read_prompt_features(self.text_features, prompt, groups))
        print_rank_0(f"[magi2] text features {tuple(text.shape)}")

        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        t_ref = time.perf_counter()
        ref_images = (
            precomputed_ref_images
            if precomputed_ref_images is not None
            else [self._encode_frames(prepare_reference_image(p)).cpu() for p in images]
        )
        ref_videos = (
            precomputed_ref_videos
            if precomputed_ref_videos is not None
            else [self._encode_frames(prepare_reference_video(p)).cpu() for p in videos]
        )
        if precomputed_ref_images is None and (images or videos):
            print_rank_0(
                f"[magi2] Wan2.2 VAE rank0 encoded {len(images)} ref_images + {len(videos)} ref_videos "
                f"in {time.perf_counter() - t_ref:.2f}s"
            )
            if os.environ.get("MAGI2_OFFLOAD_REF_VAE", "0") == "1" and "vae" in self.__dict__:
                self.vae.to("cpu")
                if torch.device(self.device).type != "cpu":
                    torch.get_device_module(self.device).empty_cache()
        return {
            "text": text,
            "audio_parents": parents,
            "first_frame": None if request.image is None else self._encode_image(request.image, width, height).cpu(),
            "ref_audios": [
                self.audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                for path, own in zip(audios, own_track)
            ],
            "ref_images": ref_images,
            "ref_videos": ref_videos,
        }

    # Rank 0: decoders

    @torch.no_grad()
    def _decode_video(self, latent: torch.Tensor, tail: int) -> np.ndarray:
        """[C, T, H, W] latent -> [T' + tail, H', W', 3] uint8, ending in ``tail`` copies of the last frame."""
        if self.ec.video_decoder == "turbo":
            video = self.turbo_vae.decode(latent[None].to(self.device, torch.bfloat16))[0]
        else:
            video = self.vae.decode(latent[None].to(self.device, torch.float32))[0]
        chunks = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()

    @torch.no_grad()
    def _decode_audio(self, latent: torch.Tensor) -> np.ndarray:
        """[A, 64] latent -> [S, 2] float32 waveform at 44.1 kHz."""
        return self.audio_vae.decode(latent).T.float().cpu().numpy()

    @torch.no_grad()
    def _decode_video_parallel(self, latent: torch.Tensor, tail: int) -> Optional[np.ndarray]:
        """Bit-exact 8-rank temporal-window Turbo-VAED decode over HCCS tensor gather (zero pickle overhead)."""
        t0 = time.perf_counter()
        ws = parallel.world_size()
        self.turbo_vae.to(self.device)
        try:
            local_meta, local_u8, pad_pixels = self.turbo_vae.decode_window_slice_uint8(
                latent[None].to(self.device, torch.bfloat16),
                rank=parallel.rank(),
                world_size=ws,
                chunk_frames=_DECODE_CHUNK,
            )
        finally:
            self.turbo_vae.to("cpu")

        # Tiny metadata gather + fast HCCS tensor gather on device!
        all_meta = [None] * ws
        dist.all_gather_object(all_meta, local_meta)
        max_f = max(sum(n for _, n in m) for m in all_meta)
        H, W = int(local_u8.shape[1]), int(local_u8.shape[2])
        send_buf = torch.zeros((max_f, H, W, 3), dtype=torch.uint8, device=self.device)
        if local_u8.shape[0] > 0:
            send_buf[: local_u8.shape[0]] = local_u8
        del local_u8
        recv_all = torch.empty((ws, max_f, H, W, 3), dtype=torch.uint8, device=self.device)
        dist.all_gather_into_tensor(recv_all.view(torch.int8), send_buf.view(torch.int8))
        del send_buf
        if not parallel.is_main():
            del recv_all
            torch.get_device_module(self.device).empty_cache()
            return None
        recv_cpu = recv_all.cpu()
        del recv_all
        torch.get_device_module(self.device).empty_cache()
        ordered: list[tuple[int, torch.Tensor]] = []
        for r_idx, r_meta in enumerate(all_meta):
            off = 0
            for w_idx, n_f in r_meta:
                ordered.append((w_idx, recv_cpu[r_idx, off : off + n_f]))
                off += n_f
        ordered.sort(key=lambda kv: kv[0])
        frames = torch.cat([t for _, t in ordered], dim=0)
        if pad_pixels > 0:
            frames = frames[:-pad_pixels]
        if tail > 0:
            frames = torch.cat([frames, frames[-1:].repeat(tail, 1, 1, 1)], dim=0)
        print_rank_0(
            f"[magi2] Turbo-VAED VAE{ws} decoded {tuple(frames.shape)} in {time.perf_counter() - t0:.2f}s"
        )
        return frames.numpy()

    # Generation

    @torch.no_grad()
    def generate(self, request: Request, *, latent_path=None) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Run one request on every rank. Rank 0 returns (frames [T, H, W, 3] uint8 at ``request.fps``, audio
        [S, 2]); the other ranks return None."""
        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")
        dev, ec = self.device, self.ec
        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        print_rank_0(
            f"[magi2] {width}x{height} at {request.fps:g} fps, {T} video / {A} audio latents, seed {request.seed}"
        )

        if self.qwen_tp:
            def _prep_prompt_and_groups():
                groups = parse_groups(request.reference_groups)
                prompt = request.prompt
                if request.enhance_prompt:
                    if groups:
                        print_rank_0("[magi2] skipping prompt enhancement for R2VA (reference_groups provided)")
                    else:
                        prompt = run_prompt_enhancement(prompt, request.image, pe_config=request.pe_config)
                        print_rank_0(f"[magi2] prompt enhanced ({len(prompt)} chars)")
                return prompt, groups

            prompt_tp, groups_tp = parallel.run_on_main(_prep_prompt_and_groups, dev)
            text_tp = self.text_encoder.encode(prompt_tp, groups_tp)
            pre_ref_imgs, pre_ref_vids = None, None
            if (
                os.environ.get("MAGI2_REF_VAE_PARALLEL", "0") == "1"
                and parallel.world_size() > 1
                and groups_tp
            ):
                imgs_tp, vids_tp, _, _ = split_groups(groups_tp)
                if len(imgs_tp) + len(vids_tp) > 1:
                    pre_ref_imgs, pre_ref_vids = self._encode_ref_media_parallel(imgs_tp, vids_tp)
            cond = parallel.run_on_main(
                lambda: self._encode_conditions(
                    request,
                    width,
                    height,
                    precomputed_text=text_tp,
                    precomputed_ref_images=pre_ref_imgs,
                    precomputed_ref_videos=pre_ref_vids,
                ),
                dev,
            )
        else:
            cond = parallel.run_on_main(lambda: self._encode_conditions(request, width, height), dev)

        def to(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t.to(dev) for t in tensors]

        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(
            audios=to(cond["ref_audios"]),
            images=to(cond["ref_images"]),
            videos=to(cond["ref_videos"]),
            audio_parents=cond["audio_parents"],
        )
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=request.fps,
            stride=ec.vae_stride[0],
            audio_len=A,
            text=cond["text"].to(dev),
            refs=refs,
            device=dev,
        )
        print_rank_0(f"[magi2] {seq.valid} tokens")
        stream = self.model.prefetch
        if stream is not None:
            before = stream.loads, stream.loaded_bytes
        start = time.perf_counter()
        video, audio = denoise(
            self.model,
            seq,
            video=sample_noise((1, ec.z_dim, *grid), seed=request.seed, stream="base_video", device=dev)[0],
            audio=sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0],
            first_frame=None if cond["first_frame"] is None else cond["first_frame"].to(dev),
            steps=ec.num_inference_steps,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
        del seq
        if stream is not None:
            stream.release()
            count = stream.loads - before[0]
            if count != len(stream.entries) * ec.num_inference_steps:
                raise RuntimeError(f"Unexpected streamed block count: {count}")
            print(f"[magi2] rank={parallel.rank()} device={dev} streamed_blocks={count} "
                  f"loaded_bytes={stream.loaded_bytes-before[1]} denoise_wall={time.perf_counter()-start:.3f}s",
                  flush=True)
        print_mem_info_rank_0("[magi2] denoising done", dev)

        if self.vae_parallel:
            if parallel.is_main():
                if not video.isfinite().all() or not audio.isfinite().all():
                    raise RuntimeError("Non-finite MAGI-2 output latents")
                if latent_path is not None:
                    from safetensors.torch import save_file

                    os.makedirs(os.path.dirname(os.path.abspath(latent_path)), exist_ok=True)
                    save_file({"video": video.contiguous().cpu(), "audio": audio.contiguous().cpu()}, latent_path)
            frames = self._decode_video_parallel(video, tail_frames(request.fps))
            if not parallel.is_main():
                return None
            return frames, self._decode_audio(audio)

        if not parallel.is_main():
            return None
        if not video.isfinite().all() or not audio.isfinite().all():
            raise RuntimeError("Non-finite MAGI-2 output latents")
        if latent_path is not None:
            from safetensors.torch import save_file

            os.makedirs(os.path.dirname(os.path.abspath(latent_path)), exist_ok=True)
            save_file({"video": video.contiguous().cpu(), "audio": audio.contiguous().cpu()}, latent_path)
        return self._decode_video(video, tail_frames(request.fps)), self._decode_audio(audio)

    def run(self, request: Request, output_path: str) -> None:
        result = self.generate(request, latent_path=output_path + ".safetensors" if self.save_latents else None)
        if result is not None:
            frames, waveform = result
            if not np.isfinite(waveform).all():
                raise RuntimeError("Non-finite MAGI-2 audio")
            save_video(output_path, frames, request.fps, waveform, self.audio_vae.sample_rate)
            print_rank_0(f"[magi2] saved {output_path}")
        parallel.barrier()
