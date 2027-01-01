"""Unified xGen adaptor for MAGI-2 482B (T2VA / I2VA / R2VA + PE + DiT Attention SP8).

Kept isolated from legacy H3/diffusers imports so it works cleanly both in the full xGen
environment and in the dedicated ``transformers==5.17.0`` MAGI-2 482B environment.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

from x_diffusers.framework.magi2_482b import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    Magi2BasePipeline,
    Magi2Config,
    PEConfig,
    Request,
    infer_task_type,
    parallel,
    render_markdown,
    validate_sp_topology,
)
from x_diffusers.framework.magi2_482b.references import parse_groups

MAGI2_482B_MODEL_NAMES = frozenset({"MAGI-2", "MAGI-2-482B", "magi-2", "magi2-482b", "magi2_482b"})

_TASK_TYPE_ALIASES = {
    "t2v": "t2va",
    "t2va": "t2va",
    "i2v": "i2va",
    "fl2va": "i2va",
    "i2va": "i2va",
    "ref2va": "r2va",
    "r2v": "r2va",
    "r2va": "r2va",
    "auto": "auto",
}

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".aac", ".ogg", ".m4a"}


def is_magi2_482b_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return model_name in MAGI2_482B_MODEL_NAMES or model_name.lower() in MAGI2_482B_MODEL_NAMES


def _resolve_resolution_and_aspect(args: Any) -> tuple[str, str]:
    resolution = getattr(args, "magi2_resolution", None)
    aspect_ratio = getattr(args, "magi2_aspect_ratio", None)
    if resolution is not None and aspect_ratio is not None:
        return resolution, aspect_ratio
    width = getattr(args, "width", None)
    height = getattr(args, "height", None)
    if width and height:
        for res_key, ratios in SIZES.items():
            for ratio_key, (w, h) in ratios.items():
                if (w, h) == (int(width), int(height)):
                    return resolution or res_key, aspect_ratio or ratio_key
        if resolution is None:
            resolution = "720p" if min(int(width), int(height)) >= 640 else "540p"
    return resolution or "720p", aspect_ratio or "16:9"


def _resolve_prompt(args: Any) -> str:
    prompt_file = getattr(args, "prompt_file", None)
    if prompt_file:
        path = Path(prompt_file)
        text = path.read_text(encoding="utf-8").strip()
        return render_markdown(text) if path.suffix.lower() == ".json" else text
    prompt = getattr(args, "prompt", "") or ""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("MAGI-2 requires a non-empty --prompt or --prompt_file")
    return prompt.strip()


def _resolve_reference_groups(args: Any) -> list[dict[str, str]]:
    raw = getattr(args, "magi2_reference_groups", None)
    if raw:
        if isinstance(raw, str) and raw.strip() and not raw.lstrip().startswith("["):
            raw = Path(raw).read_text(encoding="utf-8")
        return parse_groups(raw)
    ref_paths = getattr(args, "reference_paths", None)
    if not ref_paths:
        return []
    groups: list[dict[str, str]] = []
    for path in ref_paths:
        ext = Path(path).suffix.lower()
        if ext in _IMAGE_EXTS:
            groups.append({"image_path": str(path)})
        elif ext in _VIDEO_EXTS:
            groups.append({"video_path": str(path), "audio_path": str(path)})
        elif ext in _AUDIO_EXTS:
            groups.append({"audio_path": str(path)})
        else:
            raise ValueError(f"Unsupported MAGI-2 reference file extension for {path}")
    return parse_groups(groups)


def build_magi2_request(args: Any) -> Request:
    """Convert unified xGen CLI/server args into a validated MAGI-2 482B Request."""
    resolution, aspect_ratio = _resolve_resolution_and_aspect(args)
    if resolution not in SIZES:
        raise ValueError(f"Unsupported MAGI-2 resolution {resolution!r}; expected {list(SIZES)}")
    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError(f"Unsupported MAGI-2 aspect_ratio {aspect_ratio!r}; expected {list(ASPECT_RATIOS)}")

    fps = float(getattr(args, "magi2_fps", None) or getattr(args, "save_fps", None) or 25.0)
    if fps not in FRAME_RATES:
        raise ValueError(f"Unsupported MAGI-2 fps {fps!r}; expected {list(FRAME_RATES)}")

    seconds = float(getattr(args, "magi2_seconds", None) or 10.0)
    image = getattr(args, "i2v_image_path", None) or getattr(args, "keyframe_image", None) or getattr(args, "image", None)
    groups = _resolve_reference_groups(args)
    pe_cfg = None
    pe_vals = (
        getattr(args, "magi2_pe_api_key", None),
        getattr(args, "magi2_pe_base_url", None),
        getattr(args, "magi2_pe_model", None),
        getattr(args, "magi2_pe_response_mode", None),
    )
    if any(pe_vals):
        pe_cfg = PEConfig(
            api_key=pe_vals[0],
            base_url=pe_vals[1],
            model=pe_vals[2],
            response_mode=pe_vals[3],
        )
    req = Request(
        prompt=_resolve_prompt(args),
        image=image or None,
        reference_groups=groups,
        seconds=seconds,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        fps=fps,
        seed=int(getattr(args, "seed", 42)),
        enhance_prompt=bool(getattr(args, "magi2_enhance_prompt", False)),
        pe_config=pe_cfg,
    )
    raw_task = getattr(args, "task_type", "auto") or "auto"
    canonical = _TASK_TYPE_ALIASES.get(str(raw_task).lower())
    if canonical is None:
        raise ValueError(f"Unsupported MAGI-2 task_type {raw_task!r}")
    actual = infer_task_type(req)
    if canonical != "auto" and actual != canonical:
        raise ValueError(
            f"MAGI-2 task_type={raw_task!r} (canonical {canonical!r}) does not match inputs "
            f"(resolved {actual!r}: image={bool(req.image)}, reference_groups={len(req.reference_groups)})"
        )
    return req


class Magi2AdaptorManager:
    """Lifecycle wrapper for MAGI-2 482B inside xGen InferenceManager / unified CLI."""

    def __init__(self) -> None:
        self.pipe: Optional[Magi2BasePipeline] = None
        self._init_key: Optional[tuple] = None

    def _build_config(self, args: Any) -> Magi2Config:
        model_path = getattr(args, "pretrained_model_name_or_path", None) or getattr(args, "model_path", None)
        if model_path and model_path != "Wan-AI/Wan2.2-T2V-14B-Diffusers":
            os.environ["MAGI2_CKPT_ROOT"] = str(Path(model_path).expanduser().resolve())
        config = Magi2Config()
        decoder = getattr(args, "magi2_video_decoder", None) or "turbo"
        config.evaluation_config.video_decoder = decoder
        return config

    def infer(self, args: Any, device: Optional[torch.device] = None) -> float:
        config = self._build_config(args)
        sp = getattr(args, "sp", None)
        if sp is not None:
            validate_sp_topology(int(sp), config)
        req = build_magi2_request(args)

        if device is None:
            kind = os.getenv("XGEN_DEVICE", "npu")
            local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
            device = torch.device(kind, local_rank) if kind != "cpu" else torch.device("cpu")

        block_prefetch = bool(getattr(args, "magi2_block_prefetch", False))
        pin_memory = bool(getattr(args, "magi2_pin_memory", True))
        text_encoder_mode = getattr(args, "magi2_text_encoder_mode", "auto") or "auto"
        text_features = getattr(args, "magi2_text_features", None)
        save_latents = bool(getattr(args, "magi2_save_latents", False))
        key = (
            config.evaluation_config.model_path,
            config.evaluation_config.video_decoder,
            block_prefetch,
            pin_memory,
            text_encoder_mode,
            str(text_features) if text_features else None,
            save_latents,
        )
        if self.pipe is None or self._init_key != key:
            if self.pipe is not None:
                self.pipe.close()
            self.pipe = Magi2BasePipeline(
                config,
                device,
                block_prefetch=block_prefetch,
                pin_memory=pin_memory,
                text_features=text_features,
                save_latents=save_latents,
                text_encoder_mode=text_encoder_mode,
            )
            self._init_key = key

        save_path = getattr(args, "save_path", None) or "outputs/magi2_482b/output.mp4"
        started = time.perf_counter()
        self.pipe.run(req, str(save_path))
        return time.perf_counter() - started

    def close(self) -> None:
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
            self._init_key = None


def run_unified_cli(args: Any) -> float:
    """Entry helper used by ``example/diffusers/infer.py`` when ``--model MAGI-2`` is selected."""
    kind = os.getenv("XGEN_DEVICE", "npu")
    device = parallel.init_distributed(kind)
    manager = Magi2AdaptorManager()
    try:
        elapsed = manager.infer(args, device=device)
        if parallel.is_main():
            print(f"[magi2] unified infer completed in {elapsed:.3f}s -> {getattr(args, 'save_path', '')}", flush=True)
        return elapsed
    finally:
        manager.close()
        if dist.is_initialized():
            dist.destroy_process_group()
