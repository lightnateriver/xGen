"""HTTP service for MAGI-2 482B (T2VA / I2VA / R2VA + optional Prompt Enhancement + SP8).

Runs cleanly in the isolated ``transformers==5.17.0`` MAGI-2 482B environment without pulling
legacy H3 dependencies. Under ``torchrun --nproc-per-node=8``, rank 0 serves Flask HTTP while
worker ranks 1..7 block on a distributed broadcast loop and execute every request in lockstep.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.distributed as dist

from x_diffusers.framework.magi2_482b import (
    ASPECT_RATIOS,
    FRAME_RATES,
    PE_RESPONSE_MODES,
    SIZES,
    TEXT_ENCODER_MODES,
    Magi2BasePipeline,
    Magi2Config,
    PEConfig,
    Request,
    infer_task_type,
    parallel,
    render_markdown,
    validate_sp_topology,
)
from x_diffusers.framework.magi2_482b.pipeline import latent_lengths
from x_diffusers.framework.magi2_482b.references import parse_groups

logger = logging.getLogger("magi2_482b_server")

_STOP_SENTINEL = {"__stop__": True}
_VALID_TASK_TYPES = ("auto", "t2va", "i2va", "r2va")


def _materialize_media(value: str, work_dir: Path, prefix: str) -> str:
    """Resolve a local path or ``data:<mime>;base64,...`` URI into a local file path."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Empty media input for {prefix}")
    if value.startswith("data:"):
        header, _, payload = value.partition(",")
        if not payload:
            raise ValueError(f"Malformed data URI for {prefix}")
        ext = ".bin"
        for mime, suffix in (
            ("image/png", ".png"),
            ("image/jpeg", ".jpg"),
            ("image/webp", ".webp"),
            ("video/mp4", ".mp4"),
            ("audio/wav", ".wav"),
            ("audio/mpeg", ".mp3"),
            ("audio/flac", ".flac"),
        ):
            if mime in header.lower():
                ext = suffix
                break
        dest = work_dir / f"{prefix}{ext}"
        dest.write_bytes(base64.b64decode(payload))
        return str(dest)
    path = Path(value)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {value}")
    return str(path.resolve())


def parse_http_payload(
    payload: dict[str, Any],
    *,
    work_dir: Path,
    default_enhance_prompt: bool = False,
) -> tuple[Request, str]:
    """Validate an incoming HTTP JSON request and return ``(Request, task_type)``."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    if "prompt_json" in payload and payload["prompt_json"] is not None:
        prompt = render_markdown(payload["prompt_json"])
    else:
        prompt = payload.get("prompt", "")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Request requires a non-empty 'prompt' or 'prompt_json'")
    prompt = prompt.strip()

    image = payload.get("image")
    if image:
        image = _materialize_media(image, work_dir, "first_frame")
    else:
        image = None

    raw_groups = payload.get("reference_groups")
    groups: list[dict[str, str]] = []
    if raw_groups:
        parsed = parse_groups(raw_groups)
        for idx, group in enumerate(parsed):
            resolved_group: dict[str, str] = {}
            for key, media_val in group.items():
                resolved_group[key] = _materialize_media(media_val, work_dir, f"ref_{idx}_{key}")
            groups.append(resolved_group)

    resolution = str(payload.get("resolution", "720p"))
    aspect_ratio = str(payload.get("aspect_ratio", "16:9"))
    fps = float(payload.get("fps", 25.0))
    seconds = float(payload.get("seconds", 10.0))
    seed = int(payload.get("seed", 42))
    enhance_prompt = bool(payload.get("enhance_prompt", default_enhance_prompt))

    if resolution not in SIZES:
        raise ValueError(f"Unsupported resolution {resolution!r}; expected {list(SIZES)}")
    if aspect_ratio not in ASPECT_RATIOS:
        raise ValueError(f"Unsupported aspect_ratio {aspect_ratio!r}; expected {list(ASPECT_RATIOS)}")
    if fps not in FRAME_RATES:
        raise ValueError(f"Unsupported fps {fps!r}; expected {list(FRAME_RATES)}")
    latent_lengths(seconds, fps, 4)

    pe_cfg = None
    if any(payload.get(k) for k in ("pe_base_url", "pe_model", "pe_api_key", "pe_response_mode")):
        pe_cfg = PEConfig(
            api_key=payload.get("pe_api_key"),
            base_url=payload.get("pe_base_url"),
            model=payload.get("pe_model"),
            response_mode=payload.get("pe_response_mode"),
        )
    req = Request(
        prompt=prompt,
        image=image,
        reference_groups=groups,
        seconds=seconds,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        fps=fps,
        seed=seed,
        enhance_prompt=enhance_prompt,
        pe_config=pe_cfg,
    )
    requested_task = str(payload.get("task_type", "auto")).lower()
    if requested_task not in _VALID_TASK_TYPES:
        raise ValueError(f"Unsupported task_type {requested_task!r}; expected {_VALID_TASK_TYPES}")
    actual_task = infer_task_type(req)
    if requested_task != "auto" and actual_task != requested_task:
        raise ValueError(
            f"Requested task_type={requested_task!r} does not match inputs (resolved {actual_task!r})"
        )
    return req, actual_task


class DistributedMagi2Runner:
    """Thread-safe rank-0 coordinator + worker loop for multi-rank MAGI-2 482B serving."""

    def __init__(
        self,
        pipe: Magi2BasePipeline,
        *,
        output_dir: Path,
        sp: int,
        block_prefetch: bool,
        default_enhance_prompt: bool = False,
    ) -> None:
        self.pipe = pipe
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sp = sp
        self.block_prefetch = block_prefetch
        self.default_enhance_prompt = default_enhance_prompt
        self._lock = threading.Lock()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": "MAGI-2-482B",
            "world_size": parallel.world_size(),
            "dit_attn_sp": self.sp,
            "block_prefetch": self.block_prefetch,
            "supported_tasks": ["t2va", "i2va", "r2va"],
            "resolutions": list(SIZES),
            "aspect_ratios": list(ASPECT_RATIOS),
            "frame_rates": list(FRAME_RATES),
            "pe_configured": bool(os.environ.get("MAGI2_PE_API_KEY")),
            "pe_response_modes": list(PE_RESPONSE_MODES),
        }

    def execute_rank0(self, req: Request, output_path: str) -> dict[str, Any]:
        with self._lock:
            job = {
                "prompt": req.prompt,
                "image": req.image,
                "reference_groups": req.reference_groups,
                "seconds": req.seconds,
                "resolution": req.resolution,
                "aspect_ratio": req.aspect_ratio,
                "fps": req.fps,
                "seed": req.seed,
                "enhance_prompt": req.enhance_prompt,
                "pe_config": (
                    None
                    if req.pe_config is None
                    else {
                        "api_key": req.pe_config.api_key,
                        "base_url": req.pe_config.base_url,
                        "model": req.pe_config.model,
                        "response_mode": req.pe_config.response_mode,
                    }
                ),
                "output_path": output_path,
            }
            if parallel.world_size() > 1:
                dist.broadcast_object_list([job], src=0, device=self.pipe.device)
            started = time.perf_counter()
            self.pipe.run(req, output_path)
            elapsed = time.perf_counter() - started
            return {"output_path": output_path, "elapsed_s": round(elapsed, 3)}

    def worker_loop(self) -> None:
        while True:
            box = [None]
            dist.broadcast_object_list(box, src=0, device=self.pipe.device)
            job = box[0]
            if not job or job.get("__stop__"):
                break
            pe_raw = job.get("pe_config")
            req = Request(
                prompt=job["prompt"],
                image=job["image"],
                reference_groups=job["reference_groups"],
                seconds=job["seconds"],
                resolution=job["resolution"],
                aspect_ratio=job["aspect_ratio"],
                fps=job["fps"],
                seed=job["seed"],
                enhance_prompt=job["enhance_prompt"],
                pe_config=PEConfig(**pe_raw) if pe_raw else None,
            )
            self.pipe.run(req, job["output_path"])

    def shutdown_workers(self) -> None:
        if parallel.world_size() > 1 and parallel.is_main():
            dist.broadcast_object_list([_STOP_SENTINEL], src=0, device=self.pipe.device)


def create_app(
    runner: Any,
    *,
    output_dir: Path,
    default_enhance_prompt: bool = False,
):
    """Build a Flask app wired to ``runner`` (real DistributedMagi2Runner or test double)."""
    from flask import Flask, jsonify, request

    app = Flask(__name__)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    @app.get("/health")
    def health():
        return jsonify(runner.health())

    @app.post("/v1/generate")
    @app.post("/generate")
    def generate():
        payload = request.get_json(silent=True)
        task_id = uuid.uuid4().hex[:12]
        with tempfile.TemporaryDirectory(prefix=f"magi2-{task_id}-") as tmp:
            try:
                req, task_type = parse_http_payload(
                    payload,
                    work_dir=Path(tmp),
                    default_enhance_prompt=default_enhance_prompt,
                )
            except (ValueError, FileNotFoundError) as exc:
                return jsonify({"status": "error", "error": str(exc)}), 400
            out_path = str(output_dir / f"{task_id}_{task_type}.mp4")
            try:
                result = runner.execute_rank0(req, out_path)
            except Exception as exc:
                logger.exception("MAGI-2 generation failed")
                return jsonify({"status": "error", "task_id": task_id, "error": str(exc)}), 500
        return jsonify(
            {
                "status": "ok",
                "task_id": task_id,
                "task_type": task_type,
                "resolution": req.resolution,
                "aspect_ratio": req.aspect_ratio,
                "fps": req.fps,
                "seconds": req.seconds,
                "seed": req.seed,
                "enhance_prompt": req.enhance_prompt,
                **result,
            }
        )

    return app


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="MAGI-2 482B HTTP inference server")
    p.add_argument("--model-path", "--model_path", required=True, type=Path)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--output-dir", "--output_dir", type=Path, default=Path("outputs/magi2_482b_server"))
    p.add_argument("--device", choices=("npu", "cuda"), default=os.getenv("XGEN_DEVICE", "npu"))
    p.add_argument("--sp", type=int, default=8)
    p.add_argument("--video-decoder", choices=("turbo", "wan"), default="turbo")
    p.add_argument("--block-prefetch", action="store_true")
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--text-encoder-mode", choices=TEXT_ENCODER_MODES, default="auto")
    p.add_argument("--enhance-prompt", action="store_true", default=False)
    p.add_argument("--pe-base-url", default=None)
    p.add_argument("--pe-model", default=None)
    p.add_argument("--pe-api-key", default=None)
    p.add_argument("--pe-response-mode", choices=PE_RESPONSE_MODES, default=None)
    return p.parse_args(argv)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    if args.pe_api_key:
        os.environ["MAGI2_PE_API_KEY"] = args.pe_api_key
    if args.pe_base_url:
        os.environ["MAGI2_PE_BASE_URL"] = args.pe_base_url
    if args.pe_model:
        os.environ["MAGI2_PE_MODEL"] = args.pe_model
    if args.pe_response_mode:
        os.environ["MAGI2_PE_RESPONSE_MODE"] = args.pe_response_mode
    os.environ["MAGI2_CKPT_ROOT"] = str(args.model_path.expanduser().resolve())
    config = Magi2Config()
    config.evaluation_config.video_decoder = args.video_decoder
    device = parallel.init_distributed(args.device)
    validate_sp_topology(args.sp, config)

    pipe = Magi2BasePipeline(
        config,
        device,
        block_prefetch=args.block_prefetch,
        pin_memory=not args.no_pin_memory,
        text_encoder_mode=args.text_encoder_mode,
    )
    runner = DistributedMagi2Runner(
        pipe,
        output_dir=args.output_dir,
        sp=args.sp,
        block_prefetch=args.block_prefetch,
        default_enhance_prompt=args.enhance_prompt,
    )
    try:
        if parallel.is_main():
            app = create_app(runner, output_dir=args.output_dir, default_enhance_prompt=args.enhance_prompt)
            app.run(host=args.host, port=args.port, threaded=False)
        else:
            runner.worker_loop()
    finally:
        runner.shutdown_workers()
        pipe.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
