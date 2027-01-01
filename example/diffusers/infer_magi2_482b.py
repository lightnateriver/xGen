"""xGen CLI for MAGI-2 482B (T2VA / I2VA / R2VA + optional Prompt Enhancement + SP8)."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from x_diffusers.framework.magi2_482b import Magi2Config, PE_RESPONSE_MODES, PEConfig, parallel
from x_diffusers.framework.magi2_482b.checkpoint import describe_model, validate_assets
from x_diffusers.framework.magi2_482b.pe_markdown import render_markdown
from x_diffusers.framework.magi2_482b.pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    TEXT_ENCODER_MODES,
    Magi2BasePipeline,
    Request,
    infer_task_type,
    latent_lengths,
    validate_sp_topology,
)
from x_diffusers.framework.magi2_482b.references import parse_groups

TASK_TYPES = ("auto", "t2va", "i2va", "r2va")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--inspect", action="store_true", help="Report DiT weight storage without reading checkpoints"
    )
    mode.add_argument(
        "--check-checkpoint", action="store_true", help="Check local assets and all DiT tensor headers"
    )
    p.add_argument("--world-size", type=int, default=8, help="Rank count for offline inspection only")
    p.add_argument("--sp", type=int, default=None, help="Require DiT attention Ulysses SP degree (e.g. 8 on 8x910B3)")
    p.add_argument("--device", choices=("npu", "cuda"), default=os.getenv("XGEN_DEVICE", "npu"))
    p.add_argument(
        "--model-path", "--model_path", type=Path, help="Parent of base/, text_encoder/, vae/ and ear_vae/"
    )
    p.add_argument("--task-type", "--task_type", choices=TASK_TYPES, default="auto",
                   help="Explicitly validate task mode: auto, t2va, i2va, or r2va")
    inputs = p.add_mutually_exclusive_group()
    inputs.add_argument("--prompt")
    inputs.add_argument("--prompt-file", "--prompt_file", type=Path)
    inputs.add_argument("--samples", type=Path, help="JSON array using the official sample schema")
    p.add_argument("--image", help="First-frame image path for I2VA")
    p.add_argument("--reference-groups", "--reference_groups", help="JSON array or local JSON file for R2VA")
    p.add_argument("--reference-images", "--reference_images", nargs="*", default=None,
                   help="Convenience R2VA reference image paths (appended as image_path groups)")
    p.add_argument("--reference-videos", "--reference_videos", nargs="*", default=None,
                   help="Convenience R2VA reference video paths (paired with own audio unless --no-reference-video-audio)")
    p.add_argument("--no-reference-video-audio", action="store_true",
                   help="Do not attach the audio track from --reference-videos")
    p.add_argument("--reference-audios", "--reference_audios", nargs="*", default=None,
                   help="Convenience R2VA standalone reference audio paths")
    p.add_argument("--resolution", choices=SIZES, default="720p")
    p.add_argument("--aspect-ratio", "--aspect_ratio", choices=ASPECT_RATIOS, default="16:9")
    p.add_argument("--fps", type=float, choices=FRAME_RATES, default=25.0)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--video-decoder", "--video_decoder", choices=("turbo", "wan"), default="turbo")
    p.add_argument("--enhance-prompt", "--enhance_prompt", action=argparse.BooleanOptionalAction, default=False,
                   help="Run official T2V/I2V LLM prompt enhancement (skipped for R2VA)")
    p.add_argument("--pe-base-url", "--pe_base_url", default=None,
                   help="Third-party OpenAI-compatible PE base URL (defaults to MAGI2_PE_BASE_URL)")
    p.add_argument("--pe-model", "--pe_model", default=None,
                   help="Third-party PE LLM/VLM model name (defaults to MAGI2_PE_MODEL)")
    p.add_argument("--pe-api-key", "--pe_api_key", default=None,
                   help="Third-party PE API key override (defaults to MAGI2_PE_API_KEY)")
    p.add_argument("--pe-response-mode", "--pe_response_mode", choices=PE_RESPONSE_MODES, default=None,
                   help="Structured JSON mode for PE endpoint: auto, json_schema, json_object, or none")
    p.add_argument("--text-encoder-mode", "--text_encoder_mode", choices=TEXT_ENCODER_MODES, default="auto",
                   help="Qwen3.5-27B placement: auto (npu-stream with block-prefetch), npu-stream, cpu, or device")
    p.add_argument("--output", type=Path, default=Path("outputs/magi2_482b"))
    p.add_argument("--save-path", "--save_path", type=Path, default=None,
                   help="Exact .mp4 destination for single-sample mode")
    p.add_argument("--summary-json", "--summary_json", type=Path, default=None,
                   help="Optional path to write per-run JSON metrics summary (rank 0)")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--block-prefetch", "--block_prefetch", action="store_true",
                   help="Keep dense blocks on device and stream rank-local MoE blocks through xGen's two slots")
    p.add_argument("--no-pin-memory", action="store_true", help="Use pageable host staging with BlockPrefetch")
    p.add_argument("--text-features", "--text_features", type=Path, help="Offline Qwen3.5-27B prompt-bound safetensors")
    p.add_argument("--save-latents", "--save_latents", action="store_true",
                   help="Save raw denoised audio and video before decode")
    return p


def _cli_reference_groups(args):
    if args.reference_groups is not None:
        if any((args.reference_images, args.reference_videos, args.reference_audios)):
            raise ValueError("Do not combine --reference-groups with --reference-images/videos/audios")
        return args.reference_groups
    groups = []
    for path in args.reference_images or ():
        groups.append({"image_path": path})
    for path in args.reference_videos or ():
        group = {"video_path": path}
        if not args.no_reference_video_audio:
            group["audio_path"] = path
        groups.append(group)
    for path in args.reference_audios or ():
        groups.append({"audio_path": path})
    return groups or None


def _validate_task_mode(expected: str, req: Request, idx: int) -> str:
    actual = infer_task_type(req)
    if expected != "auto" and actual != expected:
        raise ValueError(
            f"Sample {idx} resolved to task_type={actual!r}, but --task-type={expected!r} was requested"
        )
    return actual


def requests(args):
    cli_groups = _cli_reference_groups(args)
    samples = [
        dict(
            prompt=args.prompt,
            prompt_file=args.prompt_file,
            image=args.image,
            reference_groups=cli_groups,
            task_type=args.task_type,
        )
    ]
    if args.samples:
        if args.image or cli_groups:
            raise ValueError("Supply image and reference_groups per sample when using --samples")
        if args.save_path:
            raise ValueError("Use --output directory instead of --save-path with --samples")
        samples = json.loads(args.samples.read_text(encoding="utf-8"))
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected a non-empty JSON array of samples")
    seen = set()
    for idx, sample in enumerate(samples):
        prompt = sample.get("prompt")
        if sample.get("prompt_file"):
            path = Path(sample["prompt_file"])
            prompt = path.read_text(encoding="utf-8").strip()
            if path.suffix.lower() == ".json":
                prompt = render_markdown(prompt)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Sample {idx} needs a prompt or prompt_file")
        groups = sample.get("reference_groups")
        if isinstance(groups, str) and groups.strip() and not groups.lstrip().startswith("["):
            groups = Path(groups).read_text(encoding="utf-8")
        groups = parse_groups(groups)
        image = sample.get("image")
        paths = [path for group in groups for path in group.values()]
        for path in paths + ([image] if image else []):
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        pe_cfg = None
        if any((args.pe_api_key, args.pe_base_url, args.pe_model, args.pe_response_mode)):
            pe_cfg = PEConfig(
                api_key=args.pe_api_key,
                base_url=args.pe_base_url,
                model=args.pe_model,
                response_mode=args.pe_response_mode,
            )
        req = Request(
            prompt=prompt,
            image=image,
            reference_groups=groups,
            resolution=sample.get("resolution", args.resolution),
            fps=float(sample.get("fps", args.fps)),
            seconds=float(sample.get("seconds", args.seconds)),
            aspect_ratio=sample.get("aspect_ratio", args.aspect_ratio),
            seed=int(sample.get("seed", args.seed)),
            enhance_prompt=bool(sample.get("enhance_prompt", args.enhance_prompt)),
            pe_config=pe_cfg,
        )
        if req.resolution not in SIZES or req.fps not in FRAME_RATES or req.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"Unsupported resolution, fps or aspect ratio for sample {idx}")
        expected_task = sample.get("task_type", args.task_type)
        if expected_task not in TASK_TYPES:
            raise ValueError(f"Unsupported task_type {expected_task!r} for sample {idx}")
        _validate_task_mode(expected_task, req, idx)
        latent_lengths(req.seconds, req.fps, 4)
        if args.save_path and len(samples) == 1:
            dest = args.save_path
        else:
            name = sample.get("name", f"sample_{idx:03d}")
            if not name or Path(name).name != name or name in seen:
                raise ValueError(f"Expected a unique filename without directories for sample {idx}")
            seen.add(name)
            dest = args.output / f"{name}.mp4"
        if not (args.skip_existing and dest.is_file()):
            yield req, str(dest)


def main(argv=None):
    args = parser().parse_args(argv)
    if args.model_path:
        os.environ["MAGI2_CKPT_ROOT"] = str(args.model_path.expanduser().resolve())
    config = Magi2Config()
    ec = config.evaluation_config
    ec.video_decoder = args.video_decoder
    if args.inspect or args.check_checkpoint:
        ranks = args.sp if args.sp is not None else args.world_size
        if args.sp is not None:
            validate_sp_topology(args.sp, config, world_size=ranks)
        if args.check_checkpoint:
            validate_assets(ec)
        summary = describe_model(
            config.arch_config, ranks, ec.model_path if args.check_checkpoint else None,
            block_prefetch=args.block_prefetch,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.device not in ("npu", "cuda"):
        raise ValueError("Select --device npu or --device cuda for generation. Use --inspect on CPU.")
    # One process decides which samples to skip. Diverging lists would deadlock the collectives.
    try:
        device = parallel.init_distributed(args.device)
        if args.sp is not None:
            validate_sp_topology(args.sp, config)
        jobs = parallel.run_on_main(lambda: list(requests(args)), device)
        if jobs:
            pipe = Magi2BasePipeline(
                config,
                device,
                block_prefetch=args.block_prefetch,
                pin_memory=not args.no_pin_memory,
                text_features=args.text_features,
                save_latents=args.save_latents,
                text_encoder_mode=args.text_encoder_mode,
            )
            summaries = []
            backend = torch.get_device_module(device)
            try:
                for request, path in jobs:
                    task_mode = infer_task_type(request)
                    backend.reset_peak_memory_stats(device)
                    start = time.perf_counter()
                    pipe.run(request, path)
                    elapsed = time.perf_counter() - start
                    peak_alloc = backend.max_memory_allocated(device)
                    peak_res = backend.max_memory_reserved(device)
                    print(
                        f"[magi2] rank={parallel.rank()} pid={os.getpid()} device={device} "
                        f"task={task_mode} sp={parallel.world_size()} "
                        f"peak_allocated={peak_alloc} peak_reserved={peak_res} "
                        f"request_wall={elapsed:.3f}s",
                        flush=True,
                    )
                    if parallel.is_main():
                        summaries.append(
                            {
                                "task_type": task_mode,
                                "sp": parallel.world_size(),
                                "resolution": request.resolution,
                                "aspect_ratio": request.aspect_ratio,
                                "fps": request.fps,
                                "seconds": request.seconds,
                                "seed": request.seed,
                                "enhance_prompt": request.enhance_prompt,
                                "output": path,
                                "request_wall_s": round(elapsed, 3),
                                "peak_allocated_gib": round(peak_alloc / 2**30, 3),
                                "peak_reserved_gib": round(peak_res / 2**30, 3),
                            }
                        )
                        if args.summary_json:
                            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
                            args.summary_json.write_text(
                                json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
                            )
            finally:
                pipe.close()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
