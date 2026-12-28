# SPDX-License-Identifier: Apache-2.0
"""Standalone CLI entrypoint for MAGI-2 Preview T2VA / I2VA on Ascend 950 DT.

Completely isolated from ``example/diffusers/infer.py``, ``adaptor/load_pipe.py``,
and ``server/video/`` so existing xGen models, hardware backends, and entry points
remain byte-for-byte untouched.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from x_diffusers.framework.magi2.configuration import MAGI2_GENERATION_CONFIG, Magi2RuntimeConfig
from x_diffusers.framework.magi2.media import save_magi2_mp4
from x_diffusers.framework.magi2.pipeline import Magi2PreviewPipeline
from x_diffusers.framework.magi2.runtime_950 import init_magi2_env


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MAGI-2 Preview T2VA/I2VA inference on Ascend 950 DT")
    parser.add_argument("--model_path", required=True, help="Local path to sand-ai/MAGI-2-preview checkpoint")
    parser.add_argument("--prompt", required=True, help="Text prompt (plain text or MAGI structured JSON)")
    parser.add_argument("--negative_prompt", default=None, help="Optional negative prompt override")
    parser.add_argument("--image", default=None, help="Optional single reference image path for I2VA")
    parser.add_argument("--resolution", choices=("272p", "540p"), default="540p")
    parser.add_argument("--output_width", type=int, default=None)
    parser.add_argument("--output_height", type=int, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=MAGI2_GENERATION_CONFIG.preview_steps)
    parser.add_argument("--video_guidance_scale", type=float, default=MAGI2_GENERATION_CONFIG.video_guidance_scale)
    parser.add_argument("--audio_guidance_scale", type=float, default=MAGI2_GENERATION_CONFIG.audio_guidance_scale)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", required=True, help="Output MP4 path")
    parser.add_argument("--save_latents", default=None, help="Optional .pt path to save raw float64 latents for PSNR audit")

    # 8x Ascend 950 DT topology (default: CFG=2 x SP=4, Qwen3.5 TP=8 resident)
    parser.add_argument("--cfg_parallel_size", type=int, choices=(1, 2), default=2)
    parser.add_argument("--ulysses_degree", type=int, default=4)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--text_encoder_tp", type=int, default=8)
    parser.add_argument("--vae_parallel", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--text_encoder_resident", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--pin_cpu_memory", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--deterministic", action="store_true", default=False)
    parser.add_argument("--allow_unsupported_topology", action="store_true", default=False)

    # P1 lossless optimizations
    parser.add_argument("--cache_step_metadata", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fuse_moe_w13", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fused_qkv_norm_rope", action="store_true", default=False)
    parser.add_argument("--fused_swiglu7", action="store_true", default=False)
    parser.add_argument("--fused_mhc", action="store_true", default=False)
    parser.add_argument("--fused_router", action="store_true", default=False)

    # P2/P3 opt-in 950 DT deep optimizations (default off)
    parser.add_argument("--quant_mode", choices=("none", "int8", "mxfp8", "mxfp4_uos"), default="none")
    parser.add_argument("--quant_moe", action="store_true", default=False)
    parser.add_argument("--attn_mode", choices=("fia", "bsa"), default="fia")
    parser.add_argument("--bsa_sparsity", type=float, default=0.50)
    parser.add_argument("--bsa_local_radius", type=int, default=1)
    parser.add_argument("--bsa_skip_steps", type=int, default=4)
    parser.add_argument("--bsa_min_seqlen", type=int, default=4096)

    # Benchmark / smoke controls
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--random_weights_seed", type=int, default=None)
    parser.add_argument("--skip_aux_models", action="store_true", default=False)
    return parser


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    args = build_parser().parse_args(argv)
    device = init_magi2_env()

    runtime = Magi2RuntimeConfig(
        model_path=args.model_path,
        cfg_parallel_size=args.cfg_parallel_size,
        ulysses_degree=args.ulysses_degree,
        tensor_parallel_size=args.tensor_parallel_size,
        text_encoder_tp_size=args.text_encoder_tp,
        vae_parallel=args.vae_parallel,
        dtype=torch.bfloat16,
        deterministic=args.deterministic,
        pin_cpu_memory=args.pin_cpu_memory,
        text_encoder_resident=args.text_encoder_resident,
        allow_unsupported_topology=args.allow_unsupported_topology,
        cache_step_metadata=args.cache_step_metadata,
        fuse_moe_w13=args.fuse_moe_w13,
        fused_qkv_norm_rope=args.fused_qkv_norm_rope,
        fused_swiglu7=args.fused_swiglu7,
        fused_mhc=args.fused_mhc,
        fused_router=args.fused_router,
        quant_mode=args.quant_mode,
        quant_moe=args.quant_moe,
        attn_mode=args.attn_mode,
        bsa_sparsity=args.bsa_sparsity,
        bsa_local_radius=args.bsa_local_radius,
        bsa_skip_steps=args.bsa_skip_steps,
        bsa_min_seqlen=args.bsa_min_seqlen,
        random_weights_seed=args.random_weights_seed,
        skip_aux_models=args.skip_aux_models,
    )

    try:
        pipe = Magi2PreviewPipeline(runtime, device=device)
        rank = pipe.parallel_ctx.global_rank
        for run_idx in range(args.warmup + args.repeat):
            res = pipe.generate(
                prompt=args.prompt,
                image=args.image,
                resolution=args.resolution,
                num_inference_steps=args.num_inference_steps,
                seed=args.seed,
                negative_prompt=args.negative_prompt,
                video_guidance_scale=args.video_guidance_scale,
                audio_guidance_scale=args.audio_guidance_scale,
                output_width=args.output_width,
                output_height=args.output_height,
            )
            if run_idx >= args.warmup and rank == 0:
                out_path = Path(args.save_path)
                if args.repeat > 1:
                    out_path = out_path.with_name(f"{out_path.stem}-{run_idx - args.warmup:02d}{out_path.suffix}")
                if res.video is not None:
                    save_magi2_mp4(res.video, res.audio, out_path, fps=res.fps, sample_rate=res.sample_rate)
                if args.save_latents:
                    lat_path = Path(args.save_latents)
                    lat_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "video_latent": res.video_latent.detach().cpu().to(torch.float64),
                            "audio_latent": res.audio_latent.detach().cpu().to(torch.float64),
                            "timings": res.timings,
                            "peak_allocated_gib": res.peak_allocated_gib,
                            "peak_reserved_gib": res.peak_reserved_gib,
                        },
                        lat_path,
                    )
                summary = {
                    "model": "MAGI-2-preview",
                    "resolution": args.resolution,
                    "steps": args.num_inference_steps,
                    "topology": {
                        "cfg": args.cfg_parallel_size,
                        "sp": args.ulysses_degree,
                        "tp": args.tensor_parallel_size,
                        "text_encoder_tp": args.text_encoder_tp,
                    },
                    "timings": res.timings,
                    "peak_allocated_gib": round(res.peak_allocated_gib, 3),
                    "peak_reserved_gib": round(res.peak_reserved_gib, 3),
                    "output": str(out_path),
                }
                print(json.dumps(summary, indent=2), flush=True)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
