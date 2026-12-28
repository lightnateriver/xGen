# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT single-variable ablation & latent-PSNR benchmark harness for MAGI-2 Preview.

Supports both:
  - Deterministic random weights (``--random_weights_seed 20260950 --skip_aux_models``)
    for immediate 8-card bring-up, HBM accounting, and msprof kernel profiling;
  - Real checkpoint weights with pre-encode float64 video & audio latent PSNR/CosSim
    comparison against a saved BF16 baseline (``--save_base_ref`` / ``--base_ref``).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from x_diffusers.framework.magi2.configuration import Magi2RuntimeConfig
from x_diffusers.framework.magi2.pipeline import Magi2PreviewPipeline
from x_diffusers.framework.magi2.runtime_950 import init_magi2_env


def _query_npu_freq_temp() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            ["npu-smi", "info", "-t", "common", "-i", "0"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        info = {}
        for line in out.splitlines():
            if any(k in line.lower() for k in ("aicore current freq", "temperature")):
                parts = [p.strip() for p in line.split(":", 1)]
                if len(parts) == 2:
                    info[parts[0]] = parts[1]
        return info
    except Exception:
        return {}


def _latent_metrics(pred: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    p = pred.detach().cpu().to(torch.float64)
    r = ref.detach().cpu().to(torch.float64)
    diff = p - r
    mse = float(diff.square().mean().item())
    max_abs = float(diff.abs().max().item())
    rms = float(r.square().mean().sqrt().item())
    peak = max(float(r.abs().max().item()), 1e-12)
    psnr = 20.0 * math.log10(peak / math.sqrt(mse)) if mse > 0 else float("inf")
    cos = float(F.cosine_similarity(p.reshape(1, -1), r.reshape(1, -1)).item())
    return {
        "psnr_db": round(psnr, 3),
        "cos_sim": round(cos, 6),
        "max_abs": round(max_abs, 6),
        "rel_l2": round(math.sqrt(mse) / max(rms, 1e-12), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="MAGI-2 Preview 950 DT ablation benchmark")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--model_path", default="/mnt/sfs_turbo/models/MAGI-2-preview")
    parser.add_argument("--out_dir", default="/tmp/magi2_950dt_bench")
    parser.add_argument("--resolution", choices=("272p", "540p"), default="540p")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="A red fox walks through fresh snow while wind moves the pine branches.")
    parser.add_argument("--cfg", type=int, choices=(1, 2), default=2)
    parser.add_argument("--sp", type=int, default=4)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--te_tp", type=int, default=8)
    parser.add_argument("--random_weights_seed", type=int, default=None)
    parser.add_argument("--skip_aux_models", action="store_true", default=False)
    parser.add_argument("--save_base_ref", action="store_true", default=False)
    parser.add_argument("--base_ref", default=None)

    # Single-variable optimization switches
    parser.add_argument("--cache_step_metadata", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fuse_moe_w13", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fused_qkv_norm_rope", action="store_true", default=False)
    parser.add_argument("--fused_swiglu7", action="store_true", default=False)
    parser.add_argument("--fused_mhc", action="store_true", default=False)
    parser.add_argument("--fused_router", action="store_true", default=False)
    parser.add_argument("--quant_mode", choices=("none", "int8", "mxfp8", "mxfp4_uos"), default="none")
    parser.add_argument("--quant_moe", action="store_true", default=False)
    parser.add_argument("--attn_mode", choices=("fia", "bsa"), default="fia")
    parser.add_argument("--bsa_sparsity", type=float, default=0.50)
    args = parser.parse_args()

    device = init_magi2_env()
    runtime = Magi2RuntimeConfig(
        model_path=args.model_path,
        cfg_parallel_size=args.cfg,
        ulysses_degree=args.sp,
        tensor_parallel_size=args.tp,
        text_encoder_tp_size=args.te_tp,
        vae_parallel=True,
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
        random_weights_seed=args.random_weights_seed,
        skip_aux_models=args.skip_aux_models,
    )

    try:
        pipe = Magi2PreviewPipeline(runtime, device=device)
        for _ in range(args.warmup):
            pipe.generate(prompt=args.prompt, resolution=args.resolution, num_inference_steps=1, seed=args.seed)

        res = pipe.generate(prompt=args.prompt, resolution=args.resolution, num_inference_steps=args.steps, seed=args.seed)
        if pipe.parallel_ctx.global_rank == 0:
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            record = {
                "tag": args.tag,
                "resolution": args.resolution,
                "steps": args.steps,
                "topology": f"CFG{args.cfg}xSP{args.sp}xTP{args.tp}_TETP{args.te_tp}",
                "timings": res.timings,
                "peak_allocated_gib": round(res.peak_allocated_gib, 3),
                "peak_reserved_gib": round(res.peak_reserved_gib, 3),
                "npu_telemetry": _query_npu_freq_temp(),
            }
            ref_path = Path(args.base_ref) if args.base_ref else (out_dir / "base_ref.pt")
            if args.save_base_ref:
                torch.save(
                    {
                        "video_latent": res.video_latent.detach().cpu().to(torch.float64),
                        "audio_latent": res.audio_latent.detach().cpu().to(torch.float64),
                    },
                    ref_path,
                )
            elif ref_path.is_file():
                ref = torch.load(ref_path, map_location="cpu", weights_only=True)
                record["video_fidelity"] = _latent_metrics(res.video_latent, ref["video_latent"])
                record["audio_fidelity"] = _latent_metrics(res.audio_latent, ref["audio_latent"])

            with (out_dir / "results.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(json.dumps(record, indent=2, ensure_ascii=False), flush=True)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
