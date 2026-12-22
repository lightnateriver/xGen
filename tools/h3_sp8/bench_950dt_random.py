"""Ascend 950 DT SP8 Ref2VA 768p deterministic random-weight benchmark harness.

Protocol:
- Exact real MiniMax-H3 Ref2VA architecture loaded from real config.json files
  with deterministic per-parameter random weights (XGEN_H3_RANDOM_WEIGHTS_SEED).
- Single synthetic reference image (1344x768) + fixed prompt + fixed seed=42.
- SP=8, text_encoder_tp=8, 1344x768 (768p), 124 frames, 24 fps, NO cache, NO LiteVAE.
- Warmup: 1 inference step; Measured: 20 inference steps x 1 run.
- Records per-stage latency breakdown, per-step DiT latency, peak HBM across 8 ranks,
  finiteness checks, and exact PSNR / CosSim / MaxAbsDiff vs S0 BF16 Base.
"""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist

try:
    import torch_npu  # noqa: F401
except ImportError:
    torch_npu = None


DEFAULT_PROMPT = (
    "A cinematic wide shot of a sunlit glass greenhouse with lush botanical plants "
    "swaying gently in the morning breeze, crisp ambient bird song and soft wind chimes."
)


def _sync():
    if torch_npu is not None and torch.npu.is_available():
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def _make_deterministic_ref_image(path: Path, width: int = 1344, height: int = 768) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 1024:
        return path
    rng = np.random.default_rng(20260950)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    r = 0.5 + 0.35 * np.sin(2.0 * np.pi * xx / width) + 0.15 * (yy / height)
    g = 0.5 + 0.35 * np.cos(2.0 * np.pi * yy / height) + 0.15 * (xx / width)
    b = 0.4 + 0.30 * np.sin(4.0 * np.pi * (xx + yy) / (width + height))
    noise = rng.normal(0.0, 0.04, size=(height, width, 3)).astype(np.float32)
    img = np.stack([r, g, b], axis=-1) + noise
    # Add crisp high-contrast geometric anchors for visual/PSNR sensitivity
    img[height // 4 : height // 2, width // 5 : 2 * width // 5, :] = np.array([0.85, 0.25, 0.15])
    img[height // 2 : 3 * height // 4, 3 * width // 5 : 4 * width // 5, :] = np.array([0.12, 0.72, 0.88])
    arr = np.clip(img * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")
    return path


def _extract_rgb_u8(videos, mp4_path: Path | None) -> np.ndarray | None:
    """Convert pipeline ``videos`` output (or fallback MP4) to uint8 [T, H, W, 3]."""
    if videos is not None:
        v = videos
        if isinstance(v, (list, tuple)) and len(v) > 0:
            if isinstance(v[0], (list, tuple)):
                v = v[0]
            if len(v) > 0 and isinstance(v[0], Image.Image):
                return np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in v], axis=0)
            if len(v) > 0 and isinstance(v[0], np.ndarray):
                arr = np.asarray(v[0])
                if arr.ndim == 4:
                    v = arr
                else:
                    v = np.stack(v, axis=0)
        if isinstance(v, torch.Tensor):
            arr = v.detach().float().cpu().numpy()
        elif isinstance(v, np.ndarray):
            arr = v
        else:
            arr = None
        if arr is not None:
            if arr.ndim == 5:
                arr = arr[0]
            # Handle [C, T, H, W] vs [T, C, H, W] vs [T, H, W, C]
            if arr.ndim == 4:
                if arr.shape[0] == 3 and arr.shape[-1] != 3:
                    arr = np.transpose(arr, (1, 2, 3, 0))
                elif arr.shape[1] == 3 and arr.shape[-1] != 3:
                    arr = np.transpose(arr, (0, 2, 3, 1))
            if arr.dtype != np.uint8:
                if np.nanmin(arr) < -0.05:
                    arr = (arr + 1.0) * 0.5
                if np.nanmax(arr) <= 1.5:
                    arr = arr * 255.0
                arr = np.clip(np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0), 0.0, 255.0).astype(np.uint8)
            return arr
    if mp4_path is not None and mp4_path.is_file() and mp4_path.stat().st_size > 1024:
        import av

        frames = []
        with av.open(str(mp4_path)) as container:
            for frame in container.decode(video=0):
                frames.append(frame.to_ndarray(format="rgb24"))
        if frames:
            return np.stack(frames, axis=0)
    return None


def _tensor_metrics(cur: torch.Tensor, ref: torch.Tensor, *, fixed_peak: float | None = None) -> dict:
    cur_f = cur.detach().float().cpu().reshape(-1)
    ref_f = ref.detach().float().cpu().reshape(-1)
    n = min(cur_f.numel(), ref_f.numel())
    cur_f = cur_f[:n]
    ref_f = ref_f[:n]
    nan_cnt = int(torch.isnan(cur_f).sum().item())
    inf_cnt = int(torch.isinf(cur_f).sum().item())
    cur_d = cur_f.double()
    ref_d = ref_f.double()
    diff = cur_d - ref_d
    mse = float((diff * diff).mean().item())
    max_abs = float(diff.abs().max().item()) if n > 0 else 0.0
    ref_power = float((ref_d * ref_d).mean().item())
    if fixed_peak is not None:
        peak = float(fixed_peak)
    else:
        peak = float((ref_d.max() - ref_d.min()).item())
        if peak <= 1e-8:
            peak = 1.0
    if mse <= 0.0:
        psnr_db = 120.0
        snr_db = 120.0
    else:
        psnr_db = 10.0 * math.log10((peak * peak) / mse)
        snr_db = 10.0 * math.log10(max(ref_power, 1e-12) / mse)
    denom = float(cur_d.norm().item() * ref_d.norm().item())
    cossim = float(torch.dot(cur_d, ref_d).item() / denom) if denom > 1e-12 else 0.0
    return {
        "nan": nan_cnt,
        "inf": inf_cnt,
        "std": float(cur_d.std().item()),
        "mse": mse,
        "max_abs_diff": max_abs,
        "psnr_db": round(psnr_db, 4),
        "snr_db": round(snr_db, 4),
        "cossim": round(cossim, 6),
    }


def _install_stage_timers(pipe, state: dict):
    """Wrap ModularPipeline sub-block classes and transformer.forward for exact stage timings."""
    from functools import wraps

    def _collect_blocks(container, prefix=""):
        found = {}
        subs = getattr(container, "sub_blocks", None)
        if not subs:
            return found
        for k, b in subs.items():
            full = f"{prefix}.{k}" if prefix else k
            found[full] = b
            found.update(_collect_blocks(b, full))
        return found

    all_blocks = _collect_blocks(pipe._blocks)
    tracked_classes = {
        "MiniMaxH3Ref2VATextEncoderStep": "text_encode_s",
        "MiniMaxH3Ref2VAReferenceEncoderStep": "ref_vae_encode_s",
        "MiniMaxH3Ref2VADenoiseStep": "denoise_block_s",
        "MiniMaxH3VideoDecodeStep": "video_vae_decode_s",
        "MiniMaxH3AudioDecodeStep": "audio_vae_decode_s",
    }
    patched_cls = set()
    for blk in all_blocks.values():
        cls = type(blk)
        for cls_name, metric_key in tracked_classes.items():
            if any(c.__name__ == cls_name for c in cls.__mro__) and cls not in patched_cls:
                patched_cls.add(cls)
                orig_call = cls.__call__

                def _make_wrapped(fn, mkey):
                    @wraps(fn)
                    def _wrapped(self_blk, *args, **kwargs):
                        _sync()
                        t0 = time.perf_counter()
                        out = fn(self_blk, *args, **kwargs)
                        _sync()
                        dt = time.perf_counter() - t0
                        if state["active"]:
                            state["stages"][mkey] = state["stages"].get(mkey, 0.0) + dt
                        return out

                    return _wrapped

                cls.__call__ = _make_wrapped(orig_call, metric_key)
                break

    transformer = pipe.transformer
    orig_fwd = transformer.forward

    @wraps(orig_fwd)
    def _wrapped_dit_fwd(*args, **kwargs):
        _sync()
        t0 = time.perf_counter()
        out = orig_fwd(*args, **kwargs)
        _sync()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if state["active"]:
            state["dit_step_ms"].append(dt_ms)
        return out

    transformer.forward = _wrapped_dit_fwd


def _run_once(pipe, base_args, num_steps: int, save_path: Path, timer_state: dict):
    from x_base import attention_manager, infer_info
    from x_diffusers.adaptor.h3_runtime import (
        build_video_parameters,
        prepare_h3_media,
        run_video_request,
    )

    run_args = deepcopy(base_args)
    run_args.num_inference_steps = num_steps
    run_args.save_path = str(save_path)
    infer_info.update_info(run_args)
    infer_info._route_b_saved = False

    infer_params = build_video_parameters(run_args, include_keyframes=False)
    prepare_h3_media(pipe, run_args, infer_params)

    if run_args.atten == "rainfusion":
        num_latent_frames = (run_args.frames - 1) // 4 + 1
        attention_manager.set_rainfusion_attention(
            [num_latent_frames, run_args.height // 16, run_args.width // 16],
            skip_timesteps=int(run_args.rainfusion_ratio * infer_params["num_inference_steps"]),
            sparsity=getattr(run_args, "rainfusion_sparsity", 0.64),
        )
    if run_args.atten == "sparse":
        attention_manager.set_ada_bsa_sparse_flash_attention(run_args.ada_sparsity)
    if getattr(run_args, "rope_table_cache", False):
        from x_base.operator.rope import enable_rope_cache

        enable_rope_cache()

    timer_state["stages"] = {}
    timer_state["dit_step_ms"] = []
    timer_state["active"] = True

    dist.barrier()
    _sync()
    t0 = time.perf_counter()
    result = run_video_request(
        pipe,
        run_args,
        infer_params,
        output=["latents", "audio_latents", "videos", "audio", "sampling_rate"],
    )
    _sync()
    dist.barrier()
    wall_s = time.perf_counter() - t0
    timer_state["active"] = False
    return result, wall_s


def main():
    parser = argparse.ArgumentParser(description="Ascend 950 DT SP8 Ref2VA 768p benchmark")
    parser.add_argument("--tag", required=True, help="Experiment tag, e.g. S0_base, S1_1_rmsnorm_rope")
    parser.add_argument("--out_dir", default="/mnt/paas/workspace/bench_950dt")
    parser.add_argument("--model_dir", default="/mnt/sfs_turbo/models/MiniMax-H3")
    parser.add_argument("--random_seed", type=int, default=20260950)
    parser.add_argument("--warmup_steps", type=int, default=1)
    parser.add_argument("--bench_steps", type=int, default=20)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_base_ref", action="store_true")
    parser.add_argument("--base_ref", default=None, help="Path to S0 base_ref.pt (default: <out_dir>/base_ref.pt)")
    bench_args, xgen_extra = parser.parse_known_args()

    os.environ.setdefault("XGEN_DEVICE", "npu")
    os.environ.setdefault("TORCH_NPU_DEVICE_CAPABILITY", "8,0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ["XGEN_H3_RANDOM_WEIGHTS_SEED"] = str(bench_args.random_seed)
    os.environ.setdefault("HCCL_DETERMINISTIC", "true")
    os.environ.setdefault("H3_TEXT_ENCODER_RESIDENT", "0")
    os.environ.pop("HCCL_NPU_SOCKET_PORT_RANGE", None)

    out_dir = Path(bench_args.out_dir)
    ref_img_path = out_dir / "inputs" / "ref01.png"
    base_ref_path = Path(bench_args.base_ref) if bench_args.base_ref else (out_dir / "base_ref.pt")

    from x_diffusers import init_env, parse_args
    from x_diffusers.adaptor.h3_runtime import release_request_memory
    from x_diffusers.adaptor.load_pipe import load_pipe

    init_env()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1

    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        _make_deterministic_ref_image(ref_img_path, width=bench_args.width, height=bench_args.height)
    dist.barrier()

    # Build xGen CLI args cleanly (user overrides in xgen_extra take precedence)
    default_argv = [
        "bench_950dt",
        "--model", "MiniMax-H3",
        "--task_type", "ref2va",
        "--pretrained_model_name_or_path", bench_args.model_dir,
        "--prompt", DEFAULT_PROMPT,
        "--save_path", str(out_dir / f"{bench_args.tag}.mp4"),
        "--width", str(bench_args.width),
        "--height", str(bench_args.height),
        "--frames", str(bench_args.frames),
        "--save_fps", str(bench_args.fps),
        "--num_inference_steps", str(bench_args.bench_steps),
        "--seed", str(bench_args.seed),
        "--dtype", "bf16",
        "--sp", str(world),
        "--text_encoder_tp", str(world),
        "--h3_dit_residency", "resident",
        "--h3_refiner_ff_chunk_size", "0",
        "--h3_keep_steps", "100",
        "--reference_paths", str(ref_img_path),
        "--h3_reference_image_resize_mode", "max",
    ]
    sys.argv = default_argv + xgen_extra
    args = parse_args()

    t_load0 = time.perf_counter()
    pipe = load_pipe(args)
    _sync()
    dist.barrier()
    load_s = time.perf_counter() - t_load0

    timer_state = {"active": False, "stages": {}, "dit_step_ms": []}
    _install_stage_timers(pipe, timer_state)

    if rank == 0:
        print(
            f"[BENCH {bench_args.tag}] Loaded pipeline in {load_s:.2f}s "
            f"(matmul_quant={args.matmul_quant}, atten={args.atten}, phaa_num={args.phaa_num}, "
            f"vae={args.h3_vae_backend}, rope_fused={args.rope_fused}, h3_opts={getattr(args, 'h3_opts', None)}, "
            f"X_GEN_FUSED_RMSNORM={os.environ.get('X_GEN_FUSED_RMSNORM', '1')})",
            flush=True,
        )

    # 1. Warmup (1 step)
    warm_mp4 = out_dir / f"warm_{bench_args.tag}.mp4"
    warm_res, warm_s = _run_once(pipe, args, bench_args.warmup_steps, warm_mp4, timer_state)
    del warm_res
    release_request_memory()
    if rank == 0:
        print(f"[BENCH {bench_args.tag}] Warmup ({bench_args.warmup_steps} step) done in {warm_s:.2f}s", flush=True)

    # 2. Measured run (20 steps x 1)
    dist.barrier()
    torch.npu.reset_peak_memory_stats()
    meas_mp4 = out_dir / f"{bench_args.tag}.mp4"
    res, e2e_s = _run_once(pipe, args, bench_args.bench_steps, meas_mp4, timer_state)

    peak_alloc = torch.tensor(torch.npu.max_memory_allocated() / (1024 ** 3), device="npu")
    peak_resv = torch.tensor(torch.npu.max_memory_reserved() / (1024 ** 3), device="npu")
    dist.all_reduce(peak_alloc, op=dist.ReduceOp.MAX)
    dist.all_reduce(peak_resv, op=dist.ReduceOp.MAX)

    if rank == 0:
        latents = res.get("latents")
        audio_latents = res.get("audio_latents")
        videos = res.get("videos")
        rgb_u8 = _extract_rgb_u8(videos, meas_mp4)

        lat_cpu = latents.detach().float().cpu() if isinstance(latents, torch.Tensor) else None
        alat_cpu = audio_latents.detach().float().cpu() if isinstance(audio_latents, torch.Tensor) else None

        if bench_args.save_base_ref:
            torch.save(
                {
                    "tag": bench_args.tag,
                    "random_seed": bench_args.random_seed,
                    "seed": bench_args.seed,
                    "latents": lat_cpu,
                    "audio_latents": alat_cpu,
                    "video_rgb_u8": torch.from_numpy(rgb_u8) if rgb_u8 is not None else None,
                },
                base_ref_path,
            )
            print(f"[BENCH {bench_args.tag}] Saved Base reference to {base_ref_path}", flush=True)

        precision = {}
        if base_ref_path.is_file():
            ref = torch.load(base_ref_path, map_location="cpu", weights_only=False)
            if lat_cpu is not None and ref.get("latents") is not None:
                precision["video_latent"] = _tensor_metrics(lat_cpu, ref["latents"])
            if alat_cpu is not None and ref.get("audio_latents") is not None:
                precision["audio_latent"] = _tensor_metrics(alat_cpu, ref["audio_latents"])
            if rgb_u8 is not None and ref.get("video_rgb_u8") is not None:
                precision["video_rgb"] = _tensor_metrics(
                    torch.from_numpy(rgb_u8).float(),
                    ref["video_rgb_u8"].float(),
                    fixed_peak=255.0,
                )
        else:
            if lat_cpu is not None:
                precision["video_latent"] = {
                    "nan": int(torch.isnan(lat_cpu).sum().item()),
                    "inf": int(torch.isinf(lat_cpu).sum().item()),
                    "std": float(lat_cpu.std().item()),
                }

        step_ms = timer_state["dit_step_ms"]
        dit_total_s = sum(step_ms) / 1000.0
        stages = {k: round(v, 4) for k, v in timer_state["stages"].items()}
        row = {
            "tag": bench_args.tag,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": {
                "matmul_quant": args.matmul_quant,
                "atten": args.atten,
                "phaa_num": args.phaa_num,
                "h3_vae_backend": args.h3_vae_backend,
                "rope_fused": args.rope_fused,
                "h3_opts": getattr(args, "h3_opts", None),
                "fused_rmsnorm": os.environ.get("X_GEN_FUSED_RMSNORM", "1"),
                "extra": xgen_extra,
            },
            "load_s": round(load_s, 3),
            "warmup_s": round(warm_s, 3),
            "e2e_s": round(e2e_s, 3),
            "dit_total_s": round(dit_total_s, 3),
            "dit_steps": len(step_ms),
            "dit_step_mean_ms": round(statistics.mean(step_ms), 2) if step_ms else None,
            "dit_step_median_ms": round(statistics.median(step_ms), 2) if step_ms else None,
            "dit_step_min_ms": round(min(step_ms), 2) if step_ms else None,
            "dit_step_max_ms": round(max(step_ms), 2) if step_ms else None,
            "stages": stages,
            "peak_alloc_gib": round(float(peak_alloc.item()), 3),
            "peak_reserved_gib": round(float(peak_resv.item()), 3),
            "latent_shape": list(lat_cpu.shape) if lat_cpu is not None else None,
            "rgb_shape": list(rgb_u8.shape) if rgb_u8 is not None else None,
            "precision": precision,
        }
        results_file = out_dir / "results.jsonl"
        with results_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("=== BENCH_RESULT_JSON ===", flush=True)
        print(json.dumps(row, indent=2, ensure_ascii=False), flush=True)
        print("=== END_BENCH_RESULT_JSON ===", flush=True)

    dist.barrier()


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
