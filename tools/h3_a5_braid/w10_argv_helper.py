"""Shared xGen argv builder & strict media/metrics helpers for Wave 10 SP8 runners."""
from __future__ import annotations
import json, os, subprocess, time
from pathlib import Path
import torch, torch.distributed as dist
from h3_rigor_guard import decode_clip_strict, sha256_file

DEFAULT_RAIN_CASE = os.environ.get("H3_CASE_DIR", "")

def snap_npu() -> str:
    return subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)

def build_h3_argv(
    model_root: str, prompt: str, refs: list[str], save_mp4: Path, n_steps: int,
    ws: int, te_tp: str, is_bf16: bool, task_type: str = "ref2va",
    width: int = 1344, height: int = 768, frames: int = 124, seed: int = 42,
) -> list[str]:
    argv = [
        "xgen_w10", "--model", "MiniMax-H3", "--task_type", task_type,
        "--pretrained_model_name_or_path", model_root,
        "--prompt", prompt, "--save_path", str(save_mp4),
        "--width", str(width), "--height", str(height), "--frames", str(frames),
        "--save_fps", "24", "--num_inference_steps", str(n_steps), "--seed", str(seed),
        "--dtype", "bf16", "--matmul_quant", "none" if is_bf16 else "int8",
        "--atten", "none", "--h3-opts", "none" if is_bf16 else "all",
        "--sp", str(ws), "--text_encoder_tp", te_tp,
        "--h3_dit_residency", "resident", "--h3_refiner_ff_chunk_size", "0",
        "--h3_vae_backend", "tiles", "--vae_matmul_quant", "none", "--h3_keep_steps", "100",
        "--h3_noise_mode", "omni",
    ]
    if refs:
        argv += ["--reference_paths", *refs, "--h3_reference_image_resize_mode", "max"]
    if not is_bf16:
        argv.append("--rope_fused")
    return argv

def run_timed_infer(mgr, parse_args, state, argv, mp4: Path, rank: int, out_dir: Path,
                    tag: str, mode: str, label: str, n_steps: int, t_start: float, hook_info, extra=None,
                    expected_w: int = 1344, expected_h: int = 768, expected_frames: int = 124):
    import sys
    sys.argv = argv
    args = parse_args()
    state.set_step(0)
    dist.barrier(); torch.npu.synchronize(); torch.npu.reset_peak_memory_stats()
    t0 = time.perf_counter()
    infer_s = float(mgr.infer(args))
    torch.npu.synchronize()
    wall_s = time.perf_counter() - t0
    pk = torch.tensor(torch.npu.max_memory_allocated() / (2 ** 30), device="npu")
    dist.all_reduce(pk, op=dist.ReduceOp.MAX)
    if rank == 0:
        media = (decode_clip_strict(mp4, expected_w=expected_w, expected_h=expected_h, expected_frames=expected_frames)
                 if (label == "formal-50step" and mp4.is_file()) else None)
        rec = {
            "tag": tag, "mode": mode, "label": label, "steps": n_steps,
            "startup_s": round(time.perf_counter() - t_start - wall_s, 3),
            "infer_s": round(infer_s, 3), "wall_s": round(wall_s, 3),
            "peak_alloc_gib": round(float(pk.item()), 3),
            "mp4_sha256": sha256_file(mp4) if mp4.is_file() else None,
            "media_check": media, "hook_info": hook_info,
        }
        if extra:
            rec.update(extra)
        with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[W10-ISO50] " + json.dumps(rec, ensure_ascii=False), flush=True)
