"""Keep a single InferenceManager alive across warm and measured requests.

Runs on any supported SP group size (1/2/4/8). The rank count comes from
``WORLD_SIZE`` (set by torchrun), and ``--sp`` / ``--text_encoder_tp`` /
``--phaa_num`` are derived from it so one driver serves both the 8-card B3 entry
and the 4-card SP4 entry.
"""
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
from vc_attention import load_ascend_expcast
from x_diffusers import InferenceManager, init_env, parse_args

from cases import DIMENSIONS, FPS, FRAMES, SEED, STEPS, prepare, record, schedule, sources

HEADS = 56  # MiniMax-H3 Base (Ref2VA) attention heads; must split across the SP group


def world_size():
    """Actual rank count, cross-checked against the launcher's hint."""
    actual = os.environ.get("WORLD_SIZE")
    hint = os.environ.get("H3_NPUS") or os.environ.get("N_NPUS")
    if actual:
        value = int(actual)
        if hint and int(hint) != value:
            raise SystemExit(f"WORLD_SIZE={value} disagrees with H3_NPUS={hint}")
        return value
    return int(hint) if hint else 1


def phaa_num(world):
    """PHAA chunk count. Ref2VA uses 7 at SP8; keep it unless overridden, but never
    exceed the local head count (one head per chunk is the floor)."""
    value = int(os.environ.get("H3_PHAA_NUM", "7"))
    local_heads = HEADS // world
    if not 1 <= value <= local_heads:
        raise SystemExit(f"H3_PHAA_NUM={value} is outside 1..{local_heads} for SP{world}")
    return value


def align_reference_video():
    """Replay-only canvas control. The normal xGen runtime keeps its native resize."""
    from diffusers.modular_pipelines.minimax_h3.before_encoder import MiniMaxH3Ref2VASetupStep

    normalize = MiniMaxH3Ref2VASetupStep._normalize_video_condition

    def fixed(frames, fps, num_frames, canvas_multiple, canvas_short_edge, canvas_max_pixels, target_fps):
        out = normalize(frames, fps, num_frames, canvas_multiple, 384, 672 * 384, target_fps)
        if tuple(out.shape) != (60, 384, 672, 3):
            raise ValueError(f"Expected the 60-frame 672 x 384 fixture, got {out.shape}")
        return out

    MiniMaxH3Ref2VASetupStep._normalize_video_condition = staticmethod(fixed)


def main():
    recipe, case, repeats = sys.argv[1:]
    folder, out = Path(os.environ["H3_INPUTS"]), Path(os.environ["H3_RUN"])
    world = world_size()
    phaa = phaa_num(world)
    if case in ("all", "video5"):
        align_reference_video()
    if int(os.environ["RANK"]) == 0:
        prompt = prepare(folder, case, out)
        (out / "run.json").write_text(json.dumps({
            "world_size": world, "sp": world, "text_encoder_tp": world,
            "phaa_num": phaa, "recipe": recipe, "sample": case, "repeats": int(repeats),
            "atten": "vc", "steps": STEPS, "frames": FRAMES[case],
        }, indent=2), encoding="utf-8")
    else:
        prompt = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    manager = None
    for key, name, warm in schedule(case, int(repeats)):
        sys.argv = [
            "xgen_sp8", "--model", "MiniMax-H3", "--task_type", "ref2va",
            "--pretrained_model_name_or_path", os.environ["H3_MODEL"],
            "--transformer_path", os.environ["H3_DIT"], "--adaln_cache_file", os.environ["H3_ADALN"],
            "--prompt", prompt, "--save_path", str(out / f"{name}.mp4"),
            "--width", str(DIMENSIONS[0]), "--height", str(DIMENSIONS[1]), "--frames", str(FRAMES[key]),
            "--save_fps", str(FPS), "--num_inference_steps", str(STEPS), "--seed", str(SEED),
            "--dtype", "bf16", "--matmul_quant", "int8", "--atten", "vc", "--h3-opts", "all",
            "--rope_fused", "--sp", str(world), "--text_encoder_tp", str(world),
            "--phaa_num", str(phaa),
            "--h3_dit_residency", "resident", "--h3_refiner_ff_chunk_size", "0",
            "--h3_vae_backend", "tiles", "--vae_matmul_quant", "none", "--h3_keep_steps", "100",
            "--reference_paths", *map(str, sources(folder, key)), "--h3_reference_image_resize_mode", "max",
        ]
        if os.environ.get("H3_FINAL_ADALN"):
            sys.argv.extend(["--h3_final_adaln", os.environ["H3_FINAL_ADALN"]])
        if os.environ.get("H3_NOISE_MODE"):
            sys.argv.extend(["--h3_noise_mode", os.environ["H3_NOISE_MODE"]])
        if recipe == "peak":
            sys.argv.append("--h3_condition_overlap")
        args = parse_args()
        if manager is None:
            backend = load_ascend_expcast()
            if not callable(backend) or backend.info.get("expcast") is not True:
                raise RuntimeError("Expected native ExpCast")
            if not (hasattr(torch.ops.vc_laser_gain_head_cache, "build_gains")
                    and hasattr(torch.ops.vc_laser_quant_pv_runtime_cores, "la")):
                raise RuntimeError("Check the VcLaser gain and bridge libraries")
            init_env()
            manager = InferenceManager()
        dist.barrier()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        cost = manager.infer(args)
        wall = time.perf_counter() - start
        peak = torch.tensor(torch.npu.max_memory_allocated() / 2**30, device="npu")
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            record(out, name, case=key, warmup=warm, recipe=recipe, frames=FRAMES[key],
                   final_adaln=args.h3_final_adaln, noise_mode=args.h3_noise_mode,
                   world_size=world, phaa_num=phaa,
                   seconds=cost, wall_seconds=wall,
                   peak_allocated_gib=peak.item())


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
