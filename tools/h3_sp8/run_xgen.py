"""Keep a single InferenceManager alive across warm and measured requests."""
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
    if case in ("all", "video5"):
        align_reference_video()
    if int(os.environ["RANK"]) == 0:
        prompt = prepare(folder, case, out)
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
            "--rope_fused", "--sp", "8", "--text_encoder_tp", "8", "--phaa_num", "7",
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
                   seconds=cost, wall_seconds=wall,
                   peak_allocated_gib=peak.item())


if __name__ == "__main__":
    try:
        main()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
