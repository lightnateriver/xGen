"""Strict 50/50 SP8 v8 Runner (UB AdaLN v2 + W8A8 QKV/Out + FFN MXFP8 + 100% m43_fused_hif8)."""
from __future__ import annotations
import json, os, sys, time, types
from pathlib import Path
import torch, torch.distributed as dist, torch_npu  # noqa: F401
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
sys.modules.setdefault("ffmpeg", types.ModuleType("ffmpeg"))
from x_diffusers import InferenceManager, init_env, parse_args
import x_diffusers.framework.h3_encoders as _h3_enc
_h3_enc.configure_vision = lambda *a, **kw: None
from h3_a5_braid_ops import BraidConfig, BraidStepState, patch_model_linears, patch_vae_vit_mxfp8
from h3_a5_braid_v8_hooks import install_v8_block_hooks
from h3_rigor_guard import PhysicalHbmMonitor
from w10_argv_helper import DEFAULT_RAIN_CASE, build_h3_argv, run_timed_infer, snap_npu

def main() -> None:
    tag = sys.argv[1]
    opts = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    mode = opts.get("mode", "v8_iso50")  # bf16_warm | v8_iso50
    te_tp = str(opts.get("text_encoder_tp", 8))
    case_dir = Path(opts.get("case_dir", DEFAULT_RAIN_CASE))
    out_dir = Path(os.environ["H3_RUN"])
    ws, rank = int(os.environ.get("WORLD_SIZE", "8")), int(os.environ.get("RANK", "0"))
    cards = tuple(int(c) for c in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(","))
    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/h3_triton_cache")
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{tag}_npu_before.txt").write_text(snap_npu(), encoding="utf-8")
    prompt = json.loads((case_dir / "prompt.json").read_text(encoding="utf-8"))["prompt"].strip()
    refs = sorted(str(p) for p in case_dir.glob("ref*.png"))
    model_root = os.environ.get("H3_MODEL", "/dev/shm/xgen_diffusers_model")
    is_bf16 = (mode == "bf16_warm")
    sched = tuple(opts["step_schedule"]) if opts.get("step_schedule") else None
    scale_alg = int(opts.get("scale_alg", 0))
    int8_tail = tuple(opts.get("keep_int8_tail_blocks", []))
    cfg = BraidConfig.for_preset(
        "bf16_warm" if is_bf16 else "v8_iso50",
        sp_size=ws, model_root=model_root,
        attn_bf16_tail_steps=int(opts.get("tail_steps", 0)),
        bf16_attn_anchor_blocks=tuple(opts.get("bf16_anchors", [])),
        patch_vae_mxfp8=bool(opts.get("patch_vae", not is_bf16)),
        step_schedule=sched, mxfp8_anchor_blocks=tuple(opts.get("mxfp8_anchors", [])),
        fc2_had32=bool(opts.get("fc2_had32", False)),
        keep_int8_tail_blocks=int8_tail,
        force_int8_projs=tuple(opts.get("force_int8_projs", ["to_q", "to_k", "to_v", "to_out", "wo", "out_proj"])),
        mxfp8_scale_alg=scale_alg,
        always_mxfp8_projs=tuple(opts.get("always_mxfp8_projs", ["to_out", "wo", "out_proj", "fc1", "w_fc1", "linear_1", "ff.net.0"])),
    )
    adaln_mode = opts.get("adaln_mode", "triton_ub_v2")
    attn_backend = opts.get("attn_backend", "m43_dense_hif8")
    use_gate_n2 = bool(opts.get("use_fused_gate_norm2", True))
    state = BraidStepState(current_step=0)
    init_env()
    torch.cuda.get_device_capability = lambda *a, **kw: (8, 0)
    torch.npu.get_device_capability = lambda *a, **kw: (8, 0)
    t_start = time.perf_counter()
    mgr, hook_info = InferenceManager(), None
    orig_prepare = mgr._prepare_pipeline
    def _prep(args):
        nonlocal hook_info
        orig_prepare(args)
        if hook_info is None and mgr.pipe is not None:
            th = time.perf_counter()
            dit, vae = getattr(mgr.pipe, "transformer", None), getattr(mgr.pipe, "vae", None)
            di = bi = vi = None
            if (not is_bf16) and dit is not None:
                di = patch_model_linears(dit, cfg, state)
                bi = install_v8_block_hooks(dit, cfg, state, scale_alg, adaln_mode, attn_backend, use_gate_n2)
                if vae is not None and cfg.patch_vae_mxfp8:
                    vi = patch_vae_vit_mxfp8(vae, scale_alg=scale_alg)
            use_vae_par = bool(opts.get("vae_tile_parallel", not is_bf16))
            if use_vae_par and vae is not None and ws > 1:
                from x_diffusers.framework.vae.minimax_h3 import install_vae_parallel
                pm = getattr(dit, "parallel_manager", None)
                if pm is not None:
                    install_vae_parallel(vae, pm, tile_parallel=True)
            hook_info = {"mode": mode, "adaln_mode": adaln_mode, "attn_backend": attn_backend,
                         "use_fused_gate_norm2": use_gate_n2, "vae_tile_parallel": use_vae_par,
                         "dit": di, "hooks": bi, "vae": vi,
                         "patch_s": round(time.perf_counter() - th, 3)}
    mgr._prepare_pipeline = _prep
    mon = PhysicalHbmMonitor(out_dir / f"{tag}_hbm.csv", cards=cards, poll_s=5.0) if rank == 0 else None
    if mon is not None: mon.start()
    try:
        seq = [("warmup-1", 2)] if opts.get("skip_formal") else [("warmup-1", 4), ("warmup-2", 4), ("formal-50step", 50)]
        for label, n_steps in seq:
            mp4 = out_dir / f"{tag}_{label}.mp4"
            argv = build_h3_argv(model_root, prompt, refs, mp4, n_steps, ws, te_tp, is_bf16)
            run_timed_infer(mgr, parse_args, state, argv, mp4, rank, out_dir, tag, mode, label, n_steps, t_start, hook_info)
        prof_steps = int(opts.get("profile_steps", 0))
        if prof_steps > 0:
            pmp4 = out_dir / f"{tag}_prof.mp4"
            pargv = build_h3_argv(model_root, prompt, refs, pmp4, prof_steps, ws, te_tp, is_bf16)
            sys.argv = pargv; pargs = parse_args(); state.set_step(0)
            dist.barrier(); torch.npu.synchronize()
            if rank == 0:
                pdir = out_dir / "profiler"; pdir.mkdir(parents=True, exist_ok=True)
                ecfg = torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    data_simplification=False,
                )
                with torch_npu.profiler.profile(
                    activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(pdir)),
                    record_shapes=True, profile_memory=False, with_stack=False, experimental_config=ecfg,
                ) as prof:
                    mgr.infer(pargs); torch.npu.synchronize(); prof.step()
            else:
                mgr.infer(pargs); torch.npu.synchronize()
            dist.barrier()
    finally:
        if mon is not None:
            (out_dir / f"{tag}_hbm_summary.json").write_text(json.dumps(mon.stop(), indent=2), encoding="utf-8")
        if rank == 0:
            (out_dir / f"{tag}_npu_after.txt").write_text(snap_npu(), encoding="utf-8")
        if dist.is_initialized(): dist.destroy_process_group()

if __name__ == "__main__":
    main()
