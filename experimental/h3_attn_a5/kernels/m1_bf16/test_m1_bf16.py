# SPDX-License-Identifier: Apache-2.0
"""M1 Stage A Single-Op Verification & Head-to-Head Benchmark against CANN BF16."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "build"))

import h3_fa_bf16_ext  # type: ignore
from bench_runner import A5_BF16_PEAK_TFLOPS, attn_tflops, cann_bf16_sdpa, run_accuracy_suite, time_op_npu
from distributions import default_h3_cases, generate_qkv


def make_m1_fn(mode: int, core_num: int):
    def _fn(q, k, v, used_len_q=None, used_len_kv=None):
        Sq, Skv, D = q.shape[2], k.shape[2], q.shape[3]
        uq = Sq if used_len_q is None else used_len_q
        ukv = Skv if used_len_kv is None else used_len_kv
        scale = 1.0 / math.sqrt(D)
        if uq < Sq or ukv < Skv:
            out_valid = h3_fa_bf16_ext.forward(
                q[:, :, :uq, :].contiguous(),
                k[:, :, :ukv, :].contiguous(),
                v[:, :, :ukv, :].contiguous(),
                scale, mode, core_num,
            )
            out = torch.zeros_like(q)
            out[:, :, :uq, :] = out_valid
            return out
        return h3_fa_bf16_ext.forward(q, k, v, scale, mode, core_num)
    return _fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="0,1,2", help="0=s128_hp, 1=s128_pf, 2=s256_hp")
    ap.add_argument("--cores", type=int, default=32)
    ap.add_argument("--acc-s", type=int, default=8192)
    ap.add_argument("--perf-s", default="16384,38000")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--only-mode", type=int, default=-1, help="Single mode @ S=38000 for msprof")
    args = ap.parse_args()

    torch.npu.set_device(0)
    mode_names = {0: "M1_s128_hp", 1: "M1_s128_pf", 2: "M1_s256_hp"}

    if args.only_mode >= 0:
        fn = make_m1_fn(args.only_mode, args.cores)
        case = default_h3_cases(S_main=38000, H=7, D=128)[1]
        q, k, v = generate_qkv(case, device="npu:0", dtype=torch.bfloat16)
        med, mean, p90 = time_op_npu(lambda: fn(q, k, v), warmup=args.warmup, iters=args.iters)
        tf = attn_tflops(1, 7, 38000, 38000, 128, med)
        print(f"[PROFILE] {mode_names[args.only_mode]} (cores={args.cores}) [1,7,38000,128] med={med:.3f}ms p90={p90:.3f}ms {tf:.1f} TFLOP/s")
        return

    modes = [int(x) for x in args.modes.split(",") if x.strip()]
    for m in modes:
        print(f"\n================ {mode_names[m]} (mode={m}, cores={args.cores}) ACCURACY ================")
        fn = make_m1_fn(m, args.cores)
        run_accuracy_suite(fn, tier="T0_BF16", acc_s=args.acc_s, H=7, D=128, device="npu:0")

    print("\n================ BACK-TO-BACK THERMAL-MATCHED PERF vs CANN BF16 ================")
    for S in [int(x) for x in args.perf_s.split(",") if x.strip()]:
        case = default_h3_cases(S_main=S, H=7, D=128)[1]
        q, k, v = generate_qkv(case, device="npu:0", dtype=torch.bfloat16)
        c_med, _, c_p90 = time_op_npu(lambda: cann_bf16_sdpa(q, k, v), warmup=args.warmup, iters=args.iters)
        c_tf = attn_tflops(1, 7, S, S, 128, c_med)
        print(f"  [CANN_BF16 ] S={S:5d} | med={c_med:7.3f}ms | p90={c_p90:7.3f}ms | {c_tf:6.1f} TFLOP/s | MFU={100*c_tf/A5_BF16_PEAK_TFLOPS:5.1f}%")
        for m in modes:
            fn = make_m1_fn(m, args.cores)
            med, _, p90 = time_op_npu(lambda: fn(q, k, v), warmup=args.warmup, iters=args.iters)
            tf = attn_tflops(1, 7, S, S, 128, med)
            print(f"  [{mode_names[m]:10s}] S={S:5d} | med={med:7.3f}ms | p90={p90:7.3f}ms | {tf:6.1f} TFLOP/s | MFU={100*tf/A5_BF16_PEAK_TFLOPS:5.1f}% | vsCANN={c_med/med:.3f}x")
        del q, k, v
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
