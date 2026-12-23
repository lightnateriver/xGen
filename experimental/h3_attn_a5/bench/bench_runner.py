# SPDX-License-Identifier: Apache-2.0
"""Unified Single-Operator Benchmark, Accuracy Gate & Ledger Writer for H3 Attention on Ascend 950 DT.

Usage:
  ASCEND_RT_VISIBLE_DEVICES=0 python3 bench/bench_runner.py --impl cann_bf16 --exp-id EXP-M0-01 --stage M0
  ASCEND_RT_VISIBLE_DEVICES=0 python3 bench/bench_runner.py --impl cann_bf16 --shapes 16384,38000,49152,76000 --acc-s 16384
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time
from typing import Callable

import torch

try:
    import torch_npu  # noqa: F401
    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

from distributions import H3AttnCase, default_h3_cases, generate_qkv
from metrics import AccuracyMetrics, chunked_fp32_attention_ref, compute_metrics

# Ascend 950 DT (Ascend950DT_9582, 32 AIC @ ~1.8 GHz) theoretical BF16 Cube peak
# From cannbot mfu_model.py: 32 * 8192 FLOPs/cycle * 1.8 GHz = 471.86 TFLOP/s
A5_BF16_PEAK_TFLOPS = 471.86

LEDGER_FIELDS = [
    "exp_id", "stage", "impl", "qk_fmt", "softmax_fmt", "pv_fmt",
    "shape", "latency_ms", "p90_ms", "speedup_vs_12p63", "tflops",
    "aic_util_pct", "aiv_util_pct",
    "sqnr_d0_db", "sqnr_d1_db", "sqnr_d2_db", "psnr_d2_db",
    "cos_minh_d2", "bias_d2", "pad_leak_d3", "gate_status", "decision", "note",
]


def cann_bf16_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    used_len_q: int | None = None,
    used_len_kv: int | None = None,
) -> torch.Tensor:
    """CANN 9.3 native BF16 npu_fusion_attention (BNSD, non-causal, exact actual_seq_len masking)."""
    import torch_npu

    B, H, Sq, D = q.shape
    Skv = k.shape[2]
    uq = Sq if used_len_q is None else used_len_q
    ukv = Skv if used_len_kv is None else used_len_kv
    scale = 1.0 / math.sqrt(D)

    # For unaligned/padded sequences, slice strictly to valid prefix [0:uq] / [0:ukv]
    # (zero padding leak by construction, matching xGen/vLLM-Omni mask-free packed padding).
    if uq < Sq or ukv < Skv:
        out_valid = torch_npu.npu_fusion_attention(
            q[:, :, :uq, :].contiguous(),
            k[:, :, :ukv, :].contiguous(),
            v[:, :, :ukv, :].contiguous(),
            head_num=H,
            input_layout="BNSD",
            scale=scale,
            pre_tockens=2147483647,
            next_tockens=2147483647,
        )[0]
        out = torch.zeros_like(q)
        out[:, :, :uq, :] = out_valid
        return out

    return torch_npu.npu_fusion_attention(
        q, k, v,
        head_num=H,
        input_layout="BNSD",
        scale=scale,
        pre_tockens=2147483647,
        next_tockens=2147483647,
    )[0]


def time_op_npu(
    fn: Callable[[], torch.Tensor],
    warmup: int = 5,
    iters: int = 20,
) -> tuple[float, float, float]:
    """Return (median_ms, mean_ms, p90_ms) using NPU hardware events."""
    for _ in range(warmup):
        _ = fn()
    torch.npu.synchronize()

    times: list[float] = []
    for _ in range(iters):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        _ = fn()
        end.record()
        torch.npu.synchronize()
        times.append(start.elapsed_time(end))

    times.sort()
    n = len(times)
    med = times[n // 2]
    mean = sum(times) / n
    p90 = times[min(n - 1, int(n * 0.9))]
    return med, mean, p90


def attn_tflops(B: int, H: int, Sq: int, Skv: int, D: int, ms: float) -> float:
    flops = 4.0 * B * H * Sq * Skv * D
    return flops / (ms * 1e-3) / 1e12


def run_accuracy_suite(
    impl_fn: Callable,
    tier: str,
    acc_s: int = 16384,
    H: int = 7,
    D: int = 128,
    device: str = "npu:0",
    also_compare_bf16: bool = True,
) -> dict[str, tuple[AccuracyMetrics, str, list[str]]]:
    """Run D0, D1, D2, D3, D3_rect accuracy suite against Ref-FP32 (and Ref-BF16)."""
    cases = default_h3_cases(S_main=acc_s, H=H, D=D)
    results: dict[str, tuple[AccuracyMetrics, str, list[str]]] = {}

    for case in cases:
        q, k, v = generate_qkv(case, device=device, dtype=torch.bfloat16)
        ref_fp32 = chunked_fp32_attention_ref(
            q, k, v, used_len_q=case.used_len_q, used_len_kv=case.used_len_kv,
        )
        out = impl_fn(q, k, v, used_len_q=case.used_len_q, used_len_kv=case.used_len_kv)

        pad_leak = 0.0
        if case.poison_tail and (case.used_len_kv < case.S_kv or case.used_len_q < case.S_q):
            q2, k2, v2 = generate_qkv(case, device=device, dtype=torch.bfloat16, tail_poison_val=-3.3e4)
            out2 = impl_fn(q2, k2, v2, used_len_q=case.used_len_q, used_len_kv=case.used_len_kv)
            pad_leak = (
                out[:, :, : case.used_len_q, :].float() - out2[:, :, : case.used_len_q, :].float()
            ).abs().max().item()

        m = compute_metrics(out, ref_fp32, used_len_q=case.used_len_q, pad_leak=pad_leak)
        status, reasons = m.evaluate_gate(tier)
        results[case.dist_id] = (m, status, reasons)

        extra = ""
        if also_compare_bf16 and HAS_NPU:
            ref_bf16 = cann_bf16_sdpa(q, k, v, used_len_q=case.used_len_q, used_len_kv=case.used_len_kv)
            m_bf16 = compute_metrics(out, ref_bf16, used_len_q=case.used_len_q, pad_leak=0.0)
            extra = f" | vsBF16 SQNR={m_bf16.sqnr_db:.2f}dB"

        print(
            f"[{case.dist_id:7s}] {case.name:28s} | SQNR={m.sqnr_db:6.2f}dB (minH={m.sqnr_min_head_db:6.2f}) "
            f"| PSNR={m.psnr_db:6.2f}dB | Cos={m.cos_mean:.6f} (minH={m.cos_min_head:.6f}) "
            f"| Bias={m.bias_ratio:.2e} | P99.9={m.p999_abs_err:.3e} | PadLeak={m.pad_leak:.1e} "
            f"| {status}{extra}"
        )
        if reasons:
            print(f"          Reasons: {'; '.join(reasons)}")

    return results


def append_ledger(csv_path: Path, row: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="cann_bf16", choices=["cann_bf16"])
    ap.add_argument("--exp-id", default="EXP-M0-01")
    ap.add_argument("--stage", default="M0")
    ap.add_argument("--tier", default="T0_BF16")
    ap.add_argument("--shapes", default="16384,38000,49152,76000")
    ap.add_argument("--acc-s", type=int, default=8192, help="Sequence length for FP32 oracle accuracy check")
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--device", default="npu:0")
    ap.add_argument("--ledger", default="logs/PERF_LEDGER.csv")
    ap.add_argument("--skip-acc", action="store_true")
    ap.add_argument("--only-shape", type=int, default=0, help="Run a single timed shape (for msprof)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    if not HAS_NPU:
        print("ERROR: torch_npu not available or no NPU device visible.", file=sys.stderr)
        sys.exit(2)

    torch.npu.set_device(args.device)
    impl_fn = cann_bf16_sdpa

    if args.only_shape > 0:
        S = args.only_shape
        case = default_h3_cases(S_main=S, H=args.H, D=args.D)[1]  # D1 outlier
        q, k, v = generate_qkv(case, device=args.device, dtype=torch.bfloat16)
        med, mean, p90 = time_op_npu(lambda: impl_fn(q, k, v), warmup=args.warmup, iters=args.iters)
        tf = attn_tflops(1, args.H, S, S, args.D, med)
        print(f"[PROFILE] {args.impl} [1,{args.H},{S},{args.D}] median={med:.3f}ms mean={mean:.3f}ms p90={p90:.3f}ms {tf:.1f} TFLOP/s")
        return

    acc_res = {}
    overall_gate = "SKIPPED"
    if not args.skip_acc:
        print(f"\n=== Accuracy Suite ({args.impl}, S={args.acc_s}, H={args.H}, D={args.D}, tier={args.tier}) ===")
        acc_res = run_accuracy_suite(impl_fn, tier=args.tier, acc_s=args.acc_s, H=args.H, D=args.D, device=args.device)
        statuses = [v[1] for v in acc_res.values()]
        overall_gate = "KILL" if "KILL" in statuses else ("WARN" if "WARN" in statuses else "PASS")

    print(f"\n=== Performance Sweep ({args.impl}, H={args.H}, D={args.D}) ===")
    shapes = [int(x) for x in args.shapes.split(",") if x.strip()]
    for S in shapes:
        case = default_h3_cases(S_main=S, H=args.H, D=args.D)[1]
        q, k, v = generate_qkv(case, device=args.device, dtype=torch.bfloat16)
        med, mean, p90 = time_op_npu(lambda: impl_fn(q, k, v), warmup=args.warmup, iters=args.iters)
        tf = attn_tflops(1, args.H, S, S, args.D, med)
        mfu = 100.0 * tf / A5_BF16_PEAK_TFLOPS
        sp = (12.63 / med) if S == 38000 else 0.0
        print(f"[PERF] [1,{args.H},{S:5d},{args.D}] median={med:7.3f}ms | p90={p90:7.3f}ms | {tf:6.1f} TFLOP/s | BF16-MFU={mfu:5.1f}%")

        append_ledger(
            Path(args.ledger),
            {
                "exp_id": args.exp_id,
                "stage": args.stage,
                "impl": args.impl,
                "qk_fmt": "BF16",
                "softmax_fmt": "FP32",
                "pv_fmt": "BF16",
                "shape": f"1x{args.H}x{S}x{args.D}",
                "latency_ms": f"{med:.3f}",
                "p90_ms": f"{p90:.3f}",
                "speedup_vs_12p63": f"{sp:.3f}" if sp > 0 else "",
                "tflops": f"{tf:.2f}",
                "aic_util_pct": "",
                "aiv_util_pct": "",
                "sqnr_d0_db": f"{acc_res['D0'][0].sqnr_db:.2f}" if "D0" in acc_res else "",
                "sqnr_d1_db": f"{acc_res['D1'][0].sqnr_db:.2f}" if "D1" in acc_res else "",
                "sqnr_d2_db": f"{acc_res['D2'][0].sqnr_db:.2f}" if "D2" in acc_res else "",
                "psnr_d2_db": f"{acc_res['D2'][0].psnr_db:.2f}" if "D2" in acc_res else "",
                "cos_minh_d2": f"{acc_res['D2'][0].cos_min_head:.6f}" if "D2" in acc_res else "",
                "bias_d2": f"{acc_res['D2'][0].bias_ratio:.2e}" if "D2" in acc_res else "",
                "pad_leak_d3": f"{acc_res['D3'][0].pad_leak:.1e}" if "D3" in acc_res else "",
                "gate_status": overall_gate,
                "decision": "BASELINE",
                "note": args.note,
            },
        )
        del q, k, v
        torch.npu.empty_cache()


if __name__ == "__main__":
    main()
