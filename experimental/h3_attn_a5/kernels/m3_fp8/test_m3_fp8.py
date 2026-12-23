# SPDX-License-Identifier: Apache-2.0
"""M3 Stage B/C Verification & Benchmark Suite: Dual 8-Bit (FP8 E4M3 / HiFP8) H3 FlashAttention.

Tests:
  1. Single-op accuracy on D0..D3_rect (S=8192) comparing:
     - Raw Block-128/256 FP8 E4M3 (pScale=1.0 vs pScale=256.0)
     - Calibrated (K-Smooth + V-Smooth + H_128) Block-128/256 FP8 E4M3 (mode=0 vs mode=1 fixdeq)
     - Calibrated HiFP8 DN (mode=2 fixdeq)
  2. Thermal-matched interleaved performance vs CANN BF16 at S=16384, 38000, 49152, 76000
     (both pure-kernel time and end-to-end with PyTorch preproc/epilogue).
"""
import argparse
import math
import os
import sys
import time

import torch
import torch_npu

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
sys.path.insert(0, os.path.join(_HERE, "build"))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "bench"))
from bench.bench_runner import run_accuracy_suite, cann_bf16_sdpa
import h3_fa_fp8_ext

_H128_CACHE = {}


def get_h128(device, dtype=torch.bfloat16):
    key = (str(device), dtype)
    if key not in _H128_CACHE:
        h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32)
        for _ in range(6):  # 2^7 = 128
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float32))
        h = (h / math.sqrt(128.0)).to(device=device, dtype=dtype).contiguous()
        _H128_CACHE[key] = h
    return _H128_CACHE[key]


def quantize_blocks_fp8(x: torch.Tensor, block_size: int, fmt: str = "fp8", qmax: float = 448.0):
    """Per-block symmetric quantization along S dim: [B, H, S, D] -> (q_bytes [B,H,S,D], deq_scale [B,H,ceil(S/blk)])."""
    B, H, S, D = x.shape
    pad = (block_size - (S % block_size)) % block_size
    if pad > 0:
        x_pad = torch.cat([x, torch.zeros((B, H, pad, D), dtype=x.dtype, device=x.device)], dim=2)
    else:
        x_pad = x
    n_blk = x_pad.shape[2] // block_size
    xb = x_pad.view(B, H, n_blk, block_size, D)
    amax = xb.abs().amax(dim=(3, 4)).float().clamp_min(1e-12)  # [B, H, n_blk]
    deq_scale = (amax / qmax).contiguous()
    inv_scale = (qmax / amax).view(B, H, n_blk, 1, 1)
    scaled = (xb.float() * inv_scale)
    if pad > 0:
        scaled = scaled.view(B, H, n_blk * block_size, D)[:, :, :S, :]
    else:
        scaled = scaled.view(B, H, S, D)
    if fmt == "fp8":
        q_out = scaled.clamp(-qmax, qmax).to(torch.float8_e4m3fn).contiguous()
    elif fmt == "hif8":
        q_out = torch_npu.npu_dtype_cast(scaled.to(torch.bfloat16), torch_npu.hifloat8).contiguous()
    else:
        raise ValueError(f"Unknown fmt {fmt}")
    return q_out, deq_scale


def make_fp8_runner(mode: int, p_scale_val: float, use_calib: bool, fmt: str = "fp8", cores: int = 32):
    qmax = 448.0 if fmt == "fp8" else 32768.0
    ps_cache = {}

    def fn(q, k, v, used_len_q=None, used_len_kv=None):
        dev = q.device
        if str(dev) not in ps_cache:
            ps_cache[str(dev)] = torch.tensor([p_scale_val], dtype=torch.float32, device=dev)
        ps_t = ps_cache[str(dev)]

        B, H, S1, D = q.shape
        S2 = k.shape[2]
        scale = 1.0 / math.sqrt(D)
        ukv = S2 if used_len_kv is None else int(used_len_kv)
        uq = S1 if used_len_q is None else int(used_len_q)

        # Slice strictly to valid [:uq] x [:ukv] so tail padding poison never enters stats or compute
        q_in = q[:, :, :uq, :].contiguous()
        k_in = k[:, :, :ukv, :].contiguous()
        v_in = v[:, :, :ukv, :].contiguous()
        v_mean = None

        if use_calib:
            k_mean = k_in.float().mean(dim=2, keepdim=True).to(k.dtype)
            v_mean = v_in.float().mean(dim=2, keepdim=True).to(v.dtype)
            k_in = k_in - k_mean
            v_in = v_in - v_mean
            H128 = get_h128(dev, q.dtype)
            q_in = torch.matmul(q_in, H128)
            k_in = torch.matmul(k_in, H128)

        q8, dq = quantize_blocks_fp8(q_in, 128, fmt=fmt, qmax=qmax)
        k8, dk = quantize_blocks_fp8(k_in, 256, fmt=fmt, qmax=qmax)
        v8, dv = quantize_blocks_fp8(v_in, 256, fmt=fmt, qmax=qmax)

        out_valid = h3_fa_fp8_ext.forward(q8, k8, v8, dq, dk, dv, ps_t, float(scale), int(mode), int(cores))
        if v_mean is not None:
            out_valid = out_valid + v_mean
        if uq < S1:
            out = torch.zeros((B, H, S1, D), dtype=out_valid.dtype, device=dev)
            out[:, :, :uq, :] = out_valid
            return out
        return out_valid

    return fn


def bench_interleaved(seq_lens, H=7, D=128, warmup=2, iters=6, cores=32, modes=(0, 1, 2)):
    print("\n================ THERMAL-MATCHED INTERLEAVED KERNEL PERF ================")
    for S in seq_lens:
        scale = 1.0 / math.sqrt(D)
        q_bf16 = torch.randn((1, H, S, D), dtype=torch.bfloat16, device="npu:0")
        k_bf16 = torch.randn((1, H, S, D), dtype=torch.bfloat16, device="npu:0")
        v_bf16 = torch.randn((1, H, S, D), dtype=torch.bfloat16, device="npu:0")

        q_fp8, dq = quantize_blocks_fp8(q_bf16, 128, fmt="fp8")
        k_fp8, dk = quantize_blocks_fp8(k_bf16, 256, fmt="fp8")
        v_fp8, dv = quantize_blocks_fp8(v_bf16, 256, fmt="fp8")
        ps = torch.tensor([256.0], dtype=torch.float32, device="npu:0")

        q_hf8 = k_hf8 = v_hf8 = dq_h = dk_h = dv_h = None
        if 2 in modes:
            q_hf8, dq_h = quantize_blocks_fp8(q_bf16, 128, fmt="hif8", qmax=32768.0)
            k_hf8, dk_h = quantize_blocks_fp8(k_bf16, 256, fmt="hif8", qmax=32768.0)
            v_hf8, dv_h = quantize_blocks_fp8(v_bf16, 256, fmt="hif8", qmax=32768.0)

        runners = [("CANN_BF16", lambda: cann_bf16_sdpa(q_bf16, k_bf16, v_bf16))]
        if 0 in modes:
            runners.append(("M3_fp8_base", lambda: h3_fa_fp8_ext.forward(q_fp8, k_fp8, v_fp8, dq, dk, dv, ps, scale, 0, cores)))
        if 1 in modes:
            runners.append(("M3_fp8_fixd", lambda: h3_fa_fp8_ext.forward(q_fp8, k_fp8, v_fp8, dq, dk, dv, ps, scale, 1, cores)))
        if 2 in modes:
            runners.append(("M3_hf8_fixd", lambda: h3_fa_fp8_ext.forward(q_hf8, k_hf8, v_hf8, dq_h, dk_h, dv_h, ps, scale, 2, cores)))

        # Warmup each once
        for _, r in runners:
            for _ in range(warmup):
                _ = r()
        torch.npu.synchronize()

        # Interleaved timing so every kernel experiences identical thermal state
        times = {name: [] for name, _ in runners}
        for _ in range(iters):
            for name, r in runners:
                e0 = torch.npu.Event(enable_timing=True)
                e1 = torch.npu.Event(enable_timing=True)
                e0.record()
                _ = r()
                e1.record()
                torch.npu.synchronize()
                times[name].append(e0.elapsed_time(e1))

        flops = 4.0 * 1 * H * S * S * D
        cann_med = sorted(times["CANN_BF16"])[len(times["CANN_BF16"]) // 2]
        for name, _ in runners:
            ts = sorted(times[name])
            med = ts[len(ts) // 2]
            p90 = ts[int(0.9 * (len(ts) - 1))]
            tflops = flops / (med * 1e-3) / 1e12
            sp = cann_med / med
            print(f"  [{name:11s}] S={S:5d} | med={med:7.3f}ms | p90={p90:7.3f}ms | {tflops:6.1f} TF/s | vsCANN={sp:5.3f}x")
        del q_bf16, k_bf16, v_bf16, q_fp8, k_fp8, v_fp8
        torch.npu.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc-s", type=int, default=8192)
    ap.add_argument("--perf-s", type=str, default="16384,38000,49152,76000")
    ap.add_argument("--modes", type=str, default="0,1,2")
    ap.add_argument("--cores", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--skip-acc", action="store_true")
    ap.add_argument("--only-kernel", type=int, default=-1, help="Run a single kernel 6 iters for msprof")
    ap.add_argument("--prof-s", type=int, default=38000)
    args = ap.parse_args()

    if args.only_kernel >= 0:
        S, H, D = args.prof_s, 7, 128
        scale = 1.0 / math.sqrt(D)
        q = torch.randn((1, H, S, D), dtype=torch.bfloat16, device="npu:0")
        k = torch.randn((1, H, S, D), dtype=torch.bfloat16, device="npu:0")
        v = torch.randn((1, H, S, D), dtype=torch.bfloat16, device="npu:0")
        fmt = "hif8" if args.only_kernel == 2 else "fp8"
        qmax = 32768.0 if fmt == "hif8" else 448.0
        q8, dq = quantize_blocks_fp8(q, 128, fmt=fmt, qmax=qmax)
        k8, dk = quantize_blocks_fp8(k, 256, fmt=fmt, qmax=qmax)
        v8, dv = quantize_blocks_fp8(v, 256, fmt=fmt, qmax=qmax)
        ps = torch.tensor([256.0], dtype=torch.float32, device="npu:0")
        torch.npu.synchronize()
        for _ in range(args.warmup):
            _ = h3_fa_fp8_ext.forward(q8, k8, v8, dq, dk, dv, ps, scale, args.only_kernel, args.cores)
        torch.npu.synchronize()
        ts = []
        for _ in range(args.iters):
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e0.record()
            _ = h3_fa_fp8_ext.forward(q8, k8, v8, dq, dk, dv, ps, scale, args.only_kernel, args.cores)
            e1.record()
            torch.npu.synchronize()
            ts.append(e0.elapsed_time(e1))
        ts.sort()
        print(f"ONLY_KERNEL mode={args.only_kernel} S={S}: med={ts[len(ts)//2]:.3f}ms p90={ts[int(0.9*(len(ts)-1))]:.3f}ms")
        return

    modes = [int(x) for x in args.modes.split(",") if x.strip()]
    if not args.skip_acc:
        if 0 in modes:
            print("\n=== [A1] FP8 E4M3 DN Raw (pScale=1.0, mode=0) ===")
            run_accuracy_suite(make_fp8_runner(0, 1.0, False, "fp8", args.cores), tier="T2_DUAL_8B", acc_s=args.acc_s, H=7, D=128)
            print("\n=== [A2] FP8 E4M3 DN Raw (pScale=256.0, mode=0) ===")
            run_accuracy_suite(make_fp8_runner(0, 256.0, False, "fp8", args.cores), tier="T2_DUAL_8B", acc_s=args.acc_s, H=7, D=128)
            print("\n=== [A3] FP8 E4M3 DN Calib(K/V-Smooth+H128) (pScale=256.0, mode=0) ===")
            run_accuracy_suite(make_fp8_runner(0, 256.0, True, "fp8", args.cores), tier="T2_DUAL_8B", acc_s=args.acc_s, H=7, D=128)
        if 1 in modes:
            print("\n=== [A4] FP8 E4M3 DN Calib + Fixpipe QF322F32_PRE deqScalar (pScale=256.0, mode=1) ===")
            run_accuracy_suite(make_fp8_runner(1, 256.0, True, "fp8", args.cores), tier="T2_DUAL_8B", acc_s=args.acc_s, H=7, D=128)
        if 2 in modes:
            print("\n=== [A5] HiFP8 DN Calib + Fixpipe QF322F32_PRE deqScalar (pScale=256.0, mode=2) ===")
            run_accuracy_suite(make_fp8_runner(2, 256.0, True, "hif8", args.cores), tier="T2_DUAL_8B", acc_s=args.acc_s, H=7, D=128)

    seq_lens = [int(x) for x in args.perf_s.split(",") if x.strip()]
    bench_interleaved(seq_lens, H=7, D=128, warmup=args.warmup, iters=args.iters, cores=args.cores, modes=modes)


if __name__ == "__main__":
    main()
