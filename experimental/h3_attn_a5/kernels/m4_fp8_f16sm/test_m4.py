#!/usr/bin/env python3
"""
M4 (Stage D) Single-Op Accuracy + Thermal-Matched Interleaved Benchmark + msprof Helper.
Tests:
  - mode 0: hif8_dn_f16sm (HiFP8 qmax=16, pScale=16, QF322F16_PRE + 100% 128-wide FP16 DN Softmax + BMM2 DB)
  - mode 1: fp8_dn_f16sm  (FP8 E4M3 qmax=448, pScale=256, QF322F16_PRE + 128-wide FP16 Max + ExpSub<f32,f16> + BMM2 DB)
  - mode 2: fp8_dn_base   (M3 stock FP8 DN FP32 Softmax reference)
  - CANN BF16 baseline    (cann_bf16_sdpa)
"""
import argparse
import math
import os
from pathlib import Path
import sys
import torch
import torch_npu

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path.insert(0, str(_HERE / "build"))
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "bench"))

import h3_fa_m4_ext
from bench.bench_runner import run_accuracy_suite, cann_bf16_sdpa
from bench.metrics import compute_metrics


def make_hadamard_128(device):
    H = torch.tensor([[1.0]], dtype=torch.float32)
    for _ in range(7):
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = H / math.sqrt(128.0)
    return H.to(device=device, dtype=torch.bfloat16)


_H128_CACHE = {}


def get_h128(device):
    if device not in _H128_CACHE:
        _H128_CACHE[device] = make_hadamard_128(device)
    return _H128_CACHE[device]


def quantize_block_8bit(x_bf16, block_size, qmax, use_hif8=False):
    B, H, S, D = x_bf16.shape
    nb = (S + block_size - 1) // block_size
    pad = nb * block_size - S
    if pad > 0:
        x_pad = torch.cat([x_bf16, torch.zeros((B, H, pad, D), dtype=x_bf16.dtype, device=x_bf16.device)], dim=2)
    else:
        x_pad = x_bf16
    x_blk = x_pad.view(B, H, nb, block_size, D)
    amax = x_blk.abs().amax(dim=(3, 4), keepdim=True).to(torch.float32).clamp(min=1e-12)
    deq_scale = (amax / qmax).view(B, H, nb, 1).contiguous()
    inv_scale = (qmax / amax).to(torch.float32)
    x_scaled = (x_blk.to(torch.float32) * inv_scale).view(B, H, nb * block_size, D)[:, :, :S, :].contiguous()
    if use_hif8:
        x_q = torch_npu.npu_dtype_cast(x_scaled, torch_npu.hifloat8).contiguous()
    else:
        x_q = x_scaled.to(torch.float8_e4m3fn).contiguous()
    return x_q, deq_scale


def preprocess_qkv_calib(q, k, v, qmax, use_hif8=False, use_calib=True, v_block=256):
    if use_calib:
        k_mean = k.to(torch.float32).mean(dim=2, keepdim=True).to(k.dtype)
        v_mean = v.to(torch.float32).mean(dim=2, keepdim=True).to(v.dtype)
        k_s = k - k_mean
        v_s = v - v_mean
        H128 = get_h128(q.device)
        q_rot = torch.matmul(q, H128)
        k_rot = torch.matmul(k_s, H128)
    else:
        v_mean = None
        q_rot, k_rot, v_s = q, k, v

    q_q, dq = quantize_block_8bit(q_rot, 128, qmax, use_hif8=use_hif8)
    k_q, dk = quantize_block_8bit(k_rot, 256, qmax, use_hif8=use_hif8)
    v_q, dv = quantize_block_8bit(v_s, v_block, qmax, use_hif8=use_hif8)
    return q_q, k_q, v_q, dq, dk, dv, v_mean


def make_impl(mode, qmax, p_scale, use_hif8, use_calib=True):
    v_block = 512 if mode == 3 else 256
    def impl_fn(q, k, v, used_len_q=None, used_len_kv=None):
        B, H, Sq, D = q.shape
        Skv = k.shape[2]
        uq = Sq if used_len_q is None else used_len_q
        ukv = Skv if used_len_kv is None else used_len_kv
        scale = 1.0 / math.sqrt(D)
        q_in = q[:, :, :uq, :].contiguous() if uq < Sq else q
        k_in = k[:, :, :ukv, :].contiguous() if ukv < Skv else k
        v_in = v[:, :, :ukv, :].contiguous() if ukv < Skv else v
        q_q, k_q, v_q, dq, dk, dv, v_mean = preprocess_qkv_calib(
            q_in, k_in, v_in, qmax=qmax, use_hif8=use_hif8, use_calib=use_calib, v_block=v_block
        )
        out_valid = h3_fa_m4_ext.forward(q_q, k_q, v_q, dq, dk, dv, float(p_scale), scale, mode, 32)
        if v_mean is not None:
            out_valid = out_valid + v_mean
        if uq < Sq:
            out = torch.zeros_like(q)
            out[:, :, :uq, :] = out_valid
            return out
        return out_valid
    return impl_fn


def print_suite(res):
    for dist_id, (m, status, reasons) in res.items():
        print(
            f"  {dist_id:15s}: SQNR={m.sqnr_db:6.2f} dB (minH={m.sqnr_min_head_db:6.2f}) "
            f"PSNR={m.psnr_db:6.2f} dB Cos={m.cos_mean:.6f} (minH={m.cos_min_head:.6f}) "
            f"Bias={m.bias_ratio:.2e} MaxErr={m.max_abs_err:.3e} PadLeak={m.pad_leak:.1e} -> {status}"
        )


def bench_interleaved(shapes, warmup=6, iters=15):
    print("\n================ M4 Thermal-Matched Interleaved Benchmark ================")
    for S in shapes:
        B, H, D = 1, 7, 128
        scale = 1.0 / math.sqrt(D)
        torch.manual_seed(42)
        q = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
        k = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
        v = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")

        q_h, k_h, v_h, dqh, dkh, dvh, _ = preprocess_qkv_calib(q, k, v, qmax=16.0, use_hif8=True, use_calib=False)
        q_h5, k_h5, v_h5, dqh5, dkh5, dvh5, _ = preprocess_qkv_calib(q, k, v, qmax=16.0, use_hif8=True, use_calib=False, v_block=512)
        q_f, k_f, v_f, dqf, dkf, dvf, _ = preprocess_qkv_calib(q, k, v, qmax=448.0, use_hif8=False, use_calib=False)
        torch_npu.npu.synchronize()

        fns = {
            "CANN_BF16": lambda: cann_bf16_sdpa(q, k, v),
            "M3_fp8_base": lambda: h3_fa_m4_ext.forward(q_f, k_f, v_f, dqf, dkf, dvf, 256.0, scale, 2, 32),
            "M4_fp8_f16sm": lambda: h3_fa_m4_ext.forward(q_f, k_f, v_f, dqf, dkf, dvf, 256.0, scale, 1, 32),
            "M4_hif8_f16sm": lambda: h3_fa_m4_ext.forward(q_h, k_h, v_h, dqh, dkh, dvh, 16.0, scale, 0, 32),
            "M4_hif8_nz512": lambda: h3_fa_m4_ext.forward(q_h5, k_h5, v_h5, dqh5, dkh5, dvh5, 16.0, scale, 3, 32),
        }

        for _ in range(warmup):
            for fn in fns.values():
                fn()
        torch_npu.npu.synchronize()

        times = {name: [] for name in fns}
        for _ in range(iters):
            for name, fn in fns.items():
                s_ev = torch_npu.npu.Event(enable_timing=True)
                e_ev = torch_npu.npu.Event(enable_timing=True)
                s_ev.record()
                fn()
                e_ev.record()
                torch_npu.npu.synchronize()
                times[name].append(s_ev.elapsed_time(e_ev))

        flops = 4.0 * B * H * S * S * D
        base_med = sorted(times["CANN_BF16"])[len(times["CANN_BF16"]) // 2]
        print(f"\n--- Shape [1, 7, {S}, 128] (4*B*H*S^2*D = {flops/1e12:.3f} TFLOPs) ---")
        for name in fns:
            arr = sorted(times[name])
            med = arr[len(arr) // 2]
            mn = arr[0]
            tflops = flops / (med * 1e-3) / 1e12
            sp = base_med / med
            print(f"  {name:15s}: median={med:7.3f} ms  min={mn:7.3f} ms  {tflops:6.1f} TF/s  speedup={sp:.3f}x")


def run_profile_single(mode, S, warmup=2, iters=4):
    B, H, D = 1, 7, 128
    scale = 1.0 / math.sqrt(D)
    torch.manual_seed(42)
    q = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
    k = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
    v = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
    use_hif8 = (mode == 0 or mode == 3)
    qmax = 16.0 if use_hif8 else 448.0
    p_scale = 16.0 if use_hif8 else 256.0
    v_block = 512 if mode == 3 else 256
    q_q, k_q, v_q, dq, dk, dv, _ = preprocess_qkv_calib(q, k, v, qmax=qmax, use_hif8=use_hif8, use_calib=False, v_block=v_block)
    torch_npu.npu.synchronize()
    for _ in range(warmup):
        h3_fa_m4_ext.forward(q_q, k_q, v_q, dq, dk, dv, p_scale, scale, mode, 32)
    torch_npu.npu.synchronize()
    ts = []
    for _ in range(iters):
        s_ev = torch_npu.npu.Event(enable_timing=True)
        e_ev = torch_npu.npu.Event(enable_timing=True)
        s_ev.record()
        h3_fa_m4_ext.forward(q_q, k_q, v_q, dq, dk, dv, p_scale, scale, mode, 32)
        e_ev.record()
        torch_npu.npu.synchronize()
        ts.append(s_ev.elapsed_time(e_ev))
    print(f"[PROFILE mode={mode} S={S}] times={[round(x,3) for x in ts]} ms, min={min(ts):.3f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acc", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--profile-mode", type=int, default=-1)
    parser.add_argument("--S", type=int, default=38000)
    parser.add_argument("--acc-S", type=int, default=8192)
    parser.add_argument("--modes", type=str, default="0,1,3", help="Comma-separated modes for --acc: 0=hif8_f16sm,1=fp8_f16sm,2=fp8_base,3=hif8_nz512")
    args = parser.parse_args()

    if args.profile_mode >= 0:
        run_profile_single(args.profile_mode, args.S)
        return

    if args.acc:
        print("=== Quick Sanity Check (S=512, D0) ===")
        torch.manual_seed(0)
        q = torch.randn((1, 7, 512, 128), dtype=torch.bfloat16, device="npu")
        k = torch.randn((1, 7, 512, 128), dtype=torch.bfloat16, device="npu")
        v = torch.randn((1, 7, 512, 128), dtype=torch.bfloat16, device="npu")
        ref = cann_bf16_sdpa(q, k, v)
        for name, mode, qmax, ps, is_h in [
            ("M4_hif8_f16sm", 0, 16.0, 16.0, True),
            ("M4_fp8_f16sm",  1, 448.0, 256.0, False),
            ("M3_fp8_base",   2, 448.0, 256.0, False),
            ("M4_hif8_nz512", 3, 16.0, 16.0, True),
        ]:
            out = make_impl(mode, qmax, ps, is_h, use_calib=True)(q, k, v)
            m = compute_metrics(out, ref)
            print(f"  {name:15s}: SQNR={m.sqnr_db:.2f} dB  PSNR={m.psnr_db:.2f} dB  Cos={m.cos_mean:.6f}  MaxErr={m.max_abs_err:.4e}")

        print(f"\n=== Full D0-D3_rect Accuracy Audit (S={args.acc_S}) ===")
        mode_specs = {
            0: ("M4_hif8_f16sm (qmax=16, pS=16, Calib, 128w FP16 DN SM)", 0, 16.0, 16.0, True),
            1: ("M4_fp8_f16sm  (qmax=448, pS=256, Calib, FP16 Max + ExpSub)", 1, 448.0, 256.0, False),
            2: ("M3_fp8_base   (qmax=448, pS=256, Calib, FP32 DN SM ref)", 2, 448.0, 256.0, False),
            3: ("M4_hif8_nz512 (qmax=16, pS=16, Calib, BN=512 NZ)", 3, 16.0, 16.0, True),
        }
        sel_modes = [int(x) for x in args.modes.split(",") if x.strip()]
        for m_id in sel_modes:
            label, mode, qmax, ps, is_h = mode_specs[m_id]
            print(f"\n--- {label} ---")
            res = run_accuracy_suite(make_impl(mode, qmax, ps, is_h, use_calib=True), tier="T2_DUAL_8B", acc_s=args.acc_S, also_compare_bf16=False)
            print_suite(res)

    if args.bench:
        bench_interleaved([16384, 38000, 49152, 76000])


if __name__ == "__main__":
    main()
