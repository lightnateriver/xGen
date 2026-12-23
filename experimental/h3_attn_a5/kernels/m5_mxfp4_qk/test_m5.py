#!/usr/bin/env python3
"""
M5 (Stage E): MXFP4_E2M1 (UOS + K-Smooth + H128) QK x HiFP8 (qmax=16, pS=16, BN=512 NZ) PV
Accuracy audit + thermal-matched interleaved benchmark vs CANN BF16 & M4.2 (hif8_nz512) + msprof helper.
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
_M5_BUILD_DIR = os.environ.get("H3_M5_BUILD_DIR", str(_HERE / "build"))
_M5_V_PERM32 = os.environ.get("H3_M5_V_PERM32", "1") == "1"
sys.path.insert(0, _M5_BUILD_DIR)
sys.path.insert(0, str(_ROOT / "kernels" / "m4_fp8_f16sm" / "build"))
sys.path.insert(0, str(_ROOT / "kernels" / "m4_fp8_f16sm"))
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "bench"))

import h3_fa_m5_ext
import h3_fa_m4_ext
from bench.bench_runner import run_accuracy_suite, cann_bf16_sdpa
from bench.metrics import compute_metrics
from test_m4 import get_h128, quantize_block_8bit, preprocess_qkv_calib


def preprocess_qkv_m5(q, k, v, use_calib=True, use_uos=True, qmax_v=16.0, use_prefix=False):
    if use_calib:
        k_mean = k.to(torch.float32).mean(dim=2, keepdim=True).to(k.dtype)
        v_mean = v.to(torch.float32).mean(dim=2, keepdim=True).to(v.dtype)
        k_s = k - k_mean
        v_s = v - v_mean
        H128 = get_h128(q.device)
        q_rot = torch.matmul(q, H128).contiguous()
        k_rot = torch.matmul(k_s, H128).contiguous()
    else:
        v_mean = None
        q_rot, k_rot, v_s = q.contiguous(), k.contiguous(), v.contiguous()

    if use_uos:
        q_fp4, q_s = torch_npu.npu_dynamic_mx_quant(
            q_rot, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=2, dst_type_max=7.25)
        k_fp4, k_s_e8m0 = torch_npu.npu_dynamic_mx_quant(
            k_rot, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=2, dst_type_max=7.25)
    else:
        q_fp4, q_s = torch_npu.npu_dynamic_mx_quant(
            q_rot, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=0)
        k_fp4, k_s_e8m0 = torch_npu.npu_dynamic_mx_quant(
            k_rot, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
            block_size=32, scale_alg=0)

    if _M5_V_PERM32:
        # Match Cast<hif8, half, ZERO|ONE> direct output order [0,16, 1,17, ..., 15,31] on all full 32-row chunks!
        S2 = v_s.shape[2]
        n_full32 = S2 // 32
        if n_full32 > 0:
            perm32 = torch.empty(32, dtype=torch.long, device=v_s.device)
            perm32[0::2] = torch.arange(0, 16, device=v_s.device)
            perm32[1::2] = torch.arange(16, 32, device=v_s.device)
            B_, H_, _, D_ = v_s.shape
            v_main = v_s[:, :, :n_full32 * 32, :].view(B_, H_, n_full32, 32, D_)[:, :, :, perm32, :].reshape(B_, H_, n_full32 * 32, D_)
            if n_full32 * 32 < S2:
                v_s = torch.cat([v_main, v_s[:, :, n_full32 * 32:, :]], dim=2).contiguous()
            else:
                v_s = v_main.contiguous()

    v_q, dv = quantize_block_8bit(v_s, 512, qmax_v, use_hif8=True)
    if not use_prefix:
        return q_fp4.contiguous(), q_s.contiguous(), k_fp4.contiguous(), k_s_e8m0.contiguous(), v_q, dv, v_mean

    pf_s2 = min(512, k_rot.shape[2])
    q_pref, dq_pref = quantize_block_8bit(q_rot, 128, qmax_v, use_hif8=True)
    k_pref, dk_pref = quantize_block_8bit(k_rot[:, :, :pf_s2, :].contiguous(), 256, qmax_v, use_hif8=True)
    return (q_fp4.contiguous(), q_s.contiguous(), k_fp4.contiguous(), k_s_e8m0.contiguous(),
            v_q, dv, q_pref, k_pref, dq_pref, dk_pref, v_mean)


def make_m5_impl(use_calib=True, use_uos=True, use_prefix=False):
    def impl_fn(q, k, v, used_len_q=None, used_len_kv=None):
        B, H, Sq, D = q.shape
        Skv = k.shape[2]
        uq = Sq if used_len_q is None else used_len_q
        ukv = Skv if used_len_kv is None else used_len_kv
        scale = 1.0 / math.sqrt(D)
        q_in = q[:, :, :uq, :].contiguous() if uq < Sq else q
        k_in = k[:, :, :ukv, :].contiguous() if ukv < Skv else k
        v_in = v[:, :, :ukv, :].contiguous() if ukv < Skv else v
        if use_prefix:
            q_fp4, q_s, k_fp4, k_s, v_q, dv, qp, kp, dqp, dkp, v_mean = preprocess_qkv_m5(
                q_in, k_in, v_in, use_calib=use_calib, use_uos=use_uos, use_prefix=True)
            out_valid = h3_fa_m5_ext.forward_prefix(
                q_fp4, q_s, k_fp4, k_s, v_q, dv, qp, kp, dqp, dkp, 16.0, scale, 32)
        else:
            q_fp4, q_s, k_fp4, k_s, v_q, dv, v_mean = preprocess_qkv_m5(
                q_in, k_in, v_in, use_calib=use_calib, use_uos=use_uos, use_prefix=False)
            out_valid = h3_fa_m5_ext.forward(q_fp4, q_s, k_fp4, k_s, v_q, dv, 16.0, scale, 32)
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
    print("\n================ M5 Thermal-Matched Interleaved Benchmark ================")
    for S in shapes:
        B, H, D = 1, 7, 128
        scale = 1.0 / math.sqrt(D)
        torch.manual_seed(42)
        q = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
        k = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
        v = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")

        q_h5, k_h5, v_h5, dqh5, dkh5, dvh5, _ = preprocess_qkv_calib(
            q, k, v, qmax=16.0, use_hif8=True, use_calib=False, v_block=512)
        q_fp4, q_s, k_fp4, k_s, v_m5, dv_m5, qp, kp, dqp, dkp, _ = preprocess_qkv_m5(
            q, k, v, use_calib=False, use_uos=True, use_prefix=True)
        torch_npu.npu.synchronize()

        fns = {
            "CANN_BF16":       lambda: cann_bf16_sdpa(q, k, v),
            "M4.2_hif8_nz512": lambda: h3_fa_m4_ext.forward(q_h5, k_h5, v_h5, dqh5, dkh5, dvh5, 16.0, scale, 3, 32),
            "M5_mxfp4_qk":     lambda: h3_fa_m5_ext.forward(q_fp4, q_s, k_fp4, k_s, v_m5, dv_m5, 16.0, scale, 32),
            "M5.2_prefix_h8":  lambda: h3_fa_m5_ext.forward_prefix(q_fp4, q_s, k_fp4, k_s, v_m5, dv_m5, qp, kp, dqp, dkp, 16.0, scale, 32),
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
        m4_med = sorted(times["M4.2_hif8_nz512"])[len(times["M4.2_hif8_nz512"]) // 2]
        print(f"\n--- Shape [1, 7, {S}, 128] (4*B*H*S^2*D = {flops/1e12:.3f} TFLOPs) ---")
        for name in fns:
            arr = sorted(times[name])
            med = arr[len(arr) // 2]
            mn = arr[0]
            tflops = flops / (med * 1e-3) / 1e12
            sp = base_med / med
            vs_m4 = m4_med / med
            print(f"  {name:16s}: median={med:7.3f} ms  min={mn:7.3f} ms  {tflops:6.1f} TF/s  vs_BF16={sp:.3f}x  vs_M4.2={vs_m4:.3f}x")


def run_profile_single(S, warmup=2, iters=4, use_prefix=False, dist="D0"):
    B, H, D = 1, 7, 128
    scale = 1.0 / math.sqrt(D)
    if dist == "D2":
        from bench.distributions import default_h3_cases, generate_qkv
        case = [c for c in default_h3_cases(S_main=S, H=H, D=D) if c.dist_id == "D2"][0]
        q, k, v = generate_qkv(case, device="npu", dtype=torch.bfloat16)
    else:
        torch.manual_seed(42)
        q = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
        k = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
        v = torch.randn((B, H, S, D), dtype=torch.bfloat16, device="npu")
    if use_prefix:
        q_fp4, q_s, k_fp4, k_s, v_m5, dv_m5, qp, kp, dqp, dkp, _ = preprocess_qkv_m5(
            q, k, v, use_calib=(dist == "D2"), use_uos=True, use_prefix=True)
        call = lambda: h3_fa_m5_ext.forward_prefix(q_fp4, q_s, k_fp4, k_s, v_m5, dv_m5, qp, kp, dqp, dkp, 16.0, scale, 32)
    else:
        q_fp4, q_s, k_fp4, k_s, v_m5, dv_m5, _ = preprocess_qkv_m5(q, k, v, use_calib=(dist == "D2"), use_uos=True)
        call = lambda: h3_fa_m5_ext.forward(q_fp4, q_s, k_fp4, k_s, v_m5, dv_m5, 16.0, scale, 32)
    torch_npu.npu.synchronize()
    for _ in range(warmup):
        call()
    torch_npu.npu.synchronize()
    ts = []
    for _ in range(iters):
        s_ev = torch_npu.npu.Event(enable_timing=True)
        e_ev = torch_npu.npu.Event(enable_timing=True)
        s_ev.record()
        call()
        e_ev.record()
        torch_npu.npu.synchronize()
        ts.append(s_ev.elapsed_time(e_ev))
    tag = f"M5.2_prefix_{dist}" if use_prefix else f"M5_{dist}"
    print(f"[PROFILE {tag} S={S}] times={[round(x,3) for x in ts]} ms, min={min(ts):.3f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acc", action="store_true")
    parser.add_argument("--acc-prefix", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--dist", type=str, default="D0")
    parser.add_argument("--S", type=int, default=38000)
    parser.add_argument("--acc-S", type=int, default=8192)
    args = parser.parse_args()

    if args.profile:
        run_profile_single(args.S, use_prefix=args.prefix, dist=args.dist)
        return

    if args.acc_prefix:
        print(f"=== M5.2 Prefix-HiFP8 (512 cols) Accuracy Audit (S={args.acc_S}) ===")
        res = run_accuracy_suite(make_m5_impl(use_calib=True, use_uos=True, use_prefix=True),
                                 tier="T3_4B_8B", acc_s=args.acc_S, also_compare_bf16=False)
        print_suite(res)
        return

    if args.acc:
        print(f"=== M5 Accuracy Audit (S={args.acc_S}): OCP (scale_alg=0) vs UOS (scale_alg=2, max=7.25) ===")
        for label, use_uos in [
            ("M5_MXFP4_OCP (K/V-Smooth+H128, scale_alg=0)", False),
            ("M5_MXFP4_UOS (K/V-Smooth+H128, scale_alg=2, dst_max=7.25)", True),
        ]:
            print(f"\n--- {label} ---")
            res = run_accuracy_suite(make_m5_impl(use_calib=True, use_uos=use_uos), tier="T3_4B_8B", acc_s=args.acc_S, also_compare_bf16=False)
            print_suite(res)

    if args.bench:
        bench_interleaved([16384, 38000, 49152, 76000])


if __name__ == "__main__":
    main()
