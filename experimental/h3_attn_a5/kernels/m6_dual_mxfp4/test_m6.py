#!/usr/bin/env python3
"""
M6 (Stage F): Dual MXFP4_E2M1 (UOS QK + Online MXFP4 P x MXFP4 V^T) + 1-Block Prefix-HiFP8 (512 cols)
Accuracy audit (S=8192/7800/8000 vs T4_DUAL_4B) + thermal-matched interleaved bench vs CANN BF16 / M4.2 / M5.2 + msprof helper.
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
_M6_BUILD_DIR = os.environ.get("H3_M6_BUILD_DIR", str(_HERE / "build"))
_M6_V_PERM64 = os.environ.get("H3_M6_V_PERM64", "1") == "1"
sys.path.insert(0, _M6_BUILD_DIR)
sys.path.insert(0, str(_ROOT / "kernels" / "m5_mxfp4_qk" / "build"))
sys.path.insert(0, str(_ROOT / "kernels" / "m5_mxfp4_qk"))
sys.path.insert(0, str(_ROOT / "kernels" / "m4_fp8_f16sm" / "build"))
sys.path.insert(0, str(_ROOT / "kernels" / "m4_fp8_f16sm"))
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "bench"))

import h3_fa_m6_ext
import h3_fa_m5_ext
import h3_fa_m4_ext
from bench.bench_runner import run_accuracy_suite, cann_bf16_sdpa
from test_m4 import get_h128, quantize_block_8bit, preprocess_qkv_calib
from test_m5 import preprocess_qkv_m5


def preprocess_qkv_m6(q, k, v, use_calib=True, qmax_pref=16.0):
    B, H, S1, D = q.shape
    S2 = k.shape[2]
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

    # Q, K -> MXFP4_E2M1 (UOS: scale_alg=2, dst_type_max=7.25)
    q_fp4, q_s = torch_npu.npu_dynamic_mx_quant(
        q_rot, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=32, scale_alg=2, dst_type_max=7.25)
    k_fp4, k_s_e8m0 = torch_npu.npu_dynamic_mx_quant(
        k_rot, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=32, scale_alg=2, dst_type_max=7.25)

    # V^T chunked per 256-col block -> [B, H, nVBlk256, 128, 256] -> MXFP4_E2M1 along K=256 (16KB contiguous bursts!)
    n_v_blk = (S2 + 255) // 256
    s2_pad = n_v_blk * 256
    if s2_pad > S2:
        v_pad = torch.nn.functional.pad(v_s, (0, 0, 0, s2_pad - S2))
    else:
        v_pad = v_s
    v_blk_t = v_pad.view(B, H, n_v_blk, 256, D).transpose(-1, -2).contiguous()  # [B, H, nBlk, 128, 256]
    if _M6_V_PERM64:
        # Match direct p0|p1|p2|p3 nibble order inside each 64-col chunk (zero VSELR.b8 in kernel!):
        # for b in 0..7: for q in 0..3: [q*16 + 2*b, q*16 + 2*b + 1]
        perm64 = torch.tensor(
            [q * 16 + 2 * b + p for b in range(8) for q in range(4) for p in range(2)],
            dtype=torch.long, device=v_blk_t.device)
        v_blk_t = v_blk_t.view(B, H, n_v_blk, D, 4, 64)[..., perm64].reshape(B, H, n_v_blk, D, 256).contiguous()
    v_fp4, v_s_e8m0 = torch_npu.npu_dynamic_mx_quant(
        v_blk_t, axis=-1, round_mode="rint", dst_type=torch_npu.float4_e2m1fn_x2,
        block_size=32, scale_alg=2, dst_type_max=7.25)

    # 1-Block Prefix-HiFP8 (cols 0..min(512, S2)-1)
    pf_s2 = min(512, S2)
    q_pref, dq_pref = quantize_block_8bit(q_rot, 128, qmax_pref, use_hif8=True)
    k_pref, dk_pref = quantize_block_8bit(k_rot[:, :, :pf_s2, :].contiguous(), 256, qmax_pref, use_hif8=True)
    v_pref, dv_pref = quantize_block_8bit(v_s[:, :, :pf_s2, :].contiguous(), 512, qmax_pref, use_hif8=True)

    return (
        q_fp4.contiguous(), q_s.contiguous(),
        k_fp4.contiguous(), k_s_e8m0.contiguous(),
        v_fp4.contiguous(), v_s_e8m0.contiguous(),
        q_pref.contiguous(), k_pref.contiguous(), v_pref.contiguous(),
        dq_pref.contiguous(), dk_pref.contiguous(), dv_pref.contiguous(),
        v_mean,
    )


def make_m6_impl(use_calib=True):
    def impl_fn(q, k, v, used_len_q=None, used_len_kv=None):
        B, H, Sq, D = q.shape
        Skv = k.shape[2]
        uq = Sq if used_len_q is None else used_len_q
        ukv = Skv if used_len_kv is None else used_len_kv
        scale = 1.0 / math.sqrt(D)
        q_in = q[:, :, :uq, :].contiguous() if uq < Sq else q
        k_in = k[:, :, :ukv, :].contiguous() if ukv < Skv else k
        v_in = v[:, :, :ukv, :].contiguous() if ukv < Skv else v
        (qf, qs, kf, ks, vf, vs, qp, kp, vp, dqp, dkp, dvp, v_mean) = preprocess_qkv_m6(
            q_in, k_in, v_in, use_calib=use_calib)
        out_valid = h3_fa_m6_ext.forward(
            qf, qs, kf, ks, vf, vs, qp, kp, vp, dqp, dkp, dvp, 16.0, scale, 32)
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


def bench_interleaved(shapes, warmup=6, iters=15, dist="D0"):
    print(f"\n================ M6 Thermal-Matched Interleaved Benchmark ({dist}) ================")
    for S in shapes:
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

        use_c = (dist == "D2")
        q_h5, k_h5, v_h5, dqh5, dkh5, dvh5, _ = preprocess_qkv_calib(
            q, k, v, qmax=16.0, use_hif8=True, use_calib=use_c, v_block=512)
        q5, q5s, k5, k5s, v5, dv5, qp5, kp5, dqp5, dkp5, _ = preprocess_qkv_m5(
            q, k, v, use_calib=use_c, use_uos=True, use_prefix=True)
        (q6, q6s, k6, k6s, v6, v6s, qp6, kp6, vp6, dqp6, dkp6, dvp6, _) = preprocess_qkv_m6(
            q, k, v, use_calib=use_c)
        torch_npu.npu.synchronize()

        fns = {
            "CANN_BF16":       lambda: cann_bf16_sdpa(q, k, v),
            "M4.2_hif8_nz512": lambda: h3_fa_m4_ext.forward(q_h5, k_h5, v_h5, dqh5, dkh5, dvh5, 16.0, scale, 3, 32),
            "M5.3_mxfp4qk_h8": lambda: h3_fa_m5_ext.forward_prefix(q5, q5s, k5, k5s, v5, dv5, qp5, kp5, dqp5, dkp5, 16.0, scale, 32),
            "M6_dual_mxfp4":   lambda: h3_fa_m6_ext.forward(q6, q6s, k6, k6s, v6, v6s, qp6, kp6, vp6, dqp6, dkp6, dvp6, 16.0, scale, 32),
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


def run_profile_single(S, warmup=2, iters=4, dist="D0"):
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
    (q6, q6s, k6, k6s, v6, v6s, qp6, kp6, vp6, dqp6, dkp6, dvp6, _) = preprocess_qkv_m6(
        q, k, v, use_calib=(dist == "D2"))
    torch_npu.npu.synchronize()
    call = lambda: h3_fa_m6_ext.forward(q6, q6s, k6, k6s, v6, v6s, qp6, kp6, vp6, dqp6, dkp6, dvp6, 16.0, scale, 32)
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
    print(f"[PROFILE M6_{dist} S={S}] times={[round(x,3) for x in ts]} ms, min={min(ts):.3f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--acc", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--dist", type=str, default="D0")
    parser.add_argument("--S", type=int, default=38000)
    parser.add_argument("--acc-S", type=int, default=8192)
    args = parser.parse_args()

    if args.profile:
        run_profile_single(args.S, dist=args.dist)
        return

    if args.acc:
        print(f"=== M6 Dual-MXFP4 + 1-Block Prefix-HiFP8 Accuracy Audit (S={args.acc_S}) ===")
        res = run_accuracy_suite(make_m6_impl(use_calib=True), tier="T4_DUAL_4B", acc_s=args.acc_S, also_compare_bf16=False)
        print_suite(res)

    if args.bench:
        bench_interleaved([16384, 38000, 49152, 76000], dist=args.dist)


if __name__ == "__main__":
    main()
