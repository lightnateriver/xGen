
import math, os, sys, time
import torch
import torch.nn.functional as F
import torch_npu
torch.npu.set_device(0)
sys.path.insert(0, "/work/xGen_loop1/experimental/h3_attn_a5/kernels/m43_fused_hif8/build")
sys.path.insert(0, "/work/xGen_loop1/x_base")
import h3_fa_m43_ext
os.environ["XGEN_950_M42_FAST_QUANT"] = "1"
os.environ["XGEN_950_H3_ATTN_CALIB"] = "1"
from x_base.operator.npu_950.h3_ascendc_attention_950 import npu950_h3_ascendc_attention

torch.manual_seed(42)

def metrics(out, ref):
    o = out.float().reshape(-1)
    r = ref.float().reshape(-1)
    diff = o - r
    mse = float(torch.mean(diff * diff).item())
    sig = float(torch.mean(r * r).item())
    peak = float((r.max() - r.min()).item())
    psnr = 10.0 * math.log10((peak * peak) / max(mse, 1e-18))
    sqnr = 10.0 * math.log10(sig / max(mse, 1e-18))
    cos = float(torch.dot(o, r).item() / max(float(o.norm().item() * r.norm().item()), 1e-18))
    return psnr, sqnr, cos, float(diff.abs().max().item())

def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        y = fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y = fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters, y

# Realistic H3 shapes (including non-multiple-of-512 & realistic channel outliers + K/V bias!)
for (B, H, S, label) in [
    (1, 4, 12960, "5s_PHAA_seg (H=4, S=12960)"),
    (1, 7, 18000, "5s_H3_real (H=7, S=18000)"),
    (1, 4, 13123, "Odd_Tail (H=4, S=13123)"),
    (1, 4, 25920, "10s_PHAA_seg (H=4, S=25920)"),
]:
    q = (torch.randn(B, H, S, 128, device="npu", dtype=torch.bfloat16) * 0.8)
    k = (torch.randn(B, H, S, 128, device="npu", dtype=torch.bfloat16) * 0.8)
    v = (torch.randn(B, H, S, 128, device="npu", dtype=torch.bfloat16) * 0.8)
    # Inject realistic H3 channel outliers + K/V DC bias so K/V smooth & FWHT are truly tested!
    k[..., 3] += 4.5
    k[..., 17] -= 3.8
    v[..., 5] += 3.2
    q[..., 3] *= 2.5
    scale = 1.0 / math.sqrt(128.0)

    ref = F.scaled_dot_product_attention(q, k, v, scale=scale)
    ms_m42, out_m42 = bench(lambda: npu950_h3_ascendc_attention(q, k, v, "h3_hif8_nz512", scale=scale))
    ms_m43, out_m43 = bench(lambda: h3_fa_m43_ext.forward_fused(q, k, v, scale, 32))

    p42, s42, c42, m42 = metrics(out_m42, ref)
    p43, s43, c43, m43 = metrics(out_m43, ref)
    p_cross, s_cross, c_cross, m_cross = metrics(out_m43, out_m42)
    print(f"[{label}]", flush=True)
    print(f"  M4.2 (old 19-op): {ms_m42:6.3f} ms | vs BF16: PSNR={p42:5.2f}dB SQNR={s42:5.2f}dB cos={c42:.5f} maxErr={m42:.4f}", flush=True)
    print(f"  M4.3 (NEW fused): {ms_m43:6.3f} ms | vs BF16: PSNR={p43:5.2f}dB SQNR={s43:5.2f}dB cos={c43:.5f} maxErr={m43:.4f} | SPEEDUP={ms_m42/ms_m43:.3f}x (delta={ms_m43-ms_m42:+.3f}ms)", flush=True)
    print(f"  M4.3 vs M4.2    : PSNR={p_cross:5.2f}dB SQNR={s_cross:5.2f}dB cos={c_cross:.5f}", flush=True)
    if torch.isnan(out_m43).any():
        nz = torch.isnan(out_m43).nonzero()
        print(f"  [NAN_DBG] count={len(nz)} first5={nz[:5].tolist()} last5={nz[-5:].tolist()}", flush=True)
    parts = h3_fa_m43_ext.bench_parts(q, k, v, scale, 32, 30)
    print(f"  M4.3 BREAKDOWN  : kv_mean={parts[0]:.3f}ms | qkv_prep={parts[1]:.3f}ms | fa_m43={parts[2]:.3f}ms | total={parts[3]:.3f}ms", flush=True)
    # Time M4.2 FA alone (excluding prep!)
    import x_base.operator.npu_950.h3_ascendc_attention_950 as h3a
    ext4 = h3a._load_ext("h3_fa_m4_ext", "m4_fp8_f16sm")
    q_q, dq = h3a._quantize_block_8bit(q, 128, 16.0, use_hif8=True)
    k_q, dk = h3a._quantize_block_8bit(k, 256, 16.0, use_hif8=True)
    v_q, dv = h3a._quantize_block_8bit(v, 512, 16.0, use_hif8=True)
    ms_fa42, _ = bench(lambda: ext4.forward(q_q, k_q, v_q, dq, dk, dv, 16.0, scale, 3, 32))
    print(f"  M4.2 BREAKDOWN  : prep+post={ms_m42 - ms_fa42:.3f}ms | fa_m42={ms_fa42:.3f}ms | total={ms_m42:.3f}ms", flush=True)
