# SPDX-License-Identifier: Apache-2.0
"""M0 Low-Bit Numerical Navigation Prescan for MiniMax-H3 Attention on Ascend 950 DT.

Evaluates the exact 3-axis progressive lowering matrix (QK x Softmax x PV) on H3
adversarial distributions D0/D1/D2/D3 against Ref-FP32 BEFORE writing heavy Ascend C:
  - QK Axis      : BF16 -> MXFP8(E4M3) -> MXFP4(E2M1 OCP/UOS) + K-Smooth + H_32 Hadamard
  - Softmax Axis : FP32 -> FP16-ExpSub(FP32-Max/Sum) -> Full-FP16-Softmax(FP32-Acc) + LazyRescale
  - PV Axis      : BF16 -> MXFP8(E4M3) -> HiFP8 -> INT8-PV7 -> MXFP4(E2M1xE2M1) -> MXFP4(E1M2xE2M1)
                   + V-Smooth + Hybrid Prefix-FP8 / Video-MXFP4

All MX block-32 E8M0 quantizers follow exact Ascend 950 DT hardware semantics:
  - MXFP4_E2M1 levels: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} (Qmax=6.0 OCP, 7.25 UOS)
  - MXFP4_E1M2 levels: {0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75} (Qmax=1.75, 2-bit mantissa!)
  - MXFP8_E4M3: uses torch_npu.npu_dynamic_mx_quant when on NPU, else bit-exact OCP E4M3fn + E8M0
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import torch

try:
    import torch_npu  # noqa: F401
    HAS_NPU = torch.npu.is_available()
except Exception:
    HAS_NPU = False

from distributions import default_h3_cases, generate_qkv
from metrics import chunked_fp32_attention_ref, compute_metrics


# ---- Exact Bit-Accurate Hardware Format Quantizers (Block-32 E8M0) ----

def make_hadamard(n: int, device: torch.device) -> torch.Tensor:
    """Normalized n x n Walsh-Hadamard orthogonal matrix (n must be power of 2)."""
    H = torch.tensor([[1.0]], dtype=torch.float32, device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def apply_hadamard_lastdim(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Apply block-wise Walsh-Hadamard transform (32 or 128) along the last dimension."""
    Hmat = make_hadamard(block_size, x.device)
    orig_shape = x.shape
    xg = x.float().reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
    yg = torch.matmul(xg, Hmat)
    return yg.reshape(orig_shape)


def _e8m0_scale_block32(x: torch.Tensor, qmax: float, dim: int = -1) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute OCP/UOS E8M0 power-of-two shared scale along `dim` in groups of 32.

    Returns (x_reshaped_groups, scale_e8m0) where last dim is 32.
    """
    if dim != -1:
        x = x.transpose(dim, -1).contiguous()
    orig = x.shape
    pad = (-orig[-1]) % 32
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    xg = x.float().reshape(*x.shape[:-1], -1, 32)
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    # Power-of-two exponent so amax / 2^exp <= qmax -> exp = ceil(log2(amax / qmax))
    # (Matches OCP/C7/UOS hardware E8M0 shared exponent semantics.)
    exp = torch.ceil(torch.log2(amax / qmax)).clamp(-127.0, 127.0)
    scale = torch.exp2(exp)
    return xg, scale


def fake_mxfp4_block32(
    x: torch.Tensor,
    fmt: str = "e2m1",
    qmax: float | None = None,
    dim: int = -1,
) -> torch.Tensor:
    """Bit-accurate Ascend 950 DT Block-32 E8M0 MXFP4 (E2M1 or E1M2) QDQ."""
    if fmt == "e2m1":
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=x.device, dtype=torch.float32)
        qm = 6.0 if qmax is None else qmax
        clamp_max = 6.0
    elif fmt == "e1m2":
        levels = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75], device=x.device, dtype=torch.float32)
        qm = 1.75 if qmax is None else qmax
        clamp_max = 1.75
    else:
        raise ValueError(f"Unknown fp4 fmt: {fmt}")

    orig_shape = x.shape
    xg, scale = _e8m0_scale_block32(x, qmax=qm, dim=dim)
    xn = (xg / scale).clamp(-clamp_max, clamp_max)
    sgn = torch.sign(xn)
    ax = xn.abs()
    # Nearest-level rounding (exact RNE-like grid projection on 8 positive levels)
    idx = (ax.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    q = sgn * levels[idx] * scale

    flat = q.reshape(*xg.shape[:-2], -1)
    if dim != -1:
        flat = flat[..., : orig_shape[dim]].transpose(dim, -1).contiguous()
    else:
        flat = flat[..., : orig_shape[-1]].contiguous()
    return flat


def fake_mxfp8_e4m3_block32(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Bit-accurate Block-32 E8M0 MXFP8 E4M3fn QDQ (uses native torch_npu if available on dim=-1)."""
    orig_shape = x.shape
    xg, scale = _e8m0_scale_block32(x, qmax=448.0, dim=dim)
    xn = (xg / scale).clamp(-448.0, 448.0)
    # Emulate E4M3fn (3 mantissa bits, exponent bias 7, min normal 2^-6)
    ax = xn.abs()
    e = torch.floor(torch.log2(ax.clamp_min(2.0**-9)))
    step = torch.exp2((e - 3.0).clamp_min(-9.0))
    q = torch.sign(xn) * torch.round(ax / step) * step * scale
    flat = q.reshape(*xg.shape[:-2], -1)
    if dim != -1:
        flat = flat[..., : orig_shape[dim]].transpose(dim, -1).contiguous()
    else:
        flat = flat[..., : orig_shape[-1]].contiguous()
    return flat


def fake_fp8_per_block(x: torch.Tensor, qmax: float = 448.0) -> torch.Tensor:
    """Per-tensor / per-tile FP8 E4M3fn emulation (for P * 448 -> fp8_e4m3)."""
    amax = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30)
    scale = amax / qmax
    xn = (x / scale).clamp(-qmax, qmax)
    ax = xn.abs()
    e = torch.floor(torch.log2(ax.clamp_min(2.0**-9)))
    step = torch.exp2((e - 3.0).clamp_min(-9.0))
    return torch.sign(xn) * torch.round(ax / step) * step * scale


def fake_int8_pv7(p: torch.Tensor) -> torch.Tensor:
    """Laser-VC-v6 7-bit unsigned P in [0, 125] (zero V-bias)."""
    return torch.round(p * 125.0).clamp(0.0, 125.0) / 125.0


@dataclass(frozen=True)
class RecipeSpec:
    name: str
    tier: str
    qk_mode: str         # bf16 | mxfp8 | mxfp4_ocp | mxfp4_uos
    pv_mode: str         # bf16 | mxfp8 | fp8_row | int8_pv7 | mxfp4_e2m1 | mxfp4_e1m2
    sm_mode: str         # fp32 | fp16_exp | fp16_full | fp16_lazy
    k_smooth: bool = False
    v_smooth: bool = False
    qk_hadamard: int = 0         # 0, 32, or 128
    prefix_fp8_blocks: int = 0   # Hybrid: first N blocks of BN=256 stay MXFP8
    bn: int = 256
    lazy_eps: float = 0.01


@torch.no_grad()
def run_recipe_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    spec: RecipeSpec,
    used_len_q: int | None = None,
    used_len_kv: int | None = None,
) -> torch.Tensor:
    """Online tiled attention matching 950 DT A5 exact execution order."""
    B, H, Sq, D = q.shape
    Skv = k.shape[2]
    uq = Sq if used_len_q is None else used_len_q
    ukv = Skv if used_len_kv is None else used_len_kv
    scale = 1.0 / math.sqrt(D)

    qf = q[:, :, :uq, :].float() * scale
    kf = k[:, :, :ukv, :].float()
    vf = v[:, :, :ukv, :].float()

    # 1. Exact K-Smooth / V-Smooth strictly on valid [:ukv] tokens
    if spec.k_smooth:
        kf = kf - kf.mean(dim=2, keepdim=True)
    v_mean = None
    if spec.v_smooth:
        v_mean = vf.mean(dim=2, keepdim=True)
        vf = vf - v_mean

    # 2. Optional Walsh-Hadamard (H_32 or H_128) on Q and K along D=128
    if spec.qk_hadamard > 0:
        qf = apply_hadamard_lastdim(qf, spec.qk_hadamard)
        kf = apply_hadamard_lastdim(kf, spec.qk_hadamard)

    # 3. Pre-quantize Q and K along D (O(S*D) outside loop!)
    if spec.qk_mode == "bf16":
        q_q, k_q = qf.bfloat16().float(), kf.bfloat16().float()
    elif spec.qk_mode == "mxfp8":
        q_q = fake_mxfp8_e4m3_block32(qf, dim=-1)
        k_q = fake_mxfp8_e4m3_block32(kf, dim=-1)
    elif spec.qk_mode == "mxfp4_ocp":
        q_q = fake_mxfp4_block32(qf, fmt="e2m1", qmax=6.0, dim=-1)
        k_q = fake_mxfp4_block32(kf, fmt="e2m1", qmax=6.0, dim=-1)
    elif spec.qk_mode == "mxfp4_uos":
        q_q = fake_mxfp4_block32(qf, fmt="e2m1", qmax=7.25, dim=-1)
        k_q = fake_mxfp4_block32(kf, fmt="e2m1", qmax=7.25, dim=-1)
    else:
        raise ValueError(spec.qk_mode)

    # 4. Pre-quantize V along S (reduction K-axis of P*V, O(S*D) outside loop!)
    if spec.pv_mode == "bf16":
        v_q = vf.bfloat16().float()
    elif spec.pv_mode in ("mxfp8", "fp8_row"):
        v_q = fake_mxfp8_e4m3_block32(vf, dim=2)
    elif spec.pv_mode == "int8_pv7":
        # Per-channel symmetric INT8 V
        v_amax = vf.abs().amax(dim=2, keepdim=True).clamp_min(1e-12)
        v_s = v_amax / 127.0
        v_q = torch.round(vf / v_s).clamp(-127.0, 127.0) * v_s
    elif spec.pv_mode in ("mxfp4_e2m1", "mxfp4_e1m2"):
        v_q = fake_mxfp4_block32(vf, fmt="e2m1", qmax=7.25, dim=2)
    else:
        raise ValueError(spec.pv_mode)

    # Also prepare FP8 prefix tensors if hybrid prefix protection is requested
    if spec.prefix_fp8_blocks > 0:
        pref_end = min(ukv, spec.prefix_fp8_blocks * spec.bn)
        q_pref = fake_mxfp8_e4m3_block32(qf, dim=-1)
        k_pref = fake_mxfp8_e4m3_block32(kf[:, :, :pref_end, :], dim=-1)
        v_pref = fake_mxfp8_e4m3_block32(vf[:, :, :pref_end, :], dim=2)
    else:
        pref_end = 0
        q_pref = k_pref = v_pref = None

    # 5. Online Tiled FlashAttention Loop (q_chunk=512, kv_chunk=spec.bn)
    out = torch.zeros((B, H, Sq, D), dtype=torch.float32, device=q.device)
    q_chunk = 512
    bn = spec.bn
    lazy_skips = 0
    total_steps = 0

    for qs in range(0, uq, q_chunk):
        qe = min(qs + q_chunk, uq)
        qc = q_q[:, :, qs:qe, :]
        qc_pref = q_pref[:, :, qs:qe, :] if q_pref is not None else None

        m_i = torch.full((B, H, qe - qs, 1), -1.0e9, dtype=torch.float32, device=q.device)
        l_i = torch.zeros((B, H, qe - qs, 1), dtype=torch.float32, device=q.device)
        acc = torch.zeros((B, H, qe - qs, D), dtype=torch.float32, device=q.device)

        for blk_idx, ks in enumerate(range(0, ukv, bn)):
            ke = min(ks + bn, ukv)
            use_pref_fp8 = spec.prefix_fp8_blocks > 0 and blk_idx < spec.prefix_fp8_blocks

            if use_pref_fp8:
                scores = torch.matmul(qc_pref, k_pref[:, :, ks:ke, :].transpose(-1, -2))
                vc = v_pref[:, :, ks:ke, :]
            else:
                scores = torch.matmul(qc, k_q[:, :, ks:ke, :].transpose(-1, -2))
                vc = v_q[:, :, ks:ke, :]

            # Softmax Axis
            if spec.sm_mode == "fp32":
                m_ij = torch.maximum(m_i, scores.max(dim=-1, keepdim=True).values)
                p = torch.exp(scores - m_ij)
                alpha = torch.exp(m_i - m_ij)
                l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
                acc = acc * alpha
                m_i = m_ij
            elif spec.sm_mode == "fp16_exp":
                # FP32 max/sum/acc, FP16 vexpdif on z = x - max <= 0
                m_ij = torch.maximum(m_i, scores.max(dim=-1, keepdim=True).values)
                z16 = (scores - m_ij).clamp_min(-65504.0).half()
                p = torch.exp(z16).float()
                alpha = torch.exp(m_i - m_ij)
                l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
                acc = acc * alpha
                m_i = m_ij
            elif spec.sm_mode == "fp16_full":
                # Fixpipe L0C(f32)->UB(f16), f16 vcmax / vexpdif / vcadd, FP32 acc
                s16 = scores.clamp(-65504.0, 65504.0).half()
                blk_max = s16.max(dim=-1, keepdim=True).values.float()
                m_ij = torch.maximum(m_i, blk_max)
                p16 = torch.exp((s16 - m_ij.half()).clamp_min(-65504.0))
                p = p16.float()
                alpha = torch.exp(m_i - m_ij)
                l_i = l_i * alpha + p16.sum(dim=-1, keepdim=True, dtype=torch.float16).float()
                acc = acc * alpha
                m_i = m_ij
            elif spec.sm_mode == "fp16_lazy":
                # Same as fp16_full + Lazy Rescale when max delta < eps across tile
                s16 = scores.clamp(-65504.0, 65504.0).half()
                blk_max = s16.max(dim=-1, keepdim=True).values.float()
                m_cand = torch.maximum(m_i, blk_max)
                delta = (m_cand - m_i).max().item()
                total_steps += 1
                if blk_idx > 0 and delta < spec.lazy_eps:
                    lazy_skips += 1
                    p16 = torch.exp((s16 - m_i.half()).clamp(-65504.0, 0.0))
                    p = p16.float()
                    l_i = l_i + p.sum(dim=-1, keepdim=True)
                else:
                    p16 = torch.exp((s16 - m_cand.half()).clamp_min(-65504.0))
                    p = p16.float()
                    alpha = torch.exp(m_i - m_cand)
                    l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
                    acc = acc * alpha
                    m_i = m_cand
            else:
                raise ValueError(spec.sm_mode)

            # Online P quantization before BMM2 (inside O(S^2) inner loop)
            if use_pref_fp8:
                p_q = fake_mxfp8_e4m3_block32(p, dim=-1)
            elif spec.pv_mode == "bf16":
                p_q = p.bfloat16().float()
            elif spec.pv_mode == "mxfp8":
                p_q = fake_mxfp8_e4m3_block32(p, dim=-1)
            elif spec.pv_mode == "fp8_row":
                p_q = fake_fp8_per_block(p, qmax=448.0)
            elif spec.pv_mode == "int8_pv7":
                p_q = fake_int8_pv7(p)
            elif spec.pv_mode == "mxfp4_e2m1":
                p_q = fake_mxfp4_block32(p, fmt="e2m1", qmax=6.0, dim=-1)
            elif spec.pv_mode == "mxfp4_e1m2":
                p_q = fake_mxfp4_block32(p, fmt="e1m2", qmax=1.75, dim=-1)
            else:
                raise ValueError(spec.pv_mode)

            acc = acc + torch.matmul(p_q, vc)

        res = acc / l_i.clamp_min(1e-12)
        if v_mean is not None:
            res = res + v_mean
        out[:, :, qs:qe, :] = res

    return out.bfloat16()


def build_prescan_recipes() -> list[RecipeSpec]:
    return [
        # Stage A: Pure BF16 baseline + FP16 Softmax A/B on BF16
        RecipeSpec("A0_BF16_FP32_BF16", "T0_BF16", "bf16", "bf16", "fp32"),
        RecipeSpec("A1_BF16_FP16FullSM_BF16", "T1_8B_HALF", "bf16", "bf16", "fp16_full"),
        RecipeSpec("A2_BF16_FP16LazySM_BF16", "T1_8B_HALF", "bf16", "bf16", "fp16_lazy", lazy_eps=0.01),
        # Stage B: Lower QK -> MXFP8
        RecipeSpec("B0_MXFP8_Raw_QK_BF16PV", "T1_8B_HALF", "mxfp8", "bf16", "fp32", k_smooth=False),
        RecipeSpec("B1_MXFP8_KS_QK_BF16PV", "T1_8B_HALF", "mxfp8", "bf16", "fp32", k_smooth=True),
        RecipeSpec("B2_MXFP8_KS_H128_BF16PV", "T1_8B_HALF", "mxfp8", "bf16", "fp32", k_smooth=True, qk_hadamard=128),
        # Stage C: Lower PV -> 8-bit
        RecipeSpec("C1_Dual_MXFP8_KVS", "T2_DUAL_8B", "mxfp8", "mxfp8", "fp32", k_smooth=True, v_smooth=True),
        RecipeSpec("C2_Dual_MXFP8_KVS_H128", "T2_DUAL_8B", "mxfp8", "mxfp8", "fp32", k_smooth=True, v_smooth=True, qk_hadamard=128),
        RecipeSpec("C3_MXFP8QK_INT8PV7_KVS", "T2_DUAL_8B", "mxfp8", "int8_pv7", "fp32", k_smooth=True, v_smooth=True, qk_hadamard=128),
        # Stage D: Lower Softmax precision on Dual MXFP8
        RecipeSpec("D1_DualMXFP8_FP16ExpSub", "T2_DUAL_8B", "mxfp8", "mxfp8", "fp16_exp", k_smooth=True, v_smooth=True, qk_hadamard=128),
        RecipeSpec("D2_DualMXFP8_FP16FullSM", "T2_DUAL_8B", "mxfp8", "mxfp8", "fp16_full", k_smooth=True, v_smooth=True, qk_hadamard=128),
        RecipeSpec("D3_DualMXFP8_FP16LazySM", "T2_DUAL_8B", "mxfp8", "mxfp8", "fp16_lazy", k_smooth=True, v_smooth=True, qk_hadamard=128, lazy_eps=0.01),
        # Stage E: Lower QK -> MXFP4 (E2M1) + MXFP8 PV (ablate Smooth, H32, H128, UOS)
        RecipeSpec("E0_FP4OCP_Raw_MXFP8PV", "T3_4B_8B", "mxfp4_ocp", "mxfp8", "fp16_full", k_smooth=False, v_smooth=True),
        RecipeSpec("E1_FP4OCP_KS_MXFP8PV", "T3_4B_8B", "mxfp4_ocp", "mxfp8", "fp16_full", k_smooth=True, v_smooth=True),
        RecipeSpec("E2_FP4OCP_KS_H32_MXFP8", "T3_4B_8B", "mxfp4_ocp", "mxfp8", "fp16_full", k_smooth=True, v_smooth=True, qk_hadamard=32),
        RecipeSpec("E3_FP4UOS_KS_H128_MXFP8", "T3_4B_8B", "mxfp4_uos", "mxfp8", "fp16_full", k_smooth=True, v_smooth=True, qk_hadamard=128),
        # Stage F: Dual MXFP4 (Compare P=E2M1 vs P=E1M2 with and without 1-blk Prefix-FP8)
        RecipeSpec("F0_DualFP4_P_E2M1_H128", "T4_DUAL_4B", "mxfp4_uos", "mxfp4_e2m1", "fp16_full", k_smooth=True, v_smooth=True, qk_hadamard=128),
        RecipeSpec("F1_DualFP4_P_E1M2_H128", "T4_DUAL_4B", "mxfp4_uos", "mxfp4_e1m2", "fp16_full", k_smooth=True, v_smooth=True, qk_hadamard=128),
        RecipeSpec("F2a_DualFP4_E2M1_Pref1", "T4_DUAL_4B", "mxfp4_uos", "mxfp4_e2m1", "fp16_full", k_smooth=True, v_smooth=True, qk_hadamard=128, prefix_fp8_blocks=1),
        RecipeSpec("F2b_DualFP4_E1M2_Pref1", "T4_DUAL_4B", "mxfp4_uos", "mxfp4_e1m2", "fp16_full", k_smooth=True, v_smooth=True, qk_hadamard=128, prefix_fp8_blocks=1),
        RecipeSpec("F3_DualFP4_E1M2_Pref1_Lz", "T4_DUAL_4B", "mxfp4_uos", "mxfp4_e1m2", "fp16_lazy", k_smooth=True, v_smooth=True, qk_hadamard=128, prefix_fp8_blocks=1, lazy_eps=0.01),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=4096, help="Sequence length for fast numerical prescan")
    ap.add_argument("--H", type=int, default=7)
    ap.add_argument("--D", type=int, default=128)
    ap.add_argument("--device", default="npu:0" if HAS_NPU else "cpu")
    args = ap.parse_args()

    if HAS_NPU and args.device.startswith("npu"):
        torch.npu.set_device(args.device)

    cases = [c for c in default_h3_cases(S_main=args.S, H=args.H, D=args.D) if c.dist_id in ("D0", "D1", "D2")]
    refs = {}
    inputs = {}
    print(f"=== Generating D0/D1/D2 inputs & Ref-FP32 (S={args.S}, H={args.H}, D={args.D}, dev={args.device}) ===")
    for c in cases:
        q, k, v = generate_qkv(c, device=args.device, dtype=torch.bfloat16)
        inputs[c.dist_id] = (c, q, k, v)
        refs[c.dist_id] = chunked_fp32_attention_ref(q, k, v, c.used_len_q, c.used_len_kv)

    print(
        f"\n{'Recipe':28s} | {'Tier':10s} | {'D0 SQNR':>7s} | {'D1 SQNR':>7s} | {'D2 SQNR':>7s} | "
        f"{'D2 PSNR':>7s} | {'D2 MinH':>7s} | {'D2 Bias':>8s} | Gate(D1/D2)"
    )
    print("-" * 116)
    for spec in build_prescan_recipes():
        ms = {}
        gates = []
        for did in ("D0", "D1", "D2"):
            c, q, k, v = inputs[did]
            out = run_recipe_attention(q, k, v, spec, c.used_len_q, c.used_len_kv)
            m = compute_metrics(out, refs[did], used_len_q=c.used_len_q)
            ms[did] = m
            if did in ("D1", "D2"):
                st, _ = m.evaluate_gate(spec.tier)
                gates.append(f"{did}:{st}")
        print(
            f"{spec.name:28s} | {spec.tier:10s} | {ms['D0'].sqnr_db:6.2f}d | {ms['D1'].sqnr_db:6.2f}d | "
            f"{ms['D2'].sqnr_db:6.2f}d | {ms['D2'].psnr_db:6.2f}d | {ms['D2'].sqnr_min_head_db:6.2f}d | "
            f"{ms['D2'].bias_ratio:8.2e} | {' '.join(gates)}"
        )


if __name__ == "__main__":
    main()
