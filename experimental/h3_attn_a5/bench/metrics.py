# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Single-Operator Attention 6-Dim Accuracy Evaluator & Gate Verifier.

Computes exact dual-reference (Ref-FP32 & Ref-BF16) accuracy metrics:
  1. SQNR (dB)            : -20 * log10(||E||_2 / ||Y_ref||_2)   [Primary anti-outlier-inflation gate]
  2. PSNR (dB)            :  20 * log10(max(|Y_ref|) / RMSE(E))  [Standard reference metric]
  3. Rel-L2 (NRMSE)       :  ||E||_2 / ||Y_ref||_2
  4. Cosine (mean & minH) :  per-head & global cosine similarity
  5. Mean Bias Ratio      :  |mean(E)| / std(Y_ref)              [Detects systematic DC drift]
  6. P99.9 / Max Abs Err  :  catches localized block bugs / scale races
  7. Padding Leak         :  max |Y_valid(poison1) - Y_valid(poison2)| == 0.0
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class GateThresholds:
    tier: str
    sqnr_min_db: float
    psnr_min_db: float
    cos_mean_min: float
    cos_min_head_min: float
    bias_max: float
    head_drop_kill_db: float = 6.0
    bias_kill: float = 3.0e-3


TIER_GATES: dict[str, GateThresholds] = {
    "T0_BF16": GateThresholds("T0_BF16", sqnr_min_db=48.0, psnr_min_db=55.0, cos_mean_min=0.99998, cos_min_head_min=0.99995, bias_max=2.0e-4),
    "T1_8B_HALF": GateThresholds("T1_8B_HALF", sqnr_min_db=40.0, psnr_min_db=50.0, cos_mean_min=0.99980, cos_min_head_min=0.99950, bias_max=3.0e-4),
    "T2_DUAL_8B": GateThresholds("T2_DUAL_8B", sqnr_min_db=34.0, psnr_min_db=48.0, cos_mean_min=0.99950, cos_min_head_min=0.99900, bias_max=5.0e-4),
    "T3_4B_8B": GateThresholds("T3_4B_8B", sqnr_min_db=26.0, psnr_min_db=40.0, cos_mean_min=0.99800, cos_min_head_min=0.99600, bias_max=1.0e-3),
    "T4_DUAL_4B": GateThresholds("T4_DUAL_4B", sqnr_min_db=22.0, psnr_min_db=36.0, cos_mean_min=0.99500, cos_min_head_min=0.99200, bias_max=1.5e-3),
}


@dataclass
class AccuracyMetrics:
    sqnr_db: float
    sqnr_min_head_db: float
    psnr_db: float
    rel_l2: float
    cos_mean: float
    cos_min_head: float
    bias_ratio: float
    p999_abs_err: float
    max_abs_err: float
    has_nan_inf: bool
    pad_leak: float = 0.0

    def evaluate_gate(self, tier: str) -> tuple[str, list[str]]:
        """Return ('PASS' | 'WARN' | 'KILL', reasons)."""
        g = TIER_GATES[tier]
        kills: list[str] = []
        warns: list[str] = []

        if self.has_nan_inf:
            kills.append("NaN/Inf detected")
        if self.pad_leak > 0.0:
            kills.append(f"Padding leak={self.pad_leak:.3e} > 0")
        if (self.sqnr_db - self.sqnr_min_head_db) > g.head_drop_kill_db:
            kills.append(
                f"Head skew kill: mean SQNR={self.sqnr_db:.2f}dB vs minHead={self.sqnr_min_head_db:.2f}dB (>6dB drop)"
            )
        if self.bias_ratio > g.bias_kill:
            kills.append(f"Systematic bias kill: {self.bias_ratio:.3e} > {g.bias_kill:.1e}")
        if self.sqnr_db < g.sqnr_min_db:
            kills.append(f"SQNR {self.sqnr_db:.2f}dB < gate {g.sqnr_min_db:.1f}dB")

        if self.psnr_db < g.psnr_min_db:
            warns.append(f"PSNR {self.psnr_db:.2f}dB < {g.psnr_min_db:.1f}dB")
        if self.cos_mean < g.cos_mean_min:
            warns.append(f"Cos(mean) {self.cos_mean:.6f} < {g.cos_mean_min:.5f}")
        if self.cos_min_head < g.cos_min_head_min:
            warns.append(f"Cos(minH) {self.cos_min_head:.6f} < {g.cos_min_head_min:.5f}")
        if self.bias_ratio > g.bias_max:
            warns.append(f"Bias {self.bias_ratio:.3e} > {g.bias_max:.1e}")

        if kills:
            return "KILL", kills + warns
        if warns:
            return "WARN", warns
        return "PASS", []


@torch.no_grad()
def compute_metrics(
    out: torch.Tensor,
    ref: torch.Tensor,
    used_len_q: int | None = None,
    pad_leak: float = 0.0,
) -> AccuracyMetrics:
    """Compute all 6 single-op accuracy metrics in FP64/FP32 over valid [:, :, :used_len_q, :]."""
    if used_len_q is not None and used_len_q < out.shape[2]:
        y = out[:, :, :used_len_q, :].detach().float()
        r = ref[:, :, :used_len_q, :].detach().float()
    else:
        y = out.detach().float()
        r = ref.detach().float()

    has_nan_inf = bool((~torch.isfinite(y)).any().item())
    if has_nan_inf:
        return AccuracyMetrics(
            sqnr_db=-999.0, sqnr_min_head_db=-999.0, psnr_db=-999.0,
            rel_l2=float("inf"), cos_mean=0.0, cos_min_head=0.0,
            bias_ratio=float("inf"), p999_abs_err=float("inf"),
            max_abs_err=float("inf"), has_nan_inf=True, pad_leak=pad_leak,
        )

    err = y - r
    # Use FP64 reductions on CPU or NPU-safe FP32/FP64 to prevent catastrophic cancellation
    err_sq_sum = err.double().pow(2).sum().item()
    ref_sq_sum = r.double().pow(2).sum().item()
    numel = err.numel()
    rmse = math.sqrt(err_sq_sum / max(1, numel))
    rel_l2 = math.sqrt(err_sq_sum / max(ref_sq_sum, 1e-30))
    sqnr_db = -20.0 * math.log10(max(rel_l2, 1e-12))

    peak = r.abs().max().item()
    psnr_db = 20.0 * math.log10(max(peak, 1e-12) / max(rmse, 1e-12))

    # Per-head SQNR & Cosine
    B, H = y.shape[0], y.shape[1]
    head_sqnrs = []
    head_cos = []
    for h in range(H):
        eh = err[:, h].double()
        rh = r[:, h].double()
        yh = y[:, h].double()
        e_norm = math.sqrt(eh.pow(2).sum().item())
        r_norm = math.sqrt(rh.pow(2).sum().item())
        y_norm = math.sqrt(yh.pow(2).sum().item())
        head_sqnrs.append(-20.0 * math.log10(max(e_norm / max(r_norm, 1e-30), 1e-12)))
        dot = (yh * rh).sum().item()
        head_cos.append(dot / max(y_norm * r_norm, 1e-30))

    cos_global = (y.double() * r.double()).sum().item() / max(
        math.sqrt(y.double().pow(2).sum().item() * ref_sq_sum), 1e-30
    )
    bias_ratio = abs(err.double().mean().item()) / max(r.double().std().item(), 1e-12)

    abs_err = err.abs().reshape(-1)
    max_abs = abs_err.max().item()
    # Deterministic subsampling if > 16M elements so quantile runs fast on CPU/NPU
    if abs_err.numel() > 16_000_000:
        stride = abs_err.numel() // 16_000_000
        p999 = torch.quantile(abs_err[::stride].float(), 0.999).item()
    else:
        p999 = torch.quantile(abs_err.float(), 0.999).item()

    return AccuracyMetrics(
        sqnr_db=sqnr_db,
        sqnr_min_head_db=min(head_sqnrs),
        psnr_db=psnr_db,
        rel_l2=rel_l2,
        cos_mean=cos_global,
        cos_min_head=min(head_cos),
        bias_ratio=bias_ratio,
        p999_abs_err=p999,
        max_abs_err=max_abs,
        has_nan_inf=False,
        pad_leak=pad_leak,
    )


@torch.no_grad()
def chunked_fp32_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    used_len_q: int | None = None,
    used_len_kv: int | None = None,
    q_chunk: int = 1024,
    kv_chunk: int = 2048,
) -> torch.Tensor:
    """Memory-bounded exact FP32 online-softmax Attention golden reference (BNSD).

    Handles up to S=115K cleanly in FP32 without OOM, masking out [used_len_kv:].
    """
    B, H, Sq, D = q.shape
    Skv = k.shape[2]
    uq = Sq if used_len_q is None else used_len_q
    ukv = Skv if used_len_kv is None else used_len_kv
    scale = 1.0 / math.sqrt(D)

    out = torch.zeros((B, H, Sq, D), dtype=torch.float32, device=q.device)
    k_valid = k[:, :, :ukv, :].float()
    v_valid = v[:, :, :ukv, :].float()

    for qs in range(0, uq, q_chunk):
        qe = min(qs + q_chunk, uq)
        qc = q[:, :, qs:qe, :].float() * scale
        m_i = torch.full((B, H, qe - qs, 1), -float("inf"), dtype=torch.float32, device=q.device)
        l_i = torch.zeros((B, H, qe - qs, 1), dtype=torch.float32, device=q.device)
        acc = torch.zeros((B, H, qe - qs, D), dtype=torch.float32, device=q.device)

        for ks in range(0, ukv, kv_chunk):
            ke = min(ks + kv_chunk, ukv)
            kc = k_valid[:, :, ks:ke, :]
            vc = v_valid[:, :, ks:ke, :]
            scores = torch.matmul(qc, kc.transpose(-1, -2))
            m_ij = torch.maximum(m_i, scores.max(dim=-1, keepdim=True).values)
            p = torch.exp(scores - m_ij)
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
            acc = acc * alpha + torch.matmul(p, vc)
            m_i = m_ij

        out[:, :, qs:qe, :] = acc / l_i.clamp_min(1e-12)

    return out
