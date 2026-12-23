# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 Single-Operator Attention Adversarial Input Distributions (D0-D3).

Pure single-op, zero model-weight dependency, fixed deterministic RNG seeds.
Matches MiniMax-H3 DiT attention geometry:
  - H_global = 56, Ulysses SP=8 -> H_local = 7, Head Dim D = 128
  - Non-causal full bidirectional self-attention
  - Packed layout: [text | ref | audio | video | tail_pad]
  - Extreme channel outliers (per-element amax in [80, 200], cf. vllm-omni minimax_h3_blocks.py:73)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class H3AttnCase:
    name: str
    dist_id: str          # "D0", "D1", "D2", "D3", "D3_rect"
    B: int
    H: int
    S_q: int
    S_kv: int
    D: int
    used_len_q: int
    used_len_kv: int
    prefix_len: int       # text+ref prefix tokens (for D2 / Hybrid Prefix-FP8)
    seed: int = 20261223
    poison_tail: bool = False
    description: str = ""


def default_h3_cases(S_main: int = 38000, H: int = 7, D: int = 128) -> list[H3AttnCase]:
    """Return the canonical D0-D3 single-op validation suite for a given sequence length."""
    used_unaligned = S_main - 37 if S_main > 512 else max(1, S_main - 13)
    rect_sq = max(128, (int(S_main * 0.895) // 128) * 128)
    return [
        H3AttnCase(
            name=f"D0_gauss_S{S_main}",
            dist_id="D0",
            B=1, H=H, S_q=S_main, S_kv=S_main, D=D,
            used_len_q=S_main, used_len_kv=S_main, prefix_len=0,
            seed=1001,
            description="Standard N(0,1) Gaussian sanity & tiling baseline",
        ),
        H3AttnCase(
            name=f"D1_outlier_S{S_main}",
            dist_id="D1",
            B=1, H=H, S_q=S_main, S_kv=S_main, D=D,
            used_len_q=S_main, used_len_kv=S_main, prefix_len=0,
            seed=2002,
            description="H3 extreme channel DC outliers (5% channels bias+scale, amax~100-200)",
        ),
        H3AttnCase(
            name=f"D2_multimodal_sink_S{S_main}",
            dist_id="D2",
            B=1, H=H, S_q=S_main, S_kv=S_main, D=D,
            used_len_q=S_main, used_len_kv=S_main,
            prefix_len=min(1536, S_main // 8),
            seed=3003,
            description="H3 multimodal [text|ref|audio|video] with prefix attention sinks + local video correlation",
        ),
        H3AttnCase(
            name=f"D3_pad_poison_S{S_main}",
            dist_id="D3",
            B=1, H=H, S_q=S_main, S_kv=S_main, D=D,
            used_len_q=used_unaligned, used_len_kv=used_unaligned,
            prefix_len=min(1536, S_main // 8),
            seed=4004,
            poison_tail=True,
            description="Non-128/256 aligned used_len + tail [used_len:] poisoned with +/-1e4",
        ),
        H3AttnCase(
            name=f"D3_rect_S{rect_sq}x{S_main}",
            dist_id="D3_rect",
            B=1, H=H, S_q=rect_sq, S_kv=S_main, D=D,
            used_len_q=rect_sq, used_len_kv=S_main,
            prefix_len=min(1536, S_main // 8),
            seed=5005,
            description="Rectangular S_q < S_kv (Reference KV compaction geometry)",
        ),
    ]


def generate_qkv(
    case: H3AttnCase,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
    tail_poison_val: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate deterministic BNSD (B, H, S, D) Q, K, V tensors on CPU then cast/move.

    Generation runs deterministically on CPU in FP32 so CPU/NPU/GPU produce bit-identical inputs.
    """
    g = torch.Generator(device="cpu")
    g.manual_seed(case.seed)

    B, H, Sq, Skv, D = case.B, case.H, case.S_q, case.S_kv, case.D
    q = torch.randn((B, H, Sq, D), generator=g, dtype=torch.float32)
    k = torch.randn((B, H, Skv, D), generator=g, dtype=torch.float32)
    v = torch.randn((B, H, Skv, D), generator=g, dtype=torch.float32)

    if case.dist_id == "D0":
        pass

    elif case.dist_id == "D1":
        # H3 Realistic QK-RMSNorm + Heavy-Tail Channel Outliers:
        # MiniMax-H3 applies QK-RMSNorm (minimax_h3_blocks.py:165), so per-token RMS is ~O(1),
        # while learned gamma & residual streams create 5% outlier channels with strong DC bias
        # and amax ~ 50-120 (keeping logit_std in realistic ~3.0-5.0 range instead of saturated 1-hot).
        n_out = max(4, int(round(D * 0.05)))
        for h in range(H):
            perm = torch.randperm(D, generator=g)
            k_ch = perm[:n_out]
            v_ch = perm[n_out : 2 * n_out]
            q_ch = perm[: n_out // 2]

            # Channel DC offsets mu in [5, 16] + 2.5x-4x std on K (K-Smooth removes DC cleanly!)
            k_sign = torch.where(torch.rand(n_out, generator=g) > 0.5, 1.0, -1.0)
            k_bias = k_sign * (5.0 + 11.0 * torch.rand(n_out, generator=g))
            k_scale = 2.0 + 2.0 * torch.rand(n_out, generator=g)
            k[:, h, :, k_ch] = k[:, h, :, k_ch] * k_scale + k_bias

            # Mild Q channel gamma (aligned with QK-RMSNorm bounded energy)
            q_sign = torch.where(torch.rand(len(q_ch), generator=g) > 0.5, 1.0, -1.0)
            q_bias = q_sign * (1.5 + 3.0 * torch.rand(len(q_ch), generator=g))
            q_scale = 1.5 + 1.5 * torch.rand(len(q_ch), generator=g)
            q[:, h, :, q_ch] = q[:, h, :, q_ch] * q_scale + q_bias

            # Value channel DC bias + heavy tails (V-Smooth removes DC cleanly!)
            v_sign = torch.where(torch.rand(n_out, generator=g) > 0.5, 1.0, -1.0)
            v_bias = v_sign * (5.0 + 15.0 * torch.rand(n_out, generator=g))
            v_scale = 2.5 + 3.5 * torch.rand(n_out, generator=g)
            v[:, h, :, v_ch] = v[:, h, :, v_ch] * v_scale + v_bias

        # Inject sparse token-level spikes (~0.2% tokens) up to amax ~ 60-100 on K/V
        n_spike = max(1, Skv // 500)
        spike_idx = torch.randperm(Skv, generator=g)[:n_spike]
        k[:, :, spike_idx, :2] += 45.0 * (2.0 * torch.rand((B, H, n_spike, 2), generator=g) - 1.0)
        v[:, :, spike_idx, 2:4] += 70.0 * (2.0 * torch.rand((B, H, n_spike, 2), generator=g) - 1.0)

    elif case.dist_id in ("D2", "D3", "D3_rect"):
        # Multimodal packed layout: [text | ref | audio | video]
        # 1) Realistic H3 channel DC offsets across all tokens
        n_out = max(4, int(round(D * 0.05)))
        for h in range(H):
            ch = torch.randperm(D, generator=g)[:n_out]
            bias = (4.0 + 10.0 * torch.rand(n_out, generator=g)) * torch.where(
                torch.rand(n_out, generator=g) > 0.5, 1.0, -1.0
            )
            k[:, h, :, ch] = k[:, h, :, ch] * 2.0 + bias
            v[:, h, :, ch] = v[:, h, :, ch] * 2.0 + 0.8 * bias

        # 2) Video spatial-temporal correlation (structured multi-cluster attention on video region)
        pref = min(case.prefix_len, Skv // 4, Sq // 4)
        if Skv - pref > 64:
            rank = 16
            basis_k = torch.randn((B, H, rank, D), generator=g) / math.sqrt(rank)
            basis_v = torch.randn((B, H, rank, D), generator=g) / math.sqrt(rank)
            t_kv = torch.linspace(0, 12.0 * math.pi, Skv - pref)
            freqs = torch.arange(1, rank + 1, dtype=torch.float32) * 0.37
            coeff_kv = torch.sin(t_kv[:, None] * freqs[None, :]) * 1.15
            k[:, :, pref:, :] = 0.65 * k[:, :, pref:, :] + torch.einsum("sr,bhrd->bhsd", coeff_kv, basis_k)
            v[:, :, pref:, :] = 0.65 * v[:, :, pref:, :] + torch.einsum("sr,bhrd->bhsd", coeff_kv, basis_v)

            t_q = torch.linspace(0, 12.0 * math.pi, Sq - pref)
            coeff_q = torch.sin(t_q[:, None] * freqs[None, :]) * 1.15
            q[:, :, pref:, :] = 0.65 * q[:, :, pref:, :] + torch.einsum("sr,bhrd->bhsd", coeff_q, basis_k)

        # 3) Balanced Prefix Attention Sinks: first 8 tokens take ~25-45% softmax mass,
        # leaving ~55-75% mass on structured video tokens so BOTH sink and video paths are honestly tested!
        if pref >= 16:
            sink_dir = torch.randn((B, H, 1, D), generator=g)
            sink_dir = sink_dir / (sink_dir.norm(dim=-1, keepdim=True) + 1e-6) * math.sqrt(D)
            q = q + 0.42 * sink_dir
            k[:, :, :8, :] = k[:, :, :8, :] * 0.5 + 1.65 * sink_dir
            v[:, :, :8, :] = v[:, :, :8, :] * 2.5

    # Apply tail padding poison for D3 if requested
    if case.poison_tail and case.used_len_kv < Skv:
        pval = 1.0e4 if tail_poison_val is None else float(tail_poison_val)
        k[:, :, case.used_len_kv :, :] = pval
        v[:, :, case.used_len_kv :, :] = -pval
    if case.poison_tail and case.used_len_q < Sq:
        pval = 1.0e4 if tail_poison_val is None else float(tail_poison_val)
        q[:, :, case.used_len_q :, :] = pval

    return (
        q.to(dtype=dtype).to(device=device).contiguous(),
        k.to(dtype=dtype).to(device=device).contiguous(),
        v.to(dtype=dtype).to(device=device).contiguous(),
    )
