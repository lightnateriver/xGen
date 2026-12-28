# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""MAGI-2 packed-sequence metadata, Ulysses exchange, and attention dispatch."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .layers import varlen_attention_with_sink
from .parallel import (
    Magi2ParallelGroup,
    scatter_heads_gather_seqlen,
    scatter_seqlen_gather_heads,
)


@dataclass(frozen=True)
class VarlenHandler:
    """Packed-sequence metadata consumed by MAGI-2 attention."""

    cu_seqlens_q: torch.Tensor | None
    cu_seqlens_k: torch.Tensor | None
    max_seqlen_q: int | None = None
    max_seqlen_k: int | None = None
    video_token_counts: tuple[int, ...] | None = None

    def resolved(self, q_tokens: int, k_tokens: int) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        cu_q = (
            torch.tensor([0, q_tokens], device="cpu", dtype=torch.int32)
            if self.cu_seqlens_q is None
            else self.cu_seqlens_q
        )
        cu_k = (
            torch.tensor([0, k_tokens], device="cpu", dtype=torch.int32)
            if self.cu_seqlens_k is None
            else self.cu_seqlens_k
        )
        max_q = self.max_seqlen_q
        max_k = self.max_seqlen_k
        if max_q is None:
            max_q = int(torch.diff(cu_q).max().item()) if cu_q.numel() > 1 else 0
        if max_k is None:
            max_k = int(torch.diff(cu_k).max().item()) if cu_k.numel() > 1 else 0
        return cu_q, cu_k, max_q, max_k


def packed_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen: VarlenHandler,
    *,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
    attn_mode: str = "fia",
    step_index: int = -1,
    bsa_sparsity: float = 0.50,
    bsa_local_radius: int = 1,
    bsa_skip_steps: int = 4,
    bsa_min_seqlen: int = 4096,
) -> torch.Tensor:
    bounds_q, bounds_k, max_q, max_k = varlen.resolved(q.shape[0], k.shape[0])
    return varlen_attention_with_sink(
        q,
        k,
        v,
        cu_seqlens_q=bounds_q,
        cu_seqlens_k=bounds_k,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        softcap=softcap,
        sink=sink,
        attn_mode=attn_mode,
        video_token_counts=varlen.video_token_counts,
        step_index=step_index,
        bsa_sparsity=bsa_sparsity,
        bsa_local_radius=bsa_local_radius,
        bsa_skip_steps=bsa_skip_steps,
        bsa_min_seqlen=bsa_min_seqlen,
    )


def ulysses_packed_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    varlen: VarlenHandler,
    split_sizes: list[int] | torch.Tensor,
    *,
    group: Magi2ParallelGroup,
    softcap: float = -1.0,
    sink: torch.Tensor | None = None,
    attn_mode: str = "fia",
    step_index: int = -1,
    bsa_sparsity: float = 0.50,
    bsa_local_radius: int = 1,
    bsa_skip_steps: int = 4,
    bsa_min_seqlen: int = 4096,
) -> torch.Tensor:
    if isinstance(split_sizes, torch.Tensor):
        split_sizes = [int(x) for x in split_sizes.detach().cpu().tolist()]
    if group.world_size > 1:
        q, k, v = scatter_heads_gather_seqlen((q, k, v), split_sizes, group)
        if sink is not None:
            if sink.shape[-1] % group.world_size:
                raise ValueError("attention sink heads must divide across Ulysses ranks")
            sink = torch.chunk(sink, group.world_size, dim=-1)[group.rank].contiguous()
    output = packed_attention_with_sink(
        q,
        k,
        v,
        varlen,
        softcap=softcap,
        sink=sink,
        attn_mode=attn_mode,
        step_index=step_index,
        bsa_sparsity=bsa_sparsity,
        bsa_local_radius=bsa_local_radius,
        bsa_skip_steps=bsa_skip_steps,
        bsa_min_seqlen=bsa_min_seqlen,
    )
    if group.world_size > 1:
        output = scatter_seqlen_gather_heads(output.contiguous(), split_sizes, group)
    return output
