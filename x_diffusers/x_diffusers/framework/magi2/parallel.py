# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
"""Isolated distributed topology & collectives for MAGI-2 on 8x Ascend 950 DT.

Uses ``x_base.sequence_parallelism.mesh.ProcessGroupMesh`` locally without
mutating any global xGen process-group singletons.

Recommended 8x Ascend 950 DT (96 GiB, dual 4-NPU UB domains 0-3 / 4-7) layouts:
  * Primary:   CFG=2 x SP=4 (TP=1) -> 3 MoE heads (768 experts <= 1024) per rank,
               each CFG branch stays strictly inside one 4-NPU UB domain.
  * 4-card:    CFG=1 x SP=4 (TP=1) -> exact match to vLLM-Omni NPU recipe.
  * Alternate: CFG=1 x TP=4 x SP=2 -> 3 MoE heads via TP, ~53 GiB DiT/card.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.distributed as dist

from .configuration import MAGI2_PREVIEW_CONFIG, Magi2PreviewConfig, Magi2RuntimeConfig
from .runtime_950 import is_ascend_950, magi2_device_type

logger = logging.getLogger("xgen.magi2.parallel")

# Ascend CANN npu_grouped_matmul hard limit on flattened expert groups per rank.
ASCEND_GROUPED_MATMUL_MAX_EXPERTS = 1024


@dataclass(frozen=True)
class Magi2ParallelGroup:
    """Minimal process-group handle consumed by MAGI-2 layers."""

    group: dist.ProcessGroup | None
    world_size: int
    rank: int
    ranks: tuple[int, ...] = (0,)
    replicated_sequence: bool = False


@dataclass
class Magi2ParallelContext:
    """Request/pipeline-scoped process groups (zero global singleton mutation)."""

    world_size: int
    global_rank: int
    cfg_group: Magi2ParallelGroup
    sp_group: Magi2ParallelGroup
    tp_group: Magi2ParallelGroup
    ep_group: Magi2ParallelGroup
    replica_group: Magi2ParallelGroup
    text_encoder_tp_group: Magi2ParallelGroup
    vae_group: Magi2ParallelGroup

    @classmethod
    def single_rank(cls) -> Magi2ParallelContext:
        local = Magi2ParallelGroup(None, 1, 0, (0,), False)
        local_rep = Magi2ParallelGroup(None, 1, 0, (0,), True)
        return cls(
            world_size=1,
            global_rank=0,
            cfg_group=local,
            sp_group=local,
            tp_group=local_rep,
            ep_group=local,
            replica_group=local,
            text_encoder_tp_group=local_rep,
            vae_group=local,
        )


def validate_magi2_topology(
    runtime: Magi2RuntimeConfig,
    model_cfg: Magi2PreviewConfig = MAGI2_PREVIEW_CONFIG,
    *,
    world_size: int | None = None,
) -> None:
    """Validate MAGI-2 topology against model divisibility and 950 DT hardware limits."""
    cfg_size = int(runtime.cfg_parallel_size)
    sp_size = int(runtime.ulysses_degree)
    tp_size = int(runtime.tensor_parallel_size)
    te_tp_size = int(runtime.text_encoder_tp_size)

    if cfg_size not in (1, 2):
        raise ValueError(f"MAGI-2 has two CFG branches; cfg_parallel_size must be 1 or 2, got {cfg_size}")
    if sp_size < 1 or tp_size < 1 or te_tp_size < 1:
        raise ValueError("Parallel sizes must be positive integers")

    configured_world = cfg_size * sp_size * tp_size
    if world_size is None:
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else configured_world
    if world_size != configured_world:
        raise ValueError(
            f"MAGI-2 topology mismatch: CFG({cfg_size}) * SP({sp_size}) * TP({tp_size}) = "
            f"{configured_world} != world_size({world_size})"
        )

    if te_tp_size > world_size or world_size % te_tp_size != 0:
        raise ValueError(f"text_encoder_tp_size={te_tp_size} must divide world_size={world_size}")

    attn_shards = tp_size * sp_size
    if model_cfg.num_heads_q % attn_shards != 0:
        raise ValueError(
            f"MAGI-2 num_heads_q ({model_cfg.num_heads_q}) must divide TP({tp_size}) * SP({sp_size})"
        )
    if model_cfg.num_heads_kv % attn_shards != 0:
        raise ValueError(
            f"MAGI-2 num_heads_kv ({model_cfg.num_heads_kv}) must divide TP({tp_size}) * SP({sp_size})"
        )

    tp_dims = {
        "hidden_size": model_cfg.hidden_size,
        "dense_intermediate_size": model_cfg.dense_intermediate_size,
        "moe_num_heads": model_cfg.moe.num_heads,
        "shared_expert_intermediate_size": model_cfg.moe.shared_expert_intermediate_size,
        "modality_shared_expert_intermediate_size": model_cfg.moe.modality_shared_expert_intermediate_size,
    }
    bad_tp = [name for name, val in tp_dims.items() if val % tp_size != 0]
    if bad_tp:
        raise ValueError(f"tensor_parallel_size={tp_size} does not divide: {', '.join(bad_tp)}")

    # MoE-head EP axis: TP when TP > 1, otherwise SP.
    ep_size = tp_size if tp_size > 1 else sp_size
    if model_cfg.moe.num_heads % ep_size != 0 and not runtime.allow_unsupported_topology:
        raise ValueError(
            f"MAGI-2 has {model_cfg.moe.num_heads} MoE heads which is not divisible by EP={ep_size} "
            f"(TP={tp_size}, SP={sp_size}). On 8x Ascend 950 DT use CFG=2 x SP=4 (or TP=4 x SP=2)."
        )

    local_moe_heads = (model_cfg.moe.num_heads + ep_size - 1) // ep_size
    local_flat_experts = local_moe_heads * model_cfg.moe.num_experts
    if magi2_device_type() == "npu" and local_flat_experts > ASCEND_GROUPED_MATMUL_MAX_EXPERTS:
        raise ValueError(
            f"Ascend npu_grouped_matmul supports at most {ASCEND_GROUPED_MATMUL_MAX_EXPERTS} local "
            f"expert groups, but got {local_moe_heads} heads x {model_cfg.moe.num_experts} experts = "
            f"{local_flat_experts} (EP={ep_size}). Use EP >= 4 (e.g. CFG=2 x SP=4 or SP=4 or TP=4 x SP=2)."
        )

    if is_ascend_950() and world_size == 8 and cfg_size == 1 and tp_size == 1 and sp_size == 8:
        logger.warning(
            "SP=8 on 8x Ascend 950 DT leaves 2 ranks idle in MoE (12 heads padded to 16) and crosses "
            "dual 4-NPU UB domains; prefer CFG=2 x SP=4."
        )


def build_magi2_parallel_context(
    runtime: Magi2RuntimeConfig,
    model_cfg: Magi2PreviewConfig = MAGI2_PREVIEW_CONFIG,
) -> Magi2ParallelContext:
    """Create isolated MAGI-2 process groups using x_base's ProcessGroupMesh."""
    if not dist.is_available() or not dist.is_initialized():
        validate_magi2_topology(runtime, model_cfg, world_size=1)
        return Magi2ParallelContext.single_rank()

    world_size = dist.get_world_size()
    global_rank = dist.get_rank()
    validate_magi2_topology(runtime, model_cfg, world_size=world_size)

    cfg_size = int(runtime.cfg_parallel_size)
    sp_size = int(runtime.ulysses_degree)
    tp_size = int(runtime.tensor_parallel_size)
    te_tp_size = int(runtime.text_encoder_tp_size)

    # 3D mesh: (cfg, sp, tp) so contiguous ranks (0..3 and 4..7 under CFG=2 x SP=4)
    # map 1:1 to Ascend 950 DT's dual 4-NPU UB domains!
    from x_base.sequence_parallelism.mesh import ProcessGroupMesh

    mesh = ProcessGroupMesh(cfg_size, sp_size, tp_size)

    def _wrap(axis: int, *, replicated_sequence: bool = False) -> Magi2ParallelGroup:
        size = mesh.shape[axis]
        if size == 1:
            return Magi2ParallelGroup(None, 1, 0, (global_rank,), replicated_sequence)
        pg = mesh.get_group_along_axis(axis)
        ranks = tuple(dist.get_process_group_ranks(pg))
        return Magi2ParallelGroup(
            group=pg,
            world_size=size,
            rank=dist.get_rank(pg),
            ranks=ranks,
            replicated_sequence=replicated_sequence,
        )

    cfg_group = _wrap(0, replicated_sequence=False)
    sp_group = _wrap(1, replicated_sequence=False)
    tp_group = _wrap(2, replicated_sequence=True)
    ep_group = tp_group if tp_size > 1 else sp_group

    # Complete replica group (all ranks executing one request).
    world_ranks = tuple(range(world_size))
    replica_group = Magi2ParallelGroup(
        group=dist.group.WORLD if world_size > 1 else None,
        world_size=world_size,
        rank=global_rank,
        ranks=world_ranks,
        replicated_sequence=False,
    )

    # Text encoder TP group: either whole world (te_tp == world_size) or sub-mesh.
    if te_tp_size == 1:
        te_group = Magi2ParallelGroup(None, 1, 0, (global_rank,), True)
    elif te_tp_size == world_size:
        te_group = Magi2ParallelGroup(dist.group.WORLD, world_size, global_rank, world_ranks, True)
    else:
        te_mesh = ProcessGroupMesh(world_size // te_tp_size, te_tp_size)
        te_pg = te_mesh.get_group_along_axis(1)
        te_ranks = tuple(dist.get_process_group_ranks(te_pg))
        te_group = Magi2ParallelGroup(
            group=te_pg,
            world_size=te_tp_size,
            rank=dist.get_rank(te_pg),
            ranks=te_ranks,
            replicated_sequence=True,
        )

    vae_group = replica_group if runtime.vae_parallel and world_size > 1 else Magi2ParallelGroup(
        None, 1, 0, (global_rank,), False
    )

    return Magi2ParallelContext(
        world_size=world_size,
        global_rank=global_rank,
        cfg_group=cfg_group,
        sp_group=sp_group,
        tp_group=tp_group,
        ep_group=ep_group,
        replica_group=replica_group,
        text_encoder_tp_group=te_group,
        vae_group=vae_group,
    )


def balanced_split_sizes(length: int, world_size: int) -> list[int]:
    """Split ``length`` contiguously, putting one extra token on early ranks."""
    if length < 0:
        raise ValueError(f"length must be non-negative, got {length}")
    if world_size < 1:
        raise ValueError(f"world_size must be positive, got {world_size}")
    base, remainder = divmod(length, world_size)
    return [base + int(rank < remainder) for rank in range(world_size)]


def shard_sequence(
    tensor: torch.Tensor,
    group: Magi2ParallelGroup,
    split_sizes: list[int] | None = None,
) -> tuple[torch.Tensor, list[int]]:
    split_sizes = split_sizes or balanced_split_sizes(tensor.shape[0], group.world_size)
    if len(split_sizes) != group.world_size or sum(split_sizes) != tensor.shape[0]:
        raise ValueError(
            f"split_sizes={split_sizes} do not partition sequence length "
            f"{tensor.shape[0]} across {group.world_size} ranks"
        )
    if group.world_size == 1:
        return tensor, split_sizes
    start = sum(split_sizes[: group.rank])
    return tensor.narrow(0, start, split_sizes[group.rank]).contiguous(), split_sizes


def gather_sequence(
    tensor: torch.Tensor,
    split_sizes: list[int],
    group: Magi2ParallelGroup,
) -> torch.Tensor:
    if group.world_size == 1:
        return tensor
    if len(split_sizes) != group.world_size:
        raise ValueError("split_sizes length must equal Ulysses world size")
    if tensor.shape[0] != split_sizes[group.rank]:
        raise ValueError(f"rank {group.rank} owns {tensor.shape[0]} tokens, expected {split_sizes[group.rank]}")
    output_shape = (sum(split_sizes), *tensor.shape[1:])
    output = torch.empty(output_shape, dtype=tensor.dtype, device=tensor.device)
    chunks = list(torch.split(output, split_sizes, dim=0))
    dist.all_gather(chunks, tensor.contiguous(), group=group.group)
    return output


def scatter_seqlen_gather_heads(
    tensor: torch.Tensor,
    split_sizes: list[int],
    group: Magi2ParallelGroup,
) -> torch.Tensor:
    """Ulysses ``[sum(S_r), H, D] -> [S_rank, world*H, D]`` exchange."""
    if group.world_size == 1:
        return tensor
    if tensor.ndim != 3 or not tensor.is_contiguous():
        raise ValueError("Ulysses attention output must be contiguous [S,H,D]")
    local_tokens = split_sizes[group.rank]
    output = torch.empty(
        (group.world_size * local_tokens, tensor.shape[1], tensor.shape[2]),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    dist.all_to_all_single(
        output,
        tensor,
        output_split_sizes=[local_tokens] * group.world_size,
        input_split_sizes=split_sizes,
        group=group.group,
    )
    return (
        output.view(group.world_size, local_tokens, tensor.shape[1], tensor.shape[2])
        .permute(1, 0, 2, 3)
        .reshape(local_tokens, group.world_size * tensor.shape[1], tensor.shape[2])
    )


def scatter_heads_gather_seqlen(
    tensors: Iterable[torch.Tensor],
    split_sizes: list[int],
    group: Magi2ParallelGroup,
) -> list[torch.Tensor]:
    """Batched Q/K/V Ulysses exchange in one fused ``all_to_all_single``."""
    tensors = list(tensors)
    if group.world_size == 1 or not tensors:
        return tensors
    local_tokens = split_sizes[group.rank]
    reshaped: list[torch.Tensor] = []
    local_head_counts: list[int] = []
    head_dim = tensors[0].shape[-1]
    for tensor in tensors:
        if tensor.ndim != 3 or tensor.shape[0] != local_tokens:
            raise ValueError("all Ulysses inputs must be [local_tokens, heads, dim]")
        if tensor.shape[-1] != head_dim or tensor.shape[1] % group.world_size:
            raise ValueError("attention heads must divide evenly across Ulysses ranks")
        local_heads = tensor.shape[1] // group.world_size
        local_head_counts.append(local_heads)
        reshaped.append(
            tensor.view(local_tokens, group.world_size, local_heads, head_dim)
            .permute(1, 0, 2, 3)
            .reshape(group.world_size * local_tokens, local_heads, head_dim)
        )
    fused = torch.cat(reshaped, dim=1).contiguous()
    output = torch.empty(
        (sum(split_sizes), fused.shape[1], head_dim),
        dtype=fused.dtype,
        device=fused.device,
    )
    dist.all_to_all_single(
        output,
        fused,
        output_split_sizes=split_sizes,
        input_split_sizes=[local_tokens] * group.world_size,
        group=group.group,
    )
    return list(torch.split(output, local_head_counts, dim=1))


def ep_dispatch(
    tensor: torch.Tensor,
    group: Magi2ParallelGroup,
    sequence_split_sizes: list[int] | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """Dispatch ``[S_local, H, D] -> [S_global, H_local, D]`` across MoE-head EP ranks."""
    if group.world_size == 1:
        return tensor, [tensor.shape[0]]
    if tensor.ndim != 3 or tensor.shape[1] % group.world_size:
        raise ValueError("MoE head count must divide by EP size")
    sequence, heads, dim = tensor.shape
    local_heads = heads // group.world_size
    if sequence_split_sizes is None:
        local_size = torch.tensor([sequence], dtype=torch.int64, device=tensor.device)
        gathered_sizes = [torch.empty_like(local_size) for _ in range(group.world_size)]
        dist.all_gather(gathered_sizes, local_size, group=group.group)
        sequence_split_sizes = [int(size.item()) for size in gathered_sizes]
    send = tensor.contiguous().view(sequence, group.world_size, local_heads, dim).permute(1, 0, 2, 3).contiguous()
    output = torch.empty(
        (sum(sequence_split_sizes), local_heads, dim),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    row_width = local_heads * dim
    dist.all_to_all_single(
        output.view(-1),
        send.view(-1),
        output_split_sizes=[size * row_width for size in sequence_split_sizes],
        input_split_sizes=[sequence * row_width] * group.world_size,
        group=group.group,
    )
    return output, sequence_split_sizes


def ep_undispatch(
    tensor: torch.Tensor,
    group: Magi2ParallelGroup,
    sequence_split_sizes: list[int],
) -> torch.Tensor:
    """Undo :func:`ep_dispatch` and restore ``[S_local, H, D]``."""
    if group.world_size == 1:
        return tensor
    sequence = sequence_split_sizes[group.rank]
    local_heads, dim = tensor.shape[1:]
    send = tensor.contiguous()
    output = torch.empty(
        (group.world_size, sequence, local_heads, dim),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    row_width = local_heads * dim
    dist.all_to_all_single(
        output.view(-1),
        send.view(-1),
        output_split_sizes=[sequence * row_width] * group.world_size,
        input_split_sizes=[size * row_width for size in sequence_split_sizes],
        group=group.group,
    )
    return output.permute(1, 0, 2, 3).contiguous().view(sequence, group.world_size * local_heads, dim)


class Magi2SequenceDispatcher:
    """Request-scoped sequence sharder enforcing consistent token splits."""

    def __init__(self, group: Magi2ParallelGroup) -> None:
        self.group = group
        self.split_sizes: list[int] | None = None

    def dispatch(self, tensor: torch.Tensor) -> torch.Tensor:
        split_sizes = balanced_split_sizes(tensor.shape[0], self.group.world_size)
        if self.split_sizes is not None and split_sizes != self.split_sizes:
            raise ValueError(f"inconsistent packed sequence split: {split_sizes} vs {self.split_sizes}")
        self.split_sizes = split_sizes
        return shard_sequence(tensor, self.group, split_sizes)[0]

    def undispatch(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.split_sizes is None:
            raise RuntimeError("dispatch must be called before undispatch")
        out = gather_sequence(tensor, self.split_sizes, self.group)
        self.split_sizes = None
        return out
