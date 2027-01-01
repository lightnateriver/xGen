# Adapted for xGen from SandAI-org/MAGI-2 @ 7d76568. See docs/MAGI2-482B.md for changes.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE in this package.

"""The one process group MAGI-2 runs on.

Every rank of the world is at once a context-parallel rank (it holds an even, contiguous share of the sequence rows
and attends a share of the heads, Ulysses style) and an expert-parallel rank (it holds a share of the MoE heads'
experts). Dense weights are replicated.
"""

from __future__ import annotations

import os
from typing import Callable, TypeVar

import torch
import torch.distributed as dist


def _bind_npu_numa_affinity(local_rank: int) -> None:
    """Pin this rank to its PCIe-local CPU cores (splitting shared NUMA nodes cleanly across sibling NPUs)."""
    if os.environ.get("MAGI2_NUMA_BIND", "0") != "1" or not hasattr(os, "sched_setaffinity"):
        return
    import re
    import subprocess

    try:
        out = subprocess.check_output(["npu-smi", "info", "-t", "topo"], text=True, timeout=10)
    except Exception:
        return
    npu_cpus: dict[int, list[int]] = {}
    for line in out.splitlines():
        m = re.match(r"^\s*NPU(\d+)\s+.*\s(\d+-\d+(?:,\d+-\d+)*)\s*$", line)
        if not m:
            continue
        idx = int(m.group(1))
        cpus: list[int] = []
        for part in m.group(2).split(","):
            lo, hi = (int(x) for x in part.split("-"))
            cpus.extend(range(lo, hi + 1))
        npu_cpus[idx] = cpus
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    dev_ids = [int(x) for x in vis.split(",") if x.strip().isdigit()]
    phys_id = dev_ids[local_rank] if local_rank < len(dev_ids) else local_rank
    if phys_id not in npu_cpus:
        return
    my_pool = npu_cpus[phys_id]
    siblings = sorted(k for k, v in npu_cpus.items() if v == my_pool)
    pos = siblings.index(phys_id)
    chunk = max(1, len(my_pool) // len(siblings))
    chosen = my_pool[pos * chunk : (pos + 1) * chunk if pos + 1 < len(siblings) else len(my_pool)]
    try:
        os.sched_setaffinity(0, set(chosen))
    except OSError:
        return


def init_distributed(kind: str) -> torch.device:
    """Bind LOCAL_RANK before initializing the single sequence/expert parallel group."""
    if kind == "npu":
        import torch_npu  # noqa: F401  Register NPU and HCCL only on the Ascend path.

    backend = {"cuda": "nccl", "npu": "hccl", "cpu": "gloo"}[kind]
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if kind == "npu":
        _bind_npu_numa_affinity(local_rank)
    device = torch.device(kind, local_rank) if kind != "cpu" else torch.device("cpu")
    if kind != "cpu":
        torch.get_device_module(device).set_device(local_rank)
    if "WORLD_SIZE" in os.environ and not dist.is_initialized():
        dist.init_process_group(backend=backend)
        if kind == "npu" and dist.get_world_size() > 1:
            # Warm up HCCL communicator sockets before long checkpoint loads/quantization.
            dist.all_reduce(torch.zeros(1, device=device))
    return device


def world_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def is_main() -> bool:
    return rank() == 0


def barrier() -> None:
    if world_size() > 1:
        dist.barrier()


T = TypeVar("T")


def run_on_main(fn: Callable[[], T], device: torch.device) -> T:
    """Run a host-side step once. All ranks receive the result or fail together."""
    if world_size() == 1:
        return fn()
    box = [None]
    if is_main():
        try:
            box[0] = (None, fn())
        except Exception as exc:
            box[0] = (f"{type(exc).__name__}: {exc}", None)
    dist.broadcast_object_list(box, src=0, device=device)
    error, result = box[0]
    if error:
        raise RuntimeError(f"MAGI-2 rank 0 failed: {error}")
    return result


# ---------------------------------------------------------------------------
# Sequence rows
# ---------------------------------------------------------------------------


def row_range(num_rows: int) -> tuple[int, int]:
    """[start, end) of this rank's contiguous share of ``num_rows`` rows, which must divide by the world size."""
    ws = world_size()
    if num_rows % ws:
        raise ValueError(f"{num_rows} rows do not split evenly over {ws} ranks")
    share = num_rows // ws
    return rank() * share, (rank() + 1) * share


def gather_rows(x: torch.Tensor) -> torch.Tensor:
    """Every rank's rows (its :func:`row_range` share), in rank order."""
    ws = world_size()
    if ws == 1:
        return x
    out = x.new_empty(ws * x.shape[0], *x.shape[1:])
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


def seq_to_head(x: torch.Tensor) -> torch.Tensor:
    """[s, H, ...] (this rank's rows, every head) -> [ws * s, H / ws, ...] (every row, this rank's heads)."""
    ws = world_size()
    if ws == 1:
        return x
    s, h = x.shape[0], x.shape[1] // ws
    send = x.reshape(s, ws, h, *x.shape[2:]).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return recv.reshape(ws * s, h, *x.shape[2:])


def seq_to_head_async(x: torch.Tensor):
    """Non-blocking :func:`seq_to_head`; returns a callable that waits and returns the output tensor."""
    ws = world_size()
    if ws == 1:
        return lambda: x
    s, h = x.shape[0], x.shape[1] // ws
    tail = x.shape[2:]
    send = x.reshape(s, ws, h, *tail).transpose(0, 1).contiguous()
    recv = torch.empty_like(send)
    work = dist.all_to_all_single(recv, send, async_op=True)

    def _finish(_send=send, _recv=recv, _work=work) -> torch.Tensor:
        _work.wait()
        del _send
        return _recv.reshape(ws * s, h, *tail)

    return _finish


def head_to_seq(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`seq_to_head`: [ws * s, h, ...] -> [s, ws * h, ...]."""
    ws = world_size()
    if ws == 1:
        return x
    s = x.shape[0] // ws
    send = x.reshape(ws, s, *x.shape[1:]).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send)
    return recv.transpose(0, 1).reshape(s, ws * x.shape[1], *x.shape[2:])


def head_to_seq_async(x: torch.Tensor):
    """Non-blocking :func:`head_to_seq`; returns a callable that waits and returns the output tensor."""
    ws = world_size()
    if ws == 1:
        return lambda: x
    s = x.shape[0] // ws
    h = x.shape[1]
    tail = x.shape[2:]
    send = x.reshape(ws, s, h, *tail).contiguous()
    recv = torch.empty_like(send)
    work = dist.all_to_all_single(recv, send, async_op=True)

    def _finish(_send=send, _recv=recv, _work=work) -> torch.Tensor:
        _work.wait()
        del _send
        return _recv.transpose(0, 1).reshape(s, ws * h, *tail)

    return _finish
