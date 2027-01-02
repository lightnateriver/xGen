"""xGen two-slot streaming over the identically shaped, rank-local MoE blocks.

On Ascend NPU, supports:
- Direct H2D streaming (eliminates the redundant pageable->pinned CPU double-copy
  that previously cost ~37s/step across 8 ranks on 910B3);
- Auto-budgeted HBM residency for extra MoE layers (with cross-rank MIN sync so
  every rank keeps the exact same subset resident, safely under HBM headroom).
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import functools
import os
from pathlib import Path

import torch
import torch.distributed as dist

from . import parallel
from .magi2 import MoELayer


class _LocalWeights:
    # Keep detached views of the immutable mapped weights, including router buffers.
    # BlockPrefetch rebinds tensor.data during forward, so saving the tensor itself
    # as the master would erase the original CPU storage.
    def __init__(self, backend):
        self.backend = backend
        self.metrics = self

    @staticmethod
    def span(*args, **kwargs):
        return nullcontext()

    host_span = span

    @staticmethod
    def subset(block):
        tensors = [*block.parameters(), *block.buffers()]
        if any(t.device.type != "cpu" for t in tensors):
            raise ValueError("MoE weights must be CPU-backed before installing BlockPrefetch")
        return [(t, t.detach()) for t in tensors]


class DirectBlockPrefetch:
    """Two-slot async direct H2D prefetch without redundant CPU->pinned double-copy."""

    def __init__(self, holder, blocks, *, prefault_small_mb: float = 64.0):
        self.holder = holder
        self.metrics = holder.metrics
        raw_entries = [holder.subset(block) for block in blocks]
        # Ensure contiguous NUMA-local host masters for fast direct ACLRT async DMA.
        self.entries = []
        small_bytes = int(prefault_small_mb * 1024 * 1024)
        prefault = os.environ.get("MAGI2_PREFAULT_HOST", "1") != "0"
        for block_entries in raw_entries:
            fixed = []
            for tensor, master in block_entries:
                if not master.is_contiguous():
                    master = master.contiguous()
                    tensor.data = master
                elif prefault and master.nbytes <= small_bytes:
                    # Clone small file-backed mmap tensors into NUMA-local RAM once.
                    master = master.clone()
                    tensor.data = master
                fixed.append((tensor, master))
            self.entries.append(fixed)
        layout = lambda entries: [(tuple(m.shape), m.dtype) for _, m in entries]
        if any(layout(entries) != layout(self.entries[0]) for entries in self.entries):
            raise ValueError("Two-slot prefetch requires matching transformer block layouts")
        self.accelerator = getattr(torch, holder.backend)
        self.device = self.accelerator.current_device()
        self.stream = self.accelerator.Stream(device=self.device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi2-direct-h2d")
        self.host = []  # Unused (zero CPU staging copy)
        self.buffers = None
        self.done = [None, None]
        self.futures = {}
        self.loads = 0
        self.loaded_bytes = 0
        self._originals = []
        for index, block in enumerate(blocks):
            forward = block.forward
            self._originals.append((block, forward))

            @functools.wraps(forward)
            def run(*args, _index=index, _forward=forward, **kwargs):
                return self.run(_index, _forward, args, kwargs)

            block.forward = run

    @torch.inference_mode()
    def _load(self, index):
        self.accelerator.set_device(self.device)
        slot = index % 2
        if self.done[slot] is not None:
            self.done[slot].synchronize()
        entries = self.entries[index]
        size = sum(m.numel() * m.element_size() for _, m in entries)
        with self.accelerator.stream(self.stream):
            for target, (_, master) in zip(self.buffers[slot], entries):
                target.copy_(master, non_blocking=True)
            ready = self.accelerator.Event()
            ready.record(self.stream)
        self.loads += 1
        self.loaded_bytes += size
        return ready

    def begin_step(self):
        if self.buffers is None:
            self.buffers = [
                [torch.empty_like(m, device=self.holder.backend) for _, m in self.entries[0]]
                for _ in range(2)
            ]
        if self.futures:
            raise RuntimeError("Previous prefetch step was not drained")
        self.futures[0] = self.executor.submit(self._load, 0)

    def run(self, index, forward, args, kwargs):
        slot = index % 2
        ready = self.futures.pop(index).result()
        self.accelerator.current_stream().wait_event(ready)
        for (tensor, _), buffer in zip(self.entries[index], self.buffers[slot]):
            tensor.data = buffer
        if index + 1 < len(self.entries):
            self.futures[index + 1] = self.executor.submit(self._load, index + 1)
        try:
            return forward(*args, **kwargs)
        finally:
            done = self.accelerator.Event()
            done.record()
            self.done[slot] = done
            for tensor, master in self.entries[index]:
                tensor.data = master

    def end_step(self):
        try:
            for future in self.futures.values():
                future.result().synchronize()
        finally:
            self.futures.clear()
            for event in self.done:
                if event is not None:
                    event.synchronize()

    def release(self):
        self.end_step()
        self.buffers = None
        self.done = [None, None]

    def close(self):
        try:
            self.release()
        finally:
            self.executor.shutdown(wait=True)
            for block, forward in self._originals:
                block.forward = forward
            self._originals.clear()
            self.host.clear()


class _PinnedBlockPrefetch:
    """Self-contained two-slot host-staged prefetch (CPU tests & non-direct fallback)."""

    def __init__(self, holder, blocks, *, pin_memory=True):
        self.holder = holder
        self.metrics = holder.metrics
        self.entries = [holder.subset(block) for block in blocks]
        layout = lambda entries: [(tuple(m.shape), m.dtype) for _, m in entries]
        if any(layout(entries) != layout(self.entries[0]) for entries in self.entries):
            raise ValueError("Two-slot prefetch requires matching transformer block layouts")
        self.accelerator = getattr(torch, holder.backend)
        self.device = self.accelerator.current_device()
        cpu = holder.backend == "cpu"
        self.stream = self.accelerator.Stream() if cpu else self.accelerator.Stream(device=self.device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="magi2-h2d")
        self.host = [
            [torch.empty_like(m, device="cpu", pin_memory=pin_memory and not cpu) for _, m in self.entries[0]]
            for _ in range(2)
        ]
        self.buffers = None
        self.done = [None, None]
        self.futures = {}
        self.loads = 0
        self.loaded_bytes = 0
        self._originals = []
        for index, block in enumerate(blocks):
            forward = block.forward
            self._originals.append((block, forward))

            @functools.wraps(forward)
            def run(*args, _index=index, _forward=forward, **kwargs):
                return self.run(_index, _forward, args, kwargs)

            block.forward = run

    @torch.inference_mode()
    def _load(self, index):
        self.accelerator.set_device(self.device)
        slot = index % 2
        if self.done[slot] is not None:
            self.done[slot].synchronize()
        entries = self.entries[index]
        size = sum(m.numel() * m.element_size() for _, m in entries)
        for source, (_, master) in zip(self.host[slot], entries):
            source.copy_(master)
        with self.accelerator.stream(self.stream):
            for target, source in zip(self.buffers[slot], self.host[slot]):
                target.copy_(source, non_blocking=True)
            ready = self.accelerator.Event()
            ready.record(self.stream)
        self.loads += 1
        self.loaded_bytes += size
        return ready

    def begin_step(self):
        if self.buffers is None:
            self.buffers = [
                [torch.empty_like(m, device=self.holder.backend) for _, m in self.entries[0]]
                for _ in range(2)
            ]
        if self.futures:
            raise RuntimeError("Previous prefetch step was not drained")
        self.futures[0] = self.executor.submit(self._load, 0)

    def run(self, index, forward, args, kwargs):
        slot = index % 2
        ready = self.futures.pop(index).result()
        self.accelerator.current_stream().wait_event(ready)
        for (tensor, _), buffer in zip(self.entries[index], self.buffers[slot]):
            tensor.data = buffer
        if index + 1 < len(self.entries):
            self.futures[index + 1] = self.executor.submit(self._load, index + 1)
        try:
            return forward(*args, **kwargs)
        finally:
            done = self.accelerator.Event()
            done.record()
            self.done[slot] = done
            for tensor, master in self.entries[index]:
                tensor.data = master

    def end_step(self):
        try:
            for future in self.futures.values():
                future.result().synchronize()
        finally:
            self.futures.clear()
            for event in self.done:
                if event is not None:
                    event.synchronize()

    def release(self):
        self.end_step()
        self.buffers = None
        self.done = [None, None]

    def close(self):
        try:
            self.release()
        finally:
            self.executor.shutdown(wait=True)
            for block, forward in self._originals:
                block.forward = forward
            self._originals.clear()
            self.host.clear()


def prefetch_layout(model, *, expert_shards=1):
    """Use expert_shards > 1 only when inspecting a full, unsharded meta model."""
    layers = model.block.layers
    indices = [i for i, layer in enumerate(layers) if isinstance(layer.mlp, MoELayer)]
    if not indices or indices != sorted(model.config.moe_config.moe_layers):
        raise ValueError("Invalid MAGI-2 MoE layer list")
    dense = [i for i in range(len(layers)) if i not in indices]
    resident = [model.pre_adapter, model.post_adapter, *(layers[i] for i in dense)]
    fixed = sum(t.nbytes for m in resident for t in m.state_dict().values())
    slot = sum(
        t.nbytes // expert_shards if name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down"))
        else t.nbytes for name, t in layers[indices[0]].state_dict().items()
    )
    return dict(
        dense_layers=dense,
        moe_layers=indices,
        fixed_bytes=fixed,
        slot_bytes=slot,
        weight_bytes=fixed + 2 * slot,
        host_staging_bytes=2 * slot,
        bytes_per_step=len(indices) * slot,
    )


def _choose_resident_moe_count(device: torch.device, slot_bytes: int, total_moe: int) -> int:
    """Choose how many MoE layers to keep permanently resident on HBM (synchronized across ranks)."""
    if device.type == "cpu" or total_moe <= 0:
        return 0
    spec = os.environ.get("MAGI2_RESIDENT_MOE_LAYERS", "auto" if device.type == "npu" else "0").strip().lower()
    if spec in ("0", "none", "false", "off"):
        return 0
    if spec != "auto":
        return max(0, min(total_moe, int(spec)))
    free_bytes, _ = torch.get_device_module(device).mem_get_info(device)
    reserve_bytes = int(float(os.environ.get("MAGI2_HBM_RESERVE_GIB", "22.0")) * (2**30))
    # First check if ALL MoE layers fit with zero prefetch slots!
    if free_bytes - reserve_bytes >= total_moe * slot_bytes:
        local_n = total_moe
    else:
        avail = free_bytes - reserve_bytes - 2 * slot_bytes
        local_n = max(0, min(total_moe - 1, avail // slot_bytes)) if avail > 0 else 0
    if parallel.world_size() > 1 and dist.is_initialized():
        t = torch.tensor([local_n], dtype=torch.int64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item())
    return int(local_n)


def install_prefetch(model, device, *, pin_memory=True):
    if model.prefetch is not None:
        raise RuntimeError("BlockPrefetch already installed")
    plan = prefetch_layout(model)
    dense, indices = plan["dense_layers"], plan["moe_layers"]
    slot, required = plan["slot_bytes"], plan["weight_bytes"]
    layers = model.block.layers
    if device.type != "cpu" and torch.get_device_module(device).mem_get_info(device)[0] < required:
        raise RuntimeError(f"BlockPrefetch weights alone need {required / 2**30:.3f} GiB on {device}")
    for module in [model.pre_adapter, model.post_adapter, *(layers[i] for i in dense)]:
        module.to(device)
    for i in indices:
        layers[i].mlp.moe_mlp.use_grouped_experts = device.type == "npu"

    n_resident_moe = _choose_resident_moe_count(device, slot, len(indices))
    resident_moe = indices[:n_resident_moe]
    streamed_indices = indices[n_resident_moe:]
    for i in resident_moe:
        layers[i].to(device)
    if device.type == "npu":
        from .quant import finalize_resident_nz

        finalize_resident_nz([layers[i] for i in dense + resident_moe])

    all_resident = sorted(dense + resident_moe)
    if not streamed_indices:
        model.prefetch = None
        print(
            f"[magi2] rank={parallel.rank()} device={device} resident_all={len(all_resident)} "
            f"streamed=0 slots=0 weight_bytes={plan['fixed_bytes'] + len(resident_moe) * slot}",
            flush=True,
        )
        return

    streamed = [layers[i] for i in streamed_indices]
    use_direct = device.type == "npu" and os.environ.get("MAGI2_DIRECT_H2D", "1") != "0"
    if use_direct:
        model.prefetch = DirectBlockPrefetch(_LocalWeights(device.type), streamed)
    else:
        model.prefetch = _PinnedBlockPrefetch(_LocalWeights(device.type), streamed, pin_memory=pin_memory)
    actual_weight_bytes = plan["fixed_bytes"] + (len(resident_moe) + 2) * slot
    print(
        f"[magi2] rank={parallel.rank()} device={device} resident={len(all_resident)} "
        f"(dense={dense}, moe={len(resident_moe)}) streamed={len(streamed_indices)} "
        f"slots=2 slot_bytes={slot} weight_bytes={actual_weight_bytes} "
        f"direct_h2d={use_direct} pinned={(not use_direct) and pin_memory and device.type != 'cpu'}",
        flush=True,
    )
