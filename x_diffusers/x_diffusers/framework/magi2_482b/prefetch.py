"""xGen two-slot streaming over the identically shaped, rank-local MoE blocks."""

from contextlib import nullcontext
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import torch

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


@lru_cache(maxsize=1)
def _prefetch_class():
    # A source checkout can use the shared file without importing x_base's unrelated
    # FSDP, video and legacy Transformers dependencies into the Qwen environment.
    project = Path(__file__).resolve().parents[3]
    shared = project.parent / "x_base/x_base/infinite_vram/block_prefetch.py"
    if project.name == "x_diffusers" and shared.is_file():
        spec = spec_from_file_location("xgen_block_prefetch", shared)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.BlockPrefetch
    from x_base.infinite_vram.block_prefetch import BlockPrefetch
    return BlockPrefetch


def prefetch_layout(model, *, expert_shards=1):
    """Use expert_shards > 1 only when inspecting a full, unsharded meta model."""
    layers = model.block.layers
    indices = [i for i, layer in enumerate(layers) if isinstance(layer.mlp, MoELayer)]
    if not indices or indices != sorted(model.config.moe_config.moe_layers):
        raise ValueError("Invalid MAGI-2 MoE layer list")
    dense = [i for i in range(len(layers)) if i not in indices]
    resident = [model.pre_adapter, model.post_adapter, *(layers[i] for i in dense)]
    fixed = sum(t.nbytes for m in resident for t in m.state_dict().values())
    slot = sum(t.nbytes // expert_shards if name.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down"))
               else t.nbytes for name, t in layers[indices[0]].state_dict().items())
    return dict(dense_layers=dense, moe_layers=indices, fixed_bytes=fixed, slot_bytes=slot,
                weight_bytes=fixed + 2 * slot, host_staging_bytes=2 * slot, bytes_per_step=len(indices) * slot)


def install_prefetch(model, device, *, pin_memory=True):
    if model.prefetch is not None:
        raise RuntimeError("BlockPrefetch already installed")
    plan = prefetch_layout(model)
    dense, indices = plan["dense_layers"], plan["moe_layers"]
    slot, required = plan["slot_bytes"], plan["weight_bytes"]
    layers = model.block.layers
    streamed = [layers[i] for i in indices]
    BlockPrefetch = _prefetch_class()
    if device.type != "cpu" and torch.get_device_module(device).mem_get_info(device)[0] < required:
        raise RuntimeError(f"BlockPrefetch weights alone need {required / 2**30:.3f} GiB on {device}")
    for module in [model.pre_adapter, model.post_adapter, *(layers[i] for i in dense)]:
        module.to(device)
    for layer in streamed:
        layer.mlp.moe_mlp.use_grouped_experts = device.type == "npu"
    model.prefetch = BlockPrefetch(_LocalWeights(device.type), streamed, pin_memory=pin_memory)
    print(f"[magi2] rank={parallel.rank()} device={device} resident={dense} streamed={len(indices)} "
          f"slots=2 slot_bytes={slot} weight_bytes={required} pinned={pin_memory and device.type != 'cpu'}",
          flush=True)
