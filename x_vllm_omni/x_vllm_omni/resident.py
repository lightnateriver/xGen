"""Resident execution for the immutable H3 Base NPU SP8 server.

Keep Omni's CPU masters and lifecycle. Only the wide BF16 AdaLN projections
and the two prepacked INT8 linears per block are excluded from DLO's slab.
"""
from contextlib import contextmanager
from dataclasses import replace
import logging
import os
import time

import torch
from torch import nn
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
    MINIMAX_H3_AUDIO_REF_COND_TIMESTEP, MINIMAX_H3_IMGVID_COND_TIMESTEP,
)
from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy, resolve_offload
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager

LOG = logging.getLogger("vllm_omni.xgen")
NZ = 29
GIB = 1024**3
INT8_METHODS = {"NPUInt8OnlineLinearMethod", "NPUInt8LinearMethod"}


@contextmanager
def timed(state, name):
    """Synchronous stage diagnostics only when the host profiler is enabled."""
    if state is None or not state.profiling:
        yield
        return
    torch.npu.synchronize()
    start = time.monotonic()
    yield
    torch.npu.synchronize()
    state.seconds[name] += time.monotonic() - start


@contextmanager
def internal_format():
    # torch_npu 2.13 exposes a write-only descriptor on npu.config.
    previous = getattr(torch.npu.config, "allow_internal_format", None)
    if previous is None:
        import torch_npu
        previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") in (b"enable", "enable")
    try:
        torch.npu.config.allow_internal_format = True
        yield
    finally:
        torch.npu.config.allow_internal_format = previous


def enable_residency(pipeline):
    """Use only the tested topology. Honor smaller/streamed and explicit offload plans."""
    config = pipeline.od_config
    mode = os.getenv("XGEN_OMNI_RESIDENT", "1")
    if mode not in ("0", "1"):
        raise ValueError("XGEN_OMNI_RESIDENT must be 0 or 1")
    model = pipeline.transformer
    policy = resolve_offload(config)
    if (mode == "0" or policy.strategy != OffloadStrategy.DISTRIBUTED_LAYER_WISE
            or not policy.offloads(DIT_COMPONENT) or policy.uses_allgather() or policy.public is not None
            or policy.resident_layers != 50 or len(model.blocks) != 50
            or getattr(config.parallel_config, "use_hsdp", False) or getattr(config, "lora_path", None)
            or getattr(config, "enable_lora", False) or getattr(pipeline, "transformers_ref", None) is not None
            or not model.adaln_cache.max_bytes or model.adaln_cache.online_checkpoint
            or model.adaln_cache.offload_weights or model.adaln_cache.sidecar is not None
            or torch.npu.mem_get_info(pipeline.device)[1] < 60 * GIB):
        return False
    paths = set()
    for index, block in enumerate(model.blocks):
        proj = block.adaln_proj
        if (proj.linear is None or proj.linear.weight.shape != (96768, 2688)
                or proj.linear.weight.dtype != torch.bfloat16):
            return False
        for name in ("attn.qkv_proj", "mlp.fc1"):
            linear = block.get_submodule(name)
            if type(getattr(linear, "quant_method", None)).__name__ not in INT8_METHODS:
                return False
        paths.update(f"transformer.blocks.{index}.{name}" for name in
                     ("adaln_proj", "attn.qkv_proj", "mlp.fc1"))
    pipeline._offload_plan = replace(
        pipeline._offload_plan, independently_managed_submodules=frozenset(paths),
        retain_resident_storage=True,
    )
    # No quantizer override. Each wide linear was already exempted by the
    # native NPU INT8 loader. Keep the final head on its original method.
    for block in model.blocks:
        block.adaln_proj._offload_weights = True
    config_cache = getattr(config, "cache_config", None)
    if isinstance(config_cache, dict):
        explicit = "minimax_h3_adaln_cache_mb" in config_cache
    else:
        explicit = getattr(config_cache, "minimax_h3_adaln_cache_mb", None) is not None
    if not explicit:
        model.adaln_cache.max_bytes = GIB
    LOG.info("xGen resident SP8: %d independent roots, AdaLN budget=%d MiB",
             len(paths), model.adaln_cache.max_bytes >> 20)
    return True


def enable_residency_950(pipeline, *, quant_int8: bool):
    """Resident 50-layer SP8 deployment on 96 GiB Ascend 950 DT (both BF16 and INT8).

    Returns ``"dlo"`` when using DLO 50-layer resident storage, ``"direct"`` when
    DLO is omitted (recommended on 96 GiB 950DT to avoid host pinned-DMA limits
    and eliminate per-request text-encoder/VAE offload), or ``False`` otherwise.
    """
    config = pipeline.od_config
    mode = os.getenv("XGEN_OMNI_RESIDENT", "1")
    if mode not in ("0", "1"):
        raise ValueError("XGEN_OMNI_RESIDENT must be 0 or 1")
    if mode == "0":
        return False
    model = pipeline.transformer
    policy = resolve_offload(config)
    if (len(model.blocks) != 50
            or getattr(config.parallel_config, "use_hsdp", False)
            or getattr(config, "lora_path", None)
            or getattr(config, "enable_lora", False)
            or getattr(pipeline, "transformers_ref", None) is not None
            or torch.npu.mem_get_info(pipeline.device)[1] < 80 * GIB):
        return False

    if policy.strategy == OffloadStrategy.NONE:
        # Pure 96 GiB NPU residency: zero pinned host RAM, zero text/VAE offload.
        # Wide BF16 adaln_proj weights (26 GiB) are moved lazily to unpinned CPU RAM
        # after load_weights completes, leaving 38.5 GiB (BF16) or 16 GiB (INT8) on NPU.
        # Bump AdaLN cache from Omni's 256 MiB default to 1 GiB so 3-timestep i2va/ref2va
        # schedules (~380 MiB) never LRU-thrash across steps.
        config_cache = getattr(config, "cache_config", None)
        if isinstance(config_cache, dict):
            explicit = "minimax_h3_adaln_cache_mb" in config_cache
        else:
            explicit = getattr(config_cache, "minimax_h3_adaln_cache_mb", None) is not None
        if not explicit or not model.adaln_cache.max_bytes:
            model.adaln_cache.max_bytes = max(int(model.adaln_cache.max_bytes or 0), 2 * GIB)
        LOG.info("xGen 950DT direct resident SP8: quant_int8=%s AdaLN budget=%d MiB",
                 quant_int8, model.adaln_cache.max_bytes >> 20)
        return "direct"

    if quant_int8 and enable_residency(pipeline):
        return "dlo"
    return False


def offload_adaln_once_950(model, state):
    """Move wide 50x BF16 adaln_proj weights (~26 GiB) to regular CPU RAM once after load_weights."""
    if getattr(model, "_xgen_950_adaln_offloaded", False):
        return
    moved = 0
    for block in model.blocks:
        proj = block.adaln_proj
        linear = getattr(proj, "linear", None)
        if linear is None:
            continue
        if linear.weight.device.type != "cpu":
            linear.to("cpu")
            moved += 1
        proj._offload_weights = True
    if moved:
        torch.npu.empty_cache()
        if state is not None:
            state.hits["adaln_cpu_offloaded"] += moved
        LOG.info("xGen 950DT offloaded %d adaln_proj layers to CPU RAM (~26 GiB HBM freed)", moved)
    if int(model.adaln_cache.max_bytes or 0) < 2 * GIB:
        model.adaln_cache.max_bytes = 2 * GIB
    model._xgen_950_adaln_offloaded = True


def _version(tensor):
    return (id(tensor), tensor.data_ptr(), None if tensor.is_inference() else tensor._version)


def pack_block(block, device, state):
    """Keep Q/K/V and gate-up in NZ without a second full ND device copy."""
    import torch_npu

    qkv, up = block.attn.qkv_proj, block.mlp.fc1
    signature = (device, *(_version(t) for m in (qkv, up) for t in (m.weight, m.weight_scale)))
    if getattr(block, "_nz_signature", None) == signature:
        state.hits["dit_nz_reuse"] += 4
        return
    if (qkv.weight.shape != (5376, 21504) or up.weight.shape != (5376, 28672)
            or any(m.weight.dtype != torch.int8 or m.bias is not None for m in (qkv, up))):
        raise RuntimeError("Unexpected H3 INT8 weight layout for SP8 packing")

    def pack(linear, count):
        weight = linear.weight.to(device)
        scale = linear.weight_scale.view(-1).to(device)
        state.hits["nz_upload_bytes"] += weight.nbytes + scale.nbytes
        return tuple((torch_npu.npu_format_cast(w.t().contiguous(), NZ).t(), s.contiguous())
                     for w, s in zip(weight.chunk(count, 1), scale.chunk(count), strict=True))

    qkv_nz, (fc1_nz,) = pack(qkv, 3), pack(up, 1)
    block._nz = (qkv_nz, fc1_nz)
    block._nz_signature = signature
    state.hits["dit_nz_pack"] += 4


def pack_direct_950_once(model, device, state):
    """Prepack INT8 QKV & FC1 weights to FRACTAL_NZ once in 950DT direct residency mode.

    Moves the redundant ND copies on NPU to CPU RAM block-by-block so peak HBM stays flat
    while keeping ``native_weights()`` fallback intact for non-SP8 paths.
    """
    if getattr(model, "_xgen_950_nz_packed", False):
        return 0
    packed_blocks = 0
    with timed(state, "dit_nz"), internal_format():
        for block in model.blocks:
            qkv, up = block.attn.qkv_proj, block.mlp.fc1
            if (type(getattr(qkv, "quant_method", None)).__name__ not in INT8_METHODS
                    or type(getattr(up, "quant_method", None)).__name__ not in INT8_METHODS
                    or qkv.weight.shape != (5376, 21504)
                    or up.weight.shape != (5376, 28672)
                    or qkv.weight.dtype != torch.int8
                    or up.weight.dtype != torch.int8
                    or qkv.bias is not None
                    or up.bias is not None
                    or hasattr(qkv, "base_layer")
                    or hasattr(up, "base_layer")):
                continue
            pack_block(block, device, state)
            # Offload redundant ND copies off NPU to CPU RAM to avoid 13.4 GiB duplicate HBM.
            moved_nd = False
            for linear in (qkv, up):
                if linear.weight.device.type == "npu":
                    linear.to("cpu")
                    moved_nd = True
            if moved_nd:
                block._nz_signature = (
                    device,
                    *(_version(t) for m in (qkv, up) for t in (m.weight, m.weight_scale)),
                )
            packed_blocks += 1
    if packed_blocks:
        if torch.device(device).type == "npu":
            torch.npu.empty_cache()
        LOG.info("xGen 950DT direct mode packed %d INT8 blocks to FRACTAL_NZ (ND masters on CPU)", packed_blocks)
    model._xgen_950_nz_packed = True
    return packed_blocks


@contextmanager
def native_weights(block, device):
    """A non-SP8 forward still needs Omni's original combined projection."""
    if getattr(block, "_nz", None) is None:
        yield
        return
    stager = PinnedModuleStager((block.attn.qkv_proj, block.mlp.fc1), device)
    stager.load()
    try:
        yield
    finally:
        stager.offload()


def pack_decoder(vae, device):
    """Match xGen's FP16 autocast operands, leaving norms/convolutions in FP32."""
    import torch_npu

    model = vae.model
    decoder = model.decoder
    count = 0
    with internal_format():
        for layer in decoder.modules():
            if not isinstance(layer, nn.Linear):
                continue
            weight = layer.weight.detach().to(device=device, dtype=torch.float16)
            layer.weight = nn.Parameter(torch_npu.npu_format_cast(weight.contiguous(), NZ), requires_grad=False)
            if layer.bias is not None:
                layer.bias = nn.Parameter(layer.bias.detach().to(device=device, dtype=torch.float16),
                                          requires_grad=False)
            count += 1
    model.post_quant_conv.to(device)
    decoder.to(device)
    return count


def prefill(model, inputs, state):
    """Precompute a layer at a time against the actual Omni sampler schedule.

    A host key is only a request-local lookup for the matching timestep tensor.
    Omni verifies the digest of the embedding and parameter versions on reuse.
    Other evaluations (edits, extra sampler steps) use the ordinary projection.
    """
    cache = model.adaln_cache
    state.steps.clear()
    branch = inputs["branch"]
    groups = {}
    for sv, sa in zip(inputs["sigmas_video"][:-1], inputs["sigmas_audio"][:-1], strict=True):
        tv, ta = 1.0 - sv, 1.0 - sa
        ts, _ = branch.unique_step_timesteps(
            t_video=tv, t_audio=ta,
            imgvid_cond_timestep=max(tv, MINIMAX_H3_IMGVID_COND_TIMESTEP),
            audio_ref_cond_timestep=max(ta, MINIMAX_H3_AUDIO_REF_COND_TIMESTEP),
        )
        groups[ts._h3_host_key] = ts
    # The exact cache uses parameter versions. Inference-only parameters
    # created by a loader lack counters: make versioned CPU masters once.
    for block in model.blocks:
        linear = block.adaln_proj.linear
        for name, param in linear.named_parameters(recurse=False):
            if param.is_inference():
                with torch.inference_mode(False):
                    setattr(linear, name, nn.Parameter(param.detach().clone(), requires_grad=False))
    before = cache._bytes
    steps = model.prefill_adaln_projections(groups.values())
    state.hits["adaln_new_bytes"] += max(0, cache._bytes - before)
    if steps:
        state.steps.update(zip(groups, steps, strict=True))
    state.hits["adaln_steps"] += len(steps)
    state.hits["adaln_cache_bytes"] = cache._bytes
