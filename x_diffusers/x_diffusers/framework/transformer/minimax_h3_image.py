"""H3 model-specific Transformer adaptation."""


# Optional Image SwiGLU kernel (loaded on demand).
import functools

@functools.lru_cache(maxsize=1)
def _get_image_swiglu_impl():
    """Load the optional Triton implementation only when selected."""
    global triton, tl
    import triton
    import triton.language as tl
    @triton.jit
    def _swiglu(x, out, N: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row, col = offsets // WIDTH, offsets % WIDTH
        value = tl.load(x + row * WIDTH * 2 + col, offsets < N, other=0).to(tl.float32)
        gate = tl.load(x + row * WIDTH * 2 + col + WIDTH, offsets < N, other=0).to(tl.float32)
        activated = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
        tl.store(out + offsets, value * activated, offsets < N)

    def image_swiglu(x):
        if x.device.type != "npu" or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("Image Triton SwiGLU expects contiguous NPU BF16")
        width = x.shape[-1] // 2
        out = torch.empty((*x.shape[:-1], width), dtype=x.dtype, device=x.device)
        _swiglu[(triton.cdiv(out.numel(), 1024),)](x, out, out.numel(), width, 1024)
        return out
    return image_swiglu


def image_swiglu(x):
    return _get_image_swiglu_impl()(x)


# ------------------------------------------------------------------------
# transformer.h3_image_optimizations
# ------------------------------------------------------------------------

# Opt-in H3 Image DiT optimizations.

import json
from pathlib import Path
from types import MethodType

import torch
from torch import nn


class ImageAdaLNTable(nn.Module):
    def __init__(self, edit, text, state):
        super().__init__()
        self.register_buffer("edit", edit)
        self.register_buffer("text", text)
        self.state = state

    def forward(self, temb):
        table = self.edit if temb.shape[0] == 2 else self.text
        return table[self.state["step"]].unbind(0)


def attach_image_adaln_step_hook(transformer, state):
    def select_step(module, args, kwargs):
        state["step"] = kwargs["pdd_step_index"]

    transformer.register_forward_pre_hook(select_step, with_kwargs=True)
    transformer._xgen_image_adaln_state = state


@torch.inference_mode()
def install_image_adaln_table(transformer, sample_sigmas, reference_noise_aug, device):
    """Evaluate each exact one/two-row timestep layout before releasing 26 GB of weights."""
    state = {"step": 0}
    timesteps = torch.tensor([1.0 - s for s in sample_sigmas[:-1]], dtype=torch.float32)
    tembs = {"edit": [], "text": []}
    transformer.time_embedder.to(device)
    for t in timesteps:
        for mode in tembs:
            values = torch.tensor([float(t), reference_noise_aug] if mode == "edit" else [float(t)], dtype=torch.float32, device=device)
            values = values.sort().values
            tembs[mode].append(transformer.time_embedder(transformer.time_proj(values)))
    for block in transformer.transformer_blocks:
        original = block.adaln_proj.to(device)
        tables = {mode: torch.stack([torch.stack(original(t)) for t in embeds]).cpu()
                  for mode, embeds in tembs.items()}
        block.adaln_proj = ImageAdaLNTable(tables["edit"], tables["text"], state)
        del original
        torch.get_device_module(device.type).empty_cache()

    attach_image_adaln_step_hook(transformer, state)


def _image_adaln_metadata(model_root, transformer, sigmas, reference_noise_aug):
    root = Path(model_root)
    dit = root / "transformer_diffusers"
    shards = sorted(dit.glob("*.safetensors"))
    if not shards:
        raise ValueError(f"No local DiT Safetensors weights found in {dit}")
    snapshot = []
    for path in (root / "pdd_config.json", dit / "config.json", *shards):
        stat = path.stat()
        snapshot.append([str(path.resolve()), stat.st_ino, stat.st_size, stat.st_mtime_ns])
    schedule = [list(map(float, sigmas)), float(reference_noise_aug), len(transformer.transformer_blocks)]
    return {
        "schema": "xgen-h3-image-adaln-v1",
        "snapshot": json.dumps(snapshot),
        "schedule": json.dumps(schedule),
    }


def save_image_adaln_table(path, model_root, transformer, sigmas, reference_noise_aug):
    from x_base.adaln_cache import save_adaln_tables

    tensors = {
        f"{index}.{mode}": getattr(block.adaln_proj, mode).contiguous()
        for index, block in enumerate(transformer.transformer_blocks)
        for mode in ("edit", "text")
    }
    metadata = _image_adaln_metadata(model_root, transformer, sigmas, reference_noise_aug)
    save_adaln_tables(path, tensors, metadata=metadata)


def load_image_adaln_table(path, model_root, transformer, sigmas, reference_noise_aug, device):
    from x_base.adaln_cache import open_adaln_tables

    blocks = transformer.transformer_blocks
    metadata = _image_adaln_metadata(model_root, transformer, sigmas, reference_noise_aug)
    state = {"step": 0}
    replacements = []
    expected_keys = {f"{index}.{mode}" for index in range(len(blocks)) for mode in ("edit", "text")}
    with open_adaln_tables(path, expected_metadata=metadata, expected_keys=expected_keys) as cached:
        for index, block in enumerate(blocks):
            projection = block.adaln_proj
            hidden = projection.hidden_size
            rows = projection.linear.out_features // (6 * hidden)
            tables = {}
            for mode, timestep_rows in (("edit", 2), ("text", 1)):
                table = cached.get_tensor(f"{index}.{mode}")
                expected = (len(sigmas) - 1, 6, rows * timestep_rows, hidden)
                if table.shape != expected or table.dtype != projection.linear.weight.dtype:
                    raise ValueError(f"AdaLN table {index}.{mode} has incompatible shape or dtype")
                tables[mode] = table
            replacements.append(ImageAdaLNTable(tables["edit"], tables["text"], state))
    transformer.time_embedder.to(device)
    for block, replacement in zip(blocks, replacements):
        block.adaln_proj = replacement
    attach_image_adaln_step_hook(transformer, state)


def install_image_condition_cache(transformer):
    """Cache only within one request: projected/refined condition and positional embedding."""
    state = {}
    for name in ("context_embedder", "token_refiner", "rope"):
        module = getattr(transformer, name)
        original = module.forward
        @functools.wraps(original)
        def forward(*args, _name=name, _original=original, **kwargs):
            if _name not in state:
                state[_name] = _original(*args, **kwargs)
            return state[_name]
        module.forward = forward
    transformer._xgen_image_condition_cache = state


def clear_image_condition_cache(transformer):
    getattr(transformer, "_xgen_image_condition_cache", {}).clear()
    getattr(transformer, "_xgen_image_io_cache", {}).clear()


@torch.no_grad()
def quantize_image_blocks(transformer):
    from x_base.config import QuantLayerConfig
    from x_base.operator.matmul import enable_weight_quant_linear
    config = QuantLayerConfig(include_patterns=["transformer_blocks.*.attn.*", "transformer_blocks.*.ff.*"])
    return enable_weight_quant_linear(transformer, config, dtype="w8a8")


@torch.no_grad()
def quantize_image_text_encoder(text_encoder):
    """W8A8 retained Qwen decoder projections after optional TP sharding, before offload."""
    from x_base.config import QuantLayerConfig
    from x_base.operator.matmul import WeightQuantLinearModule, enable_weight_quant_linear
    from x_base.tensor_parallelism.layers import ColumnParallelLinear, RowParallelLinear
    projections = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                   "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    names = [f"model.language_model.layers.{i}.{projection}"
             for i in range(len(text_encoder.model.language_model.layers)) for projection in projections]
    types = (nn.Linear, ColumnParallelLinear, RowParallelLinear)
    if not names or any(not isinstance(text_encoder.get_submodule(name), types) for name in names):
        raise ValueError("Image text quantization requires Qwen decoder Linear or TP projections")
    before = sum(p.numel() * p.element_size() for p in text_encoder.parameters())
    plain = [name for name in names if isinstance(text_encoder.get_submodule(name), nn.Linear)]
    if plain:
        enable_weight_quant_linear(text_encoder, QuantLayerConfig(include_patterns=plain), dtype="w8a8")
    tp_count = 0
    for name in names:
        layer = text_encoder.get_submodule(name)
        if not isinstance(layer, (ColumnParallelLinear, RowParallelLinear)):
            continue
        # Quantize the already-owned weight shard. Keep the TP module, group and bias.
        quant = WeightQuantLinearModule(layer.weight.detach().cpu(), None)
        layer.weight = quant.weight
        layer.register_parameter("antiquant_scale", quant.antiquant_scale)
        layer.forward = MethodType(_image_text_column_quant_forward if isinstance(layer, ColumnParallelLinear)
                                   else _image_text_row_quant_forward, layer)
        layer._xgen_image_text_quantized_tp = True
        tp_count += 1
        del quant
        torch.npu.empty_cache()
    if any(text_encoder.get_submodule(name).weight.dtype != torch.int8 for name in names):
        raise RuntimeError("Some Image text decoder projections were not quantized")
    text_encoder._xgen_image_text_quantization = dict(
        dtype="dynamic-w8a8", projection_count=len(names), tp_projection_count=tp_count, parameter_bytes_before=before,
        parameter_bytes_after=sum(p.numel() * p.element_size() for p in text_encoder.parameters()),
        scope="Retained decoder attention/MLP linears only; embedding, norm, vision and lm_head unchanged")


def _image_text_tp_quant_linear(layer, x, include_bias):
    from types import SimpleNamespace
    from x_base.operator.matmul import WeightQuantLinearModule
    for name in ("weight", "antiquant_scale", "bias"):
        value = getattr(layer, name)
        if value is not None and value.device != x.device:
            value.data = value.data.to(x.device)
    proxy = SimpleNamespace(weight=layer.weight, antiquant_scale=layer.antiquant_scale,
                            bias=layer.bias if include_bias else None)
    return WeightQuantLinearModule.forward(proxy, x)


def _image_text_column_quant_forward(self, x):
    import torch.distributed as dist
    output = _image_text_tp_quant_linear(self, x, True)
    if self.gather_output and self._tp_world_size() > 1:
        outputs = [torch.empty_like(output) for _ in range(self._tp_world_size())]
        dist.all_gather(outputs, output, group=self._tp_group())
        output = torch.cat(outputs, dim=-1)
    return output


def _image_text_row_quant_forward(self, x):
    import torch.distributed as dist
    if not self.input_is_parallel and self._tp_world_size() > 1:
        chunk = x.shape[-1] // self._tp_world_size()
        x = x[..., self._tp_rank() * chunk:(self._tp_rank() + 1) * chunk]
    # Row-parallel bias is added once, after the reduction, exactly as in BF16 TP.
    output = _image_text_tp_quant_linear(self, x, False)
    if self._tp_world_size() > 1:
        if self.reduce_fn is None:
            dist.all_reduce(output, group=self._tp_group())
        else:
            output = self.reduce_fn(output, self._tp_group())
    if self.bias is not None:
        output = output + self.bias
    return output


@torch.no_grad()
def fuse_image_qkv(transformer):
    for block in transformer.transformer_blocks:
        attn = block.attn
        layers = (attn.to_q, attn.to_k, attn.to_v)
        fused = nn.Linear(layers[0].in_features, sum(x.out_features for x in layers), bias=False,
                          device=layers[0].weight.device, dtype=layers[0].weight.dtype)
        fused.weight.copy_(torch.cat([x.weight for x in layers]))
        attn.to_qkv = fused.requires_grad_(False)
        attn.fused_projections = True
        del attn.to_q, attn.to_k, attn.to_v


def install_image_refiner_sp(transformer):
    from x_base import set_pad, split_sequence, gather_sequence
    manager = transformer._xgen_image_parallel_manager
    state = {}
    key = "h3_image_refiner"
    for block in transformer.token_refiner.refiner_blocks:
        block.attn.set_processor(H3ImageAttnProcessor(manager, pad_key=key))

    def split(module, args):
        x = args[0]
        state["pad"] = set_pad(key, x.shape[1], manager.sp_group)
        return (split_sequence(x, manager.sp_group, dim=1, pad=state["pad"]),)

    def gather(module, args, output):
        return gather_sequence(output, manager.sp_group, dim=1, pad=state["pad"])
    transformer.token_refiner.register_forward_pre_hook(split)
    transformer.token_refiner.register_forward_hook(gather)


class ImageRowParallel(nn.Module):
    def __init__(self, linear, group):
        super().__init__()
        self.linear, self.group = linear, group

    def forward(self, x):
        import torch.distributed as dist
        output = self.linear(x)
        dist.all_reduce(output, group=self.group)
        return output


def install_image_dit_tp(transformer, group):
    """Shard attention heads and packed SwiGLU channels; AdaLN and the six heads stay replicated."""
    import torch.distributed as dist
    rank, world = dist.get_rank(group), dist.get_world_size(group)

    def col(linear, parts=1):
        rows = linear.weight.shape[0]
        if rows % (parts * world):
            raise ValueError("Packed projection rows must divide evenly across TP ranks")
        rows_per_part = rows // parts
        rows_per_rank = rows_per_part // world
        rank_rows = torch.arange(rank * rows_per_rank, (rank + 1) * rows_per_rank)
        indices = (torch.arange(parts)[:, None] * rows_per_part + rank_rows).flatten()
        linear.weight = nn.Parameter(linear.weight.index_select(0, indices).contiguous(), requires_grad=False)
        if hasattr(linear, "antiquant_scale"):
            linear.antiquant_scale = nn.Parameter(linear.antiquant_scale.index_select(0, indices).contiguous(), requires_grad=False)
        linear.out_features = linear.weight.shape[0]

    def row(linear):
        part = linear.weight.shape[1] // world
        linear.weight = nn.Parameter(linear.weight[:,rank*part:(rank+1)*part].contiguous(), requires_grad=False)
        linear.in_features = part
        return ImageRowParallel(linear, group)

    for block in transformer.transformer_blocks:
        attn = block.attn
        if attn.fused_projections:
            col(attn.to_qkv, parts=3)
        else:
            for linear in (attn.to_q, attn.to_k, attn.to_v):
                col(linear)
        attn.to_out[0] = row(attn.to_out[0])
        col(block.ff.net[0].proj, parts=2)
        block.ff.net[2] = row(block.ff.net[2])


def install_image_ff_chunk(transformer, chunk_size=2048):
    """Bound FFN temporaries; attention still sees the entire document."""
    for block in list(transformer.transformer_blocks) + list(transformer.token_refiner.refiner_blocks):
        original = block.ff.forward
        @functools.wraps(original)
        def forward(x, *args, _original=original, **kwargs):
            if x.shape[1] <= chunk_size:
                return _original(x, *args, **kwargs)
            result = torch.empty_like(x)
            for start in range(0, x.shape[1], chunk_size):
                end = min(start + chunk_size, x.shape[1])
                result[:, start:end] = _original(x[:, start:end], *args, **kwargs)
            return result
        block.ff.forward = forward


def install_image_swiglu(transformer, backend):
    if backend not in ("native", "triton"):
        raise ValueError("Unknown Image SwiGLU backend")
    for block in transformer.transformer_blocks:
        module = block.ff.net[0]
        gate_first = backend == "native"
        if getattr(module, "_xgen_gate_first", False) != gate_first:
            linear = module.proj
            for name in ("weight", "antiquant_scale"):
                if hasattr(linear, name):
                    tensor = getattr(linear, name)
                    left, right = tensor.chunk(2, dim=0)
                    setattr(linear, name, nn.Parameter(torch.cat((right, left), dim=0), requires_grad=False))
            module._xgen_gate_first = gate_first
        if backend == "native":
            def forward(self, x):
                return torch.ops.npu.npu_swiglu(self.proj(x), dim=-1)
        else:
            image_swiglu = _get_image_swiglu_impl()
            def forward(self, x):
                return image_swiglu(self.proj(x))
        module.forward = MethodType(forward, module)


def install_image_local_input(transformer, *, fast_blocks=None):
    """Project only image rows owned by this SP rank; never materialize the full-width packed buffer."""
    import torch.distributed as dist
    from diffusers.models.modeling_utils import get_parameter_dtype
    from diffusers.models.modeling_outputs import Transformer2DModelOutput
    manager = transformer._xgen_image_parallel_manager
    if manager is None and fast_blocks is None:
        raise ValueError("Image local input requires sequence parallelism")
    rank, world = (dist.get_rank(manager.sp_group), dist.get_world_size(manager.sp_group)) if manager else (0, 1)
    cache = transformer._xgen_image_io_cache = {}
    transformer._xgen_image_local_input = True

    def forward(self, hidden_states, encoder_hidden_states, timestep, timestep_indices, token_tags,
                position_ids, image_indices, text_indices, pdd_step_index, return_dict=True):
        length = position_ids.shape[0]
        local_length = (length + world - 1) // world
        if fast_blocks is not None:
            local_length = fast_blocks.local_length(length)
        start, end = rank * local_length, min((rank + 1) * local_length, length)
        if world > 1:
            local_images = torch.nonzero((image_indices >= start) & (image_indices < end)).flatten()
            local_text = torch.nonzero((text_indices >= start) & (text_indices < end)).flatten()
        use_cache = hasattr(self, "_xgen_image_condition_cache")
        if use_cache and "text" in cache:
            text_embeds = cache["text"]
        else:
            text = self.context_embedder(encoder_hidden_states.to(get_parameter_dtype(self.context_embedder)))
            text = self.token_refiner(text)
            text_embeds = text.index_select(1, local_text) if world > 1 else text
            if use_cache:
                cache["text"] = text_embeds
                # The local refined rows replace the larger intermediate conditioning caches.
                for name in ("context_embedder", "token_refiner"):
                    self._xgen_image_condition_cache.pop(name, None)
            del text
        packed = text_embeds.new_zeros((hidden_states.shape[0], local_length, text_embeds.shape[-1]))
        if world == 1:
            packed.index_copy_(1, text_indices, text_embeds)
            image_embeds = self.proj_in(hidden_states.to(get_parameter_dtype(self.proj_in)))
            packed.index_copy_(1, image_indices, image_embeds.to(packed.dtype))
            del image_embeds
        elif local_text.numel():
            packed.index_copy_(1, text_indices.index_select(0, local_text) - start, text_embeds)
        if world > 1 and local_images.numel():
            image_embeds = self.proj_in(hidden_states.index_select(1, local_images).to(get_parameter_dtype(self.proj_in)))
            packed.index_copy_(1, image_indices.index_select(0, local_images) - start, image_embeds.to(packed.dtype))
            del image_embeds
        rotary_emb = self.rope(position_ids)
        temb = self.time_embedder(self.time_proj(timestep).to(get_parameter_dtype(self.time_embedder)))
        adaln_indices = timestep_indices * 3 + token_tags
        if fast_blocks is not None:
            packed = fast_blocks(self, packed, temb, adaln_indices, rotary_emb, pdd_step_index)
        else:
            for block in self.transformer_blocks:
                packed = block(packed, temb, adaln_indices, rotary_emb)
        head = self.pdd_proj_out[pdd_step_index]
        output = head(self.norm_out(packed, temb, timestep_indices).to(get_parameter_dtype(head)))
        output = output.index_select(1, image_indices)
        return Transformer2DModelOutput(sample=output) if return_dict else (output,)
    transformer.forward = MethodType(forward, transformer)


def configure_image_attention(transformer, *, fused_rope=False, dense_tail=0):
    """Bind optional attention controls to the H3 Image block layout."""
    if fused_rope:
        for block in transformer.transformer_blocks:
            block.attn._xgen_image_fused_rope = True
    if dense_tail:
        for block in transformer.transformer_blocks[-dense_tail:]:
            block.attn._xgen_image_dense_attention = True


# ------------------------------------------------------------------------
# transformer.minimax_h3_image
# ------------------------------------------------------------------------

# Instance-local MiniMax-H3-Image attention and Ulysses sequence parallelism.
#
# Keep the upstream packed layout, mixed precision and six PDD heads intact.
# Only shard the block stack; gather before the upstream image-row selection.
import torch.distributed as dist

from x_base import (
    ParallelManager, all_to_all_after_attn, all_to_all_before_attn,
    attention_manager, gather_sequence, set_pad, split_sequence,
)

PAD_KEY = "h3_image_seq"


class H3ImageAttnProcessor:
    def __init__(self, manager=None, pad_key=PAD_KEY):
        self.manager = manager
        self.pad_key = pad_key

    def __call__(self, attn, hidden_states, rotary_emb=None, attention_mask=None):
        from diffusers.models.transformers.transformer_minimax_h3_image import _apply_rotary_emb

        if attn.fused_projections:
            q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            q, k, v = (layer(hidden_states) for layer in (attn.to_q, attn.to_k, attn.to_v))
        q, k, v = (x.unflatten(-1, (-1, attn.head_dim)) for x in (q, k, v))
        q, k = attn.norm_q(q), attn.norm_k(k)
        if rotary_emb is not None:
            if getattr(attn, "_xgen_image_fused_rope", False):
                import torch
                from mindiesd import rotary_position_embedding
                dim = rotary_emb[0].shape[-1]
                outputs = []
                for x in (q, k):
                    rotated = rotary_position_embedding(x[..., :dim].contiguous(), *rotary_emb,
                                                         rotated_mode="rotated_half", fused=True)
                    outputs.append(torch.cat((rotated, x[..., dim:]), dim=-1))
                q, k = outputs
            else:
                q, k = (_apply_rotary_emb(x, *rotary_emb) for x in (q, k))
        if self.manager is not None:
            if attention_mask is not None:
                raise ValueError("H3 Image SP expects the upstream single packed document without a mask")
            q, k, v = (all_to_all_before_attn(x, self.manager.sp_group, pad_key=self.pad_key)
                       for x in (q, k, v))
        inputs = (q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        if getattr(attn, "_xgen_image_dense_attention", False):
            from torch.nn.functional import scaled_dot_product_attention
            out = scaled_dot_product_attention(*inputs, attn_mask=attention_mask, dropout_p=0.0, is_causal=False)
        else:
            out = attention_manager.attention(
                *inputs,
                attn_mask=attention_mask, dropout_p=0.0, is_causal=False,
            )
        if getattr(attn, "_xgen_image_audit", False):
            import json
            from pathlib import Path
            import torch
            rank = dist.get_rank() if dist.is_initialized() else 0
            folder = Path("/workspace/exploration/laser-audit")
            folder.mkdir(exist_ok=True)
            stats = {n: dict(shape=list(x.shape), stride=list(x.stride()), finite=bool(torch.isfinite(x).all().item()), max_abs=float(x.abs().max().item()))
                     for n, x in zip(("q", "k", "v", "output"), (*inputs, out))}
            with (folder / f"rank{rank}.jsonl").open("a") as f:f.write(json.dumps(stats) + "\n")
            if not (folder / f"first-qkv-rank{rank}.pt").exists():
                torch.save([x.cpu() for x in inputs], folder / f"first-qkv-rank{rank}.pt")
            bad = torch.tensor(int(not stats["output"]["finite"]), device=out.device)
            if dist.is_initialized():dist.all_reduce(bad)
            if bad.item():
                torch.save([x.cpu() for x in inputs], folder / f"failing-qkv-rank{rank}.pt")
                raise RuntimeError("Laser audit detected nonfinite attention output")
        out = out.transpose(1, 2)
        if self.manager is not None:
            out = all_to_all_after_attn(out, self.manager.sp_group, pad_key=self.pad_key)
        return attn.to_out[1](attn.to_out[0](out.flatten(2, 3)))


def enable_h3_image_sp(transformer, sp_size=1, tp_size=1):
    """Attach xGen attention to one model, with optional SP over all ranks."""
    if getattr(transformer, "_xgen_image_sp", None) is not None:
        raise ValueError("H3 Image parallelism is already configured on this transformer")
    world = dist.get_world_size() if dist.is_initialized() else 1
    if sp_size * tp_size != world or world not in (1, 2, 4, 8) or (world == 8 and sp_size != 8):
        raise ValueError("H3 Image supports SP1, SP2, SP4 and SP8")
    if sp_size > 1 and transformer.config.num_attention_heads % sp_size:
        raise ValueError("H3 Image attention heads must be divisible by SP size")
    manager = (ParallelManager(1, 1, sp_size, register_tp_global=False)
               if sp_size > 1 else None)
    transformer._xgen_image_sp = sp_size
    transformer._xgen_image_parallel_manager = manager
    # The text token refiner still sees the whole text sequence, so has no SP manager.
    for block in transformer.token_refiner.refiner_blocks:
        block.attn.set_processor(H3ImageAttnProcessor())
    for block in transformer.transformer_blocks:
        block.attn.set_processor(H3ImageAttnProcessor(manager))
    if manager is None:
        state = {}
        transformer._xgen_image_sp_state = state
        def sequence_hook(module, args, kwargs):
            state["sequence_length"] = kwargs["position_ids"].shape[0]
        transformer.register_forward_pre_hook(sequence_hook, with_kwargs=True)
        return transformer

    state = {}
    handles = []

    def block_hook(first):
        def hook(module, args, kwargs):
            # Upstream calls the blocks positionally; accept keyword calls as well.
            names = ("hidden_states", "temb", "adaln_indices", "rotary_emb", "attention_mask")
            values = dict(zip(names, args))
            values.update(kwargs)
            indices = values["adaln_indices"]
            if first:
                state["pad"] = set_pad(PAD_KEY, indices.shape[0], manager.sp_group)
                state["sequence_length"] = indices.shape[0]
                if not getattr(transformer, "_xgen_image_local_input", False):
                    values["hidden_states"] = split_sequence(
                        values["hidden_states"], manager.sp_group, dim=1, pad=state["pad"])
            values["adaln_indices"] = split_sequence(indices, manager.sp_group, dim=0, pad=state["pad"])
            values["rotary_emb"] = tuple(split_sequence(x, manager.sp_group, dim=0, pad=state["pad"])
                                         for x in values["rotary_emb"])
            return (), values
        return hook

    for i, block in enumerate(transformer.transformer_blocks):
        handles.append(block.register_forward_pre_hook(block_hook(i == 0), with_kwargs=True))

    def norm_hook(module, args, kwargs):
        values = dict(zip(("hidden_states", "temb", "timestep_indices"), args))
        values.update(kwargs)
        values["timestep_indices"] = split_sequence(
            values["timestep_indices"], manager.sp_group, dim=0, pad=state["pad"])
        return (), values

    def output_hook(module, args, output):
        return gather_sequence(output, manager.sp_group, dim=1, pad=state["pad"])

    handles.append(transformer.norm_out.register_forward_pre_hook(norm_hook, with_kwargs=True))
    for head in transformer.pdd_proj_out:
        handles.append(head.register_forward_hook(output_hook))
    transformer._xgen_image_sp_hooks = handles
    transformer._xgen_image_sp_state = state
    return transformer
