"""Native H3 blocks with xGen's W8A8, SP8 and VcLaser v6 kernels."""
from collections import Counter
from contextvars import ContextVar
from functools import lru_cache
import logging
from types import SimpleNamespace

import torch
from torch import nn
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
from vllm_omni.diffusion.forward_context import get_forward_context
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MiniMaxH3DiTBlock, indexed_gate,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

from .kernels import quanta2a_ops as ops
from .kernels.sp8 import SP8Attention
from .plugin import Config, LIBRARIES
from .resident import INT8_METHODS, native_weights, timed

# These are xGen's SP8/20-step dense defaults. Do not mutate the host's H3_* variables.
V6 = {
    "H3_QK_ROPE_V2_MODE": "5",
    "H3_QUANT_A2A_LAG": "0",
    "H3_VC_INT8_PV": "32",
    "H3_VC_INT8_PV_MIN_STEP": "1",
    "H3_VC_INT8_PV_7BIT_MIN_STEP": "3",
    "H3_VC_KGROUP": "32",
    "H3_VC_KGROUP_MIN_STEP": "3",
}
REQUEST = ContextVar("xgen_h3_request", default=None)


class RequestState:
    def __init__(self):
        self.hits = Counter()
        self.profiling = False
        self.seconds = Counter()
        self.steps = {}
        self.rope = {}
        self.previous = None


@lru_cache(maxsize=1)
def load_kernels():
    import torch_npu  # noqa: F401

    bundle = Config.read().bundle
    ops.load_from_path(bundle / LIBRARIES[0])
    for library in LIBRARIES[1:]:
        torch.ops.load_library(str(bundle / library))
    for namespace, name in (
        ("vc_laser_gain_head_cache", "build_gains"),
        ("vc_laser_quant_pv_runtime_cores", "la"),
        ("h3_quanta2a_ops", "f2bc_fast_res"),
        ("h3_quanta2a_ops", "swiglu_fast"),
    ):
        getattr(getattr(torch.ops, namespace), name)
    return True


def matmul(activation, scale, projection, shape):
    import torch_npu

    weight, weight_scale = projection
    result = torch_npu.npu_quant_matmul(
        activation, weight, weight_scale, pertoken_scale=scale, output_dtype=torch.bfloat16,
    )
    return result.view(*shape[:-1], weight.shape[1])


def projection(linear):
    return linear.weight, linear.weight_scale.view(-1)


def split_qkv(linear):
    # Omni loads the grouped checkpoint into [input, Q|K|V] with per-output scales.
    weight, scale = projection(linear)
    return tuple(zip(weight.chunk(3, dim=1), scale.chunk(3), strict=True))


def rotary_pair(table, state):
    # Keep a strong reference to the source so allocator address reuse is harmless.
    key = id(table)
    if key not in state.rope:
        cos, sin = table.float().chunk(2, dim=-1)
        state.rope[key] = (table, cos.repeat(1, 2), sin.repeat(1, 2))
    return state.rope[key][1:]


def unsupported_reason(block, x, kwargs):
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.shape[-1] != 5376:
        return "device_or_dtype"
    if torch.is_grad_enabled() or block.training:
        return "training"
    if kwargs.get("num_requests", 1) != 1 or kwargs.get("reference_kv_compact"):
        return "packed_or_compact"
    if any(kwargs.get(k) is not None for k in ("reference_isolation", "reference_kv_state", "vdn_window")):
        return "reference_or_vdn"
    attn = block.attn
    if attn.to_gate_compress is not None or attn.num_heads != 56 or attn.head_dim != 128:
        return "attention_layout"
    ctx = get_forward_context()
    if getattr(ctx, "attention_schedule", None) or getattr(ctx, "attention_sigma_schedule", None) or not ctx.sp_active:
        return "attention_schedule_or_sp"
    backend = attn.attention.effective_attention()[1]
    if backend is None or backend.get_name() != "FLASH_ATTN":
        return "attention_backend"
    if x.shape[0] % 128 or x.shape[0] > 32768 or x.shape[0] * 8 != kwargs["packed_total"]:
        return "sp_layout"
    if not 0 < kwargs["max_seqlen"] <= kwargs["packed_total"]:
        return "length"
    if kwargs["rope_table"].shape != (x.shape[0], 96):
        return "rotary_layout"
    for module, shape in (
        (attn.qkv_proj, (5376, 21504)), (attn.out_proj, (7168, 5376)),
        (block.mlp.fc1, (5376, 28672)), (block.mlp.fc2, (14336, 5376)),
    ):
        if type(getattr(module, "quant_method", None)).__name__ not in INT8_METHODS:
            return "linear_method"
        packed = getattr(block, "_nz", None) is not None and module in (attn.qkv_proj, block.mlp.fc1)
        if (module.weight.shape != shape or module.weight.dtype != torch.int8
                or (not packed and module.weight.device != x.device) or module.weight_scale.numel() != shape[1]
                or module.bias is not None or hasattr(module, "base_layer")):
            return "linear_layout"
    return None


class XGenBlock(MiniMaxH3DiTBlock):
    # Preserve native module names, quantization metadata and the AdaLN cache bindings.
    def __init__(self, block, attention):
        nn.Module.__init__(self)
        self.layer_index = block.layer_index
        for name, child in block.named_children():
            self.add_module(name, child)
        self.train(block.training)
        self.sp8 = attention

    def _native(self, x, kwargs):
        with native_weights(self, x.device):
            return super().forward(x, **kwargs)

    def forward(self, x, **kwargs):
        state = REQUEST.get()
        if state is None:
            return self._native(x, kwargs)
        reason = unsupported_reason(self, x, kwargs)
        if reason:
            if self.layer_index == 0 and not state.hits[f"native_{reason}"]:
                projection_layer = self.attn.qkv_proj
                logging.getLogger("vllm_omni.xgen").info(
                    "xGen H3 fallback %s shape=%s dtype=%s qkv=%s quant=%s",
                    reason, tuple(x.shape), x.dtype, tuple(projection_layer.weight.shape),
                    type(projection_layer.quant_method).__name__,
                )
            state.hits[f"native_{reason}"] += 1
            return self._native(x, kwargs)
        load_kernels()
        step = get_forward_context().denoise_step_idx
        if step is None:
            state.hits["native_no_step"] += 1
            return self._native(x, kwargs)

        indices = kwargs["combined_indices"].contiguous().view(-1).long()
        shift, scale, gate, shift_ff, scale_ff, gate_ff = self.adaln_proj(kwargs["t_emb"])
        if shift.dtype != torch.bfloat16:
            state.hits["native_table_dtype"] += 1
            return self._native(x, kwargs)
        norm = self.norm1
        pending = kwargs.get("pending_gate")
        residual = x.unsqueeze(0)
        if pending is None:
            quant, token_scale = ops.f2bc_fast_norm(
                residual, norm.weight, scale, shift, indices, eps=norm.variance_epsilon,
            )
        else:
            prev_gate, branch = pending
            residual, quant, token_scale = ops.f2bc_fast_res(
                residual, branch.unsqueeze(0), prev_gate, norm.weight, scale, shift, indices,
                eps=norm.variance_epsilon, flags=0,
            )

        cos, sin = rotary_pair(kwargs["rope_table"], state)
        if getattr(self, "_nz", None) is not None:
            (q, k, v), fc1 = self._nz
            state.hits["nz_blocks"] += 1
        else:
            q, k, v = split_qkv(self.attn.qkv_proj)
            fc1 = projection(self.mlp.fc1)
        attention = SimpleNamespace(
            to_q=q, to_k=k, to_v=v, to_out=(projection(self.attn.out_proj), nn.Identity()),
            norm_q=SimpleNamespace(weight=self.attn.q_norm.weight, eps=self.attn.q_norm.variance_epsilon),
            norm_k=self.attn.k_norm, _block_idx=self.layer_index,
        )
        output = self.sp8.run_sp8(
            attention, quant, token_scale, residual.shape, cos, sin, get_sp_group().ulysses_group,
            pad=kwargs["packed_total"] - kwargs["max_seqlen"], sq_splits=None,
            split_chunks=(2, 3, 2), step=step, quant_matmul=matmul, int8pv_ready=load_kernels,
            options=V6, hits=state.hits,
        )
        residual, quant, token_scale = ops.f2bc_fast_res(
            residual, output, gate, self.norm2.weight, scale_ff, shift_ff, indices,
            eps=self.norm2.variance_epsilon, flags=0,
        )
        gate_up = matmul(quant, token_scale, fc1, residual.shape)
        if hasattr(torch.ops.h3_quanta2a_ops, "swiglu_gate_first"):
            quant, token_scale = ops.swiglu_gate_first(gate_up)
            state.hits["gate_first"] += 1
        else:
            # An older xGen binary takes [up, gate] while Omni stores [gate, up].
            gate_part, up_part = gate_up.chunk(2, dim=-1)
            quant, token_scale = ops.swiglu_fast(torch.cat((up_part, gate_part), dim=-1))
        hidden = matmul(quant, token_scale, projection(self.mlp.fc2), x.shape)
        state.hits["sp8"] += 1
        state.hits["f2bc"] += 2
        state.hits["swiglu"] += 1
        if kwargs.get("defer_gate"):
            return residual[0], (gate_ff, hidden)
        return indexed_gate(residual[0], gate_ff, hidden, indices)


def accelerate_blocks(model):
    attention = SP8Attention()
    for i, block in enumerate(model.blocks):
        model.blocks[i] = XGenBlock(block, attention)


class XGenDiT(MiniMaxH3DiTModel):
    def __init__(self, od_config, quant_config=None, **kwargs):
        super().__init__(od_config, quant_config, **kwargs)
        parallel = od_config.parallel_config
        if ((parallel.ulysses_degree, parallel.ring_degree, parallel.tensor_parallel_size) == (8, 1, 1)
                and quant_config is not None):
            accelerate_blocks(self)

    def forward(self, **kwargs):
        state = REQUEST.get()
        if state is None:
            return super().forward(**kwargs)
        state.hits["dit"] += 1
        if state.steps and kwargs.get("control_rows") is None and kwargs.get("adaln_step") is None:
            key = getattr(kwargs.get("unique_timesteps"), "_h3_host_key", None)
            if key in state.steps:
                kwargs["adaln_step"] = state.steps[key]
                state.hits["adaln_step_reuse"] += 1
        if state.profiling and state.hits["dit"] == 1:
            with timed(state, "first_dit_forward"):
                return super().forward(**kwargs)
        return super().forward(**kwargs)
