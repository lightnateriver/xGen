"""Opt-in H3 SP8 inference. Bind once after the Python prime and NZ preparation."""
import os
import struct
from contextlib import contextmanager
from threading import Lock

from . import prepare_block


_B3 = {
    "H3_QUANT_A2A": "1", "H3_QUANT_A2A_PIPE": "1", "H3_QUANT_A2A_LAG": "0",
    "H3_QUANT_A2A_SPLIT": "2,3,2", "H3_QUANTA2A_FUSED_OPS": "1",
    "H3_QK_ROPE_V2": "1", "H3_QK_ROPE_V2_MODE": "5",
    "H3_FUSED_RESIDUAL_NORM": "1", "H3_FUSED_FINALNORM_OSEND": "1",
    "H3_F2BC_FAST": "1", "H3_SWIGLU_FAST": "1", "H3_VC_INT8_PV": "32",
    "H3_VC_INT8_PV_MIN_STEP": "1", "H3_VC_INT8_PV_7BIT_MIN_STEP": "3",
    "H3_VC_KGROUP": "32", "H3_VC_KGROUP_MIN_STEP": "3",
}
_B3_DEFAULTS = {
    "H3_F2BC_FAST_EXACT_RES": "0", "H3_SWIGLU_FAST_TILE": "4800",
    "H3_VC_INT8_PV_MIN_LAYER": "0", "H3_VC_INT8_PV_MAX_LAYER": "50",
    "H3_VC_INT8_PV_MAX_STEP": "999", "H3_VC_KGROUP_MAX_LAYER": "50",
    "H3_SP8_SQ_SPLITS": "",
}
_ORIGINAL = (2, 3, 2)


def _vq_stream(npu, device, b3, policy):
    if policy == "off":
        return None
    if not b3 or policy not in ("pack", "unpack"):
        raise ValueError("VQ overlap requires B3 and a pack or unpack policy")
    return npu.Stream(device=device)


def _check_config(b3):
    if b3:
        for name, value in {**_B3, **_B3_DEFAULTS}.items():
            if os.environ.get(name, _B3_DEFAULTS.get(name)) != value:
                raise ValueError(f"Unqualified B3 setting {name}, expected {value}")
    elif any(os.environ.get(name, "0") != "0" for name in
             ("H3_QUANT_A2A", "H3_QUANT_A2A_PIPE", "H3_FUSED_RESIDUAL_NORM")):
        raise ValueError("B1 requires the BF16 PHAA2 path")


def _binding(model):
    # The executor borrows storage. Reject changed modules or hooks between requests.
    import torch

    hooks = torch.nn.modules.module
    if (model.training or getattr(model, "peft_config", None) or
            getattr(hooks, "_global_forward_hooks", None) or
            getattr(hooks, "_global_forward_pre_hooks", None)):
        raise ValueError("Requires a resident inference model without adapters or global hooks")
    result = []
    for block in model.transformer_blocks:
        if block.training:
            raise ValueError("Transformer blocks must be in evaluation mode")
        for m in block.modules():
            if m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m):
                raise ValueError(f"Hook or custom forward on {type(m).__name__}")
            # Frozen INT8 wrappers can be constructed after model.eval(). Their
            # arithmetic is independent of the wrapper's own training flag.
            if isinstance(m, torch.nn.Dropout) and m.training and m.p:
                raise ValueError("Active dropout requires the original path")
        result.append((id(block), id(block.attn.processor), id(block.attn.parallel_manager.sp_group)))
        result.extend((id(p), p.data_ptr(), p.device, p.dtype, tuple(p.shape))
                      for p in block.parameters())
    return tuple(result)


def _b3_buffers(processor, heads):
    import torch

    pools = [p for p in processor._quant_a2a_pool.values()
             if "int8pv_key" in p and len(p.get("k_r", ())) == 3]
    if len(pools) != 1:
        raise ValueError("Prime one B3 sequence geometry before preparing a plan")
    p = pools[0]
    _, padded, kv, real = p["int8pv_key"]
    tail = kv - real
    if kv != (real + 4095) // 4096 * 4096 or not 4096 <= kv <= 262144:
        raise ValueError("Unsupported INT8-PV length")

    def allocate(example):
        return [example.new_empty((8, h, example.size(2), 128)) for h in heads]

    def marker(tag):
        # The VC ABI stores mode and optional tail words in an FP32 scale tensor.
        raw = struct.pack("<II", tag | 32, (0x574C0000 | tail) if tail >= 256 else 0)
        return torch.tensor(struct.unpack("<ff", raw), device=p["vh_r"].device, dtype=torch.float32)

    buffers = [p["vh_r"], p["qi_r"], *allocate(p["k_r"][0]), *allocate(p["o_r"][0])]
    return buffers, [marker(0x49505600), marker(0x49505700)], (padded, real)


class H3StackPlan:
    """One frozen transformer, one SP group and one ordered inference stream."""

    def __init__(self, model, native, *, gemm_mask=0, late_heads=_ORIGINAL,
                 leading_heads=4, fuse_norm1=False, vq_overlap="off"):
        import torch
        import torch_npu
        from x_base.operator.matmul import WeightQuantLinearModule
        from x_base.operator.npu_fusion import capabilities

        if not hasattr(native, "forward_stack") or len(model.transformer_blocks) != 50:
            raise ValueError("Requires a stack build and 50 layers")
        self._model = model
        self._lock = Lock()
        self._binding = _binding(model)
        self._native = native
        self._cache = getattr(model, "_adaln_cache", None)
        self._geometry = None
        self._stream = torch.npu.current_stream()
        self._step = 0
        device = model.transformer_blocks[0].attn.to_q.weight.device
        name = torch.npu.get_device_name(device)
        if name not in ("Ascend910B1", "Ascend910B3"):
            raise ValueError("Only 910B1 and 910B3 are covered")
        self._b3 = name == "Ascend910B3"
        _check_config(self._b3)
        if self._cache is None or getattr(model, "_h3_sp8_sq_splits", None) is not None:
            raise ValueError("Requires cached AdaLN tables and equal SP8 slices")
        if not hasattr(capabilities, "get_vector_blocks"):
            raise ValueError("Use the hardware-aware v0.7.2-temp fusion runtime (cbdea3c)")
        blocks = capabilities.get_vector_blocks(device)
        if blocks != (40 if self._b3 else 48):
            raise ValueError("Unexpected vector core count")
        if self._b3:
            from x_base.operator.vc_attention import is_vc_int8pv_ready
            if not is_vc_int8pv_ready():
                raise ValueError("The VC INT8-PV override must already be active")
        late_heads = tuple(late_heads)
        if not self._b3 and (gemm_mask or late_heads != _ORIGINAL):
            raise ValueError("GEMM selection and P7 splits require the B3 path")
        if self._b3 and (leading_heads != 4 or fuse_norm1):
            raise ValueError("PHAA2 tuning requires the B1 path")
        if late_heads not in (_ORIGINAL, (2, 4, 1), (3, 3, 1), (1, 5, 1)):
            raise ValueError("Unsupported head partition")
        if gemm_mask not in (0, 1, 4, 5, 14, 15):
            raise ValueError("Unsupported GEMM selection")
        self._vq_stream = _vq_stream(torch.npu, device, self._b3, vq_overlap)

        def bind(heads):
            buffers, magic = [], []
            if self._b3:
                buffers, magic, self._geometry = _b3_buffers(
                    model.transformer_blocks[0].attn.processor, heads)
            layers = []
            for block in model.transformer_blocks:
                attn = block.attn
                if (attn.parallel_manager.sp_size != 8 or attn.norm_q.eps != attn.norm_k.eps or
                        getattr(attn, "_h3_attention_backend", None) is not None or
                        getattr(attn, "_h3_phaa_fp8", False)):
                    raise ValueError("Requires native SP8 VC attention")
                for p in block.modules():
                    if type(p) is WeightQuantLinearModule and (
                            torch_npu.get_npu_format(p.weight) != 29 or p.bias is not None):
                        raise ValueError("Prepare bias-free NZ29 weights before binding")
                layer = prepare_block(block, native, allow_current_stream=self._b3)
                layer.configure(2 if self._b3 else 1, blocks, buffers, magic)
                if self._b3:
                    layer.select_gemm(gemm_mask)
                    if self._vq_stream is not None:
                        layer.select_vq_stream(self._vq_stream.stream_id, self._vq_stream.device_index,
                                               vq_overlap == "unpack")
                else:
                    layer.select_phaa(leading_heads, fuse_norm1)
                layers.append(layer)
            return layers

        self._early = bind(_ORIGINAL)
        self._late = self._early if late_heads == _ORIGINAL else bind(late_heads)

    @contextmanager
    def request(self):
        """Use on all eight ranks for one request. Always restore the Python path."""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Concurrent requests cannot share a stack plan")
        model = self._model
        try:
            if getattr(model, "_h3_native_stack", None) is not None:
                raise RuntimeError("An H3 stack plan is already active")
            _check_config(self._b3)
            if self._binding != _binding(model) or self._cache is not model._adaln_cache:
                raise RuntimeError("Transformer changed, prepare a fresh plan")
            self._step = 0
            model._h3_native_stack = self
            try:
                yield
                if self._step != 20:
                    raise RuntimeError(f"Expected 20 DiT evaluations, observed {self._step}")
            finally:
                del model._h3_native_stack
        finally:
            self._lock.release()

    def __call__(self, model, x, temb, indices, rotary, mask):
        import torch
        from x_base import attention_manager, get_pad, get_phaa_split_num, is_phaa_enabled

        if (model is not self._model or mask is not None or torch.is_grad_enabled()
                or not getattr(model, "_h3_request_active", False)
                or not self._cache.has_current or self._step >= 20
                or torch.npu.current_stream() != self._stream):
            raise RuntimeError("Unsupported H3 stack request or stream")
        if self._b3 and getattr(model, "_h3_step_idx", None) != self._step:
            raise RuntimeError("Unexpected INT8-PV step")
        if (not attention_manager.is_vc_attention or not is_phaa_enabled()
                or get_phaa_split_num() != (7 if self._b3 else 2)):
            raise ValueError("Requires VC and the matching PHAA configuration")
        pad = get_pad("mmh3_seq")
        total = x.size(1) * 8
        if self._geometry is not None and self._geometry != (total, total - pad):
            raise RuntimeError("Prime and bind again for a different SP geometry")
        tables = [list(b.adaln_proj(temb)) for b in model.transformer_blocks]
        layers = self._early if self._step < 3 else self._late
        result = self._native.forward_stack(layers, x, tables, indices, *rotary, pad, self._step)
        self._step += 1
        return result
