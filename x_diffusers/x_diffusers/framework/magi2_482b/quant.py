"""Ascend 910B3 online W8A8 INT8 quantization for MAGI-2 482B DiT.

Strictly protects all sensitive & audio paths:
- Audio VAE (`EAR_VAE`), `PreAdapter` (`audio_embedder`), `PostAdapter` (`final_linear_audio`),
  `linear_g`, `sinks`, `HyperConnection (mHC)`, and `router` are NEVER quantized.
- For every multimodal (`num_modality == 3`) `GroupedLinear`, the `AUDIO` (index 1) weight
  slice is strictly kept in BF16 while `VIDEO` (0) and `TEXT` (2) use W8A8 INT8.
- Controlled by env vars (default OFF so lossless BF16 path stays unchanged):
  - ``MAGI2_QUANT_MOE=w8a8``: quantize `MultiHeadMoE.{W_gate_up, W_down}` to per-channel INT8
    (`[lE, K, N]` + BF16 `[lE, N]` scales for CANN 9.1 `npu_grouped_matmul` A8W8).
  - ``MAGI2_QUANT_LINEAR=w8a8``: quantize non-audio BF16 `GroupedLinear` weights to per-channel
    INT8 (`[K, N]` + FP32 `[N]` scales for `npu_quant_matmul`, with optional FRACTAL_NZ cast
    on resident NPU layers via ``MAGI2_QUANT_NZ=1``).
"""

from __future__ import annotations

import os
import time
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from . import parallel
from .magi2 import AUDIO, GroupedLinear, Magi2Transformer, MultiHeadMoE


QUANT_LINEAR_ATTRS = frozenset({
    "linear_qkv",
    "linear_proj",
    "split_linear",
    "merge_linear",
    "shared_gate_up_proj",
    "shared_down_proj",
    "modality_gate_up_proj",
    "modality_down_proj",
    "gate_up_proj",
    "down_proj",
})


class QuantGroupedLinearW8A8(nn.Module):
    """Drop-in W8A8 INT8 replacement for BF16 ``GroupedLinear`` (AUDIO slice stays BF16)."""

    def __init__(
        self,
        src: Optional[GroupedLinear],
        device: torch.device,
        *,
        weight_tensor: Optional[torch.Tensor] = None,
        in_features: int = 0,
        out_features: int = 0,
        num_modality: int = 1,
    ) -> None:
        super().__init__()
        import torch_npu

        if src is not None:
            in_features = src.in_features
            out_features = src.out_features
            num_modality = src.num_modality
            weight_tensor = src.weight.detach()
        assert weight_tensor is not None
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self._nz_cast_done = False

        if num_modality == 1:
            w = weight_tensor.to(device=device, dtype=torch.bfloat16).contiguous()
            wq, ws = torch_npu.npu_dynamic_quant(w)  # wq: [out, in] int8, ws: [out] fp32
            wq_t = wq.t().contiguous().cpu()  # [in, out] int8
            ws_cpu = ws.float().contiguous().cpu()
            del w, wq, ws
            self.weight_q = nn.Parameter(wq_t, requires_grad=False)
            self.register_buffer("weight_scale", ws_cpu)
        else:
            # 3 modalities: 0=VIDEO (W8A8), 1=AUDIO (strictly BF16!), 2=TEXT (W8A8)
            w_all = weight_tensor.view(num_modality, out_features, in_features)
            for idx, prefix in ((0, "m0"), (2, "m2")):
                w = w_all[idx].to(device=device, dtype=torch.bfloat16).contiguous()
                wq, ws = torch_npu.npu_dynamic_quant(w)
                self.register_parameter(f"{prefix}_weight_q", nn.Parameter(wq.t().contiguous().cpu(), requires_grad=False))
                self.register_buffer(f"{prefix}_weight_scale", ws.float().contiguous().cpu())
                del w, wq, ws
            self.audio_weight = nn.Parameter(w_all[AUDIO].to(torch.bfloat16).contiguous().cpu(), requires_grad=False)

    @classmethod
    @torch.no_grad()
    def from_weight_tensor(
        cls, weight_tensor: torch.Tensor, template: GroupedLinear, device: torch.device
    ) -> "QuantGroupedLinearW8A8":
        return cls(
            None,
            device,
            weight_tensor=weight_tensor,
            in_features=template.in_features,
            out_features=template.out_features,
            num_modality=template.num_modality,
        )

    def maybe_cast_fractal_nz(self) -> None:
        """Cast resident NPU INT8 weights to FRACTAL_NZ (format 29) when beneficial on 910B3."""
        if self._nz_cast_done or os.environ.get("MAGI2_QUANT_NZ", "1") == "0":
            return
        # op-wiki 910B3 rule: FRACTAL_NZ gives ~1.71x on out in [2048..12288]; skip huge N >= 14336.
        if self.out_features < 2048 or self.out_features > 12288:
            self._nz_cast_done = True
            return
        import torch_npu

        if self.num_modality == 1 and self.weight_q.device.type == "npu":
            self.weight_q.data = torch_npu.npu_format_cast(self.weight_q.data, 29)
            self._nz_cast_done = True
        elif self.num_modality > 1 and self.m0_weight_q.device.type == "npu":
            self.m0_weight_q.data = torch_npu.npu_format_cast(self.m0_weight_q.data, 29)
            self.m2_weight_q.data = torch_npu.npu_format_cast(self.m2_weight_q.data, 29)
            self._nz_cast_done = True

    @staticmethod
    def _qmm(x: torch.Tensor, wq_t: torch.Tensor, ws: torch.Tensor) -> torch.Tensor:
        import torch_npu

        if x.shape[0] == 0:
            return x.new_empty(0, wq_t.shape[1])
        xq, xs = torch_npu.npu_dynamic_quant(x)
        return torch_npu.npu_quant_matmul(xq, wq_t, ws, pertoken_scale=xs, output_dtype=x.dtype)

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if self.num_modality == 1:
            return self._qmm(x, self.weight_q, self.weight_scale)
        out = x.new_empty(x.shape[0], self.out_features)
        splits_in = x.split(sizes)
        splits_out = out.split(sizes)
        if splits_in[0].shape[0]:
            splits_out[0].copy_(self._qmm(splits_in[0], self.m0_weight_q, self.m0_weight_scale))
        if splits_in[1].shape[0]:
            # AUDIO modality strictly stays BF16!
            torch.mm(splits_in[1], self.audio_weight.t(), out=splits_out[1])
        if splits_in[2].shape[0]:
            splits_out[2].copy_(self._qmm(splits_in[2], self.m2_weight_q, self.m2_weight_scale))
        return out

    def forward_after_swiglu7(self, gate_up: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        """Fused ClippedSwiGLU + INT8 dynamic quant + npu_quant_matmul (AUDIO slice strictly stays BF16!)."""
        import torch_npu
        from . import fused_ops
        from .magi2 import swiglu7

        if not fused_ops.clipped_swiglu_quant_beneficial(gate_up):
            return self.forward(swiglu7(gate_up).to(gate_up.dtype), sizes)
        if self.num_modality == 1:
            if gate_up.shape[0] == 0:
                return gate_up.new_empty(0, self.out_features)
            xq, xs = fused_ops.clipped_swiglu_quant(gate_up)
            return torch_npu.npu_quant_matmul(
                xq, self.weight_q, self.weight_scale, pertoken_scale=xs, output_dtype=gate_up.dtype
            )
        out = gate_up.new_empty(gate_up.shape[0], self.out_features)
        splits_in = gate_up.split(sizes)
        splits_out = out.split(sizes)
        if splits_in[0].shape[0]:
            xq, xs = fused_ops.clipped_swiglu_quant(splits_in[0])
            splits_out[0].copy_(
                torch_npu.npu_quant_matmul(
                    xq, self.m0_weight_q, self.m0_weight_scale, pertoken_scale=xs, output_dtype=gate_up.dtype
                )
            )
        if splits_in[1].shape[0]:
            # AUDIO modality strictly stays BF16!
            torch.mm(swiglu7(splits_in[1]).to(gate_up.dtype), self.audio_weight.t(), out=splits_out[1])
        if splits_in[2].shape[0]:
            xq, xs = fused_ops.clipped_swiglu_quant(splits_in[2])
            splits_out[2].copy_(
                torch_npu.npu_quant_matmul(
                    xq, self.m2_weight_q, self.m2_weight_scale, pertoken_scale=xs, output_dtype=gate_up.dtype
                )
            )
        return out


@torch.no_grad()
def quantize_expert_tensor_w8a8(weight_bf16: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one [lE, N, K] BF16 expert tensor on NPU -> ([lE, K, N] int8 CPU, [lE, N] bf16 CPU)."""
    import torch_npu

    lE, n_out, k_in = weight_bf16.shape
    w = weight_bf16.detach().to(device=device, dtype=torch.bfloat16)
    wq, ws = torch_npu.npu_dynamic_quant(w.view(-1, k_in))
    wq_t = wq.view(lE, n_out, k_in).transpose(1, 2).contiguous().cpu()
    ws_bf16 = ws.view(lE, n_out).to(torch.bfloat16).contiguous().cpu()
    del w, wq, ws
    return wq_t, ws_bf16


@torch.no_grad()
def _quantize_moe_module_w8a8(moe: MultiHeadMoE, device: torch.device) -> None:
    """Replace moe.W_gate_up & moe.W_down with pre-transposed [lE, K, N] int8 + [lE, N] bf16 scale."""
    if moe.W_gate_up.dtype == torch.int8:
        return
    wq_gu_t, ws_gu_bf16 = quantize_expert_tensor_w8a8(moe.W_gate_up, device)
    wq_dn_t, ws_dn_bf16 = quantize_expert_tensor_w8a8(moe.W_down, device)
    moe.W_gate_up = nn.Parameter(wq_gu_t, requires_grad=False)
    moe.W_down = nn.Parameter(wq_dn_t, requires_grad=False)
    moe.register_buffer("W_gate_up_scale", ws_gu_bf16)
    moe.register_buffer("W_down_scale", ws_dn_bf16)
    moe.quant_mode = "w8a8"


@torch.no_grad()
def quantize_model_for_npu(model: Magi2Transformer, device: torch.device) -> dict[str, int]:
    """Apply requested online W8A8 quantization to CPU-backed MAGI-2 model before prefetch install."""
    if device.type != "npu":
        return {"moe": 0, "linear": 0}
    quant_moe = os.environ.get("MAGI2_QUANT_MOE", "off").strip().lower()
    quant_linear = os.environ.get("MAGI2_QUANT_LINEAR", "off").strip().lower()
    if quant_moe not in ("off", "w8a8"):
        raise ValueError(f"Unsupported MAGI2_QUANT_MOE={quant_moe!r} (expected 'off' or 'w8a8')")
    if quant_linear not in ("off", "w8a8"):
        raise ValueError(f"Unsupported MAGI2_QUANT_LINEAR={quant_linear!r} (expected 'off' or 'w8a8')")
    if quant_moe == "off" and quant_linear == "off":
        return {"moe": 0, "linear": 0}

    t0 = time.perf_counter()
    n_moe = 0
    n_lin = 0
    # Optional skip of first/last dense layers if needed for precision tuning
    skip_dense_linear = os.environ.get("MAGI2_QUANT_SKIP_DENSE_LAYERS", "0") == "1"

    for li, layer in enumerate(model.block.layers):
        is_moe_layer = hasattr(layer.mlp, "moe_mlp")
        if quant_moe == "w8a8" and is_moe_layer:
            _quantize_moe_module_w8a8(layer.mlp.moe_mlp, device)
            n_moe += 1
            if parallel.is_main() and (n_moe == 1 or n_moe % 12 == 0):
                print(f"[magi2] quantizing MoE layer {n_moe}/36 ({time.perf_counter() - t0:.1f}s)...", flush=True)

        if quant_linear == "w8a8" and not (skip_dense_linear and not is_moe_layer):
            # Attention: linear_qkv, linear_proj (linear_g is FP32, untouched!)
            for attr in ("linear_qkv", "linear_proj"):
                mod = getattr(layer.attention, attr)
                if isinstance(mod, GroupedLinear) and mod.weight.dtype == torch.bfloat16:
                    setattr(layer.attention, attr, QuantGroupedLinearW8A8(mod, device))
                    n_lin += 1
            # MLP: MoE non-audio linears or Dense MLP linears (AUDIO slice stays BF16!)
            if is_moe_layer:
                for attr in (
                    "split_linear",
                    "merge_linear",
                    "shared_gate_up_proj",
                    "shared_down_proj",
                    "modality_gate_up_proj",
                    "modality_down_proj",
                ):
                    mod = getattr(layer.mlp, attr)
                    if isinstance(mod, GroupedLinear) and mod.weight.dtype == torch.bfloat16:
                        setattr(layer.mlp, attr, QuantGroupedLinearW8A8(mod, device))
                        n_lin += 1
            else:
                for attr in ("gate_up_proj", "down_proj"):
                    mod = getattr(layer.mlp, attr)
                    if isinstance(mod, GroupedLinear) and mod.weight.dtype == torch.bfloat16:
                        setattr(layer.mlp, attr, QuantGroupedLinearW8A8(mod, device))
                        n_lin += 1
    torch.npu.empty_cache()

    if parallel.is_main():
        print(
            f"[magi2] online NPU W8A8 quantized moe={n_moe} linear={n_lin} "
            f"(audio slices kept BF16, mHC/router/sinks/adapters kept FP32) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
    return {"moe": n_moe, "linear": n_lin}


def finalize_resident_nz(modules) -> None:
    """Cast resident NPU QuantGroupedLinearW8A8 modules to FRACTAL_NZ (format 29)."""
    for root in modules:
        for mod in root.modules():
            if isinstance(mod, QuantGroupedLinearW8A8):
                mod.maybe_cast_fractal_nz()
