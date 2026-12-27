# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT lossless fused SwiGLU for Diffusers MiniMax-H3 FeedForward blocks.

Diffusers ``SwiGLU`` computes ``hidden, gate = proj(x).chunk(2, dim=-1); hidden * silu(gate)``
whereas Ascend ``torch_npu.npu_swiglu(u, dim=-1)`` computes ``silu(u[..., :F]) * u[..., F:]``.
By swapping the two output halves of ``proj`` weights/scales/bias once at setup time,
``torch_npu.npu_swiglu(proj(x), dim=-1)`` runs with ZERO extra split/concat copy and works
identically for BF16, INT8, MXFP8, and MXFP4 linear projections!
"""

from __future__ import annotations

import logging
from types import MethodType

import torch
from diffusers.models.activations import SwiGLU

logger = logging.getLogger("xgen.npu_950.swiglu")


def _swap_halves_dim0_(tensor: torch.Tensor) -> None:
    half = tensor.shape[0] // 2
    first = tensor[:half].clone()
    tensor[:half].copy_(tensor[half:])
    tensor[half:].copy_(first)


def _swap_halves_dim1_(tensor: torch.Tensor) -> None:
    half = tensor.shape[1] // 2
    first = tensor[:, :half].clone()
    tensor[:, :half].copy_(tensor[:, half:])
    tensor[:, half:].copy_(first)


def _swap_proj_output_halves(proj: torch.nn.Module) -> bool:
    """Swap output halves of a Linear or quantized linear projection along output dim."""
    if getattr(proj, "_xgen_950_swiglu_swapped", False):
        return True
    if isinstance(proj, torch.nn.Linear):
        if proj.weight.ndim != 2 or proj.weight.shape[0] % 2 != 0:
            return False
        with torch.no_grad():
            _swap_halves_dim0_(proj.weight.data)
            if proj.bias is not None and proj.bias.shape[0] == proj.weight.shape[0]:
                _swap_halves_dim0_(proj.bias.data)
        proj._xgen_950_swiglu_swapped = True
        return True
    # Support x_base quantized linear modules (WeightQuantLinearModule / MXFP8 / MXFP4)
    # Weight may be stored as (N, K) or pre-transposed (K, N) depending on quant class.
    swap_fn = getattr(proj, "swap_output_halves_for_swiglu", None)
    if callable(swap_fn):
        if swap_fn():
            proj._xgen_950_swiglu_swapped = True
            return True
    return False


def _npu_swiglu_forward(self: SwiGLU, hidden_states: torch.Tensor) -> torch.Tensor:
    import torch_npu

    projected = self.proj(hidden_states)
    return torch_npu.npu_swiglu(projected, dim=-1)


def install_npu950_fused_swiglu(model: torch.nn.Module) -> int:
    """Install weight-swapped torch_npu.npu_swiglu across all SwiGLU modules in model."""
    count = 0
    for _, module in model.named_modules():
        if type(module) is SwiGLU and hasattr(module, "proj"):
            if getattr(module.proj, "_xgen_950_mx_quant_owner", False):
                continue
            if _swap_proj_output_halves(module.proj):
                if not hasattr(module, "_xgen_950_orig_forward"):
                    module._xgen_950_orig_forward = module.forward
                module.forward = MethodType(_npu_swiglu_forward, module)
                count += 1
    logger.info("Installed Ascend 950 fused SwiGLU on %d SwiGLU modules", count)
    return count


def _ffn_swiglu_mx_quant_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    import torch_npu

    u = self.net[0].proj(hidden_states)
    ori_shape = u.shape
    ori_dtype = u.dtype
    u2d = u.reshape(-1, ori_shape[-1])
    if u2d.dtype not in (torch.bfloat16, torch.float16):
        u2d = u2d.to(torch.bfloat16)
        ori_dtype = torch.bfloat16
    down = self.net[2]
    dst_type = self._xgen_950_swiglu_mx_dst_type
    scale_alg = self._xgen_950_swiglu_mx_scale_alg
    max_val = 7.25 if scale_alg == 2 else 0.0
    act_q, act_scale = torch_npu.npu_swiglu_mx_quant(
        u2d,
        activate_dim=-1,
        activate_left=False,
        swiglu_mode=0,
        axis=-1,
        dst_type=dst_type,
        round_mode="rint",
        scale_alg=scale_alg,
        max_dtype_value=max_val,
    )
    return down.forward_quantized(act_q, act_scale, (*ori_shape[:-1], ori_shape[-1] // 2), ori_dtype)


def install_npu950_swiglu_mx_quant(model: torch.nn.Module) -> int:
    """Fuse SwiGLU + MX dynamic quantization into CANN 9.3 native npu_swiglu_mx_quant.

    Requires un-swapped SwiGLU proj (uses activate_left=False matching Diffusers x0 * silu(x1)).
    """
    import torch_npu
    from diffusers.models.attention import FeedForward
    from x_base.operator.npu_950.quant_linear_950 import Mxfp4LinearModule950, Mxfp8LinearModule950

    count = 0
    for _, module in model.named_modules():
        if type(module) is not FeedForward or len(module.net) != 3:
            continue
        act, drop, down = module.net[0], module.net[1], module.net[2]
        if type(act) is not SwiGLU or getattr(act.proj, "_xgen_950_swiglu_swapped", False):
            continue
        if isinstance(down, Mxfp8LinearModule950):
            dst_type = torch_npu.float8_e4m3fn
            scale_alg = 0
        elif isinstance(down, Mxfp4LinearModule950) and not down.w4a8:
            dst_type = torch_npu.float4_e2m1fn_x2
            scale_alg = down.scale_alg
        else:
            continue
        if not hasattr(module, "_xgen_950_orig_ff_forward"):
            module._xgen_950_orig_ff_forward = module.forward
        act.proj._xgen_950_mx_quant_owner = True
        module._xgen_950_swiglu_mx_dst_type = dst_type
        module._xgen_950_swiglu_mx_scale_alg = scale_alg
        module.forward = MethodType(_ffn_swiglu_mx_quant_forward, module)
        count += 1
    logger.info("Installed CANN 9.3 native npu_swiglu_mx_quant fusion on %d FeedForward modules", count)
    return count
