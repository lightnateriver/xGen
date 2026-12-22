# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT (CANN 9.3+) native MXFP8, MXFP4, and MXFP4 Dual-Scale Linear modules.

Matches the CANN 9.3.0.P253 / vLLM-Omni A5 operator contracts:
- MXFP8:           npu_dynamic_mx_quant(float8_e4m3fn) + npu_quant_matmul(group_sizes=[1,1,32])
- MXFP4 (OCP/UOS): npu_dynamic_mx_quant(float4_e2m1fn_x2) + npu_quant_matmul(group_sizes=[1,1,32])
- MXFP4 W4A8:      MXFP8 activations x MXFP4 weights (group_sizes=[0,0,32])
- MXFP4 DualScale: npu_dynamic_dual_level_mx_quant + FRACTAL_NZ(29) + npu_dual_level_quant_matmul
"""

from __future__ import annotations

import os

import torch
from torch import nn


def _ensure_mx_scale_3d(scale: torch.Tensor) -> torch.Tensor:
    """Normalize MX scale tensor to 3D (N, K_pairs, 2).

    CANN 9.3 npu_dynamic_mx_quant already returns (N, ceil(K/64), 2) uint8;
    older builds return 2D (N, K//32) which we pad to even K_groups and fold.
    """
    if scale.ndim == 3 and scale.shape[-1] == 2:
        return scale
    n, k_groups = scale.shape
    if k_groups % 2 == 1:
        pad = torch.zeros(n, 1, dtype=scale.dtype, device=scale.device)
        scale = torch.cat([scale, pad], dim=1)
    return scale.reshape(n, -1, 2)


class Mxfp8LinearModule950(nn.Module):
    """Ascend 950 DT native W8A8 MXFP8 online dynamic-quant linear layer."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, name: str | None = None):
        super().__init__()
        import torch_npu

        w_npu = weight.npu() if weight.device.type != "npu" else weight
        if w_npu.dtype not in (torch.bfloat16, torch.float16):
            w_npu = w_npu.to(torch.bfloat16)
        self.out_features, self.in_features = w_npu.shape
        self.name = name

        w_fp8, w_scale_raw = torch_npu.npu_dynamic_mx_quant(w_npu, dst_type=torch_npu.float8_e4m3fn)
        w_scale_3d = _ensure_mx_scale_3d(w_scale_raw)
        w_scale = w_scale_3d.transpose(0, 1).contiguous()
        w_fp8 = w_fp8.transpose(0, 1).contiguous()

        self.register_parameter("weight", nn.Parameter(w_fp8, requires_grad=False))
        self.register_parameter("weight_scale", nn.Parameter(w_scale, requires_grad=False))
        if bias is not None:
            b_npu = bias.to(device=w_fp8.device, dtype=torch.float32).contiguous()
            self.register_parameter("bias", nn.Parameter(b_npu, requires_grad=False))
        else:
            self.register_parameter("bias", None)

    def swap_output_halves_for_swiglu(self) -> bool:
        if self.weight.ndim != 2 or self.weight.shape[1] % 2 != 0:
            return False
        half = self.weight.shape[1] // 2
        with torch.no_grad():
            # weight is (K, N); weight_scale is (S/2, N, 2)
            first_w = self.weight.data[:, :half].clone()
            self.weight.data[:, :half].copy_(self.weight.data[:, half:])
            self.weight.data[:, half:].copy_(first_w)

            first_s = self.weight_scale.data[:, :half, :].clone()
            self.weight_scale.data[:, :half, :].copy_(self.weight_scale.data[:, half:, :])
            self.weight_scale.data[:, half:, :].copy_(first_s)

            if self.bias is not None and self.bias.shape[0] == self.weight.shape[1]:
                first_b = self.bias.data[:half].clone()
                self.bias.data[:half].copy_(self.bias.data[half:])
                self.bias.data[half:].copy_(first_b)
        return True

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        ori_shape: tuple[int, ...],
        ori_dtype: torch.dtype,
    ) -> torch.Tensor:
        import torch_npu

        bias = self.bias
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        out = torch_npu.npu_quant_matmul(
            x_q,
            self.weight,
            self.weight_scale,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=x_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=ori_dtype,
            group_sizes=[1, 1, 32],
        )
        return out.reshape(*ori_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch_npu

        ori_shape = x.shape
        ori_dtype = x.dtype
        x2d = x.reshape(-1, ori_shape[-1])
        if x2d.dtype not in (torch.bfloat16, torch.float16):
            x2d = x2d.to(torch.bfloat16)
            ori_dtype = torch.bfloat16
        x_q, x_scale = torch_npu.npu_dynamic_mx_quant(x2d, dst_type=torch_npu.float8_e4m3fn)
        return self.forward_quantized(x_q, x_scale, ori_shape, ori_dtype)


class Mxfp4LinearModule950(nn.Module):
    """Ascend 950 DT native W4A4 MXFP4 (OCP scale_alg=0 or UOS scale_alg=2) / W4A8 linear layer."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        name: str | None = None,
        scale_alg: int | None = None,
        w4a8: bool | None = None,
    ):
        super().__init__()
        import torch_npu

        if scale_alg is None:
            scale_alg = int(os.environ.get("XGEN_950_MXFP4_SCALE_ALG", "0"))
        if w4a8 is None:
            w4a8 = os.environ.get("XGEN_950_MXFP4_W4A8", "0") == "1"
        self.scale_alg = scale_alg
        self.w4a8 = w4a8
        self.name = name

        w_npu = weight.npu() if weight.device.type != "npu" else weight
        if w_npu.dtype not in (torch.bfloat16, torch.float16):
            w_npu = w_npu.to(torch.bfloat16)
        self.out_features, self.in_features = w_npu.shape

        kw = {"dst_type_max": 7.25} if self.scale_alg == 2 else {}
        w_fp4, w_scale_raw = torch_npu.npu_dynamic_mx_quant(
            w_npu,
            dst_type=torch_npu.float4_e2m1fn_x2,
            axis=-1,
            block_size=32,
            round_mode="rint",
            scale_alg=self.scale_alg,
            **kw,
        )
        w_scale = _ensure_mx_scale_3d(w_scale_raw).contiguous()

        self.register_parameter("weight", nn.Parameter(w_fp4, requires_grad=False))
        self.register_parameter("weight_scale", nn.Parameter(w_scale, requires_grad=False))
        if bias is not None:
            b_npu = bias.to(device=w_fp4.device, dtype=torch.float32).contiguous()
            self.register_parameter("bias", nn.Parameter(b_npu, requires_grad=False))
        else:
            self.register_parameter("bias", None)

    def swap_output_halves_for_swiglu(self) -> bool:
        if self.weight.ndim != 2 or self.weight.shape[0] % 2 != 0:
            return False
        half = self.weight.shape[0] // 2
        with torch.no_grad():
            # weight is (N, K//2) packed; weight_scale is (N, S/2, 2)
            first_w = self.weight.data[:half].clone()
            self.weight.data[:half].copy_(self.weight.data[half:])
            self.weight.data[half:].copy_(first_w)

            first_s = self.weight_scale.data[:half].clone()
            self.weight_scale.data[:half].copy_(self.weight_scale.data[half:])
            self.weight_scale.data[half:].copy_(first_s)

            if self.bias is not None and self.bias.shape[0] == self.weight.shape[0]:
                first_b = self.bias.data[:half].clone()
                self.bias.data[:half].copy_(self.bias.data[half:])
                self.bias.data[half:].copy_(first_b)
        return True

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        ori_shape: tuple[int, ...],
        ori_dtype: torch.dtype,
    ) -> torch.Tensor:
        import torch_npu

        if self.w4a8:
            bias = self.bias.to(torch.bfloat16).reshape(1, -1) if self.bias is not None else None
            out = torch_npu.npu_quant_matmul(
                x_q,
                self.weight.transpose(0, 1),
                self.weight_scale.transpose(0, 1),
                scale_dtype=torch_npu.float8_e8m0fnu,
                x2_dtype=torch_npu.float4_e2m1fn_x2,
                pertoken_scale=x_scale,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                bias=bias,
                output_dtype=torch.bfloat16,
                group_sizes=[0, 0, 32],
            ).to(ori_dtype)
            return out.reshape(*ori_shape[:-1], self.out_features)

        bias = self.bias
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        out = torch_npu.npu_quant_matmul(
            x_q,
            self.weight.transpose(0, 1),
            self.weight_scale.transpose(0, 1),
            scale_dtype=torch_npu.float8_e8m0fnu,
            x1_dtype=torch_npu.float4_e2m1fn_x2,
            x2_dtype=torch_npu.float4_e2m1fn_x2,
            pertoken_scale=x_scale,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            bias=bias,
            output_dtype=ori_dtype,
            group_sizes=[1, 1, 32],
        )
        return out.reshape(*ori_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch_npu

        ori_shape = x.shape
        ori_dtype = x.dtype
        x2d = x.reshape(-1, ori_shape[-1])
        if x2d.dtype not in (torch.bfloat16, torch.float16):
            x2d = x2d.to(torch.bfloat16)
            ori_dtype = torch.bfloat16
        if self.w4a8:
            x_q, x_scale = torch_npu.npu_dynamic_mx_quant(
                x2d, dst_type=torch_npu.float8_e4m3fn, axis=-1, block_size=32, round_mode="rint", scale_alg=0
            )
        else:
            kw = {"dst_type_max": 7.25} if self.scale_alg == 2 else {}
            x_q, x_scale = torch_npu.npu_dynamic_mx_quant(
                x2d,
                dst_type=torch_npu.float4_e2m1fn_x2,
                axis=-1,
                block_size=32,
                round_mode="rint",
                scale_alg=self.scale_alg,
                **kw,
            )
        return self.forward_quantized(x_q, x_scale, ori_shape, ori_dtype)


class Mxfp4DualScaleLinearModule950(nn.Module):
    """Ascend 950 DT native W4A4 MXFP4 Dual-Scale (FRACTAL_NZ weight) online linear layer."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, name: str | None = None):
        super().__init__()
        import torch_npu
        from x_base.device import set_ascend_allow_internal_format

        w_npu = weight.npu() if weight.device.type != "npu" else weight
        if w_npu.dtype not in (torch.bfloat16, torch.float16):
            w_npu = w_npu.to(torch.bfloat16)
        self.out_features, self.in_features = w_npu.shape
        self.name = name

        w_fp4, w_l0, w_l1 = torch_npu.npu_dynamic_dual_level_mx_quant(w_npu, smooth_scale=None)
        prev_allow = set_ascend_allow_internal_format(True)
        try:
            w_nz = torch_npu.npu_format_cast(w_fp4.view(torch.int8), 29, customize_dtype=torch.int8)
        finally:
            set_ascend_allow_internal_format(prev_allow)

        s_fine = _ensure_mx_scale_3d(w_l1).contiguous()
        s_coarse = w_l0.reshape(w_l0.shape[0], -1).transpose(0, 1).contiguous()
        mul_scale = torch.ones(self.in_features, dtype=torch.bfloat16, device=w_nz.device)

        self.register_parameter("weight", nn.Parameter(w_nz, requires_grad=False))
        self.register_parameter("weight_scale", nn.Parameter(s_fine, requires_grad=False))
        self.register_parameter("weight_dual_scale", nn.Parameter(s_coarse, requires_grad=False))
        self.register_parameter("mul_scale", nn.Parameter(mul_scale, requires_grad=False))
        if bias is not None:
            b_npu = bias.to(device=w_nz.device, dtype=torch.float32).contiguous()
            self.register_parameter("bias", nn.Parameter(b_npu, requires_grad=False))
        else:
            self.register_parameter("bias", None)

    def swap_output_halves_for_swiglu(self) -> bool:
        # FRACTAL_NZ packed FP4 weight cannot be trivially row-swapped after format_cast.
        return False

    def forward_quantized(
        self,
        x_q: torch.Tensor,
        l0: torch.Tensor,
        l1: torch.Tensor,
        ori_shape: tuple[int, ...],
        ori_dtype: torch.dtype,
    ) -> torch.Tensor:
        import torch_npu

        bias = self.bias
        if bias is not None and bias.dtype != torch.float32:
            bias = bias.to(torch.float32)
        out = torch_npu.npu_dual_level_quant_matmul(
            x_q,
            self.weight,
            l0,
            self.weight_dual_scale,
            l1,
            self.weight_scale,
            bias=bias,
            output_dtype=ori_dtype,
        )
        return out.reshape(*ori_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch_npu

        ori_shape = x.shape
        ori_dtype = x.dtype
        x2d = x.reshape(-1, ori_shape[-1])
        if x2d.dtype not in (torch.bfloat16, torch.float16):
            x2d = x2d.to(torch.bfloat16)
            ori_dtype = torch.bfloat16
        smooth = self.mul_scale.to(x2d.dtype)
        x_q, l0, l1 = torch_npu.npu_dynamic_dual_level_mx_quant(x2d, smooth_scale=smooth)
        return self.forward_quantized(x_q, l0, l1, ori_shape, ori_dtype)
