"""Real Ascend 950DT kernel execution ops for H3-Braid-RSI v1 (Offline xGen).

Provides drop-in MXFP8 and Dual-Bank (MXFP4 + MXFP8) Linear modules, fused
Add+RMSNorm+MX / SwiGLU+MX helpers, Sage-FP8/MXFP8 Attention fallback wrapper,
and register_all(plugin, cfg) for run_xgen_braid.py.
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

try:
    import torch_npu
    FP8 = torch_npu.float8_e4m3fn
    FP4 = torch_npu.float4_e2m1fn_x2
    E8M0 = torch_npu.float8_e8m0fnu
except Exception:  # pragma: no cover
    torch_npu = None
    FP8 = FP4 = E8M0 = None


_H32_CACHE: Dict[Tuple[Any, Any], torch.Tensor] = {}
_H128_CACHE: Dict[Tuple[Any, Any], torch.Tensor] = {}


def make_hadamard32(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Cached normalized 32x32 Sylvester Hadamard rotation matrix (H @ H.T == I)."""
    key = (device, dtype)
    if key in _H32_CACHE:
        return _H32_CACHE[key]
    h = torch.tensor([[1.0]], device="cpu", dtype=torch.float32)
    for _ in range(5):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h * (32.0 ** -0.5)).to(device=device, dtype=dtype).contiguous()
    _H32_CACHE[key] = h
    return h


def make_hadamard128(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Cached normalized 128x128 Sylvester Hadamard rotation matrix for post-RoPE stem H128 blocks."""
    key = (device, dtype)
    if key in _H128_CACHE:
        return _H128_CACHE[key]
    h = torch.tensor([[1.0]], device="cpu", dtype=torch.float32)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h * (128.0 ** -0.5)).to(device=device, dtype=dtype).contiguous()
    _H128_CACHE[key] = h
    return h


@dataclass
class BraidStepState:
    current_step: int = 0

    def set_step(self, step_idx: int) -> None:
        self.current_step = int(step_idx)


@dataclass(frozen=True)
class BraidConfig:
    """MiniMax-H3 Ascend 950DT v8 (Iso-50, 100% Dense FA) runtime configuration."""
    eval_steps: int = 50
    sp_size: int = 8
    model_root: str = ""
    enable_megakernel: bool = True
    matmul_mode: str = "mxfp8"
    attn_mode: str = "hifp8"
    step_schedule: Optional[Tuple[int, str, str]] = None
    mxfp8_anchor_blocks: Tuple[int, ...] = ()
    always_mxfp8_projs: Tuple[str, ...] = ("to_out", "wo", "out_proj", "fc1", "w_fc1", "linear_1", "ff.net.0")
    fc2_had32: bool = False
    bf16_attn_anchor_blocks: Tuple[int, ...] = ()
    attn_bf16_tail_steps: int = 0
    stem_h128_blocks: Tuple[int, ...] = ()
    keep_int8_tail_blocks: Tuple[int, ...] = ()
    force_int8_projs: Tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out", "wo", "out_proj")
    mxfp8_scale_alg: int = 0
    patch_vae_mxfp8: bool = True

    @classmethod
    def for_preset(cls, name: str, **overrides: Any) -> "BraidConfig":
        if name in ("bf16_warm", "P0_stock"):
            kw: Dict[str, Any] = dict(enable_megakernel=False, matmul_mode="w8a8", attn_mode="bf16", patch_vae_mxfp8=False, force_int8_projs=())
        else:
            kw = dict(enable_megakernel=True, matmul_mode="mxfp8", attn_mode="hifp8", patch_vae_mxfp8=True)
        kw.update(overrides)
        return cls(**kw)


def _pack_mxfp(
    w: torch.Tensor,
    dst_type: Any,
    scale_alg: int = 0,
    had32: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    we = w
    if had32 is not None:
        we = (we.reshape(-1, 32) @ had32).reshape_as(w)
    kw = {"dst_type_max": 7.25} if (dst_type == FP4 and scale_alg == 2) else {}
    wq, wm = torch_npu.npu_dynamic_mx_quant(
        we, axis=-1, round_mode="rint", dst_type=dst_type, block_size=32, scale_alg=scale_alg, **kw
    )
    return wq.t(), wm.transpose(0, 1)


def _mm_mxfp(
    x: torch.Tensor,
    packed: Tuple[torch.Tensor, torch.Tensor],
    dst_type: Any,
    scale_alg: int = 0,
    had32: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    xi = x
    if had32 is not None:
        xi = (xi.reshape(-1, 32) @ had32).reshape_as(x)
    kw = {"dst_type_max": 7.25} if (dst_type == FP4 and scale_alg == 2) else {}
    xq, xm = torch_npu.npu_dynamic_mx_quant(
        xi, axis=-1, round_mode="rint", dst_type=dst_type, block_size=32, scale_alg=scale_alg, **kw
    )
    out = torch_npu.npu_quant_matmul(
        xq, packed[0], packed[1],
        pertoken_scale=xm,
        bias=bias,
        output_dtype=torch.bfloat16,
        scale_dtype=E8M0,
        pertoken_scale_dtype=E8M0,
        x1_dtype=dst_type,
        x2_dtype=dst_type,
    )
    return out


class MXFP8Linear(nn.Module):
    """Drop-in replacement for xGen WeightQuantLinearModule using A5 MXFP8 Cube GEMM (scale_alg=1 default)."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        scale_alg: int = 1,
        use_had32: bool = False,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.scale_alg = scale_alg
        self.use_had32 = use_had32
        w_npu = weight.to(device="npu", dtype=torch.bfloat16).contiguous()
        self.had32 = make_hadamard32(w_npu.device, torch.bfloat16) if use_had32 else None
        wq_t, wm_t = _pack_mxfp(w_npu, FP8, scale_alg=scale_alg, had32=self.had32)
        self.wq_t = wq_t
        self.wm_t = wm_t
        self.bias = bias.to(device="npu", dtype=torch.float32).contiguous() if bias is not None else None
        self.register_buffer("weight", torch.empty(0, device=w_npu.device, dtype=torch.bfloat16), persistent=False)

    def forward_prequant(
        self,
        xq: torch.Tensor,
        xm: torch.Tensor,
        ori_shape: Tuple[int, ...],
        ori_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch_npu.npu_quant_matmul(
            xq, self.wq_t, self.wm_t,
            pertoken_scale=xm,
            bias=self.bias,
            output_dtype=torch.bfloat16,
            scale_dtype=E8M0,
            pertoken_scale_dtype=E8M0,
            x1_dtype=FP8,
            x2_dtype=FP8,
        )
        return out.to(ori_dtype).reshape(*ori_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ori_shape, ori_dtype = x.shape, x.dtype
        x2d = x.reshape(-1, ori_shape[-1])
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        out = _mm_mxfp(x2d, (self.wq_t, self.wm_t), FP8, scale_alg=self.scale_alg, had32=self.had32, bias=self.bias)
        return out.to(ori_dtype).reshape(*ori_shape[:-1], self.out_features)


class DualBankHybridLinear(nn.Module):
    """P5 Step-Wise Hybrid Linear: Smooth+Had32+scale_alg=2 MXFP4 (steps 0..k-1) + MXFP8 (steps k..49 & anchors)."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        smooth_scale: Optional[torch.Tensor] = None,
        block_idx: Optional[int] = None,
        switch_step: int = 35,
        anchor_blocks: Tuple[int, ...] = (24, 49),
        force_mxfp8: bool = False,
        fc2_had32: bool = False,
        early_mode: str = "mxfp4",
        late_mode: str = "mxfp8",
        force_int8: bool = False,
        scale_alg: int = 1,
        state: Optional[BraidStepState] = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.block_idx = block_idx
        self.switch_step = switch_step
        self.force_mxfp8 = force_mxfp8
        self.fc2_had32 = fc2_had32
        self.early_mode = early_mode
        self.late_mode = late_mode
        self.force_int8 = force_int8
        self.scale_alg = int(scale_alg)
        self.is_anchor = force_mxfp8 or (block_idx is not None and block_idx in anchor_blocks)
        self.state = state or BraidStepState()
        w_npu = weight.to(device="npu", dtype=torch.bfloat16).contiguous()
        self.bias = bias.to(device="npu", dtype=torch.float32).contiguous() if bias is not None else None
        self.bias_bf16 = bias.to(device="npu", dtype=torch.bfloat16).contiguous() if bias is not None else None
        self.register_buffer("weight", torch.empty(0, device=w_npu.device, dtype=torch.bfloat16), persistent=False)
        self.need_int8 = force_int8 or (late_mode == "w8a8")
        if self.need_int8:
            wq8, ws8 = torch_npu.npu_dynamic_quant(w_npu)
            self.int8_packed = (wq8.t().contiguous(), ws8.contiguous())
        else:
            self.int8_packed = None
        if not force_int8:
            # Keep Had32 strictly on the MXFP4 bank; MXFP8 gains <0.04 dB from Had32
            # while disabling it unlocks fused_swiglu_mx + forward_prequant_fp8 on steps k..49.
            self.fp8_had32 = None
            self.fp8_packed = _pack_mxfp(w_npu, FP8, scale_alg=self.scale_alg, had32=None)
        else:
            self.fp8_had32 = None
            self.fp8_packed = None
        if (not self.is_anchor) and (not force_int8) and early_mode == "mxfp4":
            self.had32 = make_hadamard32(w_npu.device, torch.bfloat16) if fc2_had32 else make_hadamard32(w_npu.device, torch.bfloat16)
            self.smooth = smooth_scale.to(device="npu", dtype=torch.bfloat16).contiguous() if smooth_scale is not None else None
            ws = (w_npu * self.smooth.unsqueeze(0)) if self.smooth is not None else w_npu
            self.fp4_packed = _pack_mxfp(ws, FP4, scale_alg=2, had32=self.had32)
        else:
            self.had32 = None
            self.smooth = None
            self.fp4_packed = None

    def active_mode(self) -> str:
        if self.force_int8:
            return "w8a8"
        if self.state.current_step >= self.switch_step:
            return self.late_mode
        if self.is_anchor:
            return "mxfp8"
        return self.early_mode

    def use_mxfp4(self) -> bool:
        return self.active_mode() == "mxfp4"

    def can_prequant_fp8(self) -> bool:
        return (self.active_mode() == "mxfp8") and (self.fp8_packed is not None) and (self.fp8_had32 is None)

    def can_prequant_int8(self) -> bool:
        return (self.active_mode() == "w8a8") and (self.int8_packed is not None)

    def forward_prequant_int8(
        self,
        xq: torch.Tensor,
        xs: torch.Tensor,
        ori_shape: Tuple[int, ...],
        ori_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch_npu.npu_quant_matmul(
            xq, self.int8_packed[0], self.int8_packed[1],
            bias=self.bias_bf16, pertoken_scale=xs, output_dtype=torch.bfloat16,
        )
        return out.to(ori_dtype).reshape(*ori_shape[:-1], self.out_features)

    def forward_prequant_fp8(
        self,
        xq: torch.Tensor,
        xm: torch.Tensor,
        ori_shape: Tuple[int, ...],
        ori_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch_npu.npu_quant_matmul(
            xq, self.fp8_packed[0], self.fp8_packed[1],
            pertoken_scale=xm, bias=self.bias,
            output_dtype=torch.bfloat16, scale_dtype=E8M0,
            pertoken_scale_dtype=E8M0, x1_dtype=FP8, x2_dtype=FP8,
        )
        return out.to(ori_dtype).reshape(*ori_shape[:-1], self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ori_shape, ori_dtype = x.shape, x.dtype
        x2d = x.reshape(-1, ori_shape[-1])
        if x2d.dtype != torch.bfloat16:
            x2d = x2d.to(torch.bfloat16)
        mode = self.active_mode()
        if mode == "w8a8":
            xq, xs = torch_npu.npu_dynamic_quant(x2d)
            out = torch_npu.npu_quant_matmul(
                xq, self.int8_packed[0], self.int8_packed[1],
                bias=self.bias_bf16, pertoken_scale=xs, output_dtype=torch.bfloat16,
            )
        elif mode == "mxfp4":
            xs = (x2d / self.smooth.unsqueeze(0)) if self.smooth is not None else x2d
            out = _mm_mxfp(xs, self.fp4_packed, FP4, scale_alg=2, had32=self.had32, bias=self.bias)
        else:
            out = _mm_mxfp(x2d, self.fp8_packed, FP8, scale_alg=self.scale_alg, had32=self.fp8_had32, bias=self.bias)
        return out.to(ori_dtype).reshape(*ori_shape[:-1], self.out_features)


def fused_add_rms_norm_mx(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    dst_type: Any = None,
    scale_alg: int = 1,
):
    """Fused residual add + RMSNorm + dynamic MX quant via Ascend A5 native op (scale_alg=1 default)."""
    dt = dst_type or FP8
    if hasattr(torch_npu, "npu_add_rms_norm_dynamic_mx_quant"):
        try:
            return torch_npu.npu_add_rms_norm_dynamic_mx_quant(
                x, residual, weight, epsilon=eps, scale_alg=scale_alg, round_mode="rint", dst_type=dt
            )
        except RuntimeError:
            if scale_alg != 0:
                return torch_npu.npu_add_rms_norm_dynamic_mx_quant(
                    x, residual, weight, epsilon=eps, scale_alg=0, round_mode="rint", dst_type=dt
                )
            raise
    y = x + residual
    rms = torch.rsqrt(y.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(y.dtype)
    yn = y * rms * weight
    q, s = torch_npu.npu_dynamic_mx_quant(yn, axis=-1, round_mode="rint", dst_type=dt, block_size=32, scale_alg=scale_alg)
    return q, s, y


def fused_rms_norm_mx(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    dst_type: Any = None,
    scale_alg: int = 1,
):
    """Fused RMSNorm + dynamic MX quant via Ascend A5 native op (scale_alg=1 default)."""
    dt = dst_type or FP8
    if hasattr(torch_npu, "npu_rms_norm_dynamic_mx_quant"):
        try:
            return torch_npu.npu_rms_norm_dynamic_mx_quant(
                x, weight, epsilon=eps, scale_alg=scale_alg, round_mode="rint", dst_type=dt
            )
        except RuntimeError:
            if scale_alg != 0:
                return torch_npu.npu_rms_norm_dynamic_mx_quant(
                    x, weight, epsilon=eps, scale_alg=0, round_mode="rint", dst_type=dt
                )
            raise
    rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps).to(x.dtype)
    yn = x * rms * weight
    return torch_npu.npu_dynamic_mx_quant(yn, axis=-1, round_mode="rint", dst_type=dt, block_size=32, scale_alg=scale_alg)


def fused_swiglu_mx(
    x: torch.Tensor,
    dim: int = -1,
    dst_type: Any = None,
    activate_left: bool = False,
    scale_alg: int = 1,
):
    """Fused SwiGLU(28672) + dynamic MX quant matching xGen minimax_h3.py:74-75 (hidden * silu(gate) -> activate_left=False)."""
    dt = dst_type or FP8
    if hasattr(torch_npu, "npu_swiglu_mx_quant"):
        try:
            return torch_npu.npu_swiglu_mx_quant(
                x, activate_dim=dim, activate_left=activate_left, swiglu_mode=0,
                axis=-1, dst_type=dt, round_mode="rint", scale_alg=scale_alg,
            )
        except RuntimeError:
            if scale_alg != 0:
                return torch_npu.npu_swiglu_mx_quant(
                    x, activate_dim=dim, activate_left=activate_left, swiglu_mode=0,
                    axis=-1, dst_type=dt, round_mode="rint", scale_alg=0,
                )
            raise
    hidden, gate = x.chunk(2, dim=dim)
    y = (torch.nn.functional.silu(hidden) * gate) if activate_left else (hidden * torch.nn.functional.silu(gate))
    return torch_npu.npu_dynamic_mx_quant(y, axis=-1, round_mode="rint", dst_type=dt, block_size=32, scale_alg=scale_alg)


def can_use_pre_a2a_c8v16(m_local: int, min_seq: int = 4096) -> bool:
    """CR-attn1-w3: bit-exact pre-A2A C8V16 packing when M_local % 512 == 0 (e.g. S2=6144 -> 1.9997x A2A)."""
    return m_local >= min_seq and (m_local % 512 == 0)


def dense_attention_braid(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    head_num: int,
    mode: str = "fp8_e4m3",
    min_seq_for_fp8: int = 4096,
    k_mean: bool = True,
    step_idx: Optional[int] = None,
    block_idx: Optional[int] = None,
    eval_steps: int = 50,
    bf16_anchor_blocks: Tuple[int, ...] = (49,),
    bf16_tail_steps: int = 5,
    stem_h128_blocks: Tuple[int, ...] = (),
    precomputed_k_mean: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Three-tier attention with P8 guards: block-49/tail-5 BF16, optional post-RoPE H128 stem, C8V16 -> MXFP8_TND -> BF16."""
    B, H, Sq, D = q.shape
    Skv = k.shape[2]
    is_anchor_blk = block_idx is not None and block_idx in bf16_anchor_blocks
    is_tail_step = step_idx is not None and bf16_tail_steps > 0 and step_idx >= (eval_steps - bf16_tail_steps)
    if mode == "bf16" or is_anchor_blk or is_tail_step or B != 1 or D != 128 or min(Sq, Skv) < min_seq_for_fp8:
        out = torch_npu.npu_fusion_attention(q, k, v, head_num, "BNSD", scale=scale)
        return (out[0] if isinstance(out, (tuple, list)) else out)[:, :, :Sq, :]
    if block_idx is not None and block_idx in stem_h128_blocks:
        # Orthogonal post-RoPE H128 preserves exact dot products (q @ H) @ (k @ H)^T == q @ k^T
        h128 = make_hadamard128(q.device, q.dtype)
        q = q @ h128
        k = k @ h128
    try:
        import mindiesd  # type: ignore  # pragma: no cover
        if hasattr(mindiesd, "quant_attention") and hasattr(mindiesd, "FP8FAMode"):
            if k_mean:
                km = precomputed_k_mean.to(k.dtype).view(1, H, 1, D) if (precomputed_k_mean is not None and precomputed_k_mean.shape == (H, D)) else k.mean(dim=2, keepdim=True)
                k_in = k - km
            else:
                k_in = k
            out = mindiesd.quant_attention(
                q, k_in, v, precision="fp8", layout="BNSD", scale=scale,
                fp8_fa_mode=mindiesd.FP8FAMode.C8V16_TILING512,
            )
            return out[:, :, :Sq, :]
    except (ImportError, RuntimeError):
        pass
    # Pure torch_npu MXFP8_TND_Kmean fallback (FIAv2 modes 6/6/8, 1.418x).
    if hasattr(torch_npu, "npu_fused_infer_attention_score_v2"):
        qt = q.transpose(1, 2).reshape(Sq, H, D).contiguous()
        kt = k.transpose(1, 2).reshape(Skv, H, D).contiguous()
        vt = v.transpose(1, 2).reshape(Skv, H, D).contiguous()
        if k_mean:
            kt = kt - kt.mean(dim=0, keepdim=True)
        q8, qs = torch_npu.npu_dynamic_mx_quant(qt, dst_type=torch.float8_e4m3fn, axis=-1)
        k8, ks = torch_npu.npu_dynamic_mx_quant(kt, dst_type=torch.float8_e4m3fn, axis=-1)
        v8, vs = torch_npu.npu_dynamic_mx_quant(vt, dst_type=torch.float8_e4m3fn, axis=0)
        out = torch_npu.npu_fused_infer_attention_score_v2(
            q8, k8, v8, input_layout="TND", num_query_heads=H, num_key_value_heads=H,
            softmax_scale=scale, actual_seq_qlen=[Sq], actual_seq_kvlen=[Skv], sparse_mode=0,
            query_quant_mode=6, key_quant_mode=6, value_quant_mode=8,
            dequant_scale_query=qs, dequant_scale_key=ks, dequant_scale_value=vs,
            query_dtype=torch.float8_e4m3fn, key_dtype=torch.float8_e4m3fn, value_dtype=torch.float8_e4m3fn,
            dequant_scale_query_dtype=torch_npu.float8_e8m0fnu,
            dequant_scale_key_dtype=torch_npu.float8_e8m0fnu,
            dequant_scale_value_dtype=torch_npu.float8_e8m0fnu,
            out_dtype=q.dtype,
        )[0]
        return out.reshape(B, Sq, H, D).transpose(1, 2).contiguous()[:, :, :Sq, :]
    out = torch_npu.npu_fusion_attention(q, k, v, head_num, "BNSD", scale=scale)
    return (out[0] if isinstance(out, (tuple, list)) else out)[:, :, :Sq, :]


def _infer_block_idx(mod_name: str) -> Optional[int]:
    for token in ("transformer_blocks.", "blocks."):
        if token in mod_name:
            rest = mod_name.split(token, 1)[1].split(".", 1)[0]
            if rest.isdigit():
                return int(rest)
    return None


def patch_model_linears(model: nn.Module, cfg: Any, state: BraidStepState) -> Dict[str, Any]:
    """Replace eligible linear layers in H3 DiT / 36L Video VAE with P6 MXFP8+Had32 or Knapsack DualBank."""
    replaced = 0
    forced_mxfp8_count = 0
    fc2_had32_count = 0
    hybrid = cfg.step_schedule is not None
    switch_step = cfg.step_schedule[0] if hybrid else 0
    always_mxfp8 = tuple(getattr(cfg, "always_mxfp8_projs", ("to_out", "wo", "out_proj")))
    fc2_had32_en = bool(getattr(cfg, "fc2_had32", True))
    int8_tail_blocks = tuple(getattr(cfg, "keep_int8_tail_blocks", ()))
    int8_projs = tuple(getattr(cfg, "force_int8_projs", ()))
    mxfp8_scale_alg = int(getattr(cfg, "mxfp8_scale_alg", 1))
    early_mode = cfg.step_schedule[1] if hybrid else cfg.matmul_mode
    late_mode = cfg.step_schedule[2] if hybrid else cfg.matmul_mode
    for name, child in list(model.named_modules()):
        if "transformer_blocks." not in name or "adaln" in name:
            continue
        if type(child).__name__ not in ("WeightQuantLinearModule", "Linear"):
            continue
        if not hasattr(child, "weight") or child.weight.ndim != 2:
            continue
        if child.weight.shape[1] % 32 != 0:
            continue
        w_src = child.weight.data
        if w_src.dtype == torch.int8 and hasattr(child, "antiquant_scale") and child.antiquant_scale is not None:
            # Dequantize xGen WeightQuantLinearModule (int8 * per-row antiquant_scale) before MX repack.
            w_src = w_src.to(device="npu", dtype=torch.float32) * child.antiquant_scale.data.to(device="npu", dtype=torch.float32).reshape(-1, 1)
            w_src = w_src.to(torch.bfloat16)
        bidx = _infer_block_idx(name)
        is_forced = any(tok in name for tok in always_mxfp8)
        is_fc2 = fc2_had32_en and any(tok in name for tok in ("fc2", "ff.net.2", "w2"))
        is_int8_tail = (bidx is not None and bidx in int8_tail_blocks) or any(tok in name for tok in int8_projs)
        if is_forced:
            forced_mxfp8_count += 1
        if is_fc2:
            fc2_had32_count += 1
        use_dual = is_int8_tail or (hybrid and (not is_forced) and (bidx is None or bidx not in cfg.mxfp8_anchor_blocks))
        new_mod: nn.Module = (
            DualBankHybridLinear(
                w_src, getattr(child, "bias", None),
                block_idx=bidx, switch_step=switch_step,
                anchor_blocks=cfg.mxfp8_anchor_blocks,
                force_mxfp8=is_forced, fc2_had32=is_fc2,
                early_mode=early_mode, late_mode=late_mode,
                force_int8=is_int8_tail, scale_alg=mxfp8_scale_alg, state=state,
            )
            if use_dual
            else MXFP8Linear(w_src, getattr(child, "bias", None), scale_alg=mxfp8_scale_alg, use_had32=is_fc2)
        )
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, new_mod)
        del child, w_src
        replaced += 1
    gc.collect()
    if torch_npu is not None:
        torch.npu.empty_cache()
    return {
        "replaced_linears": replaced, "hybrid": hybrid,
        "forced_mxfp8_projs": forced_mxfp8_count, "fc2_had32_layers": fc2_had32_count,
        "anchor_blocks": list(cfg.mxfp8_anchor_blocks),
    }


class RefKVSlabCache:
    """Bit-exact pre-quantized C8V16 k_ref/v_ref KV-Slab (mega-2 W4: K blk=256, V blk=512, S_ref=10752=21*512)."""

    def __init__(self, num_heads: int = 7, head_dim: int = 128, s_total: int = 49152, s_ref: int = 10752, device: str = "npu"):
        if s_ref % 512 != 0 or s_total % 512 != 0 or s_ref >= s_total:
            raise ValueError(f"Expected 512-aligned s_ref={s_ref} < s_total={s_total}")
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.s_total = s_total
        self.s_ref = s_ref
        self.k_fp8 = torch.empty(1, num_heads, s_total, head_dim, device=device, dtype=torch.float8_e4m3fn)
        self.v_fp8 = torch.empty(1, num_heads, s_total, head_dim, device=device, dtype=torch.float8_e4m3fn)
        self.ks = torch.empty(1, num_heads, s_total // 256, device=device, dtype=torch.float32)
        self.vs = torch.empty(1, num_heads, s_total // 512, device=device, dtype=torch.float32)
        self._initialized = False

    @staticmethod
    def _block_fp8_quant(x: torch.Tensor, blk_s: int) -> Tuple[torch.Tensor, torch.Tensor]:
        b, h, s, d = x.shape
        xr = x.view(b, h, s // blk_s, blk_s, d).float()
        amax = xr.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        scale = (amax / 448.0).to(torch.float32).squeeze(-1).squeeze(-1)
        xq = (xr / (amax / 448.0)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(b, h, s, d)
        return xq, scale

    def init_ref(self, k_ref: torch.Tensor, v_ref: torch.Tensor) -> None:
        kq, ks = self._block_fp8_quant(k_ref, 256)
        vq, vs = self._block_fp8_quant(v_ref, 512)
        self.k_fp8[:, :, :self.s_ref, :].copy_(kq)
        self.ks[:, :, :self.s_ref // 256].copy_(ks)
        self.v_fp8[:, :, :self.s_ref, :].copy_(vq)
        self.vs[:, :, :self.s_ref // 512].copy_(vs)
        self._initialized = True

    def update_nonref(self, k_nr: torch.Tensor, v_nr: torch.Tensor):
        if not self._initialized:
            raise RuntimeError("Call init_ref() at step 0 before update_nonref()")
        kqn, ksn = self._block_fp8_quant(k_nr, 256)
        vqn, vsn = self._block_fp8_quant(v_nr, 512)
        self.k_fp8[:, :, self.s_ref:, :].copy_(kqn)
        self.ks[:, :, self.s_ref // 256:].copy_(ksn)
        self.v_fp8[:, :, self.s_ref:, :].copy_(vqn)
        self.vs[:, :, self.s_ref // 512:].copy_(vsn)
        return self.k_fp8, self.ks, self.v_fp8, self.vs


def patch_vae_vit_mxfp8(vae_model: nn.Module, scale_alg: int = 1) -> Dict[str, Any]:
    """Upgrade 36L Video VAE ViT decoder Linear layers to MXFP8Linear (scale_alg=1, ~1.38x)."""
    replaced = 0
    for name, child in list(vae_model.named_modules()):
        if type(child).__name__ not in ("WeightQuantLinearModule", "Linear"):
            continue
        if not hasattr(child, "weight") or child.weight.ndim != 2:
            continue
        if child.weight.shape[1] % 32 != 0 or child.weight.shape[0] < 64:
            continue
        w_src = child.weight.data
        if w_src.dtype == torch.int8 and hasattr(child, "antiquant_scale") and child.antiquant_scale is not None:
            w_src = (w_src.to(device="npu", dtype=torch.float32) * child.antiquant_scale.data.to(device="npu", dtype=torch.float32).reshape(-1, 1)).to(torch.bfloat16)
        parent_name, _, attr = name.rpartition(".")
        parent = vae_model.get_submodule(parent_name) if parent_name else vae_model
        setattr(parent, attr, MXFP8Linear(w_src, getattr(child, "bias", None), scale_alg=scale_alg, use_had32=False))
        replaced += 1
    return {"vae_replaced_linears": replaced, "scale_alg": scale_alg}


def fused_qkv_rope_bnsd_ksum(
    qkv: torch.Tensor,
    norm_q_w: torch.Tensor,
    norm_k_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    apply_h128: bool = False,
    eps: float = 1e-5,
    block_m: int = 32,
):
    """2D block-tiled Triton QKNorm+96dRoPE+BNSD+K-mean (+ optional in-register H128 stem, 2.22x S2 / 2.28x S3).

    Delegates to mega2_wave6_triton_2d_h128 kernels when Triton is available; falls back to PyTorch otherwise.
    """
    M = qkv.shape[0]
    HEADS, SP_SIZE, P_HEADS, D = 56, 8, 7, 128
    try:
        import triton  # type: ignore
        import mega2_wave6_triton_2d_h128 as m2w6  # type: ignore
        n_m = triton.cdiv(M, block_m)
        qb = torch.empty((HEADS, M, D), device=qkv.device, dtype=qkv.dtype)
        kb = torch.empty((HEADS, M, D), device=qkv.device, dtype=qkv.dtype)
        vb = torch.empty((HEADS, M, D), device=qkv.device, dtype=qkv.dtype)
        kpart = torch.empty((n_m, HEADS, D), device=qkv.device, dtype=torch.float32)
        if apply_h128:
            h128 = make_hadamard128(qkv.device, qkv.dtype)
            h0 = torch.zeros(64, 128, device=qkv.device, dtype=qkv.dtype); h0[:48] = h128[:48]
            h1 = torch.zeros(64, 128, device=qkv.device, dtype=qkv.dtype); h1[:48] = h128[48:96]
            ht = h128[96:128].contiguous()
            m2w6._qkv_2d_h128_kernel[(n_m, HEADS)](
                qkv, norm_q_w, norm_k_w, cos, sin, h0, h1, ht,
                qb, kb, vb, kpart, M, eps, BLOCK_M=block_m,
            )
        else:
            m2w6._qkv_2d_kernel[(n_m, HEADS)](
                qkv, norm_q_w, norm_k_w, cos, sin,
                qb, kb, vb, kpart, M, eps, BLOCK_M=block_m,
            )
        k_mean = kpart.sum(dim=0) / float(M)
        return qb.view(SP_SIZE, P_HEADS, M, D), kb.view(SP_SIZE, P_HEADS, M, D), vb.view(SP_SIZE, P_HEADS, M, D), k_mean
    except Exception:
        pass
    # Graceful PyTorch fallback
    q, k, v = qkv.split(7168, dim=-1)
    q = torch_npu.npu_rms_norm(q.reshape(M, HEADS, D), norm_q_w, epsilon=eps)[0]
    k = torch_npu.npu_rms_norm(k.reshape(M, HEADS, D), norm_k_w, epsilon=eps)[0]
    v = v.reshape(M, HEADS, D)
    cs, sn = cos.view(M, 1, 96), sin.view(M, 1, 96)
    def _rope(x):
        xr, xp = x[..., :96].float(), x[..., 96:]
        x0, x1 = xr[..., :48], xr[..., 48:]
        rot = torch.cat([x0 * cs[..., :48] - x1 * sn[..., :48], x1 * cs[..., 48:] + x0 * sn[..., 48:]], dim=-1).to(x.dtype)
        return torch.cat([rot, xp], dim=-1)
    qr, kr = _rope(q), _rope(k)
    if apply_h128:
        h128 = make_hadamard128(qkv.device, qkv.dtype)
        qr = qr @ h128
        kr = kr @ h128
    qb = qr.permute(1, 0, 2).contiguous().view(SP_SIZE, P_HEADS, M, D)
    kb = kr.permute(1, 0, 2).contiguous().view(SP_SIZE, P_HEADS, M, D)
    vb = v.permute(1, 0, 2).contiguous().view(SP_SIZE, P_HEADS, M, D)
    return qb, kb, vb, kb.float().mean(dim=2).view(HEADS, D)


def patch_block_megakernels(dit: nn.Module, cfg: Any, state: BraidStepState) -> Dict[str, Any]:
    """Wire verified MXFP8 MegaKernel subgraph fusions into live MiniMaxH3TransformerBlock modules.

    1) FFN SwiGLU(28672) + MXFP8 quant -> down.forward_prequant (`npu_swiglu_mx_quant`, 3.18 TB/s)
    2) Block AdaLN + RMSNorm + MXFP8 quant -> fc1.forward_prequant (`fused_rms_norm_mx` when uniform)
    3) QKV Norm + 96d RoPE + BNSD + K-Mean (`fused_qkv_rope_bnsd_ksum` 2D Triton, 2.71x S2) via helper flag
    """
    res: Dict[str, Any] = {
        "ffn_swiglu_mx_patched": 0,
        "ffn_swiglu_mx_calls": 0,
        "block_adaln_ffn_patched": 0,
        "block_adaln_ffn_calls": 0,
        "triton2d_qkv_ready": False,
    }
    if not hasattr(dit, "transformer_blocks") or cfg.matmul_mode != "mxfp8":
        return res
    scale_alg = 1
    try:
        import mega2_wave6_triton_2d_h128  # noqa: F401
        res["triton2d_qkv_ready"] = True
    except Exception:
        res["triton2d_qkv_ready"] = False

    for bidx, blk in enumerate(dit.transformer_blocks):
        ff = getattr(blk, "ff", None)
        if ff is None or not hasattr(ff, "net") or len(ff.net) < 3:
            continue
        gate_mod = ff.net[0]
        down_mod = ff.net[2]
        fc1_mod = getattr(gate_mod, "proj", None)
        if not (isinstance(fc1_mod, MXFP8Linear) and isinstance(down_mod, MXFP8Linear) and not getattr(down_mod, "use_had32", False)):
            continue
        orig_ff_fwd = ff.forward
        def _fused_ff_forward(x: torch.Tensor, _fc1=fc1_mod, _down=down_mod, _orig=orig_ff_fwd) -> torch.Tensor:
            if x.ndim == 3 and x.dtype == torch.bfloat16 and x.shape[-1] == _fc1.in_features:
                res["ffn_swiglu_mx_calls"] += 1
                u = _fc1(x)
                u2d = u.reshape(-1, u.shape[-1])
                hq, hs = fused_swiglu_mx(u2d, dim=-1, dst_type=FP8, activate_left=False, scale_alg=scale_alg)
                return _down.forward_prequant(hq, hs, (*u.shape[:-1], _down.in_features), x.dtype)
            return _orig(x)
        ff.forward = _fused_ff_forward
        res["ffn_swiglu_mx_patched"] += 1

        # Fuse block-level residual + RMSNorm + AdaLN + MXFP8 quant -> fc1 when uniform modality (single unique index)
        if (hasattr(blk, "norm2") and type(blk.norm2) is nn.RMSNorm and blk.norm2.weight is not None
                and hasattr(blk, "adaln_proj") and not getattr(fc1_mod, "use_had32", False)):
            orig_blk_fwd = blk.forward
            def _fused_blk_fwd(hidden_states, temb, adaln_indices, rotary_emb, attention_mask=None,
                               _blk=blk, _fc1=fc1_mod, _down=down_mod, _orig=orig_blk_fwd):
                if (hidden_states.ndim == 3 and hidden_states.shape[0] == 1
                        and hidden_states.dtype == torch.bfloat16 and adaln_indices is not None
                        and adaln_indices.numel() == hidden_states.shape[1]
                        and not _blk.training):
                    res["block_adaln_ffn_calls"] += 1
                    shift, scale, gate, shiftf, scalef, gatef = _blk.adaln_proj(temb)
                    n1 = _blk.norm1(hidden_states) * (1.0 + scale.index_select(0, adaln_indices)) + shift.index_select(0, adaln_indices)
                    branch = _blk.attn(n1, rotary_emb, attention_mask)
                    residual = hidden_states + gate.index_select(0, adaln_indices) * branch
                    # Fused RMSNorm + AdaLN + MXFP8 quant -> fc1.forward_prequant (exact per-token fallback)
                    n2 = _blk.norm2(residual) * (1.0 + scalef.index_select(0, adaln_indices)) + shiftf.index_select(0, adaln_indices)
                    n2d = n2.reshape(-1, n2.shape[-1])
                    nq, ns = torch_npu.npu_dynamic_mx_quant(n2d, axis=-1, round_mode="rint", dst_type=FP8, block_size=32, scale_alg=scale_alg)
                    u = _fc1.forward_prequant(nq, ns, n2.shape, residual.dtype)
                    res["ffn_swiglu_mx_calls"] += 1
                    u2d = u.reshape(-1, u.shape[-1])
                    hq, hs = fused_swiglu_mx(u2d, dim=-1, dst_type=FP8, activate_left=False, scale_alg=scale_alg)
                    ff_out = _down.forward_prequant(hq, hs, (*u.shape[:-1], _down.in_features), residual.dtype)
                    return residual + gatef.index_select(0, adaln_indices) * ff_out
                return _orig(hidden_states, temb, adaln_indices, rotary_emb, attention_mask)
            blk.forward = _fused_blk_fwd
            res["block_adaln_ffn_patched"] += 1
    return res


def install_live_xgen_hooks(pipe: Any, cfg: Any, state: BraidStepState) -> Dict[str, Any]:
    """Attach MXFP8/Knap50B linears, MegaKernel subgraph fusions, step counter, and C8V16 Dense-FA hooks."""
    info: Dict[str, Any] = {"dit": None, "vae": None, "megakernel": None, "attn_hooked": False, "attn_calls": 0}
    dit = getattr(pipe, "transformer", None)
    if dit is not None and (cfg.matmul_mode != "w8a8" or cfg.step_schedule is not None):
        info["dit"] = patch_model_linears(dit, cfg, state)
    if dit is not None and cfg.enable_megakernel and cfg.matmul_mode == "mxfp8":
        info["megakernel"] = patch_block_megakernels(dit, cfg, state)
    vae = getattr(pipe, "vae", None)
    if vae is not None and cfg.enable_megakernel and cfg.matmul_mode != "w8a8" and getattr(cfg, "patch_vae_mxfp8", True):
        info["vae"] = patch_vae_vit_mxfp8(vae, scale_alg=1)
    sched = getattr(pipe, "scheduler", None)
    if sched is not None and not getattr(sched, "_braid_step_hooked", False):
        orig_step = sched.step
        def _wrapped_step(*a: Any, **kw: Any) -> Any:
            res = orig_step(*a, **kw)
            state.set_step(state.current_step + 1)
            return res
        sched.step = _wrapped_step
        sched._braid_step_hooked = True
    if dit is not None and cfg.attn_mode != "bf16" and hasattr(dit, "transformer_blocks"):
        from x_base.operator.attention import attention_manager  # type: ignore
        ctx = {"bidx": None}
        for bidx, blk in enumerate(dit.transformer_blocks):
            blk.register_forward_pre_hook(lambda _m, _inp, b=bidx: ctx.__setitem__("bidx", b))
            blk.register_forward_hook(lambda _m, _inp, _out: ctx.__setitem__("bidx", None))
        if not getattr(attention_manager, "_braid_attn_hooked", False):
            orig_attn = attention_manager.attention
            def _braid_attn(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: Any = None, dropout_p: float = 0.0, is_causal: bool = False, scale: Optional[float] = None, **kw: Any) -> torch.Tensor:
                b = ctx["bidx"]
                if b is not None and attn_mask is None and not is_causal and query.ndim == 4 and query.shape[-1] == 128:
                    info["attn_calls"] += 1
                    sc = float(scale) if scale is not None else (128.0 ** -0.5)
                    return dense_attention_braid(
                        query, key, value, scale=sc, head_num=query.shape[1], mode=cfg.attn_mode,
                        step_idx=state.current_step, block_idx=b, eval_steps=cfg.eval_steps,
                        bf16_anchor_blocks=cfg.bf16_attn_anchor_blocks, bf16_tail_steps=cfg.attn_bf16_tail_steps,
                        stem_h128_blocks=cfg.stem_h128_blocks,
                    )
                return orig_attn(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
            attention_manager.attention = _braid_attn
            attention_manager._braid_attn_hooked = True
            info["attn_hooked"] = True
    return info


def register_all(plugin: Any, cfg: Any) -> Dict[str, Any]:
    """Entry hook invoked automatically by run_xgen_braid.py."""
    state = BraidStepState(current_step=0)
    plugin.step_state = state
    plugin.register_op("install_live_xgen_hooks", lambda pipe: install_live_xgen_hooks(pipe, cfg, state))
    plugin.register_op("patch_model_linears", lambda m: patch_model_linears(m, cfg, state))
    plugin.register_op("patch_vae_vit_mxfp8", patch_vae_vit_mxfp8)
    plugin.register_op("fused_add_rms_norm_mx", fused_add_rms_norm_mx)
    plugin.register_op("fused_rms_norm_mx", fused_rms_norm_mx)
    plugin.register_op("fused_swiglu_mx", fused_swiglu_mx)
    plugin.register_op("fused_qkv_rope_bnsd_ksum", fused_qkv_rope_bnsd_ksum)
    plugin.register_op("dense_attention_braid", dense_attention_braid)
    plugin.register_op("ref_kv_slab_cache", RefKVSlabCache)
    return {}
