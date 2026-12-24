# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT fused indexed AdaLN modulation & gated residual (persistent 64-AIV Triton-Ascend).

Uses 64-program persistent loops (matching 950 DT's 64 AIVs) with power-of-2 column tiles
(TILE=2048 -> 3 iterations for H=5376, zero UB spill inside 216 KB UB, zero wave-launch overhead).
"""

from __future__ import annotations

import os
import torch

_NPU950_AIV_CORES = 64
_COL_TILE = 2048

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _pers_rms_norm_indexed_scale_shift_kernel(
        out_ptr,
        x_ptr,
        w_ptr,
        sh_ptr,
        sc_ptr,
        idx_ptr,
        ROWS,
        H: tl.constexpr,
        eps: tl.constexpr,
        stride_x,
        stride_sh,
        stride_sc,
        TILE: tl.constexpr,
        NPROGS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        for row in range(pid, ROWS, NPROGS):
            ix = tl.load(idx_ptr + row).to(tl.int64)
            xb = x_ptr + row * stride_x
            ob = out_ptr + row * H
            shb = sh_ptr + ix * stride_sh
            scb = sc_ptr + ix * stride_sc
            ssq = 0.0
            for off in range(0, H, TILE):
                c = off + tl.arange(0, TILE)
                m = c < H
                xf = tl.load(xb + c, mask=m, other=0.0).to(tl.float32)
                ssq += tl.sum(xf * xf, axis=0)
            inv = tl.rsqrt(ssq / H + eps)
            for off in range(0, H, TILE):
                c = off + tl.arange(0, TILE)
                m = c < H
                xf = tl.load(xb + c, mask=m, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + c, mask=m, other=0.0).to(tl.float32)
                sc = tl.load(scb + c, mask=m, other=0.0).to(tl.float32)
                sh = tl.load(shb + c, mask=m, other=0.0).to(tl.float32)
                n = (xf * inv * w).to(tl.bfloat16).to(tl.float32)
                tl.store(ob + c, (n * (1.0 + sc) + sh).to(tl.bfloat16), mask=m)

    @triton.jit
    def _pers_indexed_gate_rms_norm_scale_shift_kernel(
        ro_ptr,
        mo_ptr,
        r_ptr,
        g_ptr,
        b_ptr,
        w_ptr,
        sh_ptr,
        sc_ptr,
        idx_ptr,
        ROWS,
        H: tl.constexpr,
        eps: tl.constexpr,
        stride_r,
        stride_g,
        stride_b,
        stride_sh,
        stride_sc,
        TILE: tl.constexpr,
        NPROGS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        for row in range(pid, ROWS, NPROGS):
            ix = tl.load(idx_ptr + row).to(tl.int64)
            rb = r_ptr + row * stride_r
            bb = b_ptr + row * stride_b
            gb = g_ptr + ix * stride_g
            rob = ro_ptr + row * H
            mob = mo_ptr + row * H
            shb = sh_ptr + ix * stride_sh
            scb = sc_ptr + ix * stride_sc
            ssq = 0.0
            for off in range(0, H, TILE):
                c = off + tl.arange(0, TILE)
                m = c < H
                u = (
                    tl.load(rb + c, mask=m, other=0.0).to(tl.float32)
                    + tl.load(gb + c, mask=m, other=0.0).to(tl.float32)
                    * tl.load(bb + c, mask=m, other=0.0).to(tl.float32)
                ).to(tl.bfloat16)
                tl.store(rob + c, u, mask=m)
                uf = u.to(tl.float32)
                ssq += tl.sum(uf * uf, axis=0)
            inv = tl.rsqrt(ssq / H + eps)
            for off in range(0, H, TILE):
                c = off + tl.arange(0, TILE)
                m = c < H
                uf = tl.load(rob + c, mask=m, other=0.0).to(tl.float32)
                w = tl.load(w_ptr + c, mask=m, other=0.0).to(tl.float32)
                sc = tl.load(scb + c, mask=m, other=0.0).to(tl.float32)
                sh = tl.load(shb + c, mask=m, other=0.0).to(tl.float32)
                n = (uf * inv * w).to(tl.bfloat16).to(tl.float32)
                tl.store(mob + c, (n * (1.0 + sc) + sh).to(tl.bfloat16), mask=m)

    @triton.jit
    def _pers_indexed_gate_kernel(
        out_ptr,
        r_ptr,
        g_ptr,
        b_ptr,
        idx_ptr,
        ROWS,
        H: tl.constexpr,
        stride_r,
        stride_g,
        stride_b,
        TILE: tl.constexpr,
        NPROGS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        for row in range(pid, ROWS, NPROGS):
            ix = tl.load(idx_ptr + row).to(tl.int64)
            rb = r_ptr + row * stride_r
            bb = b_ptr + row * stride_b
            gb = g_ptr + ix * stride_g
            ob = out_ptr + row * H
            for off in range(0, H, TILE):
                c = off + tl.arange(0, TILE)
                m = c < H
                y = (
                    tl.load(rb + c, mask=m, other=0.0).to(tl.float32)
                    + tl.load(gb + c, mask=m, other=0.0).to(tl.float32)
                    * tl.load(bb + c, mask=m, other=0.0).to(tl.float32)
                )
                tl.store(ob + c, y.to(tl.bfloat16), mask=m)


def _can_use_pers(x: torch.Tensor, indices: torch.Tensor, *tables: torch.Tensor) -> bool:
    if (
        not HAS_TRITON
        or torch.is_grad_enabled()
        or x.device.type not in ("npu", "privateuseone")
        or x.dtype != torch.bfloat16
        or x.ndim != 3
        or x.shape[0] != 1
        or x.shape[1] == 0
        or not x.is_contiguous()
        or indices.ndim != 1
        or indices.shape[0] != x.shape[1]
        or not indices.is_contiguous()
    ):
        return False
    for t in tables:
        if t.dtype != torch.bfloat16 or t.device != x.device or t.stride(-1) != 1:
            return False
    return True


def rms_norm_indexed_scale_shift_950(
    x: torch.Tensor,
    norm: torch.nn.RMSNorm,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    if _can_use_pers(x, indices, shift, scale) and norm.weight is not None:
        rows, hidden = x.shape[1], x.shape[2]
        x2d = x.view(rows, hidden)
        out = torch.empty_like(x2d)
        nprogs = min(_NPU950_AIV_CORES, rows)
        if hidden == 5376 and os.environ.get("XGEN_950_MOD_V2", "0") == "1":
            from .indexed_modulation_950_v2 import _pers_rms_norm_indexed_5376_v2
            _pers_rms_norm_indexed_5376_v2[(nprogs,)](
                out, x2d, norm.weight.contiguous(), shift, scale, indices,
                rows, float(norm.eps), x2d.stride(0), shift.stride(0), scale.stride(0),
                NPROGS=nprogs,
            )
            return out.view_as(x)
        _pers_rms_norm_indexed_scale_shift_kernel[(nprogs,)](
            out,
            x2d,
            norm.weight.contiguous(),
            shift,
            scale,
            indices,
            rows,
            hidden,
            float(norm.eps),
            x2d.stride(0),
            shift.stride(0),
            scale.stride(0),
            TILE=_COL_TILE,
            NPROGS=nprogs,
        )
        return out.view_as(x)
    n = norm(x)
    return n * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)


def indexed_gate_rms_norm_scale_shift_950(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    norm: torch.nn.RMSNorm,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _can_use_pers(residual, indices, gate, shift, scale)
        and branch.shape == residual.shape
        and branch.dtype == torch.bfloat16
        and branch.is_contiguous()
        and norm.weight is not None
    ):
        rows, hidden = residual.shape[1], residual.shape[2]
        r2d = residual.view(rows, hidden)
        b2d = branch.view(rows, hidden)
        res_out = torch.empty_like(r2d)
        mod_out = torch.empty_like(r2d)
        nprogs = min(_NPU950_AIV_CORES, rows)
        if hidden == 5376 and os.environ.get("XGEN_950_MOD_V2", "0") == "1":
            from .indexed_modulation_950_v2 import _pers_gate_rms_norm_indexed_5376_v2
            _pers_gate_rms_norm_indexed_5376_v2[(nprogs,)](
                res_out, mod_out, r2d, gate, b2d, norm.weight.contiguous(), shift, scale, indices,
                rows, float(norm.eps), r2d.stride(0), gate.stride(0), b2d.stride(0), shift.stride(0), scale.stride(0),
                NPROGS=nprogs,
            )
            return res_out.view_as(residual), mod_out.view_as(residual)
        _pers_indexed_gate_rms_norm_scale_shift_kernel[(nprogs,)](
            res_out,
            mod_out,
            r2d,
            gate,
            b2d,
            norm.weight.contiguous(),
            shift,
            scale,
            indices,
            rows,
            hidden,
            float(norm.eps),
            r2d.stride(0),
            gate.stride(0),
            b2d.stride(0),
            shift.stride(0),
            scale.stride(0),
            TILE=_COL_TILE,
            NPROGS=nprogs,
        )
        return res_out.view_as(residual), mod_out.view_as(residual)
    updated = residual + gate.index_select(0, indices) * branch
    n = norm(updated)
    modulated = n * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    return updated, modulated


def indexed_gate_950(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    if (
        _can_use_pers(residual, indices, gate)
        and branch.shape == residual.shape
        and branch.dtype == torch.bfloat16
        and branch.is_contiguous()
    ):
        rows, hidden = residual.shape[1], residual.shape[2]
        r2d = residual.view(rows, hidden)
        b2d = branch.view(rows, hidden)
        out = torch.empty_like(r2d)
        nprogs = min(_NPU950_AIV_CORES, rows)
        _pers_indexed_gate_kernel[(nprogs,)](
            out,
            r2d,
            gate,
            b2d,
            indices,
            rows,
            hidden,
            r2d.stride(0),
            gate.stride(0),
            b2d.stride(0),
            TILE=_COL_TILE,
            NPROGS=nprogs,
        )
        return out.view_as(residual)
    return residual + gate.index_select(0, indices) * branch
