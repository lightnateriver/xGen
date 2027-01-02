# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 DT V2 UB-resident persistent 64-AIV indexed AdaLN modulation + residual + optional INT8 quant.

Upgrades over V1 (per Ascend 950 Playbook PRC-MEM-001 & Section 22 Card 1 / Card 5):
1. Preloads norm weights w0/w1/w2 ONCE outside the persistent row loop (eliminates ROWS redundant weight reads).
2. Keeps full H=5376 row (u0[2048], u1[2048], u2[1280] = 21.5 KB FP32) resident in UB across Pass 1 & Pass 2,
   eliminating 100% of Pass-2 GM reloads of x/residual_out!
3. Supports cross-block fusion (block[i] gate_ff + block[i+1] norm1 + AdaLN in 1 kernel -> eliminates 49 HBM round-trips/step).
4. Optional fused INT8 dynamic quantization epilogue (writes int8 + fp32 pertoken_scale directly from UB!).
"""

from __future__ import annotations

import torch

_NPU950_AIV_CORES = 64

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _pers_rms_norm_indexed_5376_v2(
        out_ptr, x_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr,
        ROWS, eps: tl.constexpr,
        stride_x, stride_sh, stride_sc,
        NPROGS: tl.constexpr,
    ):
        """Single-pass UB-resident H=5376 RMSNorm + Indexed AdaLN (0 weight reloads, 0 Pass-2 x reloads)."""
        pid = tl.program_id(0)
        c0 = tl.arange(0, 2048)
        c1 = 2048 + tl.arange(0, 2048)
        c2 = 4096 + tl.arange(0, 2048)
        m2 = c2 < 5376

        # PRC-MEM-001: preload read-only RMSNorm weight ONCE outside row loop (24 KB FP32)
        w0 = tl.load(w_ptr + c0).to(tl.float32)
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2, mask=m2, other=0.0).to(tl.float32)

        for row in range(pid, ROWS, NPROGS):
            ix = tl.load(idx_ptr + row).to(tl.int64)
            xb = x_ptr + row * stride_x
            ob = out_ptr + row * 5376
            shb = sh_ptr + ix * stride_sh
            scb = sc_ptr + ix * stride_sc

            u0 = tl.load(xb + c0).to(tl.float32)
            u1 = tl.load(xb + c1).to(tl.float32)
            u2 = tl.load(xb + c2, mask=m2, other=0.0).to(tl.float32)

            ssq = tl.sum(u0 * u0, axis=0) + tl.sum(u1 * u1, axis=0) + tl.sum(u2 * u2, axis=0)
            inv = tl.rsqrt(ssq / 5376.0 + eps)

            n0 = (u0 * inv * w0).to(tl.bfloat16).to(tl.float32)
            sc0 = tl.load(scb + c0).to(tl.float32)
            sh0 = tl.load(shb + c0).to(tl.float32)
            tl.store(ob + c0, (n0 * (1.0 + sc0) + sh0).to(tl.bfloat16))

            n1 = (u1 * inv * w1).to(tl.bfloat16).to(tl.float32)
            sc1 = tl.load(scb + c1).to(tl.float32)
            sh1 = tl.load(shb + c1).to(tl.float32)
            tl.store(ob + c1, (n1 * (1.0 + sc1) + sh1).to(tl.bfloat16))

            n2 = (u2 * inv * w2).to(tl.bfloat16).to(tl.float32)
            sc2 = tl.load(scb + c2, mask=m2, other=0.0).to(tl.float32)
            sh2 = tl.load(shb + c2, mask=m2, other=0.0).to(tl.float32)
            tl.store(ob + c2, (n2 * (1.0 + sc2) + sh2).to(tl.bfloat16), mask=m2)

    @triton.jit
    def _pers_gate_rms_norm_indexed_5376_v2(
        ro_ptr, mo_ptr, r_ptr, g_ptr, b_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr,
        ROWS, eps: tl.constexpr,
        stride_r, stride_g, stride_b, stride_sh, stride_sc,
        NPROGS: tl.constexpr,
    ):
        """Single-pass UB-resident H=5376 Residual+Gate + RMSNorm + Indexed AdaLN (0 rob reload!)."""
        pid = tl.program_id(0)
        c0 = tl.arange(0, 2048)
        c1 = 2048 + tl.arange(0, 2048)
        c2 = 4096 + tl.arange(0, 2048)
        m2 = c2 < 5376

        w0 = tl.load(w_ptr + c0).to(tl.float32)
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2, mask=m2, other=0.0).to(tl.float32)

        for row in range(pid, ROWS, NPROGS):
            ix = tl.load(idx_ptr + row).to(tl.int64)
            rb = r_ptr + row * stride_r
            bb = b_ptr + row * stride_b
            gb = g_ptr + ix * stride_g
            rob = ro_ptr + row * 5376
            mob = mo_ptr + row * 5376
            shb = sh_ptr + ix * stride_sh
            scb = sc_ptr + ix * stride_sc

            u0_bf = (tl.load(rb + c0).to(tl.float32) + tl.load(gb + c0).to(tl.float32) * tl.load(bb + c0).to(tl.float32)).to(tl.bfloat16)
            tl.store(rob + c0, u0_bf)
            u0 = u0_bf.to(tl.float32)

            u1_bf = (tl.load(rb + c1).to(tl.float32) + tl.load(gb + c1).to(tl.float32) * tl.load(bb + c1).to(tl.float32)).to(tl.bfloat16)
            tl.store(rob + c1, u1_bf)
            u1 = u1_bf.to(tl.float32)

            u2_bf = (
                tl.load(rb + c2, mask=m2, other=0.0).to(tl.float32)
                + tl.load(gb + c2, mask=m2, other=0.0).to(tl.float32)
                * tl.load(bb + c2, mask=m2, other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            tl.store(rob + c2, u2_bf, mask=m2)
            u2 = u2_bf.to(tl.float32)

            ssq = tl.sum(u0 * u0, axis=0) + tl.sum(u1 * u1, axis=0) + tl.sum(u2 * u2, axis=0)
            inv = tl.rsqrt(ssq / 5376.0 + eps)

            n0 = (u0 * inv * w0).to(tl.bfloat16).to(tl.float32)
            tl.store(mob + c0, (n0 * (1.0 + tl.load(scb + c0).to(tl.float32)) + tl.load(shb + c0).to(tl.float32)).to(tl.bfloat16))

            n1 = (u1 * inv * w1).to(tl.bfloat16).to(tl.float32)
            tl.store(mob + c1, (n1 * (1.0 + tl.load(scb + c1).to(tl.float32)) + tl.load(shb + c1).to(tl.float32)).to(tl.bfloat16))

            n2 = (u2 * inv * w2).to(tl.bfloat16).to(tl.float32)
            tl.store(
                mob + c2,
                (n2 * (1.0 + tl.load(scb + c2, mask=m2, other=0.0).to(tl.float32)) + tl.load(shb + c2, mask=m2, other=0.0).to(tl.float32)).to(tl.bfloat16),
                mask=m2,
            )

    @triton.jit
    def _pers_gate_rms_norm_indexed_5376_int8_v2(
        ro_ptr, qo_ptr, scale_ptr, r_ptr, g_ptr, b_ptr, w_ptr, sh_ptr, sc_ptr, idx_ptr,
        ROWS, eps: tl.constexpr,
        stride_r, stride_g, stride_b, stride_sh, stride_sc,
        NPROGS: tl.constexpr,
    ):
        """Fused Residual+Gate + RMSNorm + Indexed AdaLN + Dynamic Per-Token INT8 Quant (H=5376)!"""
        pid = tl.program_id(0)
        c0 = tl.arange(0, 2048)
        c1 = 2048 + tl.arange(0, 2048)
        c2 = 4096 + tl.arange(0, 2048)
        m2 = c2 < 5376

        w0 = tl.load(w_ptr + c0).to(tl.float32)
        w1 = tl.load(w_ptr + c1).to(tl.float32)
        w2 = tl.load(w_ptr + c2, mask=m2, other=0.0).to(tl.float32)

        for row in range(pid, ROWS, NPROGS):
            ix = tl.load(idx_ptr + row).to(tl.int64)
            rb = r_ptr + row * stride_r
            bb = b_ptr + row * stride_b
            gb = g_ptr + ix * stride_g
            rob = ro_ptr + row * 5376
            qob = qo_ptr + row * 5376
            shb = sh_ptr + ix * stride_sh
            scb = sc_ptr + ix * stride_sc

            u0_bf = (tl.load(rb + c0).to(tl.float32) + tl.load(gb + c0).to(tl.float32) * tl.load(bb + c0).to(tl.float32)).to(tl.bfloat16)
            tl.store(rob + c0, u0_bf)
            u0 = u0_bf.to(tl.float32)

            u1_bf = (tl.load(rb + c1).to(tl.float32) + tl.load(gb + c1).to(tl.float32) * tl.load(bb + c1).to(tl.float32)).to(tl.bfloat16)
            tl.store(rob + c1, u1_bf)
            u1 = u1_bf.to(tl.float32)

            u2_bf = (
                tl.load(rb + c2, mask=m2, other=0.0).to(tl.float32)
                + tl.load(gb + c2, mask=m2, other=0.0).to(tl.float32)
                * tl.load(bb + c2, mask=m2, other=0.0).to(tl.float32)
            ).to(tl.bfloat16)
            tl.store(rob + c2, u2_bf, mask=m2)
            u2 = u2_bf.to(tl.float32)

            ssq = tl.sum(u0 * u0, axis=0) + tl.sum(u1 * u1, axis=0) + tl.sum(u2 * u2, axis=0)
            inv = tl.rsqrt(ssq / 5376.0 + eps)

            y0 = ((u0 * inv * w0).to(tl.bfloat16).to(tl.float32) * (1.0 + tl.load(scb + c0).to(tl.float32)) + tl.load(shb + c0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            y1 = ((u1 * inv * w1).to(tl.bfloat16).to(tl.float32) * (1.0 + tl.load(scb + c1).to(tl.float32)) + tl.load(shb + c1).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            y2 = (
                (u2 * inv * w2).to(tl.bfloat16).to(tl.float32) * (1.0 + tl.load(scb + c2, mask=m2, other=0.0).to(tl.float32))
                + tl.load(shb + c2, mask=m2, other=0.0).to(tl.float32)
            ).to(tl.bfloat16).to(tl.float32)
            y2 = tl.where(m2, y2, 0.0)

            amax = tl.maximum(tl.maximum(tl.max(tl.abs(y0), axis=0), tl.max(tl.abs(y1), axis=0)), tl.max(tl.abs(y2), axis=0))
            amax_safe = tl.maximum(amax, 1e-12)
            scale = amax_safe / 127.0
            inv_scale = 127.0 / amax_safe
            tl.store(scale_ptr + row, scale)

            q0 = y0 * inv_scale
            q0 = tl.where(q0 >= 0.0, tl.floor(q0 + 0.5), tl.ceil(q0 - 0.5))
            q1 = y1 * inv_scale
            q1 = tl.where(q1 >= 0.0, tl.floor(q1 + 0.5), tl.ceil(q1 - 0.5))
            q2 = y2 * inv_scale
            q2 = tl.where(q2 >= 0.0, tl.floor(q2 + 0.5), tl.ceil(q2 - 0.5))
            tl.store(qob + c0, tl.clamp(q0, -127.0, 127.0).to(tl.int8))
            tl.store(qob + c1, tl.clamp(q1, -127.0, 127.0).to(tl.int8))
            tl.store(qob + c2, tl.clamp(q2, -127.0, 127.0).to(tl.int8), mask=m2)
