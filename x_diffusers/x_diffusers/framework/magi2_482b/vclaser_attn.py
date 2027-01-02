"""MAGI-2 dense VcLaser v6 (INT8-QK + INT8-PV8/PV7 + K-Group 32 + Fused FP32 Sink) on Ascend 910B3.

100% DENSE full attention (ZERO sparsity). Uses the repository's VcLaser v6 AscendC kernel
compiled with optional per-head FP32 attention sink fusion (`k_scale_gm[3] == 0x53494E4B`,
`rf[..., 4] = sink[h]`, exact `l_new += (125/128) * exp(min(sink - m_new, 80))`).

Controlled via env vars (default OFF):
- ``MAGI2_VCLASER_ATTN=1``: enable VcLaser v6 dense attention on 910B3
- ``MAGI2_VCLASER_MIN_STEP=1``: keep early high-noise step(s) (default step 0) in exact BF16 FA
- ``MAGI2_VCLASER_PV7_MIN_STEP=3``: use 8-bit INT8-PV on steps [min_step, pv7_min_step) and 7-bit PV7 after
- ``MAGI2_VCLASER_KGROUP=32``: K scale group size in 128-token blocks (32 => 4096 tokens, matching H3)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
from typing import Optional

import torch
import torch.nn.functional as F

_CURRENT_STEP: int = 0
_LOADED: bool = False
_LOAD_FAILED: bool = False
_MAGIC_CACHE: dict[tuple[int, int, int, torch.device], torch.Tensor] = {}
_DUMMY_QI_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_lib(env_key: str, *rel_candidates: str) -> Optional[str]:
    direct = os.environ.get(env_key, "").strip()
    if direct and Path(direct).is_file():
        return direct
    for root_env in ("XGEN_H3_NPU_DIR", "XGEN_VC_BUILD_DIR"):
        base = os.environ.get(root_env, "").strip()
        if base:
            for rel in rel_candidates:
                cand = Path(base) / rel
                if cand.is_file():
                    return str(cand)
    for rel in rel_candidates:
        cand = _REPO_ROOT / rel
        if cand.is_file():
            return str(cand)
    return None


def set_current_step(step: int) -> None:
    global _CURRENT_STEP
    _CURRENT_STEP = int(step)


def current_step() -> int:
    return _CURRENT_STEP


def _u32_as_f32(val: int) -> float:
    return struct.unpack("<f", struct.pack("<I", val & 0xFFFFFFFF))[0]


def is_enabled_for_current_step() -> bool:
    if os.environ.get("MAGI2_VCLASER_ATTN", "0") != "1":
        return False
    min_step = int(os.environ.get("MAGI2_VCLASER_MIN_STEP", "1"))
    return _CURRENT_STEP >= min_step


def _ensure_loaded() -> bool:
    global _LOADED, _LOAD_FAILED
    if _LOADED:
        return True
    if _LOAD_FAILED:
        return False
    try:
        if not hasattr(torch.ops, "vc_laser_gain_head_cache") or not hasattr(torch.ops.vc_laser_gain_head_cache, "build_gains"):
            gain_lib = _resolve_lib(
                "MAGI2_VCLASER_GAIN_LIB",
                "build/h3-npu/vc-attention/build/mindie_laser_gain_head_cache/libvc_laser_gain_head_cache.so",
                "mindie_laser_gain_head_cache/libvc_laser_gain_head_cache.so",
            )
            if not gain_lib:
                raise FileNotFoundError("Set MAGI2_VCLASER_GAIN_LIB or source build/h3-npu/env.sh")
            torch.ops.load_library(gain_lib)
        if not hasattr(torch.ops, "vc_laser_quant_pv_runtime_cores") or not hasattr(torch.ops.vc_laser_quant_pv_runtime_cores, "la"):
            bridge_lib = _resolve_lib(
                "MAGI2_VCLASER_BRIDGE_LIB",
                "build/h3-npu/vc-attention/build/mindie_laser_quant_pv_runtime_cores_bridge/libvc_laser_quant_pv_runtime_cores_bridge.so",
                "mindie_laser_quant_pv_runtime_cores_bridge/libvc_laser_quant_pv_runtime_cores_bridge.so",
            )
            if not bridge_lib:
                raise FileNotFoundError("Set MAGI2_VCLASER_BRIDGE_LIB or source build/h3-npu/env.sh")
            torch.ops.load_library(bridge_lib)
        if not hasattr(torch.ops, "h3_quanta2a_ops") or not hasattr(torch.ops.h3_quanta2a_ops, "post_a2a_unpack_vq_int8v5_uneven"):
            f5_lib = _resolve_lib(
                "H3_QUANTA2A_OPS_LIBRARY",
                "build/h3-npu/lib/libh3_quanta2a_ops.so",
                "x_base/x_base/operator/npu_fusion/f5_quanta2a/build/libh3_quanta2a_ops.so",
                "libh3_quanta2a_ops.so",
            )
            if not f5_lib:
                raise FileNotFoundError("Set H3_QUANTA2A_OPS_LIBRARY or run tools/build_h3_optimizations.sh")
            torch.ops.load_library(f5_lib)
        _LOADED = True
        return True
    except Exception as exc:
        _LOAD_FAILED = True
        print(f"[magi2][vclaser] disabled (load failed): {type(exc).__name__}: {exc}", flush=True)
        return False


def _get_magic_tensor(use_p7: bool, sb: int, wl: int, device: torch.device) -> torch.Tensor:
    key = (int(use_p7), sb, wl, device)
    t = _MAGIC_CACHE.get(key)
    if t is None:
        tag = 0x49505700 if use_p7 else 0x49505600
        wl_word = (0x574C0000 | wl) if wl >= 256 else 0
        sink_magic = 0x53494E4B  # "SINK"
        t = torch.tensor(
            [_u32_as_f32(tag | sb), _u32_as_f32(wl_word), _u32_as_f32(sink_magic)],
            dtype=torch.float32,
            device=device,
        )
        _MAGIC_CACHE[key] = t
    return t


def _quantize_q_b128(q_valid: torch.Tensor, s_q_pad: int) -> tuple[torch.Tensor, torch.Tensor]:
    """q_valid [S_real, H_q, 128] bf16 -> qi [1, H_q, s_q_pad, 128] int8, qs [1, H_q, s_q_pad//128] fp32."""
    from . import fused_ops

    if (
        q_valid.dtype == torch.bfloat16
        and q_valid.shape[-1] == 128
        and s_q_pad % 128 == 0
        and fused_ops.is_enabled(q_valid)
    ):
        return fused_ops.quant_q_b128(q_valid, s_q_pad)
    s_real, h_q, d = q_valid.shape
    q_h = q_valid.transpose(0, 1).contiguous()  # [H_q, S_real, 128]
    if s_q_pad > s_real:
        q_h = F.pad(q_h, (0, 0, 0, s_q_pad - s_real))
    nb = s_q_pad // 128
    qb = q_h.view(h_q, nb, 128, d)
    max_abs = qb.abs().amax(dim=(2, 3)).float()  # [H_q, nb]
    qs = torch.where(max_abs > 0.0, max_abs * (1.0 / 127.0), torch.ones_like(max_abs))
    qi = torch.round(qb.float() * (1.0 / qs[:, :, None, None])).clamp(-127.0, 127.0).to(torch.int8)
    return qi.view(1, h_q, s_q_pad, d).contiguous(), qs.unsqueeze(0).contiguous()


def _quantize_k_grouped(k_valid: torch.Tensor, s_kv_pad: int, k_group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """k_valid [S_real, H_kv, 128] bf16 -> ki [1, H_kv, s_kv_pad, 128] int8, ks [1, H_kv, s_kv_pad//128] fp32."""
    s_real, h_kv, d = k_valid.shape
    k_h = k_valid.transpose(0, 1).contiguous()  # [H_kv, S_real, 128]
    if s_kv_pad > s_real:
        k_h = F.pad(k_h, (0, 0, 0, s_kv_pad - s_real))
    kg = max(1, int(k_group))
    grp_tok = kg * 128
    n_grp = s_kv_pad // grp_tok
    kb = k_h.view(h_kv, n_grp, grp_tok, d)
    max_abs = kb.abs().amax(dim=(2, 3)).float()  # [H_kv, n_grp]
    ks_g = torch.where(max_abs > 0.0, max_abs * (1.0 / 127.0), torch.ones_like(max_abs))
    ki = torch.round(kb.float() * (1.0 / ks_g[:, :, None, None])).clamp(-127.0, 127.0).to(torch.int8)
    ks = ks_g.repeat_interleave(kg, dim=-1) if kg > 1 else ks_g
    return ki.view(1, h_kv, s_kv_pad, d).contiguous(), ks.unsqueeze(0).contiguous()


def _pack_v_int8v5(v_valid: torch.Tensor, s_kv_pad: int, eff_sb: int) -> torch.Tensor:
    """Pack v_valid [S_real, H_kv, 128] -> vh_i8 [1, H_kv, s_kv_pad, 128] fp16 container via f5 kernel."""
    s_real, h_kv, d = v_valid.shape
    dev = v_valid.device
    v_h = v_valid.transpose(0, 1).to(torch.float16).contiguous()  # [H_kv, S_real, 128]
    if s_kv_pad > s_real:
        v_h = F.pad(v_h, (0, 0, 0, s_kv_pad - s_real))
    # post_a2a_unpack_vq_int8v5_uneven expects 8 SP slices, each <= 32768 & multiple of 128.
    # Since s_kv_pad is a multiple of 4096 (sb=32*128) or 1024 (sb=8*128), s_kv_pad // 8 is ALWAYS a multiple of 128!
    splits = [int(s_kv_pad) // 8] * 8
    if h_kv == 1:
        vh_r = v_h.reshape(s_kv_pad, d).contiguous()
    else:
        # Interleave split-major [r, h_kv, sq_r, d] for multi-head KV
        parts = []
        off = 0
        for c in splits:
            parts.append(v_h[:, off : off + c, :].reshape(h_kv * c, d))
            off += c
        vh_r = torch.cat(parts, dim=0).contiguous()
    tot_ext = sum(c + (((c // 128) * 32 + 127) // 128) for c in splits)
    dkey = (h_kv * tot_ext, dev)
    dummy_qi = _DUMMY_QI_CACHE.get(dkey)
    if dummy_qi is None:
        dummy_qi = torch.zeros((h_kv * tot_ext, d), dtype=torch.int8, device=dev)
        _DUMMY_QI_CACHE[dkey] = dummy_qi
    # 40 vector cores on 910B3
    _, vh_i8, _ = torch.ops.h3_quanta2a_ops.post_a2a_unpack_vq_int8v5_uneven(
        dummy_qi, vh_r, int(h_kv), splits, int(s_real), int(eff_sb), 40
    )
    return vh_i8


def prep_kv_for_vclaser(
    k_valid: torch.Tensor,
    v_valid: torch.Tensor,
    *,
    h_q: int,
    step: Optional[int] = None,
) -> Optional[dict]:
    """Pre-quantize K and pack V for VcLaser v6 (can run while Q All-to-All is in flight over HCCS!)."""
    if k_valid.device.type != "npu" or k_valid.shape[-1] != 128:
        return None
    s_real, h_kv, d = k_valid.shape
    if s_real < 4096 or h_q % h_kv != 0:
        return None
    if not _ensure_loaded():
        return None

    step_i = _CURRENT_STEP if step is None else int(step)
    pv7_min_step = int(os.environ.get("MAGI2_VCLASER_PV7_MIN_STEP", "3"))
    use_p7 = step_i >= pv7_min_step
    sb = int(os.environ.get("MAGI2_VCLASER_SB", "32"))
    if sb not in (8, 16, 32):
        sb = 32
    k_group = int(os.environ.get("MAGI2_VCLASER_KGROUP", "32")) if use_p7 else 1

    sb_tok = sb * 128
    s_q_pad = ((s_real + 255) // 256) * 256
    s_kv_pad = ((s_real + sb_tok - 1) // sb_tok) * sb_tok
    if s_kv_pad < 4096 or s_kv_pad > 262144:
        return None
    wl = s_kv_pad - s_real
    eff_sb = (100 + sb) if use_p7 else sb
    keys_arg = s_kv_pad if wl >= 256 else s_real

    ki_kv, ks_kv = _quantize_k_grouped(k_valid, s_kv_pad, k_group)
    vh_kv = _pack_v_int8v5(v_valid, s_kv_pad, eff_sb)
    magic = _get_magic_tensor(use_p7, sb, wl, k_valid.device)
    group_size = h_q // h_kv
    max_chunk = min(4, group_size) if h_q > 7 else min(h_q, group_size)
    return {
        "s_real": s_real,
        "s_q_pad": s_q_pad,
        "s_kv_pad": s_kv_pad,
        "keys_arg": keys_arg,
        "ki_kv": ki_kv,
        "ks_kv": ks_kv,
        "vh_kv": vh_kv,
        "magic": magic,
        "h_kv": h_kv,
        "group_size": group_size,
        "max_chunk": max_chunk,
    }


def vclaser_attention_pipelined_head_to_seq(
    q_full: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    scale: float,
    kv_prep: Optional[dict] = None,
    step: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """VcLaser v6 + pipelined chunked head_to_seq All-to-All (overlaps chunk 0 comm with chunk 1 compute!).

    Inputs: ``q_full`` [S_full, H_q, 128], ``k_full``/``v_full`` [S_full, H_kv, 128], ``sinks`` [H_q].
    Returns: ``out_seq`` [S_full // ws, ws * H_q, 128] bf16 (exact match to ``head_to_seq(attention_with_sinks(...))``),
    or None if VcLaser preconditions are not met.
    """
    from . import parallel

    s_full, h_q, d = q_full.shape
    if kv_prep is None:
        kv_prep = prep_kv_for_vclaser(k_full[:valid], v_full[:valid], h_q=h_q, step=step)
    if kv_prep is None:
        return None

    ws = parallel.world_size()
    s_real = kv_prep["s_real"]
    s_q_pad = kv_prep["s_q_pad"]
    s_kv_pad = kv_prep["s_kv_pad"]
    keys_arg = kv_prep["keys_arg"]
    ki_kv, ks_kv, vh_kv = kv_prep["ki_kv"], kv_prep["ks_kv"], kv_prep["vh_kv"]
    magic = kv_prep["magic"]
    h_kv = kv_prep["h_kv"]
    group_size = kv_prep["group_size"]
    max_chunk = kv_prep["max_chunk"]

    qi_all, qs_all = _quantize_q_b128(q_full[:s_real], s_q_pad)
    sinks_f32 = sinks.float()

    # If single chunk or world_size==1, no pipelining needed
    total_chunks = h_kv * ((group_size + max_chunk - 1) // max_chunk)
    if ws == 1 or total_chunks == 1:
        out_full = torch.zeros_like(q_full)
        for kv_i in range(h_kv):
            ki_exp = ki_kv[:, kv_i : kv_i + 1].expand(1, max_chunk, s_kv_pad, d).contiguous()
            ks_exp = ks_kv[:, kv_i : kv_i + 1].expand(1, max_chunk, -1).contiguous()
            vh_exp = vh_kv[:, kv_i : kv_i + 1].expand(1, max_chunk, s_kv_pad, d).contiguous()
            for sub in range(0, group_size, max_chunk):
                hc = min(max_chunk, group_size - sub)
                qh0, qh1 = kv_i * group_size + sub, kv_i * group_size + sub + hc
                coeff, rf = torch.ops.vc_laser_gain_head_cache.build_gains(
                    qs_all[:, qh0:qh1].contiguous(), ks_exp[:, :hc].contiguous(), float(scale)
                )
                rf.view(1, hc, -1, 8)[0, :, :, 4] = sinks_f32[qh0:qh1].view(hc, 1)
                rf.reshape(-1)[1:4].copy_(magic)
                raw, stats = torch.ops.vc_laser_quant_pv_runtime_cores.la(
                    qi_all[:, qh0:qh1].contiguous(), ki_exp[:, :hc].contiguous(), vh_exp[:, :hc].contiguous(),
                    coeff, rf, float(scale), int(keys_arg), True
                )
                res = torch.ops.h3_quanta2a_ops.finalnorm_o_send(raw, stats, 1, int(s_q_pad), 40)
                out_full[:s_real, qh0:qh1, :] = res[0, :, :s_real, :].transpose(0, 1)
                del coeff, rf, raw, stats, res
            del ki_exp, ks_exp, vh_exp
        return parallel.head_to_seq(out_full)

    # Multi-chunk pipelined path (e.g. MAGI-2 SP8: h_kv=1, h_q=8 -> 2 chunks of 4 heads!).
    # Launch async head_to_seq on chunk 0 immediately while chunk 1 runs on AICore!
    pending: list[tuple[int, int, object]] = []
    for kv_i in range(h_kv):
        ki_exp = ki_kv[:, kv_i : kv_i + 1].expand(1, max_chunk, s_kv_pad, d).contiguous()
        ks_exp = ks_kv[:, kv_i : kv_i + 1].expand(1, max_chunk, -1).contiguous()
        vh_exp = vh_kv[:, kv_i : kv_i + 1].expand(1, max_chunk, s_kv_pad, d).contiguous()
        for sub in range(0, group_size, max_chunk):
            hc = min(max_chunk, group_size - sub)
            qh0 = kv_i * group_size + sub
            qh1 = qh0 + hc
            qi_c = qi_all[:, qh0:qh1].contiguous()
            qs_c = qs_all[:, qh0:qh1].contiguous()
            ki_c = ki_exp if hc == max_chunk else ki_exp[:, :hc].contiguous()
            ks_c = ks_exp if hc == max_chunk else ks_exp[:, :hc].contiguous()
            vh_c = vh_exp if hc == max_chunk else vh_exp[:, :hc].contiguous()

            coeff, rf = torch.ops.vc_laser_gain_head_cache.build_gains(qs_c, ks_c, float(scale))
            rf.view(1, hc, -1, 8)[0, :, :, 4] = sinks_f32[qh0:qh1].view(hc, 1)
            rf.reshape(-1)[1:4].copy_(magic)
            raw, stats = torch.ops.vc_laser_quant_pv_runtime_cores.la(
                qi_c, ki_c, vh_c, coeff, rf, float(scale), int(keys_arg), True
            )
            res = torch.ops.h3_quanta2a_ops.finalnorm_o_send(raw, stats, 1, int(s_q_pad), 40)
            del qi_c, qs_c, coeff, rf, raw, stats
            chunk_full = torch.zeros((s_full, hc, d), dtype=q_full.dtype, device=q_full.device)
            chunk_full[:s_real] = res[0, :, :s_real, :].transpose(0, 1)
            del res
            pending.append((qh0, hc, parallel.head_to_seq_async(chunk_full)))
        del ki_exp, ks_exp, vh_exp

    # Reassemble [s_local, ws, H_q_local, d] -> [s_local, ws * H_q_local, d] in EXACT rank-major head order!
    s_local = s_full // ws
    out_seq = torch.empty((s_local, ws, h_q, d), dtype=q_full.dtype, device=q_full.device)
    for qh0, hc, finish_fn in pending:
        part = finish_fn()  # [s_local, ws * hc, d]
        out_seq[:, :, qh0 : qh0 + hc, :] = part.view(s_local, ws, hc, d)
        del part
    return out_seq.reshape(s_local, ws * h_q, d)


def vclaser_attention_with_sinks(
    q_valid: torch.Tensor,
    k_valid: torch.Tensor,
    v_valid: torch.Tensor,
    sinks: torch.Tensor,
    *,
    scale: float,
    step: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """Dense VcLaser v6 INT8-PV8/PV7 attention with fused FP32 sink for MAGI-2 GQA on 910B3.

    Inputs: q_valid [S, H_q, 128], k_valid [S, H_kv, 128], v_valid [S, H_kv, 128] (bf16), sinks [H_q] (fp32).
    Returns: [S, H_q, 128] bf16, or None if preconditions are not met (caller falls back to BF16 FA).
    """
    if q_valid.device.type != "npu" or q_valid.shape[-1] != 128:
        return None
    s_real, h_q, d = q_valid.shape
    h_kv = k_valid.shape[1]
    if s_real < 4096 or h_q % h_kv != 0:
        return None
    if not _ensure_loaded():
        return None

    step_i = _CURRENT_STEP if step is None else int(step)
    pv7_min_step = int(os.environ.get("MAGI2_VCLASER_PV7_MIN_STEP", "3"))
    use_p7 = step_i >= pv7_min_step
    sb = int(os.environ.get("MAGI2_VCLASER_SB", "32"))  # 32 blocks = 4096 tokens/section
    if sb not in (8, 16, 32):
        sb = 32
    k_group = int(os.environ.get("MAGI2_VCLASER_KGROUP", "32")) if use_p7 else 1

    sb_tok = sb * 128
    s_q_pad = ((s_real + 255) // 256) * 256
    s_kv_pad = ((s_real + sb_tok - 1) // sb_tok) * sb_tok
    if s_kv_pad < 4096 or s_kv_pad > 262144:
        return None
    wl = s_kv_pad - s_real
    eff_sb = (100 + sb) if use_p7 else sb
    keys_arg = s_kv_pad if wl >= 256 else s_real

    # Quantize Q (all H_q heads) and K/V (only H_kv=1 head on SP8 -> 8x cheaper!).
    qi_all, qs_all = _quantize_q_b128(q_valid, s_q_pad)
    ki_kv, ks_kv = _quantize_k_grouped(k_valid, s_kv_pad, k_group)
    vh_kv = _pack_v_int8v5(v_valid, s_kv_pad, eff_sb)

    magic = _get_magic_tensor(use_p7, sb, wl, q_valid.device)
    group_size = h_q // h_kv
    # VcLaser v6 supported_heads on 910B3 is 1..7 -> split H_q=8 into 4+4 heads (both 100% full-wave!).
    max_chunk = min(4, group_size) if h_q > 7 else min(h_q, group_size)
    out = torch.empty((s_real, h_q, d), dtype=q_valid.dtype, device=q_valid.device)
    sinks_f32 = sinks.float()

    for kv_i in range(h_kv):
        ki_1 = ki_kv[:, kv_i : kv_i + 1]
        ks_1 = ks_kv[:, kv_i : kv_i + 1]
        vh_1 = vh_kv[:, kv_i : kv_i + 1]
        q_start_base = kv_i * group_size
        # Pre-expand KV once for max_chunk (4 heads = ~60 MB, <0.2ms)
        ki_exp = ki_1.expand(1, max_chunk, s_kv_pad, d).contiguous()
        ks_exp = ks_1.expand(1, max_chunk, -1).contiguous()
        vh_exp = vh_1.expand(1, max_chunk, s_kv_pad, d).contiguous()

        for sub in range(0, group_size, max_chunk):
            hc = min(max_chunk, group_size - sub)
            qh0 = q_start_base + sub
            qh1 = qh0 + hc
            qi_c = qi_all[:, qh0:qh1].contiguous()
            qs_c = qs_all[:, qh0:qh1].contiguous()
            ki_c = ki_exp if hc == max_chunk else ki_exp[:, :hc].contiguous()
            ks_c = ks_exp if hc == max_chunk else ks_exp[:, :hc].contiguous()
            vh_c = vh_exp if hc == max_chunk else vh_exp[:, :hc].contiguous()

            coeff, rf = torch.ops.vc_laser_gain_head_cache.build_gains(qs_c, ks_c, float(scale))
            # Write per-head FP32 attention sink into slot 4 of every Q-block, and magic [tag|sb, wl, "SINK"] into rf[1..3].
            rf.view(1, hc, -1, 8)[0, :, :, 4] = sinks_f32[qh0:qh1].view(hc, 1)
            rf.reshape(-1)[1:4].copy_(magic)
            raw, stats = torch.ops.vc_laser_quant_pv_runtime_cores.la(
                qi_c, ki_c, vh_c, coeff, rf, float(scale), int(keys_arg), True
            )
            # Fused FP32 raw * stats -> BF16 on 40 AIV cores (~0.3ms, zero FP32 temp alloc)
            res = torch.ops.h3_quanta2a_ops.finalnorm_o_send(raw, stats, 1, int(s_q_pad), 40)
            out[:, qh0:qh1, :] = res[0, :, :s_real, :].transpose(0, 1)
            del qi_c, qs_c, coeff, rf, raw, stats, res
        del ki_exp, ks_exp, vh_exp

    return out
