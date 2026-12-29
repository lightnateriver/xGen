"""Ascend 950 DT MiniMax-H3 DiT backend for vLLM-Omni (zero Omni source patches).

Supports three explicit profiles:
  - ``s0_base`` : Keeps Omni BF16 DiT weights & BF16 attention precision (M1 bit-exact
                  Ascend C BF16 FA or native BF16 FA) while enabling xGen 950DT lossless
                  Triton UB-resident Mod V2 / Cross-Block fusion and fused SwiGLU.
  - ``step1``   : INT8 GEMM (with optional FRACTAL_NZ prepack) + 950DT Triton UB-resident
                  fused Residual/Gate + RMSNorm + AdaLN + Dynamic INT8 Quant + fused
                  QK-Norm/RoPE + single-collective SP8 Ulysses + Ascend C HiF8 M4.3 FA.
  - ``step5a3`` : ``step1`` + Ascend C HiF8 M4.3 Block-Sparse Attention
                  (sp=0.70, skip_steps=2, end_step=16, local_radius=1, prefix_extra=1024,
                  mask_reuse=2) + FRACTAL_NZ INT8 weights.

Note on final AdaLN: vLLM-Omni INT8 natively quantizes ``final_layer.adaln_proj.linear``
with W8A8 (matching xGen's ``--h3_final_adaln int8`` saturation/contrast parity).
"""
from __future__ import annotations

import importlib
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
from vllm_omni.diffusion.forward_context import get_forward_context
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MiniMaxH3DiTBlock,
    indexed_gate,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

from .dit import REQUEST, matmul, projection, rotary_pair
from .resident import INT8_METHODS, native_weights, timed

LOG = logging.getLogger("vllm_omni.xgen.950")
_EXT_CACHE: dict[str, Any] = {}
_COMM_STREAMS: dict[int, Any] = {}
_COMM_PACING_EVENTS: dict[int, list[Any]] = {}
_NPU950_AIV_CORES = 64


def _get_comm_stream_950(device: torch.device):
    idx = device.index if device.index is not None else 0
    stream = _COMM_STREAMS.get(idx)
    if stream is None:
        stream = torch.npu.Stream(device=device)
        _COMM_STREAMS[idx] = stream
    return stream


def _import_950_mod(name: str):
    """Load 950DT operator module from wheel bundle or x_base."""
    for pkg in ("x_vllm_omni.kernels_950", "x_base.operator.npu_950"):
        try:
            return importlib.import_module(f"{pkg}.{name}")
        except ImportError:
            continue
    return None


def _candidate_950_so_dirs(subdir: str) -> list[Path]:
    dirs: list[Path] = []
    for env_key in ("XGEN_950_H3_ATTN_SO_DIR", "XGEN_OMNI_950_BUNDLE"):
        env_dir = os.environ.get(env_key, "").strip()
        if env_dir:
            p = Path(env_dir)
            dirs.extend([p, p / subdir / "build", p / "kernels" / subdir / "build"])
    pkg_root = Path(__file__).resolve().parent
    dirs.append(pkg_root / "npu_950")
    parents = pkg_root.parents
    if len(parents) > 1:
        dirs.append(parents[1] / "experimental" / "h3_attn_a5" / "kernels" / subdir / "build")
    dirs.append(Path.cwd() / "experimental" / "h3_attn_a5" / "kernels" / subdir / "build")
    return dirs


def load_950_ext(mod_name: str, subdir: str):
    if mod_name in _EXT_CACHE:
        return _EXT_CACHE[mod_name]
    for d in _candidate_950_so_dirs(subdir):
        if d.is_dir():
            s = str(d)
            if s not in sys.path:
                sys.path.insert(0, s)
            try:
                mod = importlib.import_module(mod_name)
                _EXT_CACHE[mod_name] = mod
                LOG.info("xGen 950DT loaded Ascend C extension %s from %s", mod_name, d)
                return mod
            except ImportError:
                pass
    try:
        mod = importlib.import_module(mod_name)
        _EXT_CACHE[mod_name] = mod
        return mod
    except ImportError:
        return None


def _extract_prefix_len(video_layout: Any, vsa_prefix_segments: tuple[int, ...] | None, max_seqlen: int) -> int:
    if vsa_prefix_segments:
        return max(0, int(sum(vsa_prefix_segments)))
    if video_layout is not None:
        spans = getattr(video_layout, "video_spans", None)
        if spans:
            first = spans[0]
            start = getattr(first, "start", None)
            if start is None and isinstance(first, (tuple, list)) and len(first) >= 1:
                start = first[0]
            if start is not None:
                return max(0, int(start))
    return 0


def _extract_bsa_protected_spans(
    video_layout: Any,
    vsa_prefix_segments: tuple[int, ...] | None,
    max_seqlen: int,
    *,
    extra_prefix: int = 1024,
    max_dense_seg_tokens: int = 2560,
    max_prefix_ratio: float = 0.15,
) -> tuple[tuple[int, int], ...]:
    """Extract compact (start, end) control/audio token spans that stay 100% dense under BSA.

    In vLLM-Omni Ref2VA, ``vsa_prefix_segments`` lays out:
        [text_sl, ref_block_0, ..., ref_block_k, target_audio_sl]
    followed by ``target_video_sl``. Visual reference segments can span 45%-65% of
    ``max_seqlen``; forcing them all dense starves video-to-video Top-K to 0 and ruins
    both temporal coherence and speedup. Keep text, compact audio-ref segments, and
    target audio 100% dense while letting large visual reference blocks compete via
    content-adaptive Top-K alongside long-range target-video frames.
    """
    L = max(0, int(max_seqlen))
    if L == 0:
        return ()
    extra = max(0, int(extra_prefix))
    if vsa_prefix_segments:
        segs = [max(0, int(s)) for s in vsa_prefix_segments if int(s) > 0]
        if not segs:
            return ()
        total_prefix = sum(segs)
        if total_prefix <= int(max_prefix_ratio * L):
            return ((0, min(L, total_prefix + extra)),)
        spans: list[tuple[int, int]] = []
        cursor = 0
        for idx, seg_len in enumerate(segs):
            start = cursor
            end = min(L, cursor + seg_len)
            cursor += seg_len
            if idx == 0:
                spans.append((0, min(L, min(seg_len, max_dense_seg_tokens) + extra)))
            elif seg_len <= max_dense_seg_tokens:
                spans.append((start, end))
        spans.sort()
        merged: list[tuple[int, int]] = []
        for s, e in spans:
            if e <= s:
                continue
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        return tuple(merged)

    prefix = _extract_prefix_len(video_layout, None, L)
    if prefix <= 0:
        return ()
    if prefix <= int(max_prefix_ratio * L):
        return ((0, min(L, prefix + extra)),)
    head_end = min(prefix, max_dense_seg_tokens + extra)
    audio_tail = min(1024, max(0, prefix - head_end))
    out_spans = [(0, min(L, head_end))]
    if audio_tail > 0:
        out_spans.append((prefix - audio_tail, min(L, prefix)))
    return tuple(out_spans)


def _rms_norm_adaln_950_bf16(x, norm_w, shift, scale, indices, eps, pending_gate):
    """Lossless 950DT UB-resident Triton RMSNorm + Indexed AdaLN (optional Cross-Block gate)."""
    mod_v2 = _import_950_mod("indexed_modulation_950_v2")
    rows = x.shape[0]
    if mod_v2 is not None and getattr(mod_v2, "HAS_TRITON", False) and x.shape[-1] == 5376 and x.dtype == torch.bfloat16:
        nprogs = min(_NPU950_AIV_CORES, rows)
        if pending_gate is None:
            out = torch.empty_like(x)
            mod_v2._pers_rms_norm_indexed_5376_v2[(nprogs,)](
                out, x, norm_w, shift, scale, indices,
                rows, float(eps),
                x.stride(0), shift.stride(0), scale.stride(0),
                NPROGS=nprogs,
            )
            return x, out
        prev_gate, prev_branch = pending_gate
        res_out = torch.empty_like(x)
        mod_out = torch.empty_like(x)
        mod_v2._pers_gate_rms_norm_indexed_5376_v2[(nprogs,)](
            res_out, mod_out, x, prev_gate, prev_branch, norm_w, shift, scale, indices,
            rows, float(eps),
            x.stride(0), prev_gate.stride(0), prev_branch.stride(0), shift.stride(0), scale.stride(0),
            NPROGS=nprogs,
        )
        return res_out, mod_out

    # Pure PyTorch fallback
    if pending_gate is not None:
        prev_gate, prev_branch = pending_gate
        residual = (x.float() + prev_gate.index_select(0, indices).float() * prev_branch.float()).to(x.dtype)
    else:
        residual = x
    u = residual.float()
    n = (u * torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + float(eps)) * norm_w.float()).to(x.dtype).float()
    h = (n * (1.0 + scale.index_select(0, indices).float()) + shift.index_select(0, indices).float()).to(x.dtype)
    return residual, h


def _rms_norm_adaln_950_int8(x, norm_w, shift, scale, indices, eps, pending_gate):
    """Fused 950DT UB-resident Residual/Gate + RMSNorm + Indexed AdaLN + Dynamic INT8 Quant."""
    import torch_npu

    mod_v2 = _import_950_mod("indexed_modulation_950_v2")
    rows = x.shape[0]
    if (
        pending_gate is not None
        and mod_v2 is not None
        and getattr(mod_v2, "HAS_TRITON", False)
        and x.shape[-1] == 5376
        and x.dtype == torch.bfloat16
    ):
        prev_gate, prev_branch = pending_gate
        res_out = torch.empty_like(x)
        q_out = torch.empty(x.shape, dtype=torch.int8, device=x.device)
        s_out = torch.empty((rows,), dtype=torch.float32, device=x.device)
        nprogs = min(_NPU950_AIV_CORES, rows)
        mod_v2._pers_gate_rms_norm_indexed_5376_int8_v2[(nprogs,)](
            res_out, q_out, s_out, x, prev_gate, prev_branch, norm_w, shift, scale, indices,
            rows, float(eps),
            x.stride(0), prev_gate.stride(0), prev_branch.stride(0), shift.stride(0), scale.stride(0),
            NPROGS=nprogs,
        )
        return res_out, q_out, s_out

    residual, h = _rms_norm_adaln_950_bf16(x, norm_w, shift, scale, indices, eps, pending_gate)
    h_q, h_s = torch_npu.npu_dynamic_quant(h)
    return residual, h_q, h_s


def _qk_norm_rope_950(q: torch.Tensor, k: torch.Tensor, q_norm, k_norm, cos: torch.Tensor, sin: torch.Tensor):
    """Fused 950DT Triton QK-RMSNorm + partial 96-dim RoPE for [T_local, 56, 128]."""
    rope_mod = _import_950_mod("rope_950")
    seq_len, heads, d = q.shape
    if (
        rope_mod is not None
        and getattr(rope_mod, "HAS_TRITON", False)
        and d == 128
        and heads <= 64
        and q.dtype == torch.bfloat16
        and cos.shape == (seq_len, 96)
    ):
        q_c = q.contiguous()
        k_c = k.contiguous()
        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        q_out = torch.empty_like(q_c)
        k_out = torch.empty_like(k_c)
        nprogs = min(_NPU950_AIV_CORES, seq_len)
        q_eps = float(getattr(q_norm, "variance_epsilon", getattr(q_norm, "eps", 1e-5)))
        k_eps = float(getattr(k_norm, "variance_epsilon", getattr(k_norm, "eps", 1e-5)))
        rope_mod._pers_qk_rms_partial_rope96_kernel[(nprogs,)](
            q_c, q_norm.weight.contiguous(), cos_c, sin_c, q_out,
            seq_len, heads, q_eps, nprogs,
        )
        rope_mod._pers_qk_rms_partial_rope96_kernel[(nprogs,)](
            k_c, k_norm.weight.contiguous(), cos_c, sin_c, k_out,
            seq_len, heads, k_eps, nprogs,
        )
        return q_out, k_out

    # Safe fallback
    qn = q_norm(q)
    kn = k_norm(k)
    c0, c1 = cos[:, :48].unsqueeze(1), cos[:, 48:96].unsqueeze(1)
    s0, s1 = sin[:, :48].unsqueeze(1), sin[:, 48:96].unsqueeze(1)
    q0, q1, q2 = qn[..., :48].float(), qn[..., 48:96].float(), qn[..., 96:]
    k0, k1, k2 = kn[..., :48].float(), kn[..., 48:96].float(), kn[..., 96:]
    qo = torch.cat([(q0 * c0 - q1 * s0).to(q.dtype), (q1 * c1 + q0 * s1).to(q.dtype), q2], dim=-1)
    ko = torch.cat([(k0 * c0 - k1 * s0).to(k.dtype), (k1 * c1 + k0 * s1).to(k.dtype), k2], dim=-1)
    return qo, ko


def _sp8_ulysses_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group, max_seqlen: int):
    """Single fused All-to-All for (Q, K, V): [T_local, 56, 128] -> 3 x [1, 7, max_seqlen, 128] BNSD."""
    t_local = q.shape[0]
    # Pack [3, T_local, 8, 7, 128] -> [8, 3, T_local, 7, 128]
    qkv_send = torch.stack((q, k, v), dim=0).view(3, t_local, 8, 7, 128).permute(2, 0, 1, 3, 4).contiguous()
    qkv_recv = torch.empty_like(qkv_send)
    dist.all_to_all_single(qkv_recv, qkv_send, group=group)
    # [8, 3, T_local, 7, 128] -> [3, 8*T_local, 7, 128] -> slice [:max_seqlen] -> [3, 7, L, 128]
    qkv_full = qkv_recv.permute(1, 0, 2, 3, 4).reshape(3, 8 * t_local, 7, 128)[:, :max_seqlen]
    q_bnsd = qkv_full[0].transpose(0, 1).unsqueeze(0).contiguous()
    k_bnsd = qkv_full[1].transpose(0, 1).unsqueeze(0).contiguous()
    v_bnsd = qkv_full[2].transpose(0, 1).unsqueeze(0).contiguous()
    return q_bnsd, k_bnsd, v_bnsd


def _sp8_ulysses_out(out_bnsd: torch.Tensor, group, packed_total: int) -> torch.Tensor:
    """Reverse SP8 All-to-All: [1, 7, L, 128] -> [T_local, 7168]."""
    t_local = packed_total // 8
    # [1, 7, L, 128] -> [L, 7, 128]
    o = out_bnsd.squeeze(0).transpose(0, 1)
    if o.shape[0] < packed_total:
        pad = packed_total - o.shape[0]
        o = F.pad(o, (0, 0, 0, 0, 0, pad))
    o_send = o.reshape(8, t_local, 7, 128).contiguous()
    o_recv = torch.empty_like(o_send)
    dist.all_to_all_single(o_recv, o_send, group=group)
    return o_recv.transpose(0, 1).reshape(t_local, 7168).contiguous()


def _run_950_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mode: str,
    step: int,
    layer_index: int,
    prefix_len: int,
    hits: dict,
    cache_key_id: int | None = None,
    protected_spans: tuple[tuple[int, int], ...] | None = None,
) -> torch.Tensor:
    """Dispatch BNSD [1, H_chunk, L, 128] attention to Ascend 950 DT kernels."""
    L = q.shape[2]
    attn_scale = 1.0 / math.sqrt(128.0)
    cores = int(os.environ.get("XGEN_950_H3_ATTN_CORES", "32"))
    cid = layer_index if cache_key_id is None else cache_key_id

    if mode == "s0_base":
        ext_bf16 = load_950_ext("h3_fa_bf16_ext", "m1_bf16")
        if ext_bf16 is not None and L >= 512:
            hits["fa_950_bf16"] += 1
            return ext_bf16.forward(q, k, v, attn_scale, 0, cores)
        hits["fa_950_sdpa"] += 1
        return F.scaled_dot_product_attention(q, k, v, scale=attn_scale)

    if mode == "step5a3" and L >= 1024:
        bsa_mod = _import_950_mod("bsa_fast_950")
        if step == 0 and cid == 0 and bsa_mod is not None:
            bsa_mod.clear_bsa_step_cache()
        skip_steps = int(os.environ.get("XGEN_950_BSA_SKIP_STEPS", "2"))
        end_step = int(os.environ.get("XGEN_950_BSA_END_STEP", "16"))
        if skip_steps <= step < end_step:
            ext_bsa = load_950_ext("h3_fa_m43_bsa_ext", "m43_bsa_hif8")
            if bsa_mod is not None and ext_bsa is not None:
                hits["fa_950_bsa"] += 1
                return bsa_mod._run_m43_bsa_512(
                    q, k, v, L,
                    prefix_len=prefix_len,
                    extra_prefix=int(os.environ.get("XGEN_950_BSA_PREFIX_EXTRA", "1024")),
                    local_radius=int(os.environ.get("XGEN_950_BSA_LOCAL_RADIUS", "1")),
                    sparsity=float(os.environ.get("XGEN_950_BSA_SPARSITY", "0.7")),
                    attn_scale=attn_scale,
                    t_idx=step,
                    skip_steps=skip_steps,
                    cache_key_id=cid,
                    mask_reuse=int(os.environ.get("XGEN_950_BSA_MASK_REUSE", "2")),
                    protected_spans=protected_spans,
                )

    ext_m43 = load_950_ext("h3_fa_m43_ext", "m43_fused_hif8")
    if ext_m43 is not None and L >= 512:
        hits["fa_950_m43"] += 1
        return ext_m43.forward_fused(q, k, v, attn_scale, cores)

    hits["fa_950_sdpa_fallback"] += 1
    return F.scaled_dot_product_attention(q, k, v, scale=attn_scale)


def _sp8_phaa_attention_950(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    group,
    max_seqlen: int,
    packed_total: int,
    mode: str,
    step: int,
    layer_index: int,
    prefix_len: int,
    protected_spans: tuple[tuple[int, int], ...] | None,
    hits: dict,
) -> torch.Tensor:
    """Overlapped PHAA Ulysses SP8 attention on Ascend 950 DT (matches standalone --phaa_num 7).

    Splits the 7 local heads/rank into ``XGEN_950_OMNI_PHAA_CHUNKS`` chunks (default 7) and
    overlaps chunk c+1 QKV All-to-All and chunk c-1 Out All-to-All on a dedicated comm stream
    against chunk c Ascend C FlashAttention on the compute stream, using device-side stream
    join (zero host sync). Set ``XGEN_950_OMNI_PHAA_CHUNKS=1`` for single-collective fallback.
    """
    num_chunks = int(os.environ.get("XGEN_950_OMNI_PHAA_CHUNKS", "7"))
    num_chunks = max(1, min(7, num_chunks))
    if num_chunks == 1:
        qb, kb, vb = _sp8_ulysses_qkv(q, k, v, group, max_seqlen)
        attn_out = _run_950_attention(
            qb, kb, vb, mode=mode, step=step, layer_index=layer_index,
            prefix_len=prefix_len, hits=hits, cache_key_id=layer_index,
            protected_spans=protected_spans,
        )
        return _sp8_ulysses_out(attn_out, group, packed_total)

    t_local = q.shape[0]
    base, rem = divmod(7, num_chunks)
    chunk_sizes = [base + (1 if i < rem else 0) for i in range(num_chunks)]
    chunk_offsets = [sum(chunk_sizes[:i]) for i in range(num_chunks)]

    q4 = q.view(t_local, 8, 7, 128)
    k4 = k.view(t_local, 8, 7, 128)
    v4 = v.view(t_local, 8, 7, 128)

    compute_stream = torch.npu.current_stream()
    comm_stream = _get_comm_stream_950(q.device)
    dev_idx = q.device.index if q.device.index is not None else 0
    max_in_flight = int(os.environ.get("XGEN_950_PHAA_MAX_INFLIGHT", "2"))
    pacing_q = _COMM_PACING_EVENTS.setdefault(dev_idx, [])
    if max_in_flight > 0 and len(pacing_q) >= max_in_flight:
        pacing_q.pop(0).synchronize()

    def _pack_chunk(offset: int, cs: int) -> torch.Tensor:
        return (
            torch.stack(
                (
                    q4[:, :, offset:offset + cs, :],
                    k4[:, :, offset:offset + cs, :],
                    v4[:, :, offset:offset + cs, :],
                ),
                dim=0,
            )
            .permute(2, 0, 1, 3, 4)
            .contiguous()
        )

    pack_ready = [torch.npu.Event() for _ in range(num_chunks)]
    qkv_ready = [torch.npu.Event() for _ in range(num_chunks)]
    attn_done = [torch.npu.Event() for _ in range(num_chunks)]

    # Allocate QKV exchange buffers on-demand (<=2 chunks live at once) and avoid
    # record_stream() limbo accumulation under expandable_segments + TASK_QUEUE_ENABLE=2:
    # every send/recv buffer stays strongly referenced on compute_stream until after
    # compute_stream explicitly waits on qkv_ready[c] (for QKV) or comm_stream (for out).
    out_sends: list[torch.Tensor] = []
    out_recvs: list[torch.Tensor] = [
        torch.empty((8, t_local, cs, 128), dtype=q.dtype, device=q.device)
        for cs in chunk_sizes
    ]

    qkv_send_cur: torch.Tensor | None = _pack_chunk(chunk_offsets[0], chunk_sizes[0])
    qkv_recv_cur: torch.Tensor | None = torch.empty_like(qkv_send_cur)
    pack_ready[0].record(compute_stream)
    with torch.npu.stream(comm_stream):
        comm_stream.wait_event(pack_ready[0])
        dist.all_to_all_single(qkv_recv_cur, qkv_send_cur, group=group)
        qkv_ready[0].record(comm_stream)

    pad_tail = packed_total - max_seqlen
    for c in range(num_chunks):
        cs = chunk_sizes[c]
        qkv_send_nxt: torch.Tensor | None = None
        qkv_recv_nxt: torch.Tensor | None = None
        if c + 1 < num_chunks:
            qkv_send_nxt = _pack_chunk(chunk_offsets[c + 1], chunk_sizes[c + 1])
            qkv_recv_nxt = torch.empty_like(qkv_send_nxt)
            pack_ready[c + 1].record(compute_stream)
            with torch.npu.stream(comm_stream):
                comm_stream.wait_event(pack_ready[c + 1])
                dist.all_to_all_single(qkv_recv_nxt, qkv_send_nxt, group=group)
                qkv_ready[c + 1].record(comm_stream)

        compute_stream.wait_event(qkv_ready[c])
        # comm_stream finished reading qkv_send_cur before recording qkv_ready[c].
        qkv_send_cur = None
        # [8, 3, T_local, cs, 128] -> [3, 8*T_local, cs, 128] -> [:max_seqlen] -> [1, cs, L, 128]
        qkv_full = qkv_recv_cur.permute(1, 0, 2, 3, 4).reshape(3, packed_total, cs, 128)[:, :max_seqlen]
        qb = qkv_full[0].transpose(0, 1).unsqueeze(0).contiguous()
        kb = qkv_full[1].transpose(0, 1).unsqueeze(0).contiguous()
        vb = qkv_full[2].transpose(0, 1).unsqueeze(0).contiguous()
        qkv_full = None
        qkv_recv_cur = None

        attn_out = _run_950_attention(
            qb, kb, vb, mode=mode, step=step, layer_index=layer_index,
            prefix_len=prefix_len, hits=hits, cache_key_id=layer_index * num_chunks + c,
            protected_spans=protected_spans,
        )
        qb = kb = vb = None

        o = attn_out.squeeze(0).transpose(0, 1)  # [L, cs, 128]
        if pad_tail > 0:
            o = F.pad(o, (0, 0, 0, 0, 0, pad_tail))
        o_send = o.reshape(8, t_local, cs, 128).contiguous()
        out_sends.append(o_send)
        attn_done[c].record(compute_stream)

        with torch.npu.stream(comm_stream):
            comm_stream.wait_event(attn_done[c])
            dist.all_to_all_single(out_recvs[c], o_send, group=group)

        qkv_send_cur, qkv_recv_cur = qkv_send_nxt, qkv_recv_nxt

    compute_stream.wait_stream(comm_stream)
    out_sends.clear()
    out_full = torch.empty((t_local, 8, 7, 128), dtype=q.dtype, device=q.device)
    for c in range(num_chunks):
        off, cs = chunk_offsets[c], chunk_sizes[c]
        out_full[:, :, off:off + cs, :] = out_recvs[c].transpose(0, 1)
    out_recvs.clear()
    if max_in_flight > 0:
        done_ev = torch.npu.Event()
        done_ev.record(comm_stream)
        pacing_q.append(done_ev)
    hits["phaa_950_blocks"] += 1
    return out_full.reshape(t_local, 7168)


def unsupported_reason_950(block, x, kwargs, *, expect_int8: bool) -> str | None:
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
    if not ctx.sp_active:
        return "sp_inactive"
    if x.shape[0] * 8 != kwargs.get("packed_total", -1):
        return "sp_layout"
    if not 0 < kwargs.get("max_seqlen", 0) <= kwargs.get("packed_total", 0):
        return "length"
    rope_table = kwargs.get("rope_table")
    if rope_table is None or rope_table.shape != (x.shape[0], 96):
        return "rotary_layout"
    if expect_int8:
        for module, shape in (
            (attn.qkv_proj, (5376, 21504)),
            (attn.out_proj, (7168, 5376)),
            (block.mlp.fc1, (5376, 28672)),
            (block.mlp.fc2, (14336, 5376)),
        ):
            if type(getattr(module, "quant_method", None)).__name__ not in INT8_METHODS:
                return "linear_method"
            packed = getattr(block, "_nz", None) is not None and module in (attn.qkv_proj, block.mlp.fc1)
            if (
                module.weight.shape != shape
                or module.weight.dtype != torch.int8
                or (not packed and module.weight.device != x.device)
                or module.weight_scale.numel() != shape[1]
                or module.bias is not None
                or hasattr(module, "base_layer")
            ):
                return "linear_layout"
    return None


class XGen950Block(MiniMaxH3DiTBlock):
    """MiniMax-H3 block accelerated with Ascend 950 DT Triton + Ascend C kernels."""

    def __init__(self, block: MiniMaxH3DiTBlock, mode: str):
        nn.Module.__init__(self)
        self.layer_index = block.layer_index
        for name, child in block.named_children():
            self.add_module(name, child)
        self.train(block.training)
        self._xgen_950_mode = mode  # "s0_base" | "step1" | "step5a3"

    def _native(self, x, kwargs):
        with native_weights(self, x.device):
            return super().forward(x, **kwargs)

    def forward(self, x, **kwargs):
        state = REQUEST.get()
        if state is None:
            return self._native(x, kwargs)
        expect_int8 = self._xgen_950_mode in ("step1", "step5a3")
        reason = unsupported_reason_950(self, x, kwargs, expect_int8=expect_int8)
        if reason:
            if self.layer_index == 0 and not state.hits[f"native_{reason}"]:
                LOG.info(
                    "xGen 950DT fallback %s mode=%s shape=%s dtype=%s quant=%s",
                    reason, self._xgen_950_mode, tuple(x.shape), x.dtype,
                    type(getattr(self.attn.qkv_proj, "quant_method", None)).__name__,
                )
            state.hits[f"native_{reason}"] += 1
            return self._native(x, kwargs)

        step = get_forward_context().denoise_step_idx
        if step is None:
            step = 0
        indices = kwargs["combined_indices"].contiguous().view(-1).long()
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(kwargs["t_emb"])
        if shift_msa.dtype != torch.bfloat16:
            state.hits["native_table_dtype"] += 1
            return self._native(x, kwargs)

        import torch_npu

        cos, sin = rotary_pair(kwargs["rope_table"], state)
        ulysses_group = get_sp_group().ulysses_group
        max_seqlen = int(kwargs["max_seqlen"])
        packed_total = int(kwargs["packed_total"])
        prefix_len = _extract_prefix_len(
            kwargs.get("video_layout"), kwargs.get("vsa_prefix_segments"), max_seqlen
        )
        protected_spans = (
            _extract_bsa_protected_spans(
                kwargs.get("video_layout"),
                kwargs.get("vsa_prefix_segments"),
                max_seqlen,
                extra_prefix=int(os.environ.get("XGEN_950_BSA_PREFIX_EXTRA", "1024")),
                max_prefix_ratio=float(os.environ.get("XGEN_950_BSA_MAX_PREFIX_RATIO", "0.15")),
            )
            if self._xgen_950_mode == "step5a3"
            else None
        )
        pending = kwargs.get("pending_gate")

        if not expect_int8:
            # --- S0_base: Lossless BF16 DiT + 950DT Triton Mod V2 / QK-RoPE / SwiGLU ---
            residual, h = _rms_norm_adaln_950_bf16(
                x, self.norm1.weight, shift_msa, scale_msa, indices, self.norm1.variance_epsilon, pending
            )
            qkv, _ = self.attn.qkv_proj(h)
            q, k, v = qkv.view(x.shape[0], 3, 56, 128).unbind(dim=1)
            q, k = _qk_norm_rope_950(q, k, self.attn.q_norm, self.attn.k_norm, cos, sin)
            out_local = _sp8_phaa_attention_950(
                q, k, v, group=ulysses_group, max_seqlen=max_seqlen, packed_total=packed_total,
                mode="s0_base", step=step, layer_index=self.layer_index,
                prefix_len=prefix_len, protected_spans=None, hits=state.hits,
            )
            attn_proj, _ = self.attn.out_proj(out_local)
            residual, h_ff = _rms_norm_adaln_950_bf16(
                residual, self.norm2.weight, shift_mlp, scale_mlp, indices, self.norm2.variance_epsilon,
                (gate_msa, attn_proj),
            )
            gate_up, _ = self.mlp.fc1(h_ff)
            swiglu_out = torch_npu.npu_swiglu(gate_up, dim=-1)
            ff_out, _ = self.mlp.fc2(swiglu_out)
            state.hits["950_bf16_blocks"] += 1
        else:
            # --- Step1 / Step5a3: INT8 GEMM + 950DT Fused Mod+Quant + HiF8 M4.3 / BSA ---
            residual, h_q, h_s = _rms_norm_adaln_950_int8(
                x, self.norm1.weight, shift_msa, scale_msa, indices, self.norm1.variance_epsilon, pending
            )
            if getattr(self, "_nz", None) is not None:
                (w_q, w_k, w_v), fc1 = self._nz
                q = matmul(h_q, h_s, w_q, x.shape).view(x.shape[0], 56, 128)
                k = matmul(h_q, h_s, w_k, x.shape).view(x.shape[0], 56, 128)
                v = matmul(h_q, h_s, w_v, x.shape).view(x.shape[0], 56, 128)
                state.hits["nz_blocks"] += 1
            else:
                qkv = matmul(h_q, h_s, projection(self.attn.qkv_proj), x.shape)
                q, k, v = qkv.view(x.shape[0], 3, 56, 128).unbind(dim=1)
                fc1 = projection(self.mlp.fc1)

            q, k = _qk_norm_rope_950(q, k, self.attn.q_norm, self.attn.k_norm, cos, sin)
            out_local = _sp8_phaa_attention_950(
                q, k, v, group=ulysses_group, max_seqlen=max_seqlen, packed_total=packed_total,
                mode=self._xgen_950_mode, step=step, layer_index=self.layer_index,
                prefix_len=prefix_len, protected_spans=protected_spans, hits=state.hits,
            )
            oq, os_ = torch_npu.npu_dynamic_quant(out_local)
            attn_proj = matmul(oq, os_, projection(self.attn.out_proj), x.shape)

            residual, ff_q, ff_s = _rms_norm_adaln_950_int8(
                residual, self.norm2.weight, shift_mlp, scale_mlp, indices, self.norm2.variance_epsilon,
                (gate_msa, attn_proj),
            )
            gate_up = matmul(ff_q, ff_s, fc1, x.shape)
            swiglu_out = torch_npu.npu_swiglu(gate_up, dim=-1)
            sq, ss = torch_npu.npu_dynamic_quant(swiglu_out)
            ff_out = matmul(sq, ss, projection(self.mlp.fc2), x.shape)
            state.hits[f"950_{self._xgen_950_mode}_blocks"] += 1

        if kwargs.get("defer_gate"):
            return residual, (gate_mlp, ff_out)
        return indexed_gate(residual, gate_mlp, ff_out, indices)


def accelerate_blocks_950(model: nn.Module, mode: str) -> None:
    for i, block in enumerate(model.blocks):
        model.blocks[i] = XGen950Block(block, mode)


class XGen950DiT(MiniMaxH3DiTModel):
    _xgen_950_mode: str = "step1"

    def __init__(self, od_config, quant_config=None, **kwargs):
        super().__init__(od_config, quant_config, **kwargs)
        parallel = od_config.parallel_config
        sp8_ok = (parallel.ulysses_degree, parallel.ring_degree, parallel.tensor_parallel_size) == (8, 1, 1)
        if sp8_ok:
            if self._xgen_950_mode == "s0_base" or quant_config is not None:
                accelerate_blocks_950(self, self._xgen_950_mode)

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


class XGen950BaseDiT(XGen950DiT):
    _xgen_950_mode = "s0_base"


class XGen950Step1DiT(XGen950DiT):
    _xgen_950_mode = "step1"


class XGen950Step5a3DiT(XGen950DiT):
    _xgen_950_mode = "step5a3"
