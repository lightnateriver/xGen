"""Custom Ascend C kernels for SP8 QuantA2A & fast DiT vector pipelines."""
import os
from pathlib import Path
import torch
from .capabilities import get_vector_blocks
from .loader import load_library

_loaded_path = None


def load_from_path(path):
    """Select a packaged binary before invoking the shared xGen operators."""
    global _loaded_path
    path = Path(path).resolve()
    if _loaded_path is not None and path != _loaded_path:
        raise RuntimeError(f"H3 operators already loaded from {_loaded_path}")
    load_library(str(path))
    _loaded_path = path


def _ensure_loaded():
    global _loaded_path
    if _loaded_path is None:
        path = Path(os.environ.get(
            "H3_QUANTA2A_OPS_LIBRARY",
            Path(__file__).parent / "f5_quanta2a/build/libh3_quanta2a_ops.so",
        )).resolve()
        load_from_path(path)


def _resolve_blocks(blocks, tensor=None) -> int:
    if blocks is None:
        return get_vector_blocks(tensor.device if tensor is not None else None)
    return int(blocks)


def qk_rope_quant(q, k, v, wq, wk, cos, sin, valid_local, *, eps=1e-5, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.qk_rope_quant(
        q, k, v, wq, wk, cos, sin, int(valid_local), float(eps), _resolve_blocks(blocks, q)
    )


def post_a2a_unpack(qi_r, ki_r, vh_r, qks_r, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack(qi_r, ki_r, vh_r, qks_r, _resolve_blocks(blocks, qi_r))


def sp8_merge_quant(o_r, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.sp8_merge_quant(o_r, _resolve_blocks(blocks, o_r))


def finalnorm_o_send(raw_out, stats, sp_size, sq, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.finalnorm_o_send(
        raw_out, stats, int(sp_size), int(sq), _resolve_blocks(blocks, raw_out)
    )


def f2bc_fast_norm(x, weight, scale, shift, indices, *, eps=1e-5, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.f2bc_fast_norm(
        x, weight, scale, shift, indices, float(eps), _resolve_blocks(blocks, x)
    )


def f2bc_fast_res(x, branch, gate, weight, scale, shift, indices, *, eps=1e-5, blocks=None, flags=0):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.f2bc_fast_res(
        x, branch, gate, weight, scale, shift, indices, float(eps), _resolve_blocks(blocks, x), int(flags)
    )


def swiglu_fast(u, *, tile=4800, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.swiglu_fast(u, int(tile), _resolve_blocks(blocks, u))


def swiglu_gate_first(u, *, tile=4800, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.swiglu_gate_first(u, int(tile), _resolve_blocks(blocks, u))


def vae_qknorm_rope_bnsd(q, k, v, cos, sin, *, eps=1e-5, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.vae_qknorm_rope_bnsd(
        q, k, v, cos, sin, float(eps), _resolve_blocks(blocks, q)
    )


def v_pack_bhsd(v, valid_local, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.v_pack_bhsd(v, int(valid_local), _resolve_blocks(blocks, v))


def qk_single_rope_quant(x, w, cos, sin, valid_local, *, eps=1e-5, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.qk_single_rope_quant(
        x, w, cos, sin, int(valid_local), float(eps), _resolve_blocks(blocks, x)
    )


def post_a2a_unpack_vq(qi_r, vh_r, qs_r, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_vq(qi_r, vh_r, qs_r, _resolve_blocks(blocks, qi_r))


def post_a2a_unpack_k(ki_r, ks_r, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_k(ki_r, ks_r, _resolve_blocks(blocks, ki_r))


def qk_single_v2(x, w, cos, sin, valid_local, *, eps=1e-5, pack_scale=0, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.qk_single_v2(
        x, w, cos, sin, int(valid_local), float(eps), int(pack_scale), _resolve_blocks(blocks, x)
    )


def post_a2a_unpack_vq_pack(qi_r, vh_r, sq, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_vq_pack(qi_r, vh_r, int(sq), _resolve_blocks(blocks, qi_r))


def post_a2a_unpack_k_pack(ki_r, sq, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_k_pack(ki_r, int(sq), _resolve_blocks(blocks, ki_r))


def qk_single_v2_head_slice(x, w, cos, sin, sp_size, p_start, p_count, valid_local, *, eps=1e-5, pack_scale=5, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.qk_single_v2_head_slice(
        x, w, cos, sin, int(sp_size), int(p_start), int(p_count), int(valid_local),
        float(eps), int(pack_scale), _resolve_blocks(blocks, x),
    )


def post_a2a_unpack_vq_pack_uneven(qi_r, vh_r, p_heads, sq_splits, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_vq_pack_uneven(
        qi_r, vh_r, int(p_heads), [int(s) for s in sq_splits], _resolve_blocks(blocks, qi_r),
    )


def post_a2a_unpack_k_pack_uneven(ki_r, p_heads, sq_splits, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_k_pack_uneven(
        ki_r, int(p_heads), [int(s) for s in sq_splits], _resolve_blocks(blocks, ki_r),
    )


def finalnorm_o_send_uneven(raw_out, stats, sq_splits, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.finalnorm_o_send_uneven(
        raw_out, stats, [int(s) for s in sq_splits], _resolve_blocks(blocks, raw_out),
    )


def sp8_merge_quant_split(o_a, o_b, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.sp8_merge_quant_split(o_a, o_b, _resolve_blocks(blocks, o_a))


def sp8_merge_quant_split3(o_a, o_b, o_c, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.sp8_merge_quant_split3(o_a, o_b, o_c, _resolve_blocks(blocks, o_a))


def post_a2a_unpack_vq_int8v5_uneven(qi_r, vh_r, p_heads, sq_splits, s_real, sec_blocks, *, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_vq_int8v5_uneven(
        qi_r, vh_r, int(p_heads), [int(s) for s in sq_splits], int(s_real), int(sec_blocks),
        _resolve_blocks(blocks, qi_r),
    )


def post_a2a_unpack_k_pack_kgroup_uneven(ki_r, p_heads, splits, k_group_blks, *, out_sq=0, s_real=0, blocks=None):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_k_pack_kgroup_uneven(
        ki_r, int(p_heads), [int(x) for x in splits], int(k_group_blks), int(out_sq), int(s_real),
        _resolve_blocks(blocks, ki_r),
    )
