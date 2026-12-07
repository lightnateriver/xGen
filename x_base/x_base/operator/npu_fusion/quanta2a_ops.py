"""Custom Ascend C kernels for SP8 QuantA2A & fast DiT vector pipelines."""
import os
from pathlib import Path
import torch
from .loader import load_library

_loaded_path = None


def _ensure_loaded():
    global _loaded_path
    if _loaded_path is None:
        path = Path(os.environ.get(
            "H3_QUANTA2A_OPS_LIBRARY",
            Path(__file__).parent / "f5_quanta2a/build/libh3_quanta2a_ops.so",
        )).resolve()
        load_library(str(path))
        _loaded_path = path


def qk_rope_quant(q, k, v, wq, wk, cos, sin, valid_local, *, eps=1e-5, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.qk_rope_quant(q, k, v, wq, wk, cos, sin, int(valid_local), float(eps), int(blocks))


def post_a2a_unpack(qi_r, ki_r, vh_r, qks_r, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack(qi_r, ki_r, vh_r, qks_r, int(blocks))


def sp8_merge_quant(o_r, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.sp8_merge_quant(o_r, int(blocks))


def finalnorm_o_send(raw_out, stats, sp_size, sq, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.finalnorm_o_send(raw_out, stats, int(sp_size), int(sq), int(blocks))


def f2bc_fast_norm(x, weight, scale, shift, indices, *, eps=1e-5, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.f2bc_fast_norm(x, weight, scale, shift, indices, float(eps), int(blocks))


def f2bc_fast_res(x, branch, gate, weight, scale, shift, indices, *, eps=1e-5, blocks=40, flags=0):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.f2bc_fast_res(
        x, branch, gate, weight, scale, shift, indices, float(eps), int(blocks), int(flags)
    )


def swiglu_fast(u, *, tile=4800, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.swiglu_fast(u, int(tile), int(blocks))


def vae_qknorm_rope_bnsd(q, k, v, cos, sin, *, eps=1e-5, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.vae_qknorm_rope_bnsd(q, k, v, cos, sin, float(eps), int(blocks))


def v_pack_bhsd(v, valid_local, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.v_pack_bhsd(v, int(valid_local), int(blocks))


def qk_single_rope_quant(x, w, cos, sin, valid_local, *, eps=1e-5, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.qk_single_rope_quant(x, w, cos, sin, int(valid_local), float(eps), int(blocks))


def post_a2a_unpack_vq(qi_r, vh_r, qs_r, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_vq(qi_r, vh_r, qs_r, int(blocks))


def post_a2a_unpack_k(ki_r, ks_r, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_k(ki_r, ks_r, int(blocks))



def qk_single_v2(x, w, cos, sin, valid_local, *, eps=1e-5, pack_scale=0, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.qk_single_v2(x, w, cos, sin, int(valid_local), float(eps), int(pack_scale), int(blocks))


def post_a2a_unpack_vq_pack(qi_r, vh_r, sq, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_vq_pack(qi_r, vh_r, int(sq), int(blocks))


def post_a2a_unpack_k_pack(ki_r, sq, *, blocks=40):
    _ensure_loaded()
    return torch.ops.h3_quanta2a_ops.post_a2a_unpack_k_pack(ki_r, int(sq), int(blocks))
