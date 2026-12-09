"""Experimental two-output NQ adapters, separate from the seven-output debug API."""
import os
from pathlib import Path
import torch
from .capabilities import get_vector_blocks
from .loader import load_library

_paths = {}


def library_path(cached=False):
    if cached in _paths:
        return _paths[cached]
    stem = 'h3_norm_affine_quant2' + ('_cached' if cached else '')
    env = 'H3_NQ2_CACHED_LIBRARY' if cached else 'H3_NQ2_LIBRARY'
    return Path(os.environ.get(env, Path(__file__).parent/'f2_nq2/build'/('lib'+stem+'.so'))).resolve()


def norm_affine_quant(x, weight, scale, shift, indices, *, eps=1e-5, blocks=None, cached=False):
    blocks = get_vector_blocks(x.device) if blocks is None else int(blocks)
    if any(v.requires_grad for v in [x, weight, scale, shift]):
        raise ValueError('Experimental inference only; detach parameters explicitly')
    if cached and os.environ.get("H3_F2BC_FAST", "0") == "1" and x.dim() == 3 and x.size(2) <= 5376:
        from . import quanta2a_ops
        return quanta2a_ops.f2bc_fast_norm(x, weight, scale, shift, indices, eps=eps, blocks=blocks)
    if cached not in _paths:
        path = library_path(cached)
        load_library(str(path))
        _paths[cached] = path
    ns = torch.ops.h3_phaa_nq2_cached if cached else torch.ops.h3_phaa_nq2
    return ns.fused(x, weight, scale, shift, indices, eps, blocks)


def residual_norm_affine_quant(x, branch, gate, weight, scale, shift, indices, *, eps=1e-5, blocks=None, cached=True):
    blocks = get_vector_blocks(x.device) if blocks is None else int(blocks)
    if any(v.requires_grad for v in [x, branch, gate, weight, scale, shift]):
        raise ValueError("Experimental inference only; detach parameters explicitly")
    if cached and os.environ.get("H3_F2BC_FAST", "0") == "1" and x.dim() == 3 and x.size(2) <= 5376:
        from . import quanta2a_ops
        flags = 1 if os.environ.get("H3_F2BC_FAST_EXACT_RES", "0") == "1" else 0
        return quanta2a_ops.f2bc_fast_res(
            x, branch, gate, weight, scale, shift, indices, eps=eps, blocks=blocks, flags=flags
        )
    if cached not in _paths:
        path = library_path(cached)
        load_library(str(path))
        _paths[cached] = path
    ns = torch.ops.h3_phaa_nq2_cached if cached else torch.ops.h3_phaa_nq2
    return ns.residual_fused(x, branch, gate, weight, scale, shift, indices, eps, blocks)
