from pathlib import Path
import os
import torch
from .capabilities import get_vector_blocks
from .loader import load_library
_loaded=False
_vector_loaded=False
_reuse_loaded=False
_loaded_paths={}


def library_path(implementation='scalar'):
    if implementation in _loaded_paths: return _loaded_paths[implementation]
    names={'scalar':('H3_SWIGLU_QUANT_LIBRARY','libh3_swiglu_quant.so'),
           'vector':('H3_SWIGLU_QUANT_VECTOR_LIBRARY','libh3_swiglu_quant_vector.so'),
           'reuse':('H3_SWIGLU_QUANT_REUSE_LIBRARY','libh3_swiglu_quant_reuse.so')}
    env,name=names[implementation]
    return Path(os.environ.get(env,Path(__file__).parent/'f1b/build'/name)).resolve()


def swiglu_quantize(u,*,tile=2048,blocks=None,scale_mode=1):
    blocks = get_vector_blocks(u.device) if blocks is None else int(blocks)
    global _loaded
    if not _loaded:
        path=library_path('scalar')
        load_library(str(path)); _loaded=True; _loaded_paths['scalar']=path
    if u.requires_grad: raise ValueError('Experimental inference-only F1b has no backward')
    return torch.ops.h3_phaa_fusion_quant.swiglu_quantize(u,tile,blocks,scale_mode)


def swiglu_quantize_vector(u,*,tile=2048,blocks=None,scale_mode=1):
    blocks = get_vector_blocks(u.device) if blocks is None else int(blocks)
    global _vector_loaded
    if not _vector_loaded:
        path=library_path('vector')
        load_library(str(path)); _vector_loaded=True; _loaded_paths['vector']=path
    if u.requires_grad: raise ValueError('Experimental inference-only F1b has no backward')
    return torch.ops.h3_phaa_fusion_quant_vector.swiglu_quantize(u,tile,blocks,scale_mode)


def swiglu_quantize_reuse(u,*,tile=4096,blocks=None,scale_mode=1):
    blocks = get_vector_blocks(u.device) if blocks is None else int(blocks)
    global _reuse_loaded
    if u.requires_grad: raise ValueError('Experimental inference-only F1b has no backward')
    if scale_mode == 1 and os.environ.get("H3_SWIGLU_FAST", "0") == "1" and u.dim() == 3 and u.size(2) <= 28672:
        from . import quanta2a_ops
        fast_tile = int(os.environ.get("H3_SWIGLU_FAST_TILE", "4800"))
        return quanta2a_ops.swiglu_fast(u, tile=fast_tile, blocks=blocks)
    if not _reuse_loaded:
        path=library_path('reuse')
        load_library(str(path)); _reuse_loaded=True; _loaded_paths['reuse']=path
    return torch.ops.h3_phaa_fusion_quant_reuse.swiglu_quantize(u,tile,blocks,scale_mode)
