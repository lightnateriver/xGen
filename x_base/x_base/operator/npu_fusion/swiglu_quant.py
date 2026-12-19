"""Keep H3 fast-path selection and the old Python entry points."""
import os

from . import loader


def library_path(implementation="scalar"):
    if implementation not in ("scalar", "vector", "reuse"):
        raise ValueError(f"Unknown SwiGLU implementation: {implementation}")
    return loader.library_path("swiglu")


def swiglu_quantize(u, *, tile=2048, blocks=None, scale_mode=1):
    # The standalone package ships the reuse kernel for all standard calls.
    if tile not in (1024, 2048):
        raise ValueError("tile must be 1024 or 2048")
    return loader.backend().swiglu_quant(u, tile=tile, blocks=blocks, scale_mode=scale_mode)


def swiglu_quantize_vector(u, *, tile=2048, blocks=None, scale_mode=1):
    return swiglu_quantize(u, tile=tile, blocks=blocks, scale_mode=scale_mode)


def swiglu_quantize_reuse(u, *, tile=4096, blocks=None, scale_mode=1):
    if scale_mode == 1 and os.getenv("H3_SWIGLU_FAST") == "1" and u.dim() == 3 and u.size(2) <= 28672:
        if u.requires_grad:
            raise ValueError("SwiGLU fusion is inference-only")
        from . import quanta2a_ops
        fast_tile = int(os.getenv("H3_SWIGLU_FAST_TILE", "4800"))
        return quanta2a_ops.swiglu_fast(u, tile=fast_tile, blocks=blocks)
    return loader.backend().swiglu_quant(u, tile=tile, blocks=blocks, scale_mode=scale_mode)
