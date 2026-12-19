"""H3 normalization policy. The standalone package ships the cached NQ2 kernel."""
import os

from . import loader


def library_path(cached=False):
    return loader.library_path("norm")


def _fast(x, cached):
    return cached and os.getenv("H3_F2BC_FAST") == "1" and x.dim() == 3 and x.size(2) <= 5376


def norm_affine_quant(x, weight, scale, shift, indices, *, eps=1e-5, blocks=None, cached=False):
    if _fast(x, cached):
        if any(t.requires_grad for t in (x, weight, scale, shift)):
            raise ValueError("NQ2 fusion is inference-only")
        from . import quanta2a_ops
        return quanta2a_ops.f2bc_fast_norm(x, weight, scale, shift, indices, eps=eps, blocks=blocks)
    return loader.backend().norm_affine_quant(x, weight, scale, shift, indices, eps=eps, blocks=blocks)


def residual_norm_affine_quant(x, branch, gate, weight, scale, shift, indices, *, eps=1e-5, blocks=None, cached=True):
    if _fast(x, cached):
        if any(t.requires_grad for t in (x, branch, gate, weight, scale, shift)):
            raise ValueError("NQ2 fusion is inference-only")
        from . import quanta2a_ops
        flags = int(os.getenv("H3_F2BC_FAST_EXACT_RES") == "1")
        return quanta2a_ops.f2bc_fast_res(
            x, branch, gate, weight, scale, shift, indices, eps=eps, blocks=blocks, flags=flags,
        )
    return loader.backend().residual_norm_affine_quant(
        x, branch, gate, weight, scale, shift, indices, eps=eps, blocks=blocks,
    )
