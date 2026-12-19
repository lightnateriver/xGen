"""PHAA7 SP4 views and argument checks. The caller owns buffers and streams."""
import torch

from . import loader


def library_path():
    return loader.library_path("layout")


def pack_qkv(q, k, v, q_send, k_send, v_send, *, W=4, P=7, C=2, tile=64, blocks=None):
    if (W, P, C) != (4, 7, 2):
        raise ValueError("Only SP4/PHAA7/2 heads supported")
    return loader.backend().pack_qkv(q, k, v, q_send, k_send, v_send, tile=tile, blocks=blocks)


def unpack_qkv(q_recv, k_recv, v_recv, *, L):
    result = []
    for x in (q_recv, k_recv, v_recv):
        if (x.ndim != 5 or x.shape[0] != 4 or tuple(x.shape[2:]) != (1, 2, 128)
                or not x.is_contiguous() or x.dtype != torch.bfloat16):
            raise ValueError("contiguous BF16 [4,S,1,2,128] required")
        if not 0 < L <= 4 * x.shape[1]:
            raise ValueError("Invalid effective length")
        result.append(x.flatten(0, 1).permute(1, 2, 0, 3).narrow(2, 0, L))
    return tuple(result)


def pack_back(attn, back_send, *, L, S, W=4, tile=64, blocks=None):
    if W != 4:
        raise ValueError("Only SP4 supported")
    return loader.backend().pack_back(attn, back_send, L=L, S=S, tile=tile, blocks=blocks)


def merge_back(back_recv, merged, *, W=4, P=7, C=2, tile=64, blocks=None):
    if (W, P, C) != (4, 7, 2):
        raise ValueError("Only SP4/PHAA7/2 heads supported")
    return loader.backend().merge_back(back_recv, merged, tile=tile, blocks=blocks)
