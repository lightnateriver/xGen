"""VcLaser v6 on a local [B=1, S, H, D] shard. No process group or all-to-all."""
import math
import struct

import torch
from torch.nn import functional as F

from . import quanta2a_ops as ops
from .sp8 import SP8Attention


def _word(tag):
    return struct.unpack("<f", struct.pack("<I", tag))[0]


class LocalVCAttention:
    """Build padding and INT8-PV metadata once per denoising step, outside the block loop."""

    def __init__(self, rotary, size, step, *, pv7=True):
        self.size = size
        self.pv = 16 if step == 0 else (7 if step >= 3 and pv7 else 8)
        # Packed-scale unpack requires 8 groups of 128 rows. Padding is not an
        # input token. Only K/V use a whole V quantization section (4096).
        align = 256 if self.pv == 16 else 1024
        self.padded = (size + align - 1) // align * align
        self.rotary = tuple(F.pad(x, (0, 0, 0, self.padded - size)).contiguous() for x in rotary)
        self.magic = None
        if self.pv != 16:
            self.kv_pad = (size + 4095) // 4096 * 4096
            tail = self.kv_pad - size
            tag = 0x49505700 if self.pv == 7 else 0x49505600
            self.magic = torch.tensor(
                [_word(tag | 32), _word(0x574C0000 | tail) if tail >= 256 else 0.0],
                dtype=torch.float32, device=rotary[0].device,
            )

    def __call__(self, attn, project):
        size, padded = self.size, self.padded
        heads, dim = attn.heads, attn.head_dim

        def rows(layer):
            x = project(layer)
            if padded != size:
                x = F.pad(x, (0, 0, 0, padded - size))
            return x.view(1, padded, heads, dim)

        def qk(layer, norm):
            return ops.qk_single_v2(
                rows(layer), norm.weight, *self.rotary, size, eps=norm.eps,
                pack_scale=4 if self.pv == 16 else 5,
            )

        v = ops.v_pack_bhsd(rows(attn.to_v), size).view(1, heads, padded, dim)
        q, qs = qk(attn.to_q, attn.norm_q)
        k, ks = qk(attn.to_k, attn.norm_k)
        if self.pv == 16:
            q, qs, k, ks = q[None], qs[None], k[None], ks[None]
        else:
            q, v, qs = ops.post_a2a_unpack_vq_int8v5_uneven(
                q, v, heads, [padded], size, 132 if self.pv == 7 else 32,
            )
            k, ks = ops.post_a2a_unpack_k_pack_kgroup_uneven(
                k, heads, [padded], 32 if self.pv == 7 else 1,
                out_sq=self.kv_pad, s_real=size,
            )
        raw, stats = SP8Attention._call_vc_laser(
            qs, ks, q, k, v, 1.0 / math.sqrt(dim), padded, size, self.magic,
        )
        out = ops.finalnorm_o_send(raw, stats, 1, padded)
        return out[:, :, :size].transpose(1, 2).reshape(1, size, heads * dim)


@torch.no_grad()
def check_local_vc(device):
    """Reject stale 7-head kernels and incorrect CANN provider order before serving.

    An incompatible provider accepts the packed V as ordinary FP16 without
    raising. Check both INT8-PV modes with the real 56-head layout and padding.
    Use a private CPU RNG so that this check never changes a request's seed.
    """
    from types import SimpleNamespace

    n, heads, dim = 1113, 56, 128
    rng = torch.Generator(device="cpu").manual_seed(732)
    def sample():
        return torch.randn(1, n, heads, dim, dtype=torch.bfloat16, generator=rng, device="cpu").to(device)

    q, k, v = sample(), sample(), sample()
    norm = torch.nn.RMSNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
    attn = SimpleNamespace(heads=heads, head_dim=dim, to_q=q, to_k=k, to_v=v, norm_q=norm, norm_k=norm)
    rotary = (torch.ones(n, 96, device=device), torch.zeros(n, 96, device=device))
    reference = F.scaled_dot_product_attention(
        norm(q).transpose(1, 2), norm(k).transpose(1, 2), v.transpose(1, 2),
    ).transpose(1, 2).flatten(2).float()
    for step in (1, 3):
        result = LocalVCAttention(rotary, n, step)(attn, lambda t: t.flatten(2))
        cosine = F.cosine_similarity(reference.flatten(), result.float().flatten(), dim=0).item()
        if not cosine >= 0.97:
            raise RuntimeError(
                f"Failed 56-head Image VC v6 check at step {step} (cos={cosine:.5f}). "
                "Rebuild the INT8-PV override from this checkout and place it before "
                "H3_VC_ATTN_STOCK_DIR in ASCEND_CUSTOM_OPP_PATH before starting Python."
            )
