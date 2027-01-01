"""Grouped-query attention for the 482B model. A sink contributes a logit and no value."""

import torch


def _torch_attention(q, k, v, scale):
    """Bound temporary scores to ~64 MiB per chunk, without expanding K/V to Q heads."""
    length, heads, dim = q.shape
    groups = k.shape[1]
    rows = max(1, (16 * 1024**2) // (length * heads))
    kt = k.transpose(0, 1).float().transpose(1, 2)
    values = v.transpose(0, 1).float()
    output = torch.empty_like(q)
    lse = q.new_empty((length, heads), dtype=torch.float32)
    for start in range(0, length, rows):
        block = q[start : start + rows]
        queries = block.reshape(len(block), groups, -1, dim).transpose(0, 1).reshape(groups, -1, dim)
        scores = torch.bmm(queries.float(), kt).mul_(scale)
        sums = torch.logsumexp(scores, dim=-1)
        result = torch.bmm(torch.softmax(scores, dim=-1), values)
        output[start : start + rows] = result.view(groups, len(block), -1, dim).transpose(0, 1).reshape_as(block)
        lse[start : start + rows] = sums.view(groups, len(block), -1).transpose(0, 1).reshape(len(block), heads)
    return output, lse


def _npu_attention(q, k, v, scale):
    import torch_npu

    # Standard FA training outputs expose the row max and sum, including for grouped queries.
    bnsd = [x.transpose(0, 1).unsqueeze(0).contiguous() for x in (q, k, v)]
    out, maximum, total = torch_npu.npu_fusion_attention(
        *bnsd,
        head_num=q.shape[1],
        input_layout="BNSD",
        scale=scale,
        keep_prob=1.0,
        sparse_mode=0,
    )[:3]
    lse = maximum[0, :, :, 0].float() + total[0, :, :, 0].float().log()
    return out[0].transpose(0, 1), lse.T


def attention_with_sinks(q, k, v, sinks, valid):
    """Compute attention over valid rows only. Keep the official BF16 rounding before sink correction."""
    if not 0 < valid <= q.shape[0] or q.shape[1] % k.shape[1]:
        raise ValueError("Invalid MAGI-2 sequence length or GQA head count")
    scale = q.shape[-1] ** -0.5
    output = torch.zeros_like(q)
    q, k, v = q[:valid], k[:valid], v[:valid]
    if q.device.type == "cuda":
        from flash_attn import flash_attn_func

        value, lse, _ = flash_attn_func(q[None], k[None], v[None], softmax_scale=scale, return_attn_probs=True)
        value, lse = value[0], lse[0].T
    elif q.device.type == "npu":
        from . import vclaser_attn

        if vclaser_attn.is_enabled_for_current_step():
            vc_out = vclaser_attn.vclaser_attention_with_sinks(q, k, v, sinks, scale=scale)
            if vc_out is not None:
                output[:valid] = vc_out
                return output
        value, lse = _npu_attention(q, k, v, scale)
    else:
        value, lse = _torch_attention(q, k, v, scale)
    weight = torch.sigmoid(lse - sinks.float())
    output[:valid] = value.float() * weight[..., None]
    return output
