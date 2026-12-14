"""Opt-in H3-Image NPU block stack. The Image model retains its six PDD heads and timestep plan."""
from collections import Counter

import torch

from x_base import all_to_all_after_attn, all_to_all_before_attn, set_pad, split_sequence
from x_base.operator.npu_fusion import quanta2a_ops as ops
from x_base.operator.npu_fusion.gate_residual import gate_residual
from x_base.operator.npu_fusion.local_vc import LocalVCAttention, check_local_vc
from x_base.operator.npu_fusion.partial_rope import partial_rope_pair
from x_base.operator.npu_fusion.runtime import quant_linear, quant_matmul
from x_base.operator.npu_fusion.sp8 import SP8Attention
from x_base.operator.vc_attention import is_vc_int8pv_ready
from .minimax_h3_image import PAD_KEY


# Image only. Do not reuse a model's 20-step video counters or overwrite process defaults.
_SP8_OPTIONS = dict(
    H3_QUANT_A2A_LAG="0", H3_QK_ROPE_V2_MODE="5", H3_VC_INT8_PV="32",
    H3_VC_INT8_PV_MIN_STEP="1", H3_VC_INT8_PV_7BIT_MIN_STEP="3",
    H3_VC_KGROUP="32", H3_VC_KGROUP_MIN_STEP="3",
)


class ImageNPUBlocks:
    def __init__(self, model, backend, ff_chunk):
        self.world = model._xgen_image_sp
        self.group = model._xgen_image_parallel_manager.sp_group if self.world > 1 else None
        self.backend = backend
        self.ff_chunk = ff_chunk
        self.hits = model._xgen_image_hits = Counter()
        self.sp8 = SP8Attention()
        if backend == "vc_v6":
            if not is_vc_int8pv_ready() or not hasattr(torch.ops.vc_laser_gain_head_cache, "build_gains"):
                raise RuntimeError("Image v6 requires the VC ExpCast gain library and INT8-PV OPP")
            if self.world == 1:
                check_local_vc(next(model.parameters()).device)
        for i, block in enumerate(model.transformer_blocks):
            a = block.attn
            projections = (a.to_q, a.to_k, a.to_v, a.to_out[0], block.ff.net[0].proj, block.ff.net[2])
            if (a.heads != 56 or a.head_dim != 128 or block.norm1.weight.numel() != 5376
                    or block.ff.net[2].in_features != 14336 or not all(quant_linear(m) for m in projections)):
                raise ValueError(f"Unsupported Image W8A8 block layout at layer {i}")
            a._block_idx = i

    def local_length(self, length):
        if self.world == 8 and self.backend == "vc_v6" and length <= 262144:
            return (length + 1023) // 1024 * 128
        return (length + self.world - 1) // self.world

    def attention(self, attn, q, scale, shape, rotary, step, pad, local_vc, use_sp8):
        if use_sp8:
            self.hits["quant_a2a"] += 1
            return self.sp8.run_sp8(
                attn, q, scale, shape, *rotary, self.group,
                pad=pad, sq_splits=None, split_chunks=(2, 3, 2), step=step,
                quant_matmul=quant_matmul, int8pv_ready=is_vc_int8pv_ready,
                options=_SP8_OPTIONS, hits=self.hits,
            )

        def project(layer):
            return quant_matmul(q, scale, layer, shape)

        if local_vc is not None:
            out = local_vc(attn, project)
            self.hits[{16: "pv16", 8: "pv8", 7: "pv7_k4096"}[local_vc.pv]] += 1
        else:
            query, key, value = (project(m).unflatten(-1, (56, 128))
                                 for m in (attn.to_q, attn.to_k, attn.to_v))
            query, key = partial_rope_pair(attn.norm_q(query), attn.norm_k(key), *rotary)
            if self.world > 1:
                query, key, value = (all_to_all_before_attn(t, self.group, pad_key=PAD_KEY)
                                     for t in (query, key, value))
            inputs = tuple(t.transpose(1, 2) for t in (query, key, value))
            if self.backend in ("vc", "vc_v6"):
                from vc_attention import ascend_attention_expcast

                out = ascend_attention_expcast(*inputs)
                self.hits["vc_fp16_fallback" if self.backend == "vc_v6" else "vc_fp16"] += 1
            else:
                out = torch.nn.functional.scaled_dot_product_attention(*inputs)
                self.hits["sdpa"] += 1
            out = out.transpose(1, 2)
            if self.world > 1:
                out = all_to_all_after_attn(out, self.group, pad_key=PAD_KEY)
            out = out.flatten(2, 3)
        return attn.to_out[1](attn.to_out[0](out))

    def feed_forward(self, ff, q, scale, shape):
        chunk = self.ff_chunk or shape[1]
        outputs = []
        for start in range(0, shape[1], chunk):
            end = min(start + chunk, shape[1])
            u = quant_matmul(q[start:end], scale[start:end], ff.net[0].proj, (1, end - start, shape[2]))
            values, factors = ops.swiglu_fast(u)
            outputs.append(quant_matmul(values, factors, ff.net[2], u.shape))
            self.hits["swiglu"] += 1
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)

    def __call__(self, model, x, temb, indices, rotary, step):
        if torch.is_grad_enabled() or x.shape[0] != 1 or x.dtype != torch.bfloat16:
            raise ValueError("Image NPU fusions require inference mode and one BF16 packed document")
        length = indices.numel()
        pad = x.shape[1] * self.world - length
        use_sp8 = self.backend == "vc_v6" and self.world == 8 and length <= 262144
        if self.world > 1:
            if not use_sp8:
                set_pad(PAD_KEY, length, self.group)
            model._xgen_image_sp_state.update(sequence_length=length, pad=pad)
            indices = split_sequence(indices, self.group, dim=0, pad=pad)
            rotary = tuple(split_sequence(t, self.group, dim=0, pad=pad) for t in rotary)
        indices = indices.long().contiguous()
        local_vc = None
        if self.backend == "vc_v6" and self.world == 1 and length <= 32768:
            local_vc = LocalVCAttention(rotary, length, step)
        branch = prev_gate = None
        for block in model.transformer_blocks:
            shift, scale, gate, shift_ff, scale_ff, gate_ff = block.adaln_proj(temb)
            if branch is None:
                q, qs = ops.f2bc_fast_norm(x, block.norm1.weight, scale, shift, indices, eps=block.norm1.eps)
            else:
                x, q, qs = ops.f2bc_fast_res(
                    x, branch, prev_gate, block.norm1.weight, scale, shift, indices, eps=block.norm1.eps,
                )
            attn_out = self.attention(block.attn, q, qs, x.shape, rotary, step, pad, local_vc, use_sp8)
            x, q, qs = ops.f2bc_fast_res(
                x, attn_out, gate, block.norm2.weight, scale_ff, shift_ff, indices, eps=block.norm2.eps,
            )
            branch = self.feed_forward(block.ff, q, qs, x.shape)
            prev_gate = gate_ff
            self.hits["f2bc"] += 2
            self.hits["shared_qkv"] += 1
        return gate_residual(x, branch, prev_gate, indices)
