"""Shared NPU decoder fast path for H3 Video and Image."""
import logging

import torch

logger = logging.getLogger(__name__)


class _H3FastVaeAttnProcessor:
    """Fused Ascend C QK-Norm+RoPE+BNSD + npu_prompt_flash_attention for H3 Video and Image ViT VAEs."""

    def __init__(self, fallback, throttle_state=None):
        self._fallback = fallback
        self.calls = 0
        self._throttle = throttle_state

    def __call__(self, attn, hidden_states, rotary_emb=None):
        import torch_npu
        from x_base.device import is_ascend_950

        if not is_ascend_950():
            try:
                from x_base.operator.npu_fusion import quanta2a_ops
            except Exception:
                quanta2a_ops = None
        else:
            quanta2a_ops = None

        if (quanta2a_ops is not None
                and rotary_emb is not None and len(rotary_emb) == 2
                and hidden_states.device.type == "npu"
                and attn.dim_head == 64 and (attn.heads % 4) == 0
                and getattr(attn.norm_q, "weight", None) is None
                and getattr(attn.norm_k, "weight", None) is None):
            query = attn.to_q(hidden_states).unflatten(2, (attn.heads, 64))
            key = attn.to_k(hidden_states).unflatten(2, (attn.heads, 64))
            value = attn.to_v(hidden_states).unflatten(2, (attn.heads, 64))
            if query.dtype == torch.float16 and key.dtype == torch.float16 and value.dtype == torch.float16:
                B, S, H, _ = query.shape
                cos, sin = rotary_emb
                cos_2d = None
                if cos.ndim == 4 and cos.shape[0] in (1, B) and cos.shape[1] == S and cos.shape[2] == 1 and cos.shape[3] in (32, 48):
                    cos_2d = cos[0, :, 0, :].contiguous().float()
                    sin_2d = sin[0, :, 0, :].contiguous().float()
                elif cos.ndim == 2 and cos.shape[0] == S and cos.shape[1] in (32, 48):
                    cos_2d = cos.contiguous().float()
                    sin_2d = sin.contiguous().float()
                if cos_2d is not None:
                    eps = float(attn.norm_q.eps if attn.norm_q.eps is not None else 1e-5)
                    q_b, k_b, v_b = quanta2a_ops.vae_qknorm_rope_bnsd(
                        query.contiguous(), key.contiguous(), value.contiguous(),
                        cos_2d, sin_2d, eps=eps,
                    )
                    out_b = torch_npu.npu_prompt_flash_attention(
                        q_b, k_b, v_b, num_heads=H, input_layout="BNSD", scale_value=0.125,
                    )
                    self.calls += 1
                    hidden_states = out_b.transpose(1, 2).reshape(B, S, H * 64)
                    result = attn.to_out[0](hidden_states)
                    if self._throttle is not None:
                        # Bound TASK_QUEUE_ENABLE=2 host queue depth so OpCommand tensor captures
                        # stay ~0.5 GB instead of accumulating 27 GB across 36-layer chunks.
                        self._throttle["cnt"] += 1
                        if (self._throttle["cnt"] % 12) == 0:
                            ev = torch.npu.Event()
                            ev.record()
                            prev = self._throttle["prev"]
                            if prev is not None:
                                prev.synchronize()
                            self._throttle["prev"] = ev
                    return result
        return self._fallback(attn, hidden_states, rotary_emb)


def _fast_npu_swiglu_forward(self, hidden_states):
    import torch_npu
    return torch_npu.npu_swiglu(self.proj(hidden_states), dim=-1)


def _install_vae_vit_opt(decoder, device):
    import types
    from diffusers.models.activations import SwiGLU

    attn_cnt = 0
    swiglu_cnt = 0
    throttle_state = {"cnt": 0, "prev": None}
    for m in decoder.modules():
        if (hasattr(m, "set_processor") and hasattr(m, "norm_q") and hasattr(m, "norm_k")
                and getattr(m, "dim_head", None) == 64 and (getattr(m, "heads", 0) % 4) == 0):
            if not isinstance(m.get_processor(), _H3FastVaeAttnProcessor):
                m.set_processor(_H3FastVaeAttnProcessor(m.get_processor(), throttle_state))
                attn_cnt += 1
        elif (isinstance(m, SwiGLU) and isinstance(m.activation, torch.nn.SiLU)
                and isinstance(m.proj, torch.nn.Linear)
                and m.proj.weight.shape[0] % 2 == 0
                and not getattr(m, "_h3_npu_swiglu_swapped", False)):
            # diffusers SwiGLU computes x1 * silu(x2); torch_npu.npu_swiglu computes silu(x1) * x2.
            # Swap the two output halves of proj.weight/bias once before FRACTAL_NZ casting.
            half = m.proj.weight.shape[0] // 2
            with torch.no_grad():
                w = m.proj.weight.data
                m.proj.weight.data = torch.cat((w[half:], w[:half]), dim=0).contiguous()
                if m.proj.bias is not None:
                    b = m.proj.bias.data
                    m.proj.bias.data = torch.cat((b[half:], b[:half]), dim=0).contiguous()
            m.forward = types.MethodType(_fast_npu_swiglu_forward, m)
            m._h3_npu_swiglu_swapped = True
            swiglu_cnt += 1
    logger.info(
        "H3_VAE_VIT_OPT=1: installed fused QK-Norm/RoPE/PFA on %d attentions and npu_swiglu on %d SwiGLUs (%s)",
        attn_cnt, swiglu_cnt, device,
    )
