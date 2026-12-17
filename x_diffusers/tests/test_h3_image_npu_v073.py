"""H3-Image v0.7.3 option, padding and precision contract tests (no accelerator)."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from x_base.operator.npu_fusion.local_vc import LocalVCAttention
from x_diffusers.adaptor.validation import validate_h3_image_options
from x_diffusers.adaptor.load_pipe import configure_h3_image_attention


def options(world=1, **changes):
    values = dict(atten="vc_v6", image_npu_fusions=True, image_int8=True, image_resident=True,
                  image_vae_vit_opt=True, image_vae_decode_batch_size=16, image_ff_chunk=8192,
                  sp=world, text_encoder_tp=world, num_inference_steps=6, width=4096,
                  height=4096, min_generation_area=4096**2, image_path_list=[],
                  image_local_input=world > 1)
    return SimpleNamespace(**{**values, **changes})


@pytest.mark.parametrize("world", [1, 8])
def test_valid_options(world):
    validate_h3_image_options(options(world), world)


@pytest.mark.parametrize("params", [
    dict(image_int8=False), dict(image_resident=False), dict(image_npu_fusions=False),
    dict(image_swiglu="native"), dict(image_fused_rope=True), dict(atten="laser"),
    dict(num_inference_steps=20), dict(image_ff_chunk=-1), dict(image_fused_qkv=True),
])
def test_reject_incompatible_options(params):
    with pytest.raises(ValueError):
        validate_h3_image_options(options(**params), 1)


def test_unsupported_sp_and_device():
    with pytest.raises(ValueError):
        validate_h3_image_options(options(4), 4)
    with pytest.raises(ValueError):
        validate_h3_image_options(options(8, image_local_input=False), 8)
    with pytest.raises(ValueError):
        configure_h3_image_attention(options(), "cuda")


@pytest.mark.parametrize("size", [1113, 4185, 16473, 4096, 4000, 32768])
def test_pdd_policy_and_mask(size):
    rotary = (torch.zeros(size, 1), torch.ones(size, 1))
    for step, bits in enumerate([16, 8, 8, 7, 7, 7]):
        vc = LocalVCAttention(rotary, size, step)
        assert vc.pv == bits
        align = 256 if bits == 16 else 1024
        assert vc.padded % align == 0 and 0 <= vc.padded - size < align
        assert vc.rotary[0].shape[0] == vc.padded
        if bits == 16:
            assert vc.magic is None
        else:
            assert vc.kv_pad % 4096 == 0 and size <= vc.padded <= vc.kv_pad
            magic, tail = vc.magic.view(torch.int32).tolist()
            assert magic == (0x49505720 if bits == 7 else 0x49505620)
            pad = vc.kv_pad - size
            assert tail == (0x574C0000 | pad if pad >= 256 else 0)


def test_v6_keeps_refiner_dense_and_requires_provider(monkeypatch):
    import x_base
    from x_base.operator import vc_attention

    manager = Mock()
    monkeypatch.setattr(x_base, "attention_manager", manager)
    monkeypatch.setattr(vc_attention, "is_vc_int8pv_ready", lambda: True)
    configure_h3_image_attention(options(), "npu")
    assert [c.args[0] for c in manager.configure_npu_attention.call_args_list] == ["vc", "none"]
    monkeypatch.setattr(vc_attention, "is_vc_int8pv_ready", lambda: False)
    with pytest.raises(RuntimeError, match="INT8-PV"):
        configure_h3_image_attention(options(), "npu")
    manager._vc_backend._attention = None
    with pytest.raises(RuntimeError, match="ExpCast"):
        configure_h3_image_attention(options(), "npu")
