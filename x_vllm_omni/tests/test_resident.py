"""Host-side tests. Loader and processor tests run with the target Omni tag."""
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace as NS
import sys

import pytest
import torch


@pytest.fixture(scope="module")
def resident():
    pytest.importorskip("vllm_omni")
    from x_vllm_omni import resident
    return resident


def test_internal_format_restores_state_on_error(resident, monkeypatch):
    fake = NS(config=NS(allow_internal_format=False))
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    with pytest.raises(ValueError):
        with resident.internal_format():
            assert fake.config.allow_internal_format
            raise ValueError
    assert not fake.config.allow_internal_format


def test_write_only_npu_config(resident, monkeypatch):
    fake = NS(config=NS())
    monkeypatch.setattr(torch, "npu", fake, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(_C=NS(_npu_getOption=lambda key: b"enable")))
    with resident.internal_format():
        assert fake.config.allow_internal_format
    assert fake.config.allow_internal_format


def test_prefill_uses_schedule_and_replaces_previous_request(resident):
    seen = []

    def unique_step_timesteps(**kwargs):
        seen.append(kwargs)
        ts = torch.tensor([kwargs["t_video"], kwargs["t_audio"]])
        ts._h3_host_key = repr(ts.tolist())
        return ts, None

    state = NS(hits=Counter(), steps={"previous": 1})
    model = NS(blocks=(), adaln_cache=NS(_bytes=0), prefill_adaln_projections=tuple)
    inputs = dict(branch=NS(unique_step_timesteps=unique_step_timesteps),
                  sigmas_video=[1.0, 0.75, 0.25, 0.0], sigmas_audio=[1.0, 0.5, 0.25, 0.0])
    resident.prefill(model, inputs, state)
    assert len(state.steps) == state.hits["adaln_steps"] == 3
    assert "[0.25, 0.5]" in state.steps and "previous" not in state.steps
    assert seen[1]["imgvid_cond_timestep"] == max(0.25, resident.MINIMAX_H3_IMGVID_COND_TIMESTEP)
    inputs.update(sigmas_video=[1.0, 0.0], sigmas_audio=[1.0, 0.0])
    resident.prefill(model, inputs, state)
    assert list(state.steps) == ["[0.0, 0.0]"]


def test_pack_preserves_qkv_and_channel_scales(resident, monkeypatch):
    # Meta tensors cover the full 56-head contract without allocating 270 MB.
    def layer(width):
        return NS(weight=torch.empty((5376, width), dtype=torch.int8, device="meta"),
                  weight_scale=torch.arange(width, device="meta"), bias=None)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_format_cast=lambda t, fmt: t))
    block = NS(attn=NS(qkv_proj=layer(21504)), mlp=NS(fc1=layer(28672)))
    state = NS(hits=Counter())
    resident.pack_block(block, torch.device("meta"), state)
    qkv, (gate, scale) = block._nz
    assert len(qkv) == 3 and [s.storage_offset() for _, s in qkv] == [0, 7168, 14336]
    assert all(w.shape == (5376, 7168) and w.t().is_contiguous() for w, _ in qkv)
    assert gate.shape == (5376, 28672) and scale.numel() == 28672
    resident.pack_block(block, torch.device("meta"), state)
    assert state.hits["dit_nz_reuse"] == state.hits["dit_nz_pack"] == 4
    block.mlp.fc1.weight.zero_()
    resident.pack_block(block, torch.device("meta"), state)
    assert state.hits["dit_nz_pack"] == 8


def test_native_fallback_restores_weights(resident, monkeypatch):
    order = []
    stager = NS(load=lambda: order.append("load"), offload=lambda: order.append("offload"))
    monkeypatch.setattr(resident, "PinnedModuleStager", lambda *args: stager)
    block = NS(attn=NS(qkv_proj=object()), mlp=NS(fc1=object()), _nz=object())
    with pytest.raises(ValueError):
        with resident.native_weights(block, "npu"):
            assert order == ["load"]
            raise ValueError
    assert order == ["load", "offload"]


def test_pack_direct_950_once_packs_and_is_idempotent(resident, monkeypatch):
    quant = type("NPUInt8OnlineLinearMethod", (), {})()

    def make_linear(width):
        m = torch.nn.Module()
        m.quant_method = quant
        m.weight = torch.nn.Parameter(torch.empty((5376, width), dtype=torch.int8, device="meta"), requires_grad=False)
        m.weight_scale = torch.nn.Parameter(torch.arange(width, dtype=torch.float32, device="meta"), requires_grad=False)
        m.bias = None
        return m

    fake_npu = NS(config=NS(allow_internal_format=False), empty_cache=lambda: None)
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_format_cast=lambda t, fmt: t))

    block = NS(attn=NS(qkv_proj=make_linear(21504)), mlp=NS(fc1=make_linear(28672)))
    model = NS(blocks=[block])
    state = NS(hits=Counter(), profiling=False, seconds=Counter())
    assert resident.pack_direct_950_once(model, torch.device("meta"), state) == 1
    assert model._xgen_950_nz_packed is True
    assert state.hits["dit_nz_pack"] == 4
    qkv_nz, fc1_nz = block._nz
    assert len(qkv_nz) == 3 and fc1_nz[0].shape == (5376, 28672)
    # Idempotent on subsequent requests
    assert resident.pack_direct_950_once(model, torch.device("meta"), state) == 0
    assert state.hits["dit_nz_pack"] == 4


@pytest.mark.parametrize("variant", ["normal", "opt_out", "stream", "allgather", "lora", "explicit", "small"])
def test_resident_scope(resident, monkeypatch, variant):
    @dataclass(frozen=True)
    class Plan:
        independently_managed_submodules: frozenset = frozenset()
        retain_resident_storage: bool = False

    cache = NS(max_bytes=256 << 20, sidecar=None, online_checkpoint=False, offload_weights=False)
    policy = NS(strategy=resident.OffloadStrategy.DISTRIBUTED_LAYER_WISE, offloads=lambda _: True,
                uses_allgather=lambda: variant == "allgather", public={} if variant == "explicit" else None,
                resident_layers=42 if variant == "stream" else 50)
    quant = type("NPUInt8OnlineLinearMethod", (), {})()
    linear = NS(weight=torch.empty((96768, 2688), dtype=torch.bfloat16, device="meta"))
    block = NS(adaln_proj=NS(linear=linear), get_submodule=lambda _: NS(quant_method=quant))
    pipeline = NS(device="npu", _offload_plan=Plan(), transformer=NS(blocks=[block]*50, adaln_cache=cache),
                  od_config=NS(parallel_config=NS(), lora_path="example" if variant == "lora" else None))
    monkeypatch.setattr(resident, "resolve_offload", lambda _: policy)
    monkeypatch.setattr(torch, "npu", NS(mem_get_info=lambda _: (0, (32 if variant=="small" else 64)<<30)),
                        raising=False)
    monkeypatch.setenv("XGEN_OMNI_RESIDENT", "0" if variant == "opt_out" else "1")
    assert resident.enable_residency(pipeline) == (variant == "normal")
    if variant == "normal":
        assert pipeline._offload_plan.retain_resident_storage
        assert len(pipeline._offload_plan.independently_managed_submodules) == 150
        assert cache.max_bytes == 1024**3
    else:
        assert pipeline._offload_plan == Plan() and cache.max_bytes == 256 << 20
