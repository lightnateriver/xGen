"""Offline MAGI-2 release contract, safetensors and full sampling-loop checks."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file
from x_diffusers.framework.magi2_482b import Magi2Config, ModelConfig, parallel
from x_diffusers.framework.magi2_482b.attention import attention_with_sinks
from x_diffusers.framework.magi2_482b.checkpoint import (
    INDEX_FILE,
    checkpoint_layout,
    describe_model,
    load_model,
    validate_assets,
    validate_shards,
)
from x_diffusers.framework.magi2_482b.data_proxy import References, Sequence
from x_diffusers.framework.magi2_482b.magi2 import Magi2Transformer
from x_diffusers.framework.magi2_482b.magi2_config import DataProxyConfig, MoEConfig
from x_diffusers.framework.magi2_482b.pipeline import (
    denoise,
    latent_lengths,
    sample_noise,
)

CPU = torch.device("cpu")


def tiny_config():
    return ModelConfig(
        num_layers=3,
        hidden_size=64,
        num_heads_q=4,
        num_heads_kv=2,
        head_dim=16,
        intermediate_size=96,
        text_in_channels=12,
        mm_layers=[0, 2],
        moe_config=MoEConfig(
            num_heads=2,
            num_experts=4,
            top_k=2,
            moe_layers=[1],
            expert_intermediate_size=32,
            shared_expert_intermediate_size=16,
            modality_specific_expert_intermediate_size=16,
            split_merge_intermediate_size=96,
        ),
    )


def tiny_weights():
    torch.manual_seed(117)
    model = Magi2Transformer(tiny_config())
    with torch.no_grad():
        for key, t in model.state_dict().items():
            if "norm.weight" not in key:
                t.normal_(0, 0.05)
    return model.state_dict()


def write_shards(root, weights):
    index = {}
    for i in range(2):
        shard = f"part-{i}.safetensors"
        part = dict(list(weights.items())[i::2])
        save_file(part, root / shard)
        index.update(dict.fromkeys(part, shard))
    (root / INDEX_FILE).write_text(json.dumps({"weight_map": index}), encoding="utf-8")


@pytest.mark.parametrize("ranks", [1, 8])
def test_release_headers(monkeypatch, ranks):
    config = Magi2Config()
    ec = config.evaluation_config
    assert (ec.num_inference_steps, ec.shift, ec.audio_shift, ec.vae_stride) == (16, 7, 3, (4, 16, 16))
    assert ec.data_proxy_config.audio_latent_fps == 43.066
    report = describe_model(config.arch_config, ranks)
    assert report["parameters"] == 482_259_313_024
    assert report["dit_bytes"] == 965_086_119_424
    assert report["tensors"] == 856
    monkeypatch.setattr(parallel, "world_size", lambda: ranks)
    with torch.device("meta"):
        model = Magi2Transformer(config.arch_config)
    # Hash of (name -> [shape, safetensors dtype]) from all 41 sand-ai/MAGI-2 release headers.
    manifest = json.dumps(checkpoint_layout(model), sort_keys=True, separators=(",", ":"))
    assert (
        hashlib.sha256(manifest.encode()).hexdigest()
        == "f23cc9c0b9237968c1e624cd63b09a3df230a9a921602a49d8f1fd96418696e7"
    )
    local = sum(t.nbytes for t in model.state_dict().values())
    assert round(local / 2**30, 3) == report["dit_resident_gib_per_rank"]


def test_incompatible_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("MAGI2_CKPT_ROOT", str(tmp_path))
    (tmp_path / "preview").mkdir()
    with pytest.raises(FileNotFoundError, match="base/"):
        validate_assets(Magi2Config().evaluation_config)
    with pytest.raises(ValueError, match="KV heads"):
        describe_model(ModelConfig(), 16)


def test_stream_load_and_shard_failures(tmp_path, monkeypatch):
    weights = tiny_weights()
    write_shards(tmp_path, weights)
    assert len(validate_shards(Magi2Transformer(tiny_config()), tmp_path)) == 2
    full = load_model(tiny_config(), tmp_path, CPU)
    for k, v in full.state_dict().items():
        assert torch.equal(v, weights[k])
    assert torch.isfinite(full.pre_adapter.rope.bands).all()
    monkeypatch.setattr(parallel, "world_size", lambda: 2)
    monkeypatch.setattr(parallel, "rank", lambda: 1)
    local = load_model(tiny_config(), tmp_path, CPU)
    for k, v in local.state_dict().items():
        if k.endswith(("W_down", "W_gate_up")):
            assert torch.equal(v, weights[k][4:])
        else:
            assert torch.equal(v, weights[k])
    key = "block.layers.1.mlp.moe_mlp.W_gate_up"
    weights[key] = weights[key][:-1]
    write_shards(tmp_path, weights)
    with pytest.raises(ValueError, match="W_gate_up"):
        load_model(tiny_config(), tmp_path, CPU)
    del weights[key]
    write_shards(tmp_path, weights)
    with pytest.raises(KeyError, match="missing"):
        load_model(tiny_config(), tmp_path, CPU)


def test_grouped_attention_sink_and_padding():
    torch.manual_seed(18)
    q = torch.randn(9, 8, 16).bfloat16()
    k, v = torch.randn(2, 9, 2, 16).bfloat16()
    sinks = torch.linspace(-4, 4, 8)
    actual = attention_with_sinks(q, k, v, sinks, 7)
    scores = torch.einsum("qhd,khd->qhk", q[:7].float(), k[:7].float().repeat_interleave(4, 1)) / 4
    probs = torch.cat([scores, sinks.expand(7, -1).unsqueeze(-1)], -1).softmax(-1)
    expected = torch.einsum("qhk,khd->qhd", probs[..., :-1], v[:7].float().repeat_interleave(4, 1))
    torch.testing.assert_close(actual[:7].float(), expected, atol=0.008, rtol=0.008)
    assert not actual[7:].count_nonzero()


def run_latents(model, mode, *, api=None, steps=16):
    generator = torch.Generator().manual_seed(400)

    def noise_input(*shape):
        return torch.randn(*shape, generator=generator)

    grid = (2, 2, 2)
    frame = noise_input(48, 1, 2, 2) if mode == "i2v" else None
    refs = (api.References if api else References)()
    if mode == "r2v":
        refs.images = [noise_input(48, 1, 2, 2)]
        refs.videos = [noise_input(48, 2, 2, 2)]
        refs.audios = [noise_input(3, 64), noise_input(2, 64)]
        refs.audio_parents = [-1, 0]
    seq = (api.Sequence if api else Sequence)(
        DataProxyConfig(),
        grid=grid,
        fps=25,
        stride=4,
        audio_len=3,
        text=noise_input(4, 12),
        refs=refs,
        device=CPU,
    )
    if mode == "r2v":
        assert seq.valid == 32
        assert seq.coords[18, 0] == seq.coords[24, 0]  # paired track and video share a slot
    noise = api.sample_noise if api else sample_noise
    video = noise((1, 48, *grid), seed=42, stream="base_video", device=CPU)[0]
    audio = noise((1, 3, 64), seed=42, stream="base_audio", device=CPU)[0]
    result = (api.denoise if api else denoise)(
        model,
        seq,
        video=video,
        audio=audio,
        first_frame=frame,
        steps=steps,
        video_shift=7,
        audio_shift=3,
    )
    assert all(t.isfinite().all() for t in result)
    assert not torch.equal(result[0], video) and not torch.equal(result[1], audio)
    if frame is not None:
        assert torch.equal(result[0][:, :1], frame)
    return result


@pytest.mark.parametrize("mode", ["t2v", "i2v", "r2v"])
def test_full_sampling(mode, tmp_path):
    write_shards(tmp_path, tiny_weights())
    model = load_model(tiny_config(), tmp_path, CPU)
    calls = []
    model.register_forward_hook(lambda *args: calls.append(1))
    run_latents(model, mode)
    assert len(calls) == 16


def test_geometry():
    assert latent_lengths(10, 25, 4) == (63, 431)
    assert latent_lengths(10, 12.5, 4) == (32, 431)
    assert latent_lengths(15, 12.5, 4) == (48, 652)
    with pytest.raises(ValueError):
        latent_lengths(float("nan"), 25, 4)
