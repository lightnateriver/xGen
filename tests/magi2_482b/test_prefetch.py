import hashlib

import pytest
import torch
from safetensors.torch import save_file

from test_release import CPU, run_latents, tiny_config, write_shards
from x_diffusers.framework.magi2_482b.checkpoint import describe_model, load_model
from x_diffusers.framework.magi2_482b.magi2 import Magi2Transformer
from x_diffusers.framework.magi2_482b.magi2_config import ModelConfig
from x_diffusers.framework.magi2_482b.pipeline import read_prompt_features
from x_diffusers.framework.magi2_482b.prefetch import prefetch_layout


def test_release_prefetch_budget(monkeypatch):
    from x_diffusers.framework.magi2_482b import parallel

    config = ModelConfig()
    plan = describe_model(config, 8, block_prefetch=True)["block_prefetch_per_rank"]
    assert plan["dense_layers"] == [0, 1, 38, 39]
    assert plan["moe_layers"] == list(range(2, 38))
    assert plan["weight_bytes"] == 18_499_060_352
    assert plan["host_staging_bytes"] == 2 * 3_965_830_592
    assert plan["bytes_per_step"] == 36 * plan["slot_bytes"]
    monkeypatch.setattr(parallel, "world_size", lambda: 8)
    with torch.device("meta"):
        assert prefetch_layout(Magi2Transformer(config)) == plan


def fixture_model(root):
    torch.manual_seed(261)
    cfg = tiny_config()
    cfg.num_layers = 8
    cfg.mm_layers = [0, 1, 6, 7]
    cfg.moe_config.moe_layers = [2, 3, 4, 5]
    weights = Magi2Transformer(cfg).state_dict()
    for k, t in weights.items():
        if "norm.weight" not in k:
            t.normal_(0, 0.05)
    write_shards(root, weights)
    return cfg, weights


def test_reuse_and_drain(tmp_path):
    cfg, weights = fixture_model(tmp_path)
    plain = load_model(cfg, tmp_path, CPU)
    model = load_model(cfg, tmp_path, CPU, block_prefetch=True)
    stream = model.prefetch
    try:
        for mode in ("t2v", "r2v"):
            actual = run_latents(model, mode, steps=3)
            expected = run_latents(plain, mode, steps=3)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert stream.loads == 24 and len(stream.buffers) == len(stream.host) == 2
        assert stream.loaded_bytes == sum(t.nbytes for t in model.block.layers[2].state_dict().values()) * 24
        for name, t in model.state_dict().items():
            assert torch.equal(weights[name], t)
        def fail(*_):
            raise RuntimeError("injected failure")
        hook = model.block.layers[3].register_forward_pre_hook(fail)
        with pytest.raises(RuntimeError, match="injected failure"):
            run_latents(model, "t2v", steps=1)
        hook.remove()
        assert not stream.futures
        stream.release()
        run_latents(model, "t2v", steps=1)
    finally:
        model.close()
    assert stream.buffers is None and not stream.host
    run_latents(model, "t2v", steps=1)


def test_grouped_math(tmp_path):
    cfg, _ = fixture_model(tmp_path)
    layer = load_model(cfg, tmp_path, CPU).block.layers[2].mlp.moe_mlp
    def grouped(*, x, weight, group_list, **kwargs):
        bounds = [0, *group_list.tolist()]
        assert bounds[-1] == len(x[0])
        return [torch.cat([x[0][l:r] @ w for l, r, w in zip(bounds, bounds[1:], weight[0])])]
    x = torch.randn(37, layer.local_heads, layer.d_head).bfloat16()
    ref = layer._experts(x, *layer._route(x))
    torch.testing.assert_close(layer._grouped_experts(x, grouped, 7), ref, rtol=0.01, atol=1e-3)


def test_feature_binding(tmp_path):
    path = tmp_path / "feature.safetensors"
    x = torch.ones(4, 5120, dtype=torch.bfloat16)
    save_file({"text": x}, str(path), metadata={
        "prompt_sha256": hashlib.sha256(b"splash").hexdigest(), "model": "Qwen3.5-27B"})
    assert torch.equal(x, read_prompt_features(path, "splash", []))
    with pytest.raises(ValueError):
        read_prompt_features(path, "other", [])
    with pytest.raises(ValueError):
        read_prompt_features(path, "splash", [{"image_path": "image"}])
