"""CPU regressions for the dual H3 video cache, including warm request switches."""
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from x_base.adaln_cache import cache as schedule, h3_final


def write_table(path, *, dual=True, broken=False):
    data = {}
    for n, times in (("step0", [0.]), ("step1", [.25, .5]), ("const", [.999, 1.])):
        data[f"{n}_timesteps"] = torch.tensor(times)
        data[f"{n}_block0"] = torch.ones((len(times), 18), dtype=torch.bfloat16)
        data[f"{n}_final"] = torch.zeros((len(times), 4), dtype=torch.bfloat16)
    if dual:
        data["final_w8a8_timesteps"] = torch.tensor([0., .25, .55 if broken else .5, .999, 1.])
        data["final_w8a8_rows"] = torch.arange(20, dtype=torch.bfloat16).view(5, 4)
    save_file(data, str(path), metadata={"num_steps": "3", "num_blocks": "1"})


@pytest.mark.parametrize("condition,extra", [("none", []), ("video", [3]), ("audio", [4]), ("both", [3, 4])])
def test_dual_table_round_trip(tmp_path, monkeypatch, condition, extra):
    path = tmp_path / "table.safetensors"
    write_table(path)
    monkeypatch.setattr(schedule, "device_type", lambda: "cpu")
    cache = schedule.AdalnScheduleCache(SimpleNamespace(transformer_blocks=[None]), str(path), condition)
    # Exercise the NPU selector with CPU tensor storage, without importing CANN.
    cache._device = "npu"
    load_rows = h3_final.load_final_rows
    calls = []

    def cpu_rows(filename, source, steps, device):
        calls.append(device)
        return load_rows(filename, source, steps, "cpu")

    monkeypatch.setattr(h3_final, "load_final_rows", cpu_rows)
    for step in ([0], [1, 2]):
        ids = step + extra
        cache.maybe_install(torch.tensor([0., .25, .5, .999, 1.])[ids])
        original, block = cache.lookup_final(), cache.lookup_block(0)
        for _ in range(2):
            cache.select_final("int8", source=None)
            actual = torch.cat(cache.lookup_final(), -1)
            assert torch.equal(actual, torch.arange(20, dtype=torch.bfloat16).view(5, 4)[ids])
            assert cache.lookup_block(0) is block
            cache.select_final("bf16")
            assert cache.lookup_final() is original
    assert calls == ["npu"]


def test_legacy_needs_weights_only_for_int8(tmp_path, monkeypatch):
    path = tmp_path / "legacy.safetensors"
    write_table(path, dual=False)
    monkeypatch.setattr(schedule, "device_type", lambda: "cpu")
    cache = schedule.AdalnScheduleCache(SimpleNamespace(transformer_blocks=[None]), str(path))
    cache.select_final("bf16")
    with pytest.raises(FileNotFoundError, match="h3_final_adaln bf16"):
        h3_final._load_weights(tmp_path, "cpu")
    with pytest.raises(ValueError):
        cache.select_final("int8")


def test_missing_timestep_is_an_error(tmp_path):
    path = tmp_path / "wrong.safetensors"
    write_table(path, broken=True)
    with pytest.raises(ValueError, match="does not cover"):
        h3_final.load_final_rows(str(path), None, [torch.tensor([.25, .5])], "cpu")
