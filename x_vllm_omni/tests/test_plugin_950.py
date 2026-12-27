"""Discovery and dispatch contract tests for Ascend 950 DT x_vllm_omni profiles."""
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from x_vllm_omni import plugin


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for key in ("XGEN_OMNI_ENABLE", "XGEN_OMNI_PROFILE", "XGEN_OMNI_BUNDLE", "XGEN_OMNI_950_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/other-vendor")
    monkeypatch.setattr(plugin, "_registered", False)
    registry = ModuleType("vllm_omni.diffusion.registry")
    registry.register_diffusion_model = Mock()
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    return registry.register_diffusion_model


@pytest.mark.parametrize(
    "profile,expected_pipeline",
    [
        ("950_s0_base", "Ascend950BasePipeline"),
        ("950_bf16", "Ascend950BasePipeline"),
        ("950_step1", "Ascend950Step1Pipeline"),
        ("950_step1_adaln_int8", "Ascend950Step1Pipeline"),
        ("950_step5a3", "Ascend950Step5a3Pipeline"),
        ("950_step5a3_adaln_int8", "Ascend950Step5a3Pipeline"),
    ],
)
def test_950dt_profiles_register_without_910b3_vendor_bundle(profile, expected_pipeline, environment, monkeypatch):
    monkeypatch.setenv("XGEN_OMNI_ENABLE", "1")
    monkeypatch.setenv("XGEN_OMNI_PROFILE", profile)
    plugin.register()
    plugin.register()  # idempotent
    assert [call.args for call in environment.call_args_list] == [
        (arch, "x_vllm_omni.pipeline", expected_pipeline) for arch in plugin.ARCHITECTURES
    ]
    # Must NOT touch ASCEND_CUSTOM_OPP_PATH (910B3 VcLaser vendor OPP is never needed on 950DT)
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/other-vendor"


def test_950dt_prefix_len_extraction():
    # Lightweight check without importing torch_npu or vllm_omni runtime
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "x_vllm_omni" / "dit_950.py"
    ns = {}
    code = src.read_text(encoding="utf-8")
    # Extract pure-Python helper _extract_prefix_len
    start = code.index("def _extract_prefix_len(")
    end = code.index("\n\ndef _rms_norm_adaln_950_bf16(")
    exec(code[start:end], {"Any": object}, ns)
    fn = ns["_extract_prefix_len"]
    assert fn(None, (256, 1024, 300), 10000) == 1580
    layout = SimpleNamespace(video_spans=[SimpleNamespace(start=2048)])
    assert fn(layout, None, 10000) == 2048
    layout_tuple = SimpleNamespace(video_spans=[(1536, 9000)])
    assert fn(layout_tuple, (), 10000) == 1536
    assert fn(None, None, 10000) == 0
