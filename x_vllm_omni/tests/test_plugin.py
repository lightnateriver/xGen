"""Plugin discovery and deployment contracts, with no accelerator runtime installed."""
import os
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from x_vllm_omni import plugin


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for key in ("XGEN_OMNI_ENABLE", "XGEN_OMNI_PROFILE", "XGEN_OMNI_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/other-vendor")
    monkeypatch.setattr(plugin, "_registered", False)
    registry = ModuleType("vllm_omni.diffusion.registry")
    registry.register_diffusion_model = Mock()
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    return registry.register_diffusion_model


def test_disabled_has_no_side_effects(environment, monkeypatch):
    monkeypatch.setenv("XGEN_OMNI_PROFILE", "performance")
    plugin.register()
    environment.assert_not_called()
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/other-vendor"


def test_compatible_without_accelerator_bundle(environment, monkeypatch):
    monkeypatch.setenv("XGEN_OMNI_ENABLE", "1")
    monkeypatch.setenv("XGEN_OMNI_PROFILE", "compatible")
    plugin.register()
    plugin.register()
    assert [call.args for call in environment.call_args_list] == [
        (arch, "x_vllm_omni.pipeline", "CompatiblePipeline") for arch in plugin.ARCHITECTURES
    ]
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/other-vendor"


def test_performance_default_and_vendor_precedence(tmp_path, environment, monkeypatch):
    monkeypatch.setenv("XGEN_OMNI_ENABLE", "1")
    monkeypatch.setenv("XGEN_OMNI_BUNDLE", str(tmp_path))
    with pytest.raises(RuntimeError, match="Missing xGen"):
        plugin.register()
    environment.assert_not_called()
    header = tmp_path / "opp/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/vc_laser_int8pv_vec.h"
    header.parent.mkdir(parents=True)
    header.touch()
    for name in plugin.LIBRARIES:
        (tmp_path / name).touch()
    plugin.register()
    plugin.register()
    assert environment.call_count == 2
    assert all(call.args[2] == "PerformancePipeline" for call in environment.call_args_list)
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"].split(os.pathsep) == [str(tmp_path / "opp"), "/other-vendor"]


@pytest.mark.parametrize("key,value", [("XGEN_OMNI_ENABLE", "yes"), ("XGEN_OMNI_PROFILE", "fast")])
def test_reject_ambiguous_options(key, value, environment, monkeypatch):
    monkeypatch.setenv("XGEN_OMNI_ENABLE", "1")
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=key):
        plugin.register()
    environment.assert_not_called()
