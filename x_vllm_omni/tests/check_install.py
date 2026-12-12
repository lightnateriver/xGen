"""Run in a fresh process in the target vLLM-Omni environment after installation."""

import os
from importlib.metadata import entry_points

from vllm_omni.diffusion.registry import _DIFFUSION_MODELS
from vllm_omni.plugins import load_omni_general_plugins


def main():
    points = entry_points(group="vllm_omni.general_plugins", name="xgen")
    assert len(points) == 1, "xGen plugin entry point must be installed once"
    enabled = os.environ.get("XGEN_OMNI_ENABLE", "0") == "1"
    profile = os.environ.get("XGEN_OMNI_PROFILE", "performance")
    target = "MiniMaxH3Pipeline"
    if enabled:
        target = {"performance": "PerformancePipeline", "compatible": "CompatiblePipeline"}[profile]
    load_omni_general_plugins()
    for arch in ("MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"):
        print(arch, _DIFFUSION_MODELS[arch])
        assert _DIFFUSION_MODELS[arch][2] == target
    assert _DIFFUSION_MODELS["MiniMaxH3DecoderPipeline"][2] == "MiniMaxH3DecoderPipeline"
    if enabled:
        from x_vllm_omni import pipeline

        assert getattr(pipeline, target).profile == profile
        if profile == "performance":
            import torch
            from x_vllm_omni.dit import load_kernels

            assert load_kernels()
            print(torch.ops.h3_quanta2a_ops.swiglu_gate_first)
    print("xGen check passed", target)


if __name__ == "__main__":
    main()
