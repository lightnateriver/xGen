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
    from x_vllm_omni.plugin import PROFILES_950

    target = "MiniMaxH3Pipeline"
    if enabled:
        mapping = {"performance": "PerformancePipeline", "compatible": "CompatiblePipeline", **PROFILES_950}
        target = mapping[profile]
    load_omni_general_plugins()
    for arch in ("MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"):
        print(arch, _DIFFUSION_MODELS[arch])
        assert _DIFFUSION_MODELS[arch][2] == target
    assert _DIFFUSION_MODELS["MiniMaxH3DecoderPipeline"][2] == "MiniMaxH3DecoderPipeline"
    if enabled:
        from x_vllm_omni import pipeline

        cls = getattr(pipeline, target)
        if profile not in PROFILES_950:
            assert cls.profile == profile
        if profile == "performance":
            import torch
            from x_vllm_omni.dit import load_kernels

            assert load_kernels()
            print(torch.ops.h3_quanta2a_ops.swiglu_gate_first)
        elif profile in PROFILES_950:
            from x_vllm_omni.dit_950 import load_950_ext

            required = {
                "Ascend950BasePipeline": [("h3_fa_bf16_ext", "m1_bf16")],
                "Ascend950Step1Pipeline": [("h3_fa_m43_ext", "m43_fused_hif8")],
                "Ascend950Step5a3Pipeline": [
                    ("h3_fa_m43_ext", "m43_fused_hif8"),
                    ("h3_fa_m43_bsa_ext", "m43_bsa_hif8"),
                ],
            }[target]
            for mod_name, subdir in required:
                ext = load_950_ext(mod_name, subdir)
                assert ext is not None, f"Missing Ascend 950 DT extension {mod_name} ({subdir})"
                print(f"[OK] {mod_name} loaded: {ext.__file__}")
    print("xGen check passed", target)


if __name__ == "__main__":
    main()
