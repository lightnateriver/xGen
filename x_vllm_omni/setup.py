"""Build a standalone plugin wheel from the same kernel sources as xGen."""
import os
from pathlib import Path
import shutil

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "x_base/x_base/operator/npu_fusion"
NPU_950 = ROOT.parent / "x_base/x_base/operator/npu_950"
BUNDLE = os.getenv("XGEN_OMNI_BUILD_BUNDLE")
BUNDLE_950 = os.getenv("XGEN_OMNI_950_BUILD_BUNDLE")


class PluginBuild(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "x_vllm_omni"
        kernels = target / "kernels"
        kernels.mkdir(exist_ok=True)
        for module in ("__init__", "capabilities", "loader", "quanta2a_ops", "sp8", "tiles"):
            shutil.copyfile(FUSION / f"{module}.py", kernels / f"{module}.py")
        if NPU_950.is_dir():
            kernels_950 = target / "kernels_950"
            kernels_950.mkdir(exist_ok=True)
            for module in (
                "__init__",
                "bsa_fast_950",
                "h3_ascendc_attention_950",
                "indexed_modulation_950",
                "indexed_modulation_950_v2",
                "rope_950",
            ):
                src = NPU_950 / f"{module}.py"
                if src.is_file():
                    shutil.copyfile(src, kernels_950 / f"{module}.py")
        if BUNDLE:
            bundle = Path(BUNDLE)
            for name in ("libh3_quanta2a_ops.so", "libvc_laser_gain_head_cache.so",
                         "libvc_laser_quant_pv_runtime_cores_bridge.so", "opp"):
                if not (bundle / name).exists():
                    raise FileNotFoundError(bundle / name)
            shutil.copytree(bundle, target / "npu", dirs_exist_ok=True)
        if BUNDLE_950:
            bundle_950 = Path(BUNDLE_950)
            if not bundle_950.is_dir():
                raise FileNotFoundError(bundle_950)
            dst_950 = target / "npu_950"
            dst_950.mkdir(exist_ok=True)
            for so_file in bundle_950.glob("h3_fa_*.so"):
                shutil.copyfile(so_file, dst_950 / so_file.name)


class PluginDistribution(Distribution):
    def has_ext_modules(self):
        return bool(BUNDLE or BUNDLE_950)


setup(cmdclass={"build_py": PluginBuild}, distclass=PluginDistribution)
