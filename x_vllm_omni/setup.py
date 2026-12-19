"""Share the xGen Python adapters. Supply xgen-ops separately for performance mode."""
import os
from pathlib import Path
import shutil

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py


ROOT = Path(__file__).resolve().parent
FUSION = ROOT.parent / "x_base/x_base/operator/npu_fusion"
BUNDLE = os.getenv("XGEN_OMNI_BUILD_BUNDLE")


class PluginBuild(build_py):
    def run(self):
        super().run()
        target = Path(self.build_lib) / "x_vllm_omni"
        kernels = target / "kernels"
        kernels.mkdir(exist_ok=True)
        for module in ("__init__", "capabilities", "loader", "quanta2a_ops", "sp8", "tiles"):
            shutil.copyfile(FUSION / f"{module}.py", kernels / f"{module}.py")
        if BUNDLE:
            bundle = Path(BUNDLE)
            for name in ("libvc_laser_gain_head_cache.so",
                         "libvc_laser_quant_pv_runtime_cores_bridge.so", "opp"):
                if not (bundle / name).exists():
                    raise FileNotFoundError(bundle / name)
                source = bundle / name
                dest = target / "npu" / name
                dest.parent.mkdir(exist_ok=True)
                if source.is_dir():
                    shutil.copytree(source, dest, dirs_exist_ok=True)
                else:
                    shutil.copyfile(source, dest)


class PluginDistribution(Distribution):
    def has_ext_modules(self):
        return bool(BUNDLE)


setup(cmdclass={"build_py": PluginBuild}, distclass=PluginDistribution)
