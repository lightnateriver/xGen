"""Keep plugin discovery cheap, including in the API process and on non-NPU hosts."""
from dataclasses import dataclass
import logging
import os
from pathlib import Path

LOG = logging.getLogger("vllm_omni.xgen")
ARCHITECTURES = ("MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline")
LIBRARIES = ("libh3_quanta2a_ops.so", "libvc_laser_gain_head_cache.so",
             "libvc_laser_quant_pv_runtime_cores_bridge.so")
_registered = False


@dataclass(frozen=True)
class Config:
    profile: str
    bundle: Path

    @classmethod
    def read(cls):
        enabled = os.environ.get("XGEN_OMNI_ENABLE", "0")
        if enabled not in {"0", "1"}:
            raise ValueError("XGEN_OMNI_ENABLE must be 0 or 1")
        if enabled == "0":
            return None
        profile = os.environ.get("XGEN_OMNI_PROFILE", "performance")
        if profile not in {"performance", "compatible"}:
            raise ValueError("XGEN_OMNI_PROFILE must be performance or compatible")
        default = Path(__file__).resolve().parent / "npu"
        return cls(profile, Path(os.environ.get("XGEN_OMNI_BUNDLE", default)).resolve())

    def install_vendor(self):
        vendor = self.bundle / "opp"
        header = vendor / "op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/vc_laser_int8pv_vec.h"
        for path in (header, *(self.bundle / name for name in LIBRARIES)):
            if not path.is_file():
                raise RuntimeError(f"Missing xGen NPU artifact {path}. Install the matching wheel "
                                   "or select XGEN_OMNI_PROFILE=compatible.")
        key = "ASCEND_CUSTOM_OPP_PATH"
        existing = [p for p in os.environ.get(key, "").split(os.pathsep) if p and p != str(vendor)]
        os.environ[key] = os.pathsep.join([str(vendor), *existing])


def register():
    global _registered
    config = Config.read()
    if config is None or _registered:
        return
    if config.profile == "performance":
        config.install_vendor()
    from vllm_omni.diffusion.registry import register_diffusion_model

    pipeline = "PerformancePipeline" if config.profile == "performance" else "CompatiblePipeline"
    for architecture in ARCHITECTURES:
        register_diffusion_model(architecture, "x_vllm_omni.pipeline", pipeline)
    _registered = True
    LOG.info("xGen H3 registered profile=%s", config.profile)
