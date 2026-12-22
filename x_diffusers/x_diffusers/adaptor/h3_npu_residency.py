"""NPU Ref2VA request policy; B1-calibrated 64 GiB recipe, two residency modes."""
from contextlib import contextmanager
from dataclasses import asdict
import logging
from threading import Lock

from x_diffusers.framework.h3_config import H3ReferenceFeatures as ReferenceFeatures

logger = logging.getLogger(__name__)

POLICY_VERSION = "b1-64g-v1"
SHORT_VIDEO_BYTES = 1535901696  # 1x3x124x768x1344, FP32
LONG_VIDEO_BYTES = 4273274880  # 1x3x345x768x1344, FP32


def select_residency(features):
    """Select a candidate recipe, never treat the measured limits as an OOM proof."""
    if any(type(value) is not int or value < 0 for value in asdict(features).values()):
        raise ValueError("NPU residency features must be nonnegative integers")
    c, d = features.condition_tokens, features.dit_tokens
    pure = features.largest_video_bytes == 0 and features.audio_encodes == 0
    # Ascend 950 DT / A5 (96 GiB HBM) has ~1.5x headroom over 64 GiB 910B1.
    from x_base.device import get_npu_total_memory_gib, is_ascend_950
    if is_ascend_950() and get_npu_total_memory_gib() >= 85.0:
        if pure and c <= 180000 and d <= 520000:
            return "resident", "ascend950_96g_pure_image_resident", True
        if c <= 160000 and d <= 520000:
            return "resident", "ascend950_96g_mixed_resident", True
    if pure and c <= 114194 and d <= 336664:
        return "resident", "pure_image_within_resident_limits", True
    short = (features.largest_video_bytes <= SHORT_VIDEO_BYTES
             and features.largest_audio_samples <= 165888 and features.audio_encodes <= 4)
    if not pure and short and c <= 104698 and d <= 408728:
        return "resident", "mixed_reference_within_resident_limits", True
    measured = (c <= 144873 and d <= 471153
                and features.largest_video_bytes <= LONG_VIDEO_BYTES
                and features.largest_audio_samples <= 480256 and features.audio_encodes <= 3)
    return "reference", "reference_encoding_offload", measured


def validate_auto_recipe(args, backend):
    """Validate startup policy without importing Torch or loading any components."""
    if (backend != "npu" or getattr(args, "model", None) != "MiniMax-H3"
            or getattr(args, "task_type", None) != "ref2va"):
        raise ValueError("Automatic H3 residency requires NPU Base Ref2VA")
    required = dict(sp=8, text_encoder_tp=8, dtype="bf16", matmul_quant="int8", atten="vc",
                    phaa_num=7, h3_cuda_refiner_ff_chunk_size=0, h3_vae_backend="tiles",
                    h3_parallel_mode="sp", num_inference_steps=20, vae_matmul_quant="none")
    defaults = dict(h3_parallel_mode="sp", h3_cuda_refiner_ff_chunk_size=0)
    mismatches = [f"{name}={value}" for name, value in required.items()
                  if getattr(args, name, defaults.get(name)) != value]
    if mismatches:
        raise ValueError("Automatic NPU residency requires the calibrated recipe: " + ", ".join(mismatches))
    incompatible = ("fsdp", "inf_vram_blocks_num", "h3_refiner", "h3_condition_overlap",
                    "h3_turbo8", "h3_turbo_sla_lora", "lora_path_list", "cache_dit")
    if any(getattr(args, name, False) for name in incompatible):
        raise ValueError("Automatic NPU residency cannot combine with other weight, overlap or sampling recipes")
    from .config import H3_NPU_FUSION_FEATURES
    from .validation import h3_reference_image_resize_mode, resolve_h3_npu_features

    if resolve_h3_npu_features(args) != H3_NPU_FUSION_FEATURES:
        raise ValueError("Automatic NPU residency requires all calibrated NPU fusion features")

    if h3_reference_image_resize_mode(args) != "max":
        raise ValueError("Automatic NPU residency requires reference image resize mode max")


class NPUReferenceResidency:
    """One installed policy with request-local selection and immutable weight staging."""

    def __init__(self, pipe):
        self.pipe = pipe
        self.lock = Lock()
        self.active = self.failed = False
        self.workload = None

    def features(self, components, state):
        if self.workload is None:
            from x_diffusers.framework.pipeline.minimax_h3 import H3ReferenceWorkload

            self.workload = H3ReferenceWorkload()
        return self.workload(components, state)

    def prepare(self, components, state):
        if not self.active:
            raise RuntimeError("Automatic NPU residency requires the shared H3 request scope")
        features = self.features(components, state)
        selected, reason, measured = select_residency(features)
        if ((state.get("width"), state.get("height")) != (1344, 768)
                or not 124 <= state.get("num_frames") <= 362 or components.fps != 24):
            selected, reason, measured = "reference", "outside_calibrated_output_geometry", False
        event = dict(policy=POLICY_VERSION, selected=selected, reason=reason,
                     within_calibration_limits=measured, width=state.get("width"),
                     height=state.get("height"), frames=state.get("num_frames"), **asdict(features))
        self.pipe._h3_request_dit_residency = selected
        self.pipe._h3_npu_residency_last = event
        logger.info("H3_NPU_RESIDENCY %s", event)
        if not measured:
            logger.warning("H3_NPU_RESIDENCY outside measured reference limits; capacity is unqualified: %s", event)

    @contextmanager
    def request(self):
        if self.failed:
            raise RuntimeError("Restart the worker after failed automatic H3 weight staging")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("Automatic H3 residency does not allow concurrent requests on one pipeline")
        self.active = True
        self.pipe._h3_request_dit_residency = None
        self.pipe._h3_npu_residency_last = None
        staging = self.pipe._h3_cuda_conditioning_staging
        before_calls = staging["calls"]
        try:
            yield
            if staging["calls"] != before_calls and staging["last"]["status"] != "completed":
                raise RuntimeError("Automatic H3 request finished before DiT weights were restored")
        except BaseException:
            if staging["calls"] != before_calls and staging["last"]["status"] != "completed":
                self.failed = True
            raise
        finally:
            self.pipe._h3_request_dit_residency = None
            self.active = False
            self.lock.release()


def install_auto_residency(pipe, options):
    if options.h3_cuda_dit_residency != "auto":
        return
    if options.world_size != 8:
        raise ValueError("Automatic NPU residency requires exactly eight worker ranks")
    if getattr(pipe, "_h3_npu_residency", None) is not None:
        raise ValueError("Automatic NPU residency is already installed")
    owner = NPUReferenceResidency(pipe)
    pipe._h3_npu_residency = owner
    pipe._h3_reference_setup_callback = owner.prepare
    pipe._h3_request_dit_residency = None
