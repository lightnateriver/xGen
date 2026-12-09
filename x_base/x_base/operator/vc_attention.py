"""Optional VC ExpCast backend for dense NPU attention.

Initialize while selecting the backend, before model device work. Forward only
checks tensor metadata and dispatches; native execution errors propagate.
"""
import importlib
import logging
import math
import numbers
import os
import struct

import torch

LOG = logging.getLogger("attention")
_VC_INT8PV_READY = False


def _opp_dir_supports_int8pv(opp_dir: str) -> bool:
    if not opp_dir or not os.path.isdir(opp_dir):
        return False
    hdr = os.path.join(
        opp_dir,
        "op_impl", "ai_core", "tbe",
        "vc_laser_quant_pv_runtime_cores_impl",
        "vc_laser_int8pv_vec.h",
    )
    return os.path.isfile(hdr)


def is_vc_int8pv_ready() -> bool:
    if _VC_INT8PV_READY:
        return True
    for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep):
        if _opp_dir_supports_int8pv(p):
            return True
    return False


def _is_npu(value):
    return value.device.type in ("npu", "privateuseone")


def _unsupported_reason(q, k, v, attn_mask, dropout_p, is_causal, scale):
    if attn_mask is not None or dropout_p != 0 or is_causal:
        return "mask, dropout or causal attention requires native SDPA"
    values = (q, k, v)
    if not all(isinstance(x, torch.Tensor) and x.ndim == 4 for x in values):
        return "requires rank-4 BNSD tensors"
    if not all(x.layout == torch.strided and _is_npu(x) for x in values):
        return "requires strided NPU tensors"
    if not all(x.device == q.device and x.dtype == q.dtype for x in values):
        return "Q/K/V must use the same device and dtype"
    if q.dtype not in (torch.float16, torch.bfloat16):
        return "requires FP16 or BF16 inputs"
    if any(x.requires_grad for x in values):
        return "gradient inputs require native SDPA"
    if (q.shape[:2] != k.shape[:2] or k.shape != v.shape
            or q.shape[-1] != k.shape[-1] or q.shape[-1] not in (64, 128)
            or any(size == 0 for x in values for size in x.shape)):
        return "requires matching B/H/D, K/V lengths, D64/128 and nonempty tensors"
    if scale is not None:
        if (isinstance(scale, bool) or not isinstance(scale, numbers.Real)
                or not math.isfinite(scale) or not 0 < scale <= 65504):
            return "custom scale is outside the VC FP16 gain contract"
        fp32 = struct.unpack("<f", struct.pack("<f", float(scale)))[0]
        if struct.unpack("<e", struct.pack("<e", fp32))[0] <= 0:
            return "custom scale rounds to zero in the VC FP16 gain contract"
    return None


def _discover_repo_opt_dir() -> str:
    """Locate a locally built dense VcLaser v6 override dir under <repo>/build/."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    build_dir = os.path.join(repo_root, "build")
    if not os.path.isdir(build_dir):
        return ""
    candidates = []
    try:
        if hasattr(torch, "npu") and torch.npu.is_initialized():
            soc_tag = str(torch.npu.get_device_name(torch.npu.current_device())).strip().lower()
            if soc_tag:
                candidates.append(os.path.join(build_dir, f"vclaser_int8pv_override_{soc_tag}"))
    except Exception:
        pass
    candidates.append(os.path.join(build_dir, "vclaser_int8pv_override"))
    for cand in candidates:
        if _opp_dir_supports_int8pv(cand):
            return cand
    found = sorted(
        os.path.join(build_dir, name)
        for name in os.listdir(build_dir)
        if name.startswith("vclaser_int8pv_override")
        and _opp_dir_supports_int8pv(os.path.join(build_dir, name))
    )
    return found[0] if len(found) == 1 else ""


class VCAttention:
    """Own optional dependency loading and bounded diagnostics for one manager."""

    def __init__(self):
        self._initialized = False
        self._attention = None
        self._unavailable_reason = None
        self._seen = set()

    def initialize(self):
        if self._initialized:
            return
        self._initialized = True
        try:
            if os.environ.get("H3_VC_ATTN_OPT", "0") == "1":
                opt_dir = os.environ.get("H3_VC_ATTN_OPT_DIR", "").strip()
                if not opt_dir:
                    opt_dir = _discover_repo_opt_dir()
                stock_dir = os.environ.get("H3_VC_ATTN_STOCK_DIR", "").strip()
                if opt_dir and os.path.isdir(opt_dir):
                    cur = [p for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep) if p]
                    prefix = [opt_dir]
                    if stock_dir and os.path.isdir(stock_dir) and stock_dir != opt_dir:
                        prefix.append(stock_dir)
                    ordered = prefix + [p for p in cur if p not in prefix]
                    os.environ["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(ordered)
                    if _opp_dir_supports_int8pv(opt_dir):
                        global _VC_INT8PV_READY
                        _VC_INT8PV_READY = True
                    if os.environ.get("RANK", "0") == "0":
                        LOG.info("[VC_ATTENTION] H3_VC_ATTN_OPT=1 override=%s int8pv=%s", opt_dir, _opp_dir_supports_int8pv(opt_dir))
                elif os.environ.get("RANK", "0") == "0":
                    LOG.warning("[VC_ATTENTION] H3_VC_ATTN_OPT=1 but no valid override dir found (set H3_VC_ATTN_OPT_DIR or run tools/build_vclaser_int8pv_override.sh)")
            module = importlib.import_module("vc_attention")
            loaded = module.load_ascend_expcast()
            if not callable(loaded) or loaded.info.get("expcast") is not True:
                raise ValueError("VC package did not load the ExpCast backend")
            self._attention = module.ascend_attention_expcast
            if not callable(self._attention):
                raise TypeError("VC package has no callable ascend_attention_expcast")
        except Exception as error:
            # Handle registration/build failures only at initialization. The
            # provider caches failed registration; retry in a new process.
            self._attention = None
            self._unavailable_reason = f"initialization failed: {type(error).__name__}: {error}"
            self._fallback(self._unavailable_reason)
        else:
            LOG.info("[VC_ATTENTION] rank=%s initialized=expcast algorithm=INT8_QK_FP16_ExpCast_FP16_PV",
                     os.environ.get("RANK", "0"))

    def _fallback(self, reason):
        if reason not in self._seen:
            self._seen.add(reason)
            LOG.warning("[VC_ATTENTION] rank=%s fallback=sdpa reason=%s",
                        os.environ.get("RANK", "0"), reason)

    def __call__(self, q, k, v, *, fallback, attn_mask=None,
                 dropout_p=0.0, is_causal=False, scale=None):
        reason = self._unavailable_reason or _unsupported_reason(
            q, k, v, attn_mask, dropout_p, is_causal, scale)
        if self._attention is None:
            reason = reason or "backend has not been initialized"
        if reason:
            self._fallback(reason)
            return fallback(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                            is_causal=is_causal, scale=scale)
        # No fallback after dispatch: a kernel failure must remain visible.
        result = self._attention(q, k, v, softmax_scale=scale)
        if "enabled" not in self._seen:
            self._seen.add("enabled")
            LOG.info("[VC_ATTENTION] rank=%s enabled=expcast shape=%s dtype=%s",
                     os.environ.get("RANK", "0"), tuple(q.shape), q.dtype)
        return result
