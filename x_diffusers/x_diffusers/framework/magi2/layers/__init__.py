# SPDX-License-Identifier: Apache-2.0
"""Backend layer dispatch for MAGI-2 Preview (native CPU/CUDA fallback, NPU CANN, 950DT Triton)."""

from __future__ import annotations

from ..runtime_950 import magi2_device_type
from .native import (
    Magi2MultiHeadMoEConfig,
    MHCHandler,
    RoutingScore,
    correct_out_lse_with_sink,
    swiglu7_native,
    swiglu7_pair_native,
    swiglu7_split_native,
    torch_mh_moe_forward,
    torch_varlen_attention_with_sink,
)

if magi2_device_type() == "npu":
    from .npu import (
        Magi2MultiHeadMoE,
        MultiModalityRMSNorm,
        apply_rotary_emb,
        npu_mhc_mix,
        npu_mhc_post_residual,
        swiglu7,
        swiglu7_pair,
        swiglu7_split,
        try_fused_qkv_950,
        varlen_attention_with_sink,
    )
else:
    from .native import (
        Magi2MultiHeadMoE,
        MultiModalityRMSNorm,
        apply_rotary_emb,
        native_mhc_mix as npu_mhc_mix,
        native_mhc_post_residual as npu_mhc_post_residual,
        swiglu7_native as swiglu7,
        swiglu7_pair_native as swiglu7_pair,
        swiglu7_split_native as swiglu7_split,
        varlen_attention_with_sink,
    )

    try_fused_qkv_950 = None

__all__ = [
    "MHCHandler",
    "Magi2MultiHeadMoE",
    "Magi2MultiHeadMoEConfig",
    "MultiModalityRMSNorm",
    "RoutingScore",
    "apply_rotary_emb",
    "correct_out_lse_with_sink",
    "npu_mhc_mix",
    "npu_mhc_post_residual",
    "swiglu7",
    "swiglu7_native",
    "swiglu7_pair",
    "swiglu7_pair_native",
    "swiglu7_split",
    "swiglu7_split_native",
    "torch_mh_moe_forward",
    "torch_varlen_attention_with_sink",
    "try_fused_qkv_950",
    "varlen_attention_with_sink",
]
