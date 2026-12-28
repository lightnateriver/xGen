# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Native configuration contracts for MAGI-2 Preview on xGen (Ascend 950 DT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

MAGI2_RESOLUTION_PRESETS: dict[str, tuple[int, int]] = {
    "272p": (448, 256),
    "540p": (896, 512),
}
MAGI2_PRESET_BY_SIZE: dict[tuple[int, int], str] = {
    size: name for name, size in MAGI2_RESOLUTION_PRESETS.items()
}


@dataclass(frozen=True)
class Magi2MHCConfig:
    enabled: bool = True
    num_streams: int = 4
    alpha_init: float = 0.01
    sinkhorn_iterations: int = 20
    sinkhorn_epsilon: float = 1e-12


@dataclass(frozen=True)
class Magi2MoEConfig:
    num_heads: int = 12
    num_experts: int = 256
    top_k: int = 6
    expert_intermediate_size: int = 1280
    shared_expert_intermediate_size: int = 1280
    modality_shared_expert_intermediate_size: int = 1280
    score_function: str = "sigmoid"
    normalize_routing_weights: bool = True
    routing_scale: float = 4.9
    layers: tuple[int, ...] = tuple(range(2, 38))

    def __post_init__(self) -> None:
        if self.num_heads <= 0 or self.num_experts <= 0:
            raise ValueError("MAGI-2 MoE head and expert counts must be positive")
        if not 0 < self.top_k <= self.num_experts:
            raise ValueError("MAGI-2 MoE top_k must be in [1, num_experts]")
        if self.score_function != "sigmoid":
            raise ValueError("The released MAGI-2 Preview checkpoint uses sigmoid routing")


@dataclass(frozen=True)
class Magi2PreviewConfig:
    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_query_groups: int = 24
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_factor: float = 4.0
    multimodal_layers: tuple[int, ...] = (0, 1, 38, 39)
    params_dtype: torch.dtype = torch.bfloat16
    attention_softcap: float = -1.0
    attention_sink_tokens: int = 1
    attention_gating: bool = True
    mhc: Magi2MHCConfig = field(default_factory=Magi2MHCConfig)
    moe: Magi2MoEConfig = field(default_factory=Magi2MoEConfig)

    @property
    def num_attention_heads(self) -> int:
        if self.hidden_size % self.head_dim:
            raise ValueError("hidden_size must be divisible by head_dim")
        return self.hidden_size // self.head_dim

    @property
    def num_heads_q(self) -> int:
        return self.num_attention_heads

    @property
    def num_heads_kv(self) -> int:
        return self.num_query_groups

    @property
    def virtual_width(self) -> int:
        return self.hidden_size * self.mhc.num_streams

    @property
    def dense_intermediate_size(self) -> int:
        size = int(self.hidden_size * self.intermediate_factor * 2 / 3) // 128 * 128
        if size == 0:
            size = max(1, int(self.hidden_size * self.intermediate_factor * 2 / 3))
        return size

    def validate(self) -> None:
        if not self.mhc.enabled:
            raise ValueError("The released MAGI-2 Preview checkpoint requires mHC")
        if not self.attention_gating:
            raise ValueError("The released MAGI-2 Preview checkpoint requires attention gating")
        if self.attention_sink_tokens < 1:
            raise ValueError("The released MAGI-2 Preview checkpoint requires an attention sink")
        if self.hidden_size % self.moe.num_heads:
            raise ValueError("hidden_size must be divisible by the number of MoE heads")
        layer_ids = set(range(self.num_layers))
        if not set(self.multimodal_layers).issubset(layer_ids):
            raise ValueError("multimodal layer index is outside the transformer")
        if not set(self.moe.layers).issubset(layer_ids):
            raise ValueError("MoE layer index is outside the transformer")


@dataclass(frozen=True)
class Magi2GenerationConfig:
    duration_seconds: float = 10.0
    fps: float = 12.5
    output_frames: int = 125
    preview_steps: int = 100
    shift: float = 7.0
    video_guidance_scale: float = 5.0
    audio_guidance_scale: float = 7.0
    audio_latent_fps: float = 25.0
    video_vae_stride: tuple[int, int, int] = (8, 16, 16)
    patch_size: tuple[int, int, int] = (1, 1, 1)
    video_latent_channels: int = 48
    audio_latent_channels: int = 64
    audio_sample_rate: int = 44_100


@dataclass
class Magi2RuntimeConfig:
    """8x Ascend 950 DT deployment & optimization controls (all opt-in)."""

    model_path: str
    cfg_parallel_size: int = 2
    ulysses_degree: int = 4
    tensor_parallel_size: int = 1
    text_encoder_tp_size: int = 8
    vae_parallel: bool = True
    dtype: torch.dtype = torch.bfloat16
    deterministic: bool = False
    pin_cpu_memory: bool = False
    text_encoder_resident: bool = True
    allow_unsupported_topology: bool = False

    # P1 lossless optimizations (safe defaults for 950 DT)
    cache_step_metadata: bool = True
    fuse_moe_w13: bool = True
    fused_qkv_norm_rope: bool = False
    fused_swiglu7: bool = False
    fused_mhc: bool = False
    fused_router: bool = False

    # P2/P3 opt-in 950 DT deep optimizations (default off; require real-weight ablation)
    quant_mode: Literal["none", "int8", "mxfp8", "mxfp4_uos"] = "none"
    quant_moe: bool = False
    attn_mode: Literal["fia", "bsa"] = "fia"
    bsa_sparsity: float = 0.50
    bsa_local_radius: int = 1
    bsa_skip_steps: int = 4
    bsa_min_seqlen: int = 4096
    router_bias_source: Literal["ema", "main"] = "ema"

    # Testing / benchmark mode
    random_weights_seed: int | None = None
    skip_aux_models: bool = False
    enable_profiler_timings: bool = True


MAGI2_PREVIEW_CONFIG = Magi2PreviewConfig()
MAGI2_GENERATION_CONFIG = Magi2GenerationConfig()
