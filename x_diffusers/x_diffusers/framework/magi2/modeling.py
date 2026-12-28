# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""Native MAGI-2 Preview diffusion transformer for xGen (Ascend 950 DT)."""

from __future__ import annotations

from enum import IntEnum
from functools import partial
from typing import Any

import torch
import torch.nn as nn

from .attention import VarlenHandler, ulysses_packed_attention_with_sink
from .common_layers import (
    ElementWiseFourierEmbed,
    Magi2GroupedLinear,
    MHCTensorTuple,
    ModalityDispatcher,
    add_stored_gemm_outputs,
)
from .configuration import Magi2PreviewConfig, Magi2RuntimeConfig
from .layers import (
    MHCHandler,
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
    MultiModalityRMSNorm,
    apply_rotary_emb,
    swiglu7,
    try_fused_qkv_950,
)
from .parallel import Magi2ParallelContext, Magi2SequenceDispatcher


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    TIME = 3


class Magi2Attention(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        parallel_ctx: Magi2ParallelContext,
        *,
        num_modality: int,
        runtime: Magi2RuntimeConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.parallel_ctx = parallel_ctx
        self.runtime = runtime
        self.num_modality = num_modality
        self.head_dim = config.head_dim
        global_q_size = config.num_heads_q * self.head_dim
        global_kv_size = config.num_heads_kv * self.head_dim

        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=num_modality)
        self.linear_g = Magi2GroupedLinear(
            config.hidden_size,
            config.num_heads_q,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            tp_group=parallel_ctx.tp_group,
        )
        self.linear_qkv = Magi2GroupedLinear(
            config.hidden_size,
            global_q_size + 2 * global_kv_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            qkv_splits=(global_q_size, global_kv_size, global_kv_size),
            tp_group=parallel_ctx.tp_group,
        )
        self.linear_proj = Magi2GroupedLinear(
            global_q_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            tp_group=parallel_ctx.tp_group,
        )
        self.tp_group = parallel_ctx.tp_group
        self.sp_group = parallel_ctx.sp_group
        self.num_heads_q = config.num_heads_q // self.tp_group.world_size
        self.num_heads_kv = config.num_heads_kv // self.tp_group.world_size
        self.q_size = self.num_heads_q * self.head_dim
        self.kv_size = self.num_heads_kv * self.head_dim
        self.sinks = nn.Parameter(
            torch.empty(config.attention_sink_tokens, self.num_heads_q, dtype=torch.float32)
        )
        if self.tp_group.world_size > 1:
            self.sinks.checkpoint_weight_transform = self._shard_sinks
        self.q_norm = MultiModalityRMSNorm(self.head_dim, num_modality=num_modality, out_dtype=torch.float32)
        self.k_norm = MultiModalityRMSNorm(self.head_dim, num_modality=num_modality, out_dtype=torch.float32)

    def _shard_sinks(self, checkpoint_tensor: torch.Tensor) -> torch.Tensor:
        if tuple(checkpoint_tensor.shape) == tuple(self.sinks.shape):
            return checkpoint_tensor
        expected = (self.config.attention_sink_tokens, self.config.num_heads_q)
        if tuple(checkpoint_tensor.shape) != expected:
            raise ValueError(f"attention sinks shape {tuple(checkpoint_tensor.shape)}, expected {expected}")
        start = self.tp_group.rank * self.num_heads_q
        return checkpoint_tensor[:, start : start + self.num_heads_q]

    def project(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        normalized = self.pre_norm(hidden_states, modality_dispatcher)
        gates = self.linear_g(normalized, modality_dispatcher).view(-1, self.num_heads_q, 1)
        qkv = self.linear_qkv(normalized, modality_dispatcher)

        use_fused_qkv = bool(self.runtime and self.runtime.fused_qkv_norm_rope)
        if (
            use_fused_qkv
            and try_fused_qkv_950 is not None
            and self.tp_group.world_size == 1
            and self.num_heads_q == self.num_heads_kv == 24
            and self.head_dim == 128
        ):
            fused = try_fused_qkv_950(qkv, rope, modality_dispatcher, self.q_norm, self.k_norm, self.config.params_dtype)
            if fused is not None:
                return (*fused, gates)

        q, k, v = torch.split(qkv, (self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = q.view(-1, self.num_heads_q, self.head_dim)
        k = k.view(-1, self.num_heads_kv, self.head_dim)
        v = v.view(-1, self.num_heads_kv, self.head_dim)

        q = self.q_norm(q, modality_dispatcher)
        k = self.k_norm(k, modality_dispatcher)
        q = modality_dispatcher.inverse_permute(q).unsqueeze(0)
        k = modality_dispatcher.inverse_permute(k).unsqueeze(0)
        v = modality_dispatcher.inverse_permute(v).unsqueeze(0)
        sin, cos = rope.tensor_split(2, dim=-1)
        q = apply_rotary_emb(q, cos, sin).squeeze(0).to(self.config.params_dtype)
        k = apply_rotary_emb(k, cos, sin).squeeze(0).to(self.config.params_dtype)
        v = v.squeeze(0).to(self.config.params_dtype)
        return q, k, v, gates

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        varlen_handler: VarlenHandler,
        cp_split_sizes: list[int],
        *,
        step_index: int = -1,
    ) -> torch.Tensor:
        return ulysses_packed_attention_with_sink(
            q,
            k,
            v,
            varlen_handler,
            cp_split_sizes,
            group=self.sp_group,
            softcap=self.config.attention_softcap,
            sink=self.sinks,
            attn_mode=self.runtime.attn_mode if self.runtime else "fia",
            step_index=step_index,
            bsa_sparsity=self.runtime.bsa_sparsity if self.runtime else 0.50,
            bsa_local_radius=self.runtime.bsa_local_radius if self.runtime else 1,
            bsa_skip_steps=self.runtime.bsa_skip_steps if self.runtime else 4,
            bsa_min_seqlen=self.runtime.bsa_min_seqlen if self.runtime else 4096,
        )

    def output(
        self,
        attention: torch.Tensor,
        gates: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        output = modality_dispatcher.permute(attention)
        output = output * torch.sigmoid(gates)
        output = output.reshape(-1, self.q_size).to(self.config.params_dtype)
        return self.linear_proj(output, modality_dispatcher)


class Magi2MLP(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        parallel_ctx: Magi2ParallelContext,
        *,
        num_modality: int,
        runtime: Magi2RuntimeConfig | None = None,
    ) -> None:
        super().__init__()
        self.intermediate_size = config.dense_intermediate_size
        self.fused_swiglu7 = bool(runtime and runtime.fused_swiglu7)
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=num_modality)
        self.up_gate_proj = Magi2GroupedLinear(
            config.hidden_size,
            2 * self.intermediate_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            tp_group=parallel_ctx.tp_group,
        )
        self.down_proj = Magi2GroupedLinear(
            self.intermediate_size,
            config.hidden_size,
            num_experts=num_modality,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            tp_group=parallel_ctx.tp_group,
        )

    def forward(self, hidden_states: torch.Tensor, dispatcher: ModalityDispatcher) -> torch.Tensor:
        hidden_states = self.pre_norm(hidden_states, dispatcher)
        hidden_states = self.up_gate_proj(hidden_states, dispatcher)
        hidden_states = swiglu7(hidden_states, use_triton_950=self.fused_swiglu7)
        return self.down_proj(hidden_states, dispatcher)


class Magi2MultiHeadMoELayer(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        parallel_ctx: Magi2ParallelContext,
        *,
        runtime: Magi2RuntimeConfig | None = None,
    ) -> None:
        super().__init__()
        moe = config.moe
        self.config = config
        self.fused_swiglu7 = bool(runtime and runtime.fused_swiglu7)
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=3)
        self.split_linear = Magi2GroupedLinear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            tp_group=parallel_ctx.tp_group,
        )
        self.moe_mlp = Magi2MultiHeadMoE(
            Magi2MultiHeadMoEConfig(
                hidden_size=config.hidden_size,
                num_heads=moe.num_heads,
                num_experts=moe.num_experts,
                top_k=moe.top_k,
                expert_intermediate_size=moe.expert_intermediate_size,
                params_dtype=config.params_dtype,
                score_func=moe.score_function,  # type: ignore[arg-type]
                route_norm=moe.normalize_routing_weights,
                route_scale=moe.routing_scale,
                router_bias_source=runtime.router_bias_source if runtime else "ema",
                fuse_w13=bool(runtime.fuse_moe_w13) if runtime else False,
                fused_swiglu7=self.fused_swiglu7,
                fused_router=bool(runtime and runtime.fused_router),
            ),
            ep_group=parallel_ctx.ep_group,
        )
        self.merge_linear = Magi2GroupedLinear(
            config.hidden_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            tp_group=parallel_ctx.tp_group,
        )
        self.shared_expert_fc1 = Magi2GroupedLinear(
            config.hidden_size,
            2 * moe.shared_expert_intermediate_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            tp_group=parallel_ctx.tp_group,
        )
        self.shared_expert_fc2 = Magi2GroupedLinear(
            moe.shared_expert_intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            tp_group=parallel_ctx.tp_group,
        )
        self.modality_specific_shared_expert_fc1 = Magi2GroupedLinear(
            config.hidden_size,
            2 * moe.modality_shared_expert_intermediate_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="column",
            tp_group=parallel_ctx.tp_group,
        )
        self.modality_specific_shared_expert_fc2 = Magi2GroupedLinear(
            moe.modality_shared_expert_intermediate_size,
            config.hidden_size,
            num_experts=3,
            bias=False,
            dtype=config.params_dtype,
            parallel_mode="row",
            tp_group=parallel_ctx.tp_group,
        )

    def _shared_experts(self, normalized: torch.Tensor, dispatcher: ModalityDispatcher) -> torch.Tensor:
        shared = swiglu7(self.shared_expert_fc1(normalized), use_triton_950=self.fused_swiglu7)
        modality = swiglu7(
            self.modality_specific_shared_expert_fc1(normalized, dispatcher),
            use_triton_950=self.fused_swiglu7,
        )
        return add_stored_gemm_outputs(
            self.shared_expert_fc2(shared),
            self.modality_specific_shared_expert_fc2(modality, dispatcher),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        normalized = self.pre_norm(hidden_states, dispatcher)
        routed = self.split_linear(normalized)
        routed = self.moe_mlp(routed, sequence_split_sizes=cp_split_sizes)
        return add_stored_gemm_outputs(
            self.merge_linear(routed),
            self._shared_experts(normalized, dispatcher),
        )


class Magi2PreAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.virtual_width
        self.video_embedder = nn.Linear(config.video_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.rope = ElementWiseFourierEmbed(config.head_dim, learnable=False)

    def forward(
        self,
        packed: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.empty(
            packed.shape[0],
            self.adapter_dim,
            dtype=self.config.params_dtype,
            device=packed.device,
        )
        for indices, embedder, in_channels in (
            (text_indices, self.text_embedder, self.config.text_in_channels),
            (audio_indices, self.audio_embedder, self.config.audio_in_channels),
            (video_indices, self.video_embedder, self.config.video_in_channels),
        ):
            if indices.numel():
                tokens = packed[:, :in_channels].index_select(0, indices).float()
                output.index_copy_(0, indices, embedder(tokens).to(output.dtype))
        return output


class Magi2PostAdapter(nn.Module):
    def __init__(self, config: Magi2PreviewConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.virtual_width
        self.final_norm_video = MultiModalityRMSNorm(self.adapter_dim)
        self.final_norm_audio = MultiModalityRMSNorm(self.adapter_dim)
        self.final_linear_video = nn.Linear(self.adapter_dim, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(self.adapter_dim, config.audio_in_channels, bias=False, dtype=torch.float32)
        self.final_out_dim = max(config.video_in_channels, config.audio_in_channels)

    def forward(
        self,
        hidden_states: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
    ) -> torch.Tensor:
        output = torch.zeros(
            hidden_states.shape[0],
            self.final_out_dim,
            dtype=torch.float32,
            device=hidden_states.device,
        )
        if video_indices.numel():
            video = self.final_norm_video(hidden_states.index_select(0, video_indices).float())
            video = self.final_linear_video(video).float()
            output[:, : self.config.video_in_channels].index_copy_(0, video_indices, video)
        if audio_indices.numel():
            audio = self.final_norm_audio(hidden_states.index_select(0, audio_indices).float())
            audio = self.final_linear_audio(audio).float()
            output[:, : self.config.audio_in_channels].index_copy_(0, audio_indices, audio)
        return output


class Magi2TransformerLayer(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        layer_index: int,
        parallel_ctx: Magi2ParallelContext,
        *,
        runtime: Magi2RuntimeConfig | None = None,
    ) -> None:
        super().__init__()
        num_modality = 3 if layer_index in config.multimodal_layers else 1
        self.config = config
        self.attention = Magi2Attention(config, parallel_ctx, num_modality=num_modality, runtime=runtime)
        self.mlp: nn.Module
        if layer_index in config.moe.layers:
            self.mlp = Magi2MultiHeadMoELayer(config, parallel_ctx, runtime=runtime)
        else:
            self.mlp = Magi2MLP(config, parallel_ctx, num_modality=num_modality, runtime=runtime)
        self._init_mhc(num_modality, fused_mhc=bool(runtime and runtime.fused_mhc))

    def _init_mhc(self, num_modality: int, *, fused_mhc: bool) -> None:
        streams = self.config.mhc.num_streams
        hidden = self.config.hidden_size
        alpha = self.config.mhc.alpha_init
        for branch in ("attn", "mlp"):
            for coefficient in ("pre", "post", "res"):
                self.register_parameter(
                    f"mhc_alpha_{coefficient}_{branch}",
                    nn.Parameter(torch.full((1,), alpha, dtype=torch.float32)),
                )
            self.register_parameter(
                f"mhc_bias_pre_{branch}",
                nn.Parameter(torch.empty(streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_bias_post_{branch}",
                nn.Parameter(torch.empty(streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_bias_res_{branch}",
                nn.Parameter(torch.empty(streams, streams, dtype=torch.float32)),
            )
            self.register_parameter(
                f"mhc_phi_fused_{branch}",
                nn.Parameter(torch.empty(streams * hidden, streams + streams + streams * streams, dtype=torch.float32)),
            )
        self.mhc_norm = MultiModalityRMSNorm(
            streams * hidden,
            num_modality=num_modality,
            out_dtype=torch.float32,
        )
        self.mhc_handler = MHCHandler(
            streams,
            hidden,
            sinkhorn_iterations=self.config.mhc.sinkhorn_iterations,
            sinkhorn_epsilon=self.config.mhc.sinkhorn_epsilon,
            fused_mhc=fused_mhc,
        )

    def _branch_logits(
        self,
        streams: torch.Tensor,
        branch: str,
        dispatcher: ModalityDispatcher,
    ) -> MHCTensorTuple:
        return self.mhc_handler.compute_logits(
            self.mhc_handler.flatten(streams),
            partial(self.mhc_norm, modality_dispatcher=dispatcher),
            getattr(self, f"mhc_phi_fused_{branch}"),
        )

    def _branch_input(self, streams: torch.Tensor, branch: str, logits: MHCTensorTuple) -> torch.Tensor:
        pre_logits, _, _ = logits
        return self.mhc_handler.apply_pre(
            streams,
            (getattr(self, f"mhc_alpha_pre_{branch}"), getattr(self, f"mhc_bias_pre_{branch}"), pre_logits),
            out_dtype=streams.dtype,
        )

    def _connect(
        self,
        streams: torch.Tensor,
        output: torch.Tensor,
        branch: str,
        logits: MHCTensorTuple,
    ) -> torch.Tensor:
        _, post_logits, residual_logits = logits
        post, residual = self.mhc_handler.compute_post_residual(
            (getattr(self, f"mhc_alpha_post_{branch}"), getattr(self, f"mhc_bias_post_{branch}"), post_logits),
            (getattr(self, f"mhc_alpha_res_{branch}"), getattr(self, f"mhc_bias_res_{branch}"), residual_logits),
            out_dtype=streams.dtype,
        )
        return self.mhc_handler.hyper_connect(streams, output, post, residual)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int],
        *,
        step_index: int = -1,
    ) -> torch.Tensor:
        streams = hidden_states.reshape(hidden_states.shape[0], self.config.mhc.num_streams, self.config.hidden_size)
        attn_logits = self._branch_logits(streams, "attn", modality_dispatcher)
        attn_in = self._branch_input(streams, "attn", attn_logits)
        q, k, v, gates = self.attention.project(attn_in, rope, modality_dispatcher)
        attn = self.attention.attend(q, k, v, varlen_handler, cp_split_sizes, step_index=step_index)
        attn_out = self.attention.output(attn, gates, modality_dispatcher)
        streams = self._connect(streams, attn_out, "attn", attn_logits)

        mlp_logits = self._branch_logits(streams, "mlp", modality_dispatcher)
        mlp_in = self._branch_input(streams, "mlp", mlp_logits)
        if isinstance(self.mlp, Magi2MultiHeadMoELayer):
            mlp_out = self.mlp(mlp_in, modality_dispatcher, cp_split_sizes=cp_split_sizes)
        else:
            mlp_out = self.mlp(mlp_in, modality_dispatcher)
        streams = self._connect(streams, mlp_out, "mlp", mlp_logits)
        return streams.reshape(streams.shape[0], -1)


class Magi2TransformerBlock(nn.Module):
    def __init__(
        self,
        config: Magi2PreviewConfig,
        parallel_ctx: Magi2ParallelContext,
        *,
        runtime: Magi2RuntimeConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            Magi2TransformerLayer(config, idx, parallel_ctx, runtime=runtime) for idx in range(config.num_layers)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
        cp_split_sizes: list[int],
        *,
        step_index: int = -1,
    ) -> torch.Tensor:
        hidden_states = modality_dispatcher.permute(hidden_states)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                rope,
                varlen_handler,
                modality_dispatcher,
                cp_split_sizes,
                step_index=step_index,
            )
        return modality_dispatcher.inverse_permute(hidden_states)


class Magi2PreviewTransformer(nn.Module):
    """Native MAGI-2 Preview DiT with P1 request-level RoPE/dispatcher cache."""

    _EP_SHARDED_SUFFIXES = (
        ".moe_mlp.gate",
        ".moe_mlp.W_gate",
        ".moe_mlp.W_up",
        ".moe_mlp.W_down",
        ".moe_mlp.router.expert_bias",
        ".moe_mlp.router.expert_bias_ema",
    )

    def __init__(
        self,
        config: Magi2PreviewConfig | None = None,
        parallel_ctx: Magi2ParallelContext | None = None,
        *,
        runtime: Magi2RuntimeConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or Magi2PreviewConfig()
        self.config.validate()
        self.parallel_ctx = parallel_ctx or Magi2ParallelContext.single_rank()
        self.runtime = runtime
        self.pre_adapter = Magi2PreAdapter(self.config)
        self.post_adapter = Magi2PostAdapter(self.config)
        self.block = Magi2TransformerBlock(self.config, self.parallel_ctx, runtime=runtime)

    @property
    def layers(self) -> nn.ModuleList:
        return self.block.layers

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        time_token_sequence: torch.Tensor | None = None,
        *,
        step_cache: dict[str, Any] | None = None,
        step_index: int = -1,
    ) -> torch.Tensor:
        dispatcher = Magi2SequenceDispatcher(self.parallel_ctx.sp_group)
        x = dispatcher.dispatch(x)
        if time_token_sequence is not None:
            time_token_sequence = dispatcher.dispatch(time_token_sequence)
        assert dispatcher.split_sizes is not None
        cp_split_sizes = dispatcher.split_sizes

        # P1 lossless optimization: coords, rope, ModalityDispatcher (argsort x 2 + bincount + D2H),
        # and modality index lists are invariant across all 100 steps of a request!
        cache_key = (x.shape[0], tuple(cp_split_sizes), varlen_handler.max_seqlen_q)
        cached = step_cache.get("transformer_meta") if step_cache is not None else None
        if cached is not None and cached["key"] == cache_key:
            rope = cached["rope"]
            modality_dispatcher = cached["modality_dispatcher"]
            video_indices = cached["video_indices"]
            audio_indices = cached["audio_indices"]
            text_indices = cached["text_indices"]
        else:
            coords_local = dispatcher.dispatch(coords_mapping)
            mod_local = dispatcher.dispatch(modality_mapping)
            rope = self.pre_adapter.rope(coords_local)
            time_mask = mod_local == int(Modality.TIME)
            mod_local = torch.where(time_mask, int(Modality.TEXT), mod_local)
            modality_dispatcher = ModalityDispatcher(mod_local, 3)
            video_indices = torch.nonzero(mod_local == int(Modality.VIDEO)).flatten()
            audio_indices = torch.nonzero(mod_local == int(Modality.AUDIO)).flatten()
            text_indices = torch.nonzero(mod_local == int(Modality.TEXT)).flatten()
            if step_cache is not None:
                step_cache["transformer_meta"] = {
                    "key": cache_key,
                    "rope": rope,
                    "modality_dispatcher": modality_dispatcher,
                    "video_indices": video_indices,
                    "audio_indices": audio_indices,
                    "text_indices": text_indices,
                }

        hidden_states = self.pre_adapter(x, video_indices, audio_indices, text_indices)
        if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
            hidden_states[:, : time_token_sequence.shape[-1]] = time_token_sequence.to(hidden_states.dtype)

        hidden_states = self.block(
            hidden_states,
            rope,
            varlen_handler,
            modality_dispatcher,
            cp_split_sizes,
            step_index=step_index,
        )
        output = self.post_adapter(hidden_states, video_indices, audio_indices)
        return dispatcher.undispatch(output)
