# SPDX-License-Identifier: Apache-2.0
"""Request-local early-only video conditioning for MiniMax-H3 Ref2VA."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import logging

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3Ref2VAPrepareLayoutStep
from diffusers.modular_pipelines.minimax_h3.denoise import (
    MiniMaxH3LoopSchedulerStep, MiniMaxH3Ref2VADenoiseStep, MiniMaxH3Ref2VALoopDenoiser,
)
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference

from ..h3_config import H3_KEEP_STEPS_DISABLED, h3_keep_steps_disabled

log = logging.getLogger(__name__)
_REQUEST = ContextVar("h3_keep_steps_request", default=None)
_LAYOUT_FIELDS = ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")


@dataclass
class KeepStepsRequest:
    keep_steps: int
    reduced_text: tuple[torch.Tensor, torch.Tensor] | None = None
    reduced: ReducedLayout | None = None
    switched: bool = False


@contextmanager
def keep_steps_request(keep_steps, total_steps, references):
    request = None
    if not h3_keep_steps_disabled(keep_steps):
        if type(keep_steps) is not int or not 1 <= keep_steps <= total_steps:
            raise ValueError(
                f"h3_keep_steps must be an integer from 1 to {total_steps}, "
                f"or {H3_KEEP_STEPS_DISABLED} to disable"
            )
        if not any(reference.kind in {"video", "image"} for reference in references):
            raise ValueError("h3_keep_steps requires a Ref2VA request")
        has_video = any(reference.kind == "video" for reference in references)
        if has_video and keep_steps < total_steps:
            request = KeepStepsRequest(keep_steps)
        if not has_video:
            log.info("H3_KEEP_STEPS effective=false reason=image_only requested=%s", keep_steps)
    token = _REQUEST.set(request)
    try:
        yield
    finally:
        _REQUEST.reset(token)


def _reduced_references(references):
    for reference in references:
        if reference.kind != "video":
            yield reference
        elif reference.has_audio:
            yield MiniMaxH3AudioReference(audio=reference.audio, sample_rate=reference.sample_rate)


class Ref2VATextEncoder(MiniMaxH3Ref2VATextEncoderStep):
    def __call__(self, components, state):
        components, state = super().__call__(components, state)
        request = _REQUEST.get()
        if request is not None:
            original = self.get_block_state(state)
            reduced = type(state)()
            reduced.set("prompt", original.prompt)
            reduced.set("normalized_references", list(_reduced_references(original.normalized_references)))
            components, reduced = super().__call__(components, reduced)
            request.reduced_text = reduced.get("prompt_embeds"), reduced.get("text_token_tags")
        return components, state


@dataclass
class ReducedLayout:
    fields: dict
    prompt_embeds: torch.Tensor
    video_rows: torch.Tensor
    packed_rows: torch.Tensor
    condition_rows: int


def _keep_images(layout, components, reduced_text):
    prompt_embeds, tags = reduced_text
    used_latents = []
    keep = []
    cursor = 0
    _, ph, pw = components.patch_size
    visuals = (ref for ref in layout.normalized_references if ref.kind != "audio")
    for reference, latent in zip(visuals, layout.condition_latents, strict=True):
        frames, height, width = latent.shape[2:5]
        count = frames * (height // ph) * (width // pw)
        if reference.kind == "image":
            used_latents.append(latent)
            keep.append(torch.arange(cursor, cursor + count))
        cursor += count
    if cursor != layout.num_condition_video_rows:
        raise ValueError("H3 keep_steps does not match the reference layout")
    keep.append(torch.arange(cursor, layout.video_indices.numel()))
    position_ids, token_tags, video, audio, text, condition, _ = (
        MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
            tags, list(_reduced_references(layout.normalized_references)), used_latents,
            layout.audio_condition_latents, layout.num_latent_frames, layout.latent_height, layout.latent_width,
            layout.num_audio_latents, components.patch_size, components.audio_channels,
            components.audio_tag, components.video_tag,
        )
    )
    device = layout.video_indices.device
    video_rows = torch.cat(keep).to(device)
    fields = {name: tensor.to(device) for name, tensor in zip(
        _LAYOUT_FIELDS, (position_ids, token_tags, video, audio, text), strict=True,
    )}
    packed_rows = layout.video_indices.new_empty(token_tags.numel())
    packed_rows[fields["video_indices"]] = layout.video_indices.index_select(0, video_rows)
    packed_rows[fields["audio_indices"]] = layout.audio_indices
    # Text presentation rows all use the target-video timestep.
    packed_rows[fields["text_indices"]] = layout.text_indices[0]
    return ReducedLayout(fields, prompt_embeds, video_rows, packed_rows, condition)


class Ref2VAPrepareLayout(MiniMaxH3Ref2VAPrepareLayoutStep):
    def __call__(self, components, state):
        components, state = super().__call__(components, state)
        request = _REQUEST.get()
        if request is None:
            return components, state
        fields = self.get_block_state(state)
        for name in (*_LAYOUT_FIELDS, "num_condition_video_rows", "num_latent_frames",
                     "latent_height", "latent_width", "num_audio_latents"):
            setattr(fields, name, state.get(name))
        if request.reduced_text is None:
            raise RuntimeError("H3 keep_steps requires its reduced text presentation")
        request.reduced = _keep_images(fields, components, request.reduced_text)
        return components, state


class Ref2VALoopDenoiser(MiniMaxH3Ref2VALoopDenoiser):
    def __call__(self, components, block_state, i, t):
        request = _REQUEST.get()
        if request is None or i < request.keep_steps:
            return super().__call__(components, block_state, i, t)

        reduced = request.reduced
        timestep, indices = block_state.row_timestep_plan[i]
        transformer = getattr(components, self.transformer_name)
        video, audio = transformer(
            hidden_states=block_state.latents.index_select(0, reduced.video_rows)[None],
            audio_hidden_states=block_state.audio_latents[None],
            encoder_hidden_states=reduced.prompt_embeds,
            timestep=timestep,
            timestep_indices=indices.index_select(0, reduced.packed_rows),
            attention_kwargs=block_state.attention_kwargs,
            return_dict=False,
            **reduced.fields,
        )
        if not request.switched:
            log.info(
                "H3_REFERENCE_COMPACTION step=%d rows_before=%d rows_after=%d",
                i + 1, indices.numel(), reduced.packed_rows.numel(),
            )
            request.switched = True
        # The scheduler still owns the original buffers and writes only the
        # generated suffix. Keep its prefix length without restoring any K/V.
        target = video[:, reduced.condition_rows :]
        skipped = block_state.latents.shape[0] - target.shape[1]
        block_state.noise_pred = torch.cat((target.new_zeros((1, skipped, target.shape[-1])), target), dim=1)
        block_state.audio_noise_pred = audio
        return components, block_state


class Ref2VADenoiseStep(MiniMaxH3Ref2VADenoiseStep):
    block_classes = [Ref2VALoopDenoiser, MiniMaxH3LoopSchedulerStep]


def install_keep_steps(blocks):
    replacements = {
        MiniMaxH3Ref2VATextEncoderStep: Ref2VATextEncoder,
        MiniMaxH3Ref2VAPrepareLayoutStep: Ref2VAPrepareLayout,
        MiniMaxH3Ref2VADenoiseStep: Ref2VADenoiseStep,
    }
    installed = 0
    for name, block in list(blocks.sub_blocks.items()):
        replacement = replacements.get(type(block))
        if replacement is not None:
            blocks.sub_blocks[name] = replacement()
            installed += 1
    if installed != len(replacements):
        raise RuntimeError("The Diffusers Ref2VA workflow changed its text/layout/denoise block contract")
