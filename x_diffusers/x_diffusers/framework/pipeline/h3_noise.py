"""MiniMax-H3 Base video noise for synchronous and overlapped encoding."""
import torch
from diffusers.modular_pipelines.modular_pipeline_utils import InputParam
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareConditionLatentsStep,
    MiniMaxH3PrepareLatentsStep,
    patchify_video_latents,
)


def draw_omni(shape, seed):
    # Omni starts *each* stream at the request seed, including the audio rows.
    return torch.randn(
        tuple(shape), generator=torch.Generator(device="cpu").manual_seed(seed),
        device="cpu", dtype=torch.float32,
    )


def draw_omni_conditions(shapes, target_frames, seed):
    """Use Omni's per-reference temporal prefix, including long reference videos."""
    draws = {}
    for shape in shapes:
        if shape in draws:
            continue
        batch, channels, frames, height, width = shape
        full = max(target_frames + len(shapes), frames)
        noise = draw_omni((batch, channels, full, height, width), seed)
        # Copy only the prefix. Do not keep the whole video allocation per image.
        draws[shape] = noise[:, :, :frames].contiguous()
    return [draws[shape] for shape in shapes]


class H3ConditionNoise(MiniMaxH3PrepareConditionLatentsStep):
    @torch.no_grad()
    def __call__(self, components, state):
        pending = state.get("_h3_predrawn_noise")
        omni = state.get("h3_noise_mode") == "omni"
        if not omni and pending is None:
            return super().__call__(components, state)
        block = self.get_block_state(state)
        shapes = [tuple(x.shape) for x in block.condition_latents]
        if pending is not None and [tuple(x.shape) for x in pending["cond"]] != shapes:
            # The encoder can change reference geometry after the early draw.
            state.set("_h3_predrawn_noise", None)
            pending = None
        if pending is not None:
            noises = pending.pop("cond")
        elif omni:
            noises = draw_omni_conditions(shapes, state.get("num_latent_frames"), block.generator.initial_seed())
        else:
            return super().__call__(components, state)
        device = components._execution_device
        rows = []
        for condition, noise in zip(block.condition_latents, noises, strict=True):
            mixed = components.scheduler.scale_noise(
                condition.to(device), components.keyframe_noise_aug, noise.to(device, non_blocking=True)
            )
            rows.append(patchify_video_latents(mixed, components.patch_size))
        block.condition_rows = torch.cat(rows)
        if block.condition_rows.shape[0] != block.num_condition_video_rows:
            raise ValueError("Packed visual condition rows do not match the H3 layout")
        self.set_block_state(state, block)
        return components, state


class H3InitialNoise(MiniMaxH3PrepareLatentsStep):
    @property
    def inputs(self):
        from x_base.device import device_type

        # Diffusers populates the request state before any conditioning step runs.
        return super().inputs + [
            InputParam(
                name="h3_noise_mode", type_hint=str, default="omni" if device_type() == "npu" else "legacy",
                description="Noise streams for this H3 video request.",
            )
        ]

    @torch.no_grad()
    def __call__(self, components, state):
        pending = state.get("_h3_predrawn_noise")
        omni = state.get("h3_noise_mode") == "omni"
        if not omni and pending is None:
            return super().__call__(components, state)
        block = self.get_block_state(state)
        video_shape = (1, components.vae_latent_channels, block.num_latent_frames,
                       block.latent_height, block.latent_width)
        audio_shape = (block.num_audio_latents * components.audio_channels, components.audio_latent_channels)
        if pending is not None:
            state.set("_h3_predrawn_noise", None)
            if pending["vid"].shape != video_shape or pending["aud"].shape != audio_shape:
                pending = None
        if not omni and (pending is None or block.latents is not None or block.audio_latents is not None):
            return super().__call__(components, state)
        # Respect explicitly supplied streams, including the native audio layout.
        video = block.latents
        if video is None:
            video = pending["vid"] if pending else draw_omni(video_shape, block.generator.initial_seed())
        if block.audio_latents is not None:
            audio = block.audio_latents.permute(0, 2, 1).reshape(-1, components.audio_latent_channels)
        else:
            audio = pending["aud"] if pending else draw_omni(audio_shape, block.generator.initial_seed())
        device = components._execution_device
        block.latents = patchify_video_latents(video.to(device, torch.float32, non_blocking=True), components.patch_size)
        block.audio_latents = audio.to(device, torch.float32, non_blocking=True)
        self.set_block_state(state, block)
        return components, state
