from types import SimpleNamespace

import pytest
import torch

from x_diffusers.adaptor.config import parse_args
from x_diffusers.framework.pipeline.h3_keep_steps import (
    MiniMaxH3Ref2VAPrepareLayoutStep,
    ReducedLayout,
    Ref2VALoopDenoiser,
    _REQUEST,
    _keep_images,
    _reduced_references,
    keep_steps_request,
)


def test_keep_steps_defaults_to_100_and_accepts_explicit_6():
    assert parse_args(argv=[], bootstrap_environment=False).h3_keep_steps == 100
    assert parse_args(argv=["--keep_steps", "6"], bootstrap_environment=False).h3_keep_steps == 6


@pytest.mark.parametrize("total_steps", [20, 100, 200])
def test_keep_steps_100_disables_reference_compaction_for_any_schedule(total_steps):
    refs = [SimpleNamespace(kind="video")]
    with keep_steps_request(100, total_steps, refs):
        assert _REQUEST.get() is None


@pytest.mark.parametrize("invalid", [21, 100.0])
def test_keep_steps_validates_bounds_and_accepts_the_full_schedule(invalid):
    refs = [SimpleNamespace(kind="video")]
    with pytest.raises(ValueError, match="from 1 to 20"):
        with keep_steps_request(invalid, 20, refs):
            pass
    with keep_steps_request(20, 20, refs):
        assert _REQUEST.get() is None


def test_image_only_keep_steps_does_not_replace_the_native_loop():
    image = SimpleNamespace(kind="image")
    with keep_steps_request(6, 20, [image]):
        assert _REQUEST.get() is None


def test_keep_steps_preserves_images_soundtrack_and_target_rows():
    image = SimpleNamespace(kind="image", has_audio=False)
    movie = SimpleNamespace(kind="video", has_audio=True, audio=torch.zeros(2, 32), sample_rate=32000)
    c = SimpleNamespace(patch_size=(1, 2, 2), audio_channels=2, audio_tag=2, video_tag=0)
    refs = [movie, image]
    condition = [torch.zeros(1, 1, 2, 4, 4), torch.zeros(1, 1, 1, 4, 4)]
    audio = [torch.zeros(4, 2)]
    tags = torch.tensor([1, 0, 1])
    full = MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence(
        tags, refs, condition, audio, 2, 4, 4, 3, c.patch_size, c.audio_channels, c.audio_tag, c.video_tag,
    )
    fields = SimpleNamespace(
        **dict(zip(("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices",
                    "num_condition_video_rows", "num_condition_audio_rows"), full)),
        normalized_references=refs, condition_latents=condition, audio_condition_latents=audio,
        num_latent_frames=2, latent_height=4, latent_width=4, num_audio_latents=3,
    )
    reduced = _keep_images(fields, c, (torch.zeros(1, 2, 3), torch.tensor([1, 0])))
    assert [ref.kind for ref in _reduced_references(refs)] == ["audio", "image"]
    assert reduced.condition_rows == 4
    assert reduced.video_rows.tolist() == list(range(8, 20))
    assert torch.equal(reduced.packed_rows[reduced.fields["audio_indices"]], full[3])
    assert torch.equal(reduced.packed_rows[reduced.fields["video_indices"]], full[2][8:])
    assert reduced.fields["position_ids"].shape[0] == fields.position_ids.shape[0] - 9


def test_keep_steps_switch_leaves_scheduler_latent_buffer_intact():
    class TinyDiT(torch.nn.Module):
        def forward(self, hidden_states, audio_hidden_states, **kwargs):
            return hidden_states + 1, audio_hidden_states + 1

    fields = {name: torch.empty(0) for name in (
        "position_ids", "token_tags", "video_indices", "audio_indices", "text_indices",
    )}
    video = torch.arange(5, dtype=torch.float32).reshape(5, 1)
    state = SimpleNamespace(
        latents=video, audio_latents=torch.zeros(2, 1), prompt_embeds=torch.zeros(1, 1, 1),
        attention_kwargs=None, denoiser_input_fields=fields,
        row_timestep_plan=[(torch.tensor([0., 1.]), torch.tensor([0, 1, 0, 1, 0]))] * 20,
    )
    components = SimpleNamespace(transformer_ref=TinyDiT())
    denoiser = Ref2VALoopDenoiser()
    refs = [SimpleNamespace(kind="video")]
    with keep_steps_request(6, 20, refs):
        request = _REQUEST.get()
        request.reduced = ReducedLayout(
            fields, state.prompt_embeds, torch.tensor([1, 3, 4]), torch.tensor([1, 3, 4]), 1,
        )
        denoiser(components, state, 5, torch.tensor(0.))
        assert not request.switched
        torch.testing.assert_close(state.noise_pred, video[None] + 1)
        denoiser(components, state, 6, torch.tensor(0.))
        assert request.switched
        assert state.latents is video
        assert state.noise_pred.shape == (1, 5, 1)
        torch.testing.assert_close(state.noise_pred[0, 3:], video[3:] + 1)
