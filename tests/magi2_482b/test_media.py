"""Small local codecs and an MP4 round trip. No external services or model downloads."""

from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from test_release import CPU, load_model, tiny_config, tiny_weights, write_shards
from x_diffusers.framework.magi2_482b import Magi2Config
from x_diffusers.framework.magi2_482b.ear_vae import EAR_VAE, AudioVAE
from x_diffusers.framework.magi2_482b.pipeline import (
    SIZES,
    Magi2BasePipeline,
    Request,
    save_video,
)
from x_diffusers.framework.magi2_482b.references import (
    load_reference_audio,
    parse_groups,
    prepare_reference_video,
    split_groups,
    video_has_audio,
    video_size,
)
from x_diffusers.framework.magi2_482b.vae2_2 import Wan2_2_VAE, WanVAE_


def test_tiny_image_to_mp4(tmp_path, monkeypatch):
    # Real reduced Wan and EAR networks. Only text features and normalization stats are stand-ins.
    write_shards(tmp_path, tiny_weights())
    pipe = Magi2BasePipeline.__new__(Magi2BasePipeline)
    pipe.model = load_model(tiny_config(), tmp_path, CPU)
    pipe.device = CPU
    pipe.ec = Magi2Config().evaluation_config
    pipe.ec.video_decoder = "wan"
    pipe.text_encoder = SimpleNamespace(encode=lambda prompt, groups: torch.ones(4, 12))
    pipe.vae = Wan2_2_VAE.__new__(Wan2_2_VAE)
    pipe.vae.scale = [0.0, 1.0]
    pipe.vae.vae = WanVAE_(dim=8, dec_dim=8, z_dim=48, temporal_downsample=[False, True, True]).eval()
    pipe.audio_vae = AudioVAE.__new__(AudioVAE)
    pipe.audio_vae.vae = EAR_VAE(channels=4).eval()
    pipe.audio_vae.device = CPU
    pipe.audio_vae.mean, pipe.audio_vae.std = torch.zeros(1, 64, 1), torch.ones(1, 64, 1)
    monkeypatch.setitem(SIZES["540p"], "1:1", (32, 32))
    image = tmp_path / "first.png"
    Image.new("RGB", (32, 48), "blue").save(image)
    req = Request("test", image=str(image), resolution="540p", aspect_ratio="1:1", fps=25, seconds=0.24)
    frames, waveform = pipe.generate(req)
    assert frames.shape == (6, 32, 32, 3)
    assert np.array_equal(frames[-1], frames[-2])
    assert waveform.shape == (11 * 1024, 2) and np.isfinite(waveform).all()
    assert pipe.audio_vae.encode(torch.from_numpy(waveform.T.copy())).shape == (11, 64)
    path = str(tmp_path / "result.mp4")
    save_video(path, frames, 25, waveform)
    assert video_size(path) == (32, 32) and video_has_audio(path)


def test_reference_track_round_trip(tmp_path):
    path = str(tmp_path / "ref.mp4")
    save_video(path, np.zeros((50, 32, 48, 3), np.uint8), 25, np.zeros((88200, 2), np.float32))
    groups = parse_groups([{"video_path": path, "audio_path": path}])
    assert split_groups(groups) == ([], [path], [path], [0])
    frames = prepare_reference_video(path)
    assert frames.shape == (25, 32, 48, 3)
    audio = load_reference_audio(path, own_track=True)
    assert audio.shape[0] == 2 and audio.shape[1] >= 88200
