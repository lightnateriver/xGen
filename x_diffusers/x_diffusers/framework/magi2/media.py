# SPDX-License-Identifier: Apache-2.0
"""Media preprocessing and 12.5 fps + 44.1 kHz stereo MP4 muxing for MAGI-2 Preview."""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger("xgen.magi2.media")


def resizepad(image: Image.Image, height: int, width: int) -> Image.Image:
    """MAGI-2 native reference-image resize+pad preserving source aspect ratio."""
    if image.width <= 0 or image.height <= 0:
        raise ValueError(f"Invalid input image size {image.size}")
    scale = min(width / image.width, height / image.height)
    target_w = max(1, int(round(image.width * scale)))
    target_h = max(1, int(round(image.height * scale)))
    resized = image.convert("RGB").resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(resized, ((width - target_w) // 2, (height - target_h) // 2))
    return canvas


def resize_video(video: np.ndarray, width: int, height: int) -> np.ndarray:
    """Optional post-generation bilinear resize on ``(T, H, W, C)`` array."""
    frames = torch.from_numpy(video)
    if frames.ndim != 4:
        raise ValueError(f"Expected video shape (T,H,W,C), got {tuple(frames.shape)}")
    was_uint8 = frames.dtype == torch.uint8
    frames = frames.float().div_(255.0) if was_uint8 else frames.float()
    frames = F.interpolate(
        frames.permute(3, 0, 1, 2),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).permute(1, 2, 3, 0)
    if was_uint8:
        return frames.clamp_(0, 1).mul_(255).round_().byte().numpy()
    return frames.numpy()


def write_wav_pcm16(audio: np.ndarray, sample_rate: int, wav_path: str | Path) -> Path:
    """Write float ``(samples, channels)`` waveform in ``[-1, 1]`` to 16-bit PCM WAV."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    channels = arr.shape[1]
    pcm = np.clip(arr, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).round().astype("<i2")
    out = Path(wav_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return out


def save_magi2_mp4(
    video: np.ndarray,
    audio: np.ndarray | None,
    save_path: str | Path,
    *,
    fps: float = 12.5,
    sample_rate: int = 44_100,
    crf: int = 12,
    preset: str = "fast",
) -> Path:
    """Mux uint8 ``(T, H, W, 3)`` RGB video and stereo float audio into an MP4 via FFmpeg."""
    if video.ndim != 4 or video.shape[-1] != 3:
        raise ValueError(f"Expected RGB video (T,H,W,3), got {video.shape}")
    if video.dtype != np.uint8:
        video = np.clip(video, 0, 255).astype(np.uint8)
    video = np.ascontiguousarray(video)
    _frames, height, width, _ = video.shape

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = os.environ.get("FFMPEG_PATH", "ffmpeg")

    tmp_wav: Path | None = None
    try:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]
        if audio is not None and audio.size > 0:
            fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix="magi2_audio_")
            os.close(fd)
            tmp_wav = write_wav_pcm16(audio, sample_rate, tmp_name)
            cmd += ["-i", str(tmp_wav)]
        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
        ]
        if tmp_wav is not None:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate), "-ac", "2", "-shortest"]
        cmd += ["-loglevel", "error", str(out_path)]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        for idx in range(video.shape[0]):
            proc.stdin.write(video[idx].tobytes())
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")
        logger.info("Saved MAGI-2 MP4 (%dx%d @ %s fps, %d frames) to %s", width, height, fps, video.shape[0], out_path)
        return out_path
    finally:
        if tmp_wav is not None and tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except OSError:
                pass
