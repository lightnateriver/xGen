"""Rigor & Verification Guard Helpers ported from meow-club/rsi-lab ascend-h3-ref2va.

Provides:
- Independent background npu-smi physical HBM sampler (hbm.csv)
- Strict pre/post NPU idle verification
- Full ffprobe + PCM audio sample-count & non-silent decode verification (decode_clip)
- Unified SHA-256 file descriptors for baseline/candidate provenance
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import subprocess
import threading
import time
from array import array
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def describe_file(path: Path) -> Dict[str, object]:
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def parse_950dt_snapshot(raw: str, cards: Tuple[int, ...] = tuple(range(8))) -> Dict[int, Dict[str, object]]:
    """Parse npu-smi info output for Ascend 950DT (98,304 MiB HBM cards)."""
    rows = raw.splitlines()
    stats: Dict[int, Dict[str, object]] = {}
    card_set = set(cards)
    for i, line in enumerate(rows[:-1]):
        m = re.match(r"^\|\s*(\d+)\s*\|\s*Ascend950DT\s*\|\s*(\w+)\s*\|", line)
        if not m or int(m.group(1)) not in card_set:
            continue
        cols = rows[i + 1].split("|")
        if len(cols) < 5:
            continue
        mm = re.match(r"\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*$", cols[4])
        if not mm:
            continue
        cid = int(m.group(1))
        no_proc = bool(re.search(rf"No running processes found in NPU\s+{cid}\b", raw, re.I))
        stats[cid] = {
            "health": m.group(2),
            "aicore_pct": int(mm.group(1)),
            "hbm_mb": int(mm.group(2)),
            "hbm_total_mb": int(mm.group(3)),
            "no_processes": no_proc,
        }
    return stats


def all_cards_idle(stats: Dict[int, Dict[str, object]], cards: Tuple[int, ...] = tuple(range(8))) -> bool:
    return (
        set(cards).issubset(stats.keys())
        and all(
            stats[c]["health"] == "OK" and stats[c]["aicore_pct"] == 0 and stats[c]["no_processes"]
            for c in cards
        )
    )


class PhysicalHbmMonitor:
    """5s background npu-smi CSV sampler recording true device-level peak HBM."""

    def __init__(self, out_csv: Path, cards: Tuple[int, ...] = tuple(range(8)), poll_s: float = 5.0):
        self.out_csv = out_csv
        self.cards = cards
        self.poll_s = poll_s
        self.peaks: Dict[int, int] = {}
        self.errors: List[str] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
    def start(self) -> None:
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        with self.out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(("utc", "physical_npu", "hbm_mb", "aicore_pct"))
            while not self._stop.is_set():
                try:
                    raw = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
                    stats = parse_950dt_snapshot(raw, self.cards)
                    ts = datetime.now(timezone.utc).isoformat()
                    for c in self.cards:
                        if c in stats:
                            mb = int(stats[c]["hbm_mb"])
                            w.writerow((ts, c, mb, int(stats[c]["aicore_pct"])))
                            self.peaks[c] = max(self.peaks.get(c, 0), mb)
                    f.flush()
                except Exception as exc:
                    self.errors.append(str(exc))
                self._stop.wait(self.poll_s)

    def stop(self) -> Dict[str, object]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)
        return {
            "hbm_poll_seconds": self.poll_s,
            "sampled_hbm_peak_mb": self.peaks,
            "hbm_poll_errors": self.errors,
        }


def decode_clip_strict(
    mp4_path: Path,
    *,
    expected_w: int = 1344,
    expected_h: int = 768,
    expected_fps: int = 24,
    expected_frames: int = 124,
    expected_sr: int = 32000,
    expected_ch: int = 2,
    expected_audio_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Verify MP4 frame count, geometry, FPS, non-silent audio stream, and sample count."""
    if shutil.which("ffprobe"):
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-count_frames",
                "-show_streams", "-show_format", "-of", "json", str(mp4_path),
            ],
            capture_output=True, text=True, timeout=180, check=True,
        )
        if probe.stderr.strip():
            raise ValueError(f"ffprobe decode error: {probe.stderr[:300]}")
        data = json.loads(probe.stdout)
        vs = [s for s in data["streams"] if s["codec_type"] == "video"]
        aus = [s for s in data["streams"] if s["codec_type"] == "audio"]
        if len(vs) != 1 or len(aus) != 1:
            raise ValueError(f"Expected 1 video + 1 audio stream, got {len(vs)}/{len(aus)}")
        v, a = vs[0], aus[0]
        w_i, h_i, fps_f = int(v["width"]), int(v["height"]), Fraction(v["avg_frame_rate"])
        n_frames, sr_i, ch_i = int(v["nb_read_frames"]), int(a["sample_rate"]), int(a["channels"])
        dur_s = float(data["format"]["duration"])
    else:
        import cv2
        cap = cv2.VideoCapture(str(mp4_path))
        if not cap.isOpened():
            raise ValueError(f"cv2 failed to open {mp4_path}")
        w_i = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_i = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_f = Fraction(round(float(cap.get(cv2.CAP_PROP_FPS))))
        n_frames = 0
        while cap.read()[0]:
            n_frames += 1
        cap.release()
        info = subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(mp4_path)],
            capture_output=True, text=True, timeout=60,
        ).stderr
        dm = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", info)
        dur_s = (int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))) if dm else 0.0
        am = re.search(r"Stream #.*Audio:.*?,\s*(\d+)\s*Hz,\s*(stereo|mono|\d+\s*channels)", info)
        if not am:
            raise ValueError(f"No audio stream found in {mp4_path}: {info[:300]}")
        sr_i = int(am.group(1))
        ch_tok = am.group(2)
        ch_i = 2 if ch_tok == "stereo" else (1 if ch_tok == "mono" else int(re.match(r"\d+", ch_tok).group(0)))
    shape = (w_i, h_i, fps_f, n_frames, sr_i, ch_i)
    if shape != (expected_w, expected_h, expected_fps, expected_frames, expected_sr, expected_ch):
        raise ValueError(f"Unexpected media shape: {shape}")
    pcm = subprocess.check_output(
        [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(mp4_path),
            "-map", "0:a:0", "-c:a", "pcm_s16le", "-f", "s16le", "-",
        ],
        timeout=120,
    )
    samples = array("h", pcm)
    frames_per_ch, rem = divmod(len(samples), expected_ch)
    if rem or frames_per_ch <= 0 or not any(samples):
        raise ValueError(f"Invalid or silent audio: {frames_per_ch} samples/ch (rem={rem})")
    if expected_audio_samples is not None and frames_per_ch != expected_audio_samples:
        raise ValueError(f"Audio sample count mismatch: {frames_per_ch} != {expected_audio_samples}")
    return {
        "width": w_i, "height": h_i,
        "fps": str(fps_f),
        "decoded_frames": n_frames,
        "audio_hz": sr_i, "audio_channels": ch_i,
        "decoded_samples_per_channel": frames_per_ch,
        "container_seconds": dur_s,
        "file": describe_file(mp4_path),
    }
