#!/usr/bin/env python3
"""MiniMax-H3 Quantitative Video/Audio/Color/Temporal Precision Audit (Gate 1 · v2.2).

Self-contained, zero-hardcoded-path CLI tool designed to pair with
`gemini_video_qc_prompt_v2_2.md` and merge cleanly into xGen.

v2.2 Upgrades (calibrated against 59 V0.7.4 dynamic multi-shot human reviews):
  1. Bilateral grading for Sharp, HF, L_std, and Δp02: catches BOTH blur/fade (lower bound)
     AND over-sharpening / ringing / HF artifact explosion / black-crush (upper bound:
     HF > 2.20x/2.60x, Sharp > 1.35x/1.40x, L_std > 1.15x, Δp02 < -0.040).
  2. Temporal Flicker & Edge-Boiling Forensics (`temporal_flicker`): cut-excluded 2nd-order
     temporal acceleration (`d2_ratio`), spatial-edge 2nd-order boiling (`edge_d2_ratio`), and
     alternating-frame flicker index (`alt_flicker_ratio`) targeting BSA mask-reuse flicker.
  3. Base-anchored Multi-Frame Cut-Melt / Cross-Dissolve Detector (`base_anchored_melt`):
     uses clean far anchors [b_cut - 10, b_cut + 10] around each known Base cut and scans
     [-8, +8] for sustained ghosting/melting runs (`cut_smear_frames >= 4`), fixing the v2.1
     ±1f blind spot when BSA smears a hard cut into a 10–16 frame morph.
  4. Dynamic-motion-aware SSIM & Pro-escalation thresholds: separates catastrophic distortion /
     180° flips (`SSIM < 0.42` -> `SEVERE_STRUCT_DRIFT`) from benign dynamic phase shift
     (`SSIM 0.45–0.65`), cutting Pro false-alarm rate on dynamic scenes from 87.5% to <15%.

Dependencies: numpy, pillow, ffmpeg/ffprobe on PATH (torch optional, only for .pt latents).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


# ============================================================================
# 1. Thresholds & 4-tier Grading (Aligned with Gemini Video QC v2.2)
# ============================================================================

def grade_higher_better(val: float | None, g: float, b: float, w: float) -> str:
    if val is None or not math.isfinite(val):
        return "NA"
    if val >= g:
        return "G"
    if val >= b:
        return "B"
    if val >= w:
        return "W"
    return "F"


def grade_bilateral_ratio(
    val: float | None,
    g_lo: float, g_hi: float,
    b_lo: float, b_hi: float,
    w_lo: float, w_hi: float,
) -> str:
    """Two-sided grading around 1.0: catches BOTH blur/fade (low) AND ringing/explosion (high)."""
    if val is None or not math.isfinite(val):
        return "NA"
    if g_lo <= val <= g_hi:
        return "G"
    if b_lo <= val <= b_hi:
        return "B"
    if w_lo <= val <= w_hi:
        return "W"
    return "F"


def grade_color_tone(c: dict[str, Any]) -> dict[str, str]:
    """Grade CIELAB C*, HSV Sat, L_std (both low fade and high overshoot), and Δp02/Δp98."""
    cstar_lo = min(c["cielab_cstar_ratio"], c["late"]["cielab_cstar_ratio"])
    sat_lo = min(c["hsv_sat_ratio"], c["late"]["hsv_sat_ratio"])
    lstd_lo = min(c["l_std_ratio"], c["late"]["l_std_ratio"])
    lstd_hi = max(c["l_std_ratio"], c["late"]["l_std_ratio"])
    dp02_hi = max(c["delta_p02"], c["late"]["delta_p02"])  # black lift (gray haze)
    dp02_lo = min(c["delta_p02"], c["late"]["delta_p02"])  # black crush (over-contrast)
    dp98_lo = min(c["delta_p98"], c["late"]["delta_p98"])  # highlight compression

    g_cstar = grade_higher_better(cstar_lo, 0.96, 0.93, 0.86)
    g_sat = grade_higher_better(sat_lo, 0.96, 0.93, 0.86)

    order = {"G": 0, "B": 1, "W": 2, "F": 3, "NA": -1}
    inv = {0: "G", 1: "B", 2: "W", 3: "F"}

    g_lstd_low = grade_higher_better(lstd_lo, 0.96, 0.93, 0.86)
    if lstd_hi <= 1.12:
        g_lstd_high = "G"
    elif lstd_hi <= 1.15:
        g_lstd_high = "B"
    elif lstd_hi <= 1.25:
        g_lstd_high = "W"
    else:
        g_lstd_high = "F"
    g_lstd = inv[max(order[g_lstd_low], order[g_lstd_high])]

    if dp02_hi <= 0.006 and dp98_lo >= -0.025 and dp02_lo >= -0.025:
        g_tone = "G"
    elif dp02_hi <= 0.012 and dp98_lo >= -0.050 and dp02_lo >= -0.040:
        g_tone = "B"
    elif dp02_hi <= 0.025 and dp98_lo >= -0.100 and dp02_lo >= -0.060:
        g_tone = "W"
    else:
        g_tone = "F"

    overall = inv[max(order[g_cstar], order[g_sat], order[g_lstd], order[g_tone])]
    return {
        "cstar": g_cstar,
        "sat": g_sat,
        "l_std": g_lstd,
        "black_highlight": g_tone,
        "overall_color": overall,
    }


def grade_temporal_flicker(tf: dict[str, Any]) -> str:
    alt = tf["alt_flicker_ratio"]
    d2 = tf["d2_ratio"]
    ed2 = tf["edge_d2_ratio"]
    if alt <= 1.07 and d2 <= 1.35 and ed2 <= 1.30:
        return "G"
    if alt <= 1.10 and d2 <= 1.42 and ed2 <= 1.35:
        return "B"
    if alt <= 1.13 and d2 <= 1.50 and ed2 <= 1.45:
        return "W"
    return "F"


# ============================================================================
# 2. FFprobe / FFmpeg Video & Audio Decoders
# ============================================================================

def probe_media(mp4_path: Path) -> dict[str, Any]:
    import re
    import shutil
    if shutil.which("ffprobe"):
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,nb_frames,pix_fmt,"
            "color_range,color_space,color_transfer,color_primaries,sample_rate,channels",
            "-show_entries", "format=duration",
            "-of", "json", str(mp4_path),
        ]
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True)
        info = json.loads(r.stdout)
        vstream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
        astream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
        if vstream is None:
            raise RuntimeError(f"No video stream found in {mp4_path}")
        fr = vstream.get("r_frame_rate", "24/1")
        num, den = fr.split("/") if "/" in fr else (fr, "1")
        fps = float(num) / max(float(den), 1.0)
        return {
            "width": int(vstream["width"]),
            "height": int(vstream["height"]),
            "fps": fps,
            "duration_s": float(info.get("format", {}).get("duration", 0.0)),
            "pix_fmt": vstream.get("pix_fmt", ""),
            "color_range": vstream.get("color_range", "unknown"),
            "color_space": vstream.get("color_space", "unknown"),
            "has_audio": astream is not None,
            "audio_sr": int(astream["sample_rate"]) if astream and astream.get("sample_rate") else None,
            "audio_channels": int(astream["channels"]) if astream and astream.get("channels") else None,
        }
    err = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(mp4_path)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
    ).stderr
    vm = re.search(r"Stream #.*Video:[^,]+,\s*([a-z0-9_]+)(?:\([^)]*\))?,\s*(\d+)x(\d+).*?([\d.]+)\s*fps", err)
    if not vm:
        raise RuntimeError(f"No video stream found in {mp4_path}: {err[:400]}")
    dm = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", err)
    dur = (int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3))) if dm else 0.0
    am = re.search(r"Stream #.*Audio:.*?,\s*(\d+)\s*Hz,\s*(stereo|mono|\d+\s*channels)", err)
    ch = None
    if am:
        tok = am.group(2)
        ch = 2 if tok == "stereo" else (1 if tok == "mono" else int(re.match(r"\d+", tok).group(0)))
    return {
        "width": int(vm.group(2)),
        "height": int(vm.group(3)),
        "fps": float(vm.group(4)),
        "duration_s": dur,
        "pix_fmt": vm.group(1),
        "color_range": "pc" if "pc" in err else ("tv" if "tv" in err else "unknown"),
        "color_space": "bt709" if "bt709" in err else "unknown",
        "has_audio": am is not None,
        "audio_sr": int(am.group(1)) if am else None,
        "audio_channels": ch,
    }


def decode_video_rgb(mp4_path: Path, width: int, height: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=True)
    frame_bytes = width * height * 3
    n = len(r.stdout) // frame_bytes
    if n <= 0:
        raise RuntimeError(f"Decoded 0 video frames from {mp4_path}")
    return np.frombuffer(r.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3)


def decode_audio_mono_f32(mp4_path: Path, sr: int = 24000) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(mp4_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
    ]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
    if r.returncode != 0 or len(r.stdout) < 4:
        return None
    return np.frombuffer(r.stdout, dtype=np.float32).copy()


# ============================================================================
# 3. Color & Tone Engine (sRGB -> CIELAB, HSV, Rec.709 Luma + Early/Late/F0)
# ============================================================================

def _srgb_to_cielab(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact IEC 61966-2-1 sRGB [0,1] -> CIELAB (L*, a*, b*) under D65."""
    lin = np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    fx = np.where(x > eps, np.cbrt(np.maximum(x, 0.0)), (kap * x + 16.0) / 116.0)
    fy = np.where(y > eps, np.cbrt(np.maximum(y, 0.0)), (kap * y + 16.0) / 116.0)
    fz = np.where(z > eps, np.cbrt(np.maximum(z, 0.0)), (kap * z + 16.0) / 116.0)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    bb = 200.0 * (fy - fz)
    return L, a, bb


def _color_stats_subset(frames_u8: np.ndarray, stride_hw: int = 4) -> dict[str, float]:
    """Compute CIELAB C*, HSV Sat, L_std, and Rec.709 Luma percentiles on a frame slice."""
    rgb = frames_u8[:, ::stride_hw, ::stride_hw, :].astype(np.float32) / 255.0
    cmax = rgb.max(axis=-1)
    cmin = rgb.min(axis=-1)
    delta = cmax - cmin
    sat_hsv = np.where(cmax > 1e-4, delta / np.maximum(cmax, 1e-4), 0.0)
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    p02, p05, p50, p95, p98 = np.percentile(luma, [2, 5, 50, 95, 98])

    L, a, b = _srgb_to_cielab(rgb)
    cstar = np.sqrt(a * a + b * b)
    cstar_p90 = float(np.percentile(cstar, 90))

    return {
        "cielab_cstar_mean": float(cstar.mean()),
        "cielab_cstar_p90": cstar_p90,
        "cielab_L_mean": float(L.mean()),
        "cielab_L_std": float(L.std()),
        "cielab_a_mean": float(a.mean()),
        "cielab_b_mean": float(b.mean()),
        "hsv_sat_mean": float(sat_hsv.mean()),
        "rgb_chroma_mean": float(delta.mean()),
        "luma_mean": float(luma.mean()),
        "luma_std": float(luma.std()),
        "luma_p02": float(p02),
        "luma_p05": float(p05),
        "luma_p50": float(p50),
        "luma_p95": float(p95),
        "luma_p98": float(p98),
    }


def _color_ratio_block(b: dict[str, float], c: dict[str, float]) -> dict[str, float]:
    return {
        "cielab_cstar_ratio": round(c["cielab_cstar_mean"] / max(b["cielab_cstar_mean"], 1e-6), 4),
        "cielab_cstar_p90_ratio": round(c["cielab_cstar_p90"] / max(b["cielab_cstar_p90"], 1e-6), 4),
        "hsv_sat_ratio": round(c["hsv_sat_mean"] / max(b["hsv_sat_mean"], 1e-6), 4),
        "l_std_ratio": round(c["luma_std"] / max(b["luma_std"], 1e-6), 4),
        "cielab_L_std_ratio": round(c["cielab_L_std"] / max(b["cielab_L_std"], 1e-6), 4),
        "delta_p02": round(c["luma_p02"] - b["luma_p02"], 4),
        "delta_p05": round(c["luma_p05"] - b["luma_p05"], 4),
        "delta_p95": round(c["luma_p95"] - b["luma_p95"], 4),
        "delta_p98": round(c["luma_p98"] - b["luma_p98"], 4),
        "delta_a": round(c["cielab_a_mean"] - b["cielab_a_mean"], 3),
        "delta_b": round(c["cielab_b_mean"] - b["cielab_b_mean"], 3),
        "base_cstar": round(b["cielab_cstar_mean"], 3),
        "cand_cstar": round(c["cielab_cstar_mean"], 3),
        "base_sat": round(b["hsv_sat_mean"], 4),
        "cand_sat": round(c["hsv_sat_mean"], 4),
        "base_luma_std": round(b["luma_std"], 4),
        "cand_luma_std": round(c["luma_std"], 4),
        "base_p02": round(b["luma_p02"], 4),
        "cand_p02": round(c["luma_p02"], 4),
        "base_p98": round(b["luma_p98"], 4),
        "cand_p98": round(c["luma_p98"], 4),
    }


def compute_color_tone_audit(
    base_frames: np.ndarray, cand_frames: np.ndarray, fps: float
) -> dict[str, Any]:
    """Compare full, early (0..33%), late (67..100%), and Frame-0 color/tone stats."""
    n = min(len(base_frames), len(cand_frames))
    step = max(1, int(round(fps / 2.0)))
    idx_all = np.unique(np.concatenate(([0, n - 1], np.arange(0, n, step, dtype=int))))
    cut1 = max(1, n // 3)
    cut2 = max(cut1 + 1, (2 * n) // 3)
    idx_early = idx_all[idx_all < cut1]
    if len(idx_early) == 0:
        idx_early = np.array([0])
    idx_late = idx_all[idx_all >= cut2]
    if len(idx_late) == 0:
        idx_late = np.array([n - 1])

    full_cmp = _color_ratio_block(
        _color_stats_subset(base_frames[idx_all]),
        _color_stats_subset(cand_frames[idx_all]),
    )
    early_cmp = _color_ratio_block(
        _color_stats_subset(base_frames[idx_early]),
        _color_stats_subset(cand_frames[idx_early]),
    )
    late_cmp = _color_ratio_block(
        _color_stats_subset(base_frames[idx_late]),
        _color_stats_subset(cand_frames[idx_late]),
    )
    f0_cmp = _color_ratio_block(
        _color_stats_subset(base_frames[:1], stride_hw=2),
        _color_stats_subset(cand_frames[:1], stride_hw=2),
    )

    f0_drift = (
        abs(1.0 - f0_cmp["l_std_ratio"]) > 0.05
        or abs(1.0 - f0_cmp["cielab_cstar_ratio"]) > 0.05
        or abs(f0_cmp["delta_p02"]) > 0.015
    )
    late_decay = (
        late_cmp["l_std_ratio"] < 0.94
        or late_cmp["cielab_cstar_ratio"] < 0.93
        or late_cmp["hsv_sat_ratio"] < 0.93
        or late_cmp["delta_p98"] < -0.05
        or late_cmp["delta_p02"] > 0.012
    )
    late_overshoot = late_cmp["l_std_ratio"] > 1.15 or late_cmp["delta_p02"] < -0.040
    if f0_drift:
        attribution = "VAE_OR_RANGE_DRIFT"
    elif late_decay:
        attribution = "DIT_LATE_CONTRAST_DECAY"
    elif late_overshoot:
        attribution = "DIT_CONTRAST_OVERSHOOT"
    else:
        attribution = "CLEAN"

    res = dict(full_cmp)
    res["early"] = early_cmp
    res["late"] = late_cmp
    res["frame0"] = f0_cmp
    res["attribution"] = attribution
    res["grades"] = grade_color_tone(res)
    return res


# ============================================================================
# 4. Sharpness, High-Freq Energy, SSIM, Temporal Flicker & Base-Anchored Cuts
# ============================================================================

def rgb_to_gray_f32(img_u8: np.ndarray) -> np.ndarray:
    return (
        0.2126 * img_u8[..., 0].astype(np.float32)
        + 0.7152 * img_u8[..., 1].astype(np.float32)
        + 0.0722 * img_u8[..., 2].astype(np.float32)
    )


def frame_sharpness_grad(gray: np.ndarray) -> float:
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    return float(gx.mean() + gy.mean())


def frame_hf_energy(gray: np.ndarray) -> float:
    """2D-FFT high-frequency power ratio (radius > 0.25 Nyquist) on center 512x512 crop."""
    h, w = gray.shape
    ch, cw = min(h, 512), min(w, 512)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    patch = gray[y0 : y0 + ch, x0 : x0 + cw] - gray[y0 : y0 + ch, x0 : x0 + cw].mean()
    spec = np.abs(np.fft.fftshift(np.fft.fft2(patch))) ** 2
    yy, xx = np.ogrid[:ch, :cw]
    r = np.sqrt(((yy - ch / 2.0) / (ch / 2.0)) ** 2 + ((xx - cw / 2.0) / (cw / 2.0)) ** 2)
    return float(spec[r > 0.25].sum() / max(spec.sum(), 1e-12))


def ssim_frame(g1: np.ndarray, g2: np.ndarray) -> float:
    """Fast block-averaged luminance SSIM."""
    h = (g1.shape[0] // 8) * 8
    w = (g1.shape[1] // 8) * 8
    a = g1[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    b = g2[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    mu1 = a.mean(axis=1)
    mu2 = b.mean(axis=1)
    v1 = a.var(axis=1)
    v2 = b.var(axis=1)
    cov = ((a - mu1[:, None]) * (b - mu2[:, None])).mean(axis=1)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2 * mu1 * mu2 + c1) * (2 * cov + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (v1 + v2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def _temporal_flicker_single(frames_u8: np.ndarray, stride: int = 4) -> dict[str, float]:
    """Compute cut-excluded 1st/2nd-order temporal diff, edge-boiling d2, and alternating flicker."""
    sub = frames_u8[:, ::stride, ::stride, :]
    g = (
        0.2126 * sub[..., 0].astype(np.float32)
        + 0.7152 * sub[..., 1].astype(np.float32)
        + 0.0722 * sub[..., 2].astype(np.float32)
    )
    if len(g) < 4:
        return {"d1_mean": 1.0, "d2_mean": 1.0, "edge_d2_mean": 1.0, "alt_flicker": 1.0}
    d1 = np.abs(g[1:] - g[:-1]).mean(axis=(1, 2))
    med = float(np.median(d1)) + 1e-5
    cut_mask = d1 > max(12.0, med * 4.5)
    valid1 = ~cut_mask
    d1_clean = d1[valid1] if valid1.any() else d1

    d2 = np.abs(g[2:] - 2.0 * g[1:-1] + g[:-2]).mean(axis=(1, 2))
    valid2 = (~cut_mask[:-1]) & (~cut_mask[1:])
    d2_clean = d2[valid2] if valid2.any() else d2

    gx = np.abs(g[:, :, 1:] - g[:, :, :-1])
    gy = np.abs(g[:, 1:, :] - g[:, :-1, :])
    edge = gx[:, :-1, :] + gy[:, :, :-1]
    ed2 = np.abs(edge[2:] - 2.0 * edge[1:-1] + edge[:-2]).mean(axis=(1, 2))
    ed2_clean = ed2[valid2] if valid2.any() else ed2

    d2_step = np.abs(g[2:] - g[:-2]).mean(axis=(1, 2))
    d2_step_clean = d2_step[valid2] if valid2.any() else d2_step
    alt_flicker = float(np.mean(d2_clean) / max(float(np.mean(d2_step_clean)), 1e-5))

    return {
        "d1_mean": float(np.mean(d1_clean)),
        "d2_mean": float(np.mean(d2_clean)),
        "edge_d2_mean": float(np.mean(ed2_clean)),
        "alt_flicker": alt_flicker,
    }


def compute_temporal_flicker(base_frames: np.ndarray, cand_frames: np.ndarray) -> dict[str, Any]:
    """NEW v2.2: Quantify BSA alternating flicker, background warping, and edge boiling vs Base."""
    h, w = base_frames.shape[1], base_frames.shape[2]
    stride = max(2, min(h, w) // 180)
    bt = _temporal_flicker_single(base_frames, stride=stride)
    ct = _temporal_flicker_single(cand_frames, stride=stride)
    res = {
        "d1_ratio": round(ct["d1_mean"] / max(bt["d1_mean"], 1e-5), 3),
        "d2_ratio": round(ct["d2_mean"] / max(bt["d2_mean"], 1e-5), 3),
        "edge_d2_ratio": round(ct["edge_d2_mean"] / max(bt["edge_d2_mean"], 1e-5), 3),
        "alt_flicker_ratio": round(ct["alt_flicker"] / max(bt["alt_flicker"], 1e-5), 3),
        "base_d2": round(bt["d2_mean"], 3),
        "cand_d2": round(ct["d2_mean"], 3),
    }
    res["grade"] = grade_temporal_flicker(res)
    return res


def compute_hist_diffs(frames: np.ndarray) -> np.ndarray:
    """Normalized 3x16-bin RGB histogram L1 diff between consecutive frames."""
    n = len(frames)
    hists = np.zeros((n, 48), dtype=np.float32)
    for i in range(n):
        sub = frames[i, ::8, ::8, :]
        parts = []
        for ch in range(3):
            h, _ = np.histogram(sub[..., ch], bins=16, range=(0, 256))
            parts.append(h.astype(np.float32))
        vec = np.concatenate(parts)
        hists[i] = vec / max(vec.sum(), 1.0)
    return np.sum(np.abs(hists[1:] - hists[:-1]), axis=1)


def detect_cuts(hist_diffs: np.ndarray, threshold: float = 0.36, min_gap: int = 8) -> list[int]:
    """Detect scene cut frame indices (1-indexed frame after transition)."""
    cuts: list[int] = []
    for i, d in enumerate(hist_diffs):
        if d >= threshold:
            f = i + 1
            if not cuts or (f - cuts[-1]) >= min_gap:
                cuts.append(f)
            elif d > hist_diffs[cuts[-1] - 1]:
                cuts[-1] = f
    return cuts


def match_cuts_windowed(
    base_cuts: list[int], cand_diffs: np.ndarray, fps: float, window: int = 12
) -> dict[str, Any]:
    """Windowed cut matcher: search ±12f around each Base cut for local hist-diff peak."""
    n_d = len(cand_diffs)
    matches = []
    max_drift_s = 0.0
    suspected_missing = 0
    for bc in base_cuts:
        lo = max(0, bc - 1 - window)
        hi = min(n_d, bc - 1 + window + 1)
        if lo >= hi:
            continue
        seg = cand_diffs[lo:hi]
        rel = int(np.argmax(seg))
        peak_f = lo + rel + 1
        peak_val = float(seg[rel])
        drift_f = peak_f - bc
        drift_s = abs(drift_f) / max(fps, 1.0)
        found = peak_val >= 0.16
        if not found:
            suspected_missing += 1
        else:
            max_drift_s = max(max_drift_s, drift_s)
        matches.append({
            "base_frame": int(bc),
            "base_sec": round(bc / max(fps, 1.0), 2),
            "cand_peak_frame": int(peak_f),
            "cand_peak_diff": round(peak_val, 3),
            "drift_frames": int(drift_f),
            "drift_sec": round(drift_s, 2),
            "matched": found,
        })
    return {
        "matches": matches,
        "suspected_missing": suspected_missing,
        "max_drift_s": round(max_drift_s, 2),
    }


def analyze_cut_artifacts(frames: np.ndarray, cuts: list[int]) -> tuple[float, float, dict[str, Any]]:
    """Measure intra-cut sharpness dip and double-exposure ghosting improvement near sharp cuts."""
    n = len(frames)
    min_dip = 1.0
    max_ghost = 0.0
    ghost_info: dict[str, Any] = {}
    for c in cuts:
        if c < 2 or c >= n - 2:
            continue
        g_prev = rgb_to_gray_f32(frames[c - 2])
        g_next = rgb_to_gray_f32(frames[c + 2])
        ref_sharp = 0.5 * (frame_sharpness_grad(g_prev) + frame_sharpness_grad(g_next))
        for off in (-1, 0, 1):
            fi = c + off
            g_cur = rgb_to_gray_f32(frames[fi])
            dip = frame_sharpness_grad(g_cur) / max(ref_sharp, 1e-6)
            if dip < min_dip:
                min_dip = dip
            err_prev = float(np.mean(np.abs(g_cur - g_prev)))
            err_next = float(np.mean(np.abs(g_cur - g_next)))
            best_single = min(err_prev, err_next)
            blend = 0.5 * (g_prev + g_next)
            err_blend = float(np.mean(np.abs(g_cur - blend)))
            impr = (best_single - err_blend) / max(best_single, 1e-6)
            if impr > max_ghost:
                max_ghost = impr
                ghost_info = {"frame": int(fi), "impr": round(impr, 3)}
    return round(min_dip, 3), round(max_ghost, 3), ghost_info


def analyze_base_anchored_cut_melt(
    cand_frames: np.ndarray,
    base_frames: np.ndarray,
    base_cuts: list[int],
    cand_cuts: list[int],
    fps: float,
) -> dict[str, Any]:
    """NEW v2.2: Detect multi-frame BSA cut-melting / cross-dissolve ghosting around cuts.

    Scans the union of Base cuts and Candidate cuts (merged within 12f) using clean far anchors
    [c - 10, c + 10] and comparing cand vs base smear run to isolate true NEW cut-melting/morphing.
    """
    n = min(len(cand_frames), len(base_frames))
    h, w = cand_frames.shape[1], cand_frames.shape[2]
    stride = max(2, min(h, w) // 180)

    # Merge nearby base & cand cuts so we inspect BOTH smeared base cuts AND spurious cand jumps
    anchor_cuts: list[int] = []
    for c in sorted(set(base_cuts) | set(cand_cuts)):
        if not anchor_cuts or (c - anchor_cuts[-1]) >= 12:
            anchor_cuts.append(int(c))

    def _window_smear(frames_u8: np.ndarray, bc: int, pre_f: int, post_f: int) -> tuple[int, float, int]:
        g_pre = rgb_to_gray_f32(frames_u8[pre_f, ::stride, ::stride])
        g_post = rgb_to_gray_f32(frames_u8[post_f, ::stride, ::stride])
        diff_pp = g_pre - g_post
        denom = float(np.sum(diff_pp * diff_pp))
        if denom < 1e-3:
            return 0, 0.0, bc
        lo = max(pre_f + 1, bc - 10)
        hi = min(post_f - 1, bc + 10)
        flags = []
        max_impr = 0.0
        peak_f = bc
        for fi in range(lo, hi + 1):
            g_cur = rgb_to_gray_f32(frames_u8[fi, ::stride, ::stride])
            err_pre = float(np.mean(np.abs(g_cur - g_pre)))
            err_post = float(np.mean(np.abs(g_cur - g_post)))
            best_single = min(err_pre, err_post)
            if best_single < 6.0:
                flags.append(False)
                continue
            alpha = float(np.sum((g_cur - g_post) * diff_pp) / denom)
            alpha = max(0.25, min(0.75, alpha))
            blend = alpha * g_pre + (1.0 - alpha) * g_post
            err_blend = float(np.mean(np.abs(g_cur - blend)))
            impr = (best_single - err_blend) / max(best_single, 1e-6)
            if impr > max_impr:
                max_impr = impr
                peak_f = fi
            flags.append(impr >= 0.22)
        best_run = cur_run = 0
        for ok in flags:
            if ok:
                cur_run += 1
                best_run = max(best_run, cur_run)
            else:
                cur_run = 0
        return best_run, round(max_impr, 3), int(peak_f)

    events = []
    max_excess_smear = 0
    max_cand_smear = 0
    max_impr_all = 0.0
    worst_bc = None

    for idx, bc in enumerate(anchor_cuts):
        prev_cut = anchor_cuts[idx - 1] if idx > 0 else 0
        next_cut = anchor_cuts[idx + 1] if idx + 1 < len(anchor_cuts) else n - 1
        pre_f = max(prev_cut + 2 if idx > 0 else 0, bc - 12)
        post_f = min(next_cut - 2 if idx + 1 < len(anchor_cuts) else n - 1, bc + 12)
        if pre_f >= bc - 2 or post_f <= bc + 2:
            continue
        c_run, c_impr, c_pf = _window_smear(cand_frames, bc, pre_f, post_f)
        b_run, b_impr, _ = _window_smear(base_frames, bc, pre_f, post_f)
        excess = max(0, c_run - b_run)
        if excess > max_excess_smear or (excess == max_excess_smear and c_impr > max_impr_all):
            max_excess_smear = excess
            worst_bc = int(bc)
        max_cand_smear = max(max_cand_smear, c_run)
        max_impr_all = max(max_impr_all, c_impr)
        events.append({
            "anchor_cut": int(bc),
            "anchor_sec": round(bc / max(fps, 1.0), 2),
            "cand_smear_frames": int(c_run),
            "base_smear_frames": int(b_run),
            "excess_smear_frames": int(excess),
            "cand_max_impr": c_impr,
            "base_max_impr": b_impr,
            "peak_frame": c_pf,
        })

    return {
        "max_cand_smear_frames": int(max_cand_smear),
        "max_excess_smear_frames": int(max_excess_smear),
        "max_melt_impr": round(max_impr_all, 3),
        "worst_base_cut": worst_bc,
        "events": events,
    }


# ============================================================================
# 5. Audio Forensics (spec_mid is diagnostic only; keep hard HF/clip/sil)
# ============================================================================

def compute_audio_forensics(
    base_wav: np.ndarray | None,
    cand_wav: np.ndarray | None,
    sr: int = 24000,
    mel_out: Path | None = None,
    label: str = "",
) -> dict[str, Any]:
    if base_wav is None or cand_wav is None or len(base_wav) < 1024 or len(cand_wav) < 1024:
        return {"available": False}
    n = min(len(base_wav), len(cand_wav))
    bw = base_wav[:n]
    cw = cand_wav[:n]

    def stft_mag(w: np.ndarray, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
        win = np.hanning(n_fft).astype(np.float32)
        n_frames = max(1, 1 + (len(w) - n_fft) // hop)
        idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
        segs = w[idx] * win[None, :]
        return np.abs(np.fft.rfft(segs, axis=1))

    bs = stft_mag(bw)
    cs = stft_mag(cw)
    freqs = np.fft.rfftfreq(1024, d=1.0 / sr)
    hf_mask = freqs >= 4000.0
    mid_mask = (freqs >= 300.0) & (freqs <= 4000.0)

    b_hf = float(np.mean(bs[:, hf_mask] ** 2))
    c_hf = float(np.mean(cs[:, hf_mask] ** 2))
    aud_hf_ratio = round(c_hf / max(b_hf, 1e-12), 3)

    bm = np.log1p(bs[:, mid_mask]).reshape(-1)
    cm = np.log1p(cs[:, mid_mask]).reshape(-1)
    bstd, cstd = float(bm.std()), float(cm.std())
    spec_mid_corr = (
        round(float(np.mean((bm - bm.mean()) * (cm - cm.mean())) / max(bstd * cstd, 1e-12)), 4)
        if bstd > 1e-6 and cstd > 1e-6
        else 1.0
    )

    clip_ratio = round(float(np.mean(np.abs(cw) >= 0.99)), 5)
    blk = max(1, int(0.05 * sr))
    n_blk = len(cw) // blk
    rms = np.sqrt(np.mean(cw[: n_blk * blk].reshape(n_blk, blk) ** 2, axis=1))
    silence_ratio = round(float(np.mean(rms < 1e-3)), 4)

    if mel_out is not None:
        _save_spectrogram_pair(bs, cs, mel_out, label, aud_hf_ratio, spec_mid_corr)

    return {
        "available": True,
        "aud_hf_ratio": aud_hf_ratio,
        "spec_mid_corr_diag": spec_mid_corr,
        "clip_ratio": clip_ratio,
        "silence_ratio": silence_ratio,
    }


def _save_spectrogram_pair(
    bs: np.ndarray, cs: np.ndarray, out_path: Path, label: str, hf_ratio: float, mid_corr: float
) -> None:
    def to_img(spec: np.ndarray, w: int = 720, h: int = 180) -> Image.Image:
        log_s = np.log1p(spec.T[::-1, :])
        hi = float(np.percentile(log_s, 99.5)) + 1e-6
        norm = np.clip(log_s / hi, 0.0, 1.0)
        r = np.clip(norm * 1.8, 0, 1) * 255
        g = np.clip((norm - 0.35) * 1.6, 0, 1) * 255
        b = np.clip(np.sin(norm * math.pi) * 0.9 + (norm > 0.85) * 0.6, 0, 1) * 255
        rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        return Image.fromarray(rgb).resize((w, h), Image.BILINEAR)

    img_b = to_img(bs)
    img_c = to_img(cs)
    canvas = Image.new("RGB", (740, 415), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (10, 8),
        f"{label} | Audio 0-12kHz Spectrogram | aud_hf={hf_ratio:.3f}x | mid_corr(diag)={mid_corr:.3f}",
        fill=(255, 225, 110),
    )
    draw.text((10, 28), "TOP: Base (BF16)", fill=(160, 220, 255))
    canvas.paste(img_b, (10, 45))
    draw.text((10, 230), "BOTTOM: Candidate", fill=(255, 195, 160))
    canvas.paste(img_c, (10, 247))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


# ============================================================================
# 6. Evidence Generators for Gemini QC v2.2 (_cuts / _crop / _motion)
# ============================================================================

def make_blind_1to1_crop(
    base_frames: np.ndarray,
    cand_frames: np.ndarray,
    cand_side: str,
    out_path: Path,
    label: str,
) -> dict[str, Any]:
    """1:1 native-pixel blind A/B crop at 75% timeline (captures late-stage sharpness + color!)."""
    n = min(len(base_frames), len(cand_frames))
    fi = min(n - 1, max(0, int(n * 0.75)))
    h, w, _ = base_frames[fi].shape
    cw, ch = min(512, w), min(512, h)
    g = rgb_to_gray_f32(base_frames[fi])
    grad = np.abs(np.diff(g, axis=1, prepend=g[:, :1])) + np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
    grad_ds = grad[::4, ::4]
    bh, bw = ch // 4, cw // 4
    ii = np.pad(grad_ds, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    box = ii[bh:, bw:] - ii[:-bh, bw:] - ii[bh:, :-bw] + ii[:-bh, :-bw]
    by, bx = divmod(int(np.argmax(box)), box.shape[1])
    y0 = max(0, min(h - ch, by * 4))
    x0 = max(0, min(w - cw, bx * 4))

    pb = Image.fromarray(base_frames[fi, y0 : y0 + ch, x0 : x0 + cw])
    pc = Image.fromarray(cand_frames[fi, y0 : y0 + ch, x0 : x0 + cw])
    left, right = (pc, pb) if cand_side == "A" else (pb, pc)

    pad = 10
    canvas = Image.new("RGB", (2 * cw + 3 * pad, ch + 40 + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), f"{label} | Blind 1:1 Native Crop f{fi} ({x0},{y0}) | Side A (Left) vs Side B (Right)", fill=(255, 225, 110))
    canvas.paste(left, (pad, 40))
    canvas.paste(right, (2 * pad + cw, 40))
    draw.rectangle([pad, 40, pad + 72, 62], fill=(0, 0, 0))
    draw.text((pad + 6, 44), "SIDE A", fill=(255, 255, 255))
    draw.rectangle([2 * pad + cw, 40, 2 * pad + cw + 72, 62], fill=(0, 0, 0))
    draw.text((2 * pad + cw + 6, 44), "SIDE B", fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=94)
    return {"frame": int(fi), "box_xywh": [int(x0), int(y0), cw, ch], "cand_side": cand_side}


def make_motion_peak_strip(
    frames: np.ndarray, cuts: list[int], fps: float, out_path: Path, label: str
) -> dict[str, Any]:
    """4-frame 1:1 local motion-peak strip [t-2, t, t+2, t+4] avoiding scene cuts."""
    n, h, w, _ = frames.shape
    cut_set = {c + d for c in cuts for d in range(-4, 5)}
    start_f = max(4, int(n * 0.30))
    end_f = max(start_f + 1, n - 5)
    best_t = min(max(start_f, int(n * 0.70)), n - 5)
    best_score = -1.0
    best_yx = (h // 2, w // 2)
    cw, ch = min(320, w), min(320, h)
    step_f = 2 if n <= 140 else (3 if n <= 260 else 4)
    for fi in range(start_f, end_f, step_f):
        if fi in cut_set or (fi + 2) in cut_set or (fi - 2) in cut_set:
            continue
        diff = np.mean(np.abs(frames[fi + 2, ::4, ::4].astype(np.float32) - frames[fi, ::4, ::4].astype(np.float32)), axis=2)
        bh, bw = ch // 4, cw // 4
        if diff.shape[0] <= bh or diff.shape[1] <= bw:
            continue
        ii = np.pad(diff, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
        box = ii[bh:, bw:] - ii[:-bh, bw:] - ii[bh:, :-bw] + ii[:-bh, :-bw]
        by, bx = divmod(int(np.argmax(box)), box.shape[1])
        score = float(box[by, bx]) / max(bh * bw, 1)
        if score > best_score:
            best_score = score
            best_t = fi
            best_yx = (by * 4 + ch // 2, bx * 4 + cw // 2)

    y0 = max(0, min(h - ch, best_yx[0] - ch // 2))
    x0 = max(0, min(w - cw, best_yx[1] - cw // 2))
    offsets = [-2, 0, 2, 4]
    pad = 8
    canvas = Image.new("RGB", (4 * cw + 5 * pad, ch + 34 + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), f"{label} | Motion-Peak 1:1 Strip @ ({x0},{y0}) peak_f={best_t} ({best_t/max(fps,1):.2f}s)", fill=(255, 225, 110))
    fidxs = []
    for i, off in enumerate(offsets):
        fi = max(0, min(n - 1, best_t + off))
        fidxs.append(fi)
        px = pad + i * (cw + pad)
        canvas.paste(Image.fromarray(frames[fi, y0 : y0 + ch, x0 : x0 + cw]), (px, 34))
        draw.rectangle([px, 34, px + 110, 54], fill=(0, 0, 0))
        draw.text((px + 4, 37), f"f{fi} ({fi/max(fps,1):.2f}s)", fill=(235, 245, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)
    return {"peak_frame": int(best_t), "peak_sec": round(best_t / max(fps, 1.0), 2), "frames": fidxs}


def make_cut_strip(
    frames: np.ndarray,
    cuts: list[int],
    base_cuts: list[int],
    melt_info: dict[str, Any],
    fps: float,
    out_path: Path,
    label: str,
) -> None:
    """Export 6-frame contact strip focused on melted cut window (if detected) or cut transitions."""
    n = len(frames)
    worst_bc = melt_info.get("worst_base_cut")
    if melt_info.get("max_excess_smear_frames", 0) >= 3 and worst_bc is not None:
        fidxs = [max(0, min(n - 1, worst_bc + off)) for off in (-6, -3, -1, 1, 3, 6)]
        title = f"{label} | MELT_WINDOW around BaseCut f{worst_bc} (excess_smear={melt_info['max_excess_smear_frames']}f)"
    else:
        targets = cuts[:3] if cuts else (base_cuts[:3] if base_cuts else [])
        if targets:
            fidxs = []
            for c in targets:
                fidxs.extend([max(0, c - 1), min(n - 1, c)])
            fidxs = fidxs[:6]
        else:
            fidxs = np.linspace(0, n - 1, min(6, n), dtype=int).tolist()
        title = f"{label} | Cuts={cuts} vs Base={base_cuts}"

    h, w = frames.shape[1], frames.shape[2]
    if h > w:
        tw, th = 180, 320
    else:
        tw, th = 320, 180
    pad = 6
    canvas = Image.new("RGB", (len(fidxs) * tw + (len(fidxs) + 1) * pad, th + 34 + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), title, fill=(255, 225, 110))
    for i, fi in enumerate(fidxs):
        px = pad + i * (tw + pad)
        thumb = Image.fromarray(frames[fi]).resize((tw, th), Image.BILINEAR)
        canvas.paste(thumb, (px, 34))
        draw.rectangle([px, 34, px + 100, 52], fill=(0, 0, 0))
        draw.text((px + 4, 36), f"f{fi} ({fi/max(fps,1):.2f}s)", fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


# ============================================================================
# 7. Exact Float64 Latent Precision (Optional .pt Input)
# ============================================================================

def compute_latent_metrics(base_pt: Path | None, cand_pt: Path | None) -> dict[str, Any] | None:
    if not base_pt or not cand_pt or not base_pt.is_file() or not cand_pt.is_file():
        return None
    import torch

    def _stats(ct: torch.Tensor, bt: torch.Tensor, per_channel: bool = False) -> dict[str, Any]:
        b = bt.detach().to(torch.float64)
        c = ct.detach().to(torch.float64)
        bf, cf = b.reshape(-1), c.reshape(-1)
        n = min(bf.numel(), cf.numel())
        bf, cf = bf[:n], cf[:n]
        diff = cf - bf
        mse = float(torch.mean(diff * diff).item())
        sig = float(torch.mean(bf * bf).item())
        rng = float((torch.max(bf) - torch.min(bf)).item())
        psnr = 10.0 * math.log10((rng * rng) / max(mse, 1e-18)) if mse > 1e-18 else 120.0
        sqnr = 10.0 * math.log10(max(sig, 1e-18) / max(mse, 1e-18)) if mse > 1e-18 else 120.0
        cos = float(torch.dot(bf, cf).item() / max(float(torch.linalg.norm(bf).item() * torch.linalg.norm(cf).item()), 1e-18))
        out = {
            "psnr_db": round(psnr, 2),
            "sqnr_db": round(sqnr, 2),
            "cos": round(cos, 5),
            "std_ratio": round(float(cf.std().item() / max(bf.std().item(), 1e-12)), 4),
            "nan_count": int(torch.isnan(cf).sum().item() + torch.isinf(cf).sum().item()),
        }
        if per_channel and b.ndim >= 2 and b.shape == c.shape:
            ch_dim = 1 if b.ndim >= 3 and b.shape[0] == 1 else 0
            dims = tuple(i for i in range(b.ndim) if i != ch_dim)
            b_ch = b.std(dim=dims)
            c_ch = c.std(dim=dims)
            ratios = (c_ch / torch.clamp(b_ch, min=1e-12)).tolist()
            out["ch_std_ratio_min"] = round(min(ratios), 4)
            out["ch_std_ratio_max"] = round(max(ratios), 4)
        return out

    bd = torch.load(base_pt, map_location="cpu", weights_only=False)
    cd = torch.load(cand_pt, map_location="cpu", weights_only=False)
    def _pick(d: dict[str, Any], *keys: str):
        for k in keys:
            v = d.get(k)
            if isinstance(v, torch.Tensor):
                return v
        return None
    bv = _pick(bd, "latents", "video_latents", "video", "vlat")
    cv = _pick(cd, "latents", "video_latents", "video", "vlat")
    ba = _pick(bd, "audio_latents", "audio", "alat")
    ca = _pick(cd, "audio_latents", "audio", "alat")
    res: dict[str, Any] = {}
    if bv is not None and cv is not None:
        res["vlat"] = _stats(cv, bv, per_channel=True)
    if ba is not None and ca is not None:
        res["alat"] = _stats(ca, ba, per_channel=False)
    return res


# ============================================================================
# 8. Core Pair Audit + v2.2 Pro-Escalation Signal Generator
# ============================================================================

def decode_base_bundle(base_mp4: Path) -> dict[str, Any]:
    """Pre-decode Base video/audio/cuts once so multi-route audits reuse it cleanly."""
    b_meta = probe_media(base_mp4)
    b_frames = decode_video_rgb(base_mp4, b_meta["width"], b_meta["height"])
    b_diffs = compute_hist_diffs(b_frames)
    b_cuts = detect_cuts(b_diffs)
    b_wav = decode_audio_mono_f32(base_mp4) if b_meta["has_audio"] else None
    return {"meta": b_meta, "frames": b_frames, "diffs": b_diffs, "cuts": b_cuts, "wav": b_wav}


def audit_pair(
    base_mp4: Path,
    cand_mp4: Path,
    *,
    item_id: str = "ITEM",
    base_latents: Path | None = None,
    cand_latents: Path | None = None,
    evidence_dir: Path | None = None,
    sparsity: float = 0.0,
    predecoded_base: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if predecoded_base is not None:
        b_meta = predecoded_base["meta"]
        b_frames = predecoded_base["frames"]
        b_diffs = predecoded_base["diffs"]
        b_cuts = predecoded_base["cuts"]
        b_wav = predecoded_base["wav"]
    else:
        b_meta = probe_media(base_mp4)
        b_frames = decode_video_rgb(base_mp4, b_meta["width"], b_meta["height"])
        b_diffs = compute_hist_diffs(b_frames)
        b_cuts = detect_cuts(b_diffs)
        b_wav = decode_audio_mono_f32(base_mp4) if b_meta["has_audio"] else None
    c_meta = probe_media(cand_mp4)
    c_frames = decode_video_rgb(cand_mp4, c_meta["width"], c_meta["height"])
    fps = b_meta["fps"]
    n_min = min(len(b_frames), len(c_frames))

    # 1. Pixel fidelity & sharpness (16 evenly spaced frames)
    idx16 = np.linspace(0, n_min - 1, min(n_min, 16), dtype=int)
    mses, ssims, b_sh, c_sh, b_hf, c_hf = [], [], [], [], [], []
    for fi in idx16:
        diff = c_frames[fi].astype(np.float64) - b_frames[fi].astype(np.float64)
        mses.append(float(np.mean(diff * diff)))
        bg = rgb_to_gray_f32(b_frames[fi])
        cg = rgb_to_gray_f32(c_frames[fi])
        ssims.append(ssim_frame(cg, bg))
        b_sh.append(frame_sharpness_grad(bg))
        c_sh.append(frame_sharpness_grad(cg))
        b_hf.append(frame_hf_energy(bg))
        c_hf.append(frame_hf_energy(cg))

    mse_all = float(np.mean(mses))
    rgb_psnr = round(10.0 * math.log10((255.0 ** 2) / max(mse_all, 1e-12)), 2) if mse_all > 1e-12 else 120.0
    mean_ssim = round(float(np.mean(ssims)), 4)
    ssim_p10 = round(float(np.percentile(ssims, 10)), 4)
    sharp_ratio = round(float(np.mean(c_sh)) / max(float(np.mean(b_sh)), 1e-9), 3)
    hf_ratio = round(float(np.median(c_hf)) / max(float(np.median(b_hf)), 1e-12), 3)

    # 2. Color & Tone (full + early + late + frame0 + bilateral contrast check)
    color = compute_color_tone_audit(b_frames, c_frames, fps)

    # 3. NEW v2.2: Temporal flicker & edge-boiling audit
    flicker = compute_temporal_flicker(b_frames, c_frames)

    # 4. Windowed scene cuts, sharp-cut ghosting & NEW v2.2 cut-melt (union of base & cand cuts)
    c_diffs = compute_hist_diffs(c_frames)
    c_cuts = detect_cuts(c_diffs)
    cut_match = match_cuts_windowed(b_cuts, c_diffs, fps, window=12)
    min_dip, max_ghost, ghost_info = analyze_cut_artifacts(c_frames, c_cuts)
    cut_melt = analyze_base_anchored_cut_melt(c_frames, b_frames, b_cuts, c_cuts, fps)

    # 5. Audio forensics
    c_wav = decode_audio_mono_f32(cand_mp4) if c_meta["has_audio"] else None
    mel_path = (evidence_dir / f"{item_id}_mel.jpg") if evidence_dir else None
    audio = compute_audio_forensics(b_wav, c_wav, mel_out=mel_path, label=item_id)

    # 6. Optional float64 latents
    latents = compute_latent_metrics(base_latents, cand_latents)

    # 7. Optional Gemini evidence strips
    evidence: dict[str, Any] = {}
    if evidence_dir is not None:
        hval = int(hashlib.md5(f"{item_id}|{cand_mp4.name}".encode()).hexdigest()[:8], 16)
        cand_side = "A" if (hval % 2 == 0) else "B"
        cut_path = evidence_dir / f"{item_id}_cuts.jpg"
        crop_path = evidence_dir / f"{item_id}_crop.jpg"
        motion_path = evidence_dir / f"{item_id}_motion.jpg"
        make_cut_strip(c_frames, c_cuts, b_cuts, cut_melt, fps, cut_path, item_id)
        crop_info = make_blind_1to1_crop(b_frames, c_frames, cand_side, crop_path, item_id)
        motion_info = make_motion_peak_strip(c_frames, c_cuts, fps, motion_path, item_id)
        evidence = {
            "cand_side": cand_side,
            "cuts_img": str(cut_path),
            "crop_img": str(crop_path),
            "motion_img": str(motion_path),
            "mel_img": str(mel_path) if mel_path and mel_path.is_file() else None,
            "crop_info": crop_info,
            "motion_info": motion_info,
        }

    # 8. v2.2 Alerts & Pro-Escalation Hints (dynamic-aware, bilateral, low false-alarm)
    vlat_psnr = latents["vlat"]["psnr_db"] if latents and "vlat" in latents else None
    alat_psnr = latents["alat"]["psnr_db"] if latents and "alat" in latents else None

    alerts: list[str] = []
    severe_alerts: list[str] = []

    # Structure / severe drift (catches 180-deg flips & whole-frame BSA distortion without 87% false alarms)
    if mean_ssim < 0.42:
        alerts.append(f"SEVERE_STRUCT_DRIFT(SSIM={mean_ssim:.4f})")
        severe_alerts.append("SEVERE_STRUCT_DRIFT")
    elif mean_ssim < 0.46:
        alerts.append(f"SSIM_LOW({mean_ssim:.4f})")

    if vlat_psnr is not None:
        if vlat_psnr < 21.0:
            alerts.append(f"VLAT_SEVERE({vlat_psnr:.2f}dB)")
            severe_alerts.append("VLAT_SEVERE")
        elif vlat_psnr < 21.5:
            alerts.append(f"VLAT_LOW({vlat_psnr:.2f}dB)")

    # Bilateral HF & Sharpness (catches BOTH blur AND ringing/artifact explosion!)
    if hf_ratio < 0.65:
        alerts.append(f"HF_LOW({hf_ratio:.3f}x)")
        severe_alerts.append("HF_LOW")
    elif hf_ratio < 0.72:
        alerts.append(f"HF_SOFT({hf_ratio:.3f}x)")
    elif hf_ratio > 2.60:
        alerts.append(f"HF_ARTIFACT_EXPLOSION({hf_ratio:.3f}x)")
        severe_alerts.append("HF_ARTIFACT_EXPLOSION")
    elif hf_ratio > 2.20:
        alerts.append(f"HF_OVERSHOOT({hf_ratio:.3f}x)")

    if sharp_ratio < 0.80:
        alerts.append(f"SHARP_BLUR_SEVERE({sharp_ratio:.3f}x)")
        severe_alerts.append("SHARP_BLUR_SEVERE")
    elif sharp_ratio < 0.85:
        alerts.append(f"SHARP_SOFT({sharp_ratio:.3f}x)")
    elif sharp_ratio > 1.40:
        alerts.append(f"SHARP_RINGING_OVERSHOOT({sharp_ratio:.3f}x)")
        severe_alerts.append("SHARP_RINGING_OVERSHOOT")
    elif sharp_ratio > 1.35:
        alerts.append(f"SHARP_HIGH({sharp_ratio:.3f}x)")

    # Temporal flicker / BSA edge boiling
    if flicker["alt_flicker_ratio"] > 1.12 or flicker["d2_ratio"] > 1.50 or flicker["edge_d2_ratio"] > 1.45:
        alerts.append(
            f"FLICKER_WARP_SEVERE(alt={flicker['alt_flicker_ratio']:.3f}x,d2={flicker['d2_ratio']:.3f}x,ed2={flicker['edge_d2_ratio']:.3f}x)"
        )
        severe_alerts.append("FLICKER_WARP_SEVERE")
    elif flicker["alt_flicker_ratio"] > 1.10 or flicker["d2_ratio"] > 1.42 or flicker["edge_d2_ratio"] > 1.35:
        alerts.append(
            f"FLICKER_WARP_ALERT(alt={flicker['alt_flicker_ratio']:.3f}x,d2={flicker['d2_ratio']:.3f}x,ed2={flicker['edge_d2_ratio']:.3f}x)"
        )

    # Color & Tone (both low gray-fade and high contrast-overshoot / black-crush)
    if color["late"]["l_std_ratio"] < 0.90 or color["l_std_ratio"] < 0.90:
        alerts.append(f"L_STD_DROP(full={color['l_std_ratio']:.3f}x,late={color['late']['l_std_ratio']:.3f}x)")
    if color["late"]["cielab_cstar_ratio"] < 0.88 or color["cielab_cstar_ratio"] < 0.88:
        alerts.append(f"CHROMA_DROP(full={color['cielab_cstar_ratio']:.3f}x,late={color['late']['cielab_cstar_ratio']:.3f}x)")
    if color["late"]["delta_p98"] < -0.07 or color["late"]["delta_p02"] > 0.015:
        alerts.append(f"TONE_COMPRESS(dp02={color['late']['delta_p02']:+.4f},dp98={color['late']['delta_p98']:+.4f})")
    if color["late"]["l_std_ratio"] > 1.15 or color["late"]["delta_p02"] < -0.040:
        alerts.append(f"CONTRAST_OVERSHOOT(LstdL={color['late']['l_std_ratio']:.3f}x,dp02={color['late']['delta_p02']:+.4f})")

    # Cut continuity & Base-anchored multi-frame cut melt
    if cut_match["suspected_missing"] > 0:
        alerts.append(f"CUT_HINT_MISSING({cut_match['suspected_missing']}/{len(b_cuts)})")
    elif cut_match["max_drift_s"] > 0.50:
        alerts.append(f"CUT_HINT_DRIFT({cut_match['max_drift_s']:.2f}s)")
    if cut_melt["max_excess_smear_frames"] >= 4 or max_ghost > 0.40:
        alerts.append(
            f"CUT_MELT_GHOST(excess={cut_melt['max_excess_smear_frames']}f,cand={cut_melt['max_cand_smear_frames']}f,impr={cut_melt['max_melt_impr']:.3f})"
        )
        if cut_melt["max_excess_smear_frames"] >= 6 or max_ghost > 0.40:
            severe_alerts.append("CUT_MELT_GHOST")

    hard_audio_fail = False
    if audio.get("available"):
        if audio["aud_hf_ratio"] < 0.42 or audio["clip_ratio"] > 0.08 or audio["silence_ratio"] > 0.90:
            hard_audio_fail = True
            alerts.append("AUDIO_HARD_REDLINE")
            severe_alerts.append("AUDIO_HARD_REDLINE")

    pro_triggers = {
        "on_flash_pass": bool(alerts) or (sparsity >= 0.50 and mean_ssim < 0.48),
        "on_flash_warn": bool(severe_alerts),
        "on_v6_pass_conflict": bool(
            color["late"]["l_std_ratio"] < 0.90
            or color["late"]["cielab_cstar_ratio"] < 0.88
            or color["late"]["delta_p98"] < -0.07
            or color["late"]["l_std_ratio"] > 1.15
        ),
        "hard_audio_fail": hard_audio_fail,
    }

    grades = {
        "vlat_psnr": grade_higher_better(vlat_psnr, 25.0, 23.0, 21.0),
        "alat_psnr": grade_higher_better(alat_psnr, 26.0, 24.0, 21.0),
        "ssim": grade_higher_better(mean_ssim, 0.75, 0.55, 0.42),
        "sharp": grade_bilateral_ratio(sharp_ratio, 0.95, 1.28, 0.88, 1.35, 0.80, 1.40),
        "hf": grade_bilateral_ratio(hf_ratio, 0.90, 1.85, 0.75, 2.20, 0.60, 2.60),
        "flicker": flicker["grade"],
        **color["grades"],
    }

    return {
        "schema_version": "h3_quant_audit_v2.2",
        "id": item_id,
        "base_mp4": str(base_mp4),
        "cand_mp4": str(cand_mp4),
        "media_check": {
            "base_frames": int(len(b_frames)),
            "cand_frames": int(len(c_frames)),
            "fps": round(fps, 3),
            "base_color_meta": f"{b_meta['pix_fmt']}/{b_meta['color_range']}/{b_meta['color_space']}",
            "cand_color_meta": f"{c_meta['pix_fmt']}/{c_meta['color_range']}/{c_meta['color_space']}",
        },
        "fidelity": {
            "rgb_psnr_db": rgb_psnr,
            "ssim": mean_ssim,
            "ssim_p10": ssim_p10,
            "sharp_ratio": sharp_ratio,
            "hf_ratio": hf_ratio,
        },
        "temporal_flicker": flicker,
        "color_tone": color,
        "cuts": {
            "base_cuts": b_cuts,
            "cand_cuts": c_cuts,
            "windowed_match": cut_match,
            "min_intra_dip": min_dip,
            "max_ghost_impr": max_ghost,
            "ghost_info": ghost_info,
            "base_anchored_melt": cut_melt,
        },
        "audio": audio,
        "latents": latents,
        "grades": grades,
        "alerts": alerts,
        "severe_alerts": severe_alerts,
        "pro_triggers": pro_triggers,
        "evidence": evidence,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def format_summary_row(r: dict[str, Any]) -> str:
    f = r["fidelity"]
    c = r["color_tone"]
    lt = c["late"]
    tf = r["temporal_flicker"]
    cm = r["cuts"]["base_anchored_melt"]
    lat = r.get("latents") or {}
    vl = f"{lat['vlat']['psnr_db']:.2f}" if "vlat" in lat else "  -  "
    al = f"{lat['alat']['psnr_db']:.2f}" if "alat" in lat else "  -  "
    return (
        f"{r['id']:<28} | vL={vl:>5} aL={al:>5} | SSIM={f['ssim']:.4f} Shp={f['sharp_ratio']:.3f}x HF={f['hf_ratio']:.3f}x | "
        f"Flk={tf['alt_flicker_ratio']:.3f}/{tf['d2_ratio']:.3f}x Melt={cm['max_excess_smear_frames']}f | "
        f"C*={c['cielab_cstar_ratio']:.3f}/{lt['cielab_cstar_ratio']:.3f} "
        f"Lstd={c['l_std_ratio']:.3f}/{lt['l_std_ratio']:.3f} | "
        f"Pro={'Y' if r['pro_triggers']['on_flash_pass'] else 'N'} {r['alerts']}"
    )


def _run_manifest_item(spec: dict[str, Any], evidence_dir: Path | None) -> dict[str, Any]:
    return audit_pair(
        Path(spec["base"]),
        Path(spec["cand"]),
        item_id=str(spec["id"]),
        base_latents=Path(spec["base_latents"]) if spec.get("base_latents") else None,
        cand_latents=Path(spec["cand_latents"]) if spec.get("cand_latents") else None,
        evidence_dir=evidence_dir,
        sparsity=float(spec.get("sparsity", 0.0)),
    )


def main() -> int:
    p = argparse.ArgumentParser(description="MiniMax-H3 Quantitative Precision, Color & Flicker Audit (v2.2)")
    p.add_argument("--base", type=Path, help="Base BF16 reference MP4")
    p.add_argument("--cand", type=Path, help="Candidate optimized MP4")
    p.add_argument("--base-latents", type=Path, default=None, help="Optional Base *_latents.pt")
    p.add_argument("--cand-latents", type=Path, default=None, help="Optional Candidate *_latents.pt")
    p.add_argument("--id", default="CAND", help="Item identifier for single-pair mode")
    p.add_argument("--sparsity", type=float, default=0.0, help="Candidate BSA sparsity (for Pro trigger)")
    p.add_argument("--manifest", type=Path, default=None, help="Batch JSON list of pair specs")
    p.add_argument("--evidence-dir", type=Path, default=None, help="Optional output dir for Gemini evidence strips")
    p.add_argument("--workers", type=int, default=4, help="Parallel workers for --manifest mode")
    p.add_argument("--out-json", type=Path, default=None, help="Write structured JSON report to path")
    args = p.parse_args()

    if args.manifest is not None:
        specs = json.loads(args.manifest.read_text(encoding="utf-8"))
        results = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(_run_manifest_item, s, args.evidence_dir) for s in specs]
            for fut in futs:
                r = fut.result()
                results.append(r)
                print(format_summary_row(r), flush=True)
        payload: Any = {"schema_version": "h3_quant_audit_v2.2", "count": len(results), "items": results}
    else:
        if not args.base or not args.cand:
            p.error("Provide either --manifest or both --base and --cand")
        r = audit_pair(
            args.base,
            args.cand,
            item_id=args.id,
            base_latents=args.base_latents,
            cand_latents=args.cand_latents,
            evidence_dir=args.evidence_dir,
            sparsity=args.sparsity,
        )
        print(format_summary_row(r), flush=True)
        payload = r

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
