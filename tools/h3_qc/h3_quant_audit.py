#!/usr/bin/env python3
"""MiniMax-H3 Quantitative Video/Audio/Color Precision Audit (Gate 1 · v2.1).

Self-contained, zero-hardcoded-path CLI tool designed to pair with
`gemini_video_qc_prompt_v2_1.md` and merge cleanly into xGen.

Computes:
  1. Latent precision (float64): vLat/aLat PSNR, SQNR, CosSim, per-channel std drift.
  2. Pixel fidelity & sharpness: RGB PSNR, luminance SSIM, gradient Sharp ratio, 2D-FFT HF ratio.
  3. Color & Tone precision (NEW v2.1 mandatory standard):
       - CIELAB Chroma C* ratio (full, early 1/3, late 1/3, frame 0, p90 high-chroma) + Δa*/Δb*
       - HSV Saturation ratio (full, early, late, frame 0)
       - Luminance contrast L_std ratio (full, early, late, frame 0)
       - Black-floor / highlight percentile drift Δp02, Δp05, Δp95, Δp98 (full & late)
       - Automatic Frame-0 vs Late source attribution (VAE/range vs DiT trajectory)
  4. Scene-cut windowed matching (v2.1: searches ±12f peak around each Base cut, no brittle
     hard override), intra-cut sharpness dip, and ghosting/blend improvement ratio.
  5. Audio forensics: high-frequency energy ratio, clipping ratio, silence ratio, mid-band
     spectrogram correlation (diagnostic only; never hard-overrides perception).
  6. Optional visual/audio evidence strips for Gemini QC v2.1 (_cuts.jpg, _crop.jpg,
     _motion.jpg, _mel.jpg) + structured Pro-escalation trigger hints.

Dependencies: numpy, pillow, ffmpeg/ffprobe on PATH (torch optional, only for .pt latents).

Usage examples:
  # Single pair (fast Gate 1 check during optimization loop)
  python h3_quant_audit.py --base base.mp4 --cand cand.mp4 --out-json report.json

  # Single pair + float64 latents + Gemini evidence strips
  python h3_quant_audit.py --base base.mp4 --cand cand.mp4 \\
      --base-latents base_latents.pt --cand-latents cand_latents.pt \\
      --evidence-dir ./evidence --id V001 --out-json report.json

  # Batch manifest mode (JSON list of {id, base, cand, base_latents?, cand_latents?, sparsity?})
  python h3_quant_audit.py --manifest tasks.json --evidence-dir ./evidence \\
      --workers 8 --out-json batch_report.json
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
# 1. Thresholds & 4-tier Grading (Aligned with Gemini Video QC v2.1)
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


def grade_color_tone(c: dict[str, Any]) -> dict[str, str]:
    """Grade CIELAB C*, HSV Sat, L_std (min of full & late), and Δp02/Δp98."""
    cstar_eff = min(c["cielab_cstar_ratio"], c["late"]["cielab_cstar_ratio"])
    sat_eff = min(c["hsv_sat_ratio"], c["late"]["hsv_sat_ratio"])
    lstd_eff = min(c["l_std_ratio"], c["late"]["l_std_ratio"])
    dp02_eff = max(c["delta_p02"], c["late"]["delta_p02"])
    dp98_eff = min(c["delta_p98"], c["late"]["delta_p98"])

    g_cstar = grade_higher_better(cstar_eff, 0.96, 0.93, 0.86)
    g_sat = grade_higher_better(sat_eff, 0.96, 0.93, 0.86)
    g_lstd = grade_higher_better(lstd_eff, 0.96, 0.93, 0.86)

    if dp02_eff <= 0.006 and dp98_eff >= -0.025:
        g_tone = "G"
    elif dp02_eff <= 0.012 and dp98_eff >= -0.050:
        g_tone = "B"
    elif dp02_eff <= 0.025 and dp98_eff >= -0.100:
        g_tone = "W"
    else:
        g_tone = "F"

    order = {"G": 0, "B": 1, "W": 2, "F": 3, "NA": -1}
    inv = {0: "G", 1: "B", 2: "W", 3: "F"}
    overall = inv[max(order[g_cstar], order[g_sat], order[g_lstd], order[g_tone])]
    return {
        "cstar": g_cstar,
        "sat": g_sat,
        "l_std": g_lstd,
        "black_highlight": g_tone,
        "overall_color": overall,
    }


# ============================================================================
# 2. FFprobe / FFmpeg Video & Audio Decoders
# ============================================================================

def probe_media(mp4_path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries",
        "stream=codec_type,width,height,r_frame_rate,nb_frames,pix_fmt,"
        "color_range,color_space,color_transfer,color_primaries,sample_rate,channels",
        "-show_entries", "format=duration",
        "-of", "json", str(mp4_path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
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


def decode_video_rgb(mp4_path: Path, width: int, height: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    r = subprocess.run(cmd, capture_output=True, check=True)
    frame_bytes = width * height * 3
    n = len(r.stdout) // frame_bytes
    if n <= 0:
        raise RuntimeError(f"Decoded 0 video frames from {mp4_path}")
    return np.frombuffer(r.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, height, width, 3)


def decode_audio_mono_f32(mp4_path: Path, sr: int = 24000) -> np.ndarray | None:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
    ]
    r = subprocess.run(cmd, capture_output=True)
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
    # Sample ~1 fps across video (min 8 frames) for fast exact stats, always including f0 & last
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

    # Frame-0 vs Late source attribution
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
    if f0_drift:
        attribution = "VAE_OR_RANGE_DRIFT"
    elif late_decay:
        attribution = "DIT_LATE_CONTRAST_DECAY"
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
# 4. Sharpness, High-Freq Energy, SSIM, Windowed Cuts & Ghosting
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
    """Fast block-averaged luminance SSIM (matches Gate 1 v2 calibration)."""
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
    """v2.1 windowed cut matcher: search ±12f around each Base cut for local hist-diff peak.

    Eliminates false CUT_MISSING alarms on low-contrast dark-scene cuts while still surfacing
    real missing cuts (peak_diff < 0.16) or large timing drift (> 0.50s) as Pro-escalation hints.
    """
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
    """Measure intra-cut sharpness dip and double-exposure ghosting improvement near cuts."""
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
            # Test whether frame fi is better explained by a 50/50 alpha blend than either neighbor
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


# ============================================================================
# 5. Audio Forensics (v2.1: spec_mid is diagnostic only; keep hard HF/clip/sil)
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

    # Diagnostic mid-band log-mag correlation (NEVER used for hard override in v2.1)
    bm = np.log1p(bs[:, mid_mask]).reshape(-1)
    cm = np.log1p(cs[:, mid_mask]).reshape(-1)
    bstd, cstd = float(bm.std()), float(cm.std())
    spec_mid_corr = (
        round(float(np.mean((bm - bm.mean()) * (cm - cm.mean())) / max(bstd * cstd, 1e-12)), 4)
        if bstd > 1e-6 and cstd > 1e-6
        else 1.0
    )

    clip_ratio = round(float(np.mean(np.abs(cw) >= 0.99)), 5)
    # 50ms frame RMS silence ratio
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
    """Save Base vs Candidate 0-12kHz log-spectrogram evidence PNG/JPG."""
    def to_img(spec: np.ndarray, w: int = 720, h: int = 180) -> Image.Image:
        log_s = np.log1p(spec.T[::-1, :])  # high freq on top
        hi = float(np.percentile(log_s, 99.5)) + 1e-6
        norm = np.clip(log_s / hi, 0.0, 1.0)
        # Magma-like simple false color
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
# 6. Evidence Generators for Gemini QC v2.1 (_cuts / _crop / _motion)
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
    # Pick highest-gradient 512x512 crop (subject/face/foreground texture)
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
    frames: np.ndarray, cuts: list[int], base_cuts: list[int], fps: float, out_path: Path, label: str
) -> None:
    """Export 6-frame contact strip focused on cut transitions (or uniform timeline if no cuts)."""
    n = len(frames)
    targets = cuts[:3] if cuts else (base_cuts[:3] if base_cuts else [])
    if targets:
        fidxs = []
        for c in targets:
            fidxs.extend([max(0, c - 1), min(n - 1, c)])
        fidxs = fidxs[:6]
    else:
        fidxs = np.linspace(0, n - 1, min(6, n), dtype=int).tolist()
    tw, th, pad = 320, 180, 6
    canvas = Image.new("RGB", (len(fidxs) * tw + (len(fidxs) + 1) * pad, th + 34 + pad), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), f"{label} | Cuts={cuts} vs Base={base_cuts}", fill=(255, 225, 110))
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
            # Assume [B, C, ...] or [C, ...]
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
# 8. Core Pair Audit + v2.1 Pro-Escalation Signal Generator
# ============================================================================

def audit_pair(
    base_mp4: Path,
    cand_mp4: Path,
    *,
    item_id: str = "ITEM",
    base_latents: Path | None = None,
    cand_latents: Path | None = None,
    evidence_dir: Path | None = None,
    sparsity: float = 0.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    b_meta = probe_media(base_mp4)
    c_meta = probe_media(cand_mp4)
    b_frames = decode_video_rgb(base_mp4, b_meta["width"], b_meta["height"])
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
    sharp_ratio = round(float(np.mean(c_sh)) / max(float(np.mean(b_sh)), 1e-9), 3)
    hf_ratio = round(float(np.median(c_hf)) / max(float(np.median(b_hf)), 1e-12), 3)

    # 2. Color & Tone (NEW v2.1 mandatory standard)
    color = compute_color_tone_audit(b_frames, c_frames, fps)

    # 3. Windowed scene cuts & ghosting (v2.1: no brittle hard override)
    b_diffs = compute_hist_diffs(b_frames)
    c_diffs = compute_hist_diffs(c_frames)
    b_cuts = detect_cuts(b_diffs)
    c_cuts = detect_cuts(c_diffs)
    cut_match = match_cuts_windowed(b_cuts, c_diffs, fps, window=12)
    min_dip, max_ghost, ghost_info = analyze_cut_artifacts(c_frames, c_cuts)

    # 4. Audio forensics
    b_wav = decode_audio_mono_f32(base_mp4) if b_meta["has_audio"] else None
    c_wav = decode_audio_mono_f32(cand_mp4) if c_meta["has_audio"] else None
    mel_path = (evidence_dir / f"{item_id}_mel.jpg") if evidence_dir else None
    audio = compute_audio_forensics(b_wav, c_wav, mel_out=mel_path, label=item_id)

    # 5. Optional float64 latents
    latents = compute_latent_metrics(base_latents, cand_latents)

    # 6. Optional Gemini evidence strips
    evidence: dict[str, Any] = {}
    if evidence_dir is not None:
        hval = int(hashlib.md5(f"{item_id}|{cand_mp4.name}".encode()).hexdigest()[:8], 16)
        cand_side = "A" if (hval % 2 == 0) else "B"
        cut_path = evidence_dir / f"{item_id}_cuts.jpg"
        crop_path = evidence_dir / f"{item_id}_crop.jpg"
        motion_path = evidence_dir / f"{item_id}_motion.jpg"
        make_cut_strip(c_frames, c_cuts, b_cuts, fps, cut_path, item_id)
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

    # 7. v2.1 Alerts & Pro-Escalation Hints (inform Gemini; NEVER hard-override V1/A2)
    vlat_psnr = latents["vlat"]["psnr_db"] if latents and "vlat" in latents else None
    alat_psnr = latents["alat"]["psnr_db"] if latents and "alat" in latents else None

    alerts: list[str] = []
    severe_alerts: list[str] = []
    if vlat_psnr is not None and vlat_psnr < 23.0:
        alerts.append(f"VLAT_LOW({vlat_psnr:.2f}dB)")
        severe_alerts.append("VLAT_LOW")
    if hf_ratio < 0.70:
        alerts.append(f"HF_LOW({hf_ratio:.3f}x)")
        severe_alerts.append("HF_LOW")
    if mean_ssim < 0.70:
        alerts.append(f"SSIM_LOW({mean_ssim:.4f})")
        if mean_ssim < 0.68:
            severe_alerts.append("SSIM_SEVERE")
    if rgb_psnr < 16.0:
        alerts.append(f"RGB_PSNR_LOW({rgb_psnr:.2f}dB)")
    if color["late"]["l_std_ratio"] < 0.90 or color["l_std_ratio"] < 0.90:
        alerts.append(f"L_STD_DROP(full={color['l_std_ratio']:.3f}x,late={color['late']['l_std_ratio']:.3f}x)")
    if color["late"]["cielab_cstar_ratio"] < 0.88 or color["cielab_cstar_ratio"] < 0.88:
        alerts.append(f"CHROMA_DROP(full={color['cielab_cstar_ratio']:.3f}x,late={color['late']['cielab_cstar_ratio']:.3f}x)")
    if color["late"]["delta_p98"] < -0.07 or color["late"]["delta_p02"] > 0.015:
        alerts.append(f"TONE_COMPRESS(dp02={color['late']['delta_p02']:+.4f},dp98={color['late']['delta_p98']:+.4f})")
    if cut_match["suspected_missing"] > 0:
        alerts.append(f"CUT_HINT_MISSING({cut_match['suspected_missing']}/{len(b_cuts)})")
    elif cut_match["max_drift_s"] > 0.50:
        alerts.append(f"CUT_HINT_DRIFT({cut_match['max_drift_s']:.2f}s)")
    if max_ghost > 0.40:
        alerts.append(f"GHOST_HINT({max_ghost:.3f})")

    hard_audio_fail = False
    if audio.get("available"):
        if audio["aud_hf_ratio"] < 0.42 or audio["clip_ratio"] > 0.08 or audio["silence_ratio"] > 0.90:
            hard_audio_fail = True
            alerts.append("AUDIO_HARD_REDLINE")

    pro_triggers = {
        "on_flash_pass": bool(alerts) or (sparsity >= 0.50 and mean_ssim < 0.76),
        "on_flash_warn": bool(severe_alerts),
        "on_v6_pass_conflict": bool(
            color["late"]["l_std_ratio"] < 0.90
            or color["late"]["cielab_cstar_ratio"] < 0.88
            or color["late"]["delta_p98"] < -0.07
        ),
        "hard_audio_fail": hard_audio_fail,
    }

    grades = {
        "vlat_psnr": grade_higher_better(vlat_psnr, 25.0, 23.0, 21.0),
        "alat_psnr": grade_higher_better(alat_psnr, 26.0, 24.0, 21.0),
        "ssim": grade_higher_better(mean_ssim, 0.85, 0.75, 0.65),
        "sharp": grade_higher_better(sharp_ratio, 0.95, 0.88, 0.80),
        "hf": grade_higher_better(hf_ratio, 0.90, 0.75, 0.60),
        **color["grades"],
    }

    return {
        "schema_version": "h3_quant_audit_v2.1",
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
            "sharp_ratio": sharp_ratio,
            "hf_ratio": hf_ratio,
        },
        "color_tone": color,
        "cuts": {
            "base_cuts": b_cuts,
            "cand_cuts": c_cuts,
            "windowed_match": cut_match,
            "min_intra_dip": min_dip,
            "max_ghost_impr": max_ghost,
            "ghost_info": ghost_info,
        },
        "audio": audio,
        "latents": latents,
        "grades": grades,
        "alerts": alerts,
        "pro_triggers": pro_triggers,
        "evidence": evidence,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def format_summary_row(r: dict[str, Any]) -> str:
    f = r["fidelity"]
    c = r["color_tone"]
    lt = c["late"]
    lat = r.get("latents") or {}
    vl = f"{lat['vlat']['psnr_db']:.2f}" if "vlat" in lat else "  -  "
    al = f"{lat['alat']['psnr_db']:.2f}" if "alat" in lat else "  -  "
    return (
        f"{r['id']:<28} | vL={vl:>5} aL={al:>5} | SSIM={f['ssim']:.4f} HF={f['hf_ratio']:.3f}x | "
        f"C*={c['cielab_cstar_ratio']:.3f}/{lt['cielab_cstar_ratio']:.3f} "
        f"Sat={c['hsv_sat_ratio']:.3f}/{lt['hsv_sat_ratio']:.3f} "
        f"Lstd={c['l_std_ratio']:.3f}/{lt['l_std_ratio']:.3f} "
        f"dp02={lt['delta_p02']:+.4f} dp98={lt['delta_p98']:+.4f} | "
        f"{c['grades']['overall_color']}({c['attribution']})"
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
    p = argparse.ArgumentParser(description="MiniMax-H3 Quantitative Precision & Color/Tone Audit (v2.1)")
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
        payload: Any = {"schema_version": "h3_quant_audit_v2.1", "count": len(results), "items": results}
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
