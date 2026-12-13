"""Verify a fresh, sequential run. Attach an isolated Omni server log for rank checks."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import subprocess

from cases import DIMENSIONS, FPS, FRAMES, sha256

EXPECTED = {
    "dit": 20, "sp8": 1000, "nz_blocks": 1000, "dit_nz_reuse": 200,
    "dit_reuse": 1, "adaln_hits": 1020, "adaln_misses": 0, "adaln_step_reuse": 20,
    "pv16": 50, "pv8": 100, "pv7_k4096": 850, "f2bc": 2000, "swiglu": 1000,
    "decoder_nz": 146, "paired_decode": 1, "dit_upload_bytes": 0, "nz_upload_bytes": 0,
}


def check_ranks(rows, log):
    traces = [[] for _ in range(8)]
    for line in log.splitlines():
        match = re.search(r"XGEN_H3 (\{.*\})", line)
        if not match:
            continue
        trace = json.loads(match.group(1))
        if trace["phase"] == "forward":
            traces[trace["rank"]].append(trace)
    for rank, events in enumerate(traces):
        if len(events) != len(rows):
            raise ValueError(f"rank {rank}: {len(events)} forwards for {len(rows)} requests, use a fresh log")
        for row, event in zip(rows, events, strict=True):
            if row.get("warmup"):
                continue
            h = event["hits"]
            bad = [k for k, n in EXPECTED.items() if h.get(k, 0) != n]
            bad += [k for k in ("audio_reuse", "encoder_reuse", "decoder_reuse") if not h.get(k)]
            bad += [k for k, n in h.items() if k.startswith("native_") and n]
            if h.get("frames", 0) != (row["frames"] if rank == 0 else 0):
                bad.append("frames")
            if bad or event["profile"] != "performance":
                raise ValueError(f"{row['id']} rank {rank} check profile and {bad}")


def check_video(path, row):
    if row["sha256"] != sha256(path):
        raise ValueError(f"{path}: SHA256 mismatch")
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)])
    streams = {s["codec_type"]: s for s in json.loads(probe)["streams"]}
    video, audio = streams["video"], streams["audio"]
    actual = (video["width"], video["height"], int(video["nb_frames"]), video["avg_frame_rate"],
              int(audio["sample_rate"]), audio["channels"])
    if actual != (*DIMENSIONS, row["frames"], f"{FPS}/1", 32000, 2):
        raise ValueError(f"{path}: unexpected media {actual}")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(path),
                    "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--server-log", type=Path, help="performance profile, one sequential replay only")
    args = parser.parse_args()
    rows = [json.loads(s) for s in (args.run / "metrics.jsonl").read_text().splitlines()]
    if args.server_log:
        check_ranks(rows, args.server_log.read_text(errors="replace"))
        print("Omni performance checks passed on all 8 ranks")
    else:
        log = (args.run / "run.log").read_text(errors="replace")
        for marker in ("int8pv=True", "p7=0 kg=1", "p7=1 kg=32"):
            if marker not in log:
                raise ValueError(f"No standalone marker {marker!r}, inspect run.log and the OPP override")
        print("Standalone VcLaser markers present")
    groups = {}
    for row in rows:
        if row.get("warmup"):
            continue
        check_video(args.run / row["mp4"], row)
        key = row["case"]
        if row["frames"] != FRAMES[key]:
            raise ValueError(f"Unexpected frame count for {key}")
        groups.setdefault(key, []).append(row["seconds"])
    if not groups:
        raise ValueError("No measured requests")
    for case, times in groups.items():
        print(f"{case}: n={len(times)} best={min(times):.3f}s median={median(times):.3f}s")


if __name__ == "__main__":
    main()
