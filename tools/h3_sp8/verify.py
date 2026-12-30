"""Verify a fresh, sequential run. Attach an isolated Omni server log for rank checks."""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median
import subprocess

from cases import DIMENSIONS, FPS, FRAMES, reference_hashes, schedule, sha256

EXPECTED = {
    "dit": 20, "sp8": 1000, "nz_blocks": 1000, "dit_nz_reuse": 200,
    "dit_reuse": 1, "adaln_hits": 1020, "adaln_misses": 0, "adaln_step_reuse": 20,
    "pv16": 50, "pv8": 100, "pv7_k4096": 850, "f2bc": 2000, "swiglu": 1000,
    "decoder_nz": 146, "paired_decode": 1, "dit_upload_bytes": 0, "nz_upload_bytes": 0,
}


def run_world(run):
    """SP size recorded by the driver (run.json); 8 for runs from before it existed."""
    path = run / "run.json"
    if path.is_file():
        try:
            value = json.loads(path.read_text(encoding="utf-8")).get("world_size")
        except (OSError, ValueError):
            value = None
        if type(value) is int and value > 0:
            return value
    return 8


def check_ranks(rows, log, world=8):
    if world != 8:
        raise ValueError(f"Per-rank VC hit counters are calibrated for SP8 only (got SP{world}); "
                         "use the media checks instead of --server-log")
    traces = [[] for _ in range(world)]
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


def check_image5(rows, inputs, log, world=8):
    """Require matched inputs and the full independent xGen peak measurement window."""
    if inputs.get("matches_reference") is not True or inputs.get("sha256") != reference_hashes("image5"):
        raise ValueError("image5 input hashes differ from tools/h3_sp8/inputs.sha256")
    if len(rows) != 4:
        raise ValueError("Expected one warmup and three measured requests")
    noise, final = rows[0].get("noise_mode"), rows[0].get("final_adaln")
    if noise not in ("omni", "legacy") or final not in ("int8", "bf16"):
        raise ValueError("Missing or invalid noise_mode / final_adaln")
    for row, (case, name, warm) in zip(rows, schedule("image5", 3), strict=True):
        if (row.get("case") != case or row.get("recipe") != "peak" or row.get("warmup") is not warm
                or row.get("id") != name or row.get("mp4") != f"{name}.mp4" or row.get("frames") != FRAMES[case]
                or row.get("noise_mode") != noise or row.get("final_adaln") != final):
            raise ValueError(f"Unexpected image5 request or settings at {name}")
        for key in ("seconds", "wall_seconds", "peak_allocated_gib"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key} at {name}")
    markers = [f"H3 ref2va noise mode={noise}", f"H3 final AdaLN mode={final}", "enabled=expcast"]
    if world == 8:
        # Emitted by the SP8 INT8-PV fused op, which is gated on sp_size == 8.
        markers += ["S_real=48957", "S_padded=49152"]
    for marker in markers:
        if marker not in log:
            raise ValueError(f"Missing image5 marker: {marker}")
    if "fallback=sdpa" in log:
        raise ValueError("Unexpected SDPA fallback, check the VC installation")
    print(f"image5 peak: noise={noise} final_adaln={final} "
          f"peak_allocated={max(r['peak_allocated_gib'] for r in rows[1:]):.2f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--world-size", type=int, default=0,
                        help="SP size to verify against; defaults to run.json, else 8")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--server-log", type=Path, help="performance profile, one sequential replay only")
    mode.add_argument("--image5-benchmark", action="store_true", help="require original image5 inputs and peak 1+3")
    args = parser.parse_args()
    rows = [json.loads(s) for s in (args.run / "metrics.jsonl").read_text().splitlines()]
    world = args.world_size or run_world(args.run)
    if args.server_log:
        check_ranks(rows, args.server_log.read_text(errors="replace"), world)
        print(f"Omni performance checks passed on all {world} ranks")
    else:
        log = (args.run / "run.log").read_text(errors="replace")
        if world == 8:
            for marker in ("int8pv=True", "p7=0 kg=1", "p7=1 kg=32"):
                if marker not in log:
                    raise ValueError(f"No standalone marker {marker!r}, inspect run.log and the OPP override")
            print("Standalone VcLaser markers present")
        else:
            # Non-SP8 runs use plain VC ExpCast: the INT8-PV fused op needs sp_size == 8.
            if "enabled=expcast" not in log:
                raise ValueError("Missing 'enabled=expcast'; check the VC override OPP")
            print(f"SP{world}: VC ExpCast present (SP8 INT8-PV fused markers not expected)")
        if args.image5_benchmark:
            check_image5(rows, json.loads((args.run / "inputs.json").read_bytes()), log, world)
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
