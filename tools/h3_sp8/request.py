"""Replay the warm + formal H3 multipart requests against an existing local server."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

import requests

from cases import DIMENSIONS, FPS, FRAMES, SEED, STEPS, prepare, record, schedule, sources


def fields(key, prompt):
    extra = dict(task="ref2va", duration=10 if key == "image10" else 5, audio_flow_shift=3.0,
                 sampler="euler", preencode_mp4=True,
                 video_codec_options={"preset": "ultrafast", "crf": "18", "threads": "0"})
    return dict(prompt=prompt, width=str(DIMENSIONS[0]), height=str(DIMENSIONS[1]),
                aspect_ratio="16:9", fps=str(FPS), num_inference_steps=str(STEPS),
                flow_shift="12", seed=str(SEED), quality="lossless", extra_params=json.dumps(extra))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[*FRAMES, "all"], default="image5", nargs="?")
    parser.add_argument("--repeats", type=int, default=1, help="measured requests after each warmup")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected at least one measured request")
    folder, out = Path(os.environ["H3_INPUTS"]), Path(os.environ["H3_RUN"])
    port = int(os.getenv("H3_PORT", "19462"))
    url = f"http://127.0.0.1:{port}"
    with requests.Session() as client:
        client.trust_env = False
        client.get(url + "/health", timeout=10).raise_for_status()
        out.mkdir(parents=True, exist_ok=False)
        prompt = prepare(folder, args.case, out)
        for key, name, warm in schedule(args.case, args.repeats):
            data = fields(key, prompt)
            files = sources(folder, key)
            print(f"BEGIN {name}", flush=True)
            start = time.monotonic()
            with ExitStack() as stack:
                uploads = [("input_references", (p.name, stack.enter_context(p.open("rb")),
                            "image/png" if p.suffix == ".png" else "video/mp4")) for p in files]
                with client.post(url + "/v1/videos/sync", data=data, files=uploads,
                                 stream=True, timeout=(30, 1600)) as result:
                    result.raise_for_status()
                    first = time.monotonic()
                    with (out / (name + ".mp4")).open("xb") as dest:
                        for block in result.iter_content(1024 * 1024):
                            dest.write(block)
            elapsed = time.monotonic() - start
            record(out, name, case=key, warmup=warm, frames=FRAMES[key],
                   seconds=elapsed, to_headers=first - start)


if __name__ == "__main__":
    main()
