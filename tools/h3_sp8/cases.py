"""Frozen shape and reference order for the 910B3 Ref2VA comparison."""
import hashlib
import json
from pathlib import Path

FRAMES = {"image5": 124, "image10": 243, "video5": 124}
DIMENSIONS = (1344, 768)
STEPS, SEED, FPS = 20, 42, 24


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def schedule(case, repeats):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    for key in FRAMES if case == "all" else (case,):
        yield key, "warm_" + key, True
        for index in range(repeats):
            yield key, key if index == 0 else f"{key}_{index + 1}", False


def sources(folder, key):
    images = [folder / f"ref{i:02}.png" for i in range(1, 6)]
    if key == "video5":
        images.append(folder / "reference-rain-2p5s.mp4")
    return images


def prepare(folder, case, out):
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("Provide a non-empty prompt.txt")
    files = sources(folder, "video5" if case == "all" else case)
    inputs = {p.name: sha256(p) for p in [folder / "prompt.txt", *files]}
    out.mkdir(exist_ok=True, parents=True)
    expected = {line.split()[1]: line.split()[0] for line in
                Path(__file__).with_name("inputs.sha256").read_text().splitlines()}
    match = all(expected.get(k) == v for k, v in inputs.items())
    print(f"Same assets as published comparison: {match}", flush=True)
    with (out / "inputs.json").open("x", encoding="utf-8") as f:
        json.dump({"sha256": inputs, "matches_reference": match}, f, indent=2)
    return prompt


def record(folder, filename, **values):
    path = folder / (filename + ".mp4")
    if not path.is_file() or path.stat().st_size < 1024:
        raise RuntimeError(f"Missing or truncated video: {path}")
    row = dict(id=filename, mp4=path.name, sha256=sha256(path), **values)
    line = json.dumps(row, allow_nan=False)
    with (folder / "metrics.jsonl").open("a", encoding="utf-8") as f:
        print(line, file=f)
    print(line, flush=True)
