"""Frozen shape and reference order for the 910B3 Ref2VA comparison."""
import argparse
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


def reference_hashes(case):
    manifest = Path(__file__).with_name("inputs.sha256")
    expected = {line.split()[1]: line.split()[0] for line in manifest.read_text().splitlines()}
    files = sources(Path("."), "video5" if case == "all" else case)
    return {name: expected[name] for name in ["prompt.txt", *(p.name for p in files)]}


def check_inputs(folder, case, *, require_match=False):
    prompt = (folder / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("Provide a non-empty prompt.txt")
    expected = reference_hashes(case)
    inputs = {name: sha256(folder / name) for name in expected}
    different = [name for name in expected if inputs[name] != expected[name]]
    if require_match and different:
        raise ValueError(f"Benchmark SHA256 mismatch: {', '.join(different)}. "
                         "Check prompt LF endings and reference order. For custom inputs use tools/h3_sp8/xgen.sh.")
    return prompt, inputs, not different


def prepare(folder, case, out):
    prompt, inputs, match = check_inputs(folder, case)
    out.mkdir(exist_ok=True, parents=True)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check just the six published image5 inputs before launching SP8.")
    parser.add_argument("--check-image5", type=Path, required=True, metavar="DIR")
    args = parser.parse_args()
    try:
        check_inputs(args.check_image5, "image5", require_match=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print("IMAGE5_INPUTS_OK (prompt + 5 images)")
