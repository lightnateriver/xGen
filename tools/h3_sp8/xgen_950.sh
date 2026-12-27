#!/usr/bin/env bash
# Standalone xGen SP8 Ascend 950 DT preset wrapper (mirrors tools/h3_sp8/xgen.sh for 910B3).
# Runs a single case from benchmarks/h3_950dt_inputs/manifest_v2.json (or custom H3_PROMPT/refs)
# with 1-step warmup + 1x 20-step measurement.
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
preset="${1:-Step1_adaln_int8}"
case_id="${2:-rain__r2va_1img__5s}"
shift $(( $# >= 2 ? 2 : $# ))

case "$preset" in
    S0_base|Step1_adaln_int8|Step5a3_adaln_int8) ;;
    *)
        echo "Usage: bash tools/h3_sp8/xgen_950.sh [S0_base|Step1_adaln_int8|Step5a3_adaln_int8] [case_id] [extra args...]" >&2
        echo "  Example case_id: rain__t2va__5s, rain__i2va__5s, rain__r2va_1img__5s, bicycle__r2va_5img__15s" >&2
        exit 2
        ;;
esac

manifest="${H3_MANIFEST:-$root/benchmarks/h3_950dt_inputs/manifest_v2.json}"
[[ -s "$manifest" ]] || { echo "Missing manifest: $manifest" >&2; exit 1; }

eval "$(python3 - "$manifest" "$root/benchmarks/h3_950dt_inputs" "$case_id" <<'PY'
import json, shlex, sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
base = Path(sys.argv[2])
cid = sys.argv[3]
cells = manifest.get("cells", {})
entry = cells.get(cid)
if entry is None:
    avail = ", ".join(list(cells.keys())[:8])
    sys.exit(f"Unknown case_id={cid!r}. Examples: {avail} ...")
task_map = {"t2va": "t2va", "i2va": "fl2va", "r2va_1img": "ref2va", "r2va_5img": "ref2va"}
print(f"export H3_TASK={shlex.quote(task_map[entry['task']])}")
print(f"export H3_FRAMES={int(entry['frames'])}")
print(f"export H3_PROMPT_FILE={shlex.quote(str(base / entry['prompt_file']))}")
media_args = []
if entry["task"] == "i2va" and entry["images"]:
    media_args = ["--keyframe_image", str(base / entry["images"][0])]
elif entry["task"].startswith("r2va") and entry["images"]:
    media_args = ["--reference_paths", *(str(base / img) for img in entry["images"])]
print("CASE_MEDIA_ARGS=(" + " ".join(shlex.quote(a) for a in media_args) + ")")
PY
)"

export H3_WARMUP_STEPS="${H3_WARMUP_STEPS:-1}"
export H3_SAVE_PATH="${H3_SAVE_PATH:-$root/outputs/950dt_${case_id}_${preset}.mp4}"

exec bash "$root/example/diffusers/scripts/infer_minimax_h3_npu_950.sh" \
    "$preset" \
    "${CASE_MEDIA_ARGS[@]}" \
    "$@"
