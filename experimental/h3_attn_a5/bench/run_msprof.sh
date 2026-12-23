#!/usr/bin/env bash
# One-click msprof capture & AIC/AIV/Fixpipe/MTE2 summary parser for Ascend 950 DT.
# Usage: bash bench/run_msprof.sh <exp_id> <output_dir> <command...>
set -euo pipefail

EXP_ID="${1:?need exp_id}"
OUT_DIR="${2:?need output_dir}"
shift 2

mkdir -p "${OUT_DIR}"
echo "[msprof] Capturing ${EXP_ID} -> ${OUT_DIR}"
msprof \
  --output="${OUT_DIR}" \
  --application="$*" \
  --aic-metrics=PipeUtilization \
  --task-time=on \
  --ai-core=on

echo "[msprof] Parsing op_summary CSV..."
python3 - "${OUT_DIR}" <<'PY'
import csv, glob, os, sys

out_dir = sys.argv[1]
csvs = sorted(glob.glob(os.path.join(out_dir, "**", "op_summary_*.csv"), recursive=True))
if not csvs:
    print("WARNING: No op_summary_*.csv found under", out_dir)
    sys.exit(0)

path = csvs[-1]
print("Parsed:", path)
with open(path, newline="", encoding="utf-8", errors="replace") as f:
    rows = list(csv.DictReader(f))

# Group by Op Name / Task Type, print top 15 by total duration
by_op = {}
for r in rows:
    name = r.get("Op Name") or r.get("OP Name") or "unknown"
    dur = float(r.get("Task Duration(us)") or 0.0)
    rec = by_op.setdefault(name, {"cnt": 0, "durs": [], "sample": r})
    rec["cnt"] += 1
    rec["durs"].append(dur)

ranked = sorted(by_op.items(), key=lambda kv: sum(kv[1]["durs"]), reverse=True)[:15]
cols_of_interest = [
    "aic_mac_ratio", "aic_fixpipe_ratio", "aic_mte1_ratio", "aic_mte2_ratio",
    "aiv_vec_ratio", "aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_scalar_ratio",
    "mac_ratio", "vec_ratio", "mte2_ratio", "fixpipe_ratio",
]
for name, info in ranked:
    durs = sorted(info["durs"])
    med = durs[len(durs)//2]
    s = info["sample"]
    metrics = []
    for c in cols_of_interest:
        if c in s and s[c] not in ("", "N/A", "0", "0.0"):
            metrics.append(f"{c}={s[c]}")
    print(f"  {name:42s} | cnt={info['cnt']:3d} | med={med:9.1f}us | total={sum(durs)/1e3:7.2f}ms | {' '.join(metrics[:6])}")
PY
