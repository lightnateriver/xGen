#!/usr/bin/env bash
# Build Ascend C attention extensions for MiniMax-H3 on Ascend 950 DT (dav-3510).
# Builds m1_bf16 (S0_base), m43_fused_hif8 (Step1), and m43_bsa_hif8 (Step5a3).
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
soc="Ascend950DT_9582"
jobs=$(nproc 2>/dev/null || echo 16)
out_dir=""

usage() {
    cat <<'EOF'
Usage: bash tools/build_h3_950dt_ops.sh [--soc Ascend950DT_9582] [--jobs N] [--out DIR]

Builds the three Ascend 950 DT MiniMax-H3 Ascend C attention extensions:
  - experimental/h3_attn_a5/kernels/m1_bf16         -> h3_fa_bf16_ext
  - experimental/h3_attn_a5/kernels/m43_fused_hif8  -> h3_fa_m43_ext
  - experimental/h3_attn_a5/kernels/m43_bsa_hif8    -> h3_fa_m43_bsa_ext

If --out DIR is provided, copies the built .so files into DIR (usable as
XGEN_950_H3_ATTN_SO_DIR or XGEN_OMNI_950_BUILD_BUNDLE).
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc) soc=$2; shift 2 ;;
        --jobs|-j) jobs=$2; shift 2 ;;
        --out) out_dir=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "${ASCEND_HOME_PATH:-}" && -f /usr/local/Ascend/cann/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/cann/set_env.sh
elif [[ -z "${ASCEND_HOME_PATH:-}" && -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    # shellcheck disable=SC1091
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

kernels=(m1_bf16 m43_fused_hif8 m43_bsa_hif8)
for k in "${kernels[@]}"; do
    src="$root/experimental/h3_attn_a5/kernels/$k"
    bld="$src/build"
    echo "[build_h3_950dt_ops] Building $k for SOC_VERSION=$soc ..."
    mkdir -p "$bld"
    cmake -S "$src" -B "$bld" -DSOC_VERSION="$soc"
    cmake --build "$bld" -j "$jobs"
done

if [[ -n "$out_dir" ]]; then
    mkdir -p "$out_dir"
    for k in "${kernels[@]}"; do
        cp -f "$root/experimental/h3_attn_a5/kernels/$k/build"/h3_fa_*.so "$out_dir/"
    done
    echo "[build_h3_950dt_ops] Copied built extensions to $out_dir:"
    ls -la "$out_dir"/h3_fa_*.so
fi

python3 - "$root" "$out_dir" <<'PY'
import importlib
import sys
from pathlib import Path

root = Path(sys.argv[1])
out_dir = sys.argv[2]
if out_dir:
    sys.path.insert(0, out_dir)
for sub, mod in [
    ("m1_bf16", "h3_fa_bf16_ext"),
    ("m43_fused_hif8", "h3_fa_m43_ext"),
    ("m43_bsa_hif8", "h3_fa_m43_bsa_ext"),
]:
    sys.path.insert(0, str(root / "experimental/h3_attn_a5/kernels" / sub / "build"))
    m = importlib.import_module(mod)
    print(f"[OK] Imported {mod} from {m.__file__}")
PY
