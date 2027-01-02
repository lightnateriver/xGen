#!/usr/bin/env bash
# Build MAGI-2 (482B) custom Ascend C fused vector kernels (libmagi2_fused_ops.so)
# for Ascend 910B3 (dav-2201, CANN 9.1+ / PyTorch 2.10 / torch_npu).
# Usage: bash tools/build_magi2_910b3_ops.sh [--out ./build/magi2-npu]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/x_base/x_base/operator/npu_fusion/magi2_ops"
OUT_DIR="${OUT_DIR:-$ROOT/build/magi2-npu}"
PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
fi
BUILD_JOBS="${BUILD_JOBS:-4}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --out) OUT_DIR="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash tools/build_magi2_910b3_ops.sh [--out ./build/magi2-npu]"
            exit 0 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
: "${ASCEND_HOME_PATH:?Source the installed CANN set_env.sh first}"

cmake -S "$SRC" -B "$OUT_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$(command -v "$PYTHON")"
cmake --build "$OUT_DIR" --parallel "$BUILD_JOBS" --target magi2_fused_ops

echo "[magi2] built: $OUT_DIR/libmagi2_fused_ops.so"
