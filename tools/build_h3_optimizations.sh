#!/usr/bin/env bash
# Build all 8 Ascend C npu_fusion operator libraries for MiniMax-H3 on Linux aarch64
# (Ascend 910B1 / 910B2 / 910B3 / 910C, CANN 9.1+ / torch 2.10 / torch_npu).
# Usage: bash tools/build_h3_optimizations.sh
# Optional overrides: PYTHON=python3 BUILD_JOBS=8 H3_NPU_ARCH=dav-2201
# No device inference is launched here.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
KERNELS="$ROOT/x_base/x_base/operator/npu_fusion"
PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
fi
BUILD_JOBS="${BUILD_JOBS:-4}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
: "${ASCEND_HOME_PATH:?Source the installed CANN set_env.sh first}"

build() {
    local project="$1"
    shift
    cmake -S "$KERNELS/$project" -B "$KERNELS/$project/build" \
        -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v "$PYTHON")"
    cmake --build "$KERNELS/$project/build" --parallel "$BUILD_JOBS" --target "$@"
}

build f1b h3_swiglu_quant_reuse
build f2a h3_gate_residual
build f2_nq2 h3_norm_affine_quant2_cached
build f3 h3_partial_rope
build f4 h3_phaa_layout
build f4_preprocess h3_phaa_preprocess
build f4_merge_quant h3_merge_quant
build f5_quanta2a h3_quanta2a_ops
