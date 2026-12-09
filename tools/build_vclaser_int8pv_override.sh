#!/usr/bin/env bash
# Build the isolated dense VcLaser v6 (8-bit/7-bit INT8-PV + K-Group 4096) OPP
# override directory from source for Ascend 910B1 / 910B2 / 910B3 / 910C.
#
# Usage:
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   bash tools/build_vclaser_int8pv_override.sh [--soc Ascend910B1|Ascend910B2|Ascend910B3|Ascend910_9392] \
#       [--stock-opp /path/to/packages/vendors/vc_laser_quant_pv_runtime_cores] \
#       [--out /path/to/output_override_dir]
#
# No NPU device computation is executed; opc compiles purely on CPU.
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$ROOT/x_base/x_base/operator/vc_laser_int8pv"
PARAM_JSON="$SRC_DIR/VcLaserQuantPvRuntimeCoresAttention_eb23b0c410afe2ca572fa62265eb7370_param.json"
PYTHON="${PYTHON:-python}"
if ! command -v "$PYTHON" >/dev/null 2>&1 && command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
fi

SOC_VERSION="${SOC_VERSION:-}"
STOCK_OPP="${H3_VC_ATTN_STOCK_DIR:-}"
OUT_DIR="${OUT_DIR:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc|--soc_version)
            SOC_VERSION="$2"; shift 2 ;;
        --stock-opp|--stock_opp)
            STOCK_OPP="$2"; shift 2 ;;
        --out|--output)
            OUT_DIR="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,12p' "$0"; exit 0 ;;
        *)
            echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

: "${ASCEND_HOME_PATH:?Source the installed CANN set_env.sh first}"
command -v opc >/dev/null 2>&1 || { echo "ERROR: 'opc' compiler not found in PATH" >&2; exit 1; }

normalize_soc() {
    local raw="$1"
    raw="${raw// /}"
    case "$raw" in
        Ascend910B1|910B1|ascend910b1) echo "Ascend910B1" ;;
        Ascend910B2|910B2|ascend910b2) echo "Ascend910B2" ;;
        Ascend910B2C|910B2C|ascend910b2c) echo "Ascend910B2C" ;;
        Ascend910B3|910B3|ascend910b3) echo "Ascend910B3" ;;
        Ascend910B4|910B4|ascend910b4) echo "Ascend910B4" ;;
        Ascend910_93*) echo "$raw" ;;
        910_93*) echo "Ascend${raw}" ;;
        *) echo "$raw" ;;
    esac
}

detect_soc() {
    # 1) Try npu-smi board/info (CPU-only, does not initialize PyTorch NPU context)
    if command -v npu-smi >/dev/null 2>&1; then
        local chip=""
        chip="$(npu-smi info -t board -i 0 -c 0 2>/dev/null | awk -F: '/Chip Name/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2; exit}' || true)"
        if [[ -z "$chip" ]]; then
            chip="$(npu-smi info 2>/dev/null | grep -oE '(Ascend)?910(_93[0-9]{2}|B[1-4]C?)' | head -n 1 || true)"
        fi
        if [[ -n "$chip" ]]; then
            normalize_soc "$chip"
            return 0
        fi
    fi
    # 2) Fallback to torch_npu device name
    local py_soc=""
    py_soc="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PYTHON" -c '
import torch, torch_npu
print(torch.npu.get_device_name(0))
' 2>/dev/null | tail -n 1 || true)"
    if [[ -n "$py_soc" ]]; then
        normalize_soc "$py_soc"
        return 0
    fi
    return 1
}

if [[ -z "$SOC_VERSION" ]]; then
    SOC_VERSION="$(detect_soc || true)"
fi
SOC_VERSION="$(normalize_soc "$SOC_VERSION")"
if [[ -z "$SOC_VERSION" ]]; then
    echo "ERROR: Could not auto-detect Ascend SoC. Pass --soc Ascend910B1|Ascend910B2|Ascend910B3|Ascend910_9392" >&2
    exit 1
fi

case "$SOC_VERSION" in
    Ascend910B*)
        OPP_ARCH="ascend910b"
        ;;
    Ascend910_93*)
        OPP_ARCH="ascend910_93"
        ;;
    *)
        echo "ERROR: Unsupported SOC_VERSION='$SOC_VERSION' (expected Ascend910B1/B2/B2C/B3/B4 or Ascend910_93*)" >&2
        exit 1
        ;;
esac

discover_stock_opp() {
    # 1) Search entries already in ASCEND_CUSTOM_OPP_PATH
    local IFS=':'
    for entry in ${ASCEND_CUSTOM_OPP_PATH:-}; do
        if [[ -d "$entry/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/dynamic" ]]; then
            echo "$entry"
            return 0
        fi
    done
    # 2) Search relative to installed vc_attention package
    local found=""
    found="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$PYTHON" - <<'PY' 2>/dev/null || true
import importlib.util
from pathlib import Path
spec = importlib.util.find_spec("vc_attention")
if spec and spec.origin:
    root = Path(spec.origin).resolve().parent
    for base in (root, root.parent, root.parent.parent):
        bdir = base / "build" / "ascend_expcast_install"
        if bdir.is_dir():
            for cand in sorted(bdir.glob("*/attention_install/packages/vendors/vc_laser_quant_pv_runtime_cores")):
                if (cand / "op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/dynamic").is_dir():
                    print(cand)
                    raise SystemExit(0)
PY
)"
    if [[ -n "$found" && -d "$found" ]]; then
        echo "$found"
        return 0
    fi
    return 1
}

if [[ -z "$STOCK_OPP" ]]; then
    STOCK_OPP="$(discover_stock_opp || true)"
fi
if [[ -z "$STOCK_OPP" || ! -d "$STOCK_OPP/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/dynamic" ]]; then
    echo "ERROR: Could not locate stock 'vc_laser_quant_pv_runtime_cores' OPP directory." >&2
    echo "       Install vc-attention first, or pass --stock-opp /path/to/packages/vendors/vc_laser_quant_pv_runtime_cores" >&2
    exit 1
fi

SOC_TAG="$(echo "$SOC_VERSION" | tr '[:upper:]' '[:lower:]')"
OUT_DIR="${OUT_DIR:-$ROOT/build/vclaser_int8pv_override_${SOC_TAG}}"

echo "[VcLaser v6] SOC_VERSION : $SOC_VERSION (OPP_ARCH=$OPP_ARCH)"
echo "[VcLaser v6] STOCK_OPP   : $STOCK_OPP"
echo "[VcLaser v6] OUT_DIR     : $OUT_DIR"

rm -rf "$OUT_DIR"
mkdir -p "$(dirname "$OUT_DIR")"
cp -a "$STOCK_OPP" "$OUT_DIR"

IMPL_DIR="$OUT_DIR/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl"
ATTN_DIR="$IMPL_DIR/ascendc/vc_laser_quant_pv_runtime_cores_attention"
for f in \
    AddressMappingForwardOnline.h \
    AddressMappingVectorForwardOnline.h \
    CubeForward.h \
    VectorForward.h \
    vc_laser_int8pv_vec.h \
    vc_laser_probability_ub_gap.h \
    vc_laser_quant_pv_runtime_cores_attention.cpp; do
    cp -f "$SRC_DIR/$f" "$ATTN_DIR/$f"
done

# Marker header checked by x_base.operator.vc_attention.is_vc_int8pv_ready()
cp -f "$SRC_DIR/vc_laser_int8pv_vec.h" "$IMPL_DIR/vc_laser_int8pv_vec.h"

TMP_OPC="$(mktemp -d "${TMPDIR:-/tmp}/vclaser_v6_opc.XXXXXX")"
trap 'rm -rf "$TMP_OPC"' EXIT

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
opc "$IMPL_DIR/dynamic/vc_laser_quant_pv_runtime_cores_attention.py" \
    --main_func=vc_laser_quant_pv_runtime_cores_attention \
    --input_param="$PARAM_JSON" \
    --soc_version="$SOC_VERSION" \
    --output="$TMP_OPC" \
    --impl_mode=high_performance,optional \
    --simplified_key_mode=0 \
    --op_mode=dynamic

DST_KERNEL_DIR="$OUT_DIR/op_impl/ai_core/tbe/kernel/$OPP_ARCH/vc_laser_quant_pv_runtime_cores_attention"
mkdir -p "$DST_KERNEL_DIR"
cp -f "$TMP_OPC"/VcLaserQuantPvRuntimeCoresAttention_*.o "$DST_KERNEL_DIR/"
cp -f "$TMP_OPC"/VcLaserQuantPvRuntimeCoresAttention_*.json "$DST_KERNEL_DIR/"

test -s "$DST_KERNEL_DIR/VcLaserQuantPvRuntimeCoresAttention_eb23b0c410afe2ca572fa62265eb7370.o"
test -s "$DST_KERNEL_DIR/VcLaserQuantPvRuntimeCoresAttention_eb23b0c410afe2ca572fa62265eb7370.json"

echo ""
echo "[VcLaser v6] Build SUCCEEDED for $SOC_VERSION:"
ls -lh "$DST_KERNEL_DIR"/VcLaserQuantPvRuntimeCoresAttention_*
echo ""
echo "Enable at runtime with:"
echo "  export H3_VC_ATTN_OPT=1"
echo "  export H3_VC_ATTN_OPT_DIR=\"$OUT_DIR\""
echo "  export H3_VC_ATTN_STOCK_DIR=\"$STOCK_OPP\""
