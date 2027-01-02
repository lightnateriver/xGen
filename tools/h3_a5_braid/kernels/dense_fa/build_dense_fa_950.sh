#!/usr/bin/env bash
set -euo pipefail
# Standalone Ascend 950DT Dense FA builder (m43_fused_hif8, 100% Dense FA ONLY).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${H3_DENSE_FA_SO_DIR:-$SCRIPT_DIR/build}"
SOC_VERSION="${SOC_VERSION:-Ascend950DT_9582}"

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  for cand in /usr/local/Ascend/cann-9.3.0.P253 /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann; do
    if [ -d "$cand" ]; then export ASCEND_HOME_PATH="$cand"; break; fi
  done
fi
[ -f "${ASCEND_HOME_PATH:-}/set_env.sh" ] && source "${ASCEND_HOME_PATH}/set_env.sh" || true
[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && source /usr/local/Ascend/ascend-toolkit/set_env.sh || true

mkdir -p "$OUT_DIR"
for k in m43_fused_hif8; do
  echo "=== Building dense FA kernel: $k (SOC=$SOC_VERSION) ==="
  KSRC="$SCRIPT_DIR/$k"
  KBLD="$OUT_DIR/_cmake_$k"
  mkdir -p "$KBLD"
  cmake -S "$KSRC" -B "$KBLD" -DSOC_VERSION="$SOC_VERSION" -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
  cmake --build "$KBLD" -j "$(nproc 2>/dev/null || echo 16)"
  cp -f "$KBLD"/h3_fa_*.so "$OUT_DIR/"
done

ls -lh "$OUT_DIR"/h3_fa_*.so
OBJDUMP="$(find /usr/local/Ascend -name llvm-objdump 2>/dev/null | head -n 1 || true)"
if [ -n "$OBJDUMP" ]; then
  for so in "$OUT_DIR"/h3_fa_*.so; do
    cnt="$("$OBJDUMP" -d "$so" 2>/dev/null | grep -c '<unknown>' || true)"
    echo "[OBJCHECK] $(basename "$so") unknown_insn=$cnt"
  done
fi
if [ -e /dev/davinci_manager ]; then
  python3 - "$OUT_DIR" << 'PY'
import sys, torch, torch_npu
sys.path.insert(0, sys.argv[1])
import h3_fa_m43_ext
print("[BUILD_OK]", h3_fa_m43_ext.__file__)
PY
else
  nm -D "$OUT_DIR"/h3_fa_m43_ext*.so | grep " T PyInit_h3_fa_m43_ext$" >/dev/null
  echo "[BUILD_OK_CPU_ONLY] PyInit_h3_fa_m43_ext verified (no /dev/davinci_manager mounted)"
fi
