#!/usr/bin/env bash
# Backwards-compatible entry point. Build from xgen_ops or install a matching local wheel.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
python_bin="${PYTHON:-python}"
source_path="${1:-$root/../xgen_ops}"
if [[ -d "$source_path" && -f "$source_path/xgen_ops/loader.py" ]]; then
    exec "$python_bin" -m pip install --no-deps --no-build-isolation -e "$source_path"
elif [[ -f "$source_path" && "$source_path" == *.whl ]]; then
    exec "$python_bin" -m pip install --no-deps --force-reinstall "$source_path"
fi
echo "Expected an xgen_ops checkout or wheel at $source_path. See x_base/NPU_FUSION.md." >&2
exit 2
