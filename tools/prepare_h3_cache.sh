#!/usr/bin/env bash
# Prepare the paired 20-step Ref2VA assets on the first visible, allocated NPU.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if [[ $# != 0 ]]; then
    echo 'Usage: H3_MODEL=/path/to/base bash tools/prepare_h3_cache.sh' >&2
    exit 2
fi
: "${ASCEND_HOME_PATH:?Source CANN set_env.sh first}"
model="${H3_MODEL:-$root/weights/base}"
dit="${H3_DIT:-$root/model-cache/base-ref2va}"
table="${H3_ADALN:-$root/model-cache/ref2va-21step.safetensors}"
for file in "$model/model_index.json" "$model/transformer_ref/config.json"; do
    [[ -s "$file" ]] || { echo "Missing $file. Provide the full Diffusers Base model." >&2; exit 1; }
done
for path in "$dit" "$table" "$table.json"; do
    if [[ -e "$path" || -L "$path" ]]; then
        echo "Will not overwrite $path. To rebuild, set both H3_DIT and H3_ADALN to new paths." >&2
        exit 1
    fi
done
export XGEN_DEVICE=npu HF_HUB_OFFLINE=1
export PYTHONPATH="$root/x_base:$root/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
python tools/adaln_cache/prepare_h3_base_cache.py --source "$model/transformer_ref" \
    --model-variant Ref2VA --steps 20 --output "$table" --stripped-output "$dit"
test -s "$dit/config.json"
test -s "$table"
printf 'Prepared Ref2VA 20 steps, 21 points. Keep this pair together.\nexport H3_DIT=%q H3_ADALN=%q\n' "$dit" "$table"
