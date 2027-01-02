#!/usr/bin/env bash
set -euo pipefail

# One-command 8 x Ascend 910B3 T2VA launcher for MAGI-2 (482B) using the verified S9 full-stack optimizations.
# Example:
#   MODEL_PATH=/path/to/MAGI-2-482B bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_t2va.sh
#   MODEL_PATH=/path/to/MAGI-2-482B RESOLUTION=720p PROMPT="A cinematic rainy street at night." \
#     bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_t2va.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

export TASK_TYPE="t2va"
if [[ -z "${PROMPT:-}" && -z "${PROMPT_FILE:-}" ]]; then
  export PROMPT_FILE="${REPO_ROOT}/example/diffusers/assets/magi2_482b/sample_enhanced_t2v.json"
fi
export RESOLUTION="${RESOLUTION:-540p}"
export FPS="${FPS:-25}"
export CLIP_SECONDS="${CLIP_SECONDS:-10}"

exec bash "${SCRIPT_DIR}/infer_magi2_482b_910b3_sp8_opt.sh" "$@"
