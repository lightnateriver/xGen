#!/usr/bin/env bash
set -euo pipefail

# One-command 8 x Ascend 910B3 I2VA (first-frame image-to-video+audio) launcher for MAGI-2 (482B).
# Example:
#   MODEL_PATH=/path/to/MAGI-2-482B bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_i2va.sh
#   MODEL_PATH=/path/to/MAGI-2-482B IMAGE_PATH=/path/to/frame.png PROMPT_FILE=/path/to/prompt.txt \
#     bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_i2va.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

export TASK_TYPE="i2va"
if [[ -z "${PROMPT:-}" && -z "${PROMPT_FILE:-}" ]]; then
  export PROMPT_FILE="${REPO_ROOT}/example/diffusers/assets/magi2_482b/sample_000.txt"
fi
export IMAGE_PATH="${IMAGE_PATH:-${REPO_ROOT}/example/diffusers/assets/magi2_482b/sample_000.jpeg}"
export RESOLUTION="${RESOLUTION:-540p}"
export FPS="${FPS:-25}"
export CLIP_SECONDS="${CLIP_SECONDS:-10}"

exec bash "${SCRIPT_DIR}/infer_magi2_482b_910b3_sp8_opt.sh" "$@"
