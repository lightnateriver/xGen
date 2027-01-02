#!/usr/bin/env bash
set -euo pipefail

# One-command 8 x Ascend 910B3 R2VA (multi-reference image/video/audio) launcher for MAGI-2 (482B).
# Examples:
#   # Single or multi-image reference:
#   MODEL_PATH=/path/to/MAGI-2-482B \
#   PROMPT_FILE=/path/to/prompt.txt \
#   REFERENCE_IMAGES="/path/to/ref01.png /path/to/ref02.png /path/to/ref03.png /path/to/ref04.png /path/to/ref05.png" \
#     bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_r2va.sh
#
#   # Structured reference_groups JSON (images + videos + audios):
#   MODEL_PATH=/path/to/MAGI-2-482B PROMPT_FILE=/path/to/prompt.txt REFERENCE_GROUPS=/path/to/refs.json \
#     bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_r2va.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${REFERENCE_GROUPS:-}" && -z "${REFERENCE_IMAGES:-}" && -z "${REFERENCE_VIDEOS:-}" && -z "${REFERENCE_AUDIOS:-}" ]]; then
  echo "ERROR: R2VA requires REFERENCE_GROUPS or at least one of REFERENCE_IMAGES / REFERENCE_VIDEOS / REFERENCE_AUDIOS." >&2
  echo "Example: MODEL_PATH=/path/to/MAGI-2-482B PROMPT_FILE=/path/to/prompt.txt REFERENCE_IMAGES='/path/ref01.png' bash $0" >&2
  exit 1
fi

export TASK_TYPE="r2va"
export RESOLUTION="${RESOLUTION:-540p}"
export FPS="${FPS:-25}"
export CLIP_SECONDS="${CLIP_SECONDS:-10}"

exec bash "${SCRIPT_DIR}/infer_magi2_482b_910b3_sp8_opt.sh" "$@"
