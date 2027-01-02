#!/usr/bin/env bash
set -euo pipefail

# 8 x Ascend 910B3 (64 GiB/card) MAGI-2 482B launcher (DiT Attention SP8 + BlockPrefetch).
# Supports T2VA, I2VA, and R2VA at 10s (configurable via env vars).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

MODEL_PATH="${MODEL_PATH:-${MAGI2_CKPT_ROOT:-${REPO_ROOT}/ckpt}}"
TASK_TYPE="${TASK_TYPE:-t2va}"           # t2va | i2va | r2va | auto
RESOLUTION="${RESOLUTION:-540p}"         # 540p | 720p
ASPECT_RATIO="${ASPECT_RATIO:-16:9}"
FPS="${FPS:-25}"                         # 25 | 12.5
CLIP_SECONDS="${CLIP_SECONDS:-10}"
SEED="${SEED:-42}"
VIDEO_DECODER="${VIDEO_DECODER:-turbo}"  # turbo | wan
TEXT_ENCODER_MODE="${TEXT_ENCODER_MODE:-npu-stream}"  # npu-stream | cpu | auto | device
ENHANCE_PROMPT="${ENHANCE_PROMPT:-0}"    # 1 to enable official PE (requires MAGI2_PE_API_KEY)
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/magi2_482b_${TASK_TYPE}}"
MASTER_PORT="${MASTER_PORT:-29600}"

export XGEN_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="${REPO_ROOT}/x_diffusers:${REPO_ROOT}/x_base:${PYTHONPATH:-}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-240}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

ARGS=(
  --device npu
  --sp 8
  --block-prefetch
  --model-path "${MODEL_PATH}"
  --task-type "${TASK_TYPE}"
  --resolution "${RESOLUTION}"
  --aspect-ratio "${ASPECT_RATIO}"
  --fps "${FPS}"
  --seconds "${CLIP_SECONDS}"
  --seed "${SEED}"
  --video-decoder "${VIDEO_DECODER}"
  --text-encoder-mode "${TEXT_ENCODER_MODE}"
  --save-latents
  --output "${OUTPUT_DIR}"
)

if [[ -n "${PROMPT_FILE:-}" ]]; then
  ARGS+=(--prompt-file "${PROMPT_FILE}")
elif [[ -n "${PROMPT:-}" ]]; then
  ARGS+=(--prompt "${PROMPT}")
else
  echo "ERROR: Set PROMPT_FILE or PROMPT before running this script." >&2
  exit 1
fi

if [[ -n "${IMAGE_PATH:-}" ]]; then
  ARGS+=(--image "${IMAGE_PATH}")
fi

if [[ -n "${REFERENCE_GROUPS:-}" ]]; then
  ARGS+=(--reference-groups "${REFERENCE_GROUPS}")
fi

if [[ -n "${TEXT_FEATURES:-}" ]]; then
  ARGS+=(--text-features "${TEXT_FEATURES}")
fi

if [[ -n "${SUMMARY_JSON:-}" ]]; then
  ARGS+=(--summary-json "${SUMMARY_JSON}")
fi

if [[ "${ENHANCE_PROMPT}" == "1" ]]; then
  ARGS+=(--enhance-prompt)
  [[ -n "${MAGI2_PE_BASE_URL:-}" ]] && ARGS+=(--pe-base-url "${MAGI2_PE_BASE_URL}")
  [[ -n "${MAGI2_PE_MODEL:-}" ]] && ARGS+=(--pe-model "${MAGI2_PE_MODEL}")
  [[ -n "${MAGI2_PE_RESPONSE_MODE:-}" ]] && ARGS+=(--pe-response-mode "${MAGI2_PE_RESPONSE_MODE}")
fi

exec python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=8 --master-port="${MASTER_PORT}" \
  "${REPO_ROOT}/example/diffusers/infer_magi2_482b.py" "${ARGS[@]}" "$@"
