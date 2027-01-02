#!/usr/bin/env bash
set -euo pipefail

# 8 x Ascend 910B3 (64 GiB/card) MAGI-2 482B unified optimized launcher (SP8 + EP8 + W8A8 + Dense VcLaser v6 + 5 AscendC Fused Ops).
# Redlines strictly honored:
#   - 100% Dense Attention (zero sparsity)
#   - Zero DiT Cache / step skipping
#   - EAR_VAE & Audio DiT slices strictly FP32/BF16 (never quantized)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

# Optional: auto-source local H3/VcLaser NPU environment if built via tools/install_h3_npu.sh
if [[ -f "${REPO_ROOT}/build/h3-npu/env.sh" && -z "${MAGI2_SKIP_AUTO_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/build/h3-npu/env.sh"
fi

MODEL_PATH="${MODEL_PATH:-${MAGI2_CKPT_ROOT:-${REPO_ROOT}/ckpt}}"
TASK_TYPE="${TASK_TYPE:-t2va}"           # t2va | i2va | r2va | auto
RESOLUTION="${RESOLUTION:-540p}"         # 540p | 720p
ASPECT_RATIO="${ASPECT_RATIO:-16:9}"
FPS="${FPS:-25}"                         # 25 | 12.5
CLIP_SECONDS="${CLIP_SECONDS:-10}"
SEED="${SEED:-42}"
VIDEO_DECODER="${VIDEO_DECODER:-turbo}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/magi2_482b_${TASK_TYPE}_${RESOLUTION}_opt}"
MASTER_PORT="${MASTER_PORT:-29620}"

export XGEN_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export PYTHONPATH="${REPO_ROOT}/x_base:${REPO_ROOT}/x_diffusers:${PYTHONPATH:-}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-1800}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export COMBINED_ENABLE="${COMBINED_ENABLE:-1}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# --- Verified 8x 910B3 Optimization Stack (S9 Unified) ---
export MAGI2_NUMA_BIND="${MAGI2_NUMA_BIND:-1}"
export MAGI2_DIRECT_H2D="${MAGI2_DIRECT_H2D:-1}"
export MAGI2_PREFAULT_HOST="${MAGI2_PREFAULT_HOST:-1}"
export MAGI2_RESIDENT_MOE_LAYERS="${MAGI2_RESIDENT_MOE_LAYERS:-auto}"
# Keep peak_reserved safely under 53 GiB on 64 GiB 910B3 to avoid NPUCachingAllocator compaction pauses:
#   540p T2VA/I2VA (~115K tokens): 14.0 GiB; 540p R2VA (~135K tokens): 16.0 GiB; 720p (~228K-249K tokens): 30.0 GiB.
if [[ -z "${MAGI2_HBM_RESERVE_GIB:-}" ]]; then
  if [[ "${RESOLUTION}" == "720p" ]]; then
    export MAGI2_HBM_RESERVE_GIB="30.0"
  elif [[ "${TASK_TYPE}" == "r2va" ]]; then
    export MAGI2_HBM_RESERVE_GIB="16.0"
  else
    export MAGI2_HBM_RESERVE_GIB="14.0"
  fi
fi
export MAGI2_QWEN_TP="${MAGI2_QWEN_TP:-1}"
export MAGI2_REF_VAE_PARALLEL="${MAGI2_REF_VAE_PARALLEL:-1}"
export MAGI2_VAE_PARALLEL="${MAGI2_VAE_PARALLEL:-1}"
export MAGI2_FFMPEG_PRESET="${MAGI2_FFMPEG_PRESET:-faster}"
export MAGI2_QUANT_MOE="${MAGI2_QUANT_MOE:-w8a8}"
export MAGI2_QUANT_LINEAR="${MAGI2_QUANT_LINEAR:-w8a8}"
export MAGI2_QUANT_NZ="${MAGI2_QUANT_NZ:-0}"
export MAGI2_ASYNC_OVERLAP="${MAGI2_ASYNC_OVERLAP:-1}"
export MAGI2_CUSTOM_FUSED_OPS="${MAGI2_CUSTOM_FUSED_OPS:-1}"
export MAGI2_MHC_FAST_RSTD="${MAGI2_MHC_FAST_RSTD:-1}"
export MAGI2_NPU_QUEUE_LAG="${MAGI2_NPU_QUEUE_LAG:-1}"

# Dense VcLaser v6 + Fused FP32 Attention Sink (100% dense; step 0 kept in exact BF16 FA)
export MAGI2_VCLASER_ATTN="${MAGI2_VCLASER_ATTN:-1}"
export MAGI2_VCLASER_MIN_STEP="${MAGI2_VCLASER_MIN_STEP:-1}"
export MAGI2_VCLASER_PV7_MIN_STEP="${MAGI2_VCLASER_PV7_MIN_STEP:-3}"
export MAGI2_VCLASER_KGROUP="${MAGI2_VCLASER_KGROUP:-32}"
if [[ -n "${MAGI2_VCLASER_OPP_PATH:-}" ]]; then
  export ASCEND_CUSTOM_OPP_PATH="${MAGI2_VCLASER_OPP_PATH}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
fi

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

[[ -n "${SAVE_PATH:-}" ]] && ARGS+=(--save-path "${SAVE_PATH}")
[[ -n "${IMAGE_PATH:-}" ]] && ARGS+=(--image "${IMAGE_PATH}")
[[ -n "${REFERENCE_GROUPS:-}" ]] && ARGS+=(--reference-groups "${REFERENCE_GROUPS}")
if [[ -n "${REFERENCE_IMAGES:-}" ]]; then
  # shellcheck disable=SC2206
  REF_IMG_ARR=(${REFERENCE_IMAGES})
  ARGS+=(--reference-images "${REF_IMG_ARR[@]}")
fi
if [[ -n "${REFERENCE_VIDEOS:-}" ]]; then
  # shellcheck disable=SC2206
  REF_VID_ARR=(${REFERENCE_VIDEOS})
  ARGS+=(--reference-videos "${REF_VID_ARR[@]}")
fi
if [[ -n "${REFERENCE_AUDIOS:-}" ]]; then
  # shellcheck disable=SC2206
  REF_AUD_ARR=(${REFERENCE_AUDIOS})
  ARGS+=(--reference-audios "${REF_AUD_ARR[@]}")
fi
[[ -n "${TEXT_FEATURES:-}" ]] && ARGS+=(--text-features "${TEXT_FEATURES}")
[[ -n "${SUMMARY_JSON:-}" ]] && ARGS+=(--summary-json "${SUMMARY_JSON}")

if [[ "${ENHANCE_PROMPT:-0}" == "1" ]]; then
  ARGS+=(--enhance-prompt)
  [[ -n "${MAGI2_PE_BASE_URL:-}" ]] && ARGS+=(--pe-base-url "${MAGI2_PE_BASE_URL}")
  [[ -n "${MAGI2_PE_MODEL:-}" ]] && ARGS+=(--pe-model "${MAGI2_PE_MODEL}")
  [[ -n "${MAGI2_PE_RESPONSE_MODE:-}" ]] && ARGS+=(--pe-response-mode "${MAGI2_PE_RESPONSE_MODE}")
fi

exec python -m torch.distributed.run \
  --standalone --nnodes=1 --nproc-per-node=8 --master-port="${MASTER_PORT}" \
  "${REPO_ROOT}/example/diffusers/infer_magi2_482b.py" "${ARGS[@]}" "$@"
