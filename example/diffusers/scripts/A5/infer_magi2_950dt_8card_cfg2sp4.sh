#!/usr/bin/env bash
# Recommended 8 x Ascend 950 DT (96 GiB/card, dual 4-NPU UB domains 0-3 / 4-7):
#   CFG=2 x SP=4 (TP=1) -> 3 MoE heads (768 experts <= 1024) per card, zero cross-UB-domain All-to-All
#
# PRESET presets (override via PRESET=... or first positional arg, zero DiT Cache):
#   bf16_exact   (default) W13 + step_cache + fused_qkv_norm_rope -> bit-exact vs native vllm-omni (+inf dB)
#   bf16_fast              + 2D tiled fused_swiglu7 + fused_mhc  -> 540p ~265.7s, SSIM 0.9501, 72.5 GiB
#   mxfp8_dense            bf16_fast + 304 dense linears MXFP8   -> 540p ~255.6s, 69.2 GiB
#   mxfp8_full             mxfp8_dense + 36 MoE MXFP8 + res TE   -> 540p ~249.4s, 52.1 GiB (272p 62.8s / 44.2 GiB)
#
# Note (EulerOS host + Ubuntu container): mount /etc/libibverbs.d/hrn5.driver and
# /usr/lib64/libhrn5-rdmav34.so (symlinked into /usr/lib/aarch64-linux-gnu/libibverbs/) for 8-card HCCL.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/mnt/sfs_turbo/models/MAGI-2-preview}"
SAVE_PATH="${SAVE_PATH:-./outputs/magi2_540p_8card_cfg2sp4.mp4}"
RESOLUTION="${RESOLUTION:-540p}"
STEPS="${STEPS:-100}"
PROMPT="${PROMPT:-A red fox walks through fresh snow while wind moves the pine branches.}"

if [[ $# -gt 0 && "${1}" != -* ]]; then
  PRESET="${PRESET:-$1}"
  shift
else
  PRESET="${PRESET:-bf16_exact}"
fi

PRESET_ARGS=()
case "${PRESET}" in
  bf16_exact)
    PRESET_ARGS=(--no-text_encoder_resident --fused_qkv_norm_rope)
    ;;
  bf16_fast)
    PRESET_ARGS=(--no-text_encoder_resident --fused_qkv_norm_rope --fused_swiglu7 --fused_mhc)
    ;;
  mxfp8_dense)
    PRESET_ARGS=(--no-text_encoder_resident --fused_qkv_norm_rope --fused_swiglu7 --fused_mhc --quant_mode mxfp8)
    ;;
  mxfp8_full)
    PRESET_ARGS=(--text_encoder_resident --fused_qkv_norm_rope --fused_swiglu7 --fused_mhc --quant_mode mxfp8 --quant_moe)
    ;;
  *)
    echo "Unknown PRESET='${PRESET}'. Choose from: bf16_exact | bf16_fast | mxfp8_dense | mxfp8_full" >&2
    exit 2
    ;;
esac

IMAGE_ARG=()
if [[ -n "${IMAGE_PATH:-}" ]]; then
  IMAGE_ARG=(--image "${IMAGE_PATH}")
fi

export LD_LIBRARY_PATH="/usr/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="${REPO_ROOT}/x_base:${REPO_ROOT}/x_diffusers:${PYTHONPATH:-}"
export XGEN_DEVICE=npu
export XGEN_ASCEND_SOC="${XGEN_ASCEND_SOC:-Ascend950DT_9582}"
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-8.0}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
unset HCCL_NPU_SOCKET_PORT_RANGE

export COMBINED_ENABLE=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_OP_EXPANSION_MODE=AI_CPU
export HCCL_BUFFSIZE=512

echo "[magi2-950dt] PRESET=${PRESET} RESOLUTION=${RESOLUTION} STEPS=${STEPS} SAVE_PATH=${SAVE_PATH}" >&2

torchrun --nproc_per_node=8 --master_port="${MASTER_PORT:-29601}" \
  "${REPO_ROOT}/example/diffusers/infer_magi2.py" \
  --model_path "${MODEL_PATH}" \
  --prompt "${PROMPT}" \
  "${IMAGE_ARG[@]}" \
  --resolution "${RESOLUTION}" \
  --num_inference_steps "${STEPS}" \
  --cfg_parallel_size 2 \
  --ulysses_degree 4 \
  --tensor_parallel_size 1 \
  --text_encoder_tp 8 \
  --vae_parallel \
  --cache_step_metadata \
  --fuse_moe_w13 \
  "${PRESET_ARGS[@]}" \
  --save_path "${SAVE_PATH}" \
  "$@"
