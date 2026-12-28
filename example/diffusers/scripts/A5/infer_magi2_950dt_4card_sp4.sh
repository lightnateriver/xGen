#!/usr/bin/env bash
# 4 x Ascend 950 DT (96 GiB/card, single 4-NPU UB domain):
#   SP=4 (TP=1, CFG=1) -> exact topology match to vLLM-Omni NPU recipe
#   Qwen3.5-27B TP=4 (~13.5 GiB/card + 60.1 GiB DiT = 73.6 GiB during text encode, zero DiT CPU swap;
#   offloaded after text encode to keep full HBM headroom during DiT sampling).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
MODEL_PATH="${MODEL_PATH:-/mnt/sfs_turbo/models/MAGI-2-preview}"
SAVE_PATH="${SAVE_PATH:-./outputs/magi2_272p_4card_sp4.mp4}"
RESOLUTION="${RESOLUTION:-272p}"
STEPS="${STEPS:-100}"
PROMPT="${PROMPT:-A red fox walks through fresh snow while wind moves the pine branches.}"
IMAGE_ARG=()
if [[ -n "${IMAGE_PATH:-}" ]]; then
  IMAGE_ARG=(--image "${IMAGE_PATH}")
fi

export PYTHONPATH="${REPO_ROOT}/x_base:${REPO_ROOT}/x_diffusers:${PYTHONPATH:-}"
export XGEN_DEVICE=npu
export XGEN_ASCEND_SOC="${XGEN_ASCEND_SOC:-Ascend950DT_9582}"
export TORCH_NPU_DEVICE_CAPABILITY="${TORCH_NPU_DEVICE_CAPABILITY:-8.0}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
unset HCCL_NPU_SOCKET_PORT_RANGE

export COMBINED_ENABLE=1
export TASK_QUEUE_ENABLE=2
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_OP_EXPANSION_MODE=AI_CPU
export HCCL_BUFFSIZE=512

torchrun --nproc_per_node=4 --master_port="${MASTER_PORT:-29602}" \
  "${REPO_ROOT}/example/diffusers/infer_magi2.py" \
  --model_path "${MODEL_PATH}" \
  --prompt "${PROMPT}" \
  "${IMAGE_ARG[@]}" \
  --resolution "${RESOLUTION}" \
  --num_inference_steps "${STEPS}" \
  --cfg_parallel_size 1 \
  --ulysses_degree 4 \
  --tensor_parallel_size 1 \
  --text_encoder_tp 4 \
  --vae_parallel \
  --no-text_encoder_resident \
  --cache_step_metadata \
  --fuse_moe_w13 \
  --save_path "${SAVE_PATH}" \
  "$@"
