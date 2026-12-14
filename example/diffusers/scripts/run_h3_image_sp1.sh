#!/usr/bin/env bash
# Use one visible 910B3. Requires a working xGen NPU install, CANN and H3-Image weights.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
root=$(cd "$here/../../.." && pwd)
: "${H3_IMAGE_MODEL:?Set the H3-Image model directory}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select a single available card}"
[[ "$ASCEND_RT_VISIBLE_DEVICES" =~ ^[0-9]+$ ]] || { echo "Select exactly one NPU" >&2; exit 2; }
profile=${1:-fast}
side=${2:-1024}
[[ $# -ge 2 ]] || { echo "Usage: $0 before|decode|fast 1024|2048|4096 --prompt TEXT --save_path FILE [options]" >&2; exit 2; }
shift 2
case "$side" in 1024|2048|4096) ;; *) echo "Unknown square resolution" >&2; exit 2;; esac
export XGEN_DEVICE=npu OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$root/x_base:$root/x_diffusers:${PYTHONPATH:-}"
export COMBINED_ENABLE=1 TASK_QUEUE_ENABLE=2 MEMORY_FRAGMENTATION=1 ENCRYPTION_WEIGHT=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=128 HCCL_DETERMINISTIC=true
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29867} WORLD_SIZE=1 RANK=0 LOCAL_RANK=0
vae=(--image_vae_vit_opt --image_vae_decode_batch_size 16)
case "$profile" in
  before) opts=(--atten none --image_ff_chunk 2048) ;;
  decode) opts=(--atten none --image_ff_chunk 2048 "${vae[@]}") ;;
  fast)
    : "${H3_VC_ATTN_STOCK_DIR:?Point at the installed ExpCast OPP}"
    : "${H3_VC_ATTN_OPT_DIR:?Point at the 56-head override rebuilt from this checkout}"
    [[ -d "$H3_VC_ATTN_STOCK_DIR" && -d "$H3_VC_ATTN_OPT_DIR" ]] || exit 2
    export H3_VC_ATTN_OPT=1 H3_F2BC_FAST=1 H3_SWIGLU_FAST=1 H3_QUANTA2A_FUSED_OPS=1
    export ASCEND_CUSTOM_OPP_PATH="$H3_VC_ATTN_OPT_DIR:$H3_VC_ATTN_STOCK_DIR${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
    opts=(--atten vc_v6 --image_npu_fusions --image_ff_chunk 8192 "${vae[@]}") ;;
  *) echo "Unknown profile $profile" >&2; exit 2 ;;
esac
exec python -u "$here/../infer_minimax_h3_image.py" \
  --pretrained_model_name_or_path "$H3_IMAGE_MODEL" --sp 1 --text_encoder_tp 1 \
  --width "$side" --height "$side" --min_generation_area "$((side * side))" \
  --seed 42 --num_inference_steps 6 --image_adaln_table --image_condition_cache \
  --image_int8 --image_resident --image_text_int8 --image_text_resident --image_rgb8_output \
  "${opts[@]}" "$@"
