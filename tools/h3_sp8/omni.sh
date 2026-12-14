#!/usr/bin/env bash
# Run in the vLLM-Omni environment with the bundled xGen wheel installed.
set -euo pipefail
: "${H3_OMNI_MODEL:?MiniMaxH3Pipeline root containing Ref2VA/}"
for file in model_index.json Ref2VA/transformer/config.json Ref2VA/video_vae/config.json; do
    [[ -s "$H3_OMNI_MODEL/$file" ]] || { echo "missing $H3_OMNI_MODEL/$file" >&2; exit 1; }
done
export XGEN_OMNI_ENABLE=1 XGEN_OMNI_PROFILE=performance XGEN_OMNI_RESIDENT=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export MINDIE_SD_FA_TYPE=ascend_laser_attention HCCL_NPU_SOCKET_PORT_RANGE=auto
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false HCCL_EXEC_TIMEOUT=1800 HCCL_CONNECT_TIMEOUT=300
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec vllm serve "$H3_OMNI_MODEL" --omni --host 127.0.0.1 --port "${H3_PORT:-19462}" \
    --trust-remote-code --task-type ref2va --num-gpus 8 --usp 8 --ring 1 \
    --text-encoder-tp-size 8 --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8 \
    --enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 50 \
    --enable-diffusion-pipeline-profiler --diffusion-quantization-config '{"transformer":{"method":"int8"}}' \
    --diffusion-attention-backend FLASH_ATTN
