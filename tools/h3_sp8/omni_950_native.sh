#!/usr/bin/env bash
# Native (unmodified) vLLM-Omni server launcher for 8 x Ascend 950 DT (96 GiB/card).
# Uses zero vLLM-Omni source edits; maximizes 8-card parallelism via config only.
set -euo pipefail

mode="${1:-int8}"     # bf16 | int8
task="${2:-ref2va}"   # fl2va (serves t2va & i2va) | ref2va

case "$mode" in
    bf16|int8) ;;
    *) echo "Usage: bash tools/h3_sp8/omni_950_native.sh [bf16|int8] [fl2va|ref2va]" >&2; exit 2 ;;
esac
case "$task" in
    fl2va|ref2va) ;;
    *) echo "Usage: bash tools/h3_sp8/omni_950_native.sh [bf16|int8] [fl2va|ref2va]" >&2; exit 2 ;;
esac

: "${H3_OMNI_MODEL:?MiniMax-H3 Omni root containing FL2VA/ and Ref2VA/}"
if [[ "$task" == "ref2va" ]]; then
    sub="Ref2VA"
else
    sub="FL2VA"
fi
for f in model_index.json "$sub/transformer/config.json" "$sub/video_vae/config.json"; do
    [[ -s "$H3_OMNI_MODEL/$f" ]] || { echo "missing $H3_OMNI_MODEL/$f" >&2; exit 1; }
done

export XGEN_OMNI_ENABLE=0
unset XGEN_OMNI_PROFILE || true
# Ascend 950 DT requires unsetting HCCL_NPU_SOCKET_PORT_RANGE (setting auto causes EI0006)
unset HCCL_NPU_SOCKET_PORT_RANGE || true

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=300
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

extra_args=()
if [[ "$mode" == "int8" ]]; then
    # 96 GiB Ascend 950 DT: INT8 DiT (~42 GiB incl. AdaLN) + TP8 text + VAE fits fully resident without DLO.
    extra_args+=(
        --usp 8 --ring 1
        --diffusion-quantization-config '{"transformer":{"method":"int8"}}'
    )
else
    # 96 GiB Ascend 950 DT: USP8 + DLO (allgather) is faster than TP8 (32.9s vs 35.0s on 5s r2va_1img)
    # and fits all durations up to 15s 5-img within 96 GiB. Set H3_OMNI_BF16_MODE=tp8 for TP8 no-DLO.
    if [[ "${H3_OMNI_BF16_MODE:-usp8_dlo}" == "tp8" ]]; then
        extra_args+=(
            --tensor-parallel-size 8 --usp 1 --ring 1
        )
    else
        extra_args+=(
            --usp 8 --ring 1
            --enable-distributed-layerwise-offload
        )
    fi
fi

exec vllm serve "$H3_OMNI_MODEL" --omni \
    --host "${H3_HOST:-127.0.0.1}" \
    --port "${H3_PORT:-19501}" \
    --trust-remote-code \
    --task-type "$task" \
    --num-gpus 8 \
    --text-encoder-tp-size 8 \
    --vae-parallel-mode tile \
    --vae-use-tiling \
    --vae-patch-parallel-size 8 \
    --enable-diffusion-pipeline-profiler \
    --diffusion-attention-backend FLASH_ATTN \
    "${extra_args[@]}"
