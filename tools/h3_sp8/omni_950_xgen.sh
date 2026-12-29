#!/usr/bin/env bash
# vLLM-Omni + xGen Ascend 950 DT plugin server launcher (8 x 950 DT, 96 GiB/card).
# Zero edits to vLLM-Omni source code; activates x_vllm_omni plugin via env vars.
set -euo pipefail

preset="${1:-Step1_adaln_int8}"   # S0_base | Step1_adaln_int8 | Step5a3_adaln_int8
task="${2:-ref2va}"               # fl2va (serves t2va & i2va) | ref2va

case "$preset" in
    S0_base|950_s0_base)
        profile="950_s0_base"
        use_int8=0
        ;;
    Step1_adaln_int8|950_step1|950_step1_adaln_int8)
        profile="950_step1"
        use_int8=1
        ;;
    Step5a3_adaln_int8|950_step5a3|950_step5a3_adaln_int8)
        profile="950_step5a3"
        use_int8=1
        ;;
    *)
        echo "Usage: bash tools/h3_sp8/omni_950_xgen.sh [S0_base|Step1_adaln_int8|Step5a3_adaln_int8] [fl2va|ref2va]" >&2
        exit 2
        ;;
esac

case "$task" in
    fl2va|ref2va) ;;
    *) echo "Expected task fl2va or ref2va, got: $task" >&2; exit 2 ;;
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

export XGEN_OMNI_ENABLE=1
export XGEN_OMNI_PROFILE="$profile"
export XGEN_OMNI_RESIDENT="${XGEN_OMNI_RESIDENT:-1}"
# Ascend 950 DT requires unsetting HCCL_NPU_SOCKET_PORT_RANGE
unset HCCL_NPU_SOCKET_PORT_RANGE || true

if [[ -n "${H3_SO_DIR:-}" ]]; then
    export XGEN_950_H3_ATTN_SO_DIR="$H3_SO_DIR"
fi

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=7200
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=1800
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AI_CPU}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}"
export COMBINED_ENABLE="${COMBINED_ENABLE:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=300
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

extra_args=()
if [[ "$use_int8" == "1" ]]; then
    extra_args+=(
        --diffusion-quantization-config '{"transformer":{"method":"int8"}}'
    )
fi

# On 96 GiB Ascend 950 DT, omit DLO so all 50 DiT blocks, text encoder (TP8), and VAEs
# remain resident without hitting host pinned-DMA limits. The plugin lazily offloads wide
# BF16 adaln_proj weights (~26 GiB) to CPU RAM and precomputes exact AdaLN step tables.
exec vllm serve "$H3_OMNI_MODEL" --omni \
    --host "${H3_HOST:-127.0.0.1}" \
    --port "${H3_PORT:-19502}" \
    --trust-remote-code \
    --task-type "$task" \
    --num-gpus 8 \
    --usp 8 \
    --ring 1 \
    --text-encoder-tp-size 8 \
    --vae-parallel-mode tile \
    --vae-use-tiling \
    --vae-patch-parallel-size 8 \
    --enable-diffusion-pipeline-profiler \
    --diffusion-attention-backend FLASH_ATTN \
    "${extra_args[@]}"
