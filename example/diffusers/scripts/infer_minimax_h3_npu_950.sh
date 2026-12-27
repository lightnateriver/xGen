#!/usr/bin/env bash
# MiniMax-H3 on 8 x Ascend 950 DT (96 GiB/card), 768P, 20 steps.
# Three default V0.7.4 presets:
#   - S0_base             : BF16 DiT + BF16 Attention (--h3_final_adaln bf16)
#   - Step1_adaln_int8    : INT8 GEMM + HiF8 M4.3 fused FA + 950DT Triton fusions + AdaLN cache + --h3_final_adaln int8
#   - Step5a3_adaln_int8  : Step1 + INT8 NZ + HiF8 M4.3 BSA (sp=0.70, skip=2, end=16, prefix_extra=1024, mask_reuse=2)
#                           + AdaLN cache + --h3_final_adaln int8
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$root"

usage() {
    cat <<'EOF'
Usage: bash example/diffusers/scripts/infer_minimax_h3_npu_950.sh [PRESET] [extra infer.py args...]

PRESET (default: Step1_adaln_int8):
  S0_base             BF16 baseline (no quantization, final AdaLN BF16)
  Step1_adaln_int8    INT8 GEMM + HiF8 M4.3 FA + 950DT Triton fusions + --h3_final_adaln int8
  Step5a3_adaln_int8  Step1 + INT8 NZ + HiF8 M4.3 BSA (70% sparse steps 2..15) + --h3_final_adaln int8

Environment variables:
  H3_MODEL            Diffusers MiniMax-H3 root (default: $root/weights/MiniMax-H3)
  H3_TASK             t2va | fl2va | ref2va (default: ref2va)
  H3_ADALN_DIR        Directory containing t2va-21step.safetensors & ref2va-21step.safetensors
                      (default: $root/model-cache)
  H3_ADALN            Explicit AdaLN cache file override (optional)
  H3_SO_DIR           Directory containing h3_fa_{bf16,m43,m43_bsa}_ext*.so (optional)
  H3_PROMPT           Prompt string (or set H3_PROMPT_FILE)
  H3_PROMPT_FILE      File containing prompt text
  H3_SAVE_PATH        Output MP4 path (default: outputs/minimax_h3_950_${PRESET}_${H3_TASK}.mp4)
  H3_FRAMES           Output frames: 124 (5s) | 243 (10s) | 362 (15s) (default: 124)
  H3_WARMUP_STEPS     Optional warmup steps (e.g. 1 for 1-step benchmark warmup; default: 0)
EOF
}

preset="Step1_adaln_int8"
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    S0_base|Step1_adaln_int8|Step5a3_adaln_int8) preset=$1; shift ;;
    --*|"") ;;
    *) echo "Unknown preset: $1" >&2; usage >&2; exit 2 ;;
esac

export H3_MODEL="${H3_MODEL:-$root/weights/MiniMax-H3}"
export H3_TASK="${H3_TASK:-ref2va}"
export H3_ADALN_DIR="${H3_ADALN_DIR:-$root/model-cache}"
export H3_FRAMES="${H3_FRAMES:-124}"
export H3_SAVE_PATH="${H3_SAVE_PATH:-outputs/minimax_h3_950_${preset}_${H3_TASK}.mp4}"
export H3_WARMUP_STEPS="${H3_WARMUP_STEPS:-0}"

if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" && "$ASCEND_RT_VISIBLE_DEVICES" != 0,1,2,3,4,5,6,7 ]]; then
    echo "Ascend 950 DT SP8 requires devices 0,1,2,3,4,5,6,7." >&2
    exit 2
fi

# 1. Device, process, and HCCL settings (950DT: never set HCCL_NPU_SOCKET_PORT_RANGE=auto)
export XGEN_DEVICE=npu
export PYTHONPATH="$root/x_base:$root/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export N_NPUS=8
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29540}"
unset HCCL_NPU_SOCKET_PORT_RANGE || true
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_BUFFSIZE=512
export COMBINED_ENABLE=1
export TASK_QUEUE_ENABLE=2
export MEMORY_FRAGMENTATION=1
export ENCRYPTION_WEIGHT=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export INF_NAN_MODE_FORCE_DISABLE=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

if [[ -n "${H3_SO_DIR:-}" ]]; then
    export XGEN_950_H3_ATTN_SO_DIR="$H3_SO_DIR"
fi

# Clear preset-specific env vars before setting the chosen preset
unset XGEN_950_FA_MODE XGEN_950_MODULATION XGEN_950_MOD_V2 XGEN_950_CROSSBLK_MOD \
      XGEN_950_QK_ROPE_FUSED XGEN_950_ROPE_CACHE XGEN_950_SWIGLU XGEN_950_SWIGLU_MX_QUANT \
      XGEN_950_SHARED_QKV XGEN_950_AUDIO_VAE_BF16 XGEN_950_H3_ATTN_CALIB XGEN_950_M42_FAST_QUANT \
      X_GEN_FUSED_RMSNORM H3_SP_DEVICE_SYNC H3_PHAA_DEVJOIN HCCL_OP_EXPANSION_MODE \
      XGEN_950_BSA_FAST XGEN_950_BSA_BACKEND XGEN_950_BSA_DENSE_BACKEND \
      XGEN_950_BSA_SPARSITY XGEN_950_BSA_SKIP_STEPS XGEN_950_BSA_END_STEP \
      XGEN_950_BSA_LOCAL_RADIUS XGEN_950_BSA_PREFIX_EXTRA XGEN_950_BSA_MASK_REUSE \
      H3_MATMUL_NZ || true

export H3_QUANT_A2A=0 H3_QUANT_A2A_PIPE=0 H3_VC_ATTN_OPT=0

preset_args=()
case "$preset" in
    S0_base)
        preset_args+=(
            --matmul_quant none
            --atten npu_fa
            --h3_final_adaln bf16
        )
        ;;
    Step1_adaln_int8)
        export H3_MATMUL_NZ=0
        export HCCL_OP_EXPANSION_MODE=AI_CPU
        export H3_SP_DEVICE_SYNC=1 H3_PHAA_DEVJOIN=1
        export X_GEN_FUSED_RMSNORM=1
        export XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1
        export XGEN_950_MODULATION=1 XGEN_950_MOD_V2=1 XGEN_950_CROSSBLK_MOD=1
        export XGEN_950_SHARED_QKV=1 XGEN_950_SWIGLU=1 XGEN_950_SWIGLU_MX_QUANT=0
        export XGEN_950_AUDIO_VAE_BF16=1
        export XGEN_950_FA_MODE=h3_hif8_m43
        export XGEN_950_H3_ATTN_CALIB=1 XGEN_950_M42_FAST_QUANT=0
        preset_args+=(
            --matmul_quant int8
            --atten npu_fa
            --phaa_num 7
            --rope_fused
            --h3_final_adaln int8
        )
        ;;
    Step5a3_adaln_int8)
        export H3_MATMUL_NZ=1
        export HCCL_OP_EXPANSION_MODE=AI_CPU
        export H3_SP_DEVICE_SYNC=1 H3_PHAA_DEVJOIN=1
        export X_GEN_FUSED_RMSNORM=1
        export XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1
        export XGEN_950_MODULATION=1 XGEN_950_MOD_V2=1 XGEN_950_CROSSBLK_MOD=1
        export XGEN_950_SHARED_QKV=1 XGEN_950_SWIGLU=1 XGEN_950_SWIGLU_MX_QUANT=0
        export XGEN_950_AUDIO_VAE_BF16=1
        export XGEN_950_FA_MODE=h3_hif8_m43
        export XGEN_950_H3_ATTN_CALIB=1 XGEN_950_M42_FAST_QUANT=0
        export XGEN_950_BSA_FAST=1
        export XGEN_950_BSA_BACKEND=h3_m43_bsa
        export XGEN_950_BSA_DENSE_BACKEND=h3_hif8_m43
        export XGEN_950_BSA_SPARSITY=0.70
        export XGEN_950_BSA_SKIP_STEPS=2
        export XGEN_950_BSA_END_STEP=16
        export XGEN_950_BSA_LOCAL_RADIUS=1
        export XGEN_950_BSA_PREFIX_EXTRA=1024
        export XGEN_950_BSA_MASK_REUSE=2
        preset_args+=(
            --matmul_quant int8
            --atten npu_bsa
            --phaa_num 7
            --rope_fused
            --h3_final_adaln int8
        )
        ;;
esac

# Attach AdaLN cache for non-BF16 presets (required for --h3_final_adaln int8)
adaln_args=()
if [[ "$preset" != "S0_base" ]]; then
    if [[ -n "${H3_ADALN:-}" ]]; then
        adaln_file="$H3_ADALN"
    elif [[ "$H3_TASK" == "ref2va" ]]; then
        adaln_file="$H3_ADALN_DIR/ref2va-21step.safetensors"
    else
        adaln_file="$H3_ADALN_DIR/t2va-21step.safetensors"
    fi
    [[ -s "$adaln_file" ]] || {
        echo "Missing AdaLN cache file: $adaln_file (set H3_ADALN or H3_ADALN_DIR)." >&2
        exit 1
    }
    adaln_args+=(--adaln_cache_file "$adaln_file")
    if [[ "$H3_WARMUP_STEPS" == "1" ]]; then
        export H3_ADALN_ALLOW_WARMUP_1STEP=1
    fi
fi

# 950DT 96 GiB residency defaults
export H3_FAST_MEMORY_RELEASE=1
export H3_PARALLEL_REF_LOAD=1
export H3_TILES_MP4_OPT=1
export H3_MP4_PRESET=ultrafast
export H3_MP4_CRF=18
export H3_VAE_BATCH_TILES=1
export H3_VAE_ENC_BATCH=1
export H3_VAE_VIT_OPT=1
export H3_CACHE_LOCAL_SPAN=1
export H3_FAST_TIMESTEPS=1
export H3_VAE_ENCODER_RESIDENT=1
export H3_AUDIO_VAE_RESIDENT=1
export H3_VAE_DECODER_RESIDENT=1
export H3_TEXT_ENCODER_RESIDENT=1

prompt_args=()
if [[ -n "${H3_PROMPT_FILE:-}" ]]; then
    prompt_args+=(--prompt "$(<"$H3_PROMPT_FILE")")
elif [[ -n "${H3_PROMPT:-}" ]]; then
    prompt_args+=(--prompt "$H3_PROMPT")
fi

warmup_args=()
if [[ "$H3_WARMUP_STEPS" -gt 0 ]]; then
    warmup_args+=(--warmup_steps "$H3_WARMUP_STEPS")
fi

mkdir -p "$(dirname -- "$H3_SAVE_PATH")"

exec python -m torch.distributed.run \
    --standalone --nproc_per_node="$N_NPUS" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
    --max_restarts=0 example/diffusers/infer.py \
    --model MiniMax-H3 \
    --task_type "$H3_TASK" \
    --pretrained_model_name_or_path "$H3_MODEL" \
    --h3_noise_mode "${H3_NOISE_MODE:-omni}" \
    --h3_reference_image_resize_mode max \
    --save_path "$H3_SAVE_PATH" \
    --width 1344 \
    --height 768 \
    --frames "$H3_FRAMES" \
    --save_fps 24 \
    --num_inference_steps 20 \
    --seed 42 \
    --dtype bf16 \
    --sp "$N_NPUS" \
    --text_encoder_tp "$N_NPUS" \
    --h3_dit_residency resident \
    --h3_vae_backend tiles \
    --vae_matmul_quant none \
    "${preset_args[@]}" \
    "${adaln_args[@]}" \
    "${prompt_args[@]}" \
    "${warmup_args[@]}" \
    "$@"
