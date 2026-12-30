#!/usr/bin/env bash
# MiniMax-H3 Ref2VA：4 卡 NPU B3，64G/卡，768P，Base 20 步。
# 派生自官方 infer_minimax_h3_ref2va_npu_b3.sh（sp8 版），差异：
#   设备 0-7 -> 0-3、TASK_NAME 加 _sp4 后缀、auto 用 resident DiT。
# performance 与官方版同路径：tools/h3_sp8/xgen.sh peak image5 3 + verify.py，
#   由 H3_NPUS=4 驱动 4 个 rank（该 driver 自 2026-12-24 起支持 N=4/2/1）。
# 无参数或 auto 保留单次推理与通用 CLI 覆盖。
# 安装和参数见 docs/H3-VC-INSTALL.md 与 docs/H3-NPU-BEST-CONFIG.md。
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$root"

usage() {
    echo "Usage: bash $0 performance | auto [inference options...]"
    echo "  performance   peak image5, one warmup + three measurements (requires H3_INPUTS)"
    echo "  auto          single request, automatic DiT residency (default)"
}
case "${1:-auto}" in
    -h|--help) usage; exit 0 ;;
    performance) [[ $# == 1 ]] || { usage >&2; exit 2; } ;;
    auto|--*) ;;
    *) usage >&2; exit 2 ;;
esac
export H3_MODEL="${H3_MODEL:-$root/weights/base}"
export H3_DIT="${H3_DIT:-$root/model-cache/base-ref2va}"
export H3_ADALN="${H3_ADALN:-$root/model-cache/ref2va-21step.safetensors}"
export H3_NOISE_MODE="${H3_NOISE_MODE:-omni}" H3_FINAL_ADALN="${H3_FINAL_ADALN:-int8}"
# The shared driver takes the rank count from H3_NPUS; set it before the
# performance branch, which delegates to tools/h3_sp8/xgen.sh (SP8 by default).
export H3_NPUS="${H3_NPUS:-4}"
if [[ "${1:-}" == performance ]]; then
    : "${H3_INPUTS:?Set H3_INPUTS to the directory containing prompt.txt and ref01.png through ref05.png}"
    export H3_RUN="${H3_RUN:-$root/outputs/b3-peak-$(date +%Y%m%d-%H%M%S)-$$}"
    echo "H3_RUN=$H3_RUN"
    python tools/h3_sp8/cases.py --check-image5 "$H3_INPUTS"
    bash tools/h3_sp8/xgen.sh peak image5 3
    exec python tools/h3_sp8/verify.py "$H3_RUN" --image5-benchmark
fi
if [[ "${1:-}" == auto ]]; then shift; fi
if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" && "$ASCEND_RT_VISIBLE_DEVICES" != 0,1,2,3 ]]; then
    echo "This B3 example requires assigned devices 0,1,2,3" >&2
    exit 2
fi
if [[ -n "${H3_VC_ATTN_OPT_DIR:-}" ]]; then
    source "$root/tools/h3_sp8/vc_env.sh"
else
    echo "auto: using base VC settings. For v6, source build/h3-npu/env.sh first." >&2
fi
# Keep prompts and media outside the source tree. Explicit CLI arguments take precedence.
folder="${H3_INPUTS:-$root/inputs}"
input_args=()
use_prompt_file=true
use_image_files=true
for option in "$@"; do
    case "$option" in
        --prompt|--prompt=*) use_prompt_file=false ;;
        --reference_paths|--reference_paths=*) use_image_files=false ;;
    esac
done
if "$use_prompt_file"; then
    [[ -s "$folder/prompt.txt" ]] || { echo "Set H3_INPUTS or pass --prompt. Missing $folder/prompt.txt" >&2; exit 1; }
    input_args+=(--prompt "$(<"$folder/prompt.txt")")
fi
if "$use_image_files"; then
    refs=("$folder"/ref[0-9][0-9].png)
    [[ -s "${refs[0]}" ]] || { echo "Expected ref01.png etc. in $folder or pass --reference_paths" >&2; exit 1; }
    input_args+=(--reference_paths "${refs[@]}")
fi

# 1. 设备、进程与 CPU 线程
export XGEN_DEVICE=npu
export PYTHONPATH="$root/x_base:$root/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export N_NPUS=4
export OMP_NUM_THREADS=8
export TOKENIZERS_PARALLELISM=false

# 2. 分布式启动与 HCCL 通信
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29530
export HCCL_CONNECT_TIMEOUT=7200
export HCCL_EXEC_TIMEOUT=7200
export HCCL_BUFFSIZE=512

# 3. NPU 运行环境：沿用当前推荐配方
export COMBINED_ENABLE=1
export TASK_QUEUE_ENABLE=2
export MEMORY_FRAGMENTATION=1
export ENCRYPTION_WEIGHT=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export INF_NAN_MODE_FORCE_DISABLE=1

# 4. 输出命名
export TASK_NAME="minimax_h3_ref2va_npu_b3_sp4"

mkdir -p outputs

# 5. 推理参数：依次列出模型资产、输入、输出、采样、计算优化、并行调度和 VAE。
# 模型资产：主目录按 Diffusers 索引加载组件；Transformer 与 AdaLN 表必须配对。
# 采样步数：20 次实际 DiT 计算，对应 21 点 AdaLN 表；改步数时同步换表。
# 参考图片：max 将短边上限限制为 2048，保留既有的尺寸对齐规则。
# 组件自动管理等价优化；DiT 常驻作为独立的显存策略。
# 输入 Token Refiner：默认不做 FFN 分块。
# 视频 VAE：tiles 复用 pipe.vae；vae_matmul_quant=none 不影响 DiT INT8。
# 可选 VAE 覆盖：在调用脚本时追加 --h3_vae_model_path /path/to/diffusers-vae。
# "$@" 接收额外 CLI 参数；同名普通参数以最后传入的值为准。
python -m torch.distributed.run --nproc_per_node="$N_NPUS" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
         --max_restarts=0 example/diffusers/infer.py \
         --model MiniMax-H3 \
         --task_type ref2va \
         --pretrained_model_name_or_path "$H3_MODEL" \
         --transformer_path "$H3_DIT" \
         --adaln_cache_file "$H3_ADALN" \
         --h3_noise_mode "$H3_NOISE_MODE" \
         --h3_final_adaln "$H3_FINAL_ADALN" \
         "${input_args[@]}" \
         --h3_reference_image_resize_mode max \
         --save_path "outputs/${TASK_NAME}.mp4" \
         --width 1344 \
         --height 768 \
         --frames 124 \
         --save_fps 24 \
         --num_inference_steps 20 \
         --seed 42 \
         --dtype bf16 \
         --matmul_quant int8 \
         --atten vc \
         --h3-opts all \
         --rope_fused \
         --sp "$N_NPUS" \
         --text_encoder_tp "$N_NPUS" \
         --phaa_num 7 \
         --h3_dit_residency resident \
         --h3_vae_backend tiles \
         --vae_matmul_quant none \
         "$@"
