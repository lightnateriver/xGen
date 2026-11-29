#!/usr/bin/env bash
# MiniMax-H3 Ref2VA：8 张 RTX 5090，32G/卡，768P，Base 20 步。
# 配套服务配置：example/diffusers/configs/h3_cuda5090_ref2va.example.json。
# 相对路径以仓库根目录为基准；按部署位置修改模型路径、参考素材和 prompt。
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$root"

# 1. 设备、进程与 CPU 线程
export XGEN_DEVICE=cuda
export PYTHONPATH="$root/x_base:$root/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export N_GPUS=8
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# 2. 分布式启动与 CUDA 运行环境
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29531
export NCCL_MAX_CTAS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset XGEN_PHAA_DEVICE_JOIN XGEN_PHAA_ASYNC_EXCHANGE XGEN_PHAA_DIRECT_RETURN
unset XGEN_PHAA_FP8_ROW_TILING XGEN_PHAA_DUAL_COMM XGEN_PHAA_CHUNK_ORDER
unset XGEN_PHAA_FUSED_RETURN_PACK XGEN_PHAA_DIRECT_GATHER XGEN_H3_CUDA_VAE_TILES

# 3. 输出命名
export TASK_NAME="minimax_h3_ref2va_cuda5090"
mkdir -p outputs

# 4. 推理参数
# 线性层量化由 matmul_quant=fp8 管理，attention 由 atten=sage 管理。
# 主目录提供 Diffusers 组件；AdaLN auto 从 xgen-adaln/ref2va 选择配对的 20 步资产。
# 输入 Token Refiner：SP、cuDNN attention、FP8 FFN；默认不分块。
# 如需分块，在调用脚本时追加 --h3_refiner_ff_chunk_size 2048，并对照精度和性能。
# tiles 复用 pipe.vae；仅替换 VAE 组件时追加 --h3_vae_model_path。
# "$@" 接收额外 CLI 参数；同名普通参数以最后传入的值为准。
torchrun --nproc_per_node="$N_GPUS" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
         --max_restarts=0 example/diffusers/infer.py \
         --model MiniMax-H3 \
         --task_type ref2va \
         --pretrained_model_name_or_path weights/h3-ref2va \
         --h3_cuda_preset sage-fp8-full-parallel \
         --h3_cuda_adaln_mode auto \
         --prompt $'integrated_multimodal_description: [Shot 1] Cinematic, medium wide shot, low angle, the camera slowly pushes in on a desolate, powdery gray lunar surface. The landscape is bathed in harsh, directional bright white sunlight from the upper right, casting elongated, pitch-black shadows toward the lower left. In the background, the profound, empty darkness of space stretches endlessly, punctuated by sharp, distant starlight. Resting heavily in a shallow impact crater in the center midground is a massive, human-sized egg with a rigid, pale-gray, stone-like shell covered in deep, jagged fissures. A thick, white, heavily insulated space-glove suddenly punches outward from the inside, shattering a large section of the shell. Sharp chunks of the rigid exterior burst outward, drifting slowly outward in the low gravity. An astronaut wearing an ultra-realistic, bulky white extravehicular spacesuit, detailed with metallic silver joint rings, ribbed life-support hoses, and a gleaming, fully opaque gold-tinted visor, forces their helmeted head and broad shoulders up through the jagged opening. The astronaut lifts their heavy helmet, tilting the reflective gold visor slightly to the right to survey the desolate horizon, as a few remaining pieces of the broken shell slowly tumble down the curved side of the egg onto the dusty ground.\noverall_soundscape: A deep, resonant low-frequency ambient rumble dominates the background, suddenly pierced by a loud, echoing crack and a heavy, pronounced crunch as the thick shell fractures. A distinct, muffled thud sounds as the heavy spacesuit glove impacts the rigid exterior, followed immediately by a sharp, pressurized hiss of escaping air and the faint, dry clatter of jagged shell fragments slowly striking the powdery lunar regolith.\nnon_diegetic_music: Symphonic score at a slow tempo, featuring a deep, sustained low-frequency synthesizer drone underneath a dense, rising orchestral string section that gradually increases in volume, harmonic complexity, and dynamic intensity, containing no percussive beats.' \
         --reference_paths inputs/ref01.png \
         --h3_reference_image_resize_mode max \
         --save_path "outputs/${TASK_NAME}.mp4" \
         --width 1344 \
         --height 768 \
         --frames 124 \
         --save_fps 24 \
         --num_inference_steps 20 \
         --seed 42 \
         --dtype bf16 \
         --matmul_quant fp8 \
         --atten sage \
         --h3-opts none \
         --sp "$N_GPUS" \
         --text_encoder_tp "$N_GPUS" \
         --phaa_num 2 \
         --h3_dit_residency resident \
         --h3_vae_backend tiles \
         --vae_matmul_quant none \
         "$@"
