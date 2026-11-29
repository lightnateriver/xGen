#!/usr/bin/env bash
# MiniMax-H3 Ref2VA：8 卡 NPU B3，64G/卡，768P，Base 20 步。
# PHAA7 + auto：小输入常驻；大输入在参考编码阶段暂存 DiT 到 CPU。
# 阈值来自 B1 64GiB 标定；B3 容量/时延需在目标设备验收。
# 配套服务配置：example/diffusers/configs/h3_npu_b3_ref2va.example.json。
# 相对路径均以仓库根目录为基准；按实际部署修改模型路径、参考素材和 prompt。
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$root"

# 1. 设备、进程与 CPU 线程
export XGEN_DEVICE=npu
export PYTHONPATH="$root/x_base:$root/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export N_NPUS=8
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
export TASK_NAME="minimax_h3_ref2va_npu_b3"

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
torchrun --nproc_per_node="$N_NPUS" --master_addr "$MASTER_ADDR" --master_port "$MASTER_PORT" \
         --max_restarts=0 example/diffusers/infer.py \
         --model MiniMax-H3 \
         --task_type ref2va \
         --pretrained_model_name_or_path weights/base \
         --transformer_path model-cache/base-ref2va \
         --adaln_cache_file model-cache/ref2va-21step.safetensors \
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
         --matmul_quant int8 \
         --atten vc \
         --h3-opts all \
         --rope_fused \
         --sp "$N_NPUS" \
         --text_encoder_tp "$N_NPUS" \
         --phaa_num 7 \
         --h3_dit_residency auto \
         --h3_vae_backend tiles \
         --vae_matmul_quant none \
         "$@"
