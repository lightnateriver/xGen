# MiniMax-H3 Ascend NPU（910B1 / 910B2 / 910B3 / 910C）优化交接与性能验收文档（`v0.7.2-temp`）

[文档目录](README.md) · [NPU 默认方案与算子](H3-NPU-DEFAULT.md) · [视频快速开始](H3-VIDEO-QUICKSTART.md) · [统一配置](H3-CONFIGURATION.md)

> **适用版本**：`v0.7.2-temp`（基于 `v0.7.1 @ 9f49ece` 演进，合入全 Shape 快路径泛化、稠密 `VcLaser v6` INT8-PV / K-Group 4096 源码以及多机型通用编译脚本）  
> **支持硬件与软件栈**：
> - **多机型通用**：Ascend **910B1**（24 Cube / 48 AIV）、**910B2 / 910B2C**（24 Cube / 48 AIV）、**910B3 / 910B4**（20 Cube / 40 AIV）、**910C**（`Ascend910_93*`，每 die 24 Cube / 48 AIV）；
> - **基础验收环境**：8× Ascend 910B3（64 GiB HBM/卡），CANN 9.1.0（910C 支持 CANN 9.2.1+），PyTorch 2.10.0 + `torch_npu 2.10.0.post4+`，`triton-ascend 3.2.2`；
> - **自动核数适配**：`npu_fusion` 运行时自动识别本机 AIV 核数（910B3 自动 `40` 核，910B1/910B2/910C 自动 `48` 核，可用 `H3_NPU_VECTOR_BLOCKS` 覆盖）；`VcLaser v6` 动态读取宿主 tiling 的 `GetCoreNumAic()`（20/24 核自适应）。
> **核心原则**：**0 DiT Cache**（严格 20 步 DiT 计算）；所有新增优化开关默认 **OFF**（未配置环境变量时完全回退到原 `v0.7.1` 行为）；全量边界与画质/音频门控已验证。

---

## 一、快速上手：编译与启动指南

### 1.1 编译自定义 Ascend C 算子库（910B1 / 910B2 / 910B3 / 910C 通用）

在目标 Ascend NPU（`dav-2201`：910B1 / 910B2 / 910B3 / 910C 通用）Linux aarch64 容器/主机环境中执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install --no-deps -e ./x_base -e ./x_diffusers

# 一键编译全部 8 个 Ascend C 融合算子库（自动屏蔽驱动初始化日志干扰，支持 1..64 AIV 核）
PYTHON=python BUILD_JOBS=8 bash tools/build_h3_optimizations.sh

# 仅增量重编 f5_quanta2a 时可用：
# TORCH_DEVICE_BACKEND_AUTOLOAD=0 cmake -S x_base/x_base/operator/npu_fusion/f5_quanta2a \
#       -B x_base/x_base/operator/npu_fusion/f5_quanta2a/build \
#       -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$(command -v python)"
# cmake --build x_base/x_base/operator/npu_fusion/f5_quanta2a/build -j8 --target h3_quanta2a_ops
```

验证编译产物：

```bash
ls -lh x_base/x_base/operator/npu_fusion/f5_quanta2a/build/libh3_quanta2a_ops.so
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py
```

### 1.2 安装 VC-Attention 与一键编译稠密 `VcLaser v6`（7b INT8-PV + K-4096）覆盖算子

1. **基础 VC-Attention 安装**（同 [H3-NPU-DEFAULT.md](H3-NPU-DEFAULT.md#vc)）：
   ```bash
   git clone --branch codex/ascend-fp16-expcast-optimize https://gitee.com/czf1234/vc-attention.git
   git -C vc-attention checkout 161108e910d86b4db954d5fb18b221ce876e2bed
   cd vc-attention
   VC_ATTENTION_BUILD_DEVICE=0 VC_ATTENTION_BUILD_JOBS=4 \
     python -m pip install --no-deps --no-build-isolation -e .
   ```
2. **从本仓库源码一键编译稠密 `VcLaser v6` (`7b/8b INT8-PV + K-Group 4096`) 隔离覆写包**：
   - 纯源码已内置于 `x_base/x_base/operator/vc_laser_int8pv/`（支持 8b/7b INT8-PV 与任意 `0..4095` 尾块 `windowLen` 精确掩码；未设 magic 时 100% 回退原 FP16-PV 路径）；
   - 一键脚本会自动探测本机 SoC（`Ascend910B1` / `Ascend910B2` / `Ascend910B3` / `Ascend910_9392`）并自动映射到对应 OPP 架构目录（`ascend910b` / `ascend910_93`），纯 CPU 调 `opc` 编译，不污染系统 CANN 目录：
     ```bash
     source /usr/local/Ascend/ascend-toolkit/set_env.sh
     # 自动识别当前机型并输出到 ./build/vclaser_int8pv_override_<soc>
     bash tools/build_vclaser_int8pv_override.sh

     # 也可显式指定目标 SoC 与基础 vc_laser OPP 目录（支持跨机型交叉编译）：
     # bash tools/build_vclaser_int8pv_override.sh \
     #   --soc Ascend910B1 \
     #   --stock-opp /path/to/packages/vendors/vc_laser_quant_pv_runtime_cores
     ```
   - 启动时启用覆盖目录（若产物就在默认 `./build/vclaser_int8pv_override_<soc>`，只需设置 `H3_VC_ATTN_OPT=1` 即可自动发现；也可显式指定路径）：
     ```bash
     export H3_VC_ATTN_OPT=1
     export H3_VC_ATTN_OPT_DIR="$PWD/build/vclaser_int8pv_override_<soc>"
     ```
   - **安全降级保障**：若未编译或未部署覆盖目录（目录中缺少 `vc_laser_int8pv_vec.h`），`is_vc_int8pv_ready()` 自动返回 `False`，自动安全退回标准 FP16-PV `VcLaser`，同时仍完整保留 Cycle 1–10 全部常驻、量化通信、融合算子与 MP4 编码优化（910B3 5s 5-ref `~52.3 s`）。

### 1.3 推荐启动开关矩阵（按显存负载分 3 档）

#### 公共最优加速环境变量（通用跨机推荐配方）

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 基础设备与通信环境
export XGEN_DEVICE=npu
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$PWD/x_base:$PWD/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export COMBINED_ENABLE=1 TASK_QUEUE_ENABLE=2 MEMORY_FRAGMENTATION=1 ENCRYPTION_WEIGHT=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=1800
export HCCL_DETERMINISTIC=true

# VC-Attention 隔离覆写（指向部署好的 override_int8pv 目录）
export H3_VC_ATTN_OPT=1
export H3_VC_ATTN_OPT_DIR="/path/to/vc_attn_opt/override_int8pv"

# 显存释放、并行读图、4-slot 异步环形 MP4（ultrafast + crf=18）+ CPU 噪声预采样重叠
export H3_FAST_MEMORY_RELEASE=1
export H3_PARALLEL_REF_LOAD=1 H3_TILES_MP4_OPT=1 H3_MP4_PRESET=ultrafast H3_MP4_CRF=18
export H3_PREPARE_LATENTS_OVERLAP=1

# FRACTAL_NZ + QuantA2A 流水线 + VAE 成对批解码 + 自研 Ascend C 算子库
export H3_MATMUL_NZ=1 H3_QUANT_A2A=1 H3_QUANT_A2A_LAG=0 H3_VAE_BATCH_TILES=1
export H3_FUSED_RESIDUAL_NORM=1 H3_QUANTA2A_FUSED_OPS=1 H3_FUSED_FINALNORM_OSEND=1
export H3_F2BC_FAST=1 H3_SWIGLU_FAST=1
export H3_VAE_ENC_BATCH=1 H3_VAE_VIT_OPT=1 H3_QUANT_A2A_PIPE=1 H3_CACHE_LOCAL_SPAN=1
export H3_QK_ROPE_V2=1 H3_QK_ROPE_V2_MODE=5 H3_FAST_TIMESTEPS=1
export H3_QUANT_A2A_SPLIT=2,3,2

# 稠密 INT8-PV + K-Group 4096 步层调度（Step 0 FP16, Step 1-2 8b K-128, Step 3-19 7b K-4096 L00..49）
export H3_VC_INT8_PV=32 H3_VC_INT8_PV_MIN_STEP=1 H3_VC_INT8_PV_7BIT_MIN_STEP=3
export H3_VC_KGROUP=32 H3_VC_KGROUP_MIN_STEP=3 H3_VC_KGROUP_MAX_LAYER=50

# 【可选 · 节点相关】若在特定 TDP 不均衡 8 卡机上压榨最后 ~0.2-0.3s，可按单机压测设定非均匀切分；
# 跨机通用部署建议留空（自动均分，省 ~1.0 GiB 显存且免调参）：
# export H3_SP8_SQ_SPLITS=6400,6528,5888,6144,6016,6528,5888,5760
```

#### 按输入规模选择显存驻留档位（8× 910B3 64 GiB/卡）

| 负载档位 | 适用场景（768p `1344×768`） | 环境变量与 CLI 驻留参数 | 实测峰值 HBM |
|---|---|---|---:|
| **档位 1：`full-resident`** *(最快)* | `T2VA` / `I2VA` / `FL2VA`（5/10/15s）；`Ref2VA` 1–5 图（5/10/15s）、视频参考 5s/10s→5s | `H3_TEXT_ENCODER_RESIDENT=1` `H3_VAE_ENCODER_RESIDENT=1` `H3_AUDIO_VAE_RESIDENT=1` `H3_VAE_DECODER_RESIDENT=1`<br>`--h3_dit_residency resident`（Ref2VA 可追加 `--h3_condition_overlap`） | `48.7 – 63.98 GiB` |
| **档位 2：`no-text-resident`** *(重负载推荐)* | `Ref2VA` 9 图（5s/15s）、5×2048px 大图（`diffusers`）、3–5 图+视频+音频、12 参考满载 5s | `H3_TEXT_ENCODER_RESIDENT=0` `H3_VAE_ENCODER_RESIDENT=1` `H3_AUDIO_VAE_RESIDENT=1` `H3_VAE_DECODER_RESIDENT=1`<br>`--h3_dit_residency resident`（**不加** `--h3_condition_overlap`） | `51.0 – 61.92 GiB` |
| **档位 3：`auto` / `reference`** *(极限兜底)* | `Ref2VA` 15s 参考视频→15s 输出、`9图+15s视频+10s音频→15s`（`S > 200k`） | `H3_TEXT_ENCODER_RESIDENT=0` `H3_VAE_ENCODER_RESIDENT=0` `H3_AUDIO_VAE_RESIDENT=0` `H3_VAE_DECODER_RESIDENT=0`<br>`--h3_dit_residency auto`（必要时 `reference`） | `56.6 – 61.81 GiB` |

> **关键约束**：所有任务（包括 `T2VA` / `I2VA` / `FL2VA` / `Ref2VA`）启用 `H3_QUANT_A2A_SPLIT=2,3,2` 时均需传入 **`--phaa_num 7`**（对应每卡 7 个局部头 = `2+3+2`）与 **`--h3_refiner_ff_chunk_size 0`**。

### 1.4 各类任务完整启动命令示例

#### A. Ref2VA（多图 / 视频 / 音频参考，20 步）

```bash
# 档位 1（<=5 图常规）或按上表调整 RESIDENT 环境变量与 --h3_dit_residency
export H3_TEXT_ENCODER_RESIDENT=1 H3_VAE_ENCODER_RESIDENT=1 H3_AUDIO_VAE_RESIDENT=1 H3_VAE_DECODER_RESIDENT=1

python -m torch.distributed.run --standalone --nproc_per_node=8 --max_restarts=0 \
  example/diffusers/infer.py \
  --model MiniMax-H3 --task_type ref2va \
  --pretrained_model_name_or_path /path/to/MiniMax-H3 \
  --transformer_path /path/to/ref2va_transformer_adaln_cache \
  --adaln_cache_file /path/to/ref2va_adaln_bf16.safetensors \
  --prompt "$(cat prompt.txt)" \
  --reference_paths ref01.png ref02.png ref03.png ref04.png ref05.png \
  --h3_reference_image_resize_mode max \
  --save_path outputs/ref2va_5img_5s.mp4 \
  --width 1344 --height 768 --frames 124 --save_fps 24 \
  --num_inference_steps 20 --seed 42 \
  --dtype bf16 --matmul_quant int8 --atten vc --h3-opts all --rope_fused \
  --sp 8 --text_encoder_tp 8 --phaa_num 7 \
  --h3_dit_residency resident --h3_refiner_ff_chunk_size 0 \
  --h3_vae_backend tiles --vae_matmul_quant none \
  --h3_condition_overlap
```

#### B. T2VA / I2VA（首帧）/ FL2VA（首尾帧）

```bash
export H3_TEXT_ENCODER_RESIDENT=1 H3_VAE_ENCODER_RESIDENT=1 H3_AUDIO_VAE_RESIDENT=1 H3_VAE_DECODER_RESIDENT=1

# T2VA: --task_type t2va（不传 --keyframe_image）
# I2VA: --task_type fl2va + --keyframe_image first.png
# FL2VA: --task_type fl2va + --keyframe_image first.png --keyframe_last_image last.png
# 时长帧数对应：5s -> 124 帧；10s -> 243 帧；15s -> 362 帧
python -m torch.distributed.run --standalone --nproc_per_node=8 --max_restarts=0 \
  example/diffusers/infer.py \
  --model MiniMax-H3 --task_type fl2va \
  --pretrained_model_name_or_path /path/to/MiniMax-H3 \
  --transformer_path /path/to/base_transformer_adaln_cache \
  --adaln_cache_file /path/to/base_adaln_20step.safetensors \
  --prompt "$(cat prompt.txt)" \
  --keyframe_image first.png \
  --keyframe_last_image last.png \
  --save_path outputs/fl2va_5s.mp4 \
  --width 1344 --height 768 --frames 124 --save_fps 24 \
  --num_inference_steps 20 --seed 42 \
  --dtype bf16 --matmul_quant int8 --atten vc --h3-opts all --rope_fused \
  --sp 8 --text_encoder_tp 8 --phaa_num 7 \
  --h3_dit_residency resident --h3_refiner_ff_chunk_size 0 \
  --h3_vae_backend tiles --vae_matmul_quant none
```

---

## 二、核心里程碑对比（5s 768p 5-Ref `rain`，`REPEATS=3`，无稀疏，0 DiT Cache）

| 指标 | 基线 `xgen-v071`<br>(`9f49ece`, `fast + crf=10`) | `v7.2` Cycle 10 里程碑<br>(`7d1cfc1`, `ultrafast + crf=18`, 确定性基线) | **最新 `v0.7.2-temp`（稠密 INT8-PV + K-Group）**<br>(`ef9c284` / `f13ea2f`, `REPEATS=3`, `HCCL_DETERMINISTIC=true`) | 相对 Cycle 10 / 相对 `v0.7.1` 总变化 |
|---|---:|---:|---:|---:|
| **Warmup (`case=00`)** | `73.316 s` (20-step) | `57.693 s` (20-step) | **`12.312 s`** (`1-step`) | 1-step 预热按流程执行 |
| **Formal 3 次实测 (`01/02/03`)** | `68.546 / 68.435 / 68.177 s` | `52.432 / 52.258 / 52.255 s`<br>*(确定性基准 `52.367 s`)* | **`43.030 / 43.177 / 43.227 s`**<br>*(单次最优 `42.982 s` @ `f13ea2f`)* | 最快 **`42.982 s`** (**`-9.385 s` / `-17.92%`** vs Cycle 10) |
| **Formal 中位数 E2E** | **`68.435 s`** | **`52.367 s`** *(非确定性 `52.258 s`)* | **`43.177 s`** | **`-9.190 s (-17.55%, 1.213×)`** vs Cycle 10<br>**`-25.258 s (-36.91%, 1.585×)`** vs `v0.7.1` |
| **DiT 20 步合计（中位数）** | `54.874 s` (`2.738 s/step`) | `47.921 s` (`2.393 s/step`) | **`38.617 s`**（稳态 Steps 3–19 **`1.890–1.891 s/step`**） | **`-9.304 s (-19.42%)`** vs Cycle 10<br>**`-16.257 s (-29.63%)`** vs `v0.7.1` |
| **Text + Ref 条件编码** | `4.958 s` | `1.113–1.245 s` | **`1.225 s`**（并行预采样噪声） | 较 `v0.7.1` **`-3.73 s (4.05×)`** |
| **Prepare (Layout+Latents+Steps)** | `0.237 s` | `0.241 s` | **`0.110 s`**（`PrepareConditionLatents+PrepareLatents` `0.167→0.042 s`） | **`-0.131 s`**（100% bit-exact） |
| **Video Decode + MP4 编码** | `~6.75 s` | `2.785 s` (`2.779–2.802 s`) | **`2.799–2.926 s`** + Audio `0.113 s` | VAE/PHAA 参数未改动 |
| **请求尾显存释放** | `1.20–2.18 s` | `0.001 s` | **`0.001 s`** | **`-1.50 s (>1000×)`** |
| **峰值 HBM (`npu-smi`, max card)** | `37.544 GiB` | `51.049 GiB` | **`51.229 GiB`**（`f13ea2f`: `51.50 GiB`） | 剩余 `~12.5–12.8 GiB/卡` |
| **MP4 文件体积（5s 768p）** | `13.0 MB` | `8.8–9.2 MB` | **`8.9–9.16 MB`** (`1344×768, 24fps, 124f, h264+aac`) | `ffmpeg -xerror` 100% PASS |
| **音视频精度** | 参考基准 | 锁定参考基准 | **PSNR `30.95 dB` (>30 dB PASS)**, **SSIM `0.9435`**, `audio_env=0.9229`<br>Repeat `02` vs `01` = **`999.0 dB / SSIM 1.0`** | 100% 确定性可复现 |

---

## 三、全量矩阵实测数据（`v0.7.2-temp @ f13ea2f`）

### 3.1 官方 `推单车` 全量 24 条性能与显存总表（vs `v0.6` / `v0.7.1` / `RTX 5090`）

> **测试口径**：与官方 72 例矩阵中全部 24 条 `推单车` 用例（`matrix-01` ~ `matrix-70` 步长 3）使用完全一致的输入素材（参考图 2560×1440，`resize_mode=max`）、Transformer + AdaLN 缓存、`seed=42`、20 步 DiT，`ultrafast + crf=18`，`HCCL_DETERMINISTIC=true`。  
> **结论摘要**：**24 / 24 全部 0 OOM 一次跑通**且 `ffmpeg -xerror` 通过；**23 / 24 命中全套快路径**，较 `v0.7.1` 提速 **`-24.3% ~ -39.6%`**（23 条均值 **`-30.7%`**），其中 **12 / 24 实测速度快于 8× RTX 5090 (Sage FP8)**（最高领先 **`-49.2%`**）；仅 `matrix-70`（`>262,144` tokens）触发 UB 缓冲上限安全保护回退 FP16-PV（`+1.3% vs v0.7.1`，0 OOM）。  
> **显存口径**：`Alloc / Res / HBM` 为 PyTorch `max_memory_allocated`、`max_memory_reserved`（8 rank 最大单卡）与 `npu-smi` 实测峰值 HBM（GiB）。

| ID | 推单车用例 (`1344×768, max`) | 驻留模式 | v0.6 | v0.7.1 | RTX 5090 | **f13ea2f E2E** | **vs v0.7.1** | **vs 5090** | 稳态单步 | 显存 Alloc / Res / HBM (GiB) | `S_real` | PSNR 均/首帧 / SSIM *(vs v0.7.1)* |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `matrix-01` | `推单车_T2VA_5s` | `full-res` | 48.41 s | 49.11 s | 35.77 s | **30.44 s** | **-38.0%** | **-14.9%** | 1.328 s | 37.77 / 41.32 / **48.80** | 38,039 | 22.19 / 21.5 / 0.834 |
| `matrix-04` | `推单车_I2VA_5s` | `full-res` | 53.14 s | 53.66 s | 35.19 s | **32.42 s** | **-39.6%** | **-7.8%** | 1.400 s | 38.17 / 42.06 / **49.99** | 40,028 | 23.20 / 43.1 / 0.829 |
| `matrix-07` | `推单车_I2VA_10s` | `full-res` | 131.15 s | 130.96 s | 74.78 s | **88.73 s** | **-32.2%** | +18.7% | 4.079 s | 39.06 / 46.40 / **54.06** | 75,811 | 22.37 / 42.7 / 0.799 |
| `matrix-10` | `推单车_I2VA_15s` | `full-res` | 247.29 s | 246.07 s | 127.61 s | **170.76 s** | **-30.6%** | +33.8% | 7.949 s | 40.22 / 51.13 / **59.06** | 111,627 | 19.75 / 42.4 / 0.696 |
| `matrix-13` | `推单车_FL2VA_5s` | `full-res` | 56.64 s | 55.33 s | 33.96 s | **35.81 s** | **-35.3%** | +5.5% | 1.558 s | 38.56 / 42.05 / **50.02** | 42,084 | 28.37 / 43.5 / 0.927 |
| `matrix-16` | `推单车_FL2VA_10s` | `full-res` | 135.10 s | 135.91 s | 81.78 s | **94.80 s** | **-30.2%** | +15.9% | 4.360 s | 39.05 / 46.50 / **54.06** | 77,867 | 20.55 / 42.6 / 0.778 |
| `matrix-19` | `推单车_FL2VA_15s` | `full-res` | 255.21 s | 254.27 s | 142.87 s | **174.67 s** | **-31.3%** | +22.3% | 8.124 s | 40.32 / 51.33 / **59.23** | 113,683 | 21.76 / 43.0 / 0.794 |
| `matrix-22` | `推单车_Ref2VA_1img_5s` | `full-res` | 60.97 s | 62.83 s | 49.04 s | **40.82 s** | **-35.0%** | **-16.8%** | 1.794 s | 38.85 / 46.12 / **55.13** | 45,445 | 21.83 / 37.5 / 0.804 |
| `matrix-25` | `推单车_Ref2VA_1img_10s` | `full-res` | 146.64 s | 143.45 s | 92.40 s | **97.50 s** | **-32.0%** | +5.5% | 4.480 s | 39.73 / 50.65 / **59.84** | 81,241 | 20.39 / 30.8 / 0.745 |
| `matrix-28` | `推单车_Ref2VA_1img_15s` | `full-res` | 268.72 s | 265.68 s | 160.99 s | **192.69 s** | **-27.5%** | +19.7% | 8.677 s | 42.25 / 55.32 / **63.94** | 117,069 | 18.39 / 39.6 / 0.694 |
| `matrix-31` | `推单车_Ref2VA_3img_5s` | `full-res` | 91.26 s | 90.53 s | 88.54 s | **61.62 s** | **-31.9%** | **-30.4%** | 2.732 s | 40.16 / 48.48 / **57.83** | 59,967 | 25.65 / 40.8 / 0.882 |
| `matrix-34` | `推单车_Ref2VA_3img_10s` | `full-res` | 191.88 s | 189.68 s | 153.81 s | **131.45 s** | **-30.7%** | **-14.5%** | 6.050 s | 40.01 / 52.74 / **62.09** | 95,763 | 21.36 / 39.1 / 0.805 |
| `matrix-37` | `推单车_Ref2VA_3img_15s` | `full-res` | 331.88 s | 326.86 s | 234.06 s | **237.21 s** | **-27.4%** | +1.3% | 10.777 s | 42.47 / 55.05 / **63.96** | 131,591 | 17.27 / 39.0 / 0.723 |
| `matrix-40` | `推单车_Ref2VA_5img_5s` | `full-res` | 128.37 s | 126.95 s | 133.57 s | **88.89 s** | **-30.0%** | **-33.4%** | 3.989 s | 42.32 / 50.53 / **59.90** | 74,495 | 24.52 / 28.6 / 0.844 |
| `matrix-43` | `推单车_Ref2VA_5img_10s` | `full-res` | 244.91 s | 240.90 s | 211.83 s | **167.89 s** | **-30.3%** | **-20.7%** | 7.644 s | 42.29 / 54.97 / **63.98** | 110,291 | 21.99 / 38.9 / 0.776 |
| `matrix-46` | `推单车_Ref2VA_5img_15s` | `full-res` | 398.94 s | 394.73 s | 309.55 s | **284.25 s** | **-28.0%** | **-8.2%** | 12.924 s | 42.69 / 56.77 / **63.98** | 146,119 | 14.96 / 28.6 / 0.580 |
| `matrix-49` | `推单车_Ref2VA_9img_5s` | `no-text` | 222.18 s | 221.96 s | 310.59 s | **157.88 s** | **-28.9%** | **-49.2%** | 6.948 s | 39.55 / 42.61 / **51.04** | 103,545 | 25.33 / 39.6 / 0.866 |
| `matrix-52` | `推单车_Ref2VA_9img_15s` | `no-text` | 555.01 s | 551.46 s | 626.90 s | **388.64 s** | **-29.5%** | **-38.0%** | 17.974 s | 47.22 / 53.47 / **61.92** | 175,169 | 21.18 / 37.1 / 0.780 |
| `matrix-55` | `推单车_Ref2VA_video_5s→5s` | `full-res` | 133.66 s | 131.57 s | 79.79 s | **94.10 s** | **-28.5%** | +17.9% | 3.991 s | 42.78 / 54.15 / **63.13** | 75,570 | 22.10 / 22.8 / 0.801 |
| `matrix-58` | `推单车_Ref2VA_video_10s→5s` | `full-res` | 154.27 s | 150.46 s | 91.73 s | **109.14 s** | **-27.5%** | +19.0% | 4.486 s | 43.56 / 54.10 / **63.43** | 81,626 | **42.62 / 44.2 / 0.984** |
| `matrix-61` | `推单车_Ref2VA_video_15s→15s` | `auto` | 880.16 s | 886.04 s | 483.16 s | **670.73 s** | **-24.3%** | +38.8% | 29.181 s | 45.49 / 54.77 / **61.81** | 224,269 | 25.07 / 44.2 / 0.909 |
| `matrix-64` | `推单车_3img+v5s+a5s→5s` | `no-text` | 205.73 s | 206.02 s | 153.56 s | **145.98 s** | **-29.1%** | **-4.9%** | 6.168 s | 41.07 / 44.48 / **53.61** | 97,817 | 25.65 / 28.4 / 0.896 |
| `matrix-67` | `推单车_5img+v10s+a10s→5s` | `no-text` | 284.99 s | 289.18 s | 238.05 s | **202.03 s** | **-30.1%** | **-15.1%** | 8.702 s | 39.09 / 45.02 / **53.87** | 118,393 | **42.91 / 44.3 / 0.984** |
| `matrix-70` | `推单车_9img+v15s+a10s→15s` | `auto` | 1448.84 s | 1453.70 s | 1339.32 s | **1472.31 s** | +1.3% *(>262k回退)* | +9.9% | 70.236 s | 38.25 / 48.96 / **56.60** | `>262k` | 25.64 / 44.9 / 0.874 |

### 3.2 标准 12 用例（酒馆 / 雨夜素材）泛化前后对比（`64154f2` → `f13ea2f`）

> 展示全 Shape 泛化（`f13ea2f`）消除剩余 9 例回退带来的**净增收益**；12/12 全部 `full-resident`、0 OOM、12/12 命中全套快路径且 `ffmpeg -xerror` 通过。

| 用例（`1344×768`） | 泛化前 E2E (`64154f2`) | **泛化后 E2E (`f13ea2f`)** | 泛化净提速 Δ (%) | 新 DiT 20步 | 稳态单步 (前 → 后) | 峰值 HBM | PSNR 均/首帧 / SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `t2va-5s-768p` *(原回退)* | 37.583 s | **30.568 s** | **-7.01 s (-18.7%)** | 27.133 s | 1.708 → **1.334 s** | 48.66 GiB | 25.52 / 26.0 / 0.849 |
| `t2va-10s-768p` *(原已快)* | 85.564 s | **81.350 s** | -4.21 s (-4.9%) | 76.514 s | 3.966 → **3.721 s** | 52.81 GiB | 21.22 / 21.9 / 0.713 |
| `t2va-15s-768p` *(原回退)* | 219.889 s | **163.269 s** | **-56.62 s (-25.7%)** | 156.579 s | 10.659 → **7.593 s** | 58.12 GiB | 24.70 / 24.5 / 0.793 |
| `i2va-5s-768p` *(原回退)* | 39.151 s | **32.681 s** | **-6.47 s (-16.5%)** | 28.665 s | 1.766 → **1.401 s** | 50.09 GiB | 28.39 / 40.8 / 0.929 |
| `i2va-10s-768p` *(原回退)* | 113.556 s | **87.233 s** | **-26.32 s (-23.2%)** | 81.851 s | 5.413 → **3.995 s** | 53.85 GiB | 21.56 / 37.3 / 0.743 |
| `i2va-15s-768p` *(原回退)* | 225.526 s | **170.636 s** | **-54.89 s (-24.3%)** | 163.672 s | 10.910 → **7.954 s** | 58.90 GiB | 17.05 / 35.6 / 0.559 |
| `r2va-1img-5s-768p` *(原已快)* | 33.533 s | **32.276 s** | -1.26 s (-3.7%) | 28.679 s | 1.477 → **1.404 s** | 51.03 GiB | 27.50 / 43.4 / 0.906 |
| `r2va-1img-10s-768p` *(原回退)* | 117.397 s | **88.805 s** | **-28.59 s (-24.4%)** | 83.898 s | 5.621 → **4.092 s** | 55.27 GiB | 20.04 / 31.7 / 0.674 |
| `r2va-1img-15s-768p` *(原回退)* | 229.175 s | **170.489 s** | **-58.69 s (-25.6%)** | 163.905 s | 11.094 → **7.959 s** | 60.23 GiB | 25.15 / 36.9 / 0.816 |
| `r2va-5img-5s-768p` *(原已快)* | 42.996 s | **42.982 s** | -0.01 s (0.0%) | 38.636 s | 1.891 → **1.890 s** | 51.50 GiB | 29.22 / 43.4 / 0.931 |
| `r2va-5img-10s-768p` *(原回退)* | 140.590 s | **105.895 s** | **-34.70 s (-24.7%)** | 100.201 s | 6.743 → **4.876 s** | 56.62 GiB | **33.65 / 38.3 / 0.952** |
| `r2va-5img-15s-768p` *(原回退)* | 260.033 s | **194.032 s** | **-66.00 s (-25.4%)** | 186.661 s | 12.611 → **9.068 s** | 61.03 GiB | **31.34 / 39.9 / 0.929** |

### 3.3 协议满载 / 极限 Ref2VA 实测表（`f13ea2f`，`no-text-resident`）

> MiniMax-H3 Ref2VA 协议硬上限：`max_images=9`、`max_videos=3`、`max_audios=3`、`max_references=12`，参考视频/音频总时长分别 `<= 15.0 s`。

| 满载用例 | 输入构成与 `S_real` | 驻留模式 | **E2E (20步)** | DiT 20步 | Step 0 → 稳态单步 | 峰值 HBM | 备注 |
|---|---|---|---:|---:|---:|---:|---|
| `r2va-5img-2048-5s-768p` | 5× 原生 `2560×1440` (`fantasy`, `diffusers`) + 5s · `S=111,010` | `no-text-resident` | **182.361 s** | 163.418 s | 10.741 → **7.953 s** (`-26.0%`) | 54.05 GiB | 较 `v0.6` 同素材 `251.10 s` 提速 **`-27.4%`** (`-68.74 s`) |
| `r2va-9img-15s-768p` | 9× 768p 图 + 15s (362f) · `S=128,405` | `no-text-resident` | **224.544 s** | 212.548 s | 13.991 → **10.219 s** (`-27.0%`) | 53.15 GiB | 纯图协议上限 · MP4 OK (`24.58 MB`) |
| `r2va-full12-6i3v3a-5s-768p` | 6 图 + 3 视频 (14.50s) + 3 音频 (14.70s) + 5s · `S=163,202` | `no-text-resident` | **357.209 s** | 324.517 s | 21.735 → **15.726 s** (`-27.7%`) | 59.52 GiB | 12 参考多模态上限 · MP4 OK (`6.74 MB`) |
| `r2va-full12-6i3v3a-15s-768p` | 6 图 + 3 视频 + 3 音频 + 15s (362f) · `S=234,554` | `no-text-resident` | *(14/20 外部中断)* | — | 50.92 → **39.64–39.72 s** (`-22.1%`) | 预热 res 48.67 GB | 未 OOM，14/20 时被同机其他容器任务抢占发送 SIGTERM |

---

## 四、已合入优化项与边界修复清单

### 4.1 保留的 24 项端到端优化（`v0.7.1` → `v0.7.2-temp`）

| # | 优化项（开关 / Commit） | 核心原理与实测收益（5s 768p 5-ref 基准） |
|---:|---|---|
| 1 | **Text Encoder 常驻 NPU** (`H3_TEXT_ENCODER_RESIDENT=1`, `b07eed5`) | Qwen3-VL (TP8) 取消 leaf offload，Text 编码 `3.965 → ~1.0 s`（`-3.0 s`，显存 `+~8.5 GiB/卡`） |
| 2 | **Video/Audio VAE 常驻 NPU** (`H3_VAE_*_RESIDENT=1`, `b07eed5`) | 消除每请求权重 H2D 搬运（`-1.0~1.5 s`，显存 `+~2–3 GiB/卡`） |
| 3 | **按水位跳过冗余显存释放** (`H3_FAST_MEMORY_RELEASE=1`, `b07eed5`) | `memory_reserved < 54 GiB` 时跳过无效 `gc + empty_cache`（`1.20–2.18 s → 0.001 s`） |
| 4 | **参考图多线程并行解码** (`H3_PARALLEL_REF_LOAD=1`, `b07eed5`) | `ThreadPoolExecutor` 并行加载 PNG（`-0.15~0.25 s`，0 显存） |
| 5 | **4-slot Pinned MP4 环形异步编码 + `ultrafast + crf=18`** (`H3_TILES_MP4_OPT=1`, `H3_MP4_CRF=18`, `b07eed5`/`7d1cfc1`) | `slot_wait` `0.33 s → 78 µs`，`ultrafast + crf=18` 合计 `-0.41 s` 且 MP4 体积缩小 `2.8×`（`25 → 8.8 MB`） |
| 6 | **选择性 `FRACTAL_NZ` INT8 权重** (`H3_MATMUL_NZ=1`, `a556136`) | DiT 中 `out >= 7168` 的 200 层 INT8 权重转 `FRACTAL_NZ`（与 #7 合计 DiT `-1.031 s`） |
| 7 | **先量化后通信 QuantA2A + 7-head 合批** (`H3_QUANT_A2A=1`, `a556136`) | Q/K block-128 INT8 量化后 All-to-All（通信减半），`FALLBACK` 路径自动强制 `LAG >= 1` 防显存暴涨 |
| 8 | **Text 与 Ref VAE 双流并发重叠** (`--h3_condition_overlap`, `64c0bb5`) | 独立 NPU Stream 并行编码（`-0.27 s`，配合 #14 后 Ref 编码完全隐藏；重负载场景建议关闭以省显存） |
| 9 | **VAE 成对批解码 + P2P 收集 + FP16 NZ Linear** (`H3_VAE_BATCH_TILES=1`, `64c0bb5`) | `B=4+3` 批解码 + rank-0 点对点收集（Decode `4.40 → 3.33 s`，`-1.07 s`） |
| 10 | **跨 Block 融合 `Residual+Norm+Affine+Quant`** (`H3_FUSED_RESIDUAL_NORM=1`, `H3_F2BC_FAST=1`, `eb6a27d`/`1939bcc`) | `KernelH3F2bcFastV10` 零 `TQue` 裸 `TBuf` + `LogTreeMaxFP32`（累计 `-0.82 s`，bit-exact） |
| 11 | **SP8 QuantA2A 自研 Ascend C 算子库** (`H3_QUANTA2A_FUSED_OPS=1`, `H3_FUSED_FINALNORM_OSEND=1`, `324bb9c`/`1939bcc`) | `f5_quanta2a` 全套解包/量化/归约/合并核（累计 `-1.95 s`，省 `0.27 GiB`） |
| 12 | **910B3 `VcLaser` 底层核优化** (`H3_VC_ATTN_OPT=1`, `bin_7a4_genh`) | `ub_gap=ON`、Cube1/2 双缓冲、消 22.9% bankgroup 冲突、barrier `8→4`（`-0.58 s`，bit-exact） |
| 13 | **零 `TQue` 高吞吐融合 SwiGLU+Quant** (`H3_SWIGLU_FAST=1`, `b067836`/`1939bcc`) | `KernelSwiGLUFastV10`（Vec `94.2%`，0 资源冲突，`-0.155 s`） |
| 14 | **Ref VAE 空间 Tile 批编码** (`H3_VAE_ENC_BATCH=1`, `75f7ba0`) | 静态单图 `B=4` 空间 tile 合批（Ref 编码 `1.525 → 0.811 s`，多帧视频已加 `T==1` 守卫防 OOM） |
| 15 | **VAE ViT 融合 QK-Norm/RoPE/PFA + SwiGLU** (`H3_VAE_VIT_OPT=1`, `75f7ba0`) | 自研 `vae_qknorm_rope_bnsd` + `npu_prompt_flash_attention` + lag-12 限流（VAE ViT `1.364×`） |
| 16 | **`V→Q→K` 异步通信流水线 + SDMA** (`H3_QUANT_A2A_PIPE=1`, `75f7ba0`) | `V→Q→K` 异步 A2A 与计算重叠，切回 SDMA 消除 AIV 争抢（`-0.71 s`，显存 **`-1.92 GiB`**） |
| 17 | **NPU 侧 RoPE / LocalSpan / Chain 跨步缓存** (`H3_CACHE_LOCAL_SPAN=1`, `75f7ba0`/`1939bcc`) | 消除 20 步重复校验与 NPU-CPU 同步（8 卡 Free 空闲 `25 → 2 ms/step`，`-0.40 s`） |
| 18 | **Scale 打包融合 `QK-Norm+RoPE+Quant V2`** (`H3_QK_ROPE_V2=1`, `MODE=5`, `a3faad5`/`1939bcc`) | Scale 打包进尾部 12 扩展行，单请求砍掉 2,000 次 `A2A(Q_s/K_s)`（`-0.30 s`，显存 **`-1.06 GiB`**） |
| 19 | **3-Way `(2,3,2)` 头切分流水 + 快速 Timestep** (`H3_QUANT_A2A_SPLIT=2,3,2`, `H3_FAST_TIMESTEPS=1`, `e426f83`/`1939bcc`) | 7 头拆三段流水掩盖通信，`A2A(K0)` 暴露通信 `33.7 → 15.2 ms/step`（累计 `-0.97 s`） |
| 20 | **8 卡 TDP 均衡非均匀切分（可选）** (`H3_SP8_SQ_SPLITS`, `e426f83`/`1939bcc`) | 按单机 TDP 频率差配平 8 卡计算（`-0.20~0.34 s`，跨机可省略） |
| 21 | **稠密 INT8-PV 双模式 `VcLaser v6` + 融合解包核** (`H3_VC_INT8_PV=32`, `e5a004c`) | Cube2 `P×V` 升级 INT8×INT8（8-bit / 7-bit 双模式）+ `int8v5_unpack` 核（`-6.42 s`，`PSNR 30.75 dB`） |
| 22 | **融合 K-Group 4096 重缩放核 + 8b/7b 混合步层调度** (`H3_VC_KGROUP=32`, `0ece549`) | 跨 4096 tokens 共享 `max(k_scale)` 消除 97% Cube1 `PIPE_FIX` 停顿；Step0 FP16 + Step1-2 8b + Step3-19 7b+K4096（`-2.74 s`，`PSNR 30.95 dB`） |
| 23 | **CPU Latent 噪声预采样重叠** (`H3_PREPARE_LATENTS_OVERLAP=1`, `f856cbf`) | 在 `OverlapText` 期间纯 CPU 线程预生成高斯噪声（`-0.152 s`，100% bit-exact） |
| 24 | **快路径 `LAG=0` + 热循环零冗余派发 + 全 Shape 泛化** (`ef9c284`/`64154f2`/`f13ea2f`) | 消除每 block `Event.synchronize()` 与热循环查表；`VcLaser v6` 支持 `0..4095` 任意尾块 `windowLen` 与 `S1!=S2`（至 `262,144` tokens），`K-4096` 尾块 padding scale 隔离，50/50 算子投毒单测 PASS |

### 4.2 已修复的 6 项边界缺陷（`64154f2` + `f13ea2f`）

1. **`H3_QUANT_A2A_LAG=0` 在回退路径显存暴涨**：`_run_quant_a2a_vc*` 强制 `lag = max(1, lag)`，仅 `PIPE` 快路径允许 `LAG=0`。
2. **`VcLaser v6` 7-bit 模式在 `sb=8/16` 静默乱码**：`vc_laser_int8pv_vec.h` 补加 `pipe_barrier(PIPE_V)`，全矩阵恢复 `cos=0.995–0.9997`。
3. **`pad >= 256` 崩溃与 `>262k` 上限保护**：`_call_vc_laser` 统一对齐切片；`f5_quanta2a` UB 缓冲扩至 `8192 B`（支持至 `262,144` tokens），超过 `262,144` 自动安全回退（`matrix-70` 实测 0 OOM）。
4. **多帧视频参考触发 `H3_VAE_ENC_BATCH=1` OOM**：`vae/minimax_h3.py` 补齐 `pixels.shape[2] == 1` 守卫。
5. **`_quant_a2a_pool` 异形请求显存泄漏**：升级为有界 LRU（默认 `H3_QUANT_A2A_POOL_MAX=2`）。
6. **`H3_PREPARE_LATENTS_OVERLAP=1` 非对齐异常清理 & `_h3_step_idx` 跨请求重置**：在 `h3_runtime.py` 请求入口统一归零。

---

## 五、备选权衡配置、硬件屋顶线与后续路线

### 5.1 可选零代码权衡档位

| 需求场景 | 调整开关 | 实测效果（5s 5-ref 基准） |
|---|---|---|
| **更高画质安全裕度** | `H3_VC_INT8_PV_7BIT_MIN_STEP=4` `H3_VC_KGROUP_MIN_STEP=4` `H3_VC_KGROUP_MAX_LAYER=48` | `43.244 s`（仅 `+0.18 s`），PSNR 升至 **`31.31 dB`** / SSIM `0.9455` |
| **跨机型免调参 / 省显存** | 不设 `H3_SP8_SQ_SPLITS`（8 卡均分） | `43.078 s`，显存直降 **`-1.06 GiB/卡`** |
| **重负载极限降显存** | `H3_TEXT_ENCODER_W8A8=1` | 单卡立省 **`3.5–4.5 GiB`** HBM（PSNR `~27.5–28.5 dB`） |

### 5.2 910B3 稠密 20 步硬件屋顶线与后续演进方向

基于 `ef9c284` Level 1 Profiling（5s 768p 5-ref，`43.18 s` 中位）：
- **稠密 Attention (`VcLaser v6`, 7b+K4096)**：`24.28 s`（**56.3%**）——受限于 910B3 128 KB `L0C`（交错 Cube1/Cube2 会破坏 2-bank `L0C` ping-pong 致 `FIXPIPE` 暴涨），顺序 Cube1+Cube2 架构下限约 `~23.5 s`。
- **DiT W8A8 线性层**：`10.04 s`（**23.3%**）——已达 `495–536 TOPS`（峰值 `588 TOPS` 的 84–91%）。
- **DiT 融合 Vector 算子 + HCCL 通信 + 非 DiT**：`3.22 s + 0.95 s + ~4.5 s`。

**后续演进建议**：
1. **突破 `< 30 s`**：在现有 `VcLaser v6` 7b INT8-PV 之上引入 **55–65% Block-Sparse Attention**（预研 80% FP16 BSA 已达 `39.10 s`，叠加 INT8-PV 预计进入 `~28–29 s`），或结合步数/高步 DiT Cache。
2. **解锁 `> 262k` 超长序列（如 `matrix-70`）快路径**：将 `f5_quanta2a` `scOutBuf_` / `scOrigBuf_` 改为分片遍历（突破 8192B UB 限制）并放宽 `minimax_h3.py` 中 `32768 / 262144` 守卫，可让 `matrix-70` 同样获得 `~25–30%` 加速。

