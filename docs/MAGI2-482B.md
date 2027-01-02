# MAGI-2 正式版 482B（xGen V0.7.5 完整适配与 910B3 全栈优化）

本分支从 xGen `V0.7.4`（`48bef08`）切出并演化为 `V0.7.5`，完整适配 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) 正式版 482B 模型（`sand-ai/MAGI-2`，非 Preview），覆盖以下能力：

- **全模态生成**：`T2VA`（文生音视频）、`I2VA`（首帧图生音视频）、`R2VA`（多参考图/参考视频/参考音频联合条件生成，`ref_1..ref_N` 槽位）。
- **Prompt Enhancement（PE）与任意第三方 API 接入**：内置官方 `t2v.md` / `i2v.md` 提示词模板、Strict JSON Schema 与确定性 `pe_markdown.render_markdown()`，支持通过环境变量或 CLI/HTTP 参数接入**任意 OpenAI 兼容第三方 LLM/VLM API**（`auto` 模式下自动降级 `json_schema -> json_object -> none` 并剥离 Markdown 代码块）；R2VA 或未配置 Key 时自动跳过。
- **DiT Attention SP8 + EP8 与 910B3 双缓冲预取**：8 卡按 8 个 KV 头切分 Ulysses Attention SP8，按 16 个 MoE 头切分 EP8（每卡 2 头），搭配 `--block-prefetch` 双缓冲流式加载 2–37 层 MoE 块，适配单机 8× Ascend 910B3（64 GiB/卡）。
- **910B3 八卡全栈推理优化**（[infer_magi2_482b_910b3_sp8_opt.sh](../example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_sp8_opt.sh)，严格遵守零 DiT Cache、零稀疏注意力、音频 VAE/DiT 切片全精度）：
  - **存储与显存编排**：`DirectBlockPrefetch` 消除 CPU 双拷贝 + 自适应 HBM 常驻（T2VA 常驻 22/40 层、R2VA 常驻 21/40 层，PCIe H2D stall 降至 `2.1 ms / 0.01%`）+ 鲲鹏 8-NUMA 绑核 + `MAGI2_NPU_QUEUE_LAG=1` 防止双池 Workspace OOM。
  - **多模态前后处理并行**：`Qwen3.5-27B TP8 + 多图 DP ViT`（R2VA 5 图编码 `57.6s -> 15.86s`）、`Wan2.2 5 图参考 VAE 并行编码 + CPU Offload`（`4.62s`）、`Turbo-VAED VAE8` HCCS 聚合解码（`2.16–2.52s`）、FFmpeg `faster -crf 17`。
  - **保精度量化与稠密 VcLaser v6**：流式分片在线 `W8A8 INT8`（36 层 MoE + 304 个非音频 `GroupedLinear`，`AUDIO` 切片强制 `BF16`，`mHC`/`router`/`sinks`/`adapters` 强制 `FP32`）；自定义 **VcLaser v6 + Fused FP32 Attention Sink**（100% 稠密注意力，`MIN_STEP=1` 保留第 0 步精确 BF16 FA，`PV7 >= 3`，`KGROUP=32`）。
  - **无损通信-计算异步掩盖**：`torch_npu.profiler` Level-1 实测 HCCL 通信掩盖率从 **`0% -> 48.6%`**（`630.9 ms/step` 被掩盖），涵盖 MoE `a2a_in/out` || `shared/modality` MLP、Attention `a2a_v/k` || `q_norm+rope`、VcLaser KV 准备 || `a2a_q` 及 `4+4` 分块 `head_to_seq_async`。
  - **5 个自研 AscendC 融合算子**（[x_base/x_base/operator/npu_fusion/magi2_ops/](../x_base/x_base/operator/npu_fusion/magi2_ops/) -> `libmagi2_fused_ops.so`）：`quant_q_b128`（**10.18×**）、双项补偿 `W_hi+W_lo` `row_rstd_bf16`（**5.03×**，省 `1.41–1.66 GiB` HBM，达 ~15-bit FP32 精度）、`attn_gate_unperm`（**3.68×**，位精确）、`mhc_sinkhorn_pre_mix`（**3.32×**，消除 ~9,800 次/步碎小算子）、稠密 `clipped_swiglu_quant`（**1.10×**，`F >= 8192`）。
- **统一接入 xGen 生态**：独立入口 [infer_magi2_482b.py](../example/diffusers/infer_magi2_482b.py)、统一入口 `example/diffusers/infer.py --model MAGI-2`、独立打包配置 `X_DIFFUSERS_PROFILE=magi2-482b` 以及多卡 HTTP 服务 [magi2_482b_server.py](../server/video/magi2_482b_server.py)。

## 环境依赖与打包

在仓库根目录使用独立 Python 环境，安装目标平台对应的 PyTorch / torchvision（昇腾需 `torch_npu`，CUDA 需 `flash-attn`），并确保系统存在 `ffmpeg`、`ffprobe` 与 `libsndfile`。Qwen3.5-27B 处理器按官方固定为 `transformers==5.17.0`。

```bash
python -m pip install -r x_diffusers/requirements-magi2-482b.txt
export PYTHONPATH="$PWD/x_base:$PWD/x_diffusers:$PYTHONPATH"
python example/diffusers/infer_magi2_482b.py --inspect --sp 8 --block-prefetch
```

打包独立 wheel：

```bash
X_DIFFUSERS_PROFILE=magi2-482b python -m pip wheel --no-deps ./x_diffusers
```

## 本地权重结构与校验

支持官方 [sand-ai/MAGI-2](https://huggingface.co/sand-ai/MAGI-2) 原始目录布局，可通过 `--model-path`、`MAGI2_CKPT_ROOT` 或当前目录 `ckpt/` 指定：

```text
ckpt/
  base/model.safetensors.index.json
  base/model-00001-of-00041.safetensors … model-00041-of-00041.safetensors
  base/audio_latent_stats.safetensors
  text_encoder/                         Qwen3.5-27B 模型与 processor
  vae/Wan2.2_VAE.pth
  ear_vae/pretrained_weight/ear_vae_44k.pyt
  turbo_vae/config.json
  turbo_vae/model.safetensors
```

```bash
export MAGI2_CKPT_ROOT=/path/to/MAGI-2-482B
python example/diffusers/infer_magi2_482b.py --check-checkpoint --sp 8 --block-prefetch
```

## 910B3 八卡 SP8 推理示例（10 秒）

- **全栈优化一键启动（推荐，3.4–4.1× 提速且 H3 Gate-1 11/11 全绿）**：先执行 `bash tools/build_magi2_910b3_ops.sh` 编译 5 个 Ascend C 融合算子，再按模式运行专用脚本（均封装自 [infer_magi2_482b_910b3_sp8_opt.sh](../example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_sp8_opt.sh)）：

```bash
export MODEL_PATH=/path/to/MAGI-2-482B

# 1) 10s T2VA (默认内置 sample_enhanced_t2v.json；540p 稳态 ~12.8s/step，可设 RESOLUTION=720p)
bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_t2va.sh

# 2) 10s I2VA (默认内置 sample_000.txt + sample_000.jpeg；可用 IMAGE_PATH / PROMPT_FILE 覆盖)
bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_i2va.sh

# 3) 10s R2VA (单图 / 5 图或多模态参考；支持 REFERENCE_IMAGES 或 REFERENCE_GROUPS)
PROMPT_FILE=/path/to/prompt.txt \
REFERENCE_IMAGES="/path/to/ref01.png /path/to/ref02.png /path/to/ref03.png /path/to/ref04.png /path/to/ref05.png" \
  bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_r2va.sh
```

- **纯无损 BF16 基线启动**：使用 `--sp 8 --block-prefetch --text-encoder-mode npu-stream` 或 [infer_magi2_482b_910b3_sp8.sh](../example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_sp8.sh)。

### 1. T2VA（文生音视频，官方样例 `sample_enhanced_t2v.json`）

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 example/diffusers/infer_magi2_482b.py \
  --device npu --sp 8 --block-prefetch --text-encoder-mode npu-stream \
  --model-path /path/to/MAGI-2-482B \
  --task-type t2va --resolution 540p --fps 12.5 --seconds 10 --seed 42 \
  --prompt-file example/diffusers/assets/magi2_482b/sample_enhanced_t2v.json \
  --save-path outputs/magi2_482b/t2va_10s.mp4
```

### 2. I2VA（首帧图生音视频，官方样例 `sample_000`）

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 example/diffusers/infer_magi2_482b.py \
  --device npu --sp 8 --block-prefetch --text-encoder-mode npu-stream \
  --model-path /path/to/MAGI-2-482B \
  --task-type i2va --resolution 540p --fps 12.5 --seconds 10 --seed 42 \
  --prompt-file example/diffusers/assets/magi2_482b/sample_000.txt \
  --image example/diffusers/assets/magi2_482b/sample_000.jpeg \
  --save-path outputs/magi2_482b/i2va_10s.mp4
```

### 3. R2VA（多参考图/视频/音频条件生成）

可通过 `--reference-groups` 传入完整 JSON，或使用便捷参数 `--reference-images` / `--reference-videos` / `--reference-audios`：

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 example/diffusers/infer_magi2_482b.py \
  --device npu --sp 8 --block-prefetch --text-encoder-mode npu-stream \
  --model-path /path/to/MAGI-2-482B \
  --task-type r2va --resolution 540p --fps 12.5 --seconds 10 --seed 42 \
  --prompt "ref_1 walks along the glowing coastline while the atmospheric waves and mood from ref_2 fill the background." \
  --reference-images example/diffusers/assets/magi2_482b/sample_000.jpeg \
  --reference-videos outputs/magi2_482b/t2va_10s.mp4 \
  --save-path outputs/magi2_482b/r2va_10s.mp4
```

### 4. 通过统一入口 `example/diffusers/infer.py` 调用

```bash
torchrun --standalone --nproc-per-node=8 example/diffusers/infer.py \
  --model MAGI-2 --pretrained_model_name_or_path /path/to/MAGI-2-482B \
  --task_type t2va --sp 8 --magi2_block_prefetch \
  --magi2_resolution 540p --magi2_fps 12.5 --magi2_seconds 10 \
  --prompt-file example/diffusers/assets/magi2_482b/sample_enhanced_t2v.json \
  --save_path outputs/magi2_482b/unified_t2va_10s.mp4
```

## Prompt Enhancement（PE）与任意第三方 OpenAI 兼容 API

默认关闭 PE（直接使用原始 prompt 或 `.json` 结构化 caption）。启用 `--enhance-prompt`（或统一入口 `--magi2_enhance_prompt`）后，支持任意第三方 OpenAI 兼容接口（OpenAI、OpenRouter、DeepSeek、Qwen/DashScope、Doubao/Ark、本地 vLLM/SGLang/Ollama 等）：

| 配置项 | 环境变量 | CLI 参数 | 说明 |
| --- | --- | --- | --- |
| API Key | `MAGI2_PE_API_KEY` | `--pe-api-key` | 未提供时自动跳过 PE 并使用原 prompt |
| 接口地址 | `MAGI2_PE_BASE_URL` | `--pe-base-url` | 任意 OpenAI `/v1` 兼容端点 |
| 模型名 | `MAGI2_PE_MODEL` | `--pe-model` | 文本 LLM（T2VA）或多模态 VLM（I2VA） |
| JSON 约束模式 | `MAGI2_PE_RESPONSE_MODE` | `--pe-response-mode` | `auto`（默认：`json_schema -> json_object -> none` 自动降级）、`json_schema`、`json_object`、`none` |

```bash
export MAGI2_PE_API_KEY="sk-..."
export MAGI2_PE_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export MAGI2_PE_MODEL="qwen-vl-max"
# CLI 自动对 T2VA/I2VA 执行扩写与 Markdown 渲染；R2VA 自动跳过
torchrun --standalone --nproc-per-node=8 example/diffusers/infer_magi2_482b.py \
  --device npu --sp 8 --block-prefetch --enhance-prompt \
  --prompt "雨夜街头，咖啡师递出一杯冒着热气的意式浓缩。" \
  --seconds 10 --resolution 540p --fps 12.5 --save-path outputs/magi2_482b/pe_t2va.mp4
```

## HTTP 推理服务（多卡 SP8）

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 server/video/magi2_482b_server.py \
  --device npu --sp 8 --block-prefetch --model-path /path/to/MAGI-2-482B \
  --host 0.0.0.0 --port 8080 --output-dir outputs/magi2_server
```

- `GET /health`：返回模型状态、SP 并行度、预取模式与输出目录。
- `POST /v1/generate`（兼容 `/generate`）：支持 `task_type`（`auto`/`t2va`/`i2va`/`r2va`）、`prompt`、`prompt_json`、`image`（本地路径或 base64 data URI）、`reference_groups`、`resolution`、`aspect_ratio`、`fps`、`seconds`、`seed`、`enhance_prompt` 以及请求级 `pe_base_url` / `pe_model` / `pe_api_key` / `pe_response_mode`。

## 显存预算与结构

| 项目（8 卡 SP8 + `--block-prefetch`） | 单卡字节 | 单卡 GiB |
| --- | ---: | ---: |
| 常驻层（0, 1, 38, 39 + 输入输出层）+ 2 个 MoE 设备槽 | 18,499,060,352 | 17.229 |
| 主机双缓冲暂存槽（pinned host memory） | 7,931,661,184 | 7.387 |
| 每去噪步搬运量（36 层 × 3.693 GiB） | 142,769,901,312 | 132.965 |
| Qwen3.5-27B（`--text-encoder-mode npu-stream`） | 仅编码期间峰值约 4–6 GiB，编码后即时释放回主机 | — |

## 单元测试与 910B3 实机验证结果

```bash
OMP_NUM_THREADS=1 python -m pytest -q tests/magi2_482b
```

- **单测与边界回归**：MAGI-2 适配/优化单测（含 [test_optimizations.py](../tests/magi2_482b/test_optimizations.py)）+ xGen 架构/边界回归，共 **76/76 passed**（0 failed）；41 分片 / 856 张量元数据校验全过。
- **8× Ascend 910B3（64 GiB/卡 · SP8 · 10 秒 `25fps` · 零 Cache / 零稀疏 / 音频全精度）S9 完整双分辨率实测**：

| 分辨率 | 任务 & 配置 | Tokens | Qwen3.5 TP8 | Step 1 (BF16 FA) | 稳态单步 | VAE8 解码 | 端到端耗时 | 峰值 Alloc/Res | 精度 / 加速备注 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `540p` | T2VA BF16 基线 (`S0`) | 114,983 | 22.3 s | — | 52.50 s | — | **877.25 s** | 25.1 / 26.7 GiB | Golden Ref（对 Omni 2,344s：`SSIM 0.843 G`、快 `2.67×`） |
| `540p` | **T2VA S9（冷 / 热实测）** | 114,983 | 13.40 / 4.35 s | 33.24 / 23.87 s | **12.98 s** | 2.29 s | **248.23 / 228.23 s** | 50.0 / 51.5 GiB | **`11/11 G`** · `vL 31.45 / aL 37.48 dB` · **3.84× vs S0 / 10.27× vs Omni** |
| `540p` | **I2VA S9**（`sample_000`） | 115,222 | 5.08 s | 23.17 s | **13.10 s** | 2.21 s | **235.50 s** | 52.6 / 54.0 GiB | **3.71×** vs BF16 基线（`874.32 s`） |
| `540p` | **R2VA S9 雨夜单图** | 118,719 | 5.44 s | 24.43 s | **13.38 s** | 2.20 s | **236.30 s** | 52.7 / 54.3 GiB | `ref01.png` 单图参考 |
| `540p` | R2VA 5 图雨夜 BF16 基线 (`R0`) | 135,039 | 57.62 s | — | 56.10 s | — | **977.87 s** | 28.9 / 30.9 GiB | Golden Ref |
| `540p` | **R2VA S9 雨夜 5 图** | 135,039 | 10.14 s | 30.68 s | **15.89 s** | 2.93 s | **292.74 s** | 51.8 / 52.2 GiB | **`11/11 G`** · `vL 32.21 / aL 43.49 dB` · **3.34× vs R0** |
| `720p` | **T2VA S9** | 228,887 | 8.97 s | 80.99 s | **37.12 s** | 4.19 s | **660.33 s** | 39.9 / 43.7 GiB | `HBM_RESERVE=30 GiB` · 14 层常驻 · 全量命中 VcLaser v6 |
| `720p` | **I2VA S9**（`sample_000`） | 229,126 | 5.29 s | 79.96 s | **37.18 s** | 3.86 s | **659.51 s** | 42.8 / 46.0 GiB | 全量命中 VcLaser v6 |
| `720p` | **R2VA S9 雨夜单图** | 232,623 | 6.01 s | 82.40 s | **38.48 s** | 3.83 s | **679.82 s** | 43.0 / 45.0 GiB | 全量命中 VcLaser v6 |
| `720p` | **R2VA S9 雨夜 5 图** | 248,943 | 10.46 s | 94.06 s | **43.27 s** | 4.09 s | **791.46 s** | 40.8 / 43.9 GiB | 含 5 图并行 RefVAE `23.41 s` · 全量命中 VcLaser v6 |

更多跨框架（vLLM-Omni / SGLang）精度与性能对比见 [MAGI2-482B-BENCHMARK-AND-PRECISION.md](MAGI2-482B-BENCHMARK-AND-PRECISION.md)。

## 来源与许可

本适配基于 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)。Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. 使用、再分发、模型训练和商业用途受 [MAGI Model Community License](../x_diffusers/x_diffusers/framework/magi2_482b/LICENSE) 约束；随附 [NOTICE](../x_diffusers/x_diffusers/framework/magi2_482b/NOTICE) 和 [第三方许可](../x_diffusers/x_diffusers/framework/magi2_482b/THIRD_PARTY_LICENSES.md)。
