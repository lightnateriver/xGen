# MAGI-2 正式版 482B（xGen V0.7.4 完整适配）

本分支从 xGen `V0.7.4`（`48bef08`）切出，完整适配 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2) 正式版 482B 模型（`sand-ai/MAGI-2`，非 Preview），覆盖以下能力：

- **全模态生成**：`T2VA`（文生音视频）、`I2VA`（首帧图生音视频）、`R2VA`（多参考图/参考视频/参考音频联合条件生成，`ref_1..ref_N` 槽位）。
- **Prompt Enhancement（PE）与任意第三方 API 接入**：内置官方 `t2v.md` / `i2v.md` 提示词模板、Strict JSON Schema 与确定性 `pe_markdown.render_markdown()`，支持通过环境变量或 CLI/HTTP 参数接入**任意 OpenAI 兼容第三方 LLM/VLM API**（`auto` 模式下自动降级 `json_schema -> json_object -> none` 并剥离 Markdown 代码块）；R2VA 或未配置 Key 时自动跳过。
- **DiT Attention SP8 + EP8 与 910B3 双缓冲预取**：8 卡按 8 个 KV 头切分 Ulysses Attention SP8，按 16 个 MoE 头切分 EP8（每卡 2 头），搭配 `--block-prefetch` 双缓冲流式加载 2–37 层 MoE 块，适配单机 8× Ascend 910B3（64 GiB/卡）。
- **910B3 NPU 专项优化**：
  - 消除 `_grouped_experts` 中两次 int64 `ArgSort` AICPU 回退（路由 ID 范围 0..255 在 FP32 精确表示，逆置换改为 O(N) 索引散射）。
  - `JointTextEncoder` 新增 `layer_offload=True`（`--text-encoder-mode npu-stream`），将 Qwen3.5-27B 的 64 层逐层流式搬入 NPU 0 执行，单卡峰值约 4–6 GiB HBM，避免长 PE/R2VA 提示词在 CPU 上编码耗时数十分钟。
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

所有单机 8 卡 910B3 推理推荐使用 `--sp 8 --block-prefetch --text-encoder-mode npu-stream`（`auto` 搭配 `--block-prefetch` 时默认启用 `npu-stream`）。也可直接调用脚本 [infer_magi2_482b_910b3_sp8.sh](../example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_sp8.sh)。

### 1. T2VA（文生音视频，官方样例 `sample_enhanced_t2v.json`）

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 example/diffusers/infer_magi2_482b.py \
  --device npu --sp 8 --block-prefetch --text-encoder-mode npu-stream \
  --model-path /home/models/MAGI-2-482B \
  --task-type t2va --resolution 540p --fps 12.5 --seconds 10 --seed 42 \
  --prompt-file example/diffusers/assets/magi2_482b/sample_enhanced_t2v.json \
  --save-path outputs/magi2_482b/t2va_10s.mp4
```

### 2. I2VA（首帧图生音视频，官方样例 `sample_000`）

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
torchrun --standalone --nproc-per-node=8 example/diffusers/infer_magi2_482b.py \
  --device npu --sp 8 --block-prefetch --text-encoder-mode npu-stream \
  --model-path /home/models/MAGI-2-482B \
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
  --model-path /home/models/MAGI-2-482B \
  --task-type r2va --resolution 540p --fps 12.5 --seconds 10 --seed 42 \
  --prompt "ref_1 walks along the glowing coastline while the atmospheric waves and mood from ref_2 fill the background." \
  --reference-images example/diffusers/assets/magi2_482b/sample_000.jpeg \
  --reference-videos outputs/magi2_482b/t2va_10s.mp4 \
  --save-path outputs/magi2_482b/r2va_10s.mp4
```

### 4. 通过统一入口 `example/diffusers/infer.py` 调用

```bash
torchrun --standalone --nproc-per-node=8 example/diffusers/infer.py \
  --model MAGI-2 --pretrained_model_name_or_path /home/models/MAGI-2-482B \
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
  --device npu --sp 8 --block-prefetch --model-path /home/models/MAGI-2-482B \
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

- **单测与边界回归**：MAGI-2 27 项 + xGen 架构/边界 47 项，共 **74/74 passed**；41 分片 / 856 张量元数据校验全过。
- **8× Ascend 910B3（64 GiB/卡 · SP8 · 无损 BF16 稠密 · 10 秒）实测记录**：

| 任务 | 规格（10s · SP8） | 端到端耗时 | 峰值 HBM (Rank 0) | 关键校验 |
|---|---|---:|---:|---|
| **T2VA**（官方 `sample_enhanced_t2v.json`） | `540p · 25 fps`（250 帧） | **877.25 s** | **25.07 GiB** | 对比 vLLM-Omni 同 seed：`SSIM=0.8429 (G)`、`C*=1.0014×`、音频频谱相关 **`0.9986`**、速度快 **2.67×**（vs Omni 2,344s） |
| **I2VA**（官方 `sample_000`） | `540p · 25 fps`（250 帧） | **874.32 s** | **27.98 GiB** | 44.1 kHz 立体声 + 精确 10.00s + 有限潜空间 |
| **T2VA**（官方 `sample_enhanced_t2v.json`） | `540p · 12.5 fps`（125 帧） | **819.97 s** | **21.65 GiB** | 含首步编译；稳态 `43.8s/step`，零 MoE ArgSort AICPU 告警 |
| **I2VA**（官方 `sample_000`） | `540p · 12.5 fps`（125 帧） | **725.53 s** | **24.57 GiB** | 同进程复用无泄漏，`43.3s/step` |
| **R2VA**（`sample_000.jpeg` + 音视频双参考） | `540p · 12.5 fps`（125 帧） | **955.61 s** | **28.50 GiB** | `119,692 tokens`，Qwen3.5 `npu-stream` 多模态编码 `106.8s` |

更多跨框架（vLLM-Omni / SGLang）精度与性能对比见 [MAGI2-482B-BENCHMARK-AND-PRECISION.md](MAGI2-482B-BENCHMARK-AND-PRECISION.md)。

## 来源与许可

本适配基于 [SandAI-org/MAGI-2](https://github.com/SandAI-org/MAGI-2)。Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. 使用、再分发、模型训练和商业用途受 [MAGI Model Community License](../x_diffusers/x_diffusers/framework/magi2_482b/LICENSE) 约束；随附 [NOTICE](../x_diffusers/x_diffusers/framework/magi2_482b/NOTICE) 和 [第三方许可](../x_diffusers/x_diffusers/framework/magi2_482b/THIRD_PARTY_LICENSES.md)。
