# MAGI-2 (482B) 跨框架组件精度与各硬件基线性能对比

> 整理日期：2027-01-01  
> 数据来源：`vllm-project/vllm-omni` (`main` 分支 `recipes/SandAI/MAGI-2/*.md` 与 `vllm_omni/diffusion/models/magi2/` 源码)、vLLM 官方博客、LMSYS SGLang Diffusion Day-0 博客，以及本机 8× Ascend 910B3 xGen 实测。

---

## 一、vLLM-Omni vs xGen 在 910B (A2) / 910C (A3) NPU 上的组件精度对比

| 组件 | vLLM-Omni（910B / 910C NPU） | xGen `feat/magi2-482b`（910B / 910C NPU） | 源码与架构备注 |
|---|---|---|---|
| **DiT 主干**（MoE 路由/共享/模态专家、QKV/O、Split/Merge） | **仅 `BF16`**（无量化） | **`BF16` 基线 + 可选流式分片 `W8A8 INT8`**（非音频 36 MoE + 304 Linear，`AUDIO` 切片强制 `BF16`） | Router、Sink、4 路 mHC 保持 **`FP32`**（含双项补偿 `W_hi+W_lo` AscendC `row_rstd_bf16`）。vLLM-Omni 的 MXFP8/MXFP4 锁死 `is_a5()`（仅 950DT），910B/910C 上无量化实现。 |
| **DiT Attention** | **`BF16`**（+ FP32 LSE / Sink） | **`BF16`** 或 **100% 稠密 VcLaser v6 INT8-PV8/PV7 + Fused FP32 Sink**（`MIN_STEP=1`） | vLLM-Omni 910B/C 仅支持 BF16；xGen 适配自研稠密 VcLaser v6 + 融合 FP32 Sink（零稀疏、零 Cache，单核提速 **2.39×**，`cos=0.99972`）。 |
| **Text Encoder（Qwen3.5-27B）** | **`BF16`**（8 卡 TP8） | **`BF16`**（8 卡 **`TP8 + 多图 DP ViT`**，或单卡 `npu-stream`） | 输出第 61 层 `BF16`；TP8+DP ViT 将 T2VA 文本编码压至 `6.5–9.0s`、R2VA 5 图编码由 `57.6s -> 15.86s`（**3.63×**）。 |
| **Video Encoder（Wan2.2 VAE）** | **`FP32`** | **`FP32`**（支持多参考图 **8 卡并行编码 + CPU Offload**） | R2VA 5 图参考编码压至 **`4.62s`** 且零常驻 HBM，保持完整 `FP32` 精度。 |
| **Video Decoder（Turbo-VAED）** | **`BF16`**（8 卡时间切片 VAE8） | **`BF16`**（8 卡时间切片 **VAE8 + HCCS 张量聚合**） | 250 帧 540p 视频解码压至 **`2.16–2.52s`**；潜空间归一化保持 `FP32`。 |
| **Audio VAE（EAR-VAE 44.1kHz）** | **主体 `FP32`**（内部 Attn **`FP16`**） | **主体 `FP32`**（内部 Attn **`FP16`**） | 模型主体与 RoPE 保持 `FP32`，仅音频 Attention 在 NPU 上临时转 `FP16` 计算后还原 `FP32`。 |

### 算法与随机种子等价性核对
- **噪声派生**：两边 100% 逐字符一致，均为 CPU `sha256(f"{seed}:base_video")` / `sha256(f"{seed}:base_audio")` 派生独立 `torch.Generator("cpu")`。
- **Euler 调度**：均为 16 步无 CFG，`video_shift=7.0`、`audio_shift=3.0`，I2VA 首帧每步保持 `t=0` 干净。
- **跨框架微差来源**：(1) Attention 底层算子归约顺序（`npu_fusion_attention` vs `npu_fused_infer_attention_score_v2`）；(2) `transformers` 版本（官方与 xGen 锁 `5.17.0`，vLLM-Omni 最新镜像为 `5.19.0`）；(3) vLLM-Omni 若开启稀疏注意力（`sparsity > 0`）会偏离稠密基线。

---

## 二、跨框架跨硬件基线性能对比表

### 2.1 标准高质量档：`10s · 720p (1280×720) · 25 fps`（250 帧，16 steps，T2VA）

| 框架 | 硬件配置 | 精度 / 关键策略 | 端到端耗时 | 峰值显存 |
|---|---|---|---:|---:|
| **vLLM-Omni** | 8× NVIDIA B300 | Native BF16（40/40 层常驻） | **116.05 s** | 166.98 GiB |
| **vLLM-Omni** | 8× NVIDIA B300 | FlashInfer BF16（40/40 层常驻） | **113.36 s** | 173.42 GiB |
| **vLLM-Omni** | 8× NVIDIA B300 | FlashInfer MXFP8 | **114.15 s** | 114.73 GiB |
| **vLLM-Omni** | 8× NVIDIA B300 | FlashInfer NVFP4 | **111.58 s** | 89.41 GiB |
| **SGLang Diffusion** | 8× NVIDIA H200 | Balanced（FP8 专家） | **115.5 s** | — |
| **SGLang Diffusion** | 4× NVIDIA B300 | Balanced（FP8 + Sol-Attn） | **122.6 s** | — |
| **SGLang Diffusion** | 8× AMD MI355X | Balanced（Speech-safe FP8） | **68.5 s** | — |
| **SGLang Diffusion** | 8× AMD MI355X | Fast（MXFP4） | **56.6 s** | — |
| **SGLang Diffusion** | 8× AMD MI355X | Fast + AITER Sol-Attn (β=0.5) + 7-skip Cache | **47.7 s** | — |
| **xGen（本次实测 · S9 全栈优化）** | **8× Ascend 910B3 (64G)** | **T2VA / I2VA / R2VA-1图 / R2VA-5图 · 100% 稠密 + 零 Cache + W8A8 + VcLaser v6 Sink + 5×AscendC** | **660.3 s / 659.5 s / 679.8 s / 791.5 s**（稳态 `37.1–43.3 s/step`） | **39.9–43.0 GiB** |

### 2.2 快速预览 / 轻载档：`10s · 540p (896×512) · 12.5 fps`（125 帧，16 steps）

| 框架 | 硬件配置 | 任务 & 策略 | 端到端耗时 | 峰值显存（Rank 0） |
|---|---|---|---:|---:|
| **SGLang Diffusion** | 8× AMD MI355X | T2VA · Balanced / Fast（FP8 / MXFP4） | **9.2 s / 8.5 s** | — |
| **SGLang Diffusion** | 8× NVIDIA H200 | T2VA · Balanced（FP8 专家） | **18.4 s** | — |
| **SGLang Diffusion** | 4× NVIDIA B300 | T2VA · Balanced（FP8 + Sol-Attn） | **19.7 s** | — |
| **xGen（本次实测 · S9 全栈优化）** | **8× Ascend 910B3 (64G)** | **T2VA · `540p · 25fps · 10s` · W8A8 + 稠密 VcLaser v6 + 异步掩盖 + 5×AscendC (`S9`)** | **248.23 s 冷 / 228.23 s 热**（稳态 **`12.98 s/step`**，**10.27× vs Omni**，**11/11 G**） | **50.02 GiB** |
| **xGen（本次实测 · S9 全栈优化）** | **8× Ascend 910B3 (64G)** | **I2VA / R2VA-1图 / R2VA-5图 · `540p · 25fps · 10s` · 同进程 S9 全栈优化** | **235.50 s / 236.30 s / 292.74 s**（稳态 `13.10 / 13.38 / 15.89 s/step`，**11/11 G**） | **51.84–52.73 GiB** |
| **xGen（本次实测 · BF16 基线）** | **8× Ascend 910B3 (64G)** | **T2VA · `540p · 25fps · 10s` · 无损 BF16 + BlockPrefetch (SP8)** | **877.25 s**（52.5s/step） | **25.07 GiB** |
| **xGen（本次实测 · BF16 基线）** | **8× Ascend 910B3 (64G)** | **R2VA 5 图雨夜 · `540p · 25fps · 10s` · 无损 BF16 + BlockPrefetch (SP8)** | **977.87 s**（56.1s/step） | **28.92 GiB** |
| **xGen（本次实测）** | **8× Ascend 910B3 (64G)** | **I2VA · `540p · 25fps · 10s` · 无损 BF16 + BlockPrefetch (SP8)** | **874.32 s**（52.5s/step） | **27.98 GiB** |
| **vLLM-Omni（同机实测）** | **8× Ascend 910B3 (64G)** | **T2VA · `540p · 25fps · 10s` · 无损 BF16 + DLO (USP8)** | **2,344 s**（~143s/step，另冷启 299s） | — |
| **xGen（本次实测）** | **8× Ascend 910B3 (64G)** | **T2VA · `540p · 12.5fps · 10s` · 无损 BF16 + BlockPrefetch (SP8)** | **819.97 s**（含首步编译；稳态 43.8s/step） | **21.65 GiB** |
| **xGen（本次实测）** | **8× Ascend 910B3 (64G)** | **I2VA · `540p · 12.5fps · 10s` · 无损 BF16 + BlockPrefetch (SP8)** | **725.53 s**（43.3s/step） | **24.57 GiB** |
| **xGen（本次实测）** | **8× Ascend 910B3 (64G)** | **R2VA（双参考 119.7K tokens）· `540p · 12.5fps · 10s` (SP8)** | **955.61 s**（52.2s/step） | **28.50 GiB** |

### 2.2.1 同机 8× 910B3 精度对齐实测（xGen vs vLLM-Omni · `540p · 25fps · 10s · seed=42` · T2VA）

- **注**：上游 `quay.io/ascend/vllm-omni:magi-2` 在 CANN 9.3 下默认调用 `npu_fused_infer_attention_score_v2`，长序列（`S=114,983 > 64K`）会触发 A3/A5 专属的 `EagleFusedInferAttentionScore` 导致 910B3 报错；本次同机对照仅通过只读挂载将其单序列注意力切换为 `npu_fusion_attention(BNSD)`，其余代码零改动。
- **Gate-1 v2.2 定量审计结论（全绿通过，0 Alerts，不触发 Pro 复核）**：
  - **SSIM**：`0.8429`（`p10 = 0.7794`，**`G`**） · **RGB PSNR**：`23.13 dB`
  - **清晰度 / 高频比**：`Sharp = 0.896×`（**`B`**，差异主要来自封装码率 1.83 MiB vs 5.23 MiB） · `HF = 0.947×`（**`G`**）
  - **时序闪烁 / 切镜熔融**：`d2 = 0.856×` · `edge_d2 = 0.862×` · `alt_flk = 0.903×`（**`G`**） · `excess_smear = 0 f`
  - **色彩影调**：`CIELAB C* = 1.0014×`（后段 `0.9993×`） · `HSV Sat = 1.0133×` · `L_std = 1.0027×` · `Δp02 = +0.0003`（**`G · CLEAN`**）
  - **44.1 kHz 立体声音频**：中频频谱相关性 **`0.9986`** · `audHF = 1.032×` · `RMS 0.0754 vs 0.0753`（几乎逐点重合）
  - **速度对比**：xGen **`877.25 s`** vs vLLM-Omni **`2,344 s`**（**xGen 快 2.67×**）

### 2.3 短片全硬件矩阵：`4s · 720p (1280×720) · 25 fps`（vLLM-Omni 官方实测：Dense → Sol-Attn）

| 框架 | 硬件（8 卡） | 专家格式 & 常驻层 | T2VA (s) | I2VA (s) | R2VA 混合参考 (s) | Dense 峰值显存 |
|---|---|---|---:|---:|---:|---:|
| **vLLM-Omni** | 8× NVIDIA B200 | FlashInfer BF16（40/40） | 31.72 → **25.12** | 32.10 → **30.68** | **54.48** → 79.76 | 173.14 GiB |
| **vLLM-Omni** | 8× NVIDIA B300 | Native BF16（40/40） | **34.34** | **35.08** | **57.11** | 183.78 GiB |
| **vLLM-Omni** | 8× NVIDIA H100 80G | FlashInfer FP8（8/40 + DLO） | 62.04 → **51.08** | 62.39 → **58.56** | **99.63** → 109.24 | 38.53 GiB |
| **vLLM-Omni** | 8× NVIDIA H200 | FlashInfer FP8（8/40 + DLO） | 62.30 → **50.73** | 63.06 → **58.23** | **99.42** → 107.22 | 38.52 GiB |
| **vLLM-Omni** | 8× RTX PRO 6000 | FlashInfer NVFP4（8/40 + DLO） | 128.97 → **79.32** | 145.56 → **84.33** | 229.60 → **180.46** | 32.74 GiB |
| **vLLM-Omni** | 8× AMD MI325X 256G | Native BF16（40/40） | **80.5**（首请 130.3） | **82.5** | — | — |

---

## 三、关于 `25 fps` vs `12.5 fps` 的说明

- **官方默认与推荐档位**：**`25 fps`**（`720p · 25fps · 10s` 是 SandAI 官方默认质量交付档，对应 63 视频 latent 帧 → 250 输出帧，动态最流畅）。
- **为何同时原生提供 `12.5 fps`**：
  - 视频 VAE 时间下采样倍率为 `4×`，`12.5 fps` 下 10s 仅需 **32 个视频 latent 帧**（125 输出帧），是 `25 fps`（63 帧）的**一半**。
  - DiT 序列总长度减半后，Attention 二次方计算量下降约 **3–4×**，激活显存显著降低，因此 SGLang 等框架常把 **`540p · 12.5fps · 10s`** 作为快速预览/抽卡档（如 H200 上仅 18.4s，相比 `720p · 25fps` 的 115.5s 快 **6×**），而把 **`720p · 25fps · 10s`** 作为最终高质量出片档。
  - `resolution`（`540p`/`720p`）与 `fps`（`12.5`/`25`）在 MAGI-2 中完全正交，可自由组合。
