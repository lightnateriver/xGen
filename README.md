# xGen

[![xGen 多模态生成异构推理引擎 · 六层特性架构](docs/assets/xgen-six-layer-architecture.png)](docs/assets/xgen-six-layer-architecture.png)

xGen 是面向 NVIDIA GPU 和昇腾 NPU 的音视频生成引擎，提供命令行、HTTP 和集成适配。V0.7.5 新增 **Ascend 910B3 × MAGI-2 (482B)** 全模态音视频支持（T2VA / I2VA / R2VA）；MiniMax-H3 支持文字、首尾帧及图片/视频/音频参考生成；H3-Image 提供独立的图像生成与编辑。

[V0.7.5 · 910B3 × MAGI-2](#magi2-910b3) · [V0.7.4 · 950 DT 八卡](#h3-950dt) · [950 DT Agent 交接](docs/H3-NPU-950DT-V074-HANDOFF.md) · [精度质检工具包](tools/h3_qc/README.md) · [V0.7.3 · 910B3 八卡](#h3-results) · [H3-Image 单卡](#h3-image-sp1) · [xGen 架构](#xgen-architecture) · [Omni 接入架构](#h3-backend) · [其他平台与任务](#快速开始) · [文档目录](docs/README.md)

**首次在 8 × Ascend 910B3 上部署 MAGI-2（V0.7.5）**　[安装依赖与编译 5 个 Ascend C 融合算子](tools/build_magi2_910b3_ops.sh) → [T2VA / I2VA / R2VA 一键启动](#magi2-910b3-launch) → [完整架构、PE 与基准说明](docs/MAGI2-482B.md)。
**首次在 8 × Ascend 950 DT 上部署（V0.7.4）**　[编译 950 DT 融合算子与三档启动](docs/H3-NPU-950DT-V074-HANDOFF.md) → [标准扩写测试用例集（已随仓库发布）](benchmarks/h3_950dt_inputs/manifest_v2.json) → [量化与多模态精度质检](tools/h3_qc/README.md)。
**首次在 8 × 910B3 上部署（V0.7.3）**　[离线安装 VC 和八个融合库](docs/H3-VC-INSTALL.md) → [制表与启动](#h3-standalone) → [五图性能配置与验收](docs/H3-NPU-BEST-CONFIG.md)。标准输入单独交付，仓库只提供哈希。

<a id="magi2-910b3"></a>
## V0.7.5 · Ascend 910B3 × MAGI-2 (482B) 全模态支持与全栈优化

在 **8 × Ascend 910B3（64 GiB/卡，CANN 9.1，PyTorch 2.10）** 上，V0.7.5 完整适配正式版 **MAGI-2 (482B)**（`sand-ai/MAGI-2`），覆盖 **T2VA / I2VA / R2VA** 全模态音画同步生成与任意第三方 OpenAI 兼容 Prompt Enhancement（默认关闭）。全部优化严格遵守三条底线：**零 DiT Cache / 跳步、100% 稠密注意力（零稀疏）、音频 VAE（EAR-VAE）及 DiT 音频切片全程 FP32/BF16**，且每步均经 [`tools/h3_qc/h3_quant_audit.py`](tools/h3_qc/README.md) v2.2 Gate-1 定量门禁与 Gate-2 视觉/频谱复核通过。

[![MAGI-2 482B 8× Ascend 910B3 10s T2VA 延迟瀑布图](docs/assets/magi2-910b3-t2va-waterfall.svg)](docs/assets/magi2-910b3-t2va-waterfall.svg)

### 8 × Ascend 910B3 S9 全栈优化完整性能实测（`10.0s · 25 fps · 250 帧 · 16 steps · SP8 · seed=42 · PE OFF`）

- **全栈优化栈（S9 统一版）**：`DirectBlockPrefetch` 直通 H2D + 自适应常驻层（`540p` 常驻 21/40 层、`720p` 常驻 14/40 层，PCIe H2D stall 仅 `2.0–2.1 ms / 0.01%`）+ 41 分片锁步在线 W8A8（36 MoE + 304 非音频线性层，`AUDIO` 切片强制 BF16）+ 稠密 **VcLaser v6 + 融合 FP32 Attention Sink**（`MIN_STEP=1` 保留第 0 步精确 BF16 FA 锚定精度，全 8 组 `115K–249K <= 262,144` 全量命中，单核 `2.39×`）+ 无损通信-计算异步掩盖（Level-1 Profiler 实证 HCCL 掩盖率 **`0% → 48.6%`**，`630.9 ms/step`）+ **5 个自研 `dav-2201` Ascend C 融合算子**（`quant_q_b128` `10.18×`、双项补偿 `W_hi+W_lo` `row_rstd_bf16` `5.03×`、`attn_gate_unperm` `3.68×`、`mhc_sinkhorn_pre_mix` `3.32×`、稠密 `clipped_swiglu_quant` `1.10×`）+ `Qwen3.5-27B TP8/DP ViT` + 并行 Wan2.2 参考 VAE + `Turbo-VAED VAE8` HCCS 聚合解码（`540p 2.2–2.9 s` / `720p 3.8–4.2 s`）。

#### 1) 完整双分辨率实测表（`540p 896×512` 与 `720p 1280×720`）

两端在同一台 8 卡 Ascend 910B3 服务器上运行，每组使用相同的提示词和参考素材。每行给出单次请求的耗时。**xGen 加速比 = vLLM-Omni E2E ÷ xGen S9 E2E**，按原始计时计算。

| 分辨率 | 任务 | Tokens | xGen S9 E2E | vLLM-Omni BF16 E2E | xGen 加速比 |
|---|---|---:|---:|---:|---:|
| `540p` | T2VA（首请求） | 114,983 | **248.23 s** | 2415.10 s | **9.73×** |
| `540p` | T2VA（热态） | 114,983 | **228.23 s** | 2338.73 s | **10.25×** |
| `540p` | I2VA（首帧图） | 115,222 | **235.50 s** | 2332.30 s | **9.90×** |
| `540p` | R2VA（雨夜单图） | 118,719 | **236.30 s** | 2333.83 s | **9.88×** |
| `540p` | R2VA（雨夜 5 图） | 135,039 | **292.74 s** | 2367.39 s | **8.09×** |
| `720p` | T2VA（1 步预热后） | 228,887 | **658.08 s** | 2372.33 s | **3.60×** |
| `720p` | I2VA（首帧图） | 229,126 | **659.51 s** | 2367.62 s | **3.59×** |
| `720p` | R2VA（雨夜单图） | 232,623 | **679.82 s** | 2374.67 s | **3.49×** |
| `720p` | R2VA（雨夜 5 图） | 248,943 | **791.46 s** | 2300.72 s | **2.91×** |

- **540p**　两端均依次运行 T2VA、I2VA、单图和五图 R2VA，再在原进程中复跑 T2VA 得到热态成绩。上方瀑布图的 2344 s 是 S0 阶段的 Omni 基线，本表的热态加速比使用本轮实测的 2338.73 s。
- **720p**　T2VA 在两端各预热 1 步后计时 16 步。I2VA 和单图 R2VA 均在 T2VA 之后运行。五图 R2VA 沿用 xGen 同批次成绩，Omni 首轮受共卡影响，表中采用独占 8 卡、用相同五图预热 1 步后的复测结果。
- **计时**　不计服务启动、权重初始化和单独的预热请求。xGen 计时覆盖 `pipe.run`，包含 latent 保存和 MP4 写出。Omni 计时从本机 `/v1/videos/sync` 请求发出到完整接收 MP4。
- **环境**　xGen S9 使用 CANN 9.1。vLLM-Omni 使用 `ascend/vllm-omni:magi-2`（CANN 9.3），启用 BF16 稠密注意力、SP8、文本编码 TP8、VAE 八卡分片和逐层卸载（常驻 0 层，关闭 AllGather），`magi2_moe_chunk_rows=16384`。针对 910B3 的长序列，Omni 使用兼容补丁调用 `npu_fusion_attention`（BNSD）并以 FP32 计算 LSE。

<details>
<summary>xGen S9 分阶段耗时、峰值显存及相对 xGen BF16 基线的加速比</summary>

| 分辨率 | 任务模式 | Tokens | Qwen3.5 TP8 | Step 1 (BF16 FA) | 稳态单步 (PV7) | 去噪耗时 | VAE8 解码 | **端到端 E2E** | 峰值 Alloc / Res (Rank 0) | 相对 xGen BF16 加速 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`540p`** | **T2VA（首请求）** | 114,983 | 13.40 s | 33.24 s | 12.99 s | 230.05 s | 2.67 s | **248.23 s** | 49.73 / 51.36 GiB | **3.53×** vs S0 |
| **`540p`** | **T2VA（热态）** | 114,983 | 4.35 s | 23.87 s | **12.98 s** | 220.08 s | 2.29 s | **228.23 s** | 50.02 / 51.49 GiB | **3.84×** vs S0 |
| **`540p`** | **I2VA（首帧图）** | 115,222 | 5.08 s | 23.17 s | **13.10 s** | 220.88 s | 2.21 s | **235.50 s** | 52.64 / 54.01 GiB | **3.71×** vs BF16（`874.32 s`） |
| **`540p`** | **R2VA（雨夜单图）** | 118,719 | 5.44 s | 24.43 s | **13.38 s** | 226.91 s | 2.20 s | **236.30 s** | 52.73 / 54.26 GiB | — |
| **`540p`** | **R2VA（雨夜 5 图）** | 135,039 | 10.14 s | 30.68 s | **15.89 s** | 271.85 s | 2.93 s | **292.74 s** | 51.84 / 52.21 GiB | **3.34×** vs R0（`977.87 s`） |
| **`720p`** | **T2VA（首请求）** | 228,887 | 8.97 s | 80.99 s | **37.12 s** | 644.23 s | 4.19 s | **660.33 s** | 39.87 / 43.68 GiB | — |
| **`720p`** | **T2VA（1 步预热后）** | 228,887 | 5.23 s | 79.64 s | **37.28 s** | 645.91 s | 3.95 s | **658.08 s** | 40.15 / 44.16 GiB | — |
| **`720p`** | **I2VA（首帧图）** | 229,126 | 5.29 s | 79.96 s | **37.18 s** | 644.72 s | 3.86 s | **659.51 s** | 42.78 / 45.99 GiB | — |
| **`720p`** | **R2VA（雨夜单图）** | 232,623 | 6.01 s | 82.40 s | **38.48 s** | 667.25 s | 3.83 s | **679.82 s** | 42.95 / 44.96 GiB | — |
| **`720p`** | **R2VA（雨夜 5 图）** | 248,943 | 10.46 s | 94.06 s | **43.27 s** | 750.96 s | 4.09 s | **791.46 s** | 40.79 / 43.91 GiB | — |

720p T2VA 的首请求与预热后成绩分开列出。第 1 步使用 BF16 FlashAttention（`MAGI2_VCLASER_MIN_STEP=1`），第 2–3 步使用 PV8，第 4–16 步使用 PV7（`KGROUP=32`）。540p 和 720p 的 `MAGI2_HBM_RESERVE_GIB` 分别为 16 和 30，分别常驻 21 层和 14 层。雨夜 5 图的并行 RefVAE 编码用时分别为 6.24 s 和 23.41 s，已计入 E2E。

</details>

#### 2) H3 Gate-1 / Gate-2 精度审计汇总（`540p · 25fps · 10s · SP8 · seed=42`，对比同机 BF16 Golden Ref）

| 场景 | 方案 | `vLat / aLat PSNR` | `SSIM` | `Sharp / HF` | 色彩 `C* / L_std` | 音频 `mid_corr` | Gate-1 / Gate-2 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| **T2VA**（114,983 tokens） | xGen BF16 (`S0`, 877.25s) vs Omni BF16 (2,344s) | — | 0.8429 | 0.896× / 0.947× | 1.001× / 1.003× | 0.9986 | 跨框架全绿 · 0 alerts · 快 Omni `2.67×` |
| **T2VA**（114,983 tokens） | **xGen S9 全栈优化** vs `S0` | **31.45 / 37.48 dB** | **0.8956** | 0.978× / 1.018× | 0.978× / 0.970× | 0.9662 | **`11/11 G`** · 0 melt · 0 alerts · Gate-2 PASS |
| **R2VA 5 图雨夜**（135,039 tokens） | **xGen S9 全栈优化 (`R2b`)** vs `R0` | **32.21 / 43.49 dB** | **0.8069** | 1.008× / 1.023× | 0.981× / 0.998× | 0.992+ | **`11/11 G`** · 0 melt · 0 alerts · Gate-2 PASS |

<a id="magi2-910b3-launch"></a>
### 启动脚本与多模式运行说明（T2VA / I2VA / R2VA）

**1. 安装依赖与编译 MAGI-2 910B3 融合算子**（CANN 9.1+、PyTorch 2.10、`transformers==5.17.0`；VcLaser 基础库沿用下方 [910B3 离线安装](docs/H3-VC-INSTALL.md)）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install -r x_diffusers/requirements-magi2-482b.txt
bash tools/build_magi2_910b3_ops.sh          # 编译 libmagi2_fused_ops.so -> build/magi2-npu/
export MODEL_PATH=/path/to/MAGI-2-482B       # 指向官方 sand-ai/MAGI-2 权重目录
```

**2. 按模式一键启动（8 × 910B3 优化版，默认 `540p · 25fps · 10s`，可通过 `RESOLUTION=720p` 切换 720p）**：

| 模式 | 专用启动脚本 | 必填 / 默认输入 | 一键命令示例 |
|---|---|---|---|
| **T2VA**（文生音视频） | [`infer_magi2_482b_910b3_t2va.sh`](example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_t2va.sh) | 默认内置官方 `sample_enhanced_t2v.json`；可用 `PROMPT` 或 `PROMPT_FILE` 覆盖 | `MODEL_PATH=$MODEL_PATH bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_t2va.sh` |
| **I2VA**（首帧图生音视频） | [`infer_magi2_482b_910b3_i2va.sh`](example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_i2va.sh) | 默认内置官方 `sample_000.txt` + `sample_000.jpeg`；可用 `IMAGE_PATH` / `PROMPT_FILE` 覆盖 | `MODEL_PATH=$MODEL_PATH bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_i2va.sh` |
| **R2VA**（多参考图/视频/音频） | [`infer_magi2_482b_910b3_r2va.sh`](example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_r2va.sh) | 需提供 `PROMPT_FILE`（或 `PROMPT`）+ `REFERENCE_IMAGES`（或 `REFERENCE_GROUPS` JSON） | `MODEL_PATH=$MODEL_PATH PROMPT_FILE=/path/prompt.txt REFERENCE_IMAGES="/path/ref01.png /path/ref02.png" bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_r2va.sh` |
| **纯无损 BF16 基线** | [`infer_magi2_482b_910b3_sp8.sh`](example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_sp8.sh) | `TASK_TYPE=t2va\|i2va\|r2va` + 对应输入（不启用量化与 VcLaser，作精度真值对照） | `MODEL_PATH=$MODEL_PATH TASK_TYPE=t2va PROMPT_FILE=example/diffusers/assets/magi2_482b/sample_enhanced_t2v.json bash example/diffusers/scripts/magi2_482b/infer_magi2_482b_910b3_sp8.sh` |

- **常用可调环境变量**：`RESOLUTION=540p|720p`（脚本自动按分辨率与任务设置 `MAGI2_HBM_RESERVE_GIB`：`540p` T2VA/I2VA `14.0` / R2VA `16.0` / `720p` `30.0`）、`FPS=25|12.5`、`CLIP_SECONDS=10`、`SEED=42`、`OUTPUT_DIR` / `SAVE_PATH`；如需开启第三方 OpenAI 兼容 PE，设置 `ENHANCE_PROMPT=1` 及 `MAGI2_PE_API_KEY` / `MAGI2_PE_BASE_URL` / `MAGI2_PE_MODEL`。
- **统一 xGen CLI 入口（`example/diffusers/infer.py --model MAGI-2`）** 与 **多卡 HTTP 服务（`server/video/magi2_482b_server.py`）**：

```bash
torchrun --standalone --nproc-per-node=8 example/diffusers/infer.py \
  --model MAGI-2 --pretrained_model_name_or_path "$MODEL_PATH" \
  --task_type t2va --sp 8 --magi2_block_prefetch \
  --magi2_resolution 540p --magi2_fps 25 --magi2_seconds 10 \
  --prompt_file example/diffusers/assets/magi2_482b/sample_enhanced_t2v.json \
  --save_path outputs/magi2_482b/t2va_10s.mp4
```

更多权重目录布局、第三方 PE 接入、显存预算与跨框架（vLLM-Omni / SGLang）精度性能对照见 [MAGI-2 (482B) 完整指南](docs/MAGI2-482B.md) 与 [跨框架精度与性能对比](docs/MAGI2-482B-BENCHMARK-AND-PRECISION.md)。

<a id="h3-950dt"></a>
## V0.7.4 · MiniMax-H3 Ascend 950 DT 八卡支持与实测

在 **8 × Ascend 950 DT（96 GiB/卡，CANN 9.3.0.P253，PyTorch 2.13）** 上，V0.7.4 正式新增 Ascend 950 DT 原生支持，提供**独立 xGen** 与 **vLLM-Omni + xGen 插件（零修改 Omni 源码）** 双形态三档预设，并随仓库沉淀[`tools/h3_qc/` 精度质检工具包](tools/h3_qc/README.md)与 [`benchmarks/h3_950dt_inputs/` 标准扩写测试用例集](benchmarks/h3_950dt_inputs/manifest_v2.json)（36 条扩写提示词 + 15 张无损原图，34.2 MB）。

### 三档默认配置说明

| 预设档位 | 独立 xGen 入口 | Omni + xGen 档位 | 核心计算路径与精度策略 |
|---|---|---|---|
| **`S0_base`** | `xgen_950.sh S0_base` | `omni_950_xgen.sh S0_base` (`950_s0_base`) | 纯 BF16 DiT + BF16 Attention（独立版用 `--h3_final_adaln bf16` 作为精度真值基准；Omni 插件保留 Omni BF16 DiT 计算精度，同时启用 950 DT 无损 Triton 融合、M1 位一致 BF16 FA、50 层常驻与配对批处理 VAE） |
| **`Step1_adaln_int8`**（推荐） | `xgen_950.sh Step1_adaln_int8` | `omni_950_xgen.sh Step1_adaln_int8` (`950_step1`) | 稠密 W8A8 INT8 GEMM + Ascend C HiF8 M4.3 融合 FA + 950 DT Triton 融合（Mod V2 / CrossBlk / QK-RoPE / `npu_swiglu` / SharedQKV）+ 21 点 AdaLN 缓存 + **`--h3_final_adaln int8`**（修复非 BF16 下色彩饱和度与暗部对比度下滑；Omni INT8 原生对末层 AdaLN 做 W8A8） |
| **`Step5a3_adaln_int8`**（极致速度） | `xgen_950.sh Step5a3_adaln_int8` | `omni_950_xgen.sh Step5a3_adaln_int8` (`950_step5a3`) | `Step1` + INT8 `FRACTAL_NZ` 预打包 + Ascend C HiF8 M4.3 块稀疏注意力（`sp=0.70`，首 2 步 `0..1` 与末 4 步 `16..19` 保持稠密 M4.3，`mask_reuse=2`，紧凑 text/audio 保护段避免多参考图/参考视频 Top-K 饥饿）+ **`--h3_final_adaln int8`** |

### xGen 950 DT 优化特性 vs 原生 vLLM-Omni 对照

| 优化维度 | 原生 vLLM-Omni（0.35rc2，零源码改动） | vLLM-Omni + xGen 插件（V0.7.4） | 独立 xGen（V0.7.4） |
|---|---|---|---|
| **DiT Attention** | BF16 `FLASH_ATTN`（CANN 原生） | `S0_base`: Ascend C M1 位一致 BF16 FA；`Step1`: Ascend C HiF8 M4.3 融合 FA；`Step5a3`: HiF8 M4.3 块稀疏 NZ-512（70% 稀疏步 2..15 + 稠密首尾步 + 紧凑 text/audio 保护段防多图 Top-K 饥饿） | 同插件三档 Ascend C 算子，外加 PHAA7 与设备侧同步优化 |
| **DiT 逐元素融合与精度** | 分离算子（Residual / RMSNorm / AdaLN / Quant / RoPE） | 950 DT UB 常驻 64-AIV Triton 融合（Mod V2 + 跨块 Cross-Block 残差融合 + 融合动态 INT8 量化 + 融合 QK-RMSNorm/RoPE + `npu_swiglu`）+ 直接常驻 INT8 `FRACTAL_NZ` 预打包；**Audio VAE 全硬件严格 FP32** | 同插件，另加共享 QKV 与条件重叠；**Audio VAE 全硬件严格 FP32** |
| **SP8 通信与常驻内存** | USP8（BF16 需 DLO allgather；INT8 无 DLO） | PHAA SP8 通信计算重叠（默认 7 chunk + 按需缓冲 + 2-block 步调围栏）+ 50 层全常驻（关闭 DLO，请求入口提前卸载 26 GiB 宽 `adaln_proj` 至 CPU 内存）+ 默认对齐 `reference_resize_mode="max"` | SP8 + PHAA7 + 文本 TP8 + 全组件 96 GiB 常驻 |
| **AdaLN 缓存与末层精度** | 运行时 256 MiB 缓存；INT8 原生量化末层 AdaLN | 插件自动将 AdaLN 缓存扩至 2 GiB（消除 3 时间步 `i2va`/`ref2va` LRU 抖动）并精确预计算；保留 Omni 原生 W8A8 末层 AdaLN | 21 点离线 AdaLN 表 + 非 BF16 默认开启 `--h3_final_adaln int8`（对齐色彩影调） |
| **视频 / 音频 VAE** | 8 卡 tile 并行（逐 tile 调度） | 成对时间分块 + 4-tile 批处理 + FP16/BF16 `vae_swiglu`（950 DT 保持 ViT 解码器原生 ND 布局；Audio VAE 严格 FP32；保持 Omni MP4 封装） | 同批处理 tile + ND 解码 + FP32 Audio VAE + 流式 MP4（`ultrafast CRF 18`） |

### 8 × Ascend 950 DT 八路全量性能对照（单位：秒）

**测试协议**：单机 8 × Ascend 950 DT（96 GiB/卡），1344 × 768，24 fps（5 / 10 / 15 秒对应 124 / 243 / 362 帧），Euler 20 步，视频/音频 shift 12 / 3，seed 42，每项**预热 1 step + 正式测 1 次 20 step**，均排除服务冷启动和预热。独立版计生成与保存端到端耗时，五路 vLLM-Omni 计本地 HTTP `POST /v1/videos/sync` 发起至完整 MP4 落盘。[完整原始数据与质检 JSON](docs/benchmarks/h3-v074-950dt-perf-and-qc.json)

> **为何「雨夜撑伞（`rain`）」显著快于「推单车（`bicycle`）」？**
> 在 `--h3_reference_image_resize_mode max` 规则下，两场景的 **`t2va` 与 `i2va` 耗时几乎一致**（无参考图，或首帧按 768p 画布缩放）；但在 `Ref2VA` 中，`rain` 的 5 张参考图均为 **`1344×768`（1.03 MP）**，而 `bicycle` 的 5 张参考图均为 **`2560×1440`（3.69 MP，单图像素量是 `rain` 的 3.57×）**，导致参考条件视觉 token 暴涨——`r2va_1img` 约慢 `+22%`，`r2va_5img` 约慢 **`1.9×–2.0×`**。以下分别提供两套 12 项基准供按实际参考图分辨率选型。

#### 雨夜撑伞（`rain` · 768p 参考图 `1344×768`）

| 任务 · 时长 | 独立 `S0_base` | 独立 `Step1` | 独立 `Step5a3` | Omni+xGen `S0_base` | Omni+xGen `Step1` | Omni+xGen `Step5a3` | 原生 Omni BF16 | 原生 Omni INT8 | 独立 `Step5a3` vs 原生 INT8 | 插件 `Step5a3` vs 原生 INT8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T2VA · 5 s | 29.12 | 16.72 | **13.01** | 29.63 | 19.98 | **17.47** | 30.74 | 23.96 | 1.84× | 1.37× |
| T2VA · 10 s | 81.58 | 45.60 | **31.87** | 81.22 | 50.83 | **35.98** | 85.49 | 73.08 | 2.29× | 2.03× |
| T2VA · 15 s | 161.08 | 90.55 | **58.23** | 161.33 | 95.96 | **64.18** | 170.07 | 151.45 | 2.60× | 2.36× |
| I2VA · 5 s | 31.60 | 17.93 | **13.75** | 32.35 | 21.57 | **17.52** | 34.47 | 26.12 | 1.90× | 1.49× |
| I2VA · 10 s | 85.39 | 49.13 | **33.40** | 85.34 | 52.45 | **37.57** | 90.45 | 77.11 | 2.31× | 2.05× |
| I2VA · 15 s | 167.21 | 91.88 | **59.55** | 166.52 | 99.31 | **67.18** | 176.91 | 156.76 | 2.63× | 2.33× |
| Ref2VA 单图 · 5 s | 32.66 | 17.67 | **13.69** | 32.26 | 21.95 | **18.41** | 32.76 | 26.23 | 1.92× | 1.42× |
| Ref2VA 单图 · 10 s | 85.78 | 47.62 | **33.14** | 87.56 | 52.82 | **37.52** | 86.98 | 77.21 | 2.33× | 2.06× |
| Ref2VA 单图 · 15 s | 167.62 | 91.13 | **59.03** | 170.53 | 100.19 | **66.84** | 170.63 | 156.25 | 2.65× | 2.34× |
| Ref2VA 5 图 · 5 s | 41.81 | 23.26 | **17.82** | 42.34 | 26.88 | **22.12** | 43.02 | 36.11 | 2.03× | 1.63× |
| Ref2VA 5 图 · 10 s | 102.78 | 56.52 | **39.24** | 104.79 | 63.39 | **46.27** | 104.54 | 93.67 | 2.39× | 2.02× |
| Ref2VA 5 图 · 15 s | 189.87 | 104.00 | **67.82** | 194.27 | 114.15 | **77.78** | 192.97 | 178.97 | 2.64× | 2.30× |
| **12 组合计** | **1176.50** | **652.01** | **440.53** | **1188.14** | **719.47** | **508.85** | **1219.05** | **1076.90** | **2.44×** | **2.12×** |

- **`rain` 12 组汇总**：独立 `Step1` / `Step5a3` 相对独立 `S0_base` 提速 **1.80×**（-44.6%）/ **2.67×**（-62.6%），相对原生 Omni INT8 提速 **1.65×** / **2.44×**；Omni+xGen `S0_base` 保持 BF16 精度且快于原生 Omni BF16（**1.03×**，-2.5%）；Omni+xGen `Step1` / `Step5a3` 相对原生 Omni INT8 提速 **1.50×**（-33.2%）/ **2.12×**（-52.7%），72/72 请求零原生回退。

#### 推单车（`bicycle` · 2K 参考图 `2560×1440`）

| 任务 · 时长 | 独立 `S0_base` | 独立 `Step1` | 独立 `Step5a3` | Omni+xGen `S0_base` | Omni+xGen `Step1` | Omni+xGen `Step5a3` | 原生 Omni BF16 | 原生 Omni INT8 | 独立 `Step5a3` vs 原生 INT8 | 插件 `Step5a3` vs 原生 INT8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T2VA · 5 s | 28.80 | 16.18 | **12.78** | 27.84 | 18.19 | **14.50** | 30.29 | 23.35 | 1.83× | 1.61× |
| T2VA · 10 s | 80.72 | 45.23 | **30.95** | 80.47 | 50.45 | **35.92** | 84.69 | 72.42 | 2.34× | 2.02× |
| T2VA · 15 s | 159.66 | 87.49 | **56.10** | 159.17 | 94.59 | **63.59** | 168.12 | 149.25 | 2.66× | 2.35× |
| I2VA · 5 s | 31.21 | 17.52 | **13.60** | 30.62 | 19.72 | **16.10** | 33.73 | 25.77 | 1.89× | 1.60× |
| I2VA · 10 s | 84.52 | 47.33 | **32.32** | 84.80 | 52.26 | **37.59** | 89.58 | 76.38 | 2.36× | 2.03× |
| I2VA · 15 s | 165.33 | 90.77 | **58.37** | 164.74 | 97.81 | **66.27** | 175.13 | 154.70 | 2.65× | 2.33× |
| Ref2VA 单图 · 5 s | 38.39 | 21.65 | **16.78** | 38.06 | 24.25 | **19.67** | 38.83 | 31.70 | 1.89× | 1.61× |
| Ref2VA 单图 · 10 s | 95.27 | 52.44 | **36.08** | 97.11 | 58.63 | **42.32** | 96.72 | 86.18 | 2.39× | 2.04× |
| Ref2VA 单图 · 15 s | 179.97 | 97.95 | **63.84** | 183.79 | 107.82 | **73.09** | 182.80 | 168.83 | 2.64× | 2.31× |
| Ref2VA 5 图 · 5 s | 82.72 | 46.08 | **35.07** | 87.18 | 55.50 | **49.45** | 86.84 | 77.09 | 2.20× | 1.56× |
| Ref2VA 5 图 · 10 s | 161.71 | 88.48 | **62.31** | 168.69 | 100.22 | **80.51** | 167.97 | 154.19 | 2.47× | 1.92× |
| Ref2VA 5 图 · 15 s | 267.55 | 146.70 | **99.25** | 278.42 | 161.16 | **117.48** | 275.00 | 258.17 | 2.60× | 2.20× |
| **12 组合计** | **1375.86** | **757.81** | **517.45** | **1400.88** | **840.59** | **616.50** | **1429.68** | **1278.04** | **2.47×** | **2.07×** |

- **`bicycle` 12 组汇总**：独立 `Step1` / `Step5a3` 相对独立 `S0_base` 提速 **1.82×**（-44.9%）/ **2.66×**（-62.4%），相对原生 Omni INT8 提速 **1.69×** / **2.47×**；Omni+xGen `S0_base` 相对原生 Omni BF16 提速 **1.02×**（-2.0%）；Omni+xGen `Step1` / `Step5a3` 相对原生 Omni INT8 提速 **1.52×**（-34.2%）/ **2.07×**（-51.8%）。
- **原生 Omni 选型说明**：原生 Omni 严格未修改源码，仅通过配置最大化 8 卡并行——BF16 选用实测更快的 `USP8 + DLO allgather`（`rain__r2va_1img__5s` 实测 `32.89 s` vs `TP8` `35.04 s`），8-bit 选用实测最快的 `INT8 USP8` 无 DLO 常驻（`26.22 s` vs `MXFP8` `26.52 s`）。

### 950 DT 三档量化精度与色彩影调评测（`tools/h3_qc/h3_quant_audit.py` 实测）

全部指标以同机同输入独立 `S0_base`（BF16）为参考计算。开启 `--h3_final_adaln int8` 后，所有非 BF16 档位色彩与对比度均稳定恢复至 `1.01×–1.08×`，消除发灰发淡现象。

- **表头方向符号说明**：`↑` 表示**越高越好**；`≈1` 表示**越接近 `1.000×` 越好**（与基线持平）；`→0` 表示**越接近 `0.000` 越好**（零偏移）。
- **逐列含义与验收参考**（完整分级红线见 [`tools/h3_qc/README.md`](tools/h3_qc/README.md)）：
  - **`vLat PSNR (dB) ↑` / `aLat PSNR (dB) ↑`**：视频 / 音频潜空间 float64 峰值信噪比，越高越保真（视频 `≥25 dB` 优、`23–25 dB` 良；音频 `≥26 dB` 优、`24–26 dB` 良）。
  - **`SSIM ↑`**：像素亮度结构相似度（`0–1`），越接近 `1.000` 越一致（动态多镜头下 `0.45–0.65` 常为动作相位微偏；`<0.42` 为严重扭曲/翻转断层，详见 `tools/h3_qc/README.md` v2.2 标尺）。
  - **`Sharp ≈1`**：边缘梯度锐度比（候选 / 基线，**双边区间**），越接近 `1.000×` 越好（`<0.88×` 明显偏糊，`>1.35×` 提示过锐振铃/背景扭曲）。
  - **`CIELAB C* ≈1` / `HSV Sat ≈1` / `L_std ≈1`**：色度比 / 饱和度比 / 亮度对比度比，越接近 `1.000×` 越好（`<0.93×` 画面发灰发淡、`L_std >1.15×` 对比过冲；`0.96×–1.12×` 观感正常）。
  - **`Δp02 / Δp98 →0`**：暗部 2% 黑位与高光 98% 分位亮度偏移（候选 − 基线），越接近 `0.000` 越好（`Δp02 > +0.012` 为暗部起雾抬升，`Δp98 < -0.050` 为高光压低变闷）。
  - **`specCos ↑`**：音频中频梅尔频谱对角相关系数（`0–1`），越高声音越一致（对微小发声时序偏移敏感，仅作辅助诊断）。

#### 独立 xGen（24 组按场景 × 任务族均值）

| 场景 · 任务族 | 配置 | `vLat PSNR` (dB) ↑ | `aLat PSNR` (dB) ↑ | `SSIM` ↑ | `Sharp` ≈1 | `CIELAB C*` ≈1 | `HSV Sat` ≈1 | `L_std` ≈1 | `Δp02 / Δp98` →0 | `specCos` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 雨夜 `rain` · 12 组均值 | `S0_base` (BF16 基线) | ∞ (ref) | ∞ (ref) | 1.000 | 1.000× | 1.000× | 1.000× | 1.000× | 0.000 / 0.000 | 1.000 |
| 雨夜 `rain` · T2VA (5/10/15s) | `Step1_adaln_int8` | 23.30 | 27.86 | 0.561 | 1.169× | 1.049× | 1.018× | 1.049× | -0.003 / +0.018 | 0.845 |
| 雨夜 `rain` · T2VA (5/10/15s) | `Step5a3_adaln_int8` | 22.65 | 25.28 | 0.528 | 1.131× | 1.060× | 1.010× | 1.031× | +0.002 / +0.006 | 0.739 |
| 雨夜 `rain` · I2VA (5/10/15s) | `Step1_adaln_int8` | 26.48 | 28.79 | 0.634 | 1.194× | 1.051× | 1.029× | 1.063× | -0.007 / +0.041 | 0.784 |
| 雨夜 `rain` · I2VA (5/10/15s) | `Step5a3_adaln_int8` | 26.38 | 31.12 | 0.639 | 1.189× | 1.052× | 1.020× | 1.031× | -0.001 / +0.030 | 0.923 |
| 雨夜 `rain` · Ref2VA 单图 (5/10/15s) | `Step1_adaln_int8` | 29.24 | 29.85 | 0.730 | 1.231× | 1.065× | 1.039× | 1.106× | -0.012 / +0.053 | 0.923 |
| 雨夜 `rain` · Ref2VA 单图 (5/10/15s) | `Step5a3_adaln_int8` | 26.13 | 26.28 | 0.651 | 1.212× | 1.062× | 1.042× | 1.115× | -0.013 / +0.056 | 0.782 |
| 雨夜 `rain` · Ref2VA 5 图 (5/10/15s) | `Step1_adaln_int8` | 28.25 | 31.21 | 0.713 | 1.230× | 1.052× | 1.026× | 1.109× | -0.014 / +0.056 | 0.927 |
| 雨夜 `rain` · Ref2VA 5 图 (5/10/15s) | `Step5a3_adaln_int8` | 27.98 | 25.70 | 0.691 | 1.202× | 1.052× | 1.025× | 1.103× | -0.013 / +0.054 | 0.818 |
| 雨夜 `rain` · **12 组总均值** | `Step1_adaln_int8` | **26.82** | **29.43** | **0.660** | 1.206× | **1.054×** | **1.028×** | **1.082×** | -0.009 / +0.042 | 0.870 |
| 雨夜 `rain` · **12 组总均值** | `Step5a3_adaln_int8` | **25.79** | **27.09** | **0.627** | 1.183× | **1.056×** | **1.024×** | **1.070×** | -0.006 / +0.037 | 0.815 |
| 推单车 `bicycle` · 12 组均值 | `S0_base` (BF16 基线) | ∞ (ref) | ∞ (ref) | 1.000 | 1.000× | 1.000× | 1.000× | 1.000× | 0.000 / 0.000 | 1.000 |
| 推单车 `bicycle` · T2VA (5/10/15s) | `Step1_adaln_int8` | 22.92 | 27.88 | 0.553 | 1.186× | 1.059× | 1.035× | 1.012× | -0.009 / +0.009 | 0.796 |
| 推单车 `bicycle` · T2VA (5/10/15s) | `Step5a3_adaln_int8` | 22.37 | 26.30 | 0.529 | 1.144× | 1.057× | 0.987× | 1.004× | +0.005 / +0.015 | 0.814 |
| 推单车 `bicycle` · I2VA (5/10/15s) | `Step1_adaln_int8` | 25.22 | 31.33 | 0.595 | 1.198× | 1.058× | 1.047× | 1.041× | -0.009 / +0.018 | 0.886 |
| 推单车 `bicycle` · I2VA (5/10/15s) | `Step5a3_adaln_int8` | 24.70 | 23.86 | 0.577 | 1.163× | 1.011× | 0.991× | 1.031× | +0.000 / +0.023 | 0.636 |
| 推单车 `bicycle` · Ref2VA 单图 (5/10/15s) | `Step1_adaln_int8` | 23.83 | 25.78 | 0.525 | 1.224× | 1.065× | 1.069× | 1.071× | -0.012 / +0.040 | 0.803 |
| 推单车 `bicycle` · Ref2VA 单图 (5/10/15s) | `Step5a3_adaln_int8` | 23.66 | 23.83 | 0.526 | 1.210× | 1.032× | 1.035× | 1.080× | -0.009 / +0.045 | 0.694 |
| 推单车 `bicycle` · Ref2VA 5 图 (5/10/15s) | `Step1_adaln_int8` | 24.65 | 25.10 | 0.558 | 1.232× | 1.086× | 1.082× | 1.076× | -0.012 / +0.043 | 0.776 |
| 推单车 `bicycle` · Ref2VA 5 图 (5/10/15s) | `Step5a3_adaln_int8` | 23.66 | 21.42 | 0.479 | 1.282× | 1.095× | 1.112× | 1.098× | -0.019 / +0.052 | 0.538 |
| 推单车 `bicycle` · **12 组总均值** | `Step1_adaln_int8` | **24.16** | **27.52** | **0.558** | 1.210× | **1.067×** | **1.058×** | **1.050×** | -0.011 / +0.027 | 0.815 |
| 推单车 `bicycle` · **12 组总均值** | `Step5a3_adaln_int8` | **23.60** | **23.85** | **0.528** | 1.200× | **1.049×** | **1.031×** | **1.053×** | -0.006 / +0.034 | 0.670 |

#### vLLM-Omni + xGen 插件精度对齐验证（相对独立 `S0_base`，72 组全量实测）

| 场景 | Omni + xGen 配置 | `SSIM` ↑ | `Sharp` ≈1 | `CIELAB C*` ≈1 | `HSV Sat` ≈1 | `L_std` ≈1 | `Δp02 / Δp98` →0 | `specCos` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 雨夜 `rain` (12 组) | `S0_base` (`950_s0_base`, BF16) | 0.772 | 1.036× | **0.996×** | **0.998×** | **0.999×** | -0.000 / -0.004 | 0.946 |
| 雨夜 `rain` (12 组) | `Step1_adaln_int8` (`950_step1`) | 0.651 | 1.189× | **1.061×** | **1.035×** | **1.076×** | -0.009 / +0.034 | 0.786 |
| 雨夜 `rain` (12 组) | `Step5a3_adaln_int8` (`950_step5a3`) | 0.627 | 1.163× | **1.060×** | **1.027×** | **1.065×** | -0.005 / +0.027 | 0.750 |
| 推单车 `bicycle` (12 组) | `S0_base` (`950_s0_base`, BF16) | 0.696 | 1.048× | **1.001×** | **0.998×** | **0.998×** | -0.000 / -0.001 | 0.850 |
| 推单车 `bicycle` (12 组) | `Step1_adaln_int8` (`950_step1`) | 0.572 | 1.232× | **1.081×** | **1.062×** | **1.046×** | -0.011 / +0.028 | 0.803 |
| 推单车 `bicycle` (12 组) | `Step5a3_adaln_int8` (`950_step5a3`) | 0.506 | 1.188× | **1.057×** | **1.023×** | **1.031×** | -0.002 / +0.027 | 0.679 |

> **说明（为何 BF16 插件 `950_s0_base` 对独立 `S0_base` 的 SSIM 均值在 `0.772 / 0.696`？）**：两边 `seed=42`、视频/音频/条件抽噪配方（`--h3_noise_mode omni`）、分辨率与帧数（124/243/362）均完全对齐，强约束样本如 `rain__r2va_5img__5s` 的 SSIM 达 `0.946`（相对原生 Omni BF16 达 **`0.969` / `36.44 dB`**）。均分拉低源于**跨框架（vLLM-Omni vs Diffusers）BF16 浮点累加顺序差异在 50 层 × 20 步扩散轨迹中的蝴蝶效应**（实测 10 组代表样例中，**未启插件的原生 Omni BF16** 对独立 `S0_base` 的 SSIM 均值本身即为 `0.751`，与 `950_s0_base` 的 `0.749` 基本重合；长时弱约束镜头后段构图分支或 2–5 帧切镜偏移会显著拉低逐像素 SSIM，而色彩影调 `CIELAB C* / HSV Sat / L_std` 仍严格保持 `0.996×–1.001×`）。

- **快速启动**：编译算子 `bash tools/build_h3_950dt_ops.sh --soc Ascend950DT_9582 --out ./build/h3-950dt-ops`；独立版运行 `bash tools/h3_sp8/xgen_950.sh [S0_base|Step1_adaln_int8|Step5a3_adaln_int8] rain__r2va_1img__5s`；Omni 插件运行 `bash tools/h3_sp8/omni_950_xgen.sh [S0_base|Step1_adaln_int8|Step5a3_adaln_int8] [fl2va|ref2va]`。完整步骤、Wheel 构建与排障见 [950 DT V0.7.4 交接指南](docs/H3-NPU-950DT-V074-HANDOFF.md)。

<a id="h3-results"></a>
## V0.7.3 · MiniMax-H3 八卡性能（Ascend 910B3）

在 **8 × Ascend 910B3，64 GiB/卡** 上，原有 vLLM-Omni 用户可以保留 HTTP 接口和模型加载方式，通过插件使用 xGen。本地离线生成可以直接用独立 xGen。

### 2026-12-14 · 雨夜撑伞同行四路实测

在同一台 8 × 910B3 上，12 组请求中，**独立 xGen 总耗时比原生 vLLM-Omni INT8 降低 42.04%，vLLM-Omni + xGen 降低 38.47%**。插件相对独立版多用 6.17%，包含 HTTP 接口开销。

以下是 `548655e` 版本的 48 条正式生成结果，单位为秒。独立版当时仅 Ref2VA 启用了 Omni 抽噪与 INT8 末层，T2VA 和 I2VA 的新默认值见下方复测。[逐项耗时和 MP4 哈希](docs/benchmarks/h3-v073-rain-sp8.json)

| 任务 · 标称时长 | 独立 xGen | vLLM-Omni + xGen | 原生 vLLM-Omni INT8 | 原生 vLLM-Omni BF16 | 独立版加速 | 插件加速 | 插件比独立版多用 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2VA · 5 s | 30.353 | 33.884 | 58.244 | 239.111 | 1.92× | 1.72× | 11.63% |
| T2VA · 10 s | 86.647 | 92.058 | 146.040 | 323.381 | 1.69× | 1.59× | 6.24% |
| T2VA · 15 s | 163.879 | 170.762 | 276.593 | 472.157 | 1.69× | 1.62× | 4.20% |
| I2VA · 5 s | 32.332 | 37.106 | 65.256 | 244.879 | 2.02× | 1.76× | 14.77% |
| I2VA · 10 s | 89.007 | 95.964 | 154.747 | 330.650 | 1.74× | 1.61× | 7.82% |
| I2VA · 15 s | 171.079 | 178.597 | 287.649 | 489.199 | 1.68× | 1.61× | 4.39% |
| Ref2VA 单图 · 5 s | 32.126 | 36.753 | 66.704 | 213.867 | 2.08× | 1.81× | 14.40% |
| Ref2VA 单图 · 10 s | 88.646 | 94.931 | 153.083 | 296.913 | 1.73× | 1.61× | 7.09% |
| Ref2VA 单图 · 15 s | 170.760 | 178.339 | 286.549 | 473.356 | 1.68× | 1.61× | 4.44% |
| Ref2VA 5 图 · 5 s | 42.951 | 47.897 | 80.894 | 233.422 | 1.88× | 1.69× | 11.52% |
| Ref2VA 5 图 · 10 s | 105.360 | 112.976 | 181.135 | 321.804 | 1.72× | 1.60× | 7.23% |
| Ref2VA 5 图 · 15 s | 193.915 | 202.276 | 325.769 | 534.452 | 1.68× | 1.61× | 4.31% |
| **12 组合计** | 1207.054 | 1281.542 | 2082.665 | 4173.192 | 1.73× | 1.63× | 6.17% |

- **配置**　1344 × 768，24 fps，Euler 20 步，seed 42。5 / 10 / 15 秒对应 124 / 243 / 362 帧。I2VA 使用 FL2VA 单首帧入口。同组四路的提示词、输入图、顺序和采样参数相同，每路先预热一次、再正式测一次。
- **原生 vLLM-Omni v0.35.0rc1**　两列原生结果均关闭 xGen 插件。性能基准使用 MindIE-SD Laser Attention、INT8 GEMM 和 50 层常驻。画质参考使用 BF16 Attention 和 BF16 GEMM，常驻 28 层，其余 22 层按需加载。
- **xGen**　独立版和插件均使用 VcLaser v6、INT8 GEMM 和 AdaLN 缓存。独立版设置 `phaa_num=7`，插件在 vLLM-Omni v0.35.0rc1 上使用 `performance` 配置，按 `2,3,2` 对注意力头分组。独立版计 8 个进程中生成与保存的最大耗时，三路 vLLM-Omni 均计本地 HTTP 发起至完整 MP4 落盘。均排除启动和预热。
- **读表**　两列加速倍数均为原生 vLLM-Omni INT8 耗时除以对应耗时。合计按未舍入总耗时计算，插件比独立版多用的百分比以独立版为分母。

#### 默认精度对齐后的独立 xGen 复测

`3e37a18` 在同一台八卡机器上使用相同雨夜输入，每组预热一次再计时一次。8 个进程均检查了 Omni 噪声生成路径和 INT8 末层缓存命中。亮度取 124 帧的平均亮度值（0–255），饱和度取 HSV 的 S 均值。插件列沿用上表的 vLLM-Omni + xGen 视频。此轮复测只覆盖以下三组，10 秒、15 秒及五图仍为上表历史结果。

| 5 秒任务 | 独立版耗时（s） | 独立版亮度 | 插件亮度 | 独立版饱和度 | 插件饱和度 |
|---|---:|---:|---:|---:|---:|
| T2VA | 30.466 | 72.67 | 72.92 | 62.73% | 62.81% |
| I2VA | 32.441 | 72.43 | 72.39 | 54.27% | 54.12% |
| Ref2VA 单图 | 32.127 | 72.12 | 72.31 | 58.05% | 58.01% |

### 910B3 推荐配置 · 五图生成 5 秒视频

2026-12-17 在 8 × 910B3 64 GiB 上，从源码构建基础 VC、VcLaser v6 和八个融合库，使用[离线 performance 入口](#h3-standalone)。`omni + int8` 配置的三次正式耗时为 **42.935 / 42.908 / 42.929 秒，中位数 42.929 秒**。单卡最高分配 38.06 GiB。输入为标准雨夜五图，1344×768、124 帧、20 步，计生成与保存，不含预热。三条 MP4 均与[12 月 14 日独立版 r5-5](docs/benchmarks/h3-v073-rain-sp8.json)的文件哈希一致。[运行条件与验收](docs/H3-NPU-BEST-CONFIG.md#verify)

### 历史 peak 成绩 · 五图生成 5 秒视频

下表独立版使用 `legacy + bf16`。当前 910B3 推荐 `omni + int8`，具体启动命令和历史兼容方式见[五图配置](docs/H3-NPU-BEST-CONFIG.md)。两种设置可能生成不同内容。

2026-12-13 从本分支源码重编 8 个独立版融合库，并用下面两套启动脚本在同一台机器上顺序验证。相同五张图、提示词和 seed，20 步，均在预热后计时。[查看原始数值和输出哈希](docs/benchmarks/h3-v073-sp8.json)。

| 路线 | 正式耗时 | 最低值 | 单卡最大分配 | 计时范围 |
|---|---|---:|---:|---|
| [独立 xGen · peak](#h3-standalone) | 43.049 / 42.821 / 42.895 s，中位数 42.895 s | **42.821 s** | 38.06 GiB | 模型就绪后生成与保存 |
| [Omni + xGen · performance](#h3-omni) | 47.516 s，正式 1 次 | **47.516 s** | 29.00 GiB | 本机 HTTP 发起至 MP4 保存 |

本次插件比独立版全常驻中位数多 **4.62 s（10.77%）**，其中包括接口开销。独立版三次 MP4 均与下表 46.43 s 样本哈希一致。插件在不同生成请求间有波动，未判定画质或声音无损。单次最低值只代表当前测试条件。

### 2026-12-13 同机对照

| 输入 → 输出 | 原生 vLLM-Omni | 上轮插件 | 本轮插件 | 独立 xGen | 本轮比原生省时 | 本轮比独立多用 |
|---|---:|---:|---:|---:|---:|---:|
| 五图 → 5 秒 | 80.34 s | 61.46 s | **48.38 s** | 46.43 s | 39.78% | 1.96 s · 4.22% |
| 五图 → 10 秒 | 180.07 s | 127.01 s | **111.89 s** | 109.63 s | 37.86% | 2.26 s · 2.06% |
| 五图 + 2.5 秒视频 → 5 秒 | 94.09 s | 73.95 s | **59.09 s** | 57.42 s | 37.19% | 1.68 s · 2.92% |

Base Ref2VA，SP8，1344 × 768，24 fps，124 / 243 帧，Euler 20 步，seed 42，全程保留参考。每条预热一次、正式一次。原生与上轮插件复用前一轮同机同请求样本。Omni 计本地 HTTP 发起至完整 MP4 保存，独立版计生成及保存。剔除服务外层后，本轮插件与独立版差距为 0.67%～1.61%。不同运行栈与噪声抽样顺序会影响结果，画面和声音需要单独验收。

### 已测最快记录与适用范围

独立 xGen 在[历史 rain 五图 5 秒测试](docs/H3-NPU-V072-HANDOFF.md)中，单次最低 42.982 s，三次正式中位数 43.177 s，DiT 中位数 38.617 s。本次 `peak` 让文本编码器常驻并重叠条件编码。三组对照采用可连续跑混合输入的 `matched` 配方，文本编码器按需加载。**2.06%～4.22%** 是对照配置下的差距。以上数据只覆盖单请求热态，不能直接推算并发吞吐、冷启动或更长视频。

<a id="h3-image-sp1"></a>
## V0.7.3 · H3-Image 单卡生成与编辑

[六步文生图与参考图编辑](docs/H3-IMAGE.md) · [单卡安装与运行](docs/H3-IMAGE-SP1-NPU.md) · [45 点性能与 34 点精度](docs/H3-IMAGE-SP1-BENCHMARK.md) · [完整 CSV](docs/benchmarks/h3-image-v073-sp1.csv) · [逐轮记录](docs/benchmarks/h3-image-v073-sp1.json)

2026-12-15 在 **单张 Ascend 910B3 64 GiB** 上，H3-Image 使用六步 PDD 生成 1K、2K、4K 方图。15 组输入覆盖 0、1、2、4、16 张参考图。45 个配置中，原生 vLLM-Omni 0.35 BF16 完成 39 个，xGen 完成 34 个。共同完成的 34 个配置中，加速中位数为 **2.48×**。31 个 VC v6 配置均快于 Omni，加速 1.77×–15.00×，中位数为 2.57×。 另外 3 个完成的配置回退到 VC FP16，速度比为 0.66×–0.69×。

下表列出四组常用输入。每格按 **Omni BF16 秒 / xGen 秒 · 加速倍数** 排列。两边的计时都从内存输入到 RGB8 图像，排除启动、提示词扩写、HTTP 和落盘。下表各点预热 1 次，正式 3 次取中位数，仅 Q1 的 4K Omni 使用 1 次正式记录。

| 输入 | 1K · 1024×1024 | 2K · 2048×2048 | 4K · 4096×4096 |
|---|---:|---:|---:|
| T1 · 文生图 | 23.351 / **1.557** · 15.00× | 29.333 / **4.497** · 6.52× | 64.419 / **20.729** · 3.11× |
| S1 · 1 张 1024×1024 | 26.261 / **3.965** · 6.62× | 28.643 / **7.091** · 4.04× | 73.887 / **24.261** · 3.05× |
| D1 · 2 张 1024×1024 | 28.235 / **7.090** · 3.98× | 33.273 / **10.822** · 3.07× | 82.787 / **29.665** · 2.79× |
| Q1 · 4 张 1K 混合宽高比 | 35.041 / **19.672** · 1.78× | 49.903 / **23.249** · 2.15× | 118.762 / **46.157** · 2.57× |

- **部署选择**　xGen `fast` 使用常驻 W8A8、56 头 VC v6 与 ViT 解码优化。有效序列超过 32,768 时自动回退，长序列和多参考图需留意显存。原生 Omni BF16 逐层卸载 DiT 和文本编码器，覆盖了更多大输入。图像和视频请使用独立进程。
- **精度**　34 点在相同初始图像张量下，xGen 相对 Omni 平均 PSNR 为 19.61 dB、SSIM-Y 为 0.7845，末步预测余弦为 0.94852。参考图编辑单独重放以对齐初始张量，性能取各自原生运行。
- **迁移收益**　另用三个场景的 [18 点 xGen 迁移前后对照](docs/H3-IMAGE-SP1-BENCHMARK.md#migration) 测得 4K 文生图从 50.947 秒降至 20.733 秒，双参考图从 67.975 秒降至 29.710 秒。

<a id="xgen-architecture"></a>
## xGen 独立推理架构

命令行和 HTTP 服务共用 [x_diffusers](x_diffusers/README.md)。`adaptor` 负责校验参数、装配模型和放置权重，`framework` 执行条件编码、去噪和解码。ComfyUI 通过自己的适配层调用同一套 [x_base](x_base/README.md) 并行通信与计算算子。

[![xGen 独立推理架构。命令行和 HTTP 通过 x_diffusers 执行模型，ComfyUI 通过 x_comfyui 集成，两条路径共享 x_base 并支持 GPU 和 NPU。](docs/assets/xgen-architecture.svg)](docs/assets/xgen-architecture.svg)

<a id="h3-backend"></a>
## xGen 如何接入 vLLM-Omni

以 MiniMax-H3 的 `performance` 模式为例。左侧是服务启动时的插件注册流程，右侧是一次视频请求的执行路径。客户端仍通过 `POST /v1/videos/sync` 收到 MP4。

[![xGen 作为 vLLM-Omni 后端。插件在启动时注册 H3 Pipeline，在 Omni worker 内加速 DiT 和视频 VAE，Omni 负责请求调度、音频解码与 MP4 封装。](docs/assets/xgen-omni-backend.svg)](docs/assets/xgen-omni-backend.svg)

- **接入点**　[插件](x_vllm_omni/x_vllm_omni/plugin.py)在 Omni worker 内注册 `MiniMaxH3Pipeline` 和 `MiniMaxH3ModularPipeline`。Omni 管理加载、提示词、采样器、通信组和响应。无需另起 xGen 服务，也无需修改客户端或 Omni 源文件。
- **性能路径**　[DiT](x_vllm_omni/x_vllm_omni/dit.py)使用 QuantA2A、VcLaser v6 和融合算子。[驻留管理](x_vllm_omni/x_vllm_omni/resident.py)复用 NZ 格式权重，按实际时间步精确预计算 AdaLN，保留 CPU 主权重。[视频 VAE](x_vllm_omni/x_vllm_omni/vae.py)成对处理时间分块并批处理空间 tile。完整执行 20 步。
- **切换和回退**　安装插件后需设 `XGEN_OMNI_ENABLE=1`，启用时默认 `performance`。手动启动时设 `XGEN_OMNI_PROFILE=compatible` 可保留原生 DiT，设 `XGEN_OMNI_ENABLE=0` 可恢复原生注册。修改后重启。下方性能脚本显式固定最快已测档位，其他模式见[插件说明](x_vllm_omni/README.md)。

<a id="h3-standalone"></a>
## 启动独立 xGen

NPU 上的 MiniMax-H3 Base **T2VA、I2VA（FL2VA）和 Ref2VA** 默认使用 `--h3_noise_mode omni`。每个视觉条件、目标视频和目标音频都从请求 seed 独立生成 CPU FP32 噪声。启用调度缓存后，`--h3_final_adaln int8` 默认用 W8A8 计算末层投影，结果以 BF16 保存，50 个 DiT 块仍读原表。

使用旧表时，首次请求从同源权重补算末层。T2VA 和 I2VA 读取 `$H3_MODEL/transformer`，Ref2VA 读取 `$H3_MODEL/transformer_ref`。只部署剥离权重时，请提前[生成包含两种末层的表](docs/H3-MODELS.md#adaln-npu)。

**首次安装和制表**　在已装匹配的 CANN 9.1、PyTorch 2.10、torch_npu、Diffusers 与 FFmpeg 的开发环境中，从新解压的 xGen 根目录执行。按[安装教程](docs/H3-VC-INSTALL.md)准备相邻的 VC 源码归档和完整 Base 权重，按实际位置修改 `H3_MODEL`。示例用已分配且空闲的 0 号卡。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 bash tools/install_h3_npu.sh ../vc-attention.tar
source build/h3-npu/env.sh
export H3_MODEL="$PWD/../weights/base"
ASCEND_RT_VISIBLE_DEVICES=0 bash tools/prepare_h3_cache.sh
python tools/check_h3_npu.py --assets
```

**标准五图 5 秒**　沿用上述终端，确认卡 0–7 已分配且空闲。`H3_INPUTS` 指向仓库外的 `prompt.txt`、`ref01.png` 至 `ref05.png` 所在目录。无需参考视频。

```bash
export H3_INPUTS="$PWD/../inputs"
export H3_NOISE_MODE=omni H3_FINAL_ADALN=int8
export HF_HUB_OFFLINE=1
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh performance
```

[B3 入口](example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh)先校验六个输入哈希，然后调用 `peak image5 3`。同一进程组预热一次、正式测三次，自动核对 VC 命中和成片，打印输出目录、热态最低值和中位数。固定 PHAA7、INT8、VcLaser v6、常驻与条件重叠。自有输入、单次生成、历史样片复核和混合参考各有[对应命令](docs/H3-NPU-BEST-CONFIG.md)。

<a id="h3-omni"></a>
## 启动 vLLM-Omni + xGen

在**独立的 Omni 环境**中使用 v0.35.0rc1、PyTorch 2.13 和 CANN 9.3.0.P253。准备[与当前环境匹配的插件 wheel 及 Omni 原生完整权重](docs/H3-NPU-V073-HANDOFF.md#omni)。先确认 8 卡空闲，只加载可信模型。插件启动脚本会使用 `--trust-remote-code`。

```bash
# 终端 A，使用仅含本次构建结果的 dist 目录
python -m pip install --no-deps ./dist/xgen_vllm_omni-*.whl
export H3_OMNI_MODEL="$PWD/weights/omni" H3_PORT=19462
XGEN_OMNI_ENABLE=1 XGEN_OMNI_PROFILE=performance python x_vllm_omni/tests/check_install.py
mkdir -p outputs
set -o pipefail
bash tools/h3_sp8/omni.sh 2>&1 | tee outputs/omni-server.log
```

```bash
# 终端 B，等待 /health 成功后发送同一组请求
export H3_PORT=19462 H3_INPUTS="$PWD/inputs" H3_RUN="$PWD/outputs/omni-$(date +%s)"
curl -fsS "http://127.0.0.1:$H3_PORT/health"
python tools/h3_sp8/request.py image5
python tools/h3_sp8/verify.py "$H3_RUN" --server-log outputs/omni-server.log
```

[服务](tools/h3_sp8/omni.sh)固定 USP 8、Ring 1、文本 TP8、VAE tile 8、DiT INT8 和 50 层本地驻留。[请求脚本](tools/h3_sp8/request.py)直接调用 `POST /v1/videos/sync`。完整三组对比在新服务上将 `image5` 改为 `all`，只运行一次。新 Agent 可从[环境、构建、输入哈希、日志验收与故障排查](docs/H3-NPU-V073-HANDOFF.md)开始。

## 快速开始

910B3 独立视频请直接使用[上方安装流程](#h3-standalone)。其他平台在已有匹配的 PyTorch、CUDA 或 CANN/torch_npu、FFmpeg 环境中，从仓库根目录执行以下命令。

```bash
python -m pip install -e ./x_base --no-deps
python -m pip install -e ./x_diffusers --no-deps
python -m pip check
python tools/collect_env.py
```

`--no-deps` 不补齐环境。模型、工作流和 AdaLN 表须按 [模型与资产](docs/H3-MODELS.md) 配套准备；图像使用 [独立环境](docs/H3-IMAGE.md#environment)。

## 推荐配置

| 用途 | 入口与配置 |
|---|---|
| **八卡 Ascend 950 DT Base 视频（V0.7.4）** | [950 DT 交接指南](docs/H3-NPU-950DT-V074-HANDOFF.md) · [独立脚本](example/diffusers/scripts/infer_minimax_h3_npu_950.sh) · [Omni 插件脚本](tools/h3_sp8/omni_950_xgen.sh) · [精度质检](tools/h3_qc/README.md) |
| 八卡 CUDA Base 视频 | [Sage-FP8 全并行、tiles、BF16 AdaLN 表](docs/H3-CUDA.md) |
| 八卡 910B3 Ref2VA 性能复现 | [离线安装](docs/H3-VC-INSTALL.md) · [最佳配置与验收](docs/H3-NPU-BEST-CONFIG.md) · [独立 xGen 与 Omni 对照](docs/H3-NPU-V073-HANDOFF.md) |
| 其他 NPU Base 视频 | [VC、Ascend 融合、INT8、组件默认并行、tiles](docs/H3-NPU-DEFAULT.md) |
| 单卡 NPU 图像 | [H3-Image 910B3 SP1 运行指南](docs/H3-IMAGE-SP1-NPU.md) · [速度、精度与长序列边界](docs/H3-IMAGE-SP1-BENCHMARK.md) |
| 四卡 NPU 图像 | [H3-Image 六步、文本 TP4/W8A8 与图像专用优化](docs/H3-IMAGE.md#npu-profile) |

## H3 权重下载

视频：[Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [ModelScope](https://modelscope.cn/models/MiniMax/MiniMax-H3)。图像：[H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)。下载布局、固定资产版本和离线预处理统一见 [模型文档](docs/H3-MODELS.md)。

## 离线生成

以下为通用单次生成示例，均使用八卡、768P、20 步 Ref2VA。910B3 热态性能复现使用上方[独立版入口](#h3-standalone)。CUDA 示例在脚本中设置素材。B3 用 `H3_INPUTS` 指向包含 `prompt.txt` 和 `refNN.png` 的自有目录，沿用上文模型路径和安装环境。

```bash
# RTX 5090
bash example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh
# NPU B3
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh auto
```

两份脚本及配套服务 JSON 是当前 5090/B3 的配置参考，参数对照见[推荐脚本](docs/H3-VIDEO-QUICKSTART.md#hardware-profiles)。`run_h3.sh` 保留为通用工作流启动器，旧单任务脚本保留为兼容示例。T2VA、首尾帧和 2K 的配套资产与命令见[视频指南](docs/H3-VIDEO-QUICKSTART.md)，图像入口见 [Image](docs/H3-IMAGE.md)。

上面的 B3 通用单次脚本使用 PHAA7 与 `h3_dit_residency=auto`，按输入规模选择 DiT 常驻或参考编码阶段暂存 CPU。性能复现脚本固定 `resident`。CUDA 5090 为 PHAA2 / resident。NPU 分档移植自 B1 64GiB 标定，适用范围和验收限制见[自动驻留](docs/H3-CONFIGURATION.md#npu-auto-residency)。

VAE 默认按主模型的 Diffusers 组件索引加载，`tiles` 复用 `pipe.vae` 做分块、并行解码和流式输出；仅替换组件时设置 `h3_vae_model_path`，用法见[统一配置](docs/H3-CONFIGURATION.md#vae)。

## 在线服务

按 [在线指南](docs/H3-ONLINE.md) 选择 Base、Refiner 或 CUDA MaaS，先填写对应启动 JSON。普通 HTTP 使用 `/generate`；MaaS V2 的字段和状态以 [API](server/video/MAAS-API.md) 为准。启动精度、并行和模型配置不能由逐请求字段覆盖。

## 架构与开发

通用算子/并行机制在 `x_base`，模型实现按模型收拢到 framework，加载装配和请求编排在 adaptor，文件和服务协议在用户入口。分层职责、H3 文件组织和检查方式见 [架构文档](docs/ARCHITECTURE.md)。

模块公共接口由 [x_base](x_base/README.md)、[Diffusers 集成](x_diffusers/README.md)、[示例](example/README.md) 和 [工具](tools/README.md) 各自维护。

[统一配置](docs/H3-CONFIGURATION.md) · [版本与迁移](docs/H3-VERSIONS.md) · [Agent 启动指南](.agents/skills/xgen-h3/SKILL.md)
