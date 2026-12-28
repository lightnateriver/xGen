# MAGI-2 Preview · Ascend 950 DT 八卡独立支持指南

本分支（`v0.7.4-magi2`）在 `xGen V0.7.4` 基础上以**完全隔离**的方式新增 **MAGI-2 Preview + Ascend 950 DT** 原生推理支持：

- **零侵入保证**：不修改 `adaptor/load_pipe.py`、`example/diffusers/infer.py`、`server/video/`、`x_vllm_omni/` 及任何现有 H3 / H3-Image / 910B / 910C / CUDA 代码；
- **零 DiT Cache**：全部预设严格执行完整 100 步去噪，提供 BF16 逐 bit 对齐基线与原生 ND MXFP8 8-bit 加速方案；
- **仅支持范围**：`sand-ai/MAGI-2-preview`（T2VA / I2VA，`272p` `448×256` 与 `540p` `896×512`，固定 10s / 125 帧 / 12.5 fps / 44.1 kHz 立体声）+ Ascend 950 DT（不含 1080p refiner）。

---

## 一、环境与容器要求

- 硬件：8 × Ascend 950 DT（96 GiB HBM/卡，可用 `91.75 GiB`；支持双 4-NPU UB 域 `0–3` / `4–7`）
- 软件：CANN `9.3.0.P253` + `PyTorch 2.13.0` + `torch_npu 2.13.0.post1` + `triton-ascend 3.6.0` + `transformers`（含 `Qwen3_5TextModel`）+ `diffusers`（含 `AutoencoderOobleck`）+ `ffmpeg`
- EulerOS 宿主机 + Ubuntu 容器下 8 卡 HCCL 必须挂载并链接 HRN5 RDMA 驱动：
  - 挂载 `/etc/libibverbs.d/hrn5.driver` 与 `/usr/lib64/libhrn5-rdmav34.so`
  - 容器内执行：`ln -sf /usr/lib64/libhrn5-rdmav34.so /usr/lib/aarch64-linux-gnu/libibverbs/libhrn5-rdmav34.so`
  - 启动脚本已自动执行 `unset HCCL_NPU_SOCKET_PORT_RANGE` 与 `export TORCH_NPU_DEVICE_CAPABILITY=8.0`

---

## 二、四档预设与一键启动

入口脚本：[infer_magi2_950dt_8card_cfg2sp4.sh](../example/diffusers/scripts/A5/infer_magi2_950dt_8card_cfg2sp4.sh)（另有 4 卡脚本 [infer_magi2_950dt_4card_sp4.sh](../example/diffusers/scripts/A5/infer_magi2_950dt_4card_sp4.sh)）。

| `PRESET` | 启用优化（均无 DiT Cache） | `540p` E2E / 显存 | `272p` E2E / 显存 | 定位 |
| :--- | :--- | ---: | ---: | :--- |
| **`bf16_exact`**（默认） | `W13` + `step_cache` + `fused_qkv_norm_rope` | `389.7s` / `73.2 GiB` | `104.7s` / `72.8 GiB` | **与原生 `vllm-omni` SHA-256 逐字节一致（`+∞ dB`）**，验收/回归基线 |
| **`bf16_fast`** | `bf16_exact` + 2D 分块 `fused_swiglu7` + `fused_mhc` | `265.7s` / `72.5 GiB` | `69.3s` / `72.5 GiB` | **BF16 极速推荐**（`540p` `SSIM 0.9501`，音频 `41.48 dB`） |
| **`mxfp8_dense`** | `bf16_fast` + 304 个 Dense/Attn/Shared 线性层 MXFP8 | `255.6s` / `69.2 GiB` | `63.9s` / `68.9 GiB` | 仅量化 Dense 线性层（MoE 保持 BF16） |
| **`mxfp8_full`** | `mxfp8_dense` + 36 层路由 MoE MXFP8 + 常驻 Qwen3.5 TP=8 | **`249.4s` / `52.1 GiB`** | **`62.8s` / `44.2 GiB`** | **低显存 / 极致吞吐推荐**（省 `21–29 GiB` 显存） |

```bash
export MODEL_PATH=/path/to/MAGI-2-preview
export PROMPT="A red fox walks through fresh snow while wind moves the pine branches."
export RESOLUTION=540p   # 或 272p
export STEPS=100

# T2VA（默认 bf16_exact；可切换 bf16_fast / mxfp8_dense / mxfp8_full）
PRESET=mxfp8_full SAVE_PATH=./outputs/magi2_540p.mp4 \
  bash example/diffusers/scripts/A5/infer_magi2_950dt_8card_cfg2sp4.sh

# I2VA（传入单张首帧参考图）
PRESET=bf16_fast IMAGE_PATH=./first_frame.png SAVE_PATH=./outputs/magi2_i2va.mp4 \
  bash example/diffusers/scripts/A5/infer_magi2_950dt_8card_cfg2sp4.sh
```

---

## 三、8 × Ascend 950 DT 实测性能与精度对照（vs 原生 `vllm-omni`）

测试条件：雨夜 T2VA，`seed=42`，100 steps，10s / 125 帧 / 44.1 kHz 立体声，**全程无 DiT Cache**。完整 JSON 见 [magi2-v074-950dt-perf-and-qc.json](benchmarks/magi2-v074-950dt-perf-and-qc.json)。

### `540p (896×512 · 100 steps)`

| 方案 | Text Enc | DiT (ms/step) | **E2E (s)** | Peak HBM | 1-step RGB PSNR | 100-step Video PSNR / SSIM | Audio PSNR / Cos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 `vllm-omni` DLO *(10-step 推算)* | 17.46s | 11,852.9 (`1.00×`) | *~1,207* | 40.75 GiB | Ref | *(10-step 与 BF16 `+∞ dB`)* | — |
| `xGen bf16_exact`（常驻） | 14.77s | 3,734.4 (`3.17×`) | **389.71** (`~3.10×`) | 73.21 GiB | **`+∞ dB`** | Ref (`1.0000`) | Ref (`1.000`) |
| `xGen bf16_fast`（常驻） | 15.54s | 2,487.4 (`4.77×`) | **265.74** (`~4.54×`) | 72.54 GiB | `55.02 dB` | **`20.48 dB` (`0.9501`)** | **`41.48 dB` (`0.878`)** |
| `xGen mxfp8_dense`（常驻） | 14.78s | 2,393.7 (`4.95×`) | **255.57** (`~4.72×`) | 69.15 GiB | `47.78 dB` | `16.29 dB` (`0.8735`) | `35.58 dB` (`0.506`) |
| `xGen mxfp8_full`（常驻 + 常驻 TE） | **10.04s** | **2,378.2 (`4.98×`)** | **249.35 (`~4.84×`)** | **52.12 GiB** | **`48.73 dB`** | `16.05 dB` (`0.8657`) | `36.56 dB` (`0.616`) |

### `272p (448×256 · 100 steps)`

| 方案 | DiT (ms/step) | **E2E (s)** | Peak HBM | 1-step RGB PSNR | 100-step Video PSNR / SSIM | Audio PSNR / Cos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 `vllm-omni` 常驻 (`CFG=2×SP=4`) | 960.3 (`1.00×`) | **117.27** (`1.00×`) | 70.02 GiB | Ref | Ref (`1.0000`) | Ref (`1.000`) |
| `xGen bf16_exact` | 936.1 (`1.03×`) | 104.71 (`1.12×`) | 72.81 GiB | **`+∞ dB`** | **`+∞ dB` (`1.0000`)** | **`+∞ dB` (`1.000`)** |
| `xGen bf16_fast` | 583.2 (`1.65×`) | 69.34 (`1.69×`) | 72.45 GiB | `56.70 dB` | `17.04 dB` (`0.8889`) | `37.43 dB` (`0.671`) |
| `xGen mxfp8_dense` | 528.0 (`1.82×`) | 63.86 (`1.84×`) | 68.93 GiB | **`53.89 dB`** | `17.69 dB` (`0.9002`) | `37.25 dB` (`0.658`) |
| `xGen mxfp8_full` | **517.5 (`1.86×`)** | **62.81 (`1.87×`)** | **44.25 GiB** | **`51.74 dB`** | `17.45 dB` (`0.9013`) | **`37.88 dB` (`0.703`)** |

### 关键工程说明与已否决负优化
- **为何 `vllm-omni` `540p` 必须 DLO**：其 `swiglu7_pair` 未分块，在 `540p` 申请 ~30 GiB FP32 临时显存导致 8×96 GiB 950 DT 上所有常驻/HSDP 拓扑均 OOM；`xGen` 64K-row 分块原地 SwiGLU7 后 **`540p` 可全量常驻**。
- **为何 1-step `48–57 dB`，100-step 像素 PSNR 降至 `16–20 dB`**：MAGI-2 为 256-expert Top-6 MoE，36 层 × 100 步离散路由会放大微小的浮点/量化尾数扰动并引起背景细节/切镜点微偏移；人工核验完整 MP4 与 4×2 关键帧无量化伪影或画质退化。
- **已否决负优化**：`fused_router` 实测 `0.18×`（反慢，默认关闭）；Triton 单核融合 `SwiGLU7+FP8 quant`（`7.33 ms`）慢于 `2D Tiled SwiGLU7 (2.50 ms) + CANN npu_dynamic_mx_quant (1.24 ms) = 3.74 ms`，已不采用。

---

## 四、模块隔离清单

- 核心包：`x_diffusers/x_diffusers/framework/magi2/`（仅只读复用 `x_base.sequence_parallelism.mesh.ProcessGroupMesh`）
- 入口脚本：`example/diffusers/infer_magi2.py`、`example/diffusers/scripts/A5/infer_magi2_950dt_{8card_cfg2sp4,4card_sp4}.sh`
- 测试与基准：`tests/magi2/test_magi2_parity.py`、`tools/magi2/bench_magi2_950dt.py`
