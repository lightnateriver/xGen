# V0.7.4 · MiniMax-H3 Ascend 950 DT 八卡复现与交接指南

[仓库首页](../README.md) · [独立 xGen（三档预设）](#standalone-950dt) · [原生 vLLM-Omni](#omni-native-950dt) · [vLLM-Omni + xGen 插件（三档预设）](#omni-xgen-950dt) · [标准扩写测试用例集](#inputs-950dt) · [精度质检工具包（`tools/h3_qc`）](#qc-950dt) · [验收与排查](#verify-950dt)

本指南面向新接手的工程师与 AI Agent，覆盖 **8 × Ascend 950 DT（96 GiB/卡）** 上 MiniMax-H3 Base（T2VA / I2VA-FL2VA / Ref2VA 单图与五图 · 5s / 10s / 15s · 1344×768 · 24 fps · Euler 20 步）的完整构建、启动、性能复测与精度验收流程。

> **架构隔离承诺**：V0.7.4 基于 `origin/V0.7.3` 增量演进，全部 950 DT 算子、Triton 融合与插件逻辑按硬件能力隔离在 `x_base/x_base/operator/npu_950/`、`experimental/h3_attn_a5/` 与 `x_vllm_omni/x_vllm_omni/dit_950.py` 中，**不修改 vLLM-Omni 源码，也不影响 910B3、CUDA 或 H3-Image 既有路径**。

---

## 一、快速路由（先选目标）

| 目标路线 | 预设 / 档位 | 启动入口 | 关键特性 |
|---|---|---|---|
| **独立 xGen**（BF16 基线） | `S0_base` | `bash tools/h3_sp8/xgen_950.sh S0_base <case_id>` | 纯 BF16 DiT + BF16 Attention + `--h3_final_adaln bf16`（精度真值基准） |
| **独立 xGen**（稠密 8-bit 推荐） | `Step1_adaln_int8` | `bash tools/h3_sp8/xgen_950.sh Step1_adaln_int8 <case_id>` | INT8 GEMM + HiF8 M4.3 融合 Ascend C FA + 950DT Triton 融合（Mod V2 / CrossBlk / QK-RoPE / SwiGLU / SharedQKV）+ AdaLN 表 + **`--h3_final_adaln int8`** |
| **独立 xGen**（极致性能） | `Step5a3_adaln_int8` | `bash tools/h3_sp8/xgen_950.sh Step5a3_adaln_int8 <case_id>` | `Step1` + INT8 NZ + HiF8 M4.3 块稀疏注意力（`sp=0.70, skip=2, end=16, prefix_extra=1024, mask_reuse=2`）+ **`--h3_final_adaln int8`** |
| **原生 vLLM-Omni**（无源码改动） | `bf16` / `int8` | `bash tools/h3_sp8/omni_950_native.sh [bf16\|int8] [fl2va\|ref2va]` | 关闭插件（`XGEN_OMNI_ENABLE=0`），通过配置最大化 8 卡并行（BF16 用 `USP8 + DLO`，INT8 用 `USP8` 全常驻） |
| **vLLM-Omni + xGen 插件**（无损加速） | `S0_base` (`950_s0_base`) | `bash tools/h3_sp8/omni_950_xgen.sh S0_base [fl2va\|ref2va]` | **保留 Omni BF16 DiT 计算精度** + xGen 950DT 无损融合（Mod V2 / CrossBlk / QK-RoPE / PHAA SP8 通信计算重叠 / M1 位一致 BF16 FA / 配对批处理 VAE / 50 层全常驻 + 惰性 AdaLN CPU 卸载） |
| **vLLM-Omni + xGen 插件**（稠密 8-bit） | `Step1_adaln_int8` (`950_step1`) | `bash tools/h3_sp8/omni_950_xgen.sh Step1_adaln_int8 [fl2va\|ref2va]` | INT8 GEMM（`FRACTAL_NZ` 预打包）+ PHAA SP8 重叠 + HiF8 M4.3 融合 FA + 950DT Triton 融合 + 2 GiB AdaLN 缓存 + Omni 原生 W8A8 末层 AdaLN |
| **vLLM-Omni + xGen 插件**（极致性能） | `Step5a3_adaln_int8` (`950_step5a3`) | `bash tools/h3_sp8/omni_950_xgen.sh Step5a3_adaln_int8 [fl2va\|ref2va]` | `950_step1` + HiF8 M4.3 块稀疏注意力（`sp=0.70, skip=2, end=16, mask_reuse=2`，紧凑 text/audio 保护段避免多参考图 Top-K 饥饿） |

> **全硬件 Audio VAE FP32 策略**：MiniMax-H3 的 DAC/BigVGAN Audio VAE 在**所有硬件平台（Ascend 910B3、Ascend 950 DT、CUDA）与全部后端（独立 xGen 与 vLLM-Omni）均严格保持 FP32**，不随 DiT 降精度，确保人声/口播音色与相位零损伤。

> **为什么非 BF16 模式必须开启 `--h3_final_adaln int8`？**
> MiniMax-H3 `final_layer` 的 BF16 `scale` 均值为强负值（`mean(1+scale) ≈ 0.15–0.19`），W8A8 主干配合 BF16 末层表会产生约 `5–10%` 的整体色彩饱和度与暗部对比度下滑；开启 `--h3_final_adaln int8` 后，W8A8 末层投影将有效调制幅度提升至原版对齐水平（`CIELAB C*` / `HSV Sat` / `L_std` 恢复至 `~1.03–1.08×`，人眼观感与 `S0_base` 一致且几乎零耗时开销）。vLLM-Omni INT8 路径天然对 `final_layer.adaln_proj.linear` 做 W8A8 量化，无需额外参数即可与独立 xGen 保持一致。

---

## 二、环境前提与关键红线

### 实测软件栈（Linux AArch64 · 8 × Ascend 950 DT 96 GiB）

| 组件 | 实测版本 |
|---|---|
| CANN | `9.3.0.P253` |
| Python | `3.12.13` |
| PyTorch / `torch_npu` | `2.13.0+cpu` / `2.13.0` |
| Triton-Ascend | `3.6.0` |
| Diffusers / Transformers | `0.42.1` / `5.19.0` |
| vLLM / vLLM-Omni | `0.35.0` / `0.35.0rc2`（镜像 `quay.io/ascend/vllm-omni:nightly-a5`） |
| `xgen-vllm-omni` 插件 | `0.7.4` |

### Ascend 950 DT 必须遵守的两条环境红线

1. **严禁设置 `HCCL_NPU_SOCKET_PORT_RANGE=auto`**：在 8 卡 950 DT 宿主机上设置该变量会导致首次请求的 `HcclBroadcast` 报 `EI0006`。请始终执行 `unset HCCL_NPU_SOCKET_PORT_RANGE`。
2. **禁止在 BF16 50 层常驻下叠加 `--enable-distributed-layerwise-offload --dlo-no-use-allgather`**：8 个 worker 各自锁页 50 层完整 BF16 权重会超过宿主机 `aclrtMallocHost` 锁页内存池上限（`EL0004`）。`omni_950_xgen.sh` 默认关闭 DLO（96 GiB 显存足够 50 层全常驻 + 插件惰性将 26 GiB 宽 `adaln_proj` 移至普通 CPU 内存），`omni_950_native.sh` 的 BF16 模式使用默认 allgather DLO（不加 `--dlo-no-use-allgather`）。

---

## 三、一次编译 Ascend 950 DT 融合注意力算子

独立 xGen 与 `vLLM-Omni + xGen` 共用三组 Ascend C（`dav-3510` 1:2 MIX Cube→UB）扩展：
- `h3_fa_bf16_ext`（`m1_bf16`：位一致 BF16 FA，供 `S0_base` 使用）
- `h3_fa_m43_ext`（`m43_fused_hif8`：HiF8 M4.3 融合 FA，供 `Step1` 与 `Step5a3` 稠密步使用）
- `h3_fa_m43_bsa_ext`（`m43_bsa_hif8`：HiF8 M4.3 块稀疏 NZ-512 FA，供 `Step5a3` 稀疏步使用）

在目标 950 DT 容器中从仓库根目录执行一次即可：

```bash
source /usr/local/Ascend/cann/set_env.sh   # 或实际 CANN 路径
bash tools/build_h3_950dt_ops.sh --soc Ascend950DT_9582 --out ./build/h3-950dt-ops
```

脚本会自动编译三个内核、把 `.so` 复制到 `./build/h3-950dt-ops` 并做导入自检。运行时可通过 `export H3_SO_DIR="$PWD/build/h3-950dt-ops"`（或 `XGEN_950_H3_ATTN_SO_DIR`）指向该目录。

---

<a id="standalone-950dt"></a>
## 四、启动独立 xGen（三档预设）

### 1. 安装包与准备 21 点 AdaLN 缓存

```bash
python -m pip install --no-deps -e ./x_base -e ./x_diffusers
export H3_MODEL=/path/to/MiniMax-H3           # 含 transformer/、transformer_ref/、vae/、audio_vae/ 等
export H3_ADALN_DIR="$PWD/model-cache"
mkdir -p "$H3_ADALN_DIR"

# T2VA / I2VA 21 点表（含 W8A8 末层投影）
ASCEND_RT_VISIBLE_DEVICES=0 python tools/adaln_cache/prepare_h3_base_cache.py \
  --source "$H3_MODEL/transformer" --model-variant FL2VA --steps 20 \
  --output "$H3_ADALN_DIR/t2va-21step.safetensors"

# Ref2VA 21 点表（含 W8A8 末层投影）
ASCEND_RT_VISIBLE_DEVICES=0 python tools/adaln_cache/prepare_h3_base_cache.py \
  --source "$H3_MODEL/transformer_ref" --model-variant Ref2VA --steps 20 \
  --output "$H3_ADALN_DIR/ref2va-21step.safetensors"
```

### 2. 一键运行三档预设（支持内置标准用例或自定义输入）

使用仓库内置扩写用例集（`benchmarks/h3_950dt_inputs/manifest_v2.json`）复现 1-step 预热 + 1×20-step 正式测速：

```bash
export H3_MODEL=/path/to/MiniMax-H3
export H3_ADALN_DIR="$PWD/model-cache"
export H3_SO_DIR="$PWD/build/h3-950dt-ops"

# 1) BF16 基线（S0_base）
bash tools/h3_sp8/xgen_950.sh S0_base rain__r2va_1img__5s

# 2) 稠密 8-bit 推荐（Step1_adaln_int8，自动开启 --adaln_cache_file 与 --h3_final_adaln int8）
bash tools/h3_sp8/xgen_950.sh Step1_adaln_int8 rain__r2va_1img__5s

# 3) 块稀疏极致性能（Step5a3_adaln_int8，自动开启 --adaln_cache_file 与 --h3_final_adaln int8）
bash tools/h3_sp8/xgen_950.sh Step5a3_adaln_int8 rain__r2va_1img__5s
```

自定义提示词和参考图可直接调用通用脚本 `example/diffusers/scripts/infer_minimax_h3_npu_950.sh`：

```bash
H3_TASK=ref2va H3_FRAMES=124 H3_PROMPT="..." \
  bash example/diffusers/scripts/infer_minimax_h3_npu_950.sh Step1_adaln_int8 \
  --reference_paths /path/to/ref01.png --save_path outputs/demo.mp4
```

> **1-step 预热与 AdaLN 缓存说明**：基准测试协议为 **预热 1 step + 正式测 1 次 20 step**。由于 MiniMax-H3 20 步调度第 0 步时间步为 `t=0.0`，与 1 步预热的 `t=0.0` 完全一致，在显式设置 `H3_ADALN_ALLOW_WARMUP_1STEP=1`（`infer_minimax_h3_npu_950.sh` 在 `H3_WARMUP_STEPS=1` 时自动设置）后，允许 `--warmup_steps 1` 直接命中 21 点缓存；未设置该环境变量时严格保留原有步数校验行为。

---

<a id="omni-native-950dt"></a>
## 五、启动原生 vLLM-Omni（零源码修改）

在 `quay.io/ascend/vllm-omni:nightly-a5`（或匹配的 950 DT Omni 环境）中直接执行，**严禁修改 Omni 源码**：

```bash
export H3_OMNI_MODEL=/path/to/MiniMax-H3   # 含 FL2VA/ 与 Ref2VA/
export H3_PORT=19501

# 1) 原生 Omni BF16（USP8 + DLO allgather，实测快于 TP8 且全量 15s 五图不 OOM）
bash tools/h3_sp8/omni_950_native.sh bf16 fl2va    # 服务 t2va 与 i2va
bash tools/h3_sp8/omni_950_native.sh bf16 ref2va   # 服务 r2va_1img 与 r2va_5img

# 2) 原生 Omni 8-bit（INT8 USP8 无 DLO 全常驻）
bash tools/h3_sp8/omni_950_native.sh int8 fl2va
bash tools/h3_sp8/omni_950_native.sh int8 ref2va
```

---

<a id="omni-xgen-950dt"></a>
## 六、构建与启动 vLLM-Omni + xGen 插件（三档预设）

### 1. 打包并安装插件 wheel（内嵌 950 DT `.so` 与 Triton 源码）

在目标 Omni 容器中从仓库根目录执行：

```bash
XGEN_OMNI_950_BUILD_BUNDLE="$PWD/build/h3-950dt-ops" \
  python3 -m pip wheel --no-deps --no-build-isolation -w dist ./x_vllm_omni
python3 -m pip install --no-deps --force-reinstall ./dist/xgen_vllm_omni-0.7.4-*.whl

# 注册与算子加载自检（四个模式逐一通过）
XGEN_OMNI_ENABLE=0 python3 x_vllm_omni/tests/check_install.py
for prof in 950_s0_base 950_step1 950_step5a3; do
  XGEN_OMNI_ENABLE=1 XGEN_OMNI_PROFILE="$prof" python3 x_vllm_omni/tests/check_install.py
done
```

### 2. 启动三档服务并发送请求

```bash
export H3_OMNI_MODEL=/path/to/MiniMax-H3
export H3_PORT=19502

# 1) S0_base（保留 Omni BF16 DiT 计算精度 + xGen 950DT 无损加速）
bash tools/h3_sp8/omni_950_xgen.sh S0_base ref2va        # 或 fl2va

# 2) Step1_adaln_int8（INT8 GEMM + HiF8 M4.3 FA + 950DT 融合）
bash tools/h3_sp8/omni_950_xgen.sh Step1_adaln_int8 ref2va

# 3) Step5a3_adaln_int8（Step1 + HiF8 M4.3 70% BSA）
bash tools/h3_sp8/omni_950_xgen.sh Step5a3_adaln_int8 ref2va
```

服务就绪后（`curl -fsS http://127.0.0.1:$H3_PORT/health` 返回 200），通过标准 `POST /v1/videos/sync` 发送 multipart 请求（1-step 预热 + 20-step 正式）：
- `t2va`：`extra_params={"task":"t2va","duration":5,"audio_flow_shift":3.0,"sampler":"euler","preencode_mp4":true,"video_codec_options":{"preset":"ultrafast","crf":"18","threads":"0"}}`，不上传文件；
- `i2va`（FL2VA）：`extra_params` 中 `"task":"fl2va"`，上传单字段 `input_reference=@ref01.png`；
- `r2va_1img` / `r2va_5img`：`extra_params` 中 `"task":"ref2va"`，上传多字段 `input_references=@ref01.png ...`；建议显式传 `"reference_resize_mode":"max"` 与独立版对齐（950DT 插件默认在请求未指定时自动补齐 `reference_resize_mode="max"`，对短边 `≤2048` 的参考图零改动，同时防止 12–22 MP 超高分原图导致序列暴涨；如需强制禁用可设 `XGEN_OMNI_REF_RESIZE_MODE=none`）。

---

<a id="inputs-950dt"></a>
## 七、标准扩写测试用例集（`benchmarks/h3_950dt_inputs/`）

V0.7.4 将整套 36 条扩写提示词（3 场景 × 4 任务 × 3 时长）与 15 张无损原始 PNG 参考图一并纳入仓库（总占用约 `34.2 MB`），完整索引见 [`benchmarks/h3_950dt_inputs/manifest_v2.json`](../benchmarks/h3_950dt_inputs/manifest_v2.json)，完整性校验命令：

```bash
(cd benchmarks/h3_950dt_inputs && sha256sum -c inputs.sha256)
```

### 为什么 `rain`（雨夜）比 `bicycle`（推单车）更快？

- **`t2va` / `i2va`**：两场景耗时基本一致（无参考图，或首帧按 768p 输出画布缩放）。
- **`r2va_1img` / `r2va_5img`**：在 `--h3_reference_image_resize_mode max` 下，`rain` 的 5 张参考图均为 **`1344×768`（1.03 MP）**，而 `bicycle` 的 5 张参考图均为 **`2560×1440`（3.69 MP，像素量是 `rain` 的 3.57×）**，导致参考条件视觉 token 长度大幅增加——单图约慢 `+21%–24%`，五图约慢 `~1.9×–2.0×`。因此 README 分别汇报 `rain`（768p 参考）与 `bicycle`（2K 参考）两套完整 12 项基准表，便于按业务实际参考图分辨率选型。

---

<a id="qc-950dt"></a>
## 八、精度量化与多模态质检（`tools/h3_qc/`）

详情请直接阅读 [`tools/h3_qc/README.md`](../tools/h3_qc/README.md)。最短验收命令：

```bash
# 单对量化 + 色彩影调体检（秒级完成，纯 CPU）
python3 tools/h3_qc/h3_quant_audit.py \
  --base outputs/S0_base.mp4 \
  --cand outputs/Step1_adaln_int8.mp4 \
  --id check_step1 \
  --out-json outputs/qc_step1.json
```

对于独立 xGen，额外传入 `--base-latents` / `--cand-latents` 可输出 float64 `vLat / aLat PSNR`；对于 `vLLM-Omni + xGen`，直接比对正式 MP4 即可得到完整 `SSIM`、`Sharp`、`HF`、`CIELAB C*`、`HSV Sat`、`L_std`、`Δp02 / Δp98` 与音频频谱余弦，验证其与独立 xGen 精度对齐。

---

<a id="verify-950dt"></a>
## 九、日志验收与常见问题排查

### 1. 无硬件单元测试（CI / 本机必跑）

```bash
PYTHONPATH=x_vllm_omni python3 -m pytest -q x_vllm_omni/tests
PYTHONPATH=x_base:x_diffusers:x_vllm_omni python3 -m unittest discover -s tools/h3_sp8 -p 'test_*.py'
```

### 2. `vLLM-Omni + xGen` 正式请求 `XGEN_H3` 命中核对（20 步 · 50 块）

| 档位 | `XGEN_H3` 预期每卡命中（20 步） | 异常信号与排查 |
|---|---|---|
| `950_s0_base` | `950_bf16_blocks: 1000`、`phaa_950_blocks: 1000`、`fa_950_bf16: 7000`（7 PHAA chunk/块）、`paired_decode: 1`、`vae_swiglu: 252/504/756`、`0` 个 `native_*` | 若出现 `fa_950_sdpa`，检查 `XGEN_950_H3_ATTN_SO_DIR` 或 wheel 是否内嵌 `h3_fa_bf16_ext*.so` |
| `950_step1` | `950_step1_blocks: 1000`、`nz_blocks: 1000`、`phaa_950_blocks: 1000`、`fa_950_m43: 7000`、`paired_decode: 1`、`0` 个 `native_*` | 若出现 `native_linear_method`，确认启动命令已带 `--diffusion-quantization-config '{"transformer":{"method":"int8"}}'` |
| `950_step5a3` | `950_step5a3_blocks: 1000`、`nz_blocks: 1000`、`phaa_950_blocks: 1000`、`fa_950_m43: 2100`（步 0,1,16–19）、`fa_950_bsa: 4900`（步 2–15）、`paired_decode: 1`、`0` 个 `native_*` | 若 `adaln_cache_bytes` 卡在 `256 MiB` 导致耗时突增，确认安装了 `0.7.4` 插件（默认 2 GiB 缓存预算）；可用 `XGEN_950_OMNI_PHAA_CHUNKS=1` 对比单次 All-to-All |

### 3. 常见故障速查

| 现象 | 根因与处理 |
|---|---|
| `HcclBroadcast` 超时或报 `EI0006` | 环境中残留 `HCCL_NPU_SOCKET_PORT_RANGE=auto`，执行 `unset HCCL_NPU_SOCKET_PORT_RANGE` 后重启 |
| `aclrtMallocHostWithCfg` 报 `EL0004` OOM | BF16 模式误加了 `--enable-distributed-layerwise-offload --dlo-no-use-allgather`；改用 `omni_950_xgen.sh`（无 DLO）或 `omni_950_native.sh bf16`（默认 allgather DLO） |
| 独立版 `--warmup_steps 1` 报步数与 AdaLN 表不匹配 | 设置 `export H3_ADALN_ALLOW_WARMUP_1STEP=1`（`infer_minimax_h3_npu_950.sh` 在 `H3_WARMUP_STEPS=1` 时自动设置） |
| 色彩发灰、饱和度下降 | 检查独立版非 BF16 档位是否漏传 `--adaln_cache_file` 与 `--h3_final_adaln int8`，并用 `h3_quant_audit.py` 核查 `CIELAB C*` / `HSV Sat` / `L_std` |
| 多参考图/参考视频下 `Step5a3` 画面闪烁或熔融 | 确认使用 V0.7.4 最新 `bsa_fast_950.py` 与 `dit_950.py`（默认启用紧凑 text/audio 保护段与 `XGEN_950_BSA_MAX_PREFIX_RATIO=0.15`，避免超大视觉参考段把视频 Top-K 预算挤占归零） |
| 950 DT ViT VAE 报 `matmul got not support format (30, 29)` | 950 DT 上 FP16/BF16 `F.linear` 仅支持原生 ND 格式，严禁对 950 DT 视频 VAE 解码器调用 910B3 的 `pack_decoder`（`FRACTAL_NZ` 仅用于 INT8 DiT `npu_quant_matmul`）；PHAA 显存由 `XGEN_950_PHAA_MAX_INFLIGHT=2` 自动限流，长参考视频峰值显存稳定在 `43–48 GiB / 96 GiB` |
| 服务退出后释放显存 | 停止 `vllm serve` 后执行 `npu-smi info` 确认 8 卡均显示 `No running processes found in NPU` |
