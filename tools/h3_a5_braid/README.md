# MiniMax-H3 Ascend 950DT 离线优化方案（`v8` · `Iso-50` · `100% Dense FA`）

本目录提供 **MiniMax-H3** 在 **8× Ascend 950DT（`SP8`）** 上的当前最优生产方案（**`v8 · A17_sharedqkv_w8a8_t0_a0`**），**完全自包含、零外部仓库依赖**，可直接脱离任何外仓独立完成算子编译、端到端性能验证与 `h3_qc v2.2` 自动质检验收。

> 历史过渡方案（`v1–v7`、步级跳步分支与过程消融脚本）均已归档于 Git 历史提交；当前工作树仅保留最优 `v8` 方案所需的精简源码与验收入口。

## 1. 核心实测结果（真 8 卡 `SP8` · 严格 `50/50` 步）

标杆用例：**`雨夜撑伞同行_R2VA_5s_5img`**（`1344×768`, `124f`, `24fps`, `S=48960`, `seed=42`, 严格 `50/50` 去噪步 0 跳步, `100% Dense FA`）：

| 方案 | 8 卡耗时 (`infer_s` / `wall_s`) | vs `BF16_warm` (`101.106 s`) | vs 8× H200 (`62.90 s`) | 峰值显存 | SSIM / RGB PSNR | `late dp02` | `h3_qc v2.2` 门禁 |
| :--- | ---: | :---: | :---: | ---: | :---: | :---: | :--- |
| `BF16_warm`（热态基线） | `101.106 s` (`101.126 s`) | `1.000×` | `+38.21 s` | `78.77 GiB` | base | base | Golden Reference |
| **`v8 · A17_sharedqkv_w8a8_t0_a0`** | **`59.121 s`** (`59.143 s`) | **`1.710×`** | **`-3.78 s` (`1.064×`)** | **`59.20 GiB`** | **`0.8878` / `27.05 dB`** | **`-0.0064`** | **`ALL G / ALERTS=[] / Pro=N / Gate 2 PASS`** |

- 跨场景泛化（`12`-case `Ref2VA`：`rain` / `bicycle` / `dance` × `5img` / `1img` × `5s` / `10s`）：**`11/12 Pro=N`（`91.7%`）**、`0` 融帧、端到端加速比 **`p50 = 1.707× / p90 = 1.775×`**。

## 2. 核心优化特性

1. **100% Dense FA (`m43_fused_hif8`)**：自研 Ascend C 稠密 HiF8 融合注意力（全 50 步、`tail_steps=0`、`bf16_anchors=[]`，`11.987 ms/call`，较 BF16 FA 提速 `2.02×`），零稀疏裁剪。
2. **共享预量化 `W8A8 INT8`（`to_q/to_k/to_v/to_out`）**：消除 Attention 线性层在 MXFP8 下的暗部色偏（`late dp02: +0.0176 → -0.0064`），并在 `Q/K/V` 间共享单次 `npu_dynamic_quant`（位精确无损且再省 `-0.405 s`）。
3. **FFN `MXFP8 (scale_alg=0)` + 融合 `SwiGLU-MX`**：`fc1`/`fc2` 全程 MXFP8 并融合 `npu_swiglu_mx_quant`。
4. **UB 驻留融合算子（Triton）**：
   - `adaln_indexed_triton_ub_v2`：单 pass UB 驻留精确 `RMSNorm + Indexed AdaLN`（`H=5376`）。
   - `gate_rms_norm_indexed_triton_ub_v2`：跨子块融合 `Residual + Gate + RMSNorm + Indexed AdaLN`（`2.16×`）。
   - `fused_qk_norm_rope`：融合 `QK RMSNorm + 96d partial RoPE` 与无 Hook `SP8` 块直发。
5. **系统级协同**：`text_encoder_tp=8` + `VAE ViT MXFP8 (scale_alg=0)` + `VAE TileParallel=8`。

## 3. 目录结构（仅保留最优方案）

```text
tools/h3_a5_braid/
├── README.md                              # 本说明文档
├── verify_v8_sp8_standalone.sh            # 一键独立验收脚本（编译 → BF16/v8 双跑 → h3_qc 质检）
├── run_w10_sp8_v8.py                      # 8 卡 SP8 严格 50/50 步推理入口
├── w10_argv_helper.py                     # xGen 参数构建与精确计时辅助
├── h3_rigor_guard.py                      # 物理 HBM 采样、媒体解码校验与 SHA-256 核验
├── h3_a5_braid_ops.py                     # BraidConfig、W8A8/MXFP8 线性层、SwiGLU-MX 与 VAE Patch
├── h3_a5_braid_v8_hooks.py                # 无 Hook SP8 块直发与 fused_qk_norm_rope
├── h3_v8_dense_ops.py                     # UB AdaLN v2 与 m43_fused_hif8 调度
├── ops/indexed_modulation_950_v2.py       # Ascend 950DT Triton UB 融合算子
├── qc/h3_quant_audit.py                   # h3_qc v2.2 自动质检（Gate 1 数值 + Gate 2 视觉证据）
└── kernels/dense_fa/
    ├── build_dense_fa_950.sh              # Ascend C 一键构建脚本
    └── m43_fused_hif8/                    # 100% Dense HiF8 FA Ascend C 源码（零稀疏代码）
```

## 4. 一键独立验收指南

在具备 **8× Ascend 950DT** 与 `h3-runtime` 环境的容器中，仅需当前 `xGen` 仓库、模型权重与测试用例目录即可完成全流程验收：

```bash
git clone -b feat/h3-a5-rsi-braid git@github.com:MarkAlive/xGen.git && cd xGen

# 方式一：一键全自动验收（自动编译 .so → 跑 BF16_warm 与 v8_A17 严格 50/50 步 → 运行 h3_qc 质检）
H3_MODEL=/path/to/MiniMax-H3/Ref2VA \
H3_CASE_DIR=/path/to/雨夜撑伞同行_R2VA_5s_5img \
bash tools/h3_a5_braid/verify_v8_sp8_standalone.sh /tmp/h3_v8_acceptance

# 方式二：仅预先编译 Dense FA 扩展（可于纯 CPU 构建节点执行）
bash tools/h3_a5_braid/kernels/dense_fa/build_dense_fa_950.sh
```

验收通过判据（输出在 `/tmp/h3_v8_acceptance/qc/qc_result.json`）：
- **性能**：`v8_A17` `infer_s < 62.90 s`（实测 `59.121 s`，较 `BF16_warm` 提速 `≥ 1.70×`）。
- **质量**：`h3_qc v2.2` Gate 1 全部标 `G`、`alerts == []`、`needs_pro == false`，且 `SSIM ≥ 0.85`（实测 `0.8878`）。
