# Ascend 950 DT（Atlas A5 / `dav-3510`）MiniMax-H3 优化与自研 Attention 交接文档

> **分支名**：`exp/ascend950dt-h3-handoff`（基于 `V0.7.3` @ `f5ace1c`，完整包含 `feat/ascend950dt-v073` 的 4 个整网提交 + 单算子 Ascend C Attention **M0–M6 全系实机突破（5.95 ms / 874 TF/s / 97.4% Fixpipe 屋顶线）** + 最小侵入式调度桥接）  
> **目标硬件**：`Ascend950DT_9582`（32 AIC / 64 AIV，`1:2` 核配比，96 GiB HBM，硬件强制原生 ND 格式）  
> **已验证软件栈**：CANN `9.3.0` / `9.3.0.P253`（`bisheng` / `ccec` / `msprof`），PyTorch `2.13.0`，`torch_npu 2.13.0.post1`，`triton-ascend 3.6.0`  
> **配套可视化原理报告**：[`docs/ascend950dt_xgen_opt_report.html`](ascend950dt_xgen_opt_report.html)（含交互式 SVG 架构图与 18 组整网瀑布对比，直接浏览器打开）

---

## 1. 代码组织与 `xGen` 最小侵入式改造地图

为便于后续 Review、选择性合入主干或继续迭代，本分支严格采用 **三层隔离结构**——所有 950 DT 新增能力默认关闭（完全通过 CLI 参数或 `XGEN_950_*` 环境变量开启），**零影响现有 CUDA / 910B 主干逻辑**：

| 层级 | 目录 / 文件 | 改动性质 | 说明 |
| :--- | :--- | :--- | :--- |
| **A. `xGen` 核心外科手术式 Hook（14 个既有文件）** | `x_base/x_base/device.py`、`operator/{attention,matmul,rope}.py`、`npu_fusion/capabilities.py`；`x_diffusers/setup.py`、`adaptor/{config,validation,runtime_env,h3_npu_residency,load_pipe}.py`、`framework/{h3_encoders,transformer/minimax_h3,vae/minimax_h3,vae/h3_vae_vit}.py` | 极小增量 Hook（总计仅 `-68` 行删除） | 仅做 950 SoC 识别、PyTorch 2.13/HCCL 兼容防护、跳过 950 禁用的 `FRACTAL_NZ`、确定性随机权重加载开关、以及按环境变量/CLI 分发到 `npu_950/` |
| **B. 独立 950 算子包（8 个新增文件）** | `x_base/x_base/operator/npu_950/`<br>• `indexed_modulation_950.py`（64-AIV 持久化 RMSNorm+AdaLN/GateResidual）<br>• `rope_950.py`（64-AIV 持久化 QK-RMSNorm+Partial-RoPE96）<br>• `swiglu_950.py`（权重预置换 `npu_swiglu` + 原生 `npu_swiglu_mx_quant`）<br>• `quant_linear_950.py`（原生 ND MXFP8 / MXFP4 OCP & UOS / W4A8 / DualScale）<br>• `attention_950.py`（`npu_fa` / `npu_bsa` / `npu_quant_fa` 分派入口）<br>• `vc_mxfp8_attention_950.py`（Triton Laser-VC-v6 `mxfp8`/`fp8`/`vc_int8pv7`）<br>• `h3_ascendc_attention_950.py`（**新增**：零侵入桥接自研 Ascend C `.so` 算子） | 全隔离新模块 | 所有 950 专属算子全部收敛在此包内；新增的自研 Ascend C 桥接仅在 `attention_950.py` 加了 8 行分支，**零改动 `x_diffusers` 与 `x_base/operator/attention.py`** |
| **C. 独立基准与单算子 Ascend C 工程** | `x_base/x_base/utils/random_weights.py`、`tools/h3_sp8/bench_950dt_random.py`<br>`experimental/h3_attn_a5/`（`bench/`、`kernels/{m1_bf16,m3_fp8,m4_fp8_f16sm}/`、`logs/`、`README.md`） | 完全自包含目录 | 整网确定性压测脚手架 + 单算子 Ascend C 源码/测试套件/全量实验日志；不参与默认 `pip install`，编译产物 `build/*.so` 已在 `.gitignore` 排除 |

### 1.1 容器与环境前置条件（避坑必看）

1. **单卡/多卡 Docker 启动（防 `TsdOpen failed err 507033`）**：  
   在 Ascend 950 DT 上启动容器（即便只挂单卡 `/dev/davinci0`）必须同时挂载以下设备与配置，否则 `aclrtSetDevice` 直接报 `507033`：
   ```bash
   --device=/dev/davinci0 --device=/dev/davinci_manager --device=/dev/hisi_hdc --device=/dev/devmm_svm \
   -v /dev/ubcore:/dev/ubcore -v /dev/uburma:/dev/uburma -v /dev/ubagg:/dev/ubagg \
   -v /dev/ummu:/dev/ummu -v /dev/hisi_soc_cache_mgmt:/dev/hisi_soc_cache_mgmt \
   -v /etc/ascend_driver.conf:/etc/ascend_driver.conf -v /etc/ascend_mode:/etc/ascend_mode -v /etc/hccn.conf:/etc/hccn.conf \
   --cap-add=IPC_LOCK --cap-add=SYS_NICE --cap-add=SYS_RESOURCE
   ```
2. **加载 CANN 环境 & 可编辑安装 `xGen`**：
   ```bash
   source /usr/local/Ascend/cann-9.3.0/set_env.sh   # 或 /usr/local/Ascend/cann-9.3.0.P253/set_env.sh
   export X_DIFFUSERS_TORCH_VERSION=213
   pip install --no-deps --no-build-isolation -e ./x_base -e ./x_diffusers
   ```

---

## 2. 每一个实验 Case 如何开启（一键复现命令 + 完整参数表）

本分支包含两条实验主线：
- **路线 A**：`xGen` 整网 MiniMax-H3 **Ref2VA 768p（1344×768，124 帧，SP=8，20-step，无 Cache，无 LiteVAE）** 全部 18 组实验 + 自研 Ascend C 算子整网挂接；
- **路线 B**：单卡 **Ascend C 单算子 H3 Attention（`[1, 7, S, 128]`）** `M0 → M1 → M3 → M4.1 → M4.2` 全套编译、精度门禁、热均衡测速与 `msprof` 流水解剖。

### 2.1 环境变量与 CLI 参数完整速查表

#### A. 整网 `xGen` 950 DT 控制开关

| 开关（CLI 或 Env） | 默认值 | 可选值与含义 | 生效条件 / 注意事项 |
| :--- | :--- | :--- | :--- |
| `XGEN_H3_RANDOM_WEIGHTS_SEED` | 未设置（走真实权重） | 整数（如 `20260950`） | 仅从真实 `config.json` 构造网络并按参数名确定性随机初始化，用于无权重对齐压测；**实权测试时务必取消设置** |
| `HCCL_DETERMINISTIC` | `false` | `true` | SP=8 通信确定性，确保 PSNR 跨次可复现 |
| `X_GEN_FUSED_RMSNORM` | `1` | `0` / `1` | 是否启用 CANN 原生 `npu_rms_norm`；`S0_base` 显式设为 `0` |
| `XGEN_950_QK_ROPE_FUSED` | `0` | `0` / `1` | 64-AIV 持久化 Triton `QK-RMSNorm + Partial-RoPE(96)`（`rope_950.py`） |
| `XGEN_950_ROPE_CACHE` | `0` | `0` / `1` | 请求级 RoPE cos/sin 表常驻缓存（跨 20 步复用） |
| `XGEN_950_SWIGLU` | `0` | `0` / `1` | 权重预置换零拷贝 `torch_npu.npu_swiglu`（兼容 BF16/INT8/MXFP8/MXFP4） |
| `XGEN_950_SWIGLU_MX_QUANT` | `0` | `0` / `1` | CANN 9.3 原生融合 `npu_swiglu_mx_quant`（**仅用于 `--matmul_quant mxfp8`；切勿与 `mxfp4` 同开，会触发 ACL 561002**） |
| `XGEN_950_MODULATION` | `0` | `0` / `1` | 64-AIV 持久化 Triton 融合 `RMSNorm+AdaLN` 与 `GateResidual`（`TILE=2048`） |
| `XGEN_950_SHARED_QKV` | `0` | `0` / `1` | Q/K/V 共享一次输入动态量化（兼容 INT8/MXFP8/MXFP4/DualScale） |
| `--matmul_quant` | `none` | `none` / `int8` / `mxfp8` / `mxfp4` / `mxfp4_dual` | 线性层量化策略（自动跳过 `out_features > 65535` 的 `adaln_proj`） |
| `XGEN_950_MXFP4_SCALE_ALG` | `0` | `0` (OCP `qmax=6.0`) / `2` (**UOS `dst_type_max=7.25`，推荐**) | 仅对 `--matmul_quant mxfp4` 生效；UOS 同耗时免费多 `+0.34 dB` |
| `XGEN_950_MXFP4_W4A8` | `0` | `0` (W4A4) / `1` (W4A8) | W4A8 实测单层仅 1.42×，被 INT8 与 W4A4 夹击，不推荐 |
| `XGEN_950_MXFP4_SCOPE` | `all` | `all` / `qkvo_mxfp8_ffn` / `qkvo` | 控制 MXFP4 覆盖范围（默认全 300 线性层） |
| `--h3_vae_backend` | `legacy` | `legacy` / `tiles` | `tiles` 配合 `H3_VAE_BATCH_TILES=1` 跳过 950 禁用的 `FRACTAL_NZ` 走原生 ND，VAE 提速 **10.34×** |
| `H3_TEXT_ENCODER_RESIDENT` | `0` | `0` (逐层 offload) / `1` (常驻 NPU) | 96 GiB HBM 下设为 `1`，50 层文本编码器由 `1.635 s → 0.148 s` (**11.05×**) |
| `--phaa_num` + `HCCL_OP_EXPANSION_MODE` | `0` | `--phaa_num 7` + `HCCL_OP_EXPANSION_MODE=AI_CPU` + `H3_SP_DEVICE_SYNC=1` | 细粒度 SP=8 All-to-All 头分段重叠（比 `phaa_num=2` 省 5.37 GiB 显存） |
| `--atten` | `none` | `none` (原生 BF16 SDPA，**稠密 BF16 最优**) / `npu_fa` / `npu_bsa` / `npu_quant_fa` | Attention 后端选择 |
| `XGEN_950_BSA_SPARSITY` / `LOCAL_RADIUS` / `PREFIX_EXTRA` / `SKIP_STEPS` / `MIN_SEQLEN` | `0.50` / `1` / `1024` / `0` / `2048` | 仅 `--atten npu_bsa` 生效 | 128×128 块稀疏参数（保护前缀全稠密 + 局部对角带 + Top-K） |
| `XGEN_950_QUANT_ATTN_MODE` / `KV_SMOOTH` | `mxfp8` / `1` | `mxfp8` / `fp8` / `vc_int8pv7` | 仅 `--atten npu_quant_fa`（Triton Laser-VC-v6 原型）生效 |
| `XGEN_950_FA_MODE` | `fa` | `fa` / `fa_v3` / `fia` / **`h3_bf16` / `h3_bf16_pf` / `h3_fp8` / `h3_fp8_f16sm` / `h3_hif8_f16sm` / `h3_hif8_nz512` / `h3_m5_mxfp4_qk` / `h3_m6_dual_mxfp4`** | 仅 `--atten npu_fa` 生效；`h3_*` 路由至 `experimental/h3_attn_a5/` 自研 Ascend C 算子 |
| `XGEN_950_H3_ATTN_SO_DIR` / `CALIB` / `CORES` / `MIN_SEQLEN` | 自动发现 / `1` / `32` / `512` | 仅 `XGEN_950_FA_MODE=h3_*` 生效 | 指定 `.so` 目录、是否启用 `K/V-Smooth + H_128` 校准、AIC 核数与最小序列长 |

---

### 2.2 路线 A：`xGen` 整网 SP=8 768p Ref2VA 全部 Case 启动命令

所有整网 Case 均复用以下公共前缀（假定仓库根目录执行，`<MODEL_DIR>` 仅需真实 `config.json`/tokenizer/scheduler 文件即可运行随机权重模式；实权模式去掉 `--random_seed` 或置空 `XGEN_H3_RANDOM_WEIGHTS_SEED`）：

```bash
export MODEL_DIR=/path/to/MiniMax-H3
export OUT_DIR=/tmp/bench_950dt
export BASE_CMD="torchrun --nproc_per_node=8 --master_port=29500 tools/h3_sp8/bench_950dt_random.py --model_dir ${MODEL_DIR} --out_dir ${OUT_DIR}"
```

#### ① 锁定基线（必须先跑一次生成 `${OUT_DIR}/base_ref.pt`）
```bash
# [S0_base] 纯 BF16 基线（关融合 RMSNorm、原生 BF16 SDPA、BF16 GEMM、legacy VAE）
X_GEN_FUSED_RMSNORM=0 \
  $BASE_CMD --tag S0_base --save_base_ref \
  --atten none --matmul_quant none --h3_vae_backend legacy
```

#### ② Phase 1：无损融合算子 + SP 通信重叠 + Tiles VAE
```bash
# [S1_1_rmsnorm_rope] + npu_rms_norm + 64-AIV QK-RMSNorm/Partial-RoPE + RoPE 缓存 [KEEP]
X_GEN_FUSED_RMSNORM=1 XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1 \
  $BASE_CMD --tag S1_1_rmsnorm_rope \
  --atten none --matmul_quant none --h3_vae_backend legacy --rope_fused

# [S1_2_swiglu_mod] + 权重预置换 npu_swiglu + 64-AIV Triton RMSNorm+AdaLN / GateResidual [KEEP]
X_GEN_FUSED_RMSNORM=1 XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1 \
XGEN_950_SWIGLU=1 XGEN_950_MODULATION=1 \
  $BASE_CMD --tag S1_2_swiglu_mod \
  --atten none --matmul_quant none --h3_vae_backend legacy --rope_fused

# [S1_3_atten_npu_fa] 负优化对照：显式切旧版 npu_fusion_attention (+49.7 ms/step) [REVERT]
X_GEN_FUSED_RMSNORM=1 XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1 \
XGEN_950_SWIGLU=1 XGEN_950_MODULATION=1 XGEN_950_FA_MODE=fa \
  $BASE_CMD --tag S1_3_atten_npu_fa \
  --atten npu_fa --matmul_quant none --h3_vae_backend legacy --rope_fused

# [S1_4_phaa7_aicpu] + SP=8 细粒度头分段 phaa_num=7 + HCCL AI_CPU [KEEP]
X_GEN_FUSED_RMSNORM=1 XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1 \
XGEN_950_SWIGLU=1 XGEN_950_MODULATION=1 \
HCCL_OP_EXPANSION_MODE=AI_CPU H3_SP_DEVICE_SYNC=1 \
  $BASE_CMD --tag S1_4_phaa7_aicpu \
  --atten none --matmul_quant none --phaa_num 7 --h3_vae_backend legacy --rope_fused

# [S1_4b_phaa2_aicpu] 负优化对照：粗分段 phaa_num=2（显存 +5.37 GiB 且更慢）[REVERT]
X_GEN_FUSED_RMSNORM=1 XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1 \
XGEN_950_SWIGLU=1 XGEN_950_MODULATION=1 \
HCCL_OP_EXPANSION_MODE=AI_CPU H3_SP_DEVICE_SYNC=1 \
  $BASE_CMD --tag S1_4b_phaa2_aicpu \
  --atten none --matmul_quant none --phaa_num 2 --h3_vae_backend legacy --rope_fused

# [S1_5_vae_tiles] + Tiles ViT Video VAE（跳过 FRACTAL_NZ 走 ND，VAE 10.34x）[KEEP]
export P1_ENV="X_GEN_FUSED_RMSNORM=1 XGEN_950_QK_ROPE_FUSED=1 XGEN_950_ROPE_CACHE=1 XGEN_950_MODULATION=1 HCCL_OP_EXPANSION_MODE=AI_CPU H3_SP_DEVICE_SYNC=1 H3_VAE_BATCH_TILES=1 H3_VAE_DECODER_RESIDENT=1"
env $P1_ENV XGEN_950_SWIGLU=1 \
  $BASE_CMD --tag S1_5_vae_tiles \
  --atten none --matmul_quant none --phaa_num 7 --h3_vae_backend tiles --rope_fused
```

#### ③ Phase 2：线性层 GEMM 量化（INT8 / MXFP8 / MXFP4 UOS / Dual-Scale）
```bash
# [S2_1_int8] INT8 W8A8 ND + 共享 QKV 输入量化（最高精度 8-bit 档：73.51 dB）[KEEP]
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 \
  $BASE_CMD --tag S2_1_int8 \
  --atten none --matmul_quant int8 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S2_2_mxfp8] 原生 MXFP8 + 共享 QKV + npu_swiglu [KEEP]
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 \
  $BASE_CMD --tag S2_2_mxfp8 \
  --atten none --matmul_quant mxfp8 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S2_2b_swiglu_mx] MXFP8 + CANN 9.3 融合 npu_swiglu_mx_quant（8-bit 最快档）[KEEP]
# 注意：开启 XGEN_950_SWIGLU_MX_QUANT=1 时不要开 XGEN_950_SWIGLU=1（权重半区不交换）
env $P1_ENV XGEN_950_SWIGLU_MX_QUANT=1 XGEN_950_SHARED_QKV=1 \
  $BASE_CMD --tag S2_2b_swiglu_mx \
  --atten none --matmul_quant mxfp8 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S2_3_mxfp4_uos] 原生 MXFP4 UOS (scale_alg=2, dst_type_max=7.25) 全 300 线性层 [KEEP — 4-bit 最优]
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 XGEN_950_MXFP4_SCALE_ALG=2 \
  $BASE_CMD --tag S2_3_mxfp4_uos \
  --atten none --matmul_quant mxfp4 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S2_4_mxfp4_dual] 负优化对照：MXFP4 Dual-Scale（慢 +68.6 ms/step 且低 0.49 dB）[REVERT]
env $P1_ENV XGEN_950_SHARED_QKV=1 \
  $BASE_CMD --tag S2_4_mxfp4_dual \
  --atten none --matmul_quant mxfp4_dual --phaa_num 7 --h3_vae_backend tiles --rope_fused
```

#### ④ Phase 3：原生块稀疏 Attention (`npu_bsa`) + 文本塔常驻（速度冠军 3.38×）
```bash
# [S3_2_bsa_sp50] MXFP4 UOS + CANN 9.3 原生 npu_bsa 50% 稀疏（TND+int8，前缀全稠密）[KEEP]
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 XGEN_950_MXFP4_SCALE_ALG=2 \
XGEN_950_BSA_SPARSITY=0.50 XGEN_950_BSA_LOCAL_RADIUS=1 XGEN_950_BSA_PREFIX_EXTRA=1024 \
  $BASE_CMD --tag S3_2_bsa_sp50 \
  --atten npu_bsa --matmul_quant mxfp4 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S3_2b_bsa_sp70] MXFP4 UOS + npu_bsa 70% 稀疏（DiT 468.7 ms/step）[KEEP]
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 XGEN_950_MXFP4_SCALE_ALG=2 \
XGEN_950_BSA_SPARSITY=0.70 XGEN_950_BSA_LOCAL_RADIUS=1 XGEN_950_BSA_PREFIX_EXTRA=1024 \
  $BASE_CMD --tag S3_2b_bsa_sp70 \
  --atten npu_bsa --matmul_quant mxfp4 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S3_4_champion] 速度冠军（E2E 12.33 s，3.38×）：S3_2b + 50 层文本编码器全常驻 NPU [KEEP]
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 XGEN_950_MXFP4_SCALE_ALG=2 \
XGEN_950_BSA_SPARSITY=0.70 XGEN_950_BSA_LOCAL_RADIUS=1 XGEN_950_BSA_PREFIX_EXTRA=1024 \
H3_TEXT_ENCODER_RESIDENT=1 \
  $BASE_CMD --tag S3_4_champion \
  --atten npu_bsa --matmul_quant mxfp4 --phaa_num 7 --h3_vae_backend tiles --rope_fused
```

#### ⑤ Phase 4：稠密量化 Attention 原型（Triton Laser-VC-v6 精度闭环 + 自研 Ascend C 挂接）
```bash
# [S3_3a_vc_mxfp8] Triton tl.dot_scaled MXFP8 QK + BF16 PV + K/V-Smooth（精度原型，受 Triton GM 墙限制）
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_QUANT_ATTN_MODE=mxfp8 XGEN_950_QUANT_ATTN_KV_SMOOTH=1 \
  $BASE_CMD --tag S3_3a_vc_mxfp8 \
  --atten npu_quant_fa --matmul_quant none --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S3_3b_all_mxfp8] 全链路 MXFP8（MXFP8 GEMM + swiglu_mx + MXFP8 Attn，64.16 dB 闭环）
env $P1_ENV XGEN_950_SWIGLU_MX_QUANT=1 XGEN_950_SHARED_QKV=1 \
XGEN_950_QUANT_ATTN_MODE=mxfp8 XGEN_950_QUANT_ATTN_KV_SMOOTH=1 \
  $BASE_CMD --tag S3_3b_all_mxfp8 \
  --atten npu_quant_fa --matmul_quant mxfp8 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S3_3c_int8_pv7] Laser-VC-v6 7-bit 无符号 INT8-PV (P∈[0,125]) + INT8 GEMM（1,000 层仅损 -0.017 dB！）
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 \
XGEN_950_QUANT_ATTN_MODE=vc_int8pv7 XGEN_950_QUANT_ATTN_KV_SMOOTH=1 \
  $BASE_CMD --tag S3_3c_int8_pv7 \
  --atten npu_quant_fa --matmul_quant int8 --phaa_num 7 --h3_vae_backend tiles --rope_fused

# [S3_5_ascendc_h3_*] 挂接自研 Ascend C 1:2 MIX Cube->UB 稠密 Attention（需先按 §2.3 编译对应 .so！）
# XGEN_950_FA_MODE 可选：h3_bf16 | h3_fp8 | h3_fp8_f16sm | h3_hif8_f16sm | h3_hif8_nz512
env $P1_ENV XGEN_950_SWIGLU=1 XGEN_950_SHARED_QKV=1 XGEN_950_MXFP4_SCALE_ALG=2 \
XGEN_950_FA_MODE=h3_hif8_f16sm XGEN_950_H3_ATTN_CALIB=1 \
  $BASE_CMD --tag S3_5_ascendc_hif8_f16sm \
  --atten npu_fa --matmul_quant mxfp4 --phaa_num 7 --h3_vae_backend tiles --rope_fused
```

---

### 2.3 路线 B：单算子 Ascend C H3 Attention 全部 Case（`experimental/h3_attn_a5/`）

以下所有命令均在 `cd experimental/h3_attn_a5` 下执行，仅需**单张 950 DT 卡**（`ASCEND_RT_VISIBLE_DEVICES=0`）：

#### ① M0：CANN 9.3 原生 BF16 基线 + 21 组三轴低比特数值预扫
```bash
# M0-01: CANN BF16 精度(D0-D3_rect) + 4 档 Shape 耗时扫频
ASCEND_RT_VISIBLE_DEVICES=0 python3 bench/bench_runner.py \
  --impl cann_bf16 --exp-id EXP-M0-01 --stage M0 --shapes 16384,38000,49152,76000 --acc-s 8192

# M0-01 msprof 硬件流水解剖（AIC MAC / Fixpipe / MTE2 / AIV Vec）
ASCEND_RT_VISIBLE_DEVICES=0 bash bench/run_msprof.sh EXP-M0-01 /tmp/msprof_m0 \
  python3 bench/bench_runner.py --impl cann_bf16 --only-shape 38000 --warmup 2 --iters 4

# M0-02: 21 组 QK x Softmax x PV 低比特数值导航预扫（BF16 -> MXFP8 -> INT8-PV7 -> MXFP4 E2M1/E1M2 + Prefix-FP8）
ASCEND_RT_VISIBLE_DEVICES=0 python3 bench/prescan_lowbit.py --S 4096 --H 7 --D 128 --device npu:0
```

#### ② M1：纯 BF16 1:2 MIX Cube→UB 自研起点（反超 CANN `1.015×`，位级 `240 dB`）
```bash
# 编译
(cd kernels/m1_bf16 && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)

# 精度 + 背靠背测速（mode=0: s128_hp [KEEP]; mode=1: s128_pf; mode=2: s256_hp [预期 L0B 越界 507015]）
ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m1_bf16/test_m1_bf16.py --modes 0,1 --cores 32 --acc-s 8192 --perf-s 16384,38000

# msprof 采集（S=38000）
ASCEND_RT_VISIBLE_DEVICES=0 bash bench/run_msprof.sh EXP-M1-01 /tmp/msprof_m1 \
  python3 kernels/m1_bf16/test_m1_bf16.py --only-mode 0 --cores 32 --warmup 2 --iters 4
```

#### ③ M3：双 8-bit `FP8 E4M3 / HiFP8` DN（`BM=128, BN=256, D=128`）
```bash
# 编译
(cd kernels/m3_fp8 && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)

# 精度消融（A1: pScale=1 [KILL] / A2: pScale=256 / A3: +K/V-Smooth+H128 [KEEP]）+ 热均衡交替测速
# mode=0: fp8_dn_base [KEEP]; mode=1: fp8_dn_fixdeq [REVERT 慢2.93ms]; mode=2: hif8_dn_q32768 [KILL]
ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m3_fp8/test_m3_fp8.py --modes 0 --acc-s 8192 --perf-s 16384,38000,49152,76000

# msprof 采集（mode=0 @ S=38000）
ASCEND_RT_VISIBLE_DEVICES=0 bash bench/run_msprof.sh EXP-M3-02 /tmp/msprof_m3 \
  python3 kernels/m3_fp8/test_m3_fp8.py --only-kernel 0 --prof-s 38000 --warmup 2 --iters 4
```

#### ④ M4.1 & M4.2：128 宽 FP16 DN Softmax（打穿 Vector 墙）+ HiFP8 NZ-512（打穿 Fixpipe 墙）
```bash
# 编译（包含全部 4 个 mode：0=hif8_dn_f16sm, 1=fp8_dn_f16sm, 2=fp8_dn_base, 3=hif8_nz512）
(cd kernels/m4_fp8_f16sm && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)

# 【强制编译后校验】排查 ccec 9.3 W-reg 溢出非法指令 bug（结果必须为 0！）
llvm-objdump -d kernels/m4_fp8_f16sm/build/kernels_aiv_device_dir/device.o | grep -c "<unknown>"

# 全量精度签收（--modes 0,1,3 覆盖已验证 M4.1 与待验 M4.2 v4；单独验 M4.2 v4 用 --modes 3）
ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m4_fp8_f16sm/test_m4.py --acc --modes 0,1,3 --acc-S 8192

# 热均衡交替测速（CANN BF16 vs M3 vs M4.1 fp8/hif8 vs M4.2 nz512，4 档 Shape）
ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m4_fp8_f16sm/test_m4.py --bench

# msprof 单核冷突发采集（mode=0 为 M4.1 HiFP8 8.75ms；mode=3 为 M4.2 NZ-512 ~7.13ms）
ASCEND_RT_VISIBLE_DEVICES=0 bash bench/run_msprof.sh EXP-M4-01 /tmp/msprof_m4_m0 \
  python3 kernels/m4_fp8_f16sm/test_m4.py --profile-mode 0 --S 38000
ASCEND_RT_VISIBLE_DEVICES=0 bash bench/run_msprof.sh EXP-M4-03 /tmp/msprof_m4_m3 \
  python3 kernels/m4_fp8_f16sm/test_m4.py --profile-mode 3 --S 38000
```

---

## 3. 算子进度全量账本

### 3.1 路线 A：`xGen` 整网 SP=8 768p 20-step（18 组实测全记录）

> 分母统一为 `S0_base`（E2E `41.723 s` / DiT 20-step `28.045 s` / 中位 `1400.68 ms/step`），PSNR 为相对 `S0_base` 的**编码前 float64 Video / Audio Latent PSNR**。

| 阶段 / Tag | 核心配置 | E2E (s) | DiT 20-step / 中位 | VAE (s) | 显存 Alloc / Resv (GiB) | Latent PSNR V / A (dB) | 状态与裁决 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S0_base` | 纯 BF16 SDPA + BF16 GEMM，关融合 RMSNorm，legacy VAE | `41.723 (1.00×)` | `28.045 s / 1400.68 ms` | `10.679` | `69.84 / 73.62` | `120.00 / 120.00` | **BASELINE** |
| `S1_1_rmsnorm_rope` | + `npu_rms_norm` + 64-AIV QK-RMS/Partial-RoPE + RoPE 缓存 | `41.227 (1.01×)` | `27.576 s / 1377.81 ms` | `10.694` | `69.84 / 73.62` | `79.98 / 73.18` | **DONE / KEEP** |
| `S1_2_swiglu_mod` | + 权重预置换 `npu_swiglu` + 64-AIV RMS+AdaLN / GateResidual | `41.415 (1.01×)` | `27.119 s / 1354.83 ms` | `10.726` | `69.84 / 73.60` | `78.89 / 70.75` | **DONE / KEEP** |
| `S1_3_atten_npu_fa` | S1_2 + 显式切旧版 `npu_fusion_attention` | `41.773 (1.00×)` | `28.109 s / 1404.57 ms` | `10.650` | `69.84 / 73.60` | `78.89 / 70.73` | **REVERT (+49.7 ms)** |
| `S1_4_phaa7_aicpu` | S1_2 + `phaa_num=7` + `HCCL AI_CPU` + 设备同步 | `40.583 (1.03×)` | `26.931 s / 1344.53 ms` | `10.589` | `69.84 / 77.31` | `78.89 / 70.75` | **DONE / KEEP** |
| `S1_4b_phaa2_aicpu` | 同 S1_4 仅改为粗分段 `phaa_num=2` | `40.143 (1.04×)` | `27.033 s / 1350.46 ms` | `10.550` | `69.84 / 82.69` | `78.89 / 70.75` | **REVERT (+5.4 GiB)** |
| `S1_5_vae_tiles` | S1_4 + Tiles ViT VAE（跳过 `FRACTAL_NZ` 走原生 ND） | `31.034 (1.34×)` | `26.876 s / 1342.66 ms` | **`1.033`** | `68.39 / 77.30` | `78.89 / 70.75` | **DONE / KEEP (VAE 10.3×)** |
| `S2_1_int8` | S1_5 + INT8 W8A8 ND + 共享 QKV 输入量化 | `27.698 (1.51×)` | `23.099 s / 1155.17 ms` | `0.972` | `50.45 / 59.49` | **`73.51 / 60.25`** | **DONE / KEEP (高精度 8b)** |
| `S2_2_mxfp8` | S1_5 + 原生 MXFP8 + 共享 QKV + `npu_swiglu` | `27.316 (1.53×)` | `23.117 s / 1156.12 ms` | `1.071` | `51.00 / 60.24` | `67.94 / 51.05` | **DONE / KEEP** |
| `S2_2b_swiglu_mx` | S2_2 + CANN 9.3 原生融合 `npu_swiglu_mx_quant`（50 层） | `27.410 (1.52×)` | `23.059 s / 1152.68 ms` | `1.122` | `51.00 / 60.32` | `67.93 / 51.05` | **DONE / KEEP (8b 最快)** |
| `S2_3_mxfp4_uos` | S1_5 + 原生 MXFP4 UOS（`scale_alg=2`，全 300 层） | `24.655 (1.69×)` | `20.613 s / 1029.37 ms` | `1.165` | **`42.03 / 51.26`** | `57.92 / 40.14` | **DONE / KEEP (4b 最优)** |
| `S2_4_mxfp4_dual` | S1_5 + MXFP4 Dual-Scale 双级缩放 | `26.098 (1.60×)` | `21.969 s / 1097.92 ms` | `1.054` | `42.18 / 51.68` | `57.43 / 39.63` | **REVERT (+68.6 ms)** |
| `S3_2_bsa_sp50` | S2_3 + 原生 `npu_block_sparse_attention` (`sp=0.50`) | `16.884 (2.47×)` | `12.626 s / 629.17 ms` | `1.046` | `42.03 / 49.05` | `57.82 / 40.00` | **DONE / KEEP (DiT 2.22×)** |
| `S3_2b_bsa_sp70` | S2_3 + 原生 `npu_block_sparse_attention` (`sp=0.70`) | `13.221 (3.16×)` | **`9.426 s / 468.69 ms`** | `0.982` | `42.03 / 45.99` | `57.54 / 39.65` | **DONE / KEEP (DiT 2.98×)** |
| `S3_4_champion` | S3_2b + 50 层文本编码器常驻 NPU（`1.635 → 0.148 s`） | **`12.329 (3.38×)`** | `9.864 s / 493.57 ms` | `1.126` | `51.72 / 54.95` | `57.54 / 39.65` | **DONE / 速度冠军** |
| `S3_3a_vc_mxfp8` | BF16 GEMM + Triton `tl.dot_scaled` MXFP8 K/V-Smooth | `36.464 (1.14×)` | `32.111 s / 1603.52 ms` | `0.982` | `68.39 / 76.55` | `66.05 / 46.98` | **原型（精度过/GM 墙慢）** |
| `S3_3b_all_mxfp8` | 全链路 MXFP8（GEMM + `swiglu_mx` + Triton MXFP8 Attn） | `32.561 (1.28×)` | `27.708 s / 1383.40 ms` | `1.222` | `51.00 / 59.60` | `64.16 / 45.64` | **原型（全链路闭环）** |
| `S3_3c_int8_pv7` | INT8 GEMM + Triton 7-bit INT8-PV (`P∈[0,125]`) + K/V-Smooth | `45.486 (0.92×)` | `41.254 s / 2060.38 ms` | `1.185` | `50.45 / 55.86` | **`73.50 / 60.24`** | **原型（1,000 层仅 -0.017 dB）** |

### 3.2 路线 B：单算子 Ascend C H3 Attention 进度瀑布（`[1, 7, 38000, 128]` 单卡）

| 阶段 | 算子实现 | 精度配方 (`QK / SM / PV`) | 冷突发耗时 / 算力 (`vs CANN`) | 热稳态交替 (`vs CANN`) | `msprof` 流水占比 (`MAC / Fixpipe / AIV`) | D2 SQNR / PSNR / Bias (`S=8192`) | 当前状态 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **M0** | `cann_bf16` (基线) | `BF16 / FP32 / BF16` | `12.647 ms` / `409.2 TF/s` (`1.000×`) | `14.65–14.93 ms` | `98.8% / 95.3% / 86.3%` | `55.63 dB / 73.64 dB / 1.3e-6` | **DONE (LOCKED)** |
| **M1** | `h3_fa_bf16_s128_hp` | `BF16 / FP32 / BF16` | **`12.457 ms`** / `415.5 TF/s` (**`1.015×`**) | — | **`98.9%`** `/ 95.2% / 85.8%` | `55.45 dB / 79.40 dB` (位级 `240 dB`) | **DONE / KEEP** |
| **M3** | `h3_fa_fp8_dn_base` (`pS=256`) | `FP8 E4M3 / FP32 / FP8 E4M3` | **`9.207 ms`** / `562.1 TF/s` (**`1.374×`**) | `10.205 ms` (`1.463×`) | `74.4% / 90.3% / 94.3%` | **`34.85 dB / 58.80 dB / 1.1e-5`** | **DONE / KEEP** |
| **M3** | `fp8_dn_fixdeq` / `hif8_q32768` | `2×subBlock QF322F32` / `q=32768` | `12.133 ms` / `12.408 ms` | — | Fixpipe 串行爆至 `11.33 ms` | `34.83 dB` / `22.77 dB (KILL)` | **REVERTED** |
| **M4.1** | `h3_fa_hif8_dn_f16sm` (`mode=0`) | `HiFP8(q16) / 128w FP16 / HiFP8` | **`8.750 ms`** / **`591.5 TF/s`** (**`1.445×`**) | `9.949 ms` (`1.469×`) | `74.6% / 85.0% / 73.2%` (**Vec<MAC**) | **`34.62 dB / 58.57 dB / 1.3e-4`** (`D1=31.45`) | **DONE / KEEP** |
| **M4.1** | `h3_fa_fp8_dn_f16sm` (`mode=1`) | `FP8 E4M3 / FP16-Max+F32Exp / FP8` | **`8.836 ms`** / `585.7 TF/s` (**`1.431×`**) | `10.035 ms` (`1.457×`) | `73.8% / 84.9% / 83.3%` | **`34.81 dB / 58.76 dB / 7.4e-6`** (`-0.04 dB`) | **DONE / KEEP** |
| **M4.2** | `h3_fa_hif8_nz512 v4` (`mode=3`) | `HiFP8(q16) / 128w FP16 NZ-512` | **`7.052 ms`** / **`733.9 TF/s`** (**`1.793×`**) | `7.42–8.02 ms` (`1.73–1.79×`) | **`89.3% / 83.3% (5.87 ms) / 81.5%`** | **`34.62 dB / 58.57 dB / 1.4e-4`** (`S=7800/8000/8192` 全 PASS) | **DONE / KEEP (8b 冠军)** |
| **M5.3c** | `h3_fa_m5` (`MODE=3`, 默认) | `MXFP4_E2M1 UOS+Pref1 / Spec1W-NZ512 / HiFP8` | **`6.655 ms` D0 / `6.679 ms` D2** (`775–778 TF/s`, **`1.90×`**) | `6.78–7.17 ms` (`1.94–1.96×`, `S=76K 2.05×`) | `75.9% / 84.9% (5.65 ms) / 72.3%` | **`27.18 dB / 51.13 dB / 4.8e-4`** (`S=7800/8000/8192` 全 PASS `T3`) | **DONE / KEEP (4b×8b 冠军)** |
| **M6 v7** | `h3_fa_m6` (`MODE=7`, 精确双趟) | `Dual MXFP4_E2M1+Pref1 / Exact-NoVselr` | **`6.984 ms` D0 / `7.026 ms` D2** (`737–741 TF/s`, **`1.81×`**) | — | `54.6% / 82.0% (5.72 ms) / 92.6%` | **`25.41 dB / 49.36 dB / 5.5e-4`** (`S=7800/8000/8192` 全 PASS `T4`) | **DONE / KEEP (精确备选)** |
| **M6 v9f** | `h3_fa_m6` (`MODE=9 HI=0x6C00 LO=0`, 默认) | `Dual MXFP4_E2M1+Pref1 / Spec1W-NoVselr` | **`5.945 ms` D0 / `6.187 ms` D2** (**`837–871 TF/s`**, **`2.04–2.13×`**) | **`6.04–6.20 ms`** (**`2.15–2.30×`**, `S=76K` **`874 TF/s / 2.38×`**) | `64.4%` / **`97.4% (5.79 ms 屋顶线!)`** / `81.4%` | **`24.62 dB / 48.57 dB / 6.4e-4`** (`S=7800/8000/8192` 全 PASS `T4`) | **DONE / 极致速度冠军** |

---

## 4. 算子技术方案详述（已实现 + M5/M6 接手蓝图）

### 4.1 `xGen` 整网 950 DT 算子方案

1. **64-AIV 持久化 Triton 融合（`indexed_modulation_950.py`、`rope_950.py`）**：
   - 紧贴 950 DT 的 64 个 AIV 核启动固定 64-program 持久化 grid，消除数千小 block 的 Launch 气泡。
   - AdaLN/RMSNorm/GateResidual 采用 `TILE=2048`（针对 `H=5376` 仅 3 次列迭代，零 UB 溢出）；QK-RMSNorm + Partial-RoPE(96) 将 `D=128` 拆为 `[0:48] / [48:96] / [96:128]` 三个 100% 连续片并跨 56 头复用 `cos/sin`，无间接 gather DMA。
2. **零拷贝 SwiGLU 与 CANN 9.3 融合量化（`swiglu_950.py`）**：
   - Diffusers `SwiGLU` 为 `x0 * silu(x1)`，而 CANN `npu_swiglu` 为 `silu(x0) * x1`；在加载期一次性原地交换上游 `proj` 权重/scale/bias 的前后半区，推理零额外拷贝。
   - 在 `--matmul_quant mxfp8` 模式下改用 CANN 9.3 原生 `npu_swiglu_mx_quant(activate_left=False)`，将激活与 MXFP8 动态量化融为单算子（FFN 下投影单层达 `2.05×`）。
3. **原生 ND Microscaling GEMM（`quant_linear_950.py`）**：
   - 全程走 950 原生 ND 格式（彻底弃用 910B `FRACTAL_NZ`），封装 `npu_dynamic_mx_quant` 返回的 3D `(N, ceil(K/64), 2)` `E8M0` scale 排布；MXFP4 开启 `scale_alg=2, dst_type_max=7.25`（UOS），单层算子达 `3.70×` 且较 OCP 白赚 `+0.34 dB`。
4. **CANN 9.3 原生块稀疏 Attention（`attention_950.py` `npu950_block_sparse_attention`）**：
   - 按 `block_shape=[128, 128]` 对 Q/K 均值池化后计算粗打分，构造 `torch.int8` 三区联合掩码（**多模态前缀 `[text|ref|audio]` 全置 1 + 视频主对角带全置 1 + 其余区域 Top-K**），严格转置为 **`TND` 布局**送入 `torch_npu.npu_block_sparse_attention`（实测 `BNSD` 会零报错静默错算到 `11.9 dB`，`bool` 掩码报 `EZ0019`）。
5. **Triton Laser-VC-v6 量化 Attention（`vc_mxfp8_attention_950.py`）**：
   - 实现精确 `K-Smooth` (`K' = K - mean(K)`) + `V-Smooth` (`V' = V - mean(V)`，尾处理加回 `mean(V)`) + `tl.dot_scaled(e4m3)` / 7-bit 无符号 `P ∈ [0, 125]`（零 V-bias）。锁定 `BM=64` 规避 `triton-ascend 3.6.0` `BM=128 multibuffer` 硬件 scale 竞态。
   - **为什么转战 Ascend C**：Triton-Ascend 3.6.0 强制在 Cube 与 Vector 之间经片外 GM workspace 落盘（+4 ms/层）且核内转型慢，导致精度通关（1,000 层仅 `-0.017 dB`）但耗时落后 CANN BF16，必须用 Ascend C `1:2 MIX` Cube→UB 直通打穿！

### 4.2 单算子 Ascend C H3 Attention 架构与演进方案（`experimental/h3_attn_a5/`）

基于 `cannbot` `fa_class/wholeport` 面向 `dav-3510` 硬件深度裁剪与定制（编译期剥离 Causal / Dropout / PSE / Mask / RoPE 分支，专攻 H3 Dense BNSD `D=128`）：

1. **核心硬件数据流（`1:2 MIX` Cube→UB 零落盘）**：
   - 1 个 AIC（Cube）配 2 个 AIV（Vector0 负责 `M[0:64]`，Vector1 负责 `M[64:128]`）；
   - Cube BMM1 (`Q × K^T`) 结果经 **L0C → Fixpipe 直写 UB**（不落 GM！），AIV 做片上在线 Safe Softmax 并量化 `P`，回写 UB/L1 后由 Cube 执行 BMM2 (`P × V`) 经 Fixpipe 直写 UB 给 AIV 做在线 `O` 缩放累加。
2. **各阶段关键设计演进与源码差异清单**：
   - **M1（`kernels/m1_bf16/`）**：`BM=128, BN=128, D=128`，L0C 4-buff + `bmm2Write2Ub=true` + `wp_fa_host_cache`（消除 Host tiling 分配开销）。实证 BF16 不能用 `BN=256`（`128×256×2B = 64 KB` 爆 L0B Double-Buffer 单槽 `32 KB`）。
   - **M3（`kernels/m3_fp8/`，相对 M1 改动 7 个头文件）**：
     - 8-bit 下 `128×256×1B = 32 KB` 完美装入 L0B DB，开启 `BN=256`；
     - 修复 `regbase_matmul.h` 与 `wp_copyin_l1.h` 的 1-byte 分形步长（`C0=32`、转置 `mStep` 2 对齐、L1 32 行对齐、`DN P^T` `srcStride` 64 行对齐）；
     - 修复 `wp_block_vec_base.h` 漏传 `pScale`：将 `pScale=256.0f` 折入 `max0 -= ln(256)` 并在最终 `acc / sum` 严格约掉，零开销提升 `+7.33 dB`；叠加 `K/V-Smooth + H_128` 后 `D2 = 34.85 dB / PSNR 58.80 dB / Bias 1.11e-5`。
   - **M4.1（`kernels/m4_fp8_f16sm/` `mode=0/1`，相对 M3 新增/改动 5 个头文件）**：
     - `msprof` 显示 M3 被 FP32 Softmax AIV (`94.3% / 8.68 ms`) 卡死；
     - BMM1 Fixpipe 改为 **`QF322F16_PRE`**（单次 UB 传输 `128 KB → 64 KB` 且硬件免费融合 `deqScalar = dQ * dK * scale`），释放 64 KB UB 升级 `bmm2Buffers` 为 **Double-Buffer**；
     - 新增 `vf_softmax_dn_f16.h` 实现 100% 128 宽 `half` DN Softmax：`LoadAlign` → `Max(half)` → `Sub(half)` → 裸单指令 `Exp<half, PRECISION_1ULP_FTZ_TRUE>` → `Add(half)` → **1 步 `Cast<hifloat8_t, half>`**；
     - 发现 `HiFP8` 变长尾数特性：设 **`qmax=16, pScale=16`**（落入 3-bit 尾数黄金区而非 `32768` 的 1-bit 尾数区），精度反超 FP8 E4M3（`D1=31.45 dB`），**成功把 `aiv_vec` 从 `8.68 ms` 压至 `6.41 ms`（低于 Cube MAC `6.53 ms`，彻底打穿 Vector 墙！）**。
   - **M4.2（`kernels/m4_fp8_f16sm/` `mode=3`，`hif8_nz512`，当前 WIP `v4`）**：
     - M4.1 打穿 Vector 墙后，`msprof` 暴露 `aic_fixpipe = 85.0% (7.44 ms)` 成为唯一瓶颈（`CO2Layout::ROW_MAJOR` 在 `BN=256` 下需 L0C 读出 `192 KB` 并做 NZ→ND 转置，受 `dav-3510` L0C `~128 B/cyc` 读口锁死）；
     - 切换至 **`CO2Layout::NZ` + `BN=512`**（BMM1 原生 NZ→NZ 省转置；BMM2 在 L0C 内分两段 `256` 累加后再单次写回 UB，**BMM2 Fixpipe 与 Vec2 同步减半**；L1 总占 `480 KB ≤ 512 KB`，UB 总占 `232 KB ≤ 256 KB`），原型实测直接飙到 **`7.125 ms / 722.1 TF/s (1.765×)`**（Fixpipe 骤降至 `5.84 ms`，AIC MAC 冲至 `89.7%`）！
     - **`v4` 本地已完成全部 3 项修复，待接手人单次编译验证**：
       1. 用两段 `MatmulFull` L0C 累加替代 CANN `IterateBmm2Nz` 有 bug 的 `MatmulK`（修 `-1.37 dB` 精度错位）；
       2. `IterateBmm2Nz` 传 `mSize=s1A32` 并修复 `IterateBmm1Nz` 非 16 对齐尾块与 `m1Size==0`（修 `D3` `errcode 169`）；
       3. 把 `vf_softmax_nz512_f16.h` 拆分为两个精简 `__simd_vf__`（`ProcessVec1Nz512Pass1MaxVF` + `ProcessVec1Nz512Pass2ExpHif8VF`）并将尾块掩码移出 `__simd_vf__`，绕过 `ccec 9.3` W-reg 溢出生成非法指令 `02000586 <unknown>`（`errcode 330`）的编译器 bug。

### 4.3 下一步 M5 & M6 接手实现蓝图（基于实证 `dav-3510` ISA 边界）

> **开工前已实证的 `dav-3510` 4-bit 硬件边界**：
> 1. `dav-3510`（A5）**没有 `HiFP4`**（仅 A6 `9201/9202` 有），4-bit 仅支持 **`MXFP4_E2M1`** 与 **`MXFP4_E1M2`**；
> 2. A5 单条 `asc_mmad_mx` **不支持跨位宽混算**（`FP8×FP4` 为 A6 独占），混合精度必须放在 BMM1 与 BMM2 之间；
> 3. A5 MX 硬件指令为 `asc_copy_l12l0a_mx` / `asc_copy_l12l0b_mx` / `asc_mmad_mx`（见 CANN 9.3 `regbase` 头文件及 `vf_basic_block_*_mx.h`），`E8M0` scale 满足 `ScaleAddr = DataAddr / 16`（32 元素共享 1B scale，每 2 个 4-bit 元素占 1B）；
> 4. M0 实测推翻先验：**`P = MXFP4_E2M1` 全面优于 `P = MXFP4_E1M2`（`+0.70 ~ +1.26 dB`）**，因 Softmax 权重在 32-token 块内呈指数衰减，`E2M1` 具 `12×` 块内动态范围而 `E1M2` 仅 `7×` 易把长尾截零。

- **M5 蓝图：`MXFP4_E2M1 UOS` QK × `HiFP8` PV（在 M4.2 NZ-512 骨架上迭代）**：
  1. **预处理**（`O(S·D)`，可先用 PyTorch + `npu_dynamic_mx_quant(dst_type=float4_e2m1fn_x2, scale_alg=2, dst_type_max=7.25)`，后续融合为 64-AIV 算子）：对 Q/K 做 `K-Smooth + H_128` 后沿 `D` 维量化为 `MXFP4_E2M1` + `E8M0` scale；V 保持 `V-Smooth + Block-512 HiFP8 (qmax=16)`；
  2. **Cube BMM1**：复用 M4.2 `BN=512` 调度，将 BMM1 改为 `asc_copy_l12l0a_mx` + `asc_copy_l12l0b_mx` + `asc_mmad_mx`（4-bit 下 `128×256` 仅占 `16 KB` L0B，Cube MAC 算力再翻倍！）；
  3. **Fixpipe + AIV + Cube BMM2**：完全复用 M4.2 的 `CO2Layout::NZ + QF322F16_PRE` + 双 VF 128 宽 FP16 NZ-512 Softmax + `HiFP8` BMM2！
  4. **预期**：`[1,7,38000,128]` 冲至 **`~5.2–5.8 ms` (`~2.2–2.4×`)**，精度对标 M0 预扫 `D2 = 22.99 dB SQNR / 45.57 dB PSNR`。

- **M6 蓝图：`Dual MXFP4_E2M1` + 1-Block Prefix-FP8（冲刺 `~3.8–4.5 ms`）**：
  1. **双 4-bit 路径**：在 M5 基础上，V 沿 `S` 维（BMM2 归约轴）离线量化为 `MXFP4_E2M1 UOS` + `E8M0` scale；AIV Pass2 Softmax 输出改为在线 32-token 分块 `MXFP4_E2M1` 量化 + 打包（参考仓库内已有的 `third_party_fa/wholeport/vf/vf_basic_block_*_mx.h`），BMM2 改用 `asc_mmad_mx`；
  2. **1-Block Prefix-FP8 混精度保护**：仅对第 0 个 KV 块（`blk_idx == 0`，覆盖 `[text|ref]` attention sink，仅占 38K 序列 `0.67%` 算力）走 M4.2 `HiFP8` 支路，其余 99.3% 视频块全走 `Dual MXFP4_E2M1`；M0 预扫已验证此举仅用 `<1%` 算力即可将 `D2` 从 `21.70 dB` 暴拉 `+3.95 dB` 至 **`25.65 dB SQNR / 48.23 dB PSNR`**，直接过 `T4_DUAL_4B` 门禁！

---

## 5. 实验方案、验收标准与 950 DT 避坑清单

### 5.1 整网实验协议（`tools/h3_sp8/bench_950dt_random.py`）
- **配置锁死**：MiniMax-H3 Ref2VA 真实网络结构（50 层 DiT + 50 层 Qwen3-VL 文本塔 + Video/Audio VAE），`1344×768`，`124` 帧，`24 fps`，`SP=8`，`text_encoder_tp=8`，禁用 Cache 与 LiteVAE，固定单参考图（脚本自动生成 `ref01.png`）与 `seed=42`，`HCCL_DETERMINISTIC=true`。
- **计时协议**：`1 step` Warmup + `20 steps × 1` 正式计时；输出每阶段耗时（Text / RefVAE / Denoise / VideoVAE / AudioVAE）、每步 DiT 中位/均值/P90、`dist.all_reduce(MAX)` 8 卡峰值 HBM。
- **精度口径（关键避坑）**：**必须以编码前 float64 `video_latent` / `audio_latent` PSNR 与 CosSim 为准！** 不要看 `video_rgb` PSNR——Tiles VAE 内部会对随机权重生成的纯高频噪声做 H.264 `CRF=10` 压缩导致 `video_rgb` 出现伪掉精（`65 → 28 dB`），而编码前 Latent 逐位一致（`78.89 dB`）。

### 5.2 单算子实验协议与 6 维精度门禁（`experimental/h3_attn_a5/bench/`）
- **5 组对抗分布（`distributions.py`，`H=7, D=128`，非因果全稠密）**：
  - `D0`：标准 `N(0,1)` 高斯（基线与分块正确性）；
  - `D1`：5% 离群通道（带大直流偏置与 0.2% token 尖峰，`k_amax≈45, v_amax≈88`），专测 `K/V-Smooth + H_128`；
  - `D2`：多模态 `[text|ref|audio|video]`（前 8 token 吸收 25–45% Attention Sink + 视频低秩时空相关性）；
  - `D3`：非 128/256 对齐尾长（`S - 37`）且尾 padding 注入 `±1e4` / `-3.3e4` 毒药，验证 `PadLeak == 0.0`；
  - `D3_rect`：矩形 `S_q ≈ 0.895 × S_kv`（Reference KV 压缩场景）。
- **双真值 + 6 维门禁（`metrics.py`）**：相对 `Ref-FP32`（`chunked_fp32_attention_ref`）与 `Ref-BF16` 核算 `SQNR`、`minHead SQNR`（单头相对均值跌 `> 6 dB` 直接 **KILL**，防头 0 静默竞态）、`PSNR`、`Cos(mean/minH)`、`Bias Ratio`（`> 3e-3` **KILL**）、`P99.9/MaxErr`、`PadLeak`（`> 0` **KILL**）：

| Tier | 适用阶段 | SQNR 下限 | PSNR 下限 | Cos(mean / minH) | Bias 上限 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `T0_BF16` | M0 / M1 纯 BF16 | `≥ 48.0 dB` | `≥ 55.0 dB` | `0.99998 / 0.99995` | `≤ 2.0e-4` |
| `T1_8B_HALF` | 8-bit QK × BF16 PV | `≥ 40.0 dB` (物理上限 ~35 dB*) | `≥ 50.0 dB` | `0.99980 / 0.99950` | `≤ 3.0e-4` |
| `T2_DUAL_8B` | M3 / M4 双 8-bit | `≥ 34.0 dB` | `≥ 48.0 dB` | `0.99950 / 0.99900` | `≤ 5.0e-4` |
| `T3_4B_8B` | M5 4-bit QK × 8-bit PV | `≥ 26.0 dB` (物理上限 ~23 dB*) | `≥ 40.0 dB` | `0.99800 / 0.99600` | `≤ 1.0e-3` |
| `T4_DUAL_4B` | M6 双 4-bit + Prefix-FP8 | `≥ 22.0 dB` | `≥ 36.0 dB` | `0.99500 / 0.99200` | `≤ 1.5e-3` |

- **热均衡测速与 `msprof` 规范**：
  - 950 DT 单卡连续压测会触发 **~394W TDP 降频（`-13%` 算力：`12.65 ms → 14.65 ms`）**，因此**禁止跨时段对比冷/热延迟**，所有 A/B 测速必须使用 `test_m3_fp8.py` / `test_m4.py` 中的 **同循环交替计时（Interleaved Timing）** 与 CANN BF16 同温对拍；
  - 每个版本必跑 `bash bench/run_msprof.sh` 核对 `aic_mac_ratio`、`aic_fixpipe_ratio`、`aiv_vec_ratio`，以硬件管道实证定位下一瓶颈。

### 5.3 Ascend 950 DT 十大已踩坑速查（详见 `experimental/h3_attn_a5/logs/NO_GAIN_GRAVEYARD.md`）

1. **强制 ND，禁 `FRACTAL_NZ`**：950 DT 强设 `allow_internal_format=False`，强转 format 29 会导致 `F.linear` 崩溃。
2. **原生 BF16 SDPA 优于显式 `npu_fusion_attention`**：手切旧 `npu_fa` 整网反慢 `+49.7 ms/step`。
3. **`npu_swiglu_mx_quant` 仅限 MXFP8**：传 MXFP4 UOS 报 `ACL 561002`，4-bit 须回退权重置换 `npu_swiglu`。
4. **`npu_block_sparse_attention` 强制 `TND + torch.int8`**：传 `bool` 报 `EZ0019`，传 `BNSD` 零报错却静默错算到 `11.9 dB`。
5. **`triton-ascend 3.6.0` `tl.dot_scaled` `BM=128 + multibuffer=True` 静默竞态**：无 NaN 但 head 0 掉到 `33 dB`，必须降 `BM=64` 并避免单核混跑 `dot_scaled + fp8_pv`。
6. **`wholeport` DN FP8 默认 `pScale=1.0` 掉 `-7.33 dB`**：必须透传 `pScale=256`（FP8）或 `pScale=16`（HiFP8）。
7. **`HiFP8` 不可按 `qmax=32768` 线性缩放**：会落入 1-bit 尾数区掉 `-12 dB`，黄金区是 `qmax=16, pScale=16`。
8. **`dav-3510` Fixpipe `dualDstCtl != 0` 禁开 `quantPre != NoQuant` (`errcode 169`)**：且拆成 2 次 `QF322F32_PRE` 串行发 FP32 反慢 `2.93 ms`；仅减半字节的 **`QF322F16_PRE`** 或 **`CO2Layout::NZ + BN=512`** 才正收益。
9. **`ccec 9.3` 大 `__simd_vf__` W-reg 溢出生成非法指令 `02000586 <unknown>` (`errcode 330`)**：必须拆小 VF，且每次编译后执行 `llvm-objdump -d device.o | grep -c "<unknown>"` 验 0。
10. **PyTorch 2.13 + HCCL 兼容**：`get_device_capability()` 返回 `None` 须兜底 `(8,0)`；`HCCL_NPU_SOCKET_PORT_RANGE=auto` 会触发双 UB 域 `EI0006`，均已在 `runtime_env.py` 自动防护。

---

## 6. 接手人立即执行清单（Next Steps）

1. **【单算子全系已收官 · 1 分钟复现验证】**：
   - `M4.2` (`34.62 dB, 7.05 ms`)、`M5.3c` (`27.18 dB, 6.66 ms`)、`M6 v9f` (`24.62 dB, 5.95–6.19 ms, 874 TF/s @ 76K`) 与 `M6 v7` (`25.41 dB, 6.98 ms`) 全部在 `Ascend950DT_9582` 实机通过 `S=8192/7800/8000` 全尾块签收（`PadLeak=0.0, unknown=0`）。
   - 复现命令：
     ```bash
     cd experimental/h3_attn_a5
     (cd kernels/m5_mxfp4_qk   && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)
     (cd kernels/m6_dual_mxfp4 && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)
     ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m6_dual_mxfp4/test_m6.py --acc --acc-S 8192
     ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m6_dual_mxfp4/test_m6.py --bench --dist D2
     ```
2. **【Day 1–2】将 `M4.2` / `M5.3c` / `M6 v9f` 接入 `xGen` / `vLLM-Omni` 整网端到端验证**：
   - 通过 `--atten npu_fa` + `XGEN_950_FA_MODE=h3_hif8_nz512 | h3_m5_mxfp4_qk | h3_m6_dual_mxfp4` 实测 8 卡 SP=8 端到端延迟与 Latent PSNR；
   - 将当前 Python 侧 `O(S·D)` 的 `K/V-Smooth + H_128 + perm32/64 + Quant` 融合为单个 64-AIV Triton/Ascend C 预处理核，消除主干调度开销。
3. **【真实权重到位后】实权画质与精度签核**：
   - 去掉 `XGEN_H3_RANDOM_WEIGHTS_SEED`，用真实 MiniMax-H3 checkpoint 复核 `S2_3_mxfp4_uos`、`S3_2_bsa_sp50/70` 与 `M4.2 / M5.3c / M6 v9f` 的真实视频/音频主客观画质。
