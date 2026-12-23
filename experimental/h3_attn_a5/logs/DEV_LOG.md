# MiniMax-H3 Ascend 950 DT 单算子 Attention 工程实验日志（DEV_LOG）

> **原则**：纯单算子突破（零整网依赖），以纯 BF16 为起点，沿 `QK / PV / Softmax` 三轴单变量渐进降精度；每做一次改动当场落盘 7 段式记录。

---

## 环境与硬件基线锁死
- **实验节点**：Ascend 950 DT 单卡独享 `/dev/davinci0`（镜像 `mallm/dsv41-native:0.35rc-a5`，其余 7 卡未挂载）
- **硬件**：`Ascend950DT_9582`（Atlas A5 / `dav-3510`，32 AIC / 64 AIV，L1=512KB，L0C=256KB，HBM=96GB，TDP~394W）
- **软件栈**：CANN `9.3.0.P253`（`bisheng` / `ccec` / `msprof` / `ptoas`），`torch 2.13.0` + `torch_npu 2.13.0.post1+dev20261216`

---

## EXP-M0-01：CANN 9.3.0.P253 原生 BF16 基线 + `msprof` 流水拆解（2026-12-23）
1. **单变量假设**：建立 H3 纯 BF16 `npu_fusion_attention` 单算子精度与性能锚点，并通过 `msprof` 拆解 AIC/AIV 瓶颈。
2. **改动摘要**：搭建 `bench/{distributions.py, metrics.py, bench_runner.py, run_msprof.sh}`，测试 4 档 Shape + `D0–D3` 分布。
3. **复现命令**：
   - `python3 bench/bench_runner.py --impl cann_bf16 --exp-id EXP-M0-01 --stage M0 --shapes 16384,38000,49152,76000 --acc-s 8192`
   - `bash bench/run_msprof.sh EXP-M0-01 /tmp/msprof_m0 python3 bench/bench_runner.py --impl cann_bf16 --only-shape 38000 --warmup 2 --iters 4`
4. **单算子精度结果（`S=8192, H=7, D=128`, vs `Ref-FP32`）**：
   - `D0`: SQNR `52.82 dB` (minH `52.59`), PSNR `73.57 dB`, Cos `0.999997`, Bias `2.03e-6`, PadLeak `0.0` -> **PASS**
   - `D1`: SQNR `56.66 dB` (minH `55.15`), PSNR `82.60 dB`, Cos `0.999999`, Bias `5.63e-7`, PadLeak `0.0` -> **PASS**
   - `D2`: SQNR `55.63 dB` (minH `54.28`), PSNR `73.64 dB`, Cos `0.999999`, Bias `1.30e-6`, PadLeak `0.0` -> **PASS**
   - `D3` & `D3_rect`: SQNR `55.69 / 55.52 dB`, PadLeak `0.0` -> **PASS**
5. **耗时与 `msprof` 流水拆解**：
   - 短突发（`msprof` 6 iters @ `[1,7,38000,128]`）：**`12.647 ms` (`409.2 TFLOP/s`, BF16-MFU `86.7%`)**
   - `msprof` 硬件管道占比（`aclnnFlashAttentionScoreV4`）：
     - **`aic_mac_ratio = 0.988`**（Cube MAC 吃满 98.8%！）
     - **`aic_fixpipe_ratio = 0.953`**（Cube→UB Fixpipe 95.3%！）
     - `aic_mte1_ratio = 0.657`, `aic_mte2_ratio = 0.872`
     - **`aiv_vec_ratio = 0.863`**（**极关键发现：即使在 BF16 下，Vector Softmax 已经烧掉 `12.65 × 0.863 ≈ 10.9 ms`！**）
     - `aiv_mte3_ratio = 0.417`
   - 连续长压测（15 iters 连跑 4 档 Shape）：`16384 -> 2.374 ms (405.2 TFLOP/s)`，`38000 -> 14.649 ms (353.3 TFLOP/s)`，`49152 -> 24.187 ms (358.0 TFLOP/s)`，`76000 -> 58.223 ms (355.5 TFLOP/s)`。
6. **物理归因（两条重磅硬件洞察）**：
   - **洞察 1（Vector 墙实证）**：CANN BF16 的 FP32 Softmax 已经让 64 个 AIV 满载 86.3%（约 `10.9 ms`）。这意味着如果后续只降 `QK/PV` 到 8-bit/4-bit 而不降 Softmax 精度，整算子会死锁在 `~10.9 ms` 完全无法发挥低比特 Cube 2×/4× 算力！
   - **洞察 2（TDP 功耗稳态降频）**：连续高载跑 15 轮以上触发 ~394W 稳态降频（`408 -> 355 TFLOP/s`，约 -13%）；后续任何 A/B 对比必须在相同预热/冷却条件下跑，避免温控误判！
7. **裁决**：**BASELINE LOCKED**。

---

## EXP-M0-02：21 组三轴低比特精度导航预扫 + 真机 `npu_dynamic_mx_quant` 核验（2026-12-23）
1. **单变量假设**：在写重型 Ascend C 之前，用 bit-exact 950 DT Block-32 E8M0 模拟器在 `D0/D1/D2` (`S=4096, H=7, D=128`) 一次性摸清 `QK × Softmax × PV` 全组合的 `SQNR / PSNR / Bias` 上限。
2. **改动摘要**：校准 `D1`（符合 H3 QK-RMSNorm 能量界限，`k_amax=45.2, v_amax=88.5, logit_std=4.76`）与 `D2`（多模态 Sink + 视频相关性），验证 `torch_npu.npu_dynamic_mx_quant` 原生支持 `mxfp8_e4m3 / mxfp4_e2m1 / mxfp4_e1m2` 三种硬件输出格式。
3. **复现命令**：`python3 bench/prescan_lowbit.py --S 4096 --H 7 --D 128 --device npu:0`
4. **核心精度结果摘要（vs `Ref-FP32`）**：
   - **Pure BF16 + FP16 Softmax + Lazy Rescale (`A0 → A1 → A2`)**：`D1: 53.56 → 53.49 dB`、`D2: 54.51 → 54.31 dB`（PSNR `76.89 dB`）→ **几乎零损（-0.2 dB）！**
   - **8-bit QK (`B0 → B1 → B2`)**：Raw `D1=27.25 dB` → `+K-Smooth 29.26 dB` → **`+H_128 34.01 dB (+6.76 dB!)`**，`D2=34.78 dB (PSNR 57.37 dB, Bias 2.22e-6)`！
   - **Dual 8-bit (`C1 → C2 → C3`)**：`C2 (MXFP8 + K/V-Smooth + H_128)` `D1=33.42 / D2=33.44 dB`；**`C3 (MXFP8 QK + INT8-PV7)` `D1=33.93 / D2=34.38 dB (PSNR 56.96 dB)`**（领先 MXFP8-PV `+0.94 dB`，且配合 `FP16 Softmax` 后 `f16→int8` 仅需 1 条指令！）。
   - **Softmax 降精度 (`C2 → D1 → D2 → D3`)**：`FP32 SM (33.42/33.44)` → `FP16 Full + Lazy (33.41/33.45)` → **`0.00 dB` 损失！**
   - **4-bit QK × 8-bit PV (`E0 → E1 → E2 → E3`)**：Raw `D1=15.80 dB` → `+K-Smooth 16.49` → `+H_32 20.28` → **`+H_128 + UOS(7.25) 21.89 / 22.99 dB (PSNR 45.57 dB)` (+6.09 dB!)**。
   - **Dual 4-bit (`F0 / F1 / F2a / F2b / F3`)**：
     - 实测推翻先验假设：**`P=E2M1` 优于 `P=E1M2` `+0.70~+1.26 dB`**（`F0 D2=21.70` vs `F1 D2=21.00`；`F2a D2=25.65` vs `F2b D2=24.90`）！原因是 Softmax 概率在 32-token 块内呈指数衰减，`E2M1` 拥有 `12×` 块内动态范围（`0.5..6.0`），而 `E1M2` 仅有 `7×`（`0.25..1.75`）容易把长尾权重截零。
     - **1-Block Prefix-FP8（仅 1 个 BN=256 块，占 38K 算力 `0.67%`）**：把 Dual MXFP4 的 `D2` 从 `21.70 dB` 暴拉到 **`25.65 dB SQNR / 48.23 dB PSNR` (+3.95 dB)**，直接通过 Tier 4 门禁！
5. **工程路线修正（立刻生效）**：
   - M2–M6 的 `QK` 预处理全部升级为 **`K-Smooth + H_128`（7 级寄存器蝶形）** 而非 `H_32`；
   - M3/M4 重点同时实现并实测 **`FP16 Softmax` + `1-step f16→fp8` vs `1-step f16→int8 (PV7)`**；
   - M6 Dual MXFP4 锁定 **`P=E2M1 × V=E2M1` + 1-Block Prefix-FP8 混精度**（弃用 `P=E1M2`）。
6. **裁决**：**KEEP（M0 验收完成，进入 M1 Pure BF16 Ascend C 骨架构建）**。

---

## EXP-M1-01：纯 BF16 起点 `h3_fa_bf16`（Ascend C `dav-3510` 1:2 MIX Cube→UB + `wp_fa_host_cache`）（2026-12-23）
1. **单变量假设**：基于 `cannbot` `fa_class/wholeport` 裁剪出 H3 专用纯 Dense BNSD `D=128` 模板（编译期移除 Causal/Dropout/PSE/Mask/RoPE，打开 `1:2 MIX`、`L0C=256KB 4-buff`、`bmm2Write2Ub=true`、`wp_fa_host_cache`），验证能否在纯 BF16 起点即持平并反超 CANN `9.3.0.P253` 原生 `FlashAttentionScoreV4` (`12.647 ms`)。
2. **改动摘要**：
   - 新增 [h3_fa_bf16_kernel.cpp](../kernels/m1_bf16/h3_fa_bf16_kernel.cpp)、[pybind11.cpp](../kernels/m1_bf16/pybind11.cpp)、[CMakeLists.txt](../kernels/m1_bf16/CMakeLists.txt)、[test_m1_bf16.py](../kernels/m1_bf16/test_m1_bf16.py)；
   - 编译坑修复：Device 头文件需先 `#include "kernel_operator.h"` 且用 `#ifdef __CCE_AICORE__` 隔离 Host stub 编译；
   - 对比 `mode=0 (S2=128, HIGH_PRECISION)`、`mode=1 (S2=128, HIGH_PERFORMANCE)`、`mode=2 (S2=256)`。
3. **复现命令**：
   - `cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16`
   - `python3 kernels/m1_bf16/test_m1_bf16.py --modes 0,1 --cores 32 --acc-s 8192`
   - `bash bench/run_msprof.sh EXP-M1-01 /tmp/msprof_m1 python3 kernels/m1_bf16/test_m1_bf16.py --only-mode 0 --cores 32 --warmup 2 --iters 4`
4. **单算子精度结果（`S=8192, H=7, D=128`）**：
   - `M1_s128_hp` & `M1_s128_pf`：**10/10 全 PASS**，且与 CANN BF16 **位级完全一致（`vsBF16 SQNR = 240.00 dB`）**！
   - `D0`: `52.82 dB` | `D1`: `55.55 dB (PSNR 82.18)` | `D2`: `55.45 dB (PSNR 79.40, Bias 3.09e-7)` | `D3 / D3_rect`: `55.33 / 55.36 dB, PadLeak=0.0`。
   - `M1_s256_hp (BF16)`：**失败（L0A/L0B 越界 507015）**——BF16 `128×256×2B = 64KB` 超出 L0B Double-Buffer 单槽 `32KB` 上限（记入 `NO_GAIN_GRAVEYARD.md`；`S2=256` 仅在 8-bit/4-bit 下可塞进 L0B DB！）。
5. **耗时与 `msprof` 流水拆解**：
   - **`S=16384`**：CANN BF16 `2.351 ms (409.2 TFLOP/s)` → **M1 `2.320 ms (414.7 TFLOP/s, 1.013× 反超 CANN!)`**；
   - **`S=38000` (`msprof` 6-iter 突发)**：CANN BF16 `12.647 ms (409.2 TFLOP/s)` → **M1 `12.457 ms (415.5 TFLOP/s, 1.015× 反超 CANN!)`**；
   - **`msprof` 管道占比**：**`aic_mac_ratio = 98.9%`**、`aic_fixpipe_ratio = 95.2%`、`aic_mte2_ratio = 88.6%`、**`aiv_vec_ratio = 85.8%`**、`aiv_mte3_ratio = 41.5%`。
6. **物理归因**：
   - 我们的自研 M1 BF16 骨架已把 950 DT Cube MAC 打到 **98.9%**、以 `12.457 ms` 反超华为原生 CANN `12.647 ms`；
   - 在 BF16 下已逼近物理极限（纯 Cube 下限 `10.97 ms`，实际达成 `12.46 ms` = `88.1%` 整机有效算力），**继续提速的唯一路径是向低比特 Cube (8-bit/4-bit) + 低精度 FP16 Softmax 进发！**
7. **裁决**：**KEEP（M1 验收通过！推进 M2/M3/M4 8-bit + FP16 Softmax 突破）**。


---

## [2026-12-23] M3 (Stage B/C): Dual 8-Bit FP8 E4M3 / HiFP8 1:2 MIX Cube→UB DN（`Ascend950DT_9582`）

在单卡 `Ascend950DT_9582`（`/dev/davinci0`，CANN `9.3.0`，验证 M1 BF16 `240.00 dB` 比特等价且 `S=16384` `2.323 ms` vs CANN `2.346 ms`）上推进 M3。

### M3 核心改动 (`kernels/m3_fp8/`)
1. 修复 `regbase_matmul.h` 与 `wp_copyin_l1.h` 的 1-byte (`sizeof(T)==1`) 分形步长：`C0=32` (`GetBlockNum=(n+31)>>5`)、转置 `mStep` 2 对齐、L1 32 行对齐与 `DN P^T` 64 行 `srcStride` 对齐，并通过 `D3_pad_poison` / `D3_rect` 奇尾块实测验证 `PadLeak=0.0`。
2. 修复 `wp_block_vec_base.h` 漏传 `pScale` 问题，将 `pScale=256.0f` 折入 `max0 -= ln(256)` 并在 `acc / sum` 严格约掉，零开销提升 FP8 概率动态范围 +8 档指数。
3. 实现并背靠背对比 3 个 8-bit 变体：`mode=0` (`fp8_dn_base`, `dualDstCtl=2`), `mode=1` (`fp8_dn_fixdeq`, `2× subBlockId QF322F32_PRE`), `mode=2` (`hif8_dn_fixdeq`)。

### 实测结果（`S=8192` 精度 + 热一致交替测速 + `msprof`）
- **精度突破 (`S=8192`, vs Ref-FP32)**：
  - Raw FP8 `pScale=1.0` (`EXP-M3-01`): `D1=23.91 dB`, `D2=27.05 dB (PSNR 51.00 dB, Bias 1.07e-3)` → **KILL**
  - Raw FP8 `pScale=256.0`: `D1=27.07 dB (+3.16 dB)`, `D2=34.38 dB (+7.33 dB, PSNR 58.33 dB, Bias 6.37e-5)` → **PASS**
  - **Calib (`K/V-Smooth + H_128`) + FP8 `pScale=256.0` (`EXP-M3-02`)**: `D1=31.27 dB (+7.36 dB, PSNR 57.91 dB)`, **`D2=34.85 dB (minH=34.33, PSNR 58.80 dB, Cos=0.999838, Bias=1.11e-5)`**, `D3=34.66 dB (PadLeak=0.0)`, `D3_rect=34.54 dB` → **D2/D3/D3_rect 全过 `T2_DUAL_8B`！**
- **性能实测 (`EXP-M3-02`, 32 AIC / 64 AIV)**：
  - `S=16384`: **`1.686 ms` (`570.5 TF/s`)** vs CANN `2.346 ms` (**`1.391×`**)
  - `S=38000` (`msprof` 突发): **`9.207 ms` (`562.1 TF/s`)** vs CANN `12.647 ms` (**`1.374×`**)
  - `S=38000` (热一致交替): **`10.205 ms` (`507.2 TF/s`)** vs CANN `14.934 ms` (**`1.463×`**)
  - `S=49152` (热一致交替): **`17.786 ms` (`486.8 TF/s`)** vs CANN `24.814 ms` (**`1.395×`**)
  - `S=76000` (热一致交替): **`43.010 ms` (`481.3 TF/s`)** vs CANN `58.934 ms` (**`1.370×`**)
- **`msprof` 瓶颈实锤 (`S=38000`)**：
  - `mode=0` (`9.207 ms`): **`aic_mac_ratio=0.744` (6.85 ms)**, **`aic_fixpipe_ratio=0.903` (8.31 ms)**, **`aiv_vec_ratio=0.943` (8.68 ms)** → **明确被 FP32 Softmax AIV (94.3%) 与 FP32 Fixpipe (90.3%) 双重卡死！**
  - `mode=1` (`12.133 ms`, **REVERT**): 虽将 AIV 从 `8.68 ms` 压至 `7.40 ms` (`-1.28 ms`)，但 `2× subBlockId` 串行 FP32 Fixpipe 恶化至 `11.33 ms` (`93.4%`)。
- **下一步（M4 Stage D）**：切换 BMM1 Fixpipe 为 **`QF322F16_PRE`**（载荷减半 `128KB → 64KB` 且免费融合 `deqScalar`）+ 128 宽 **`FP16` DN Softmax** + **`bmm2Buffers` 双缓冲**，目标同时打穿 Vector 墙与 Fixpipe 墙，将 `S=38000` 压至 **`~6.8–7.2 ms` (`~1.8×+`)**！


## 2026-12-23 | M4.1 & M4.2 — 128 宽 FP16 Softmax 打穿 Vector 墙 + NZ-512 打穿 Fixpipe 墙（`Ascend950DT_9582`）

### EXP-M4-01 & EXP-M4-02：自定义 128 宽 FP16 DN Softmax + `QF322F16_PRE` + `bmm2Buffers` 双缓冲（`KEEP`）
- **改动**：
  1. 新建 [vf_softmax_dn_f16.h](../kernels/m4_fp8_f16sm/third_party_fa/wholeport/vf/vf_softmax_dn_f16.h)：
     - **`M4_hif8_f16sm`** (`mode=0`): 100% 128 宽 `half` Softmax（`LoadAlign` + `Max` + `Sub` + 单指令裸 `vexp(half, PRECISION_1ULP_FTZ_TRUE)` + `Add(half)` + 1 步 `Cast<hifloat8_t, half>` + `Or` + `Gather` + 4 行连续存储），`qmax=16, pScale=16`；
     - **`M4_fp8_f16sm`** (`mode=1`): 128 宽 `half` Max + `ExpSub<float, half>`（0 次 `Muls`）+ `Cast<fp8_e4m3fn_t, float>` + 4 行连续存储，`qmax=448, pScale=256`。
  2. Cube `IterateBmm1Dn` 切换 `QF322F16_PRE`（BMM1 UB 减半 `128KB → 64KB`，`deScaleQ` 提至 `s2LoopCount==0` 外提），释放的 64KB UB 升级 `bmm2Buffers` 为 **Double-Buffer**。
- **单算子精度 (`S=8192`, `Calib = K/V-Smooth + H_128`, vs `Ref-FP32`)**：
  - `M4_hif8_f16sm` (`qmax=16, pS=16`): `D1=31.45 dB (PSNR 58.09 dB，反超 FP8 E4M3!)`、`D2=34.62 dB (minH 33.47, PSNR 58.57 dB, Cos 0.999828, Bias 1.31e-4)`、`D3=35.01 dB (PadLeak=0.0)`、`D3_rect=34.65 dB` → **`D2/D3/D3_rect` 全部 PASS `T2_DUAL_8B`**（相比 FP32 Softmax 损失仅 `0.19 dB`）。
  - `M4_fp8_f16sm` (`qmax=448, pS=256`): `D2=34.81 dB (minH 34.29, PSNR 58.76 dB, Bias 7.44e-6)`、`D3=34.61 dB (PadLeak=0.0)`、`D3_rect=34.55 dB` → **近乎无损 (`-0.04 dB`) 全部 PASS `T2_DUAL_8B`**。
- **实测性能 & `msprof` (`[1,7,38000,128]`)**：
  - `M4_hif8_f16sm`: 冷突发 **`8.750 ms` (`591.5 TF/s`, `1.445×` vs CANN `12.647 ms`)**；热均衡交替 **`9.949 ms` vs CANN `14.617 ms` (`1.469×`)**；`S=16384` `1.650 ms` (`583.1 TF/s`, `1.451×`)；`S=49152` `16.635 ms` (`1.472×`)；`S=76000` `39.781 ms` (`1.470×`)。
  - `msprof` 流水线解剖：**`aiv_vec` 从 `8.68 ms (94.3%)` 暴跌至 `6.41 ms (73.2%)`（已低于 Cube MAC `6.53 ms`！Vector 墙彻底打穿！）**；但 **`aic_fixpipe` 仍占 `85.0%` (`7.44 ms`)**，成为唯一瓶颈！

### 关键架构发现（`dav-3510` Fixpipe 物理定律）与 EXP-M4-03 (`HiFP8 NZ-512` 突破 `7.125 ms / 722 TF/s`!)
- **物理诊断**：
  - 在 `BM=128, BN=256, D=128` 的 `CO2Layout::ROW_MAJOR` (`nz2nd`) 路径下，每个 tile 需从 L0C 读出 `128KB (BMM1) + 64KB (BMM2) = 192KB` FP32 累加结果；受 `dav-3510` L0C 读口（`~128 B/cycle`）与 NZ→ND 转置制约，Fixpipe 耗时高达 `7.44 ms`（高于 FP8 Cube MAC `6.53 ms`，更会锁死 M5/M6 4-bit Cube！）。
  - 切换到 **`CO2Layout::NZ` (`nz2nd=false`) + `BN=512` (`BMM2` 在 L0C 内连续累加 2×256 块后仅写回 1 次 UB，BMM2 Fixpipe 与 Vec2 同步减半！)**，L1 总计 `480 KB <= 512 KB`、UB 总计 `232 KB <= 256 KB` 恰好严丝合缝！
- **`EXP-M4-03-PRE` 实测（`mode=3`, `hif8_nz512`）**：
  - `S=16384`: **`1.344 ms` (`716.1 TF/s`, `1.767×` vs CANN `2.374 ms`)**！
  - `S=37888` (`msprof` 冷突发): **`7.125 ms` (`722.1 TF/s`, `1.765×` vs CANN)** — **`aic_mac = 89.7% (6.39 ms)`、`aic_fixpipe = 81.9% (5.84 ms，骤降 1.60 ms！)`、`aiv_vec = 89.3% (6.36 ms)`**，热均衡交替 **`8.788 ms` vs CANN `14.675 ms` (`1.670×`)**！
- **精度与尾块修复进展（代码已写完，待跳板机恢复后单次编译验收）**：
  1. 定位并修复原 CANN `IterateBmm2Nz` `MatmulBase` (`L1Boffset`/`srcStride` 错位 + 缺 `MTE1_M`) 导致的 `-1.37 dB` 精度 bug → 改为双块 `MatmulFull` L0C 累加 + `mSize=s1A32` 对齐 `V0/V1` 切分；
  2. 修复 `IterateBmm1Nz` 非 16 对齐尾块 (`D3` `S=8155`) 的 `errcode 169`；
  3. 用 `llvm-objdump` 抓到 `ccec 9.3` 在单个大 VF 内生成非法指令 `02000586 <unknown>` (`errcode 330`) 的编译器 bug，已把 [vf_softmax_nz512_f16.h](../kernels/m4_fp8_f16sm/third_party_fa/wholeport/vf/vf_softmax_nz512_f16.h) 拆为精简 Pass1/Pass2 双 VF 并将尾块掩码移至 VF 外。
- **M4.2 v4 全量签收（21 号机卡 0，CANN 9.3.0.P253）**：
  - **指令审计**：AIC / AIV `device.o` 均 **`unknown=0`**，无非法 opcode。
  - **全尾块精度签收（`D2/D3/D3_rect` 全 PASS）**：
    - `S=8192`（`%512=0`）：`D2 = 34.62 dB (minH 33.47, PSNR 58.57 dB, Cos 0.999828, PadLeak=0.0)`，`D3 = 35.01 dB`，`D3_rect = 34.65 dB`（与 M4.1 完全一致）。
    - `S=7800`（`%512=120 <= 256`）：`D2 = 34.51 dB`，`D3 = 34.45 dB`，`D3_rect = 34.70 dB`，`PadLeak = 0.0`。
    - `S=8000`（`%512=320 > 256`）：`D2 = 35.04 dB`，`D3 = 34.51 dB`，`D3_rect = 34.55 dB`，`PadLeak = 0.0`。
    - `S=38000`（`%512=112`，H3 真实长度）：`M4.2 vs M4.1 = 58.14 dB SQNR / Cos 0.999999`（与 M4.1 数值等价）。
  - **性能与 `msprof` 实测（正式突破 730 TF/s 并进入 8-bit AIC MAC 算力瓶颈！）**：
    - **Burst (`msprof`, `S=38000`)**：**`7.052 ms`**（**`733.9 TF/s`**，相对 CANN BF16 `12.647 ms` 加速 **`1.793×`**）；流水占比 **`aic_mac=89.3% (6.30 ms)`**、`aic_fixpipe=83.3% (5.87 ms)`、`aiv_vec=81.5% (5.75 ms)`、`aic_mte2=72.0%` —— 8-bit AIC MAC 已正式成为第一瓶颈！
    - **热平衡交替对比（15 iter）**：`S=16384` `1.354 ms` (`1.813×`, `710.7 TF/s`)；`S=38000` **`8.364 ms`** (`1.748×`, `618.7 TF/s`)；`S=49152` `14.137 ms` (`1.744×`)；`S=76000` `33.586 ms` (`1.775×`)。
  - **瓶颈判定与下一步（M5 / M6）**：8-bit 算力天花板已打满（`aic_mac=89.3%`），下一步唯一能继续把 `7.05 ms` 往下压的路径是 **M5 (`MXFP4_E2M1 UOS QK × HiFP8 PV`)** → **M6 (`Dual MXFP4_E2M1 + 1-Block Prefix-FP8`)**，把 Cube MAC 周期砍半，同时关注 Fixpipe（`5.87 ms`）与 AIV（`5.75 ms`）是否成为次级墙。

---

## 2026-12-23 | M5.2 / M5.3 与 M6 Dual-MXFP4 突破硅片 Fixpipe 屋顶线（4-NPU 并行实证，`Ascend950DT_9582`）

在 4 卡隔离容器（`/dev/davinci0..3`，其余 4 卡 0 占用，CANN `9.3.0.P253`）上开展 4-NPU 并行消融，历时 7 轮将单算子 H3 Attention 推至 **`5.945 ms` (`870.6 TF/s`, `97.4%` Cube Fixpipe 屋顶线，热稳态 `S=76000` 达 `874.0 TF/s` / `2.38×` CANN BF16)**。

### EXP-M5-02 & EXP-M5-03c：`M5.3c`（`MXFP4_E2M1 UOS QK × HiFP8 PV + 1-Block Prefix-HiFP8 + Zero-VSELR + 1-Word Speculative 1-Pass`）（`KEEP` — 高精度 4b×8b 冠军）
1. **核心改动（`kernels/m5_mxfp4_qk/`，默认 `H3_M5_MODE=3`）**：
   - **1-Block Prefix-HiFP8 (`blk_idx == 0`)**：仅前 512 列（`<1.4%` 算力）走 HiFP8 保护多模态 Attention Sink，`D2` SQNR 由 `23.20 dB` 暴涨 **`+3.98 dB` → `27.18 dB` / `PSNR 51.13 dB`**，正式一举通过 `T3_4B_8B (≥ 26 dB)` 门禁！
   - **BMM2 `QF322BF16_PRE` + 独立 `32 KB` `m5POutBuf`**：将 `bmm2Buffers` 减半至 `32 KB`，腾出 UB 给 `m5POutBuf`，在 `PIPE_V` 结束后立刻调 `bmm1ResBuf.SetCrossCore()`（早于 `1.59 ms` MTE3 UB→L1）。
   - **离线 32 列 `V` 置换删 `VSELR.b8`**：对全部完整 32 行块按 `[0,16, 1,17, ..., 15,31]` 离线置换 `V`，匹配 `Cast<hif8, half, ZERO|ONE>` 原始位序，完整条带零 `Gather`（非 32 对齐尾条带保留 `Gather`），**精度 `0.000 dB` 无损**。
   - **1-Word `uint64_t` Speculative Zero-Pass-1 Softmax**：`blk >= 1` 跳过 Pass-1 Max 直接以 `m_old` 单趟算 `exp(x - m_old)`，VF 内 `ReduceDataBlock<MAX>` 将 64 行 `sum_h` 压缩为 1 个 `uint64_t`（4 half）供 `PIPE_S` 单次读取检查 `>= 0x6C00 (4096.0)`；极少数溢出块直接从完好 `srcUb` 触发精确 Pass-1+2 回退。
2. **全尾块精度签收（`T3_4B_8B` 全 PASS，`PadLeak = 0.0`）**：
   - `S=8192`: `D2 = 27.18 dB (minH 25.97, PSNR 51.13 dB, Cos 0.999192, Bias 4.75e-4)`，`D3 = 27.16 dB`，`D3_rect = 27.07 dB`（相对精确 Pass-1+2 `M5.2` 仅 `0.00 dB` 差异！）。
   - `S=7800` (`%512=120`): `D2 = 27.30 dB`，`D3 = 26.89 dB`，`D3_rect = 27.07 dB`，`PadLeak = 0.0`。
   - `S=8000` (`%512=320`): `D2 = 27.29 dB`，`D3 = 26.80 dB`，`D3_rect = 27.67 dB`，`PadLeak = 0.0`。
3. **单卡冷突发 `msprof` 与热均衡交替性能**：
   - **`S=38000` (`D0` / 真实 `D2`)**：**`6.655 ms (777.6 TF/s)` / `6.679 ms (774.8 TF/s)`**（`D2` 仅 `+0.024 ms`，回退率 `<1%`！`aic_mac=5.05 ms`, `aic_fix=5.65 ms (84.9%)`, `aiv_vec=4.80–4.86 ms`）。
   - **热均衡交替 (`D0` / `D2`)**：`S=16384` `1.256 / 1.263 ms` (`1.90×`)；`S=38000` `7.166 / 6.780 ms` (**`1.94–1.96×`** vs BF16, **`+9.4–12.0%`** vs M4.2)；`S=49152` `11.689 / 11.339 ms` (**`2.00–2.01×`**)；`S=76000` `27.885 / 26.722 ms` (**`2.02–2.05×`**)。

---

### EXP-M6-00 → EXP-M6-09f：`M6` Dual `MXFP4_E2M1` + 1-Block Prefix-HiFP8 演进与硅片屋顶线突破（`KEEP` — 极致速度冠军）
1. **关键 Bug 修复与 4-NPU 迭代路径（`kernels/m6_dual_mxfp4/`）**：
   - **修 3 个致命 Bug**：`UpdateMask` 独立长度变量、`Gather` 替代 64× `LocalMemBar`（`19.82 → 13.82 ms`）、`bmm1ResBuf.SetCrossCore()` (`PIPE_V`) 修复 `SetCrossCore<true>()` (`PIPE_MTE3`) 引发的多 Q-tile `NaN / PadLeak` 竞态（`D2` 一举跳到 `26.56 dB / PadLeak=0.0`）。
   - **`v0 (13.82 ms, 26.56 dB)` → `v3 (11.89 ms, 26.06 dB)` → `v1 (7.234 ms, 25.36 dB)`**：用 **Pass-1 Shift-Fused Zero-Mul**（`shift = m_new + k·ln2`，Pass-2 直接算 `exp(x - shift)` 等价除以 `2^k`）把内循环压至 29 ops/chunk（0 `VMUL`、0 `VCGMAX`），单步暴降 **`-6.58 ms`**！
   - **`v4/v5`（Schraudolph-BF16 `7.287 ms`, `25.34 dB`）与 `v6`（2× ILP `7.296 ms`, `25.41 dB`）**：实证 `dav-3510` `VEXP.f16` 为 1-cycle 吞吐，并标定 `0.110 ms/op` 成本律；吸收 `targetMax=6.25` (`+0.05 dB`)。
   - **`v7`（精确双趟冠军 `H3_M6_QUANT_MODE=7`, `6.984 ms D0 / 7.026 ms D2`, `25.41 dB / 49.36 dB PSNR`）**：离线 64 列 `V` 置换（匹配 `p0|p1|p2|p3` 原始 nibble 位序）彻底删除 Pass-2 `Gather(VSELR.b8)`（28 ops/chunk，`-0.25 ms`，`0.00 dB` 损），无任何推测近似。
   - **`v8 (10.22 ms)` → `v9 (6.031 ms D0 / 9.301 ms D2)` → `v9f`（最终默认冠军 `MODE=9, HI=0x6C00, LO=0`）**：
     - 去掉 64 次 `PIPE_S` UB 读改为 `ReduceDataBlock<MAX>` 单字 `uint64_t` 读取（`-4.2 ms`）；
     - 去掉在 `D2` 引发回退风暴的 `lo` 下溢阈值，仅保留 `hi >= 0x6C00 (4096.0)` 溢出保护（精确回退 Pass-1+2），将 `aiv_vec` 压至 `4.815 ms (D0) / 4.951 ms (D2)`，彻底藏进 `aic_fix` (`5.792–5.878 ms`) 之后！
2. **全尾块精度签收（`T4_DUAL_4B >= 22 dB` 全 PASS，`PadLeak = 0.0`）**：
   - `S=8192`: `D2 = 24.62 dB (minH 23.19, PSNR 48.57 dB, Cos 0.998370, Bias 6.36e-4)`，`D3 = 24.65 dB`，`D3_rect = 24.92 dB`。
   - `S=7800` (`%512=120`): `D2 = 24.75 dB (PSNR 48.10 dB)`，`D3 = 24.32 dB`，`D3_rect = 24.63 dB`，`PadLeak = 0.0`。
   - `S=8000` (`%512=320`): `D2 = 24.89 dB (PSNR 48.80 dB)`，`D3 = 24.61 dB`，`D3_rect = 25.09 dB`，`PadLeak = 0.0`。
3. **最终单卡冷突发 `msprof` 与热均衡交替性能（`S=16384 / 38000 / 49152 / 76000`）**：
   - **`S=38000` 单卡冷突发 (`msprof`)**：
     - **`D0`**: **`5.945 ms` (`870.6 TF/s`, `2.127×` vs CANN `12.647 ms`)** — **`aic_fix = 5.792 ms (97.4% 屋顶线!)`**, `aic_mac = 3.829 ms (64.4%)`, `aiv_vec = 4.815 ms (81.4%)`, `aiv_mte3 = 0.574 ms`!
     - **真实 `D2`**: **`6.187 ms` (`836.5 TF/s`, `2.044×` vs CANN `12.647 ms`)** — **`aic_fix = 5.878 ms (95.0% 屋顶线!)`**, `aic_mac = 3.911 ms`, `aiv_vec = 4.951 ms`, `aiv_mte3 = 0.780 ms`!
   - **同温热均衡交替实测（零热降频红利：`M6` 4-bit 低功耗全程维持 850–874 TF/s 满频！）**：
     - `S=16384`: **`1.130 ms` (`851.1 TF/s`, `2.116×` BF16 / `1.174×` M4.2)** (`D2`: `1.160 ms`, `2.064×`)
     - `S=38000`: **`6.037 ms` (`857.3 TF/s`, `2.304×` BF16 / `1.329×` M4.2)** (`D2`: **`6.199 ms`**, `834.8 TF/s`, **`2.145×` BF16 / `1.196×` M4.2**)
     - `S=49152`: **`9.982 ms` (`867.5 TF/s`, `2.356×` BF16 / `1.341×` M4.2)** (`D2`: `10.103 ms`, `857.0 TF/s`, `2.247×`)
     - `S=76000`: **`23.685 ms` (`874.0 TF/s`, `2.377×` BF16 / `1.359×` M4.2)** (`D2`: **`23.809 ms`**, **`869.5 TF/s`**, **`2.303×` BF16 / `1.267×` M4.2**)
4. **裁决**：**ALL STAGES M0–M6 COMPLETE & SILICON-VERIFIED (KEEP)**。`M4.2` (`34.62 dB`, `7.05 ms`)、`M5.3c` (`27.18 dB`, `6.66 ms`)、`M6 v9f` (`24.62 dB`, `5.95–6.19 ms`) 与 `M6 v7`（精确双趟 `25.41 dB`, `6.98 ms`）构成完整高精度→极限速度 Pareto 谱系，并已全部零侵入桥接至 `h3_ascendc_attention_950.py`。
