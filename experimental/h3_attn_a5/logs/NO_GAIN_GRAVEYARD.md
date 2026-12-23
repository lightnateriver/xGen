# 负优化、无收益与 Ascend 950 DT ISA 踩坑档案（NO_GAIN_GRAVEYARD）

> 凡是实测 `REVERT` / 无收益 / 精度推翻 / 编译器或硬件限制，第一时间收录于此。

## 1. 硬件与工具链边界（开工前实证）
1. **`HiFP4` 在 950 DT (`dav-3510`) 不存在**：CANN `9.3.0.P253` `template_argument.h` 确认 `HIFLOAT4` 仅 `__NPU_ARCH__ == 9201/9202` (A6) 开启；A5 (`3510`) 4-bit 使用 `MXFP4_E2M1` 与 `MXFP4_E1M2`。
2. **A5 单条 `asc_mmad_mx` 不支持跨位宽混算**：`FP8×FP4` / `BF16×FP4` 为 A6 (`a6r2`) 独占；A5 混精度须放在 BMM1 与 BMM2 之间。
3. **`dav-3510` 向量转换非对称**：`f32 -> int8` 无直转（需 `f32 -> half -> int8` 两步），但 **`half -> int8` 为 1 步直转**；`hif8 <-> bf16` 不存在；`f8e4m3/f8e5m2 -> f16` 反向关闭，仅 **`f16 -> fp8` 正向直转**。
4. **Triton-Ascend 3.6.0 不可用于极致性能 Dense Quant Attention**：强制 Cube↔Vector 经 GM workspace 落盘（+4 ms/层），且 `tl.dot_scaled` `BM=128 multibuffer=True` 存在硬件 scale 竞态 bug。

## 2. M0 实机实证踩坑与推翻项（2026-12-23，单卡 `Ascend950DT_9582`）
5. **[精度推翻] `P = MXFP4_E1M2` 劣于 `P = MXFP4_E2M1` (`-0.70 ~ -1.26 dB SQNR`)**：
   - **原假设**：`P ∈ [0,1]` 非负，2-bit 尾数的 `E1M2` 会优于 1-bit 尾数的 `E2M1`。
   - **实测结果**：`D0`: `10.74 vs 12.00 dB`；`D2`: `21.00 vs 21.70 dB`；`D2 + 1-blk Prefix-FP8`: `24.90 vs 25.65 dB`。
   - **物理根因**：Softmax 权重在 32-token 块内呈指数分布而非均匀分布；`E1M2` 仅 1-bit 指数（块内动态范围仅 `7×`：`0.25..1.75`），将 `< 1/14` max 的长尾权重截零；`E2M1` 具 `12×` 块内动态范围（`0.5..6.0`），显著保留指数长尾。
   - **裁决**：M6 Dual MXFP4 改用 **`P=E2M1 × V=E2M1`**。
6. **[性能陷阱] 950 DT 单卡连续高载 394W TDP 稳态降频（`-13%` TFLOP/s）**：
   - **实测现象**：`[1,7,38000,128]` 短突发（6 iters）实测 **`12.647 ms` (`409.2 TFLOP/s`)**，而连续 4 档 15-iter 长压测稳态降到 **`14.649 ms` (`353.3 TFLOP/s`)**。
   - **裁决**：所有单算子 A/B 测速必须固定相同 warmup/iters 并在同等热状态下背靠背对比 CANN BF16 基线。
7. **[架构铁证] CANN BF16 `FlashAttentionScoreV4` 实测 `aiv_vec_ratio = 0.863` (`~10.9 ms`)**：
   - 若直接做 8-bit/4-bit Cube 而不将 Softmax 降至 `FP16`，会被 64-AIV Vector 死锁在 `~10.9 ms` 附近；必须通过 `Fixpipe f32→f16` + 2× 宽度 `f16 vcmax/vexpdif/vcadd` + `Lazy Rescale` 打穿 Vector 墙（且 M0 已实证精度损失仅 `0.00~0.20 dB`）。
8. **[容器坑] 950 DT Docker `TsdOpen failed (err 507033)`**：
   - 单卡起容器仅挂 `/dev/davinci0` 时，必须同时映射目录 `/dev/ubcore /dev/uburma /dev/ubagg /dev/ummu /dev/hisi_soc_cache_mgmt`、`/etc/ascend_driver.conf /etc/ascend_mode /etc/hccn.conf` 及 `--cap-add=IPC_LOCK --cap-add=SYS_NICE --cap-add=SYS_RESOURCE`，否则 `aclrtSetDevice` 报错 `507033`。

## 3. M1 实机编译与硬件限制踩坑（2026-12-23）
9. **[硬件 SRAM 边界] BF16 下 `S1=128, S2=256, D=128` 触发 `L0A/L0B out of bounds (errcode 5, 131 / 507015)`**：
   - **根因**：A5 单 AIC 的 L0B 总容量为 `64 KB`，开启 Double-Buffer 后单槽仅 `32 KB`；BF16 下 `K` 块 `128 × 256 × 2B = 64 KB` 直接撑爆单槽！
   - **推论**：`S2=256` 仅在 **8-bit (`FP8/HiFP8`: `128×256×1B = 32 KB`)** 或 **4-bit (`MXFP4`: `128×256×0.5B = 16 KB`)** 下可完美装进 L0B Double-Buffer！
10. **[编译坑] `ascendc_library` 多阶段编译 Host stub 报错 `no member named 'MicroAPI'`**：
    - **解法**：在 `.cpp` 核函数文件中必须先 `#include "kernel_operator.h"`，并将 `wholeport` 头文件与 `wp_fa_regbase_impl` 调用体包在 `#ifdef __CCE_AICORE__` 内，Host pass 仅保留函数签名与 `<<<>>>` 启动壳。


## 4. M3 8-Bit FP8/HiFP8 实机踩坑与负优化（2026-12-23，单卡 `Ascend950DT_9582`）
11. **[精度大坑] `wholeport` DN FP8 默认 `pScale = 1.0f` 导致 `-7.33 dB` 精度崩塌**：
    - **现象**：`D2` 仅 `27.05 dB SQNR` (`Bias = 1.07e-3`, KILL)；将 `pScale = 256.0f` 透传给 `ProcessVec1VfDn`（零额外算子开销，折入 `max0 -= ln(256)` 并在 `acc / sum` 严格约掉），`D2` 暴涨 **`+7.33 dB` → `34.38 dB` (`PSNR 58.33 dB`, 零成本 PASS)**！叠加 `K/V-Smooth + H_128` 后 `D2 = 34.85 dB / PSNR 58.80 dB / Bias 1.11e-5`（偏置降 `96×`），`D1 = 31.27 dB (+7.36 dB)`。
12. **[硬件限制 + 负优化] `dav-3510` Fixpipe `dualDstCtl != 0` 禁止开启 `quantPre != NoQuant` (`errcode 169`)；拆成 2 次 `subBlockId=0/1` 发 `QF322F32_PRE` 反慢 `2.93 ms`**：
    - **实测 (`msprof` @ `S=38000`)**：`mode=0` (`dualDstCtl=2`, `FP32` Fixpipe) = **`9.207 ms`** (`mac=74.4%`, `fixpipe=90.3% [8.31ms]`, `aiv_vec=94.3% [8.68ms]`)；`mode=1` (`2× subBlockId` `QF322F32_PRE`, 删除 AIV 全部 `Muls(dScale)`) = **`12.133 ms`** (`aiv_vec` 确实从 `8.68ms` 降至 **`7.40ms`**，但 `FP32` 128KB 串行双发使 Fixpipe 暴涨至 **`11.33 ms` [93.4%]**，净亏 `+2.93 ms`)。
    - **关键推论**：仅在 **`QF322F16_PRE`**（载荷减半 `128KB → 64KB`，双发总字节仅 `64KB` ≤ 单发 FP32 `128KB`）时才用 `2× subBlockId + deqScalar`！
13. **[数值编码坑] HiFP8 (`hifloat8_t`) 使用 `qmax = 32768.0` 掉 `12 dB` SQNR (`22.77 vs 34.85 dB`)**：
    - **根因**：HiFP8 是变长尾数编码（`[-16, 16]` 为 3-bit 尾数，`[±16384..32768]` 退化为 1-bit 尾数）；按 max-abs 线性缩放到 `32768` 会把绝大多数值推入低尾数区。HiFP8 应使用 `qmax ≈ 8~16` 或保持 FP8 E4M3 (`qmax = 448`)。
14. **[1-Byte 分形对齐坑] `regbase_matmul.h` `LoadDataToL0A/B` 8-bit 适配**：
    - `dav-3510` 8-bit 须将 `GetBlockNum<T>` 改为 `(size+31)>>5`、`ifTranspose=true` 时 `mStep` 须为 2 的倍数 (`((k+31)>>5)<<1`)、`CopyToL1Nd2Nz` 对齐 32 行、`DN P^T` `srcStride` 对齐 64 (`((singleK+63)>>6<<6)>>4`)，且 `#if` 必须包含 `defined(__DAV_C310__) || (__NPU_ARCH__ == 3510)`，否则非 32 对齐尾块（如 `S=38000` 尾 112 行、`D3` 尾块）会错位。


## 5. M4 FP16 Softmax 与 NZ-512 实机踩坑与编译器 Bug（2026-12-23，单卡 `Ascend950DT_9582`）
15. **[硬件微架构铁律] `BM=128, BN=256` + `CO2Layout::ROW_MAJOR` 被 L0C→UB Fixpipe 锁死在 `7.44 ms` (`85%`)**：
    - **实测 (`msprof` @ `S=38000`)**：`M4_hif8_f16sm` 已把 `aiv_vec` 从 `8.68 ms` 压到 **`6.41 ms`**（比 Cube MAC `6.53 ms` 还快），但 `aic_fixpipe` 仍停在 `7.44 ms`，总耗时卡在 `8.750 ms`（因为 L0C 始终是 FP32，每个 `BN=256` tile 仍需从 L0C 读出 `128KB + 64KB = 192KB` 并做 NZ→ND 转置）。
    - **破局实证**：改用 **`CO2Layout::NZ` + `BN=512`**（BMM1 走原生 NZ→NZ，BMM2 在 L0C 内累加 `K=512` 后单次写回 UB，BMM2 Fixpipe 减半），实测 `aic_fixpipe` 骤降至 **`5.84 ms`**，`S=37888` 冲到 **`7.125 ms` (`722.1 TF/s`, `1.77×`, `aic_mac=89.7%`)**，`S=16384` 达 **`1.344 ms` (`716.1 TF/s`, `1.767×`)**！
16. **[CANN `wholeport` 既有 Bug] `IterateBmm2Nz` + `MatmulK` 在 1-byte `BN=512` 存在 3 处错位**：
    - `IterateBmm2Nz` 分两块 256 行搬运 V，但 `MatmulK` 按单块 512 行算 `L1Boffset=baseK<<4` 且 `LoadDataToL0B` 用 `singleK=512` 算 `srcStride=32`（应为 `16`），且 `MatmulK` 遗漏 `l0aBuffer` `MTE1_M` 同步，导致输出 `-1.37 dB`；此外 `dualDstCtl=1` 要求 `mSize` 偶数，原代码传奇数 `s1RealSize`（如 `D3` 尾块 91）触发 `errcode 169` 且与 V0/V1 `s1A32/2` 切分错位。已全部修复为两段 `MatmulFull` L0C 累加 + `mSize=s1A32`。
17. **[编译器 Codegen Bug] `ccec 9.3` 在单个大 `__simd_vf__` 发生 `W` 寄存器溢出时生成非法指令 `02000586 <unknown>` (`errcode 330`)**：
    - **现象**：编译 0 报错，运行时所有 AIV 报 `errcode:(330) The instruction in VEC VF is abnormal`；用 `llvm-objdump` 反汇编 `device.o` 抓到 `WMOV.b8 W0, W2` 后紧跟非法编码 `02000586 <unknown>`。
    - **解法**：把大 VF 拆为两个精简 `__simd_vf__`（Pass1 Max / Pass2 Exp+Cast+Sum），将罕见尾块掩码移至 `__aicore__` 外层，编译后必须执行 `llvm-objdump -d device.o | grep -c "<unknown>"` 校验为 `0`。
18. **[运维注记]** 经远程跳板机连续高频短连接执行编译/压测时，容易触发跨境链路大包丢包与 SSH KEX 超时；远程操作应优先合并脚本单次执行、避免高频短连接。

## 6. M5.2 / M5.3 与 M6 Dual-MXFP4 实机踩坑、负优化与 `dav-3510` 硬件铁律（2026-12-23，4-NPU 并行实证）
19. **[隐蔽核间竞态 Bug] `bmm1ResBuf.SetCrossCore<true>()` 在独立输出缓冲模式下触发多 Q-Tile `NaN` 与 `PadLeak=18.0`**：
    - **根因**：`regbase_buffer.h:263-267` 中 `BufferType::UB` 的 `SetCrossCore<true>()`（`isReuse=true`）发的是 **`PIPE_MTE3`** 核间信号（仅适用于原地覆写 `bmm1ResBuf` 且在 `DataCopy(L1, bmm1ResBuf)` 之后调用）；当 AIV 写往独立 `m6POutBuf` / `m5POutBuf` 并在 `PIPE_V` 结束后释放 `bmm1ResBuf` 时，若仍调 `SetCrossCore<true>()`，会立刻触发跨核释放，导致 Cube 下一个 Q-tile 的 `BMM1` 提前覆盖正在执行 Softmax 的 `bmm1ResBuf`！
    - **解法**：独立输出缓冲必须调用默认 **`bmm1ResBuf.SetCrossCore()` (`PIPE_V`)**，既 100% 根除多 tile `NaN/PadLeak`，又能将下一个 `BMM1 Fixpipe` 与当前 `MTE3 UB→L1` 完美重叠。
20. **[硬件屋顶线铁证] `dav-3510` `BN=512` 稠密 Attention 的物理 Fixpipe 硬下限为 `~5.65–5.80 ms` (`~892–916 TF/s`)**：
    - 查证 CANN `dav_3510/kernel_operator_fixpipe_impl.h:259`：凡开启 `quantPre != NoQuant`（含 `QF322F16_PRE` / `QF322BF16_PRE`），硬件严格禁止 `dualDstCtl != 0`（对 `NZ` 与 `ROW_MAJOR` 均生效）。因此 `BMM1` FP16 Fixpipe（`10.11G × 2B = 20.22 GB` 单口串行写入 UB）恒占 **`~4.50–4.64 ms`**（与 `BM/BN/BK` 无关），叠加 `BMM2` Fixpipe（`~1.16 ms`）形成 `5.65–5.80 ms` 物理屋顶线。`M6 v9f` 实测 `aic_fix = 5.792 ms (97.4%)` / `dur = 5.945 ms`，已达硅片物理极限。
21. **[算子架构无收益] `M6 v0`（Per-32-col 在线 UOS `13.82 ms`）与 `M6 v3`（Per-64-col 在线 `11.89 ms`）**：
    - 尽管 `aic_mac` 已压至 `3.73–3.80 ms`，但 Pass 2 内循环逐块执行 `VCGMAX + 3–5× VSELR + E8M0 + VMUL` 将 `aiv_vec` 推高到 `11.33–13.26 ms`（超 Cube 2×）。改用 **Pass-1 Shift-Fused Zero-Mul (`exp(x - (m + k·ln2))`)** 后单步砍掉 `6.58 ms`（`13.82 → 7.23 ms`）。
22. **[编译器 Bug 复现] `M6 v2`（Per-256-col Tile Shift）触发 `ccec 9.3` 谓词寄存器溢出生成 `02000586 <unknown>` (`errcode 330`)**：
    - `ProcessVec1Nz512Pass1Calc256VF` 同时活跃 `>4` 个 `MaskReg` 触发非法 opcode；`v1`/`v7`/`v9f`（Per-512 Shift）精度已过 `T4_DUAL_4B` 且全量 `aic_unknown=0, aiv_unknown=0`，故跳过 `v2`。
23. **[ISA 实证无收益] `M6 v4/v5`（Schraudolph-BF16 零 `VEXP`）与 `M6 v6`（2× `lo/hi` 交错 ILP）均无提速**：
    - `v5` 用 `VMADD + VMAX + VCVTFI.f162s16` 直接输出 `bf16` 位图（0 次 `VEXP.f16`、0 次 `f16→bf16`），精度逼近精确 `VEXP`（`25.34 vs 25.36 dB`，仅 `-0.02 dB`！），但实测 `aiv_vec = 6.76 ms` vs `v1` `6.70 ms`（同为 29 ops/chunk）——**实证 `dav-3510` 硬件 `VEXP.f16` (FTZ) 已是 1-cycle 全流水线吞吐**；此外通过 `v4` (33 ops → `7.20 ms`) vs `v5` (29 ops → `6.76 ms`) 精确标定 `dav-3510` 向量每 op 边际代价为 **`0.110 ms/op`**。
    - `v6` 展开 2× `lo/hi` 交错调度实测 `7.296 vs 7.234 ms`（`+0.06 ms` 无收益，`ccec` 已良好隐藏延迟），仅保留其 `targetMax=6.25` 调优（`+0.05 dB`）。
24. **[ISA 边界确认] `dav-3510` 上 `VCVTFF2.bf162f4e2m1x2` 与 `VCVTFF.f162hif8` 均不支持 `MODE_MERGING`**：
    - 查证 `__clang_cce_vector_intrinsics_legacy.h:5761-5778`：`MODE_MERGING` 仅对 `isV920Target()` (A6 `9201/9202`) 开放；`3510` 仅支持 `MODE_ZEROING`，故 3 条 `Or` 指令不可省略，优化重心转向离线置换 `V` 彻底删除 `Gather` (`VSELR.b8`，省 `-0.25 ms` 且 `0.000 dB` 损)。
25. **[微架构大坑] `PIPE_S` 64 次 UB 标量循环读取暴涨 `+4.0–4.4 ms` (`M5.3b 9.63 ms` / `M6 v8 10.22 ms`)**：
    - `Speculative Zero-Pass-1` 已将 `aiv_vec` 压至 `4.76–4.79 ms`（低于 `aic_fix = 5.65 ms`），但 `WaitFlag<V_S>` 后在 `PIPE_S` 上循环读 64 个 `__ubuf__ uint16_t` 导致 `aiv_scalar` 暴涨至 `5.66–6.29 ms`。
    - **解法**：在 VF 内用 1 条 `ReduceDataBlock<MAX>(r_max, sum_h, preg_h64)` 将 64 个 half 归约到 4 个 half（1 个 `uint64_t`），`PIPE_S` 仅做 **1 次 64-bit UB 读取**，`aiv_scalar` 瞬间回落到 `1.51–1.75 ms`，整算子直坠 **`5.945 ms`**（距无同步异步下限 `v10` `5.841 ms` 仅差 `13 µs`！）。
26. **[分布鲁棒性大坑] `M6 v9` 的下溢阈值 `lo < 1.0` 在真实 `D2` 分布触发 ~50% 回退风暴（`6.03 ms D0 → 9.30 ms D2`）；`M5.3d`/`M6 v10` 禁用回退在 `D1/D2/D3` 溢出**：
    - `D2` 含局部视频相关峰，非局部块微弱行权重本就可忽略，强加 `lo < 1.0` 会反复与主峰块互相拉扯触发 Pass-1 回退；彻底去掉 `lo` 检查、仅保留溢出保护 `hi >= 0x6C00 (4096.0)`（`M6 v9f`）后，**真实 `D2` `S=38000` 骤降至 `6.187 ms` (`836.5 TF/s`, `95.0%` Fixpipe)** 且全尾块 `D2/D3` 稳过 `T4_DUAL_4B` (`24.62–25.09 dB`)。
27. **[单变量无收益] `M5.3e`（双缓冲 `m5POutBuf[2]` + 单缓冲 `bmm2Buffers`）相对 `M5.3c` 无提速（`6.664 vs 6.655 ms`）**：
    - 证明 `M5.3` 卡在 `6.66 ms` 而落后 `M6` (`5.95 ms`) 的根本原因是 HiFP8 `BMM2` 自身载荷重 2×（`BMM2 MAC 3.2 ms`、`V 64 KB`、`P 32 KB`）导致 Cube↔L1/UB 核间气泡，而非 `m5POutBuf` 单缓冲。这也是 **Dual-MXFP4 (`M6`) 相比 `4b×8b` (`M5.3`) 净胜 `11–14%`（热稳态 `1.19–1.36×` vs `M4.2`）的底层物理优势**。
