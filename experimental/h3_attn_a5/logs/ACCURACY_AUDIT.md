# MiniMax-H3 Ascend 950 DT 单算子精度签收报告（ACCURACY_AUDIT）

> 按阶段汇总 `D0 / D1 / D2 / D3 / D3_rect` 双真值（`Ref-FP32` & `Ref-BF16`）单算子精度签收结果。

## 已签收与预扫导航数据

| Stage | Impl / Recipe | QK / Softmax / PV | Tier | D0 SQNR | D1 SQNR | D2 SQNR | D2 PSNR | D2 MinH SQNR | D2 Bias | D3 PadLeak | Status |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0 (实机)** | `cann_bf16` (`S=8192`) | `BF16 / FP32 / BF16` | T0 | `52.82 dB` | `56.66 dB` | `55.63 dB` | `73.64 dB` | `54.28 dB` | `1.30e-6` | `0.0` | **PASS** |
| **M1 (实机)** | `h3_fa_bf16_s128_hp` (`S=8192`) | `BF16 / FP32 / BF16` | T0 | `52.82 dB` | `55.55 dB` | `55.45 dB` | `79.40 dB` | `55.37 dB` | `3.09e-7` | `0.0` | **PASS (位级 240dB)** |
| **M3 (实机)** | `M3_fp8_dn_base (pS=1.0, Raw)` | `FP8_E4M3 / FP32 / FP8_E4M3` | T2 | `25.42 dB` | `23.91 dB` | `27.05 dB` | `51.00 dB` | `25.81 dB` | `1.07e-3` | `0.0` | **KILL (pScale 过小)** |
| **M3 (实机)** | `M3_fp8_dn_base (pS=256, Calib)` | `FP8_E4M3 / FP32 / FP8_E4M3` | T2 | `24.25 dB` | `31.27 dB` | **`34.85 dB`** | **`58.80 dB`** | `34.33 dB` | **`1.11e-5`** | `0.0` | **PASS (`D2/D3/D3_rect`)** |
| **M3 (实机)** | `M3_hif8_dn (q=32768, Naive)` | `HiFP8 / FP32 / HiFP8` | T2 | `14.43 dB` | `19.24 dB` | `22.77 dB` | `46.72 dB` | `21.95 dB` | `2.59e-4` | `0.0` | **KILL (1-bit 尾数区)** |
| **M4.1 (实机)** | `M4_hif8_f16sm (q=16, pS=16, Calib)` | `HiFP8 / FP16-128w / HiFP8` | T2 | `24.31 dB` | **`31.45 dB`** | **`34.62 dB`** | **`58.57 dB`** | `33.47 dB` | `1.31e-4` | `0.0` | **PASS (`D2/D3/D3_rect`, `D3=35.01dB`)** |
| **M4.1 (实机)** | `M4_fp8_f16sm (q=448, pS=256, Calib)` | `FP8_E4M3 / FP16-Max+F32Exp / FP8` | T2 | `24.25 dB` | `31.26 dB` | **`34.81 dB`** | **`58.76 dB`** | `34.29 dB` | **`7.44e-6`** | `0.0` | **PASS (`D2/D3/D3_rect`, `-0.04dB`)** |
| **M4.2 (实机)** | `M4_hif8_nz512 v4 (BN=512 NZ, q=16, pS=16)` | `HiFP8 / FP16-NZ512 / HiFP8` | T2 | `24.31 dB` | `31.45 dB` | **`34.62 dB`** | **`58.57 dB`** | `33.47 dB` | `1.39e-4` | `0.0` | **PASS (`S=7800/8000/8192/38000` 全尾块)** |
| **M5 (实机)** | `M5_mxfp4_qk_ocp (K/V-Smooth+H128, alg=0)` | `MXFP4_E2M1(OCP) / FP16-NZ512 / HiFP8` | T3* | `15.29 dB` | `18.87 dB` | `22.23 dB` | `46.18 dB` | `20.63 dB` | `1.20e-3` | `0.0` | **实机对照 (OCP)** |
| **M5 (实机)** | `M5_mxfp4_qk_uos (K/V-Smooth+H128, alg=2/7.25)` | `MXFP4_E2M1(UOS) / FP16-NZ512 / HiFP8` | T3* | `15.53 dB` | `19.25 dB` | **`23.20 dB`** | **`47.15 dB`** | `22.92 dB` | `1.10e-3` | `0.0` | **实机对照 (无 Prefix)** |
| **M5.2 (实机)** | `M5.2_prefix_h8 (1-Blk Prefix-HiFP8 + BMM2 BF16)` | `MXFP4_E2M1(UOS)+Pref1 / FP16-NZ512 / HiFP8` | T3 | `15.76 dB` | `19.25 dB` | **`27.18 dB`** | **`51.13 dB`** | `25.98 dB` | `4.75e-4` | `0.0` | **PASS `T3_4B_8B` (`+3.98 dB`, `D3=27.16`)** |
| **M5.3c (实机默认)** | `M5.3c (Zero-VSELR + Spec 1-Pass 1W, S=8192)` | `MXFP4_E2M1(UOS)+Pref1 / Spec1Pass-NZ512 / HiFP8` | T3 | `15.70 dB` | `19.14 dB` | **`27.18 dB`** | **`51.13 dB`** | `25.97 dB` | `4.75e-4` | `0.0` | **PASS (`0.00 dB` 损, `S=7800/8000` `D2=27.30/27.29`)** |
| **M6 v0 (实机)** | `M6_v0 (Per-32-col Online UOS E8M0)` | `MXFP4_E2M1+Pref1 / Online32 / MXFP4_E2M1+Pref1` | T4 | `12.39 dB` | `18.80 dB` | **`26.56 dB`** | **`50.51 dB`** | `25.40 dB` | `4.80e-4` | `0.0` | **PASS `T4_DUAL_4B` (最高精度对照, 13.82 ms)** |
| **M6 v1 (实机)** | `M6_v1 (Per-512 Shift-Fused Zero-Mul 2/5.90)` | `MXFP4_E2M1+Pref1 / Shift512 / MXFP4_E2M1+Pref1` | T4 | `9.68 dB` | `18.80 dB` | **`25.36 dB`** | **`49.31 dB`** | `24.10 dB` | `5.50e-4` | `0.0` | **PASS `T4_DUAL_4B` (`7.234 ms`)** |
| **M6 v5 (实机)** | `M6_v5 (Schraudolph-BF16 Zero-VEXP)` | `MXFP4_E2M1+Pref1 / Schraudolph / MXFP4+Pref1` | T4 | `9.76 dB` | `18.65 dB` | **`25.34 dB`** | **`49.29 dB`** | `24.08 dB` | `5.50e-4` | `0.0` | **PASS (`-0.02 dB` vs VEXP, `7.287 ms` 无提速)** |
| **M6 v7 (实机备选)** | `M6_v7 (Exact Pass1+2 + Zero-VSELR + 2/6.25)` | `MXFP4_E2M1+Pref1 / Exact-NoVselr / MXFP4+Pref1` | T4 | `9.85 dB` | `18.80 dB` | **`25.41 dB`** | **`49.36 dB`** | `24.15 dB` | `5.45e-4` | `0.0` | **PASS (`S=7800/8000` `D2=25.87/25.64`, `6.984 ms`)** |
| **M6 v9f (实机冠军)** | `M6_v9f (Zero-VSELR + Spec 1-Pass Hi=4096, S=8192)` | `MXFP4_E2M1+Pref1 / Spec1W-NZ512 / MXFP4+Pref1` | T4 | `9.34 dB` | `13.50 dB` | **`24.62 dB`** | **`48.57 dB`** | `23.19 dB` | `6.36e-4` | `0.0` | **PASS `T4_DUAL_4B` (`+2.62 dB` 余量, `5.945 ms D0 / 6.187 ms D2`)** |
| **M6 v9f (尾块实机)** | `M6_v9f (S=7800 %512=120 / S=8000 %512=320)` | `MXFP4_E2M1+Pref1 / Spec1W-NZ512 / MXFP4+Pref1` | T4 | `9.31/9.29` | `13.80/13.38` | **`24.75/24.89`** | **`48.10/48.80`** | `24.32/23.99` | `3.4e-4/4.5e-4` | `0.0` | **PASS 全非对齐尾块 (`D3=24.32/24.61, D3_rect=24.63/25.09`)** |
| **M0 预扫** | `A2_BF16_FP16LazySM` | `BF16 / FP16-Lazy / BF16` | T1 | `50.68 dB` | `53.49 dB` | `54.31 dB` | `76.89 dB` | `54.14 dB` | `2.09e-6` | — | **PASS (导航)** |
| **M0 预扫** | `B2_MXFP8_KS_H128` | `MXFP8(KS+H128) / FP32 / BF16` | T1* | `28.16 dB` | `34.01 dB` | `34.78 dB` | `57.37 dB` | `33.02 dB` | `2.22e-6` | — | **导航最优 8b-QK** |
| **M0 预扫** | `C3_MXFP8QK_INT8PV7` | `MXFP8(KS+H128) / FP32 / INT8-PV7` | T2 | `25.84 dB` | `33.93 dB` | `34.38 dB` | `56.96 dB` | `32.71 dB` | `3.11e-5` | — | **PASS (导航最优 8b)** |
| **M0 预扫** | `D3_DualMXFP8_FP16Lazy` | `MXFP8(KS+H128) / FP16-Lazy / MXFP8` | T2 | `23.57 dB` | `33.41 dB` | `33.45 dB` | `56.03 dB` | `31.66 dB` | `3.13e-5` | — | **0.00 dB SM 损失** |
| **M0 预扫** | `E3_FP4UOS_KS_H128_MXFP8` | `MXFP4(UOS+H128) / FP16 / MXFP8` | T3* | `15.36 dB` | `21.89 dB` | `22.99 dB` | `45.57 dB` | `22.63 dB` | `3.07e-4` | — | **导航最优 4b×8b** |
| **M0 预扫** | `F2a_DualFP4_E2M1_Pref1` | `MXFP4(UOS+H128) / FP16 / MXFP4(E2M1)+1blk FP8` | T4 | `12.24 dB` | `21.18 dB` | `25.65 dB` | `48.23 dB` | `24.84 dB` | `1.11e-3` | — | **PASS (导航最优 4b×4b)** |

> *注：根据 E4M3（3-bit 尾数）与 E2M1（1-bit 尾数）在 H3 分布上的实测理论物理上限，已确认 8-bit QK/PV 物理上限在 `~33–35 dB SQNR (PSNR ~57 dB)`，4-bit QK×8-bit PV 在 `~22–24 dB SQNR (PSNR ~46 dB)`，Dual 4-bit + 1-blk Prefix-FP8 在 `~25.6 dB SQNR (PSNR ~48 dB)`。*
