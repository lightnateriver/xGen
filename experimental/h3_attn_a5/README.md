# `experimental/h3_attn_a5` — Ascend 950 DT 单算子 MiniMax-H3 Attention 探索工程

> 本目录是完全自包含的 **Ascend 950 DT（Atlas A5 / `dav-3510`）单算子 Ascend C FlashAttention** 研发与验证套件，不修改 `xGen` 主干，可通过 `XGEN_950_FA_MODE=h3_*` 按需桥接入 `xGen`。  
> **完整交接指南（含整网 18 组 Case、单算子方案、M5/M6 蓝图与避坑清单）**：请先阅读 [`../../docs/HANDOFF_ASCEND950DT.md`](../../docs/HANDOFF_ASCEND950DT.md)。

## 目录结构

```text
experimental/h3_attn_a5/
├── bench/                          # M0 单算子评估框架（零整网/权重依赖）
│   ├── distributions.py            # D0(高斯)/D1(离群通道)/D2(多模态Sink)/D3(毒药尾块)/D3_rect
│   ├── metrics.py                  # 双真值 Ref-FP32 & Ref-BF16 + 6 维指标 + T0-T4 门禁
│   ├── bench_runner.py             # CANN 9.3 BF16 基线测量 + 账本写入
│   ├── prescan_lowbit.py           # 21 组三轴低比特(BF16/MXFP8/INT8-PV7/MXFP4 E2M1&E1M2)数值预扫
│   └── run_msprof.sh               # 一键 msprof PipeUtilization 采集与 op_summary 解析
├── kernels/
│   ├── m1_bf16/                    # [DONE/KEEP] 纯 BF16 1:2 MIX Cube->UB (12.46ms / 415 TF/s, 1.015x CANN)
│   ├── m3_fp8/                     # [DONE/KEEP] 双 8-bit FP8 E4M3 DN (9.21ms / 562 TF/s, 1.374x CANN)
│   ├── m4_fp8_f16sm/               # [DONE/KEEP]
│   │                               #   mode=0: HiFP8 + 128w FP16 DN SM (8.75ms / 592 TF/s, 1.445x)
│   │                               #   mode=1: FP8 E4M3 + FP16 Max/ExpSub (8.84ms / 586 TF/s, 1.431x)
│   │                               #   mode=2: M3 FP8 E4M3 FP32 SM 对照基准
│   │                               #   mode=3: HiFP8 + NZ-512 v4 (7.05ms / 734 TF/s, 1.793x, 34.62 dB PASS)
│   ├── m5_mxfp4_qk/                # [DONE/KEEP] M5.3c: MXFP4_E2M1 UOS QK x HiFP8 PV + 1-Blk Prefix-HiFP8
│   │                               #   默认 H3_M5_MODE=3 (Zero-VSELR + 1-Word Spec 1-Pass):
│   │                               #   6.66ms D0 / 6.68ms D2 (775-778 TF/s, 1.94-2.05x, 27.18 dB PASS T3)
│   └── m6_dual_mxfp4/              # [DONE/KEEP] M6: Dual MXFP4_E2M1 + 1-Blk Prefix-HiFP8 (硅片屋顶线冠军!)
│                                   #   默认 MODE=9 HI=0x6C00 LO=0 (Shift-Fused + Zero-VSELR + 1W Spec 1-Pass):
│                                   #   5.95ms D0 / 6.19ms D2 (837-874 TF/s, 97.4% Fixpipe, 2.15-2.38x, 24.62 dB PASS T4)
│                                   #   可选精确双趟 -DH3_M6_QUANT_MODE=7 (6.98ms, 25.41 dB PASS T4)
└── logs/
    ├── PERF_LEDGER.csv             # 全量实测性能与精度总账
    ├── DEV_LOG.md                  # 逐实验 7 段式工程开发日志
    ├── ACCURACY_AUDIT.md           # D0-D3_rect 精度签收总表
    └── NO_GAIN_GRAVEYARD.md        # 负优化、无收益、硬件边界与编译器 Bug 档案
```

## 相对原生 `cannbot` `third_party_fa/` 的精确改动文件清单

为确保每个阶段独立可编译、互不破坏，各 stage 保留完整 `third_party_fa/`（Git 按内容 hash 自动去重）。实际修改/新增的头文件仅以下几处：

- **`m1_bf16` → `m3_fp8`（7 处改动）**：
  - `third_party_fa/regbase_matmul.h`（1-byte `C0=32` 分形步长、转置 `mStep` 对齐、DN `srcStride` 对齐）
  - `third_party_fa/wholeport/wp_copyin_l1.h`（1-byte L1 32 行对齐）
  - `third_party_fa/wholeport/wp_block_cube.h`、`wp_block_vec_base.h`、`wp_fa_entry.h`、`wp_util.h`、`vf/vf_mul_sel_softmaxflashv2_cast_nz_dn.h`（透传 `pScale`、支持 `fp8_e4m3fn_t`/`hifloat8_t`）
- **`m3_fp8` → `m4_fp8_f16sm`（5 处新增/改动）**：
  - `third_party_fa/wholeport/vf/vf_softmax_dn_f16.h`（新增：128 宽 FP16 DN Softmax）
  - `third_party_fa/wholeport/vf/vf_softmax_nz512_f16.h`（新增：双 VF 拆分 128 宽 FP16 NZ-512 Softmax `v4`）
  - `third_party_fa/wholeport/wp_block_cube.h`（`QF322F16_PRE`、`bmm2Buffers` DB、NZ-512 两段 `MatmulFull` L0C 累加与尾块修复）
  - `third_party_fa/wholeport/wp_block_vec_base.h`、`wp_kernel_base.h`（FP16 DN/NZ-512 分派与 UB 复用）

## 快速验证命令（单卡 950 DT）

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh   # 视机器 CANN 路径调整
cd experimental/h3_attn_a5

# 1. 编译 M4.2 / M5.3 / M6（默认即冠军配置）
(cd kernels/m4_fp8_f16sm  && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)
(cd kernels/m5_mxfp4_qk   && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)
(cd kernels/m6_dual_mxfp4 && mkdir -p build && cd build && cmake .. -DSOC_VERSION=Ascend950DT_9582 && make -j16)

# 2. 必须检查 ccec 9.3 非法指令（AIC & AIV 均应输出 0）
for k in m4_fp8_f16sm m5_mxfp4_qk m6_dual_mxfp4; do
  echo "[$k]" $(llvm-objdump -d kernels/$k/build/kernels_aiv_device_dir/device.o | grep -c "<unknown>")
done

# 3. 跑 M5.3 / M6 全量精度验收与单卡热均衡交替测速（D0 & 真实 D2）
ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m5_mxfp4_qk/test_m5.py --acc-prefix --acc-S 8192
ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m6_dual_mxfp4/test_m6.py --acc --acc-S 8192
ASCEND_RT_VISIBLE_DEVICES=0 python3 kernels/m6_dual_mxfp4/test_m6.py --bench --dist D2
```
