# MiniMax-H3 精度质检工具包（`tools/h3_qc` · v2.1）

本目录提供面向 **Ascend 950 DT / 910B3 × MiniMax-H3**（T2VA / I2VA / FL2VA / R2VA 单图与多图 · 5s / 10s / 15s）的**双层自动化精度验收方案**，供新 Agent 与工程师直接复用。

## 目录结构

```text
tools/h3_qc/
├── README.md                        # 本使用指南
├── h3_quant_audit.py                # Gate 1：确定性量化指标 + 色彩影调 + 取证拼图脚本
└── gemini_video_qc_prompt_v2_1.md   # Gate 2：Gemini 多模态盲评 System Prompt（v2.1）与 JSON Schema
```

## 双层分工（必读）

| 层级 | 工具 | 负责什么 | 何时跑 |
|---|---|---|---|
| **Gate 1（脚本层）** | `h3_quant_audit.py` | 精确计算 float64 潜空间 `vLat/aLat PSNR`、`SSIM`、`Sharp`、`HF`、**色彩与影调 4 指标（CIELAB `C*`、HSV `Sat`、亮度对比度 `L_std`、黑位/高光 `Δp02 / Δp98`，含全片 / 前段 Early / 尾段 Late / 首帧 Frame 0）**、窗口切镜匹配、音频高频/削波，并导出 1:1 裁剪图、运动峰值条带与频谱图。 | **日常优化 Loop 必跑**（单对数秒出数，做快速门禁与回归报警） |
| **Gate 2（多模态 Prompt 层）** | `gemini_video_qc_prompt_v2_1.md` | 读入 Gate 1 算出的真实量化指标 + 原片音画 + 取证拼图 + Stage 0 `S0_base` 固有瑕疵清单，完成 `V1–V6 / A1–A3` 人眼/人耳对齐审计、双轨归因（`BASE_INHERITED` vs `NEW_REGRESSION`）与 Pro 升级复核。 | **阶段封板 / 新方案拍板 / 跨场景泛化验收** |

> **关键红线**：Gate 1 脚本负责**精确测量与触发 Pro 复核**，严禁用单一脆性阈值（如切镜数、`specMid`）一票硬覆写 Gate 2 感知结论；Gate 2 Prompt 严禁脱离脚本数值凭肉眼臆测像素统计。

---

## 一、Gate 1 快速上手（`h3_quant_audit.py`）

### 环境依赖
- Python 3.10+、`numpy`、`pillow`、`ffmpeg` / `ffprobe`（位于 `PATH`）
- 若需计算 float64 潜空间 `vLat / aLat PSNR`，额外需要 `torch`（纯 CPU 即可，不占 NPU）

### 1. 单对快速验收（日常迭代最常用）

```bash
python tools/h3_qc/h3_quant_audit.py \
  --base outputs/rain__i2va__10s/S0_base.mp4 \
  --cand outputs/rain__i2va__10s/Step5a3_adaln_int8.mp4 \
  --base-latents outputs/rain__i2va__10s/S0_base_latents.pt \
  --cand-latents outputs/rain__i2va__10s/Step5a3_adaln_int8_latents.pt \
  --id rain_i2va_10s_Step5a3 \
  --sparsity 0.7 \
  --evidence-dir outputs/qc_evidence \
  --out-json outputs/qc_rain_i2va_10s.json
```

### 2. 批量并发评测（`--manifest`）

准备 JSON 数组 `tasks.json`：

```json
[
  {
    "id": "V001",
    "base": "runs/rain__i2va__10s/S0_base.mp4",
    "cand": "runs/rain__i2va__10s/Step5a3_adaln_int8.mp4",
    "base_latents": "runs/rain__i2va__10s/S0_base_latents.pt",
    "cand_latents": "runs/rain__i2va__10s/Step5a3_adaln_int8_latents.pt",
    "sparsity": 0.7
  }
]
```

执行批量审计（自动并发算指标并导出全部 Gemini 取证图）：

```bash
python tools/h3_qc/h3_quant_audit.py \
  --manifest tasks.json \
  --evidence-dir outputs/qc_evidence \
  --workers 8 \
  --out-json outputs/qc_batch_report.json
```

### 3. 核心验收红线速查

| 指标 | 优 (`G`) | 良 (`B`) | 警 (`W`) | 差 (`F`) | 说明 |
|---|---:|---:|---:|---:|---|
| `vLat PSNR` (float64) | `≥ 25.0 dB` | `23.0–25.0` | `21.0–23.0` | `< 21.0` | 视频潜空间保真度 |
| `aLat PSNR` (float64) | `≥ 26.0 dB` | `24.0–26.0` | `21.0–24.0` | `< 21.0` | 音频潜空间保真度 |
| `SSIM` | `≥ 0.85` | `0.75–0.85` | `0.65–0.75` | `< 0.65` | 结构相似度 |
| `Sharp / HF` | `≥ 0.95 / 0.90` | `0.88 / 0.75` | `0.80 / 0.60` | `< 0.80 / 0.60` | 边缘锐度与 2D-FFT 高频能量 |
| **CIELAB `C*` / HSV `Sat`** | `≥ 0.96×` | `0.93–0.96×` | `0.86–0.93×` | `< 0.86×` | 全片与后 1/3 `Late` 取严 |
| **对比度 `L_std`** | `≥ 0.96×` | `0.93–0.96×` | `0.86–0.93×` | `< 0.86×` | 捕获量化/稀疏发灰发平最敏感 |
| **黑位 / 高光 `Δp02 / Δp98`** | `≤+0.006 / ≥-0.025` | `≤+0.012 / ≥-0.050` | `>+0.012 / <-0.050` | `>+0.025 / <-0.100` | 暗部起雾抬升与高光压低 |

> **自动溯源标签 (`color_tone.attribution`)**：
> - `VAE_OR_RANGE_DRIFT`：首帧 `Frame 0` 即偏离 `>5%`，优先排查 VAE 解码或 MP4 色彩范围；
> - `DIT_LATE_CONTRAST_DECAY`：首帧正常、尾段下滑，定位为 DiT 量化/稀疏去噪轨迹衰减（确认是否开启 `--h3_final_adaln int8`）。

---

## 二、Gate 2 联动 Gemini 多模态审计（供 Agent 执行）

当需要执行完整感知质检时，按以下 3 步调用 `gemini_video_qc_prompt_v2_1.md`：

1. **Stage 0（每个 Case 仅跑一次并缓存）**：
   - 使用 `BASE_AUDIT_SYSTEM_PROMPT`，输入 `S0_base.mp4` + `S0_base` 运动峰值条带 + 参考图；
   - 产出并缓存 `base_inherent_defects`（基线固有瑕疵清单），防止把 BF16 原版毛病误算成优化退化。
2. **Stage 1（全量初筛）**：
   - 使用 `CANDIDATE_QC_SYSTEM_PROMPT_V2_1`，向多模态评审模型提供：
     - 候选视频 `.mp4`（读取画面与音频轨，建议 `4.0 / 2.5 / 2.0 FPS` 对应 `5s / 10s / 15s`）
     - Gate 1 产出的 `_crop.jpg`（1:1 盲排）、`_motion.jpg`（运动峰值 4 帧）、`_cuts.jpg`（切镜条）、`_mel.jpg`（0–12 kHz 频谱）
     - Gate 1 JSON 中的数值摘要（含色彩影调与 `pro_triggers`）+ Stage 0 基线固有瑕疵清单 + 该 Case 完整扩写提示词（来自 `benchmarks/h3_950dt_inputs/prompts/`）
   - 严格按文档内 2.2 节 JSON Schema 收集 `V1–V6 / A1–A3` 结论。
3. **Stage 2（自动 Pro 升级复核）**：
   - 当 Gate 1 JSON 中 `pro_triggers.on_flash_pass`（初筛 `PASS` 但量化告警）、`pro_triggers.on_flash_warn`（初筛 `WARN` 但量化重度告警防漏杀 `FAIL`）或 `pro_triggers.on_v6_pass_conflict` 为 `true` 时，自动换更强模型（如 `pro`）二次复核并覆盖结论。
