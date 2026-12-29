# MiniMax-H3 精度质检工具包（`tools/h3_qc` · v2.2）

本目录提供面向 **Ascend 950 DT / 910B3 × MiniMax-H3**（T2VA / I2VA / FL2VA / R2VA 单图与多图 · 5s / 10s / 15s · 横屏与竖屏 9:16）的**双层自动化精度验收方案**，供新 Agent 与工程师直接复用。

## 目录结构

```text
tools/h3_qc/
├── README.md                        # 本使用指南（v2.2）
├── h3_quant_audit.py                # Gate 1：确定性量化指标 + 双边防过锐 + 时序闪烁 + 基线锚定切镜熔融 + 取证拼图（v2.2）
├── gemini_video_qc_prompt_v2_2.md   # Gate 2：Gemini 多模态盲评 System Prompt（v2.2 · 主用）
└── gemini_video_qc_prompt_v2_1.md   # 历史基线归档（v2.1）
```

## v2.1 → v2.2 校准摘要（基于 V0.7.4 推单车 59 条人评回测）

1. **消除动态多切镜场景 87.5% Pro 误报**：将 `SSIM` 拆分为严重结构崩坏/翻转红线（`< 0.42`）与动态常规提醒（`< 0.46`，高稀疏 `< 0.48`），不再用静态场景 `SSIM < 0.70 / RGB PSNR < 16.0` 一刀切误触发 Pro；
2. **双边区间评分（防发糊/发灰 + 防过锐/伪影爆炸/暗部死黑）**：`Sharp`（`>1.35×/1.40×`）、`HF`（`>2.20×/2.60×`）、`L_std`（`>1.15×`）与 `Δp02`（`<-0.040`）全部补齐上限告警，彻底解决 BSA 画面扭曲 `HF = 3.89× / Sharp = 1.45×` 曾被误评 `G(优)` 的盲区；
3. **新增时序高频闪烁指标 (`temporal_flicker`)**：输出去切镜二阶时序差分 `d2_ratio`、边缘二阶抖动 `edge_d2_ratio` 与隔帧交替闪烁比 `alt_flicker_ratio`，专抓 BSA `mask_reuse=2` 闪烁与背景果冻扭曲；
4. **修复切镜熔融检测盲区 (`base_anchored_melt`)**：以已知 Base 切镜点 `±10f` 为干净远锚扫描 `[-8, +8]`，捕获 BSA 将硬切糊成 6–16 帧半透明叠影的长时熔融，并自动将该区间拼入 `_cuts.jpg`；
5. **Gemini Prompt v2.2 强化**：新增逐镜头「主体人数守恒 & 身份克隆」硬红线（专抓所有数值全绿但 1 女变 2 女的语义复制）、BSA 稀疏/多图 R2VA 专属崩坏清单、`V2` 防对比锐化误杀 BF16 基准原则、`static_grounding` 摩擦/惯性分级，以及 **ASR 漏字/吞字强制 `WARN` 规则**（凡盲听识别到实质性漏字、吞字或漏读核心产品名称/型号/术语词，即使基线同样漏读也至少标 `WARN` 并保留 `BASE_INHERITED`/`NEW_REGRESSION` 归因，不豁免为 `PASS`）。

## 双层分工（必读）

| 层级 | 工具 | 负责什么 | 何时跑 |
|---|---|---|---|
| **Gate 1（脚本层）** | `h3_quant_audit.py` | 精确计算 float64 潜空间 `vLat/aLat PSNR`、`SSIM`/`SSIM_p10`、**双边 `Sharp / HF`**、**时序闪烁 `temporal_flicker`**、**色彩影调 4 指标（CIELAB `C*`、HSV `Sat`、双边 `L_std`、`Δp02 / Δp98` 全片/前段/尾段/首帧）**、窗口切镜匹配与**基线锚定切镜熔融 (`base_anchored_melt`)**、音频高频/削波，并导出 1:1 裁剪图、运动峰值条带、切镜/熔融条带与频谱图。 | **日常优化 Loop 必跑**（单对数秒出数，做快速门禁与精准 Pro 触发） |
| **Gate 2（多模态 Prompt 层）** | `gemini_video_qc_prompt_v2_2.md` | 读入 Gate 1 精确量化指标 + 原片音画 + 取证拼图 + Stage 0 `S0_base` 固有瑕疵与主体清单，完成 `V1–V6 / A1–A3` 人眼/人耳对齐终审（含主体人数守恒、刚体穿模、稀疏扭曲闪烁、ASR/口型）与双轨归因（`BASE_INHERITED` vs `NEW_REGRESSION`），并按 `pro_triggers` 自动升级 Pro 复核。 | **阶段封板 / 新方案拍板 / 跨场景与客户案例验收** |

> **关键红线**：Gate 1 脚本负责**精确测量与精准触发 Pro 复核**，严禁用单一脆性阈值（如切镜数、`specMid`）一票硬覆写 Gate 2 感知结论；Gate 2 Prompt 严禁脱离脚本数值凭肉眼臆测像素统计，且严禁把 `HF > 2.2× / Sharp > 1.35×` 当成“更清晰”。

---

## 一、Gate 1 快速上手（`h3_quant_audit.py` v2.2）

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

```bash
python tools/h3_qc/h3_quant_audit.py \
  --manifest tasks.json \
  --evidence-dir outputs/qc_evidence \
  --workers 8 \
  --out-json outputs/qc_batch_report.json
```

### 3. 核心验收红线速查（v2.2）

| 指标与方向 | 优 (`G`) | 良 (`B`) | 警 (`W`) | 差 (`F`) | 说明 |
|---|---:|---:|---:|---:|---|
| `vLat PSNR` (float64) ↑ | `≥ 25.0 dB` | `23.0–25.0` | `21.0–23.0` | `< 21.0` | 视频潜空间保真度 |
| `aLat PSNR` (float64) ↑ | `≥ 26.0 dB` | `24.0–26.0` | `21.0–24.0` | `< 21.0` | 音频潜空间保真度 |
| `SSIM` ↑ | `≥ 0.75` | `0.55–0.75` | `0.42–0.55` | `< 0.42` | 结构相似度（`<0.42` 为严重扭曲/翻转断层） |
| `Sharp` ≈1（**双边**） | `0.95–1.28×` | `0.88–1.35×` | `0.80–1.40×` | `<0.80` 或 `>1.40×` | 低=偏糊，高=过锐振铃/扭曲 |
| `HF` (2D-FFT) ≈1（**双边**） | `0.90–1.85×` | `0.75–2.20×` | `0.60–2.60×` | `<0.60` 或 `>2.60×` | 低=抹平，高=高频伪影/扭曲爆炸 |
| **时序闪烁 `alt_flk / d2 / ed2` ≈1** | `≤1.07 / 1.35 / 1.30×` | `≤1.10 / 1.42 / 1.35×` | `≤1.13 / 1.50 / 1.45×` | 超出 `W` 上限 | 去切镜二阶闪烁（专抓 BSA 隔帧跳闪） |
| **切镜熔融 `excess_smear` →0** | `0–1 f` | `2–3 f` | `4–5 f` | `≥ 6 f` | 相对 Base 切镜点的额外叠影熔融帧数 |
| **CIELAB `C*` / HSV `Sat` ≈1** | `≥ 0.96×` | `0.93–0.96×` | `0.86–0.93×` | `< 0.86×` | 全片与后 1/3 `Late` 取严 |
| **对比度 `L_std` ≈1（双边）** | `0.96–1.12×` | `0.93–1.15×` | `0.86–1.25×` | `<0.86` 或 `>1.25×` | 低=发灰发平，高=过对比 |
| **黑位/高光 `Δp02 / Δp98` →0** | `p02∈[-.025,+.006]` 且 `p98≥-.025` | `p02∈[-.040,+.012]` 且 `p98≥-.050` | `p02∈[-.060,+.025]` 且 `p98≥-.100` | 超出 `W` 边界 | 防暗部起雾抬升、暗部死黑与高光压低 |

> **自动溯源标签 (`color_tone.attribution`)**：
> - `VAE_OR_RANGE_DRIFT`：首帧 `Frame 0` 即偏离 `>5%`，优先排查 VAE 解码或 MP4 色彩范围；
> - `DIT_LATE_CONTRAST_DECAY`：首帧正常、尾段下滑，定位为 DiT 量化/稀疏去噪轨迹衰减（确认是否开启 `--h3_final_adaln int8`）；
> - `DIT_CONTRAST_OVERSHOOT`：尾段对比过冲或暗部死黑（`L_std > 1.15×` 或 `Δp02 < -0.040`）。

---

## 二、Gate 2 联动 Gemini 多模态审计（供 Agent 执行）

当需要执行完整感知质检时，按以下 3 步调用 `gemini_video_qc_prompt_v2_2.md`：

1. **Stage 0（每个 Case 仅跑一次并缓存）**：
   - 使用 `BASE_AUDIT_SYSTEM_PROMPT`，输入 `S0_base.mp4` + `S0_base` 运动峰值条带 + 参考图；
   - 产出并缓存 `base_subject_roster`（逐镜头标准人数/服装/道具朝向）与 `base_inherent_defects`（基线固有瑕疵清单）。
2. **Stage 1（全量初筛）**：
   - 使用 `CANDIDATE_QC_SYSTEM_PROMPT_V2_2`，向多模态评审模型提供：
     - 候选视频 `.mp4`（读取画面与音频轨，建议 `4.0 / 2.5 / 2.0 FPS` 对应 `5s / 10s / 15s`）
     - Gate 1 产出的 `_crop.jpg`（1:1 盲排）、`_motion.jpg`（运动峰值 4 帧）、`_cuts.jpg`（切镜/熔融条带）、`_mel.jpg`（0–12 kHz 频谱）
     - Gate 1 JSON 数值摘要（含双边 `Sharp/HF`、时序闪烁、切镜熔融、色彩影调与 `alerts`）+ Stage 0 主体与瑕疵清单 + 完整扩写提示词
   - 严格按文档 2.2 节 JSON Schema 收集 `V1–V6 / A1–A3` 及 `v4_subject_count_check` / `background_warp_flicker` 结论。
3. **Stage 2（自动 Pro 升级复核）**：
   - 当 Gate 1 JSON 中 `pro_triggers.on_flash_pass`、`pro_triggers.on_flash_warn` 或 `pro_triggers.on_v6_pass_conflict` 为 `true` 时，自动换更强模型（如 `pro`）二次复核并覆盖结论。
