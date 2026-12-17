# 910B3 八卡离线推理与五图性能配置

[项目首页](../README.md) · [新机安装](H3-VC-INSTALL.md) · [模型资产](H3-MODELS.md#base) · [独立版与 Omni 对照](H3-NPU-V073-HANDOFF.md)

以下面向独立 xGen 的 MiniMax-H3 Base Ref2VA，8 × 910B3，64 GiB/卡。首次使用先完成[安装及制表](H3-VC-INSTALL.md)。**推荐使用 `omni` 噪声和 `int8` 末层**。复核 2026-12-13 历史样片时才用下文的兼容参数。

| 目标 | 入口 | 驻留和计时 |
|---|---|---|
| 标准五图 5 秒性能复现 | B3 示例 `performance` | 固定 peak，同一进程组预热 1 次、正式 3 次，自动验收 |
| 自有五图的性能测量 | `tools/h3_sp8/xgen.sh peak image5 3` | 同一组 peak 参数。换图或改 prompt 后单列耗时 |
| 单次生成、可变数量或混合参考 | B3 示例 `auto`，无参数时也走此路径 | DiT 按输入选择，文本按需加载，不开条件重叠。单次启动包含初始化 |
| 同机跨后端对照 | `tools/h3_sp8/xgen.sh matched all` | 按需加载文本，关闭重叠，另需参考视频。见[对照协议](H3-NPU-V073-HANDOFF.md#measurements) |

<a id="run"></a>
## 1. 运行标准五图

从 xGen 根目录执行。使用交接方单独提供的 `inputs/`，包含原始 `prompt.txt` 和 `ref01.png` 至 `ref05.png`。不要改名换序、重编码图片或手动重写提示词。仓库仅提交[输入哈希](../tools/h3_sp8/inputs.sha256)。纯图模式只检查这六项，不需要 MP4。若使用交接包，在上级目录执行 `sha256sum -c SHA256SUMS` 核对文件完整性。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source build/h3-npu/env.sh
export H3_MODEL="$(cd ../weights/base && pwd -P)"
export H3_DIT="$PWD/model-cache/base-ref2va"
export H3_ADALN="$PWD/model-cache/ref2va-21step.safetensors"
export H3_INPUTS="$(cd ../inputs && pwd -P)"
export H3_NOISE_MODE=omni H3_FINAL_ADALN=int8
export HF_HUB_OFFLINE=1
python tools/check_h3_npu.py --assets
python tools/h3_sp8/cases.py --check-image5 "$H3_INPUTS"
npu-smi info
```

确认 0–7 卡均已分配且无其他进程。若当前 shell 仍只可见安装时的一张卡，按实际分配切换至八卡环境。每轮使用新输出目录。

```bash
export H3_RUN="$PWD/outputs/b3-image5-$(date +%Y%m%d-%H%M%S)"
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh performance
```

[B3 示例](../example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh)在启动前校验六项输入，调用[独立版 peak](../tools/h3_sp8/xgen.sh)和[原生驱动](../tools/h3_sp8/run_xgen.py)，完成后自动执行 `verify.py --image5-benchmark`。不传 `H3_RUN` 时脚本打印生成的目录。预热和三次正式请求共用同一个进程组及模型管理器。

<a id="verify"></a>
## 2. 如何判定复现结果

**推荐配置的参考值**　2026-12-17，V0.7.3 `6c8d1d1` 加本次安装与启动入口更新，8 × 910B3，CANN 9.1.0。预热 47.986 秒。三次正式生成含保存分别为 42.935、42.908、42.929 秒，**中位数 42.929 秒**，单卡最高分配 38.06 GiB。三条正式成片完整解码通过，与[同抽噪和末层设置的 r5-5](benchmarks/h3-v073-rain-sp8.json)独立版 SHA256 相同。该数值只覆盖这组输入，不作为所有机器的固定阈值。

| 证据 | 预期 |
|---|---|
| `inputs.json` | `matches_reference=true`，六个哈希与清单一致 |
| `run.log` | `noise mode=omni`、`final AdaLN mode=int8`、`enabled=expcast`、`int8pv=True` |
| 实际内核分支 | `p7=0 kg=1` 和 `p7=1 kg=32` 都出现，`S_real=48957`，`S_padded=49152`，未发现 SDPA 回退 |
| `metrics.jsonl` | `warm_image5` 后依次是 `image5`、`image5_2`、`image5_3`。三次正式 `seconds` 的中位数为主指标 |
| 三条正式 MP4 | 校验本轮 SHA256，FFmpeg 全长解码音视频。1344×768、124 帧、24 fps、32 kHz 双声道。5 秒档实际约 5.167 秒 |

重新检查已有结果不需要重跑模型。

```bash
python tools/h3_sp8/verify.py "$H3_RUN" --image5-benchmark
```

`seconds` 是模型就绪后的生成含保存时间。`wall_seconds` 是调用墙钟时间。不要把启动、首次加载、预热、媒体校验或 HTTP 开销计入热态中位数。`peak_allocated_gib` 是八卡中最大的单卡框架分配量。日志证明本轮走过对应分支，无法单凭标记确定每层执行次数。比较时另记设备、软件版本、权重来源、卡上竞争和全部正式耗时。

## 3. 性能配置详解

| 项目 | peak image5 参数与边界 |
|---|---|
| 任务 | Ref2VA，五图，`max` 缩放，`keep_steps=100`，20 步 Euler，shift 12/3，seed 42 |
| 精度 | 接口 BF16，DiT INT8，末层 AdaLN 缓存用 W8A8 投影，50 个主块读原表。输入 Token Refiner 保持 BF16，FFN 分块为 0 |
| 并行 | SP8、文本 TP8、PHAA7，Q/K/V 按 `2,3,2` 分组。HCCL buffer 512 MiB，确定性通信 |
| VC 与通信 | `H3_VC_ATTN_OPT=1`，v6 路径排在基础 OPP 之前。启用 Quant A2A 流水、f5 融合、lag 0、QK RoPE v2 模式 5 |
| PV 调度 | 从 0 编号，第 0 步 FP16-PV，第 1–2 步 8-bit PV，第 3–19 步 7-bit PV + K-Group 4096。每组 32 × 128 tokens，依赖实际形状 |
| 常驻 | `resident`、文本编码器和音视频编解码器常驻，INT8 权重 NZ 布局、残差融合、F2BC 和 SwiGLU 快路径 |
| 并发 | `--h3_condition_overlap` 与 `H3_PREPARE_LATENTS_OVERLAP=1`。peak 清除 `DEBUG_TIME`，设为字符串 0 仍会启用调试 |
| 编解码 | tiles、VAE 批量编码与分块、ViT 优化、`vae_matmul_quant=none`，MP4 ultrafast、CRF 18 |

[VC 与通信开关](../tools/h3_sp8/vc_env.sh)由 B3 入口共享，peak 的驻留和编码开关在 [xgen.sh](../tools/h3_sp8/xgen.sh) 中统一维护。`--atten vc` 和 `--h3-opts all` 只请求相关能力，实际执行要看日志。单独的 `omni` 表示噪声抽样规则，独立版无需启动 vLLM-Omni。

## 4. 自有输入和长序列

把自己的五图和提示词按同样命名放在单独目录。保留第 1 节的模型设置，改用以下命令。校验器将检查媒体与命中，输入不匹配的结果只能代表本次用例。

```bash
export H3_INPUTS=/path/to/my-five-images
export H3_RUN="$PWD/outputs/my-image5-$(date +%s)"
bash tools/h3_sp8/xgen.sh peak image5 3
python tools/h3_sp8/verify.py "$H3_RUN"
```

其他输入建议先用 `auto`。脚本读取 `H3_INPUTS/prompt.txt` 和 `refNN.png`，也可用 `--prompt`、`--reference_paths` 分别覆盖。参考视频或音频按模型要求显式传入并保留顺序。

```bash
export H3_INPUTS=/path/to/my-inputs
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh auto \
  --save_path "outputs/my-ref2va-$(date +%s).mp4"
```

加载新安装的 `env.sh` 后，auto 使用同一份 v6 和量化通信配置。没有配置覆盖路径时 auto 保留基础 VC 入口，并提示检测结果。不要将 `auto` 和 `--h3_condition_overlap` 组合。自动驻留依赖[标定条件](H3-CONFIGURATION.md#npu-auto-residency)，仍需按实际输入核对显存。不要把 peak 五图时延外推到混合参考、长序列或 HTTP 请求。

## 5. 历史数据的使用范围

[12 月 13 日记录](benchmarks/h3-v073-sp8.json)的 `42.895 s` 是 `legacy + bf16` 的三次中位数，最低 `42.821 s`。[12 月 14 日记录](benchmarks/h3-v073-rain-sp8.json)的五图 `r5-5` 使用 `omni + int8`，独立版 `42.951 s` 只测了一次。两组结果不能用于推导单个参数的收益。另机耗时会随软件、硬件状态和文件系统变化。

需要对照历史视频时，用标准六项输入和新目录，仅本次切换两项参数。

```bash
H3_RUN="$PWD/outputs/historical-$(date +%s)" H3_NOISE_MODE=legacy H3_FINAL_ADALN=bf16 \
  bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh performance
```

历史样片哈希只适用于该输入和对应设置。当前推荐配置会改变抽噪和末层计算，不要求与历史视频逐字节一致。
