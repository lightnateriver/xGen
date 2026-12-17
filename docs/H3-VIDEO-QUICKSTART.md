# H3 视频生成

[文档目录](README.md) · [模型与资产](H3-MODELS.md) · [在线服务](H3-ONLINE.md)

MiniMax-H3 支持文字生成带声音的视频、首帧/首尾帧和图片/视频/音频参考。CLI 中首帧与首尾帧均使用 `fl2va` 工作流；启动脚本用 `i2va` 表示首帧入口。Ref2VA 使用独立权重。

当前推荐以 [`infer_minimax_h3_ref2va_cuda5090.sh`](../example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh)（RTX 5090）和 [`infer_minimax_h3_ref2va_npu_b3.sh`](../example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh)（NPU B3）作为 MiniMax-H3 视频推理的启动脚本与配置参考，先阅读[推荐脚本说明](#hardware-profiles)。两份脚本当前固定为八卡 Ref2VA；`run_h3.sh` 保留为 T2VA、首尾帧、Ref2VA 和 2K 等工作流的通用启动器，旧单任务脚本保留为兼容示例。

| 工作流 | 脚本参数 | 模型资产 |
|---|---|---|
| T2VA | `t2va` | FL2VA/Base Transformer 与表 |
| 首帧、首尾帧 | `i2va` | FL2VA/Base Transformer 与表 |
| 多媒体参考 | `r2va` | Ref2VA Transformer 与表 |

<a id="inputs"></a>
## 准备模型和输入

完成 [环境与资产准备](H3-MODELS.md)。以下变量用于后文的通用启动器 `run_h3.sh`；推荐的两份展开脚本直接在脚本内配置路径和 prompt。从仓库根目录运行，下面各命令独立启动八个 rank；按实际配置选择已分配的可见设备。

```bash
export BASE_MODEL=weights/base
export PROMPT_FILE=inputs/prompt.txt
export H3_BASE_STEPS=20
mkdir -p outputs
```

`PROMPT_FILE` 为 UTF-8 提示词。VAE 按 `BASE_MODEL` 的 Diffusers 组件索引加载，单独替换组件时才设置 `H3_VAE_MODEL_PATH`。20 指实际 Base DiT 次数；底层 CUDA/2K 脚本保留 50 步默认，因此本指南显式设置 20。步数变化时需要匹配的 AdaLN 表。

<a id="hardware-profiles"></a>
## 当前推荐脚本：RTX 5090 与 NPU B3

910B3 新机先完成[基础 VC、v6 与八库安装](H3-VC-INSTALL.md)。下面的 B3 参数对应 `auto` 单次生成。`H3_INPUTS` 指向仓库外的提示词和参考图目录，也可传入 CLI 参数。五图 5 秒热态计时使用[独立的 performance 入口](H3-NPU-BEST-CONFIG.md#run)。

以下方案以八卡、1344×768、24fps、20 次实际 Base DiT、seed42 和 `max` 参考图预处理为基线。离线脚本使用本地模型和素材。JSON 用于 HTTP 服务，维护启动策略与默认分辨率，prompt、参考素材、时长和 seed 由请求提供。

| 目标硬件 | 离线启动脚本 | 服务 JSON |
|---|---|---|
| RTX 5090，32G/卡 | [cuda5090.sh](../example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh) | [cuda5090 JSON](../example/diffusers/configs/h3_cuda5090_ref2va.example.json) |
| NPU B3，64G/卡 | [npu_b3.sh](../example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh) | [npu_b3 JSON](../example/diffusers/configs/h3_npu_b3_ref2va.example.json) |

| 配置 | RTX 5090 | NPU B3 |
|---|---|---|
| 运行后端与通信 | CUDA、NCCL | NPU、HCCL |
| 模型接口 | BF16 | BF16 |
| DiT 线性层 / attention | `matmul_quant=fp8` / `atten=sage` | `matmul_quant=int8` / `atten=vc` |
| 主 DiT 组件实现 | 兼容时自动融合 Norm/AdaLN/残差、BF16 SwiGLU，并复用请求内 RoPE 表 | 原有 Ascend 融合与回退规则 |
| 输入 Token Refiner | Sage 策略映射到 cuDNN，FFN 跟随 FP8 量化方案 | attention 经 VC 管理器，整个模块保留 BF16 |
| FFN 分块 | 默认 0，按需显式设置 | 默认 0，不注入 2048 |
| DiT SP / 文本 TP / PHAA | 8 / 8 / 2 | 8 / 8 / 7 |
| DiT 驻留 | resident | auto，逐请求选择 resident/reference |
| 视频 VAE | tiles、无 VAE 量化、组件来自主模型 | tiles、无 VAE 量化、组件来自主模型 |
| AdaLN 资产 | 主目录下 `xgen-adaln/ref2va` 的 Transformer 与 20 步表 | `model-cache/base-ref2va` 与 `ref2va-21step.safetensors` |

两套离线脚本都显式使用 124 帧；HTTP 沿用 `duration × 24` 的请求规则，5 秒请求为 120 帧，不使用离线脚本帧数覆盖服务契约。脚本与 JSON 统一使用 `matmul_quant` 和 `atten` 选择量化、attention；`h3_dit_residency` 与 `h3_refiner_ff_chunk_size` 分别管理驻留和 FFN 分块。输入 Refiner 的量化、attention 不再提供独立开关，具体层范围见[统一配置](H3-CONFIGURATION.md#input-refiner)。

NPU 的 `auto` 在模型完成参考素材归一化后计算规模，小输入保留 DiT 常驻，大输入在参考编码期间暂存到 CPU。此方案移植自 B1 64GiB 标定，B3 尚未做本次整网验收；阈值、配方约束和手动覆盖见[自动驻留](H3-CONFIGURATION.md#npu-auto-residency)。

```bash
bash example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh
```

两份展开脚本的 `--prompt` 已恢复完整的“月面宇航员破壳”示例，包含 `integrated_multimodal_description`、`overall_soundscape` 和 `non_diegetic_music` 三段。完整原文保存在脚本中；更换参考素材时同步修改描述，保留所需的画面、环境音和配乐内容。JSON 不保存这份 prompt，在线生成时通过请求的 `prompt` 字段提交完整文本。

展开脚本先切换到仓库根目录，模型、输入和输出的相对路径均以该目录为基准。末尾的 `"$@"` 原样透传额外参数，可在调用时追加 `--prompt` 覆盖内置文本；空格和换行应放在同一个引号参数内。`PROMPT_FILE` 由通用入口 `run_h3.sh` 读取，两份展开脚本通过编辑或覆盖 `--prompt` 设置文本。

每条命令独立选择一个目标环境。5090 如需控制条件 FFN 峰值，在对应脚本后追加 `--h3_refiner_ff_chunk_size 2048`；这不是 NPU 默认值，FP8 分块的数值和性能需另行对照。两套方案用于明确配置基线，配置解析与模拟启动检查不代表当前代码已通过 5090 或 B3 的整网精度、显存和性能验收。

<a id="cuda"></a>
## 通用启动器：CUDA 768P

默认选择 Sage-FP8 全并行、tiles 与 BF16 AdaLN 表。资产位于 `BASE_MODEL/xgen-adaln/fl2va` 或 `ref2va`。

```bash
bash example/diffusers/scripts/run_h3.sh cuda t2va 5 768p
bash example/diffusers/scripts/run_h3.sh cuda i2va 10 768p inputs/first-frame.png
bash example/diffusers/scripts/run_h3.sh cuda r2va 15 768p inputs/ref01.png
```

`cuda-5090` 与 `cuda` 的 Base 768P 默认相同。每条命令的时长可选 5、10、15；`OUTPUT_PATH` 覆盖输出路径。依赖、精度和 owner 回退见 [CUDA](H3-CUDA.md)。

<a id="npu"></a>
## 通用启动器：NPU 768P

先按 [NPU](H3-NPU-DEFAULT.md) 安装 VC 和融合算子，并准备 NPU 的配对资产。推荐启动环境如下；离线脚本为未设置的变量补默认值，在线服务应显式配置。

```bash
export TASK_QUEUE_ENABLE=2 COMBINED_ENABLE=1 MEMORY_FRAGMENTATION=1
export ENCRYPTION_WEIGHT=false OMP_NUM_THREADS=8 HCCL_BUFFSIZE=512
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True INF_NAN_MODE_FORCE_DISABLE=1
bash example/diffusers/scripts/run_h3.sh npu t2va 5 768p
bash example/diffusers/scripts/run_h3.sh npu i2va 10 768p inputs/first-frame.png
bash example/diffusers/scripts/run_h3.sh npu r2va 15 768p inputs/ref01.png
```

默认使用 VC、Ascend 融合、INT8 DiT、组件默认调度 和 tiles。T2VA/I2VA 使用 `model-cache/base-t2va` 与 `t2va-21step.safetensors`，Ref2VA 使用对应 `base-ref2va` 与 `ref2va-21step.safetensors`；`BASE_TRANSFORMER`、`BASE_ADALN` 可指定其他配对路径。

通用启动器在 NPU Ref2VA 下选择 PHAA7 / auto，T2VA 与首尾帧仍为 PHAA2 / resident。覆盖 `MATMUL_QUANT` 等标定配方参数时，须同时追加手动 `--h3_dit_residency resident/conditioning/reference`，其他 VAE 后端同理。

NPU B3 入口为 [`infer_minimax_h3_ref2va_npu_b3.sh`](../example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh)。加载安装环境、准备模型和配套缓存后，设置输入目录。目录中应有 `prompt.txt` 和按顺序编号的 `refNN.png`。

```bash
export H3_INPUTS=/path/to/my-inputs
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh auto
```

<a id="references"></a>
## 首尾帧与有序参考输入

首尾帧沿用 I2VA 资产，在额外参数中传 `--keyframe_last_image`：

```bash
bash example/diffusers/scripts/run_h3.sh cuda i2va 5 768p inputs/first-frame.png -- \
  --keyframe_last_image inputs/last-frame.png
```

Ref2VA 多参考文件按需要的素材顺序追加，之后再使用 `--` 分隔额外参数：

```bash
bash example/diffusers/scripts/run_h3.sh cuda r2va 5 768p \
  inputs/ref01.png inputs/clip.mp4 inputs/audio.wav
```

参考媒体支持最多 9 图、3 视频、3 音频，总数最多 12；媒体时长与音轨规则由参数检查执行。图片、视频和独立音频的次序及视频是否含音轨都会影响条件。参考图默认使用 `max` 短边上限预处理，分辨率不同于输出分辨率；可显式选择其他模式，缩放规则见 [配置](H3-CONFIGURATION.md#reference-images)。

<a id="refiner"></a>
## 2K Base → Refiner

2K 是独立的 Base、latent upscaler、Refiner 链路，不由 768P 优化开关自动开启。先完成 [Refiner 资产准备](H3-MODELS.md#refiner)。

```bash
export REFINER_WEIGHTS=weights/refiner
export REFINER_PREPARED=model-cache/refiner
export H3_BASE_STEPS=20
bash example/diffusers/scripts/run_h3.sh npu t2va 5 2k
bash example/diffusers/scripts/run_h3.sh npu i2va 10 2k inputs/first-frame.png
bash example/diffusers/scripts/run_h3.sh npu r2va 15 2k inputs/ref01.png
```

NPU Base 使用 20 次计算及对应 21 点表，Refiner 固定另做 3 步。输出为 2560×1440、24 fps，5/10/15 秒分别交付 120/240/360 帧。

CUDA 2K 保留实验性 I2VA 路线：另需 packed NVFP4 FL2VA Base、兼容算子和 CUDA 准备的 Refiner。不能直接套用 CUDA 768P 表资产；配置入口仍为 `run_h3.sh cuda i2va ... 2k`。Refiner 参数和固定工作流约束见 [配置](H3-CONFIGURATION.md#refiner)。

<a id="lifecycle"></a>
## 复用与输出检查

命令行每次启动一组进程；应用需常驻时使用原 InferenceManager 或 [HTTP 服务](H3-ONLINE.md)。同一模型实例可更换 prompt、素材和支持的时长，启动精度、并行布局和固定资产的变化需要重启。

视频和音频使用原生时序对齐，保存帧数按具体入口裁剪；例如 15 秒的原生生成可为 362 帧，在线交付为 360 帧。不要对所有入口使用同一帧数断言。

输出完成后检查 MP4、完整视频/音频解码和实际帧数。文件可解码、画面质量和音频质量分别评估；初始化、常驻生成及 HTTP 下载也分别计时。
