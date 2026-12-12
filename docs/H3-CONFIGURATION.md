# H3 统一配置与组件边界

[文档目录](README.md) · [架构](ARCHITECTURE.md#configuration-flow) · [CUDA](H3-CUDA.md) · [NPU](H3-NPU-DEFAULT.md)

参数定义在 `adaptor/config.py`，默认值、组合与资产匹配在 `adaptor/validation.py`，加载装配在 `adaptor/load_pipe.py`。本页集中解释配置规则，不重复各入口的完整启动命令。完整参数以对应入口的 `--help` 和源码定义为准。

RTX 5090 32G 与 NPU B3 64G 的成对 Ref2VA 脚本、服务 JSON 和参数对照集中在[硬件配置方案](H3-VIDEO-QUICKSTART.md#hardware-profiles)。硬件方案使用同一套模型组件与参数检查，不增加新的加载入口。

<a id="priority"></a>
## 配置优先级和生命周期

- 预设补齐未指定的选项，显式正/负参数优先；JSON 布尔值使用 `true/false`，不要使用字符串。
- 服务的显式 CLI 参数覆盖同名启动 JSON。配置文件路径由部署方填写，shell 的资产变量不会自动替换 JSON。
- `matmul_quant`、`atten`、并行、组件后端、固定模型和 LoRA 是启动配置，更改后重启。逐请求字段只处理 prompt、素材、支持的时长/尺寸和采样请求，不允许覆盖启动量化、attention、布局或权重路径。
- 不兼容组合在模型加载前或运行前明确拒绝；请求错误不自动重试、裁图、降分辨率或切换精度。

<a id="switches"></a>
## 组件默认实现与保留配置

本地投影、请求内条件复用、输入 Token Refiner SP、视觉 SP、视频 VAE 编码并行和音频编解码并行由各组件自动管理，不再提供聚合预设或对应单项开关。CLI、JSON 和程序调用会拒绝已删除的选项，避免静默忽略旧配置。

兼容 CUDA FP8 原生 SP8 的主 Transformer 还会自动选择 RMSNorm/AdaLN/门控残差融合、BF16 SwiGLU 和请求内 RoPE 表复用，设备与布局限制见 [CUDA 组件默认实现](H3-CUDA.md#dit-fusions)。旧分支的 `h3_cuda_dit_fusions` 开关不再保留；这些实现从 `matmul_quant` 和组件兼容条件推导，不增加 CLI、JSON 或环境变量开关。

默认组件 SP 使用已建立的 SP2/4/8 或实验布局中的共享组件组，要求 BF16 模型接口。单卡、DP 布局、其他数据类型、FSDP/infinite-vram 管理时保留原组件路径。视觉和 Token Refiner 还检查头数可整除；VAE 保留原 tile 网格、拼接和卷积 halo，仅对支持的输入形状分派任务。缓存只存在于单次请求，结束或异常后释放。

| 归属 | 默认行为 | 保留的用户配置 |
|---|---|---|
| Transformer | 本地输入/输出投影、条件复用、输入 Token Refiner SP | attention 算子、模型量化方案和 FFN 分块 |
| 视觉编码器 | 按图像边界执行完整上下文 SP | 输入素材和尺寸 |
| 视频 VAE | 编码时按原 tile 分派 | `h3_vae_backend`、组件来源、量化与 Torch Compiler |
| 音频 VAE | 编码卷积并行、受支持的长音频解码并行 | 保持原 FP32 精度和非支持形状的原实现 |
| 运行时 | 按组件需求建立并行组 | DiT 布局、文本 TP、通信精度、内存策略 |

`--h3_dit_residency resident/conditioning/reference/auto` 独立管理显存策略，普通 H3 Base 默认 `resident`；省略参数与显式指定 `resident` 的执行策略相同。NPU B3 的推荐 Ref2VA 脚本与 JSON 显式选择 `auto`。加载器不再隐式安装 DiT 分块 offload，`inherit` 已删除。

`conditioning` 在文本/视觉编码期间暂存 DiT 到 CPU，结束后恢复；`reference` 延迟到第一次 DiT 计算前恢复，二者仅支持 Ref2VA。Refiner 协调器继续负责两阶段驻留，拒绝叠加 `conditioning/reference`。显式选择 FSDP/infinite-vram 时由其管理权重，默认策略不覆盖它们，并拒绝额外指定 H3 驻留策略。

组件默认实现不选择主干量化、稀疏 attention、视频解码模式或输出尺寸。CUDA 的 `sage-fp8-full-parallel` 名称保留为硬件精度/算子预设，组件默认行为不依赖它。

<a id="npu-auto-residency"></a>
### NPU Ref2VA 自动驻留

`auto` 复用已有驻留参数，每次请求在参考素材归一化后选择 `resident` 或 `reference`。framework 根据实际文本、图像、视频及音频形状计算条件 token、DiT 总 token、最大单段视频 FP32 输入字节数、最大音频样本数和音频编码次数；adaptor 只负责标定策略与请求生命周期，不按素材文件大小或文件数量猜测显存。

策略 `b1-64g-v1` 的候选范围如下，各项上限须同时满足：

| 输入类别 / 策略 | 条件 token | DiT 总 token | 最大视频字节数 | 最大音频样本数 | 音频编码次数 |
|---|---:|---:|---:|---:|---:|
| 纯图像，resident | 114194 | 336664 | 0 | 0 | 0 |
| 含视频或音频，resident | 104698 | 408728 | 1535901696 | 165888 | 4 |
| 其余输入，reference 的标定范围 | 144873 | 471153 | 4273274880 | 480256 | 3 |

`reference` 在文本/视觉和参考 VAE 编码前将已有 DiT 权重移到 CPU，在第一次 DiT forward 前恢复，不重新加载或量化权重。策略不修改启动参数，因此服务缓存键保持 `auto`，连续大小请求之间不残留上次选择；同一 pipeline 拒绝并发请求。若权重暂存后请求失败且未恢复，保留原异常并要求重启 worker，避免下一次请求使用不完整状态。

标定来自八卡 Ascend 910B1、64 GiB/卡的特定输入，输出为 1344×768、24fps、124–362 帧。推荐 B3 配置复用该候选策略，当前提交没有 B3 整网容量或时延验收。各维度上限并不证明范围内所有组合都能通过，也不保证固定显存余量；超出输入范围或输出几何范围时仍选 `reference`，记录 `within_calibration_limits=false` 并警告容量未验收。`H3_NPU_RESIDENCY` 日志只记录规模与选择，不记录 prompt 或素材内容。

`auto` 仅支持 NPU Base Ref2VA：world/SP/文本 TP 均为 8、BF16 接口、`matmul_quant=int8`、`atten=vc`、`h3-opts all`、PHAA7、20 次实际 DiT、`max` 参考图处理、FFN 不分块、tiles 和 `vae_matmul_quant=none`。不叠加 FSDP、分块 offload、2K Refiner、条件重叠、Turbo、额外 LoRA 或 DiT 缓存。启动时拒绝不同配方；需要其他量化、attention、融合或 VAE 组合时，显式改为 `resident/conditioning/reference` 并单独验证。例如：

```bash
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh \
  --h3_dit_residency reference --h3-opts none
```

PHAA7 用于这一容量配方，不代表对所有小输入更快。CUDA 推荐配置仍使用 PHAA2 / resident；NPU T2VA、I2VA/FL2VA 的通用入口仍使用 PHAA2 / resident。

<a id="input-refiner"></a>
## 输入 Token Refiner

输入 Token Refiner 处理条件序列，与 2K 超分 Refiner 是不同模块。SP 由组件按布局自动选择；attention 和线性层量化分别使用统一参数：

| 轴 | 参数 |
|---|---|
| Attention | `--atten none/cudnn/sage/...`，由 framework 映射到组件 |
| 线性层量化 | `--matmul_quant none/fp8/int8/int4/mxfp4`，按设备和模型检查支持范围 |

CUDA `atten=sage` 在主 DiT 使用 Sage，在支持组件 SP 的输入 Refiner 使用 BF16 cuDNN；`atten=cudnn` 两者均使用 cuDNN；`atten=none` 两者使用基础 SDPA。NPU `atten=vc` 两者经 VC 管理器执行，并保留其形状检查和回退。单卡或不支持组件 SP 时，输入 Refiner 保留原组件路径并跟随全局管理器；启动日志记录实际映射。

`h3_input_refiner_attention` / `h3_cuda_input_refiner_attention`、`h3_input_refiner_ffn` / `h3_cuda_input_refiner_ffn` 以及 `h3_cuda_precision` 均已删除，旧 CLI/JSON 会明确报错。attention 改用 `atten`，线性层量化改用 `matmul_quant`；两者各自选择策略，省略时由模型或硬件预设补齐，显式 `none` 始终优先。迁移时按下表保留模型的层级量化范围，FFN 不再单独指定精度。

| H3 方案 | 主 DiT | 输入 Token Refiner |
|---|---|---|
| CUDA `matmul_quant=fp8` | 原有 QKV、输出投影和 FFN 使用 FP8，原有文本 TP8 FP8 路径保留 | 只量化 FFN；attention 投影、归一化等保留 BF16 |
| NPU `matmul_quant=int8` | 按原 H3 层规则量化，保留 AdaLN、入口、输出等排除项 | 整个模块保留 BF16 |
| `matmul_quant=none` | 保留原线性层精度 | 保留原 FFN 精度 |

x_base 提供量化算子，framework 确定 H3 的层范围和并行适配，adaptor 依据统一参数装配。CUDA FP8 在模型准备阶段执行，通用 NPU 量化步骤不会再次量化这些模块。VAE 使用独立的 `vae_matmul_quant`，通信精度仍由 PHAA/TP/CP 参数管理。

`--h3_refiner_ff_chunk_size` 默认为 0（不分块），NPU 推荐脚本和服务配置均使用此默认值，不再按 Ref2VA 任务固定设置 2048。非零值为 128–32768 间的 128 倍数，只分块逐 token 前馈计算，不缩短 attention 上下文。

RTX 5090 Ref2VA 遇到条件 FFN 显存压力时，可显式设置分块大小，见 [CUDA 按需分块](H3-CUDA.md#input-refiner-memory)。FP8 FFN 的激活缩放按每次调用计算，分块可能改变缩放范围，需要按实际输入对照数值、耗时和峰值显存；不以分块大小推断质量或性能收益。

<a id="parallel"></a>
## DiT 并行布局

| `h3_parallel_mode` | 布局 |
|---|---|
| `sp` | 原生序列并行，默认布局 |
| `tp_cp` | 常规 TP×CP；CP 使用 Ulysses Token/Context 轴，不是 CFG batch 轴 |
| `tp_sp` | SP8 中的 TP2 线性桥接；不是额外 TP2×SP8 的 16 卡网格 |
| `tp_cp_shared` | 同组八卡线性 TP8 / attention CP8，卡数不按 8×8 相乘 |

`--h3_dit_tp` 选择分片数，`--h3_tp_comm bf16/fp8` 与 `--h3_cp_comm auto/bf16/fp8` 选择传输。共享布局要求两种传输精度一致，不能叠加独立 PHAA FP8 打包。FP8 包大小使用 `--h3_tp_comm_chunk_elements`，默认 262144。

旧 `--h3_cuda_linear_tp 2` 解析为 `tp_sp`。`--h3_parallel_warmup_mib` 默认为 0，非零资源预热用于支持的实验布局并计入初始化。这些实验布局不由默认 SP8 预设开启；owner/table、驻留、任务和设备限制由参数检查共同确认。

<a id="phaa"></a>
## CUDA PHAA 与包对齐

`--h3_cuda_phaa_fp8` 控制 FP8 传输；`--h3_cuda_phaa_direct_pack` 控制直接打包。直接打包移除中间连续副本，不移除原 Q/K/V、权重或发送/接收缓冲，也不等于零拷贝。

默认 CUDA 全并行预设为同步 FP8 peer 包选择 Align16。设置 `XGEN_PHAA_FP8_ALIGN16=0` 并重启可单独关闭；所有 rank 必须一致。NPU、BF16 传输和独立异步 FP8 实现不使用此布局。需要 BF16 通信时显式关闭 PHAA FP8 和直接打包，或选择不启用它们的配置；线性层量化不隐式决定通信精度。

## NPU Ref2VA keep_steps

默认 `h3_keep_steps=100`，在任意去噪步数下关闭参考视频画面裁剪。MiniMax-H3 Base 的 NPU Ref2VA 可显式传 `--h3_keep_steps 6`，前 6 次 DiT 使用完整参考条件。从第 7 步起移除参考视频画面，使用根据剩余素材重新编码的文本条件，并保留参考图片、参考音频和当前生成 latent。纯图片 Ref2VA 维持完整去噪。HTTP 请求可通过 `h3_keep_steps` 指定步数，传 `100` 或 `null` 均可关闭裁剪。包含视频参考的输出应按场景验收画面和声音。

<a id="adaln"></a>
## AdaLN 表和 owner

| 参数 | 含义 |
|---|---|
| `--h3_cuda_adaln_mode auto` | CUDA 全并行预设选择配对表；其他配方按自身规则解析 |
| `--h3_cuda_adaln_mode table` | 显式使用表 |
| `--h3_cuda_adaln_mode owner` | 原始权重实时计算，不使用 stripped checkpoint |
| `--h3_cuda_adaln_dir` | 含 `transformer/` 和 `tables/` 的 CUDA 资产目录 |
| `--transformer_path` + `--adaln_cache_file` | 显式固定配对，不同时使用资产目录模式 |

权重、工作流、步数、scheduler shift 与相关 LoRA 必须匹配。CUDA 目录模式按请求的实际步数和条件选择对应表；固定表只接受其执行次数，路径不能成为任意请求字段。表模式限定原生 SP；实验 TP/CP 使用其要求的 owner 路径。

局部查表的数值一致性不代表整个生成链路逐位一致。准备工具和路径集中在 [模型资产](H3-MODELS.md#adaln-cuda)。

<a id="vae"></a>
## 视频和音频 VAE

`--h3_vae_backend legacy/partition/tiles` 选择视频后端。CUDA 推荐 FP8 和 NPU Base 推荐入口默认 tiles；其他低层入口按自身配置，显式设置优先。

| 选项 | 解码策略 |
|---|---|
| `legacy` | 保留既有解码路径和框架适配 |
| `partition` | VAEManager 按卡数划分 latent 画布，各卡解码子画布，再按补边、裁剪和混合规则拼接；要求 `sp > 1` |
| `tiles` | 保留 Diffusers VAE 的既定 tile 网格和混合规则，将 tile 任务分给各卡，分块输出并通过有界缓冲编码 MP4 |

启动参数、JSON 和脚本环境变量统一使用这三个值，不再接受旧模式名称。`partition` 与 `tiles` 都有并行和流式输出能力，区别在计算切分策略。

所有视频后端共用 Diffusers 的 VAE 组件加载：`--pretrained_model_name_or_path` 提供主模型，索引声明组件类和来源；官方 H3 使用 `vae/` 下的 `AutoencoderKLMiniMaxH3`。Tiles 复用 `pipe.vae`，在现有时序分块、空间 tile 和 blend 接口上适配流式输出，不再搜索原生模型目录或另外加载 decoder。资产准备见 [VAE 组件](H3-MODELS.md#vae-component)。

`--h3_vae_model_path` 仅用于显式替换 Diffusers VAE 组件，由 `load_components` 覆盖 `vae` 来源，其他组件仍使用主模型；目录或组件仓库根中应包含兼容的配置和权重。无需单独授权开关。Tiles 的 `--vae_matmul_quant` 必须为 `none`（参数默认值）。shell 对应可选 `H3_VAE_MODEL_PATH` 和 `H3_VAE_BACKEND`。

Tiles 保留 Diffusers 的 tile、时序重叠、padding 裁剪和像素归一化规则；多卡分派现有空间 tile，空闲 rank 参与同一轮收集。只有输出 rank 将最终帧转换为 RGB8，异步传输并编码。切换后端或组件来源需要重启常驻服务。`--h3_cuda_vae_sp` 只用于其支持的 CUDA 旧解码路径，不控制 tiles 的 tile 并行。

音频 VAE 始终按 FP32 加载和计算，并关闭外层 autocast。视频分块、DiT 量化和参考素材规模不会自动降低音频精度。

<a id="compiler"></a>
## 可选 VAE Torch Compiler

`--h3_vae_torch_compile` 默认关闭，仅支持 CUDA tiles 的 decoder tile 子图。DiT、Sage、PHAA、文本 TP 和请求收集流程不编译。NPU、legacy/partition 会拒绝此选项。

初次编译和新 shape 的编译成本应与常驻执行分开。服务启动 JSON 或 CLI 可设置，变更后重启；默认关闭时保持原执行路径。

<a id="reference-images"></a>
## Ref2VA 参考图片缩放

`--h3_reference_image_resize_mode` 与 `--h3_reference_image_short_edge` 二选一，仅用于支持的 Ref2VA Base。两种编码器读取同一归一化图片，缩放保持比例并对齐到 32 倍数。

| 模式 | 行为 |
|---|---|
| `diffusers` | 短边缩到/放大到 2048 |
| `max` | 只在短边超过 2048 时缩小 |
| `match` | 只在面积超过输出画布时缩小 |

Ref2VA Base 离线 CLI 和 HTTP 在两项都未设置时统一默认 `max`：仅在参考图短边超过 2048 时缩小，小图不主动放大，尺寸仍对齐到 32 倍数。显式选择 `diffusers`、`match` 或固定短边时按指定配置执行；其他任务和 Refiner 不应用该默认值。固定短边是 32–2048 的整数、32 的倍数，改变参考细节，不是等价数值优化。

这些是启动选项，不是生成请求字段。T2VA/I2VA 和 Base+2K Refiner 不接受当前显式参考图尺寸覆盖。

<a id="condition-overlap"></a>
## 条件准备重叠

`--h3_condition_overlap` 默认关闭，可让参考 VAE 编码与 Qwen 文本/视觉准备重叠。仅适用于 CUDA/NPU 的 H3 Base Ref2VA 原生 SP，排除 Image、T2VA/I2VA、2K 协调器和 TP/CP 实验布局。

两支条件完成后才进入 DiT，不增加采样、不裁图、不改现有精度/offload。`--h3_condition_overlap_timeout` 默认 600 秒，只约束条件等待，不是总请求超时。重叠可能增加同时驻留的条件和权重峰值。

离线追加 `-- --h3_condition_overlap`；服务在启动 CLI 或 JSON 设置。JSON 已开启时，显式 `--no-h3_condition_overlap` 才覆盖关闭，所有预设都不会自动启用它。

<a id="refiner"></a>
## 2K Refiner

`--h3_refiner` 默认关闭。`--h3_refiner_weights` 指向源包，`--h3_refiner_prepared` 指向已合并权重、表和 manifest；`--h3_refiner_seconds` 接受 5/10/15，`--h3_refiner_loading prefetch/sync` 选择权重加载方式。

NPU 支持各自配对的 T2VA、I2VA、Ref2VA；CUDA 2K 保留独立 I2VA packed NVFP4 路线。一个实例固定工作流、后端和模型资产。初始化失败后需重启，不复用半初始化状态。

应用编排在 adaptor，Base → Refiner 的模型计算顺序在 Pipeline；不开启时不加载 Refiner。输入 Token Refiner 的 chunk 或 SP 开关不会启用 2K。启动和输出规格见 [视频](H3-VIDEO-QUICKSTART.md#refiner)。

<a id="attention"></a>
## NPU 可选 Base attention

`--h3_attention legacy/spark/veda` 选择 Base 局部适配器，默认 `legacy` 保留普通 `--atten` 路径。Spark/Veda 需要兼容的 Ascend Triton、CANN、CMake 和固定的可选源码：

```bash
git clone https://github.com/Huage001/Ascend-H3.git optional/Ascend-H3
git -C optional/Ascend-H3 checkout e02a57325029e67eafaf67d64b3d62a330f1e8d4
export PYTHONPATH="$PWD/optional/Ascend-H3/src:$PWD/x_diffusers:$PWD/x_base${PYTHONPATH:+:$PYTHONPATH}"
export H3_ASCEND_CACHE="$PWD/model-cache/h3-attention-native"
python -c "from h3_ascend.build import build; build('spark',soc='Ascend910B1'); build('veda',soc='Ascend910B1')"
```

先加载实际部署环境的 CANN，按真实 SoC 调整构建参数，保留源码及内核许可。构建产物依赖 ABI，不跨环境直接复用。

Spark 需要在启动 Python 前显式选择兼容的 `TASK_QUEUE_ENABLE=1` 或 `0`，不兼容模式会在加载前拒绝。Veda 需要 `--h3_veda_predictor`；离线 `--h3_veda_sparsity` 接受 0.7 或 0.9，具体任务、时长、分辨率和组合由 validation 限定，不能任意替换默认 attention。

适配器只改变受支持的 Base attention，不自动改变 Refiner、VAE、LoRA 和采样。算子/预测器配置改变或执行失败后重启，回退使用 `--h3_attention legacy` 并恢复相应队列环境。

<a id="turbo"></a>
## Turbo 与 LoRA

Turbo8 要求预合并的 LightX2V Transformer、匹配 AdaLN 表和 `--num_inference_steps 8`；当前受限于支持的 NPU 5 秒横屏 T2VA 组合，具体 attention 和 Refiner 组合单独校验。准备命令见 [可选资产](H3-MODELS.md#optional-assets)。移除开关时同时恢复原 Transformer、表和步数。

`--h3_turbo_sla_lora` 使用模型对应的 LoRA 与训练 Euler 调度；其步数和 scheduler 契约由专门校验处理，不能套用普通表文件名来推断。LoRA 不允许在常驻请求中悄悄换用；Turbo8、其他 LoRA、缓存、packed 和精度组合的限制以 validation 为准。

<a id="observability"></a>
## 观测与故障处理

检查实际启用能力、fallback、条件与组件计数、采样步数及设备状态。H3 请求结束后释放临时输出并回收空闲 allocator 缓存，`H3_REQUEST_MEMORY_RELEASE` 记录同步/回收耗时和前后 allocated/reserved；它不会卸载仍被引用的常驻权重，也不能消除请求内部的所有 OOM。

功能检查应覆盖输出文件、完整解码、输入顺序、时序边界和异常后状态。设备容量、生成内容质量和服务端到端表现需要各自验证，不能从开关名称或局部算子通过推断。
