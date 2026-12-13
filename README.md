# xGen

xGen 是面向 NVIDIA GPU 和昇腾 NPU 的音视频生成引擎，提供命令行、HTTP 和集成适配。MiniMax-H3 支持文字、首尾帧及图片/视频/音频参考生成；H3-Image 提供独立的图像生成与编辑。

[八卡实测](#h3-results) · [xGen 架构](#xgen-architecture) · [Omni 接入架构](#h3-backend) · [独立启动](#h3-standalone) · [Omni + xGen](#h3-omni) · [Agent 复现交接](docs/H3-NPU-V073-HANDOFF.md) · [其他平台与任务](#快速开始) · [文档目录](docs/README.md)

<a id="h3-results"></a>
## V0.7.3 · MiniMax-H3 八卡性能

在 **8 × Ascend 910B3，64 GiB/卡** 上，原有 vLLM-Omni 用户可以保留 HTTP 接口和模型加载方式，通过插件使用 xGen。本地离线生成可以直接用独立 xGen。

### 最快已测配置 · 五图生成 5 秒视频

2026-12-13 从本分支源码重编 8 个独立版融合库，并用下面两套启动脚本在同一台机器上顺序验证。相同五张图、提示词和 seed，20 步，均在预热后计时。[查看原始数值和输出哈希](docs/benchmarks/h3-v073-sp8.json)。

| 路线 | 正式耗时 | 最低值 | 单卡最大分配 | 计时范围 |
|---|---|---:|---:|---|
| [独立 xGen · peak](#h3-standalone) | 43.049 / 42.821 / 42.895 s，中位数 42.895 s | **42.821 s** | 38.06 GiB | 模型就绪后生成与保存 |
| [Omni + xGen · performance](#h3-omni) | 47.516 s，正式 1 次 | **47.516 s** | 29.00 GiB | 本机 HTTP 发起至 MP4 保存 |

本次插件比独立版全常驻中位数多 **4.62 s（10.77%）**，其中包括接口开销。独立版三次 MP4 均与下表 46.43 s 样本哈希一致。插件在不同生成请求间有波动，未判定画质或声音无损。单次最低值只代表当前测试条件。

### 2026-12-13 同机对照

| 输入 → 输出 | 原生 Omni | 上轮插件 | 本轮插件 | 独立 xGen | 本轮比原生省时 | 本轮比独立多用 |
|---|---:|---:|---:|---:|---:|---:|
| 五图 → 5 秒 | 80.34 s | 61.46 s | **48.38 s** | 46.43 s | 39.78% | 1.96 s · 4.22% |
| 五图 → 10 秒 | 180.07 s | 127.01 s | **111.89 s** | 109.63 s | 37.86% | 2.26 s · 2.06% |
| 五图 + 2.5 秒视频 → 5 秒 | 94.09 s | 73.95 s | **59.09 s** | 57.42 s | 37.19% | 1.68 s · 2.92% |

Base Ref2VA，SP8，1344 × 768，24 fps，124 / 243 帧，Euler 20 步，seed 42，全程保留参考。每条预热一次、正式一次。原生与上轮插件复用前一轮同机同请求样本。Omni 计本地 HTTP 发起至完整 MP4 保存，独立版计生成及保存。剔除服务外层后，本轮插件与独立版差距为 0.67%～1.61%。不同运行栈与噪声抽样顺序会影响结果，画面和声音需要单独验收。

### 已测最快记录与适用范围

独立 xGen 在[历史 rain 五图 5 秒测试](docs/H3-NPU-V072-HANDOFF.md)中，单次最低 42.982 s，三次正式中位数 43.177 s，DiT 中位数 38.617 s。本次 `peak` 让文本编码器常驻并重叠条件编码。三组对照采用可连续跑混合输入的 `matched` 配方，文本编码器按需加载。**2.06%～4.22%** 是对照配置下的差距。以上数据只覆盖单请求热态，不能直接推算并发吞吐、冷启动或更长视频。

<a id="xgen-architecture"></a>
## xGen 独立推理架构

命令行和 HTTP 服务共用 [x_diffusers](x_diffusers/README.md)。`adaptor` 负责校验参数、装配模型和放置权重，`framework` 执行条件编码、去噪和解码。ComfyUI 通过自己的适配层调用同一套 [x_base](x_base/README.md) 并行通信与计算算子。

[![xGen 独立推理架构。命令行和 HTTP 通过 x_diffusers 执行模型，ComfyUI 通过 x_comfyui 集成，两条路径共享 x_base 并支持 GPU 和 NPU。](docs/assets/xgen-architecture.svg)](docs/assets/xgen-architecture.svg)

<a id="h3-backend"></a>
## xGen 如何接入 vLLM-Omni

以 MiniMax-H3 的 `performance` 模式为例。左侧是服务启动时的插件注册流程，右侧是一次视频请求的执行路径。客户端仍通过 `POST /v1/videos/sync` 收到 MP4。

[![xGen 作为 vLLM-Omni 后端。插件在启动时注册 H3 Pipeline，在 Omni worker 内加速 DiT 和视频 VAE，Omni 负责请求调度、音频解码与 MP4 封装。](docs/assets/xgen-omni-backend.svg)](docs/assets/xgen-omni-backend.svg)

- **接入点**　[插件](x_vllm_omni/x_vllm_omni/plugin.py)在 Omni worker 内注册 `MiniMaxH3Pipeline` 和 `MiniMaxH3ModularPipeline`。Omni 管理加载、提示词、采样器、通信组和响应。无需另起 xGen 服务，也无需修改客户端或 Omni 源文件。
- **性能路径**　[DiT](x_vllm_omni/x_vllm_omni/dit.py)使用 QuantA2A、VcLaser v6 和融合算子。[驻留管理](x_vllm_omni/x_vllm_omni/resident.py)复用 NZ 格式权重，按实际时间步精确预计算 AdaLN，保留 CPU 主权重。[视频 VAE](x_vllm_omni/x_vllm_omni/vae.py)成对处理时间分块并批处理空间 tile。完整执行 20 步。
- **切换和回退**　安装插件后需设 `XGEN_OMNI_ENABLE=1`，启用时默认 `performance`。手动启动时设 `XGEN_OMNI_PROFILE=compatible` 可保留原生 DiT，设 `XGEN_OMNI_ENABLE=0` 可恢复原生注册。修改后重启。下方性能脚本显式固定最快已测档位，其他模式见[插件说明](x_vllm_omni/README.md)。

<a id="h3-standalone"></a>
## 启动独立 xGen

NPU 上的 MiniMax-H3 Base Ref2VA 默认按 Omni 的方式分别生成参考、视频和音频噪声。启用调度缓存时，末层 AdaLN 默认使用 Omni 的 INT8 投影，50 个 DiT 块仍读原表。旧表首次使用时需从同源 `$H3_MODEL/transformer_ref` 补算末层。复现历史配置可在下方脚本前设置 `H3_NOISE_MODE=legacy H3_FINAL_ADALN=bf16`，通用 CLI 使用 `--h3_noise_mode legacy --h3_final_adaln bf16`。

从仓库根目录执行。先按[交接文档](docs/H3-NPU-V073-HANDOFF.md#standalone)准备 CANN 9.1、PyTorch 2.10、VC-Attention、8 个融合库，以及同源的 Ref2VA 剥离权重和 21 点 AdaLN 表。`inputs/` 放 `prompt.txt` 与 `ref01.png` 至 `ref05.png`。每次运行指定新的输出目录。

```bash
export H3_MODEL="$PWD/weights/base" H3_DIT="$PWD/model-cache/base-ref2va"
export H3_ADALN="$PWD/model-cache/ref2va-21step.safetensors"
export H3_VC_ATTN_OPT_DIR="$PWD/build/vclaser_int8pv_override_Ascend910B3"
export H3_INPUTS="$PWD/inputs" H3_RUN="$PWD/outputs/xgen-peak-$(date +%s)"
bash tools/h3_sp8/xgen.sh peak image5 3
python tools/h3_sp8/verify.py "$H3_RUN"
```

[启动脚本](tools/h3_sp8/xgen.sh)在同一进程组先预热一次，再测三次。固定 PHAA7、INT8、VcLaser v6、DiT 和编解码器常驻。`peak` 为五图纯图参考开启条件重叠。复现上表则补齐参考视频，换新 `H3_RUN`，执行 `bash tools/h3_sp8/xgen.sh matched all`。

<a id="h3-omni"></a>
## 启动 vLLM-Omni + xGen

在**独立的 Omni 环境**中使用 v0.35.0rc1、PyTorch 2.13 和 CANN 9.3.0.P253。准备[与当前环境匹配的插件 wheel 及 Omni 原生完整权重](docs/H3-NPU-V073-HANDOFF.md#omni)。先确认 8 卡空闲，只加载可信模型。插件启动脚本会使用 `--trust-remote-code`。

```bash
# 终端 A，使用仅含本次构建结果的 dist 目录
python -m pip install --no-deps ./dist/xgen_vllm_omni-*.whl
export H3_OMNI_MODEL="$PWD/weights/omni" H3_PORT=19462
XGEN_OMNI_ENABLE=1 XGEN_OMNI_PROFILE=performance python x_vllm_omni/tests/check_install.py
mkdir -p outputs
set -o pipefail
bash tools/h3_sp8/omni.sh 2>&1 | tee outputs/omni-server.log
```

```bash
# 终端 B，等待 /health 成功后发送同一组请求
export H3_PORT=19462 H3_INPUTS="$PWD/inputs" H3_RUN="$PWD/outputs/omni-$(date +%s)"
curl -fsS "http://127.0.0.1:$H3_PORT/health"
python tools/h3_sp8/request.py image5
python tools/h3_sp8/verify.py "$H3_RUN" --server-log outputs/omni-server.log
```

[服务](tools/h3_sp8/omni.sh)固定 USP 8、Ring 1、文本 TP8、VAE tile 8、DiT INT8 和 50 层本地驻留。[请求脚本](tools/h3_sp8/request.py)直接调用 `POST /v1/videos/sync`。完整三组对比在新服务上将 `image5` 改为 `all`，只运行一次。新 Agent 可从[环境、构建、输入哈希、日志验收与故障排查](docs/H3-NPU-V073-HANDOFF.md)开始。

## 快速开始

在已有匹配的 PyTorch、CUDA 或 CANN/torch_npu、FFmpeg 环境中，从仓库根目录执行：

```bash
python -m pip install -e ./x_base --no-deps
python -m pip install -e ./x_diffusers --no-deps
python -m pip check
python tools/collect_env.py
```

`--no-deps` 不补齐环境。模型、工作流和 AdaLN 表须按 [模型与资产](docs/H3-MODELS.md) 配套准备；图像使用 [独立环境](docs/H3-IMAGE.md#environment)。

## 推荐配置

| 用途 | 入口与配置 |
|---|---|
| 八卡 CUDA Base 视频 | [Sage-FP8 全并行、tiles、BF16 AdaLN 表](docs/H3-CUDA.md) |
| 八卡 910B3 Ref2VA 性能复现 | [独立 xGen 与 Omni + xGen](docs/H3-NPU-V073-HANDOFF.md) |
| 其他 NPU Base 视频 | [VC、Ascend 融合、INT8、组件默认并行、tiles](docs/H3-NPU-DEFAULT.md) |
| 四卡 NPU 图像 | [H3-Image 六步、文本 TP4/W8A8 与图像专用优化](docs/H3-IMAGE.md#npu-profile) |

## H3 权重下载

视频：[Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [ModelScope](https://modelscope.cn/models/MiniMax/MiniMax-H3)。图像：[H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)。下载布局、固定资产版本和离线预处理统一见 [模型文档](docs/H3-MODELS.md)。

## 离线生成

以下为通用单次生成示例，均使用八卡、768P、20 步 Ref2VA。910B3 热态性能复现使用上方[独立版入口](#h3-standalone)。完成资产准备后，修改脚本中的模型路径、参考素材和完整 prompt，再选择对应硬件执行。

```bash
# RTX 5090
bash example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh
# NPU B3
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh
```

两份脚本及配套服务 JSON 是当前 5090/B3 的配置参考，参数对照见[推荐脚本](docs/H3-VIDEO-QUICKSTART.md#hardware-profiles)。`run_h3.sh` 保留为通用工作流启动器，旧单任务脚本保留为兼容示例。T2VA、首尾帧和 2K 的配套资产与命令见[视频指南](docs/H3-VIDEO-QUICKSTART.md)，图像入口见 [Image](docs/H3-IMAGE.md)。

上面的 B3 通用单次脚本使用 PHAA7 与 `h3_dit_residency=auto`，按输入规模选择 DiT 常驻或参考编码阶段暂存 CPU。性能复现脚本固定 `resident`。CUDA 5090 为 PHAA2 / resident。NPU 分档移植自 B1 64GiB 标定，适用范围和验收限制见[自动驻留](docs/H3-CONFIGURATION.md#npu-auto-residency)。

VAE 默认按主模型的 Diffusers 组件索引加载，`tiles` 复用 `pipe.vae` 做分块、并行解码和流式输出；仅替换组件时设置 `h3_vae_model_path`，用法见[统一配置](docs/H3-CONFIGURATION.md#vae)。

## 在线服务

按 [在线指南](docs/H3-ONLINE.md) 选择 Base、Refiner 或 CUDA MaaS，先填写对应启动 JSON。普通 HTTP 使用 `/generate`；MaaS V2 的字段和状态以 [API](server/video/MAAS-API.md) 为准。启动精度、并行和模型配置不能由逐请求字段覆盖。

## 架构与开发

通用算子/并行机制在 `x_base`，模型实现按模型收拢到 framework，加载装配和请求编排在 adaptor，文件和服务协议在用户入口。分层职责、H3 文件组织和检查方式见 [架构文档](docs/ARCHITECTURE.md)。

模块公共接口由 [x_base](x_base/README.md)、[Diffusers 集成](x_diffusers/README.md)、[示例](example/README.md) 和 [工具](tools/README.md) 各自维护。

[统一配置](docs/H3-CONFIGURATION.md) · [版本与迁移](docs/H3-VERSIONS.md) · [Agent 启动指南](.agents/skills/xgen-h3/SKILL.md)
