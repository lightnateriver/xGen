# xGen

xGen 是面向 NVIDIA GPU 和昇腾 NPU 的音视频生成引擎，提供命令行、HTTP 和集成适配。MiniMax-H3 支持文字、首尾帧及图片/视频/音频参考生成；H3-Image 提供独立的图像生成与编辑。

[H3 视频八卡](#h3-results) · [H3-Image 单卡](#h3-image-sp1) · [xGen 架构](#xgen-architecture) · [Omni 接入架构](#h3-backend) · [独立启动](#h3-standalone) · [Omni + xGen](#h3-omni) · [Agent 复现交接](docs/H3-NPU-V073-HANDOFF.md) · [其他平台与任务](#快速开始) · [文档目录](docs/README.md)

**从 GitHub 安装融合算子**　V0.7.3 可从 [xgen_ops 独立仓库](https://github.com/yjb767868009/xgen_ops) 安装 8 个融合库。按[双仓安装步骤](#h3-external-ops)操作，xGen 自动调用同一环境中的算子包。

**首次在 8 × 910B3 上部署**　[离线安装 VC 和八个融合库](docs/H3-VC-INSTALL.md) → [制表与启动](#h3-standalone) → [五图性能配置与验收](docs/H3-NPU-BEST-CONFIG.md)。标准输入单独交付，仓库只提供哈希。

<a id="h3-results"></a>
## V0.7.3 · MiniMax-H3 八卡性能

在 **8 × Ascend 910B3，64 GiB/卡** 上，原有 vLLM-Omni 用户可以保留 HTTP 接口和模型加载方式，通过插件使用 xGen。本地离线生成可以直接用独立 xGen。

### 2026-12-14 · 雨夜撑伞同行四路实测

在同一台 8 × 910B3 上，12 组请求中，**独立 xGen 总耗时比原生 vLLM-Omni INT8 降低 42.04%，vLLM-Omni + xGen 降低 38.47%**。插件相对独立版多用 6.17%，包含 HTTP 接口开销。

以下是 `548655e` 版本的 48 条正式生成结果，单位为秒。独立版当时仅 Ref2VA 启用了 Omni 抽噪与 INT8 末层，T2VA 和 I2VA 的新默认值见下方复测。[逐项耗时和 MP4 哈希](docs/benchmarks/h3-v073-rain-sp8.json)

| 任务 · 标称时长 | 独立 xGen | vLLM-Omni + xGen | 原生 vLLM-Omni INT8 | 原生 vLLM-Omni BF16 | 独立版加速 | 插件加速 | 插件比独立版多用 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2VA · 5 s | 30.353 | 33.884 | 58.244 | 239.111 | 1.92× | 1.72× | 11.63% |
| T2VA · 10 s | 86.647 | 92.058 | 146.040 | 323.381 | 1.69× | 1.59× | 6.24% |
| T2VA · 15 s | 163.879 | 170.762 | 276.593 | 472.157 | 1.69× | 1.62× | 4.20% |
| I2VA · 5 s | 32.332 | 37.106 | 65.256 | 244.879 | 2.02× | 1.76× | 14.77% |
| I2VA · 10 s | 89.007 | 95.964 | 154.747 | 330.650 | 1.74× | 1.61× | 7.82% |
| I2VA · 15 s | 171.079 | 178.597 | 287.649 | 489.199 | 1.68× | 1.61× | 4.39% |
| Ref2VA 单图 · 5 s | 32.126 | 36.753 | 66.704 | 213.867 | 2.08× | 1.81× | 14.40% |
| Ref2VA 单图 · 10 s | 88.646 | 94.931 | 153.083 | 296.913 | 1.73× | 1.61× | 7.09% |
| Ref2VA 单图 · 15 s | 170.760 | 178.339 | 286.549 | 473.356 | 1.68× | 1.61× | 4.44% |
| Ref2VA 5 图 · 5 s | 42.951 | 47.897 | 80.894 | 233.422 | 1.88× | 1.69× | 11.52% |
| Ref2VA 5 图 · 10 s | 105.360 | 112.976 | 181.135 | 321.804 | 1.72× | 1.60× | 7.23% |
| Ref2VA 5 图 · 15 s | 193.915 | 202.276 | 325.769 | 534.452 | 1.68× | 1.61× | 4.31% |
| **12 组合计** | 1207.054 | 1281.542 | 2082.665 | 4173.192 | 1.73× | 1.63× | 6.17% |

- **配置**　1344 × 768，24 fps，Euler 20 步，seed 42。5 / 10 / 15 秒对应 124 / 243 / 362 帧。I2VA 使用 FL2VA 单首帧入口。同组四路的提示词、输入图、顺序和采样参数相同，每路先预热一次、再正式测一次。
- **原生 vLLM-Omni v0.35.0rc1**　两列原生结果均关闭 xGen 插件。性能基准使用 MindIE-SD Laser Attention、INT8 GEMM 和 50 层常驻。画质参考使用 BF16 Attention 和 BF16 GEMM，常驻 28 层，其余 22 层按需加载。
- **xGen**　独立版和插件均使用 VcLaser v6、INT8 GEMM 和 AdaLN 缓存。独立版设置 `phaa_num=7`，插件在 vLLM-Omni v0.35.0rc1 上使用 `performance` 配置，按 `2,3,2` 对注意力头分组。独立版计 8 个进程中生成与保存的最大耗时，三路 vLLM-Omni 均计本地 HTTP 发起至完整 MP4 落盘。均排除启动和预热。
- **读表**　两列加速倍数均为原生 vLLM-Omni INT8 耗时除以对应耗时。合计按未舍入总耗时计算，插件比独立版多用的百分比以独立版为分母。

#### 默认精度对齐后的独立 xGen 复测

`3e37a18` 在同一台八卡机器上使用相同雨夜输入，每组预热一次再计时一次。8 个进程均检查了 Omni 噪声生成路径和 INT8 末层缓存命中。亮度取 124 帧的平均亮度值（0–255），饱和度取 HSV 的 S 均值。插件列沿用上表的 vLLM-Omni + xGen 视频。此轮复测只覆盖以下三组，10 秒、15 秒及五图仍为上表历史结果。

| 5 秒任务 | 独立版耗时（s） | 独立版亮度 | 插件亮度 | 独立版饱和度 | 插件饱和度 |
|---|---:|---:|---:|---:|---:|
| T2VA | 30.466 | 72.67 | 72.92 | 62.73% | 62.81% |
| I2VA | 32.441 | 72.43 | 72.39 | 54.27% | 54.12% |
| Ref2VA 单图 | 32.127 | 72.12 | 72.31 | 58.05% | 58.01% |

### 910B3 推荐配置 · 五图生成 5 秒视频

2026-12-17 在 8 × 910B3 64 GiB 上，从源码构建基础 VC、VcLaser v6 和八个融合库，使用[离线 performance 入口](#h3-standalone)。`omni + int8` 配置的三次正式耗时为 **42.935 / 42.908 / 42.929 秒，中位数 42.929 秒**。单卡最高分配 38.06 GiB。输入为标准雨夜五图，1344×768、124 帧、20 步，计生成与保存，不含预热。三条 MP4 均与[12 月 14 日独立版 r5-5](docs/benchmarks/h3-v073-rain-sp8.json)的文件哈希一致。[运行条件与验收](docs/H3-NPU-BEST-CONFIG.md#verify)

### 历史 peak 成绩 · 五图生成 5 秒视频

下表独立版使用 `legacy + bf16`。当前 910B3 推荐 `omni + int8`，具体启动命令和历史兼容方式见[五图配置](docs/H3-NPU-BEST-CONFIG.md)。两种设置可能生成不同内容。

2026-12-13 从本分支源码重编 8 个独立版融合库，并用下面两套启动脚本在同一台机器上顺序验证。相同五张图、提示词和 seed，20 步，均在预热后计时。[查看原始数值和输出哈希](docs/benchmarks/h3-v073-sp8.json)。

| 路线 | 正式耗时 | 最低值 | 单卡最大分配 | 计时范围 |
|---|---|---:|---:|---|
| [独立 xGen · peak](#h3-standalone) | 43.049 / 42.821 / 42.895 s，中位数 42.895 s | **42.821 s** | 38.06 GiB | 模型就绪后生成与保存 |
| [Omni + xGen · performance](#h3-omni) | 47.516 s，正式 1 次 | **47.516 s** | 29.00 GiB | 本机 HTTP 发起至 MP4 保存 |

本次插件比独立版全常驻中位数多 **4.62 s（10.77%）**，其中包括接口开销。独立版三次 MP4 均与下表 46.43 s 样本哈希一致。插件在不同生成请求间有波动，未判定画质或声音无损。单次最低值只代表当前测试条件。

### 2026-12-13 同机对照

| 输入 → 输出 | 原生 vLLM-Omni | 上轮插件 | 本轮插件 | 独立 xGen | 本轮比原生省时 | 本轮比独立多用 |
|---|---:|---:|---:|---:|---:|---:|
| 五图 → 5 秒 | 80.34 s | 61.46 s | **48.38 s** | 46.43 s | 39.78% | 1.96 s · 4.22% |
| 五图 → 10 秒 | 180.07 s | 127.01 s | **111.89 s** | 109.63 s | 37.86% | 2.26 s · 2.06% |
| 五图 + 2.5 秒视频 → 5 秒 | 94.09 s | 73.95 s | **59.09 s** | 57.42 s | 37.19% | 1.68 s · 2.92% |

Base Ref2VA，SP8，1344 × 768，24 fps，124 / 243 帧，Euler 20 步，seed 42，全程保留参考。每条预热一次、正式一次。原生与上轮插件复用前一轮同机同请求样本。Omni 计本地 HTTP 发起至完整 MP4 保存，独立版计生成及保存。剔除服务外层后，本轮插件与独立版差距为 0.67%～1.61%。不同运行栈与噪声抽样顺序会影响结果，画面和声音需要单独验收。

### 已测最快记录与适用范围

独立 xGen 在[历史 rain 五图 5 秒测试](docs/H3-NPU-V072-HANDOFF.md)中，单次最低 42.982 s，三次正式中位数 43.177 s，DiT 中位数 38.617 s。本次 `peak` 让文本编码器常驻并重叠条件编码。三组对照采用可连续跑混合输入的 `matched` 配方，文本编码器按需加载。**2.06%～4.22%** 是对照配置下的差距。以上数据只覆盖单请求热态，不能直接推算并发吞吐、冷启动或更长视频。

<a id="h3-image-sp1"></a>
## V0.7.3 · H3-Image 单卡生成与编辑

[六步文生图与参考图编辑](docs/H3-IMAGE.md) · [单卡安装与运行](docs/H3-IMAGE-SP1-NPU.md) · [45 点性能与 34 点精度](docs/H3-IMAGE-SP1-BENCHMARK.md) · [完整 CSV](docs/benchmarks/h3-image-v073-sp1.csv) · [逐轮记录](docs/benchmarks/h3-image-v073-sp1.json)

2026-12-15 在 **单张 Ascend 910B3 64 GiB** 上，H3-Image 使用六步 PDD 生成 1K、2K、4K 方图。15 组输入覆盖 0、1、2、4、16 张参考图。45 个配置中，原生 vLLM-Omni 0.35 BF16 完成 39 个，xGen 完成 34 个。共同完成的 34 个配置中，加速中位数为 **2.48×**。31 个 VC v6 配置均快于 Omni，加速 1.77×–15.00×，中位数为 2.57×。 另外 3 个完成的配置回退到 VC FP16，速度比为 0.66×–0.69×。

下表列出四组常用输入。每格按 **Omni BF16 秒 / xGen 秒 · 加速倍数** 排列。两边的计时都从内存输入到 RGB8 图像，排除启动、提示词扩写、HTTP 和落盘。下表各点预热 1 次，正式 3 次取中位数，仅 Q1 的 4K Omni 使用 1 次正式记录。

| 输入 | 1K · 1024×1024 | 2K · 2048×2048 | 4K · 4096×4096 |
|---|---:|---:|---:|
| T1 · 文生图 | 23.351 / **1.557** · 15.00× | 29.333 / **4.497** · 6.52× | 64.419 / **20.729** · 3.11× |
| S1 · 1 张 1024×1024 | 26.261 / **3.965** · 6.62× | 28.643 / **7.091** · 4.04× | 73.887 / **24.261** · 3.05× |
| D1 · 2 张 1024×1024 | 28.235 / **7.090** · 3.98× | 33.273 / **10.822** · 3.07× | 82.787 / **29.665** · 2.79× |
| Q1 · 4 张 1K 混合宽高比 | 35.041 / **19.672** · 1.78× | 49.903 / **23.249** · 2.15× | 118.762 / **46.157** · 2.57× |

- **部署选择**　xGen `fast` 使用常驻 W8A8、56 头 VC v6 与 ViT 解码优化。有效序列超过 32,768 时自动回退，长序列和多参考图需留意显存。原生 Omni BF16 逐层卸载 DiT 和文本编码器，覆盖了更多大输入。图像和视频请使用独立进程。
- **精度**　34 点在相同初始图像张量下，xGen 相对 Omni 平均 PSNR 为 19.61 dB、SSIM-Y 为 0.7845，末步预测余弦为 0.94852。参考图编辑单独重放以对齐初始张量，性能取各自原生运行。
- **迁移收益**　另用三个场景的 [18 点 xGen 迁移前后对照](docs/H3-IMAGE-SP1-BENCHMARK.md#migration) 测得 4K 文生图从 50.947 秒降至 20.733 秒，双参考图从 67.975 秒降至 29.710 秒。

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

<a id="h3-external-ops"></a>
### 从独立仓安装融合算子

已有 xGen 依赖和 VC 时，从 xGen 根目录执行。先加载匹配的 CANN。有卡安装会自动验卡，使用已分配的空闲卡。A2 无卡构建无需挂载设备和宿主驱动。

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
git clone https://github.com/yjb767868009/xgen_ops.git ../xgen_ops
git -C ../xgen_ops checkout --detach 5a32ec0dc29c7a15308c069ae20ffe006ce4b4e8
python -m pip install -e ../xgen_ops
python -m pip install --no-build-isolation --no-deps -e ./x_base -e ./x_diffusers
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py
```

模型通过 x_base 的适配层按需调用 `xgen_ops`。无需指定动态库路径或在 x_base 里编译。参见[独立 wheel、断网部署和实卡验证](x_base/NPU_FUSION.md#xgen-v073)。

### 整套离线安装与视频启动

新机可用下方安装器一次准备框架、算子和 VC。预先准备同级 `xgen_ops` 目录或匹配的 wheel。安装器会创建自己的虚拟环境，可跳过上方两条 pip 安装命令及 Meta 检查。

NPU 上的 MiniMax-H3 Base **T2VA、I2VA（FL2VA）和 Ref2VA** 默认使用 `--h3_noise_mode omni`。每个视觉条件、目标视频和目标音频都从请求 seed 独立生成 CPU FP32 噪声。启用调度缓存后，`--h3_final_adaln int8` 默认用 W8A8 计算末层投影，结果以 BF16 保存，50 个 DiT 块仍读原表。

使用旧表时，首次请求从同源权重补算末层。T2VA 和 I2VA 读取 `$H3_MODEL/transformer`，Ref2VA 读取 `$H3_MODEL/transformer_ref`。只部署剥离权重时，请提前[生成包含两种末层的表](docs/H3-MODELS.md#adaln-npu)。

**首次安装和制表**　在已装匹配的 CANN 9.1、PyTorch 2.10、torch_npu、Diffusers 与 FFmpeg 的开发环境中，从新解压的 xGen 根目录执行。按[安装教程](docs/H3-VC-INSTALL.md)准备相邻的 VC 源码归档和完整 Base 权重，按实际位置修改 `H3_MODEL`。示例用已分配且空闲的 0 号卡。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 bash tools/install_h3_npu.sh ../vc-attention.tar ../xgen_ops
source build/h3-npu/env.sh
export H3_MODEL="$PWD/../weights/base"
ASCEND_RT_VISIBLE_DEVICES=0 bash tools/prepare_h3_cache.sh
python tools/check_h3_npu.py --assets
```

**标准五图 5 秒**　沿用上述终端，确认卡 0–7 已分配且空闲。`H3_INPUTS` 指向仓库外的 `prompt.txt`、`ref01.png` 至 `ref05.png` 所在目录。无需参考视频。

```bash
export H3_INPUTS="$PWD/../inputs"
export H3_NOISE_MODE=omni H3_FINAL_ADALN=int8
export HF_HUB_OFFLINE=1
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh performance
```

[B3 入口](example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh)先校验六个输入哈希，然后调用 `peak image5 3`。同一进程组预热一次、正式测三次，自动核对 VC 命中和成片，打印输出目录、热态最低值和中位数。固定 PHAA7、INT8、VcLaser v6、常驻与条件重叠。自有输入、单次生成、历史样片复核和混合参考各有[对应命令](docs/H3-NPU-BEST-CONFIG.md)。

<a id="h3-omni"></a>
## 启动 vLLM-Omni + xGen

在**独立的 Omni 环境**中使用 v0.35.0rc1、PyTorch 2.13 和 CANN 9.3.0.P253。准备[与当前环境匹配的插件 wheel 及 Omni 原生完整权重](docs/H3-NPU-V073-HANDOFF.md#omni)。先确认 8 卡空闲，只加载可信模型。插件启动脚本会使用 `--trust-remote-code`。

```bash
# 终端 A，在 Omni 环境中使用与其 ABI 匹配的两个 wheel
python -m pip install --no-deps ./dist/xgen_ops-*.whl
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

910B3 独立视频请直接使用[上方安装流程](#h3-standalone)。其他平台在已有匹配的 PyTorch、CUDA 或 CANN/torch_npu、FFmpeg 环境中，从仓库根目录执行以下命令。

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
| 八卡 910B3 Ref2VA 性能复现 | [离线安装](docs/H3-VC-INSTALL.md) · [最佳配置与验收](docs/H3-NPU-BEST-CONFIG.md) · [独立 xGen 与 Omni 对照](docs/H3-NPU-V073-HANDOFF.md) |
| 其他 NPU Base 视频 | [VC、Ascend 融合、INT8、组件默认并行、tiles](docs/H3-NPU-DEFAULT.md) |
| 单卡 NPU 图像 | [H3-Image 910B3 SP1 运行指南](docs/H3-IMAGE-SP1-NPU.md) · [速度、精度与长序列边界](docs/H3-IMAGE-SP1-BENCHMARK.md) |
| 四卡 NPU 图像 | [H3-Image 六步、文本 TP4/W8A8 与图像专用优化](docs/H3-IMAGE.md#npu-profile) |

## H3 权重下载

视频：[Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [ModelScope](https://modelscope.cn/models/MiniMax/MiniMax-H3)。图像：[H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)。下载布局、固定资产版本和离线预处理统一见 [模型文档](docs/H3-MODELS.md)。

## 离线生成

以下为通用单次生成示例，均使用八卡、768P、20 步 Ref2VA。910B3 热态性能复现使用上方[独立版入口](#h3-standalone)。CUDA 示例在脚本中设置素材。B3 用 `H3_INPUTS` 指向包含 `prompt.txt` 和 `refNN.png` 的自有目录，沿用上文模型路径和安装环境。

```bash
# RTX 5090
bash example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh
# NPU B3
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh auto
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
