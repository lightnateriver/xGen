# xGen

xGen 是面向 NVIDIA GPU 和昇腾 NPU 的音视频生成引擎，提供命令行、HTTP 和集成适配。MiniMax-H3 支持文字、首尾帧及图片/视频/音频参考生成；H3-Image 提供独立的图像生成与编辑。

[快速开始](#快速开始) · [视频](docs/H3-VIDEO-QUICKSTART.md) · [图像](docs/H3-IMAGE.md) · [在线服务](docs/H3-ONLINE.md) · [架构](docs/ARCHITECTURE.md) · [文档目录](docs/README.md)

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
| 八卡 NPU Base 视频 | [VC、Ascend 融合、INT8、组件默认并行、tiles](docs/H3-NPU-DEFAULT.md) |
| 四卡 NPU 图像 | [H3-Image 六步、文本 TP4/W8A8 与图像专用优化](docs/H3-IMAGE.md#npu-profile) |

## H3 权重下载

视频：[Hugging Face](https://huggingface.co/MiniMaxAI/MiniMax-H3) · [ModelScope](https://modelscope.cn/models/MiniMax/MiniMax-H3)。图像：[H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image)。下载布局、固定资产版本和离线预处理统一见 [模型文档](docs/H3-MODELS.md)。

## 离线生成

当前推荐使用以下两份 MiniMax-H3 视频启动脚本：RTX 5090 使用 `infer_minimax_h3_ref2va_cuda5090.sh`，NPU B3 使用 `infer_minimax_h3_ref2va_npu_b3.sh`。两者当前均配置为八卡、768P、20 步 Ref2VA；完成资产准备后，修改脚本中的模型路径、参考素材和完整 prompt，再选择对应硬件执行：

```bash
# RTX 5090
bash example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh
# NPU B3
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh
```

两份脚本及配套服务 JSON 是当前 5090/B3 的配置参考，参数对照见[推荐脚本](docs/H3-VIDEO-QUICKSTART.md#hardware-profiles)。`run_h3.sh` 保留为通用工作流启动器，旧单任务脚本保留为兼容示例。T2VA、首尾帧和 2K 的配套资产与命令见[视频指南](docs/H3-VIDEO-QUICKSTART.md)，图像入口见 [Image](docs/H3-IMAGE.md)。

NPU B3 Ref2VA 使用 PHAA7 与 `h3_dit_residency=auto`，按每次输入规模选择 DiT 常驻或参考编码阶段暂存 CPU；CUDA 5090 仍为 PHAA2 / resident。NPU 分档移植自 B1 64GiB 标定，适用范围和验收限制见[自动驻留](docs/H3-CONFIGURATION.md#npu-auto-residency)。

VAE 默认按主模型的 Diffusers 组件索引加载，`tiles` 复用 `pipe.vae` 做分块、并行解码和流式输出；仅替换组件时设置 `h3_vae_model_path`，用法见[统一配置](docs/H3-CONFIGURATION.md#vae)。

## 在线服务

按 [在线指南](docs/H3-ONLINE.md) 选择 Base、Refiner 或 CUDA MaaS，先填写对应启动 JSON。普通 HTTP 使用 `/generate`；MaaS V2 的字段和状态以 [API](server/video/MAAS-API.md) 为准。启动精度、并行和模型配置不能由逐请求字段覆盖。

## 架构与开发

通用算子/并行机制在 `x_base`，模型实现按模型收拢到 framework，加载装配和请求编排在 adaptor，文件和服务协议在用户入口。分层职责、H3 文件组织和检查方式见 [架构文档](docs/ARCHITECTURE.md)。

模块公共接口由 [x_base](x_base/README.md)、[Diffusers 集成](x_diffusers/README.md)、[示例](example/README.md) 和 [工具](tools/README.md) 各自维护。

[统一配置](docs/H3-CONFIGURATION.md) · [版本与迁移](docs/H3-VERSIONS.md) · [Agent 启动指南](.agents/skills/xgen-h3/SKILL.md)
