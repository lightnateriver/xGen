# xGen 文档

[项目首页](../README.md)

安装和资产准备集中在模型文档，运行命令集中在视频、图像和在线指南；设备差异与开关分开说明。源码目录按模型组织，文档按使用任务和职责组织。

**V0.7.4 的 8 × 950 DT 性能与精度复现**从[950 DT 复现与交接指南](H3-NPU-950DT-V074-HANDOFF.md)和[精度质检工具包](../tools/h3_qc/README.md)开始。**V0.7.3 的 8 × 910B3 性能复现**从[独立 xGen 与 Omni + xGen 交接](H3-NPU-V073-HANDOFF.md)开始。通用单次生成可使用 [950 DT 脚本](../example/diffusers/scripts/infer_minimax_h3_npu_950.sh)、[5090 脚本](../example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh) 和 [NPU B3 脚本](../example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh)。参数、素材和配套 JSON 见[视频指南](H3-VIDEO-QUICKSTART.md#hardware-profiles)。

| 需要做什么 | 文档 |
|---|---|
| **8 × Ascend 950 DT 部署、三档预设、Omni 插件与 Agent 交接（V0.7.4）** | [950 DT V0.7.4 交接指南](H3-NPU-950DT-V074-HANDOFF.md) · [基准原始 JSON](benchmarks/h3-v074-950dt-perf-and-qc.json) |
| **8 × Ascend 950 DT · MAGI-2 Preview 独立支持（`v0.7.4-magi2`）** | [部署与四档预设指南](MAGI2-NPU-950DT.md) · [基准原始 JSON](benchmarks/magi2-v074-950dt-perf-and-qc.json) |
| **MiniMax-H3 量化精度 + 色彩影调 + Gemini 多模态质检** | [精度质检工具包（`tools/h3_qc`）](../tools/h3_qc/README.md) · [标准扩写用例集](../benchmarks/h3_950dt_inputs/manifest_v2.json) |
| 理解分层职责、组件归属和开发检查 | [架构](ARCHITECTURE.md) |
| 配置环境、下载模型、准备 AdaLN 和 Refiner | [模型与资产](H3-MODELS.md) |
| 文字、首尾帧、多媒体参考视频、5090/B3 配置与 2K | [视频生成](H3-VIDEO-QUICKSTART.md) |
| 文生图和参考图编辑 | [H3-Image 环境与四卡配置](H3-IMAGE.md) · [910B3 单卡运行](H3-IMAGE-SP1-NPU.md) |
| 比较 H3-Image 的 1K、2K、4K 速度和精度 | [单卡 45 点与迁移前后对照](H3-IMAGE-SP1-BENCHMARK.md) · [分阶段 CSV](benchmarks/h3-image-v073-sp1.csv) |
| CUDA 默认方案、依赖和精度回退 | [CUDA](H3-CUDA.md) |
| NPU 默认方案、VC 与融合算子安装 | [NPU](H3-NPU-DEFAULT.md) |
| 新机安装 VC、编译 VcLaser v6 和八个融合库、生成 Ref2VA 缓存 | [910B3 离线安装](H3-VC-INSTALL.md) |
| 选择 performance 或 auto、验收五图 5 秒性能 | [910B3 最佳配置](H3-NPU-BEST-CONFIG.md) |
| 查 v0.7.2-temp NPU 910B3 优化交接、编译启动与全量性能显存表 | [v0.7.2-temp 优化交接](H3-NPU-V072-HANDOFF.md) |
| 启动 HTTP、提交任务和对接 MaaS | [在线服务](H3-ONLINE.md) |
| 查配置优先级、组件开关和组合约束 | [统一配置](H3-CONFIGURATION.md) |
| 查版本能力和迁移注意事项 | [版本与迁移](H3-VERSIONS.md) |

视频示例显式使用 20 次实际 Base DiT；2K Refiner 另计 3 步，H3-Image 固定 6 步。步数必须匹配模型与 AdaLN 资产。示例中的卡数、精度和任务是具体配置，不代表所有输入规模都能运行。

协议详情由 [MaaS API](../server/video/MAAS-API.md)、[FL2VA API](../server/video/MAAS-FL2VA-API.md) 和 [OpenAPI](openapi/h3-maas-v2.json) 维护。各包 README 说明各自公共接口；第三方来源、许可和版本信息保留在对应实现目录。
