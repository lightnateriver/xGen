# H3 CUDA 部署与回退

[文档目录](README.md) · [资产准备](H3-MODELS.md#adaln-cuda) · [视频命令](H3-VIDEO-QUICKSTART.md#cuda)

<a id="defaults"></a>
## 默认方案

RTX 5090 当前推荐使用 [`infer_minimax_h3_ref2va_cuda5090.sh`](../example/diffusers/scripts/infer_minimax_h3_ref2va_cuda5090.sh) 启动 MiniMax-H3 视频推理。脚本使用八卡 Base 768P Ref2VA、`sage-fp8-full-parallel`、tiles 和 BF16 AdaLN 表。

配套[服务 JSON](../example/diffusers/configs/h3_cuda5090_ref2va.example.json) 与推荐脚本均面向 32G/卡，固定 20 次实际 DiT，FFN 默认不分块。与 NPU B3 的共同基线和差异见[推荐脚本与硬件方案](H3-VIDEO-QUICKSTART.md#hardware-profiles)。`run_h3.sh` 的 `cuda`、`cuda-5090` 保留为通用工作流入口，T2VA/I2VA 使用各自配套模型。

| 组件 | 设置 |
|---|---|
| 主 DiT | FP8 Linear，Sage attention，SP8，50 层常驻 |
| DiT 默认融合 | 兼容设备自动选择 RMSNorm/AdaLN/门控残差融合、BF16 SwiGLU 和请求内 RoPE 表复用 |
| 文本 | FP8 TP8 |
| 通信与输出 | PHAA2、同步 FP8、peer Align16、直接打包、本地输入/输出投影 |
| 条件 | 请求内复用，Token Refiner SP/cuDNN/FP8 FFN，视觉/VAE/音频组件并行 |
| AdaLN | 20 次实际计算的配对 BF16 表与 stripped Transformer |
| 视频 VAE | tiles，Linear FP16 存储，其余原生参数 FP32、FP16 autocast |
| 音频 VAE | FP32 加载、输入和计算，不随 DiT 量化降低精度 |

使用匹配的 PyTorch CUDA、Triton、SageAttention、H3 Diffusers 与 Transformers；环境检查见 [模型文档](H3-MODELS.md#environment-cuda)。完整命令只在 [视频](H3-VIDEO-QUICKSTART.md) 和 [在线](H3-ONLINE.md) 维护。

<a id="dit-fusions"></a>
## DiT 组件默认实现

主 Transformer 根据 `matmul_quant=fp8`、CUDA BF16、原生 SP8/world8、Base 工作流和实际设备能力选择以下实现。当前针对 SM103/SM120（包含 RTX 5090）启用，不依赖 `atten` 的具体选择，也不要求额外的融合预设或开关。

- RMSNorm、AdaLN 调制和注意力门控残差在兼容布局上合并计算，保留中间 BF16 舍入。Norm 的类型、shape、dtype、设备或前向钩子不兼容时使用已有计算；回退复用本次 AdaLN 结果，不重复执行 rank-owner 广播。
- 主 FFN 使用 value-first 布局的 BF16 SwiGLU；既有 NVFP4 gate-first 和 amax 路径保留。梯度计算及不兼容输入继续使用原运算。
- 每个 rank 在一次请求中复用位置一致的 RoPE 表。位置内容、shape 或 dtype 变化时重新计算；普通张量的就地修改和无版本计数的 inference-mode 张量都会检查。嵌套模型上下文相互隔离，请求结束或异常时释放缓存。

x_base 提供融合算子，framework 负责模型绑定与选择；缓存通过 Transformer 已有的 `inference_context` 管理，adaptor 沿用原上下文入口。`h3_cuda_dit_fusions` 不作为 CLI/JSON 参数保留，旧配置会报错。NPU、`matmul_quant=none`、2K Refiner、TP/CP、FSDP/infinite-vram 和不支持的设备沿用其现有路径。

启动日志记录 `H3 CUDA DiT defaults`，请求日志记录 RoPE 的 `builds`/`hits`。历史提交的测速结果不作为当前版本的性能结论；CPU 检查覆盖自动选择、原运算回退和缓存生命周期，Triton 数值、整网质量与性能仍须在目标 CUDA 设备验证。

<a id="precision"></a>
## 精度选择

| `matmul_quant` | 主要行为 |
|---|---|
| `fp8` | 原主 DiT 投影、文本 TP8 和输入 Refiner FFN 使用 FP8；敏感层保留原精度 |
| `none` | 保留原低层 CUDA 路径；packed/Refiner 等组合有各自要求 |
| 省略 | 按设备和已有配置解析，不强行覆盖显式 packed/LoRA/Refiner 路线 |

全并行预设补齐 `matmul_quant=fp8` 和 `atten=sage`，显式值优先。输入 Refiner 的 cuDNN 映射由 framework 管理；`atten=cudnn` 选择稠密 attention，`atten=none` 使用基础 SDPA。量化、attention 和通信分别配置。旧 H3 CUDA 精度参数和输入 FFN 参数已删除，CLI/JSON 使用统一的 `matmul_quant`，脚本环境变量使用 `MATMUL_QUANT`。

<a id="rollback"></a>
## 独立回退

保留默认 Sage 全并行，仅改用原始 AdaLN 权重：

```bash
H3_BASE_STEPS=20 H3_CUDA_ADALN_MODE=owner \
  bash example/diffusers/scripts/run_h3.sh cuda t2va 5 768p
```

关闭全并行预设，使用完整原始 Transformer 和 BF16 attention 参考方案：

```bash
H3_BASE_STEPS=20 H3_CUDA_PRESET=none MATMUL_QUANT=fp8 ATTENTION_BACKEND=cudnn H3_CUDA_ADALN_MODE=owner \
  bash example/diffusers/scripts/run_h3.sh cuda t2va 5 768p
```

owner 需要保留未剔除 AdaLN 的原始权重，服务配置中同时移除表目录或固定表路径。`h3_cuda_bf16.example.json` 提供 FP8 Linear、cuDNN attention 和 BF16 通信的服务配置，输入 Refiner FFN 跟随 FP8 方案。保留 Sage 基础能力而取消全并行时，用 `H3_CUDA_PRESET=none MATMUL_QUANT=fp8 ATTENTION_BACKEND=sage`。需要原线性层精度时选择 `MATMUL_QUANT=none`。

单项布尔能力可通过 `--` 后的 `--no-h3_cuda_*` 关闭，服务用启动 JSON 的布尔值；并行、驻留、组件编译和后端改动后重启。详见 [统一配置](H3-CONFIGURATION.md#switches)。

<a id="optional"></a>
## 可选布局和后端

TP/CP、共享 TP8/CP8、TP2-SP8 均为显式实验布局，不在默认 SP8 方案内。配置前核对 [并行约束](H3-CONFIGURATION.md#parallel)；表模式只支持其规定的原生 SP 路径。

Packed NVFP4 和 CUDA 2K 使用独立资产及依赖，见 [模型](H3-MODELS.md#optional-assets) 和 [视频 2K](H3-VIDEO-QUICKSTART.md#refiner)。不会在 OOM 后自动改用这些路径，也不会自动裁图或改变精度。

视频 VAE 可显式选择 legacy/partition；三个后端共用 Diffusers 组件，Torch Compiler 只编译可支持的 decoder tile 子图，见 [VAE](H3-CONFIGURATION.md#vae)。Sage、精度、PHAA、驻留和 decoder 应作为独立设置核对，不能由一个开关推断其他状态。

<a id="input-refiner-memory"></a>
## 输入 Token Refiner 的按需分块

默认不做 FFN 分块。RTX 5090 32G 的 Ref2VA 输入较长、条件 FFN 显存不足时，可以在启动命令末尾显式追加：

```bash
bash example/diffusers/scripts/run_h3.sh cuda-5090 r2va 5 768p inputs/ref01.png \
  -- --h3_refiner_ff_chunk_size 2048
```

2048 是示例值，0 为不分块；有效非零值为 128–32768 之间的 128 倍数。服务可在启动 JSON 中设置 `h3_cuda_refiner_ff_chunk_size`。该配置只处理输入条件 Refiner 的 FFN，与 2K 超分 Refiner 无关。FP8 FFN 分块会改变每次激活缩放的范围，应验证当前输入的数值、显存和耗时；不将此设置推广为 NPU 默认值。
