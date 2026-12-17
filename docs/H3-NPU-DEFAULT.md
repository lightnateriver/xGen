# H3 NPU 部署与算子

[文档目录](README.md) · [资产准备](H3-MODELS.md#adaln-npu) · [视频命令](H3-VIDEO-QUICKSTART.md#npu)

<a id="defaults"></a>
## Base 默认方案

首次部署先按[新机安装教程](H3-VC-INSTALL.md)从源码构建基础 VC、VcLaser v6 和八个融合库，再按[五图性能指南](H3-NPU-BEST-CONFIG.md)验证。以下为通用 Base 设置。

[B3 离线脚本](../example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh)面向八卡 64 GiB/卡。`performance` 运行标准五图热态测试。`auto` 读取 `H3_INPUTS` 目录或 CLI 参数，按输入管理显存，默认单次生成 768P、20 步视频。两个模式均使用 `omni` 噪声与 `int8` 末层的默认值。HTTP 单独使用[服务 JSON](../example/diffusers/configs/h3_npu_b3_ref2va.example.json)，不继承离线脚本的环境开关。2K 和 Image 使用各自配置。

| 配置 | 值 |
|---|---|
| 进程、DiT SP、文本 TP | 8 / 8 / 8 |
| Base 步数与表 | 20 次实际计算，对应 21 个调度点 |
| Linear / attention | `matmul_quant=int8` / `atten=vc`（VC ExpCast） |
| Base 视频噪声 | T2VA、I2VA（FL2VA）和 Ref2VA 默认 `h3_noise_mode=omni`，每个视觉条件、目标视频和目标音频分别从请求 seed 开始抽样 |
| AdaLN | 三种任务的调度缓存默认 `h3_final_adaln=int8`，末层 W8A8 投影结果存为 BF16，主块仍用原表。完整权重无缓存路径不变。参见[切换和旧表兼容](H3-NPU-V073-HANDOFF.md#standalone) |
| 调度 | 组件默认并行、请求内条件复用；Ref2VA 用 PHAA7 / auto，T2VA/I2VA 用 PHAA2 / resident |
| Token Refiner | SP8、attention 经 VC 管理器，整个模块按原 INT8 排除规则保持 BF16；T2VA/I2VA/Ref2VA 均默认不分块（0） |
| 视频 decoder | tiles，复用 Diffusers `pipe.vae`，`vae_matmul_quant=none`；Linear FP16 存储，其余参数 FP32 |
| 音频 VAE | FP32，按条件和形状选择编码/长音频解码并行 |

有图/视频时才执行视觉与 VAE 编码；有音轨时才执行音频编码。组件默认调度不自动把 DiT 改为 TP/CP，也不改变输入分辨率。

模型量化统一使用 `matmul_quant`，输入 Refiner 不再单独设置 FFN 精度。B3 的 INT8 规则继续排除 Token Refiner、AdaLN、入口和输出等敏感层，VAE 量化仍由 `vae_matmul_quant` 管理。量化范围、attention 映射与旧参数迁移见[统一配置](H3-CONFIGURATION.md#input-refiner)。

Ref2VA 单次入口的 `h3_dit_residency=auto` 会逐请求选择常驻或参考编码阶段暂存 CPU。阈值来自八卡 B1 64 GiB 标定，B3 复用该方案。`auto` 不兼容 `--h3_condition_overlap`。性能入口使用 `resident` 和条件重叠。详见[自动驻留](H3-CONFIGURATION.md#npu-auto-residency)。

<a id="operators"></a>
## Ascend 融合算子安装

完整安装请运行一次[离线安装器](H3-VC-INSTALL.md)。以下手动命令仅用于单独构建 xGen 的八个融合库。目标为 Ascend 910B（`dav-2201`）Linux aarch64，使用匹配的 CANN、PyTorch/torch_npu、AscendC、CMake 和 C++17 工具链。源码位于 `x_base/x_base/operator/npu_fusion/`。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install --use-pep517 --no-deps --no-build-isolation -e ./x_base -e ./x_diffusers
PYTHON=python BUILD_JOBS=4 bash tools/build_h3_optimizations.sh
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py
```

按实际 CANN 安装位置调整路径。Meta 检查只确认算子注册、shape 和 dtype，设备计算仍需实际验证。

| 能力 | 默认库，相对于 `operator/npu_fusion/` | 覆盖变量 |
|---|---|---|
| `swiglu` | `f1b/build/libh3_swiglu_quant_reuse.so` | `H3_SWIGLU_QUANT_REUSE_LIBRARY` |
| `gate_residual` | `f2a/build/libh3_gate_residual.so` | `H3_GATE_RESIDUAL_LIBRARY` |
| `norm_quant` | `f2_nq2/build/libh3_norm_affine_quant2_cached.so` | `H3_NQ2_CACHED_LIBRARY` |
| `rope` | `f3/build/libh3_partial_rope.so` | `H3_PARTIAL_ROPE_LIBRARY` |
| `phaa_layout` | `f4/build/libh3_phaa_layout.so` | `H3_PHAA_LAYOUT_LIBRARY` |
| `laser_preprocess` | `f4_preprocess/build/libh3_phaa_preprocess.so` | `H3_PHAA_PREPROCESS_LIBRARY` |
| `merge_quant` | `f4_merge_quant/build/libh3_merge_quant.so` | `H3_MERGE_QUANT_LIBRARY` |
| SP8 Quant A2A（f5） | `f5_quanta2a/build/libh3_quanta2a_ops.so` | `H3_QUANTA2A_OPS_LIBRARY` |

`shared_qkv` 和 `text_cache` 复用 PyTorch/torch_npu。f5 由 SP8 通信路径使用，不单列为 `--h3-opts` 选项。八个动态库与九项功能的统计口径不同。包含编译库的 wheel 按对应平台和 ABI 构建，不能跨环境复用未经确认的二进制。

<a id="vc"></a>
## VC attention 安装

**基础 VC 与 VcLaser v6 需要分两步构建。** [完整教程](H3-VC-INSTALL.md)使用固定的 VC-Attention 0.8.1 提交 `161108e`，完成 QK、ExpCast、gain、bridge 的构建与自检，再将 xGen v6 源码编译到独立覆盖目录。新机建议使用上述流程。已有基础环境时，可单独构建基础 VC。

```bash
git clone --branch codex/ascend-fp16-expcast-optimize https://gitee.com/czf1234/vc-attention.git
git -C vc-attention checkout 161108e910d86b4db954d5fb18b221ce876e2bed
cd vc-attention
VC_ATTENTION_BUILD_ASCEND=1 VC_ATTENTION_BUILD_DEVICE=0 VC_ATTENTION_BUILD_JOBS=4 \
  python -m pip install --no-deps --no-build-isolation -e .
```

基础 VC 使用 INT8 QK、FP16 ExpCast 和 FP16 PV，支持其声明的 dense D64/D128 FP16/BF16 布局。mask、causal、dropout、梯度输入或初始化失败会使用原生 SDPA，实际执行期错误不会自动重试。B3 性能入口还要求编译 v6 并在启动前加载覆盖路径，核对 [8-bit、7-bit 和 K4096 命中](H3-NPU-BEST-CONFIG.md#verify)。

<a id="switches"></a>
## 融合选择与回退

`--h3-opts all` 请求九项能力，`none` 清空列表，逗号列表和 `-名称` 可单项选择。显式列表优先于 `H3_OPT_FEATURES`，`--h3-opt-rope` / `--no-h3-opt-rope` 等单项参数再覆盖列表。服务在启动 JSON 中配置 `h3_opts`，不传离线 CLI 参数给服务外层。

推荐入口已有显式 `all`；覆盖时放在额外参数中：

```bash
bash example/diffusers/scripts/infer_minimax_h3_ref2va_npu_b3.sh \
  --h3_dit_residency reference --h3-opts none
```

保留原 attention 与融合时可选择 `--h3_dit_residency reference --atten laser --h3-opts none`，退出 auto 的标定配方约束。原生 VAE 和组件并行分别控制，见 [统一配置](H3-CONFIGURATION.md)。

量化融合需要匹配的 INT8 投影；部分 PHAA 布局融合要求 SP4/PHAA7/56 头/D128，SP8 不满足该特定分支时沿用原布局。推荐 Ref2VA 的 PHAA7 是容量配方，不表示命中所有融合分支。`laser_preprocess` 需要匹配的 MindIE Laser。`all` 是请求列表，具体 shape、后端、钩子和库决定实际执行。

检查 `[VC_ATTENTION] enabled=expcast`、`[H3_OPT] enabled=`、`summary=`、`fallback=` 确认命中及回退。NPU 2K 和 H3-Image 使用独立配方，不继承 Base 的所有默认值；可选 Spark/Veda 见 [attention 配置](H3-CONFIGURATION.md#attention)。
