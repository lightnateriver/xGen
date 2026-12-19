# 在 910B3 从源码安装 MiniMax-H3 视频算子

[项目首页](../README.md) · [融合库与适配层](H3-NPU-DEFAULT.md#operators) · [五图实测与配置](H3-NPU-BEST-CONFIG.md)

本页针对 Linux AArch64、独立 xGen、MiniMax-H3 Base Ref2VA。完成后将得到一个独立 Python 环境、基础 VC 的原生组件、八个融合库、VcLaser v6 覆盖包和一对 20 步模型资产。安装与制表用一张已分配的空闲卡。五图性能测试用同机连续八卡 0–7。H3-Image 和 vLLM-Omni 分别使用[图像环境](H3-IMAGE-SP1-NPU.md)和[插件环境](H3-NPU-V073-HANDOFF.md#omni)。

**只安装或更新八库**　已有 VC 环境可直接按[独立安装说明](../x_base/NPU_FUSION.md#xgen-v073)安装 xgen_ops。下方离线流程也使用同一算子包，会在新虚拟环境中安装它。

## 1. 准备环境和目录

建议从**带编译工具链的昇腾开发镜像**开始。安装脚本不会下载驱动、Python 依赖、权重或参考图。先在对应 Python 中确认可以导入 MiniMax-H3 的 Diffusers 实现。

| 项目 | 910B3 视频验证环境 |
|---|---|
| 硬件 | 8 × Ascend 910B3，64 GiB/卡 |
| 基础环境 | Python 3.12.13，CANN Toolkit 9.1.0，匹配的驱动与固件 |
| Python | torch 2.10.0+cpu、torch_npu 2.10.0.post4、Diffusers 0.40.0、Transformers 5.14.1、Accelerate 1.12.0、triton-ascend 3.2.2、MindIE-SD 3.1.0 |
| 构建与媒体 | Git、Bash、CMake、Make、g++、Ascend C、opc、venv、pip、setuptools、wheel、safetensors、CANN 的 Python 依赖、带 H.264/AAC 的 FFmpeg 和 FFprobe |

准备一个可写、无空格和冒号的全新短路径。下文从 `xGen/` 根目录运行。参考输入单独交付，保留在仓库外。

```text
工作目录/
├── xGen/                 # 本版完整源码，含 tools/install_h3_npu.sh
├── xgen_ops/             # 固定版本的独立算子仓，也可提供匹配的 wheel
├── vc-attention.tar      # 固定版本的 Git 源码归档，或使用相邻的 vc-attention/ Git 仓库
├── inputs/               # 仅用于基准
└── weights/base/         # 完整 Diffusers Base，可另设 H3_MODEL
```

在新 Bash 里激活已有框架环境，再加载 CANN。若已有调度器分配，保持分配范围。检查下列输出，确保有编译器、正确的 Python 及可用设备。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
command -v python git cmake make g++ opc ffmpeg ffprobe
python -c 'import torch, torch_npu, diffusers, transformers; from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel; print(torch.__version__, torch_npu.__version__, diffusers.__version__, transformers.__version__)'
```

## 2. 准备算子和 VC 源码

在联网机器的 xGen 根目录下载算子，然后将同级目录带到离线环境。已有匹配的 wheel 可跳过。使用源码时需要 setuptools 77.0.3 或更新版本及 wheel。

```bash
git clone https://github.com/yjb767868009/xgen_ops.git ../xgen_ops
git -C ../xgen_ops checkout --detach 5a32ec0dc29c7a15308c069ae20ffe006ce4b4e8
```

**已有离线包时直接跳到第 3 节。** 基础 VC 来自 [VC-Attention 0.8.1](https://gitee.com/czf1234/vc-attention/tree/161108e910d86b4db954d5fb18b221ce876e2bed)。xGen 仓内提供 [VcLaser v6 的 Ascend C 覆盖源码](../x_base/x_base/operator/vc_laser_int8pv/)，编译还需要基础 VC 生成的厂商算子目录（stock OPP）、gain 和 bridge。

联网准备机可在 `xGen/` 的父目录执行下面的命令。归档排除历史构建结果，包含内置 MindIE-SD 源码包。保留 tar 格式和 LF 换行，传到目标机后先校验。

```bash
git clone --single-branch -b codex/ascend-fp16-expcast-optimize \
  https://gitee.com/czf1234/vc-attention.git vc-attention
git -C vc-attention -c core.autocrlf=false -c core.eol=lf archive \
  --format=tar --output=../vc-attention.tar 161108e910d86b4db954d5fb18b221ce876e2bed \
  -- . ':(exclude)results' ':(exclude)reports' ':(exclude)experiments'
sha256sum vc-attention.tar > vc-attention.tar.sha256
```

## 3. 一次构建并检查

确认当前 shell 没有遗留的 VC 环境变量、旧 VC OPP、旧 xGen 的 `PYTHONPATH` 或 `H3_*_LIBRARY` 指向。以下示例假设已分配的 0 号卡空闲。给安装命令临时设置可见卡，避免影响后续 SP8。安装器只在目标机器本地构建。

```bash
# 从 xGen 根目录执行
ASCEND_RT_VISIBLE_DEVICES=0 bash tools/install_h3_npu.sh ../vc-attention.tar ../xgen_ops
source build/h3-npu/env.sh
python tools/check_h3_npu.py
```

第二个参数可指定本地 `xgen_ops` 源码目录或单个 wheel 路径。省略时查找同级 `../xgen_ops` 目录。请勿设置跳过原生构建的环境变量。已有固定提交的 Git 仓库时，把参数 `../vc-attention.tar` 换为 `../vc-attention`。两种方式二选一。默认 VC 用 4 个编译任务，八库用 6 个。内存较小时可在命令前设置 `BUILD_JOBS=2`。

[安装器](../tools/install_h3_npu.sh)会依次执行以下步骤。

1. 核对 VC 提交和 1,530 份源码的内容，建立 `build/h3-npu/venv`，通过原解释器的包目录使用已装框架，跳过原环境的 editable 启动钩子。以 PEP 517 和 `--no-build-isolation` 离线安装本地 x_base 和 x_diffusers。
2. 以 `VC_ATTENTION_BUILD_ASCEND=1` 触发原生编译。核对 QK 五项、ExpCast 四项均为 `build`，两种公开 API 的单卡数值自检通过，gain 和 bridge 已注册。
3. 调用 [build_h3_optimizations.sh](../tools/build_h3_optimizations.sh)安装独立算子包，按包内清单核对 8 个库的 SHA-256，再将安装时的相对路径和哈希写入 `build/h3-npu/fusion.sha256`。
4. 从本次 VC 安装清单读取真实 SoC 和 `vendor_root`，显式传给 [build_vclaser_int8pv_override.sh](../tools/build_vclaser_int8pv_override.sh)。覆盖包使用专用新目录。**手动运行该底层脚本时，`--out` 指定的目录会被清空，切勿指向基础 OPP 或已有部署。**
5. 看到 `H3_NPU_READY` 后再加载 `env.sh`。自检打印 `INSTALL_OK` 代表当前解释器、安装记录、OPP 路径及八库哈希检查通过。整网命中还要看实际推理日志。

安装过程保存在 `build/h3-npu/install.log`。保留整个安装目录和绝对路径。换机器、SoC、CANN、Python 或 Torch 版本后，用新的源码目录重编。迁移时携带原始源码包，勿打包现有 venv 和编译产物。

## 4. 制作 Ref2VA 模型资产

按[模型文档](H3-MODELS.md#base)准备完整 Diffusers Base，至少包括原始 `transformer_ref`、文本、处理器、VAE、音频和调度组件。额外预留一份剥离 Transformer 的空间。使用同一 checkpoint 生成 21 点表和剥离权重。保留源权重。

```bash
export H3_MODEL="$(cd ../weights/base && pwd -P)"
export H3_DIT="$PWD/model-cache/base-ref2va"
export H3_ADALN="$PWD/model-cache/ref2va-21step.safetensors"
ASCEND_RT_VISIBLE_DEVICES=0 bash tools/prepare_h3_cache.sh
python tools/check_h3_npu.py --assets
```

[制表脚本](../tools/prepare_h3_cache.sh)使用 Ref2VA 20 步、视频 shift 12、音频 shift 3，输出含 BF16 和 W8A8 末层数据。若本机已有同源新表，设置上述路径后直接运行检查。`ASSETS_OK` 核对关键文件与表结构，无法单凭元数据证明两者源自同一权重。旧表补算条件见[末层兼容说明](H3-NPU-V073-HANDOFF.md#standalone)。

## 5. 启动和排查

进入[五图运行与验收](H3-NPU-BEST-CONFIG.md#run)。重新开终端时先加载 CANN，再执行 `source build/h3-npu/env.sh` 并恢复模型路径。安装器不固定推理卡号。

| 现象 | 检查或处理 |
|---|---|
| 找不到 opc 或 ASCEND_HOME_PATH | 进入安装完整 CANN Toolkit 的开发环境，加载对应 set_env.sh |
| pip 请求联网获取 setuptools | 确认开发环境已装 setuptools 和 wheel，使用安装器的 PEP 517 离线步骤，检查安装日志首个错误 |
| VC 源码哈希不同 | 重新按第 2 节导出，检查 LF、归档排除项及固定提交。不要改写二进制 bundle |
| 旧包冲突或导入路径错误 | 新开 shell，检查 PYTHONPATH、用户 site、旧自定义 OPP。使用本次安装的 env.sh |
| 已有 build 目录或上次失败 | 保留日志，换新解压目录构建。底层构建日志见 `build/h3-npu/vc-attention/results/ascend_editable_install.log` |
| 只有 enabled=expcast | 核对 v6 覆盖目录、基础 OPP 及 f5。只有标记文件不能证明 INT8-PV 实际执行 |
| 旧权重已剥离，找不到 INT8 末层 | 从完整同源 `transformer_ref` 重新制表，指定新的 H3_DIT 与 H3_ADALN |
| 显存不足或长参考输入 | 确认资源和进程，改用 `auto` 单次入口评估。独立记录输入、驻留与时延，保留原失败结果 |
