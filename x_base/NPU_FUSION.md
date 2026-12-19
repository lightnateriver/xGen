# H3 融合算子安装和验证

<a id="xgen-v073"></a>
## 在 xGen V0.7.3 中使用 xgen_ops

xGen V0.7.3 对应 `xgen-ops==0.7.3`。旧框架 v0.7.1 使用[独立的七库版本](https://github.com/yjb767868009/xgen_ops/tree/v0.7.1)，缺少 F5 和残差归一化量化。两个版本请分开安装。模型仍调用 `x_base.operator.npu_fusion`。该层保留 H3 形状检查、快速路径选择和通信调度，按需调用 `xgen_ops`。无需指定八个动态库的路径。切换版本后请新开进程，避免同一进程加载两套同名算子。

### 1. 安装算子和框架

从 xGen 根目录执行。先准备 Linux aarch64、CANN Toolkit 与算子包、CMake 3.20 以上、C++17、匹配的 PyTorch、torch_npu 及框架依赖。源码构建需要 setuptools 77.0.3 或更新版本和 wheel。已有同级算子仓时跳过下载，保留所需版本。已安装匹配的算子 wheel 时跳过源码安装。

```bash
git clone --branch v0.7.3 --single-branch https://github.com/yjb767868009/xgen_ops.git ../xgen_ops
source /usr/local/Ascend/cann-9.1.0/set_env.sh
python -m pip install -e ../xgen_ops
python -m pip install --no-build-isolation --no-deps -e ./x_base -e ./x_diffusers
python -c 'import xgen_ops; assert xgen_ops.__version__ == "0.7.3"; print(xgen_ops.__file__)'
```

算子仓负责原生编译，x_base 安装仅包含 Python 适配层。请移除旧终端中设置的 `XGEN_BUILD_NPU_FUSION=0`，它会跳过独立包的编译。无需加载旧的 `build/xgen-ops-env.sh` 或设置 `H3_*_LIBRARY`。可编辑安装后保留源码目录和构建结果。有卡安装会自动验卡，请预先指定已分配的空闲卡。无卡构建时不挂载设备和宿主驱动。

### 2. 验证

```bash
# Meta 检查需要已构建的库，不执行设备计算
XGEN_NPU_META=1 python x_base/tests/test_npu_fusion_meta.py

# 在运行机执行。将 0 换成已分配的空闲卡
ASCEND_RT_VISIBLE_DEVICES=0 python -m xgen_ops.smoke
ASCEND_RT_VISIBLE_DEVICES=0 python x_base/tests/check_xgen_ops.py
```

第一条设备命令检查八库哈希和基础数值。第二条通过 xGen 调用 34 个接口，检查库来源、有效输出、浮点有限性和 3 条快速路径。可用 `--reference` 传入同种输入下 `xgen_ops/tests/compare_builds.py` 的单轮 JSON，对比 76 项输出的类型、形状与有效字节哈希。单卡测试不覆盖 SP8 通信或整网推理。

### 3. 断网部署和整套安装

在联网机器下载并锁定算子源码，传入匹配的开发环境。若构建依赖已装好，使用 `python -m pip install --no-build-isolation --no-deps -e ../xgen_ops`。也可在同一架构及匹配的 Python、CANN、PyTorch 和 torch_npu ABI 下构建 wheel，再到目标环境安装。

```bash
# 在开发环境的 xGen 根目录
python -m pip wheel --no-deps --no-build-isolation ../xgen_ops -w dist

# 在目标环境，只选择一个匹配的算子 wheel
python -m pip install --no-index --no-deps ./dist/xgen_ops-*.whl
```

[整套离线安装器](../docs/H3-VC-INSTALL.md)使用自己的虚拟环境。将第二个参数指向算子源码目录或 wheel。已准备好 VC 和框架环境的用户可直接按上方步骤安装。工具脚本 `bash tools/build_h3_optimizations.sh ../xgen_ops` 也会调用同一套独立包安装流程。

### 接口兼容性

- 常规推理按需导入独立包。由 `Kernels.get` 管理的可选功能在包或库加载失败时记录回退原因。显式调用 F5 或必需的融合接口时，请确保已安装匹配的包。执行错误直接向上报告。
- 保留 `H3_SWIGLU_FAST`、`H3_SWIGLU_FAST_TILE`、`H3_F2BC_FAST`、`H3_F2BC_FAST_EXACT_RES` 和 `H3_NPU_VECTOR_BLOCKS`。旧 scalar、vector Python 入口转到 reuse 实现。常规 NQ2 统一使用缓存版，`cached=False` 会跳过 F2BC 快速路径。
- SP8、VC-Attention、VcLaser OPP 和模型资产仍由各自的[视频](../docs/H3-NPU-V073-HANDOFF.md#standalone)或[图像](../docs/H3-IMAGE-SP1-NPU.md)流程准备。Omni 的 performance 模式需要在它自己的运行环境中安装匹配的算子包。
