# V0.7.3 · MiniMax-H3 八卡复现交接

[仓库首页](../README.md) · [独立版](#standalone) · [Omni 插件](#omni) · [对照结果](#measurements) · [验收](#verify)

## 先选目标

第一次部署独立版请从[离线安装与制表](H3-VC-INSTALL.md)开始。标准六项输入可直接用 [B3 performance 入口](H3-NPU-BEST-CONFIG.md#run)完成预检、三次正式计时和成片校验。下文保留底层命令及多后端对照。当前默认是 `omni + int8`，12 月 13 日的独立版历史数据使用 `legacy + bf16`。

| 目标 | 环境 | 启动入口 | 观察值 |
|---|---|---|---|
| 独立 xGen 五图最快配置 | 独立版 | `bash tools/h3_sp8/xgen.sh peak image5 3` | 同一个进程组预热 1 次，再测 3 次，取中位数与最低值 |
| 复核首页的三行独立版数据 | 独立版 | `bash tools/h3_sp8/xgen.sh matched all` | 文本编码器按需加载，三种输入各预热 1 次、计时 1 次 |
| 已有 Omni 客户端，启用 xGen | Omni | `bash tools/h3_sp8/omni.sh` | 服务就绪后在另一终端运行 `python tools/h3_sp8/request.py all` |

从仓库根目录执行。选一条路线运行，退出并核对卡已释放，再用同一组卡跑下一条。模型、输入、二进制和容器镜像另行准备。以下记录针对 Linux AArch64、Python 3.12、单机 8 × Ascend 910B3 64 GiB、单请求 Ref2VA Base。其他卡型、并发、LoRA、多模型混部和 2K Refiner 需要单独验收。

### 版本与检查

```bash
git clone --branch V0.7.3 --single-branch https://github.com/lightnateriver/xGen.git
cd xGen
git rev-parse HEAD
npu-smi info
python tools/collect_env.py
ffmpeg -version
ffprobe -version
```

确认卡 0–7 均可用，FFmpeg 支持 H.264 和 AAC。在目标环境加载对应的 CANN 环境脚本。两套 Python 包和 Ascend C 构建目录分开保存，尤其不要把另一套 PyTorch 的共享库放到搜索路径首位。

| 组件 | 独立版实测环境 | Omni 实测环境 |
|---|---|---|
| PyTorch / torch_npu | 2.10.0+cpu / 2.10.0.post4 | 2.13.0+cpu / 2.13.0.post1 |
| CANN | 9.1.0 | 9.3.0.P253 |
| Diffusers / Transformers | 0.40.0 / 5.14.1 | 0.42.1 / 5.19.0 |
| 其他 | triton-ascend 3.2.2，accelerate 1.12.0 | vLLM 0.35.0+empty，vllm-ascend 0.30.0.post2.dev232+ge1ee54b6c |
| 代码 | 从本分支加载 x_base 与 x_diffusers | Omni v0.35.0rc1，xgen-vllm-omni 0.7.2.dev36 |

`V0.7.3` 是 Git 分支名。适配代码基于 `v0.7.2-temp@b8111a0`，插件入口为 `cdf794e`，补齐规则为 `e07701a`，驻留与权重布局为 `b0a3737`。保留已测 wheel 的包版本。PyTorch 版本字符串含 `+cpu`，设备由 torch_npu 提供。

### 输入与计时

从本轮离线复测包 `omni-xgen-h3-p01-sp8-20261213.zip` 的 `inputs/` 取素材，或把 `H3_INPUTS` 指向同一套输入。仓库仅提交[输入哈希](../tools/h3_sp8/inputs.sha256)。没有原始素材时可用自有 PNG 和提示词试运行，输入哈希不同就不能认定复现了表中数据。

```bash
export H3_INPUTS="$PWD/../inputs"
python tools/h3_sp8/cases.py --check-image5 "$H3_INPUTS"
# 仅 video5 或 all 需要额外校验参考视频
# manifest="$PWD/tools/h3_sp8/inputs.sha256"
# (cd "$H3_INPUTS" && sha256sum -c "$manifest")
```

| case | 输入顺序 | 输出 | 有效 / 补齐 token |
|---|---|---|---:|
| `image5` | `prompt.txt` 与 `ref01.png` 至 `ref05.png` | 124 帧 | 48,957 / 49,152 |
| `image10` | 同一五图和提示词 | 243 帧 | 84,633 / 86,016 |
| `video5` | 五图后追加 `reference-rain-2p5s.mp4` | 124 帧 | 54,027 / 55,296 |

纯图测试只需文本和五张图。视频参考为 672 × 384、24 fps、60 帧。独立版复现脚本仅在 `video5` 或 `all` 的测试进程中临时固定 Diffusers 参考视频画布，匹配 Omni 的输入。其他参考视频请用正常推理入口重新记录实际长度。

两路使用 1344 × 768、24 fps、Euler 20 步、视频与音频 shift 为 12 和 3、seed 42、H.264 ultrafast CRF 18、32 kHz 双声道音频。5 秒和 10 秒是请求档位，对应输出约 5.167 和 10.125 秒。独立版 `keep_steps=100`，Omni 不传该字段。保留全部参考，不开启参考隔离、KV 近似或跳步。

<a id="standalone"></a>
## 独立 xGen

### 先准备一次

已有可用资产可跳过对应构建步骤。按[模型说明](H3-MODELS.md#base)准备完整 Diffusers 目录，含 `transformer_ref`、`vae`、`audio_vae`、文本组件与调度器。依赖已安装时先完成[独立仓下载、框架安装和八库验卡](../x_base/NPU_FUSION.md#xgen-v073)。手动安装时保持同一个 Python 环境。已通过整套离线安装器完成部署时，先执行 `source build/h3-npu/env.sh`，跳过 VC 和覆盖包构建。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export XGEN_DEVICE=npu
export H3_MODEL="$PWD/weights/base"
export H3_DIT="$PWD/model-cache/base-ref2va"
export H3_ADALN="$PWD/model-cache/ref2va-21step.safetensors"
mkdir -p model-cache
python tools/adaln_cache/prepare_h3_base_cache.py \
  --source "$H3_MODEL/transformer_ref" --model-variant Ref2VA --steps 20 \
  --output "$H3_ADALN" --stripped-output "$H3_DIT"
```

20 次 DiT 更新对应 21 个采样点。请使用同一 checkpoint 生成的剥离版 Transformer 与调度表。51 点表对应 50 步，不能改名混用。

#### 独立版的噪声与末层 AdaLN

- NPU Base T2VA、I2VA（FL2VA）和 Ref2VA 默认 `--h3_noise_mode omni`。每个首尾帧或视觉参考、目标视频和目标音频都从请求 seed 开始，使用 CPU FP32 生成噪声。视觉条件按 Omni 的规则截取扩展时间维的前缀。常规和重叠编码使用同一规则。选择 `legacy` 可恢复共用生成器的顺序抽样。
- 开启 `--adaln_cache_file` 时，默认 `--h3_final_adaln int8`。时间嵌入保留 FP32，`norm_out.linear` 使用 NPU W8A8 矩阵乘生成 BF16 的 shift 和 scale。50 个 DiT 块的表和 VAE 路径保持原样。选择 `bf16` 可使用原末层表。
- [两种制表命令](H3-MODELS.md#adaln-npu)均写入原末层及 `final_w8a8_timesteps`、`final_w8a8_rows`。旧表首次选中 INT8 时按当前调度和条件在进程内补算末层，原文件不变。T2VA 和 I2VA 从 `$H3_MODEL/transformer` 读取时间嵌入和输出投影的 6 个张量，Ref2VA 从 `$H3_MODEL/transformer_ref` 读取。缺少所需权重时会报错。仅部署剥离权重的环境可在制表机生成新表再分发。
- 日志检查 `H3 t2va noise mode=omni`、`H3 fl2va noise mode=omni` 或 `H3 ref2va noise mode=omni`，并核对 `H3 final AdaLN mode=int8`。复现下方历史配置时指定新的 `H3_RUN`，执行 `H3_NOISE_MODE=legacy H3_FINAL_ADALN=bf16 bash tools/h3_sp8/xgen.sh peak image5 3`。两个开关独立于主干的 `--matmul_quant`，不修改 Omni 服务。

先按[VC-Attention 安装文档](H3-NPU-DEFAULT.md#vc)安装带原生 ExpCast、gain 和 bridge 的版本。在当前 CANN 环境编译以下库。已安装 VC 但脚本未找到基础 OPP 时，传入 `--stock-opp` 指向 `packages/vendors/vc_laser_quant_pv_runtime_cores`。

```bash
export H3_VC_ATTN_OPT_DIR="$PWD/build/vclaser_int8pv_override_Ascend910B3"
bash tools/build_vclaser_int8pv_override.sh --soc Ascend910B3 --out "$H3_VC_ATTN_OPT_DIR"
```

### 热态启动

在新终端中重新导出以上模型和 OPP 变量，并激活装有 xgen_ops 的同一环境。以下两个运行目录都必须是新路径。启动器不会覆盖原有结果。

```bash
export H3_INPUTS="$PWD/../inputs"
export H3_RUN="$PWD/outputs/xgen-peak-$(date +%s)"
bash tools/h3_sp8/xgen.sh peak image5 3
python tools/h3_sp8/verify.py "$H3_RUN"

# 要对照三组基准时再执行以下命令
export H3_RUN="$PWD/outputs/xgen-matched-$(date +%s)"
bash tools/h3_sp8/xgen.sh matched all
python tools/h3_sp8/verify.py "$H3_RUN"
```

[启动器](../tools/h3_sp8/xgen.sh)通过 torchrun 启动 8 个进程，[驱动](../tools/h3_sp8/run_xgen.py)在每卡复用同一个 InferenceManager。固定 SP8、文本 TP8、PHAA7、`2,3,2` 头分组、`h3_refiner_ff_chunk_size=0`、INT8、VcLaser v6、NZ、tiles 与编解码器常驻。CLI 的 `--atten vc` 选择 VC 入口，实际 v6 由覆盖包、开关和命中记录确认。

| 配置 | 文本编码器 | 准备与计时 | 适用范围 |
|---|---|---|---|
| `peak` | 常驻 | 条件重叠、CPU 噪声预采样重叠，取消 `DEBUG_TIME` | 五图 `image5`、`image10`。显存紧时先看峰值 |
| `matched` | 按需加载 | 关闭两种重叠，`DEBUG_TIME=1` | 本轮同机对照、混合参考。历史对照还插入了解码边界同步与 latent 取样钩子，便携脚本省去这两项诊断 |

`DEBUG_TIME=0` 仍是非空字符串，和条件重叠互斥，需 `unset DEBUG_TIME`。更大输入可参考[历史显存分档](H3-NPU-V072-HANDOFF.md)，另记配置。独立版的常规 HTTP 接入见[在线指南](H3-ONLINE.md)，该接口的耗时未用于本表。

<a id="omni"></a>
## vLLM-Omni + xGen

### 确认是 v0.35.0rc1

使用匹配的 vLLM 和 Ascend 环境。实测镜像中 Omni 包的元数据显示为 `0.35.0rc2.dev29+gbd7b9d822.npu`，运行时通过 PYTHONPATH 优先加载下列 rc1 源码。核对实际导入路径和源码，避免只看 pip 版本。

```bash
git clone --depth 1 --branch v0.35.0rc1 https://github.com/vllm-project/vllm-omni.git ../omni-rc1
export OMNI_SRC="$(cd ../omni-rc1 && pwd)"
test "$(git -C "$OMNI_SRC" rev-parse HEAD)" = 3c25397fae0dad53c8c6fbadc8b569dfaf830af4
export PYTHONPATH="$OMNI_SRC${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import vllm_omni; print(vllm_omni.__file__)'
sha256sum "$OMNI_SRC/vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py"
```

实测 pipeline 文件 SHA256 为 `a4243d263a91aa4d66b40df8ec72e5c2a8cde85bfeae068f99652d6ffa40ab64`。该方式假定已有可运行的 Omni NPU 环境，源码目录不会安装 vLLM、Ascend 依赖或模型。

### 权重与 wheel

```text
weights/omni/
├── model_index.json                 # _class_name = MiniMaxH3Pipeline
└── Ref2VA/
    ├── model_index.json
    ├── transformer/                 # Omni 格式，完整 AdaLN
    ├── video_vae/                   # 原生 ViT decoder 与对应配置、模型代码
    ├── audio_vae/
    ├── processor/
    ├── text_encoder/
    └── tokenizer/
```

已有可工作的 Omni 用户直接使用原模型根目录。不要传入独立版的剥离权重或离线表。运行时根据真实时间步和权重版本构建精确投影表，逐层释放宽投影设备权重，CPU 保留主权重。预算默认每卡 1 GiB，更换调度或新输入布局可能引发准备开销。

有匹配平台的 wheel 优先直接使用。实测文件 `xgen_vllm_omni-0.7.2.dev36-cp312-cp312-linux_aarch64.whl` 的 SHA256 为 `d1c608aeb595747f3bd647bedbd47d3dec2bef01a69e415f38a20c7e139121db`。该文件属于分仓前的历史实测。当前源码的 performance 模式在 Omni 环境中单独安装 `xgen_ops`。按[打包说明](../x_vllm_omni/README.md#build-from-the-xgen-checkout)准备 `BUNDLE`，仅包含 VC gain、VC bridge 和 v6 OPP。用完整 checkout 构建以共享 x_base 的 Python 适配层。

```bash
# 仅当需要从源码构建，先按打包说明设置 BUNDLE
XGEN_OMNI_BUILD_BUNDLE="$BUNDLE" python -m pip wheel --no-deps --no-build-isolation \
  -w dist ./x_vllm_omni
```

```bash
# 每个包只保留一个与当前 Omni 环境 ABI 匹配的 wheel
python -m pip install --no-deps ./dist/xgen_ops-*.whl
python -m pip install --no-deps --force-reinstall ./dist/xgen_vllm_omni-*.whl
export XGEN_OMNI_ENABLE=1 XGEN_OMNI_PROFILE=performance XGEN_OMNI_RESIDENT=1
python x_vllm_omni/tests/check_install.py
```

若配置了 `VLLM_PLUGINS` 白名单，保留现有平台插件并加入 `xgen`。注册检查应显示两个架构均指向 `PerformancePipeline`，且能解析融合算子。只有 Python 文件的 wheel 需在每个 worker 配置 `XGEN_OMNI_BUNDLE`。在同一虚拟环境内使用 python 和 vllm。

### 启动与调用

```bash
# 终端 A，继承上面的 PYTHONPATH，使用可信本地模型
export H3_OMNI_MODEL="$PWD/weights/omni" H3_PORT=19462
mkdir -p outputs
set -o pipefail
bash tools/h3_sp8/omni.sh 2>&1 | tee outputs/omni-server.log
```

```bash
# 终端 B，在服务所在容器内运行，需要 requests、ffprobe、ffmpeg
export H3_PORT=19462 H3_INPUTS="$PWD/inputs" H3_RUN="$PWD/outputs/omni-$(date +%s)"
curl -fsS "http://127.0.0.1:$H3_PORT/health"
python tools/h3_sp8/request.py all
python tools/h3_sp8/verify.py "$H3_RUN" --server-log outputs/omni-server.log
```

要最快验证链路，将 `all` 换成 `image5`。重复三次可加 `--repeats 3`。校验器按 rank 顺序配对，需独占这一段服务日志。对长期在线服务只取本轮请求对应的完整日志段。每次新开服务前将原日志另存，避免 tee 覆盖。

[服务脚本](../tools/h3_sp8/omni.sh)固定本机监听、离线权重、performance、USP8、Ring1、DiT TP1、文本 TP8、tile 8、DLO 本地 50 层、关闭 DLO all-gather、INT8 和 FLASH_ATTN。Omni 接收 [multipart 请求](../tools/h3_sp8/request.py)，插件在 worker 内处理支持的稠密 SP8 路径。开启了 profiler，供阶段同步计时与逐卡验收。无需在 Omni 中额外设置独立版的 H3 系列开关。

<a id="measurements"></a>
## 基准、差距与精度

### 先核对启动脚本的五图结果

2026-12-13 同机顺序复核，`inputs.json` 的 `matches_reference` 均为 true。下表的启动复核与后面的三组对照是两轮独立测量。精确耗时、八卡执行计数、输出 SHA256 和版本见[机器可读记录](benchmarks/h3-v073-sp8.json)。其中 `launch_check_image5` 是启动复核，`comparison` 是四路对照，`cosine` 是共同音频区间的波形余弦相似度。

| 路线 | 首次使用 | 正式请求 | 复核结果 |
|---|---|---|---|
| 独立 xGen · peak | 第一次调用含模型加载 103.82 s，预热生成与保存 48.31 s | 43.049、42.821、42.895 s | 中位数 42.895 s，单卡最大分配 38.06 GiB，三条 MP4 均与 matched 五图 5 秒样本一致 |
| Omni + xGen · performance | 健康检查就绪 238.20 s，预热 HTTP 159.75 s | 47.516 s | 最慢卡 forward 46.400 s，DiT 40.950 s，最大分配 29.00 GiB，8 卡逐卡命中 |

插件与独立版 `peak` 中位数差 4.621 s，和 `matched` 的差距要分别报告。本次两套新入口均实际运行了 `image5`。三组请求的参数和素材顺序逐条核对了上一轮记录，三组时延沿用原始对照，没有当作新入口重跑数据。新一轮服务退出时 Omni 报过编排进程等待 30 秒超时，后续清理完成并确认 8 卡均无进程，退出时间未计入请求。

### 四路对照的分阶段数据

[首页](../README.md#h3-results)列出四路端到端对照。下表是同一轮各阶段实测秒数，每对数值均为 **Omni + xGen / 独立 xGen matched**。取最慢卡，阶段边界略有差异，嵌套计时不可相加。

| case | DiT | 文本 | 参考编码 | 音频解码 | 视频至 MP4 | 单卡最大分配 GiB |
|---|---:|---:|---:|---:|---:|---:|
| image5 | 40.921 / 38.705 | 2.331 / 4.101 | 0.697 / 0.445 | 0.977 / 0.972 | 2.132 / 1.971 | 29.00 / 32.63 |
| image10 | 102.294 / 100.222 | 1.402 / 4.264 | 0.695 / 0.440 | 1.849 / 0.568 | 4.106 / 3.704 | 29.46 / 36.03 |
| video5 | 50.316 / 47.657 | 1.638 / 5.072 | 1.616 / 1.244 | 0.971 / 0.967 | 2.118 / 1.911 | 29.65 / 34.22 |

- **冷启动**　四路对照里 Omni 服务就绪 232.14 s，首次五图预热 177.03 s，首次 AdaLN 预计算 7.99 s。启动和预热均不进入热态表。独立版以 `InferenceManager.infer` 返回的生成与保存时间为准，另记 `wall_seconds`。显存为框架最大分配量，不等于 npu-smi 峰值。
- **固定同一份 10 秒 latent**　独立测试预热 1 次后测 3 次，按轮取最慢卡的中位数。视频到 MP4 为 4.106 / 3.911 s，RGB PSNR 41.72 dB、亮度 SSIM 0.9867。整段音频解码 1.852 / 1.841 s，原始 PCM 完全相同。独立版单独开启 405 个音频 latent 的时间切分后降至 0.559 s，PCM 逐样本一致。**插件仍整段解码**，约 1.28 s 的机会尚未计入其成绩。
- **精度**　按表格顺序，本轮插件相对原生 Omni 的全片 RGB PSNR 为 22.64 / 27.47 / 29.72 dB，亮度 SSIM 为 0.8826 / 0.9244 / 0.9421。此轮独立版沿用历史噪声抽样顺序和 BF16 末层表。混合参考第一处切镜本轮和原生均在 1.875 s，比上轮插件晚 2 帧，需看第 45 帧附近并试听。视频可解码和算子命中均不能替代人工质量验收。

<a id="verify"></a>
## 验收与排查

无需设备即可运行 `python -m unittest discover -s tools/h3_sp8 -p 'test_*.py'` 检查预热顺序、逐卡覆盖和回退识别。设备测试仍以真实请求与输出为准。

[校验器](../tools/h3_sp8/verify.py)核对正式 MP4 哈希、帧数、尺寸、帧率、采样率、声道和全片 FFmpeg 解码。哈希只验证本轮保存的文件未被替换。每个输出目录保留 `inputs.json`、`metrics.jsonl`、预热视频和正式视频。保留运行命令、git SHA、软件版本、开关、日志与模型版本，汇报所有正式值和中位数，不能把预热计入。

| 症状或验收项 | 预期与操作 |
|---|---|
| 独立版加速路径 | run.log 中应有 `int8pv=True`、`p7=0 kg=1`、`p7=1 kg=32`。无命中时核对 OPP、gain、bridge 和本次编译的 f5 |
| Omni 逐卡执行 | 正式请求每 rank 有 20 次 DiT，1,000 次 SP8，2,000 次 F2BC，1,000 次 SwiGLU。FP16 / INT8 / 7-bit K4096 分别 50 / 100 / 850 次。无 `native_*` 回退 |
| 热态权重 | 每卡复用 200 份 DiT NZ，AdaLN 命中 1,020 / 未命中 0，视频编码、解码和音频均复用。Omni 合并 QKV 后 decoder 为 146 份 NZ，对应独立版 218 份 |
| 服务就绪但慢 | 先查 `resident=True` 和 `XGEN_H3`。内存策略须匹配单模型、固定权重、64 GiB、50 层本地 DLO。不要把配置了 INT8 当作命中证明 |
| 卡数、请求不匹配 | 检查 8 个 rank、真实 token、补齐长度及输入 SHA。packed batch、参考隔离或紧凑 KV 等可能走原生回退，需另行测量 |
| 退出与恢复 | 只停止本次服务，等待 worker 退出，用 `npu-smi info` 确认全部资源释放。恢复原生时用原 Omni 命令设置 `XGEN_OMNI_ENABLE=0` 后重启，勿复用强制性能配置的脚本 |
