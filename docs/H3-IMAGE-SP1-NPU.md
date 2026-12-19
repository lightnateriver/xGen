# H3-Image · 910B3 单卡推理

[环境与模型](H3-IMAGE.md#environment) · [启动脚本](../example/diffusers/scripts/run_h3_image_sp1.sh) · [单卡 45 点性能与精度](H3-IMAGE-SP1-BENCHMARK.md) · [迁移前后对照](H3-IMAGE-SP1-BENCHMARK.md#migration)

基于 xGen V0.7.3 的 `6437141`，优化实现为 `7896bf0`。保留六步 PDD、原始噪声和末层输出头，复用视频推理中的 W8A8 线性层、F2BC、SwiGLU、VC v6 和 VAE ViT 优化。SP1 上直接处理 56 个头，不创建虚拟的八路通信。默认的 Image 入口和四卡脚本不启用新开关。

## 选择配置

| 启动参数 | DiT | VAE | 建议 |
|---|---|---|---|
| `before` | 原始 W8A8、SDPA、FFN 分块 2048 | 原始，每批 1 块 | 复核旧结果 |
| `decode` | 同上 | ViT FP16、NZ、32 维 RoPE、PFA、SwiGLU，每批最多 16 块 | 重视与原图的一致性 |
| `fast` | W8A8、选择性 NZ、F2BC、共享 QKV 量化、SwiGLU、VC v6、FFN 分块 8192 | 与 decode 相同 | 允许细节变化，优先降低延迟 |

所有配置使用常驻 DiT 和文本编码器、W8A8 文本投影、条件缓存、AdaLN 表、RGB8 与 SP1 / TP1。单卡 64 GiB 已验证，其他容量需要另测。视频专用音频、SP8 的通信与重叠以及视频末层时间表不进入单卡路径。保留多卡入口，未经本轮硬件验证。

## 准备

图像与视频分别使用独立进程。进程内共享的注意力管理器会在加载模型时更新后端，`vc_v6` 只给图像主块选择 VC，短序列 Token Refiner 保持 SDPA。保留视频的 OPP 目录，给图像配置单独的 56 头版本。

使用已安装 MiniMax-H3-Image 及其 Diffusers 实现、xGen、CANN 及 torch_npu 的 Linux aarch64 环境。测试环境为 910B3、torch 2.10.0+cpu、torch_npu 2.10.0.post4、Diffusers 0.42.0.dev0（0905b667）和 Transformers 5.14.1。fast 还需要带 ExpCast、gain 与 bridge 的 [VC-Attention 安装](H3-NPU-DEFAULT.md#vc)。先完成[独立仓下载和八库接入](../x_base/NPU_FUSION.md#xgen-v073)。以下命令从仓库根目录运行，环境变量指向自己的模型和安装目录。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0  # 替换为一张可用卡
export H3_IMAGE_MODEL=/path/to/MiniMax-H3-Image
export H3_VC_ATTN_STOCK_DIR=/path/to/attention_install/packages/vendors/vc_laser_quant_pv_runtime_cores
export H3_VC_ATTN_OPT_DIR="$PWD/build/h3_image_sp1_vc56_910b3"
python -c 'import xgen_ops; print(xgen_ops.__file__)'
bash tools/build_vclaser_int8pv_override.sh --soc Ascend910B3 \
  --stock-opp "$H3_VC_ATTN_STOCK_DIR" --out "$H3_VC_ATTN_OPT_DIR"
```

最后一条命令会重建输出目录。为 56 头版本指定专用新路径，保留原有视频 OPP。独立仓指定版本的 f5_quanta2a 已包含单片打包和 Image 的 32 维旋转位置编码支持。fast 启动器将新 OPP 放在 stock 前，两个目录都必须在 Python 启动之前设置。旧内核可能把已打包的 V 当成普通 FP16 数据。加载时自动用合成输入核验 56 头的 INT8-PV 和 7-bit PV，拒绝错误的算子组合。

## 文生图与参考图编辑

从仓库根目录执行。`fast 1024`、`fast 2048`、`fast 4096` 分别生成对应边长的方图。脚本设置 `--min_generation_area` 为边长的平方。若使用 Context-IR 进行提示词扩写，先保存扩写结果，再给所有对照组传同一份文本。

```bash
mkdir -p runs/h3-image
bash example/diffusers/scripts/run_h3_image_sp1.sh fast 1024 \
  --prompt 'A chef passes a bowl of noodles to a woman in a yellow raincoat at a night market.' \
  --save_path runs/h3-image/t2i.png --warmup 1 --repeat 1
```

编辑时按 `--image_path_list` 的顺序准备参考图，以下示例需要两张本地图片。模型入口最多接收 16 张，实际能完成的规模受参考图尺寸、长宽比、输出画布和设备容量影响。

```bash
bash example/diffusers/scripts/run_h3_image_sp1.sh fast 2048 \
  --image_path_list inputs/person.png inputs/market.png \
  --prompt 'Place the woman from <Picture 1> in the night market from <Picture 2>. Preserve her face and the yellow raincoat.' \
  --save_path runs/h3-image/r2i.png --warmup 1 --repeat 1
```

### 精度与长序列

- 50 个 DiT 块的注意力及 FFN 线性层为 W8A8，块内 AdaLN 使用 BF16 权重预计算。末层 `norm_out.linear` 保留 BF16，六个 PDD 输出头为 FP32。视频末层 INT8 配置只用于相应视频路径。
- 文生图与原生 Omni 使用相同的目标噪声。参考图编辑中，xGen 先抽参考 VAE 后验，Omni 先抽目标噪声。比较生成效果时，应区分原生同种子和对齐初始图像张量两种口径。[精度表](H3-IMAGE-SP1-BENCHMARK.md#accuracy)采用后者。
- 单卡有效长度不超过 32,768 时，主块按步使用 PV16、PV8、PV8、PV7、PV7、PV7。超过阈值会回退到 VC FP16。可用 `npu_hits` 中的 `vc_fp16_fallback` 检查是否回退。多图和超宽图的具体耗时及显存见[实测表](H3-IMAGE-SP1-BENCHMARK.md#performance)。

## 三种配置的静物复测

```bash
prompt='A red ceramic teapot on the left and a white cup on the right, studio photo.'
for profile in before decode fast; do
  for side in 1024 2048 4096; do
    bash example/diffusers/scripts/run_h3_image_sp1.sh "$profile" "$side" \
      --prompt "$prompt" --save_path "runs/$profile/$side.png" --warmup 1 --repeat 3
  done
done
```

以下静物测试与 45 点对照分开统计。上述 CLI 命令每种尺寸重新加载模型。静物实测采用下方完整提示词、seed 42，每套配置在单一常驻进程中按分辨率从小到大执行，每档预热 1 次，取随后 3 次中位数。时间从发起生成到同步获得 RGB 图像，PNG 保存另计。CLI 输出的 npu_hits 是该管线累计调用量，含预热。按每张图计算，fast 应转换 200 个权重，F2BC 命中 600 次、共享 QKV 量化 300 次、PV16 / PV8 / PV7+K4096 分别 50 / 100 / 150 次。单卡序列超过 32768 时使用 FP16-PV 备选路径，不能计入上述命中数。

> A photorealistic studio photograph of one glossy red ceramic teapot beside one white porcelain cup and its saucer, on a pale stone table near a large window. The teapot is on the left and the cup is on the right. Show the complete handle, lid, spout and cup. Soft natural side lighting, coherent shadows, realistic reflections, restrained neutral background, sharp material detail. No people, no lettering and no watermark.

### 静物结果

| 边长 | before 秒 | decode 秒 | fast 秒 | fast 加速 | fast PSNR | fast SSIM-Y | decode SSIM-Y |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 2.363 | 1.448 | 1.368 | 1.73× | 25.38 dB | 0.93818 | 0.99954 |
| 2048 | 9.607 | 5.171 | 4.363 | 2.20× | 23.73 dB | 0.95060 | 0.99952 |
| 4096 | 50.817 | 34.613 | 20.523 | 2.48× | 24.47 dB | 0.93421 | 0.99954 |

每组 3 次正式运行的像素与预测哈希均一致。decode 相对 before 的六步预测逐位一致。fast 的最终预测余弦相似度为 0.97565、0.98264 和 0.97888。报告对照的是相同模型及输入的原始 W8A8 图像。样本只有一条静物提示词、一个种子，无法推断人物、文字、编辑或其他分辨率的质量。另一次融合 DiT 配原生 SDPA 的 4K 预热显存不足，不属于表中的三种配置。
