# xGen MiniMax-H3 backend for vLLM-Omni

For the tested V0.7.3 recipe, see the [8 × 910B3 handoff](../docs/H3-NPU-V073-HANDOFF.md#omni), [server launcher](../tools/h3_sp8/omni.sh) and [multipart client](../tools/h3_sp8/request.py). V0.7.3 names the Git branch. The tested wheel identifies itself as `0.7.2.dev36`.

This plugin targets the MiniMax-H3 Base video pipeline in vLLM-Omni `v0.35.0rc1` on a single 8 × Ascend 910B3 host. It registers the existing `MiniMaxH3Pipeline` and `MiniMaxH3ModularPipeline` architecture names through `vllm_omni.general_plugins`. Existing model directories, clients, URLs and multipart requests stay the same. The separate LongCat patch is unrelated. This adapter does not register a separate disaggregated decoder or change non-H3 model registrations.

## Use an existing installation

Install the wheel built for your Python, PyTorch, torch_npu, CANN and device architecture on all workers. Keep your existing Omni installation. Set environment variables before starting the server and restart it to change profile.

```bash
python -m pip install --no-deps ./xgen_vllm_omni-*.whl
export XGEN_OMNI_ENABLE=1
unset XGEN_OMNI_PROFILE  # performance
```

If you have a `VLLM_PLUGINS` allow list, add `xgen` to that list and keep all required platform plugins. Set `XGEN_OMNI_PROFILE=compatible` to retain the native DiT. Unset `XGEN_OMNI_ENABLE` or set it to `0` to restore the unmodified registry. No changes to the installed Omni files are required.

| Mode | DiT | VAE and output |
| --- | --- | --- |
| Disabled | Native | Native |
| `compatible` | Native, including quantization and attention selection | xGen paired temporal scheduling with one tile per decoder call, Omni normalization, crop, audio and MP4 mux |
| `performance` | Dense SP8 W8A8, VcLaser v6, pipelined V/Q/K exchange, fused residual / AdaLN / quantization, fused SwiGLU | Paired temporal scheduling, batched spatial tiles, supported decoder ViT fusions and Omni MP4 mux |

### Resident SP8 deployment

The performance profile enables persistent weights with the single-transformer INT8 configuration below on 64 GiB 910B3 cards. Use an immutable checkpoint. Set `XGEN_OMNI_RESIDENT=0` before startup to use the previous stage-based policy with the same SP8 kernels, for instance when sharing HBM with other models. Smaller layer budgets, all-gather DLO, explicit component policies and the compatible profile keep Omni's weight management.

* The plugin declares independent roots in Omni's offload plan. DLO retains the remaining 50 block buffers between requests. Each Q, K, V and gate-up projection is stored once per worker in FRACTAL_NZ, with its original channel scales. A native fallback can stage the original grouped INT8 weights.
* The wide AdaLN projections stay backed by CPU weights. The plugin prepares exact tables for the actual video and audio schedule at the start of denoising, with one layer on the device at a time. Per-request lookup uses Omni's timestep list, actual embedding digest and weight version checks. No separate cache file is needed. The default cache budget for this topology is 1 GiB per rank. A smaller explicit budget limits reuse. A new schedule can incur setup cost. The final projection keeps its original quantization method.
* The image/video encoder, decoder and FP32 audio module stay on the worker after first use. Decoder Linear operands use FP16 NZ under the native FP16 decode autocast. Other decoder modules keep their original dtypes.
* With `--enable-diffusion-pipeline-profiler`, `XGEN_H3` logs include synchronized stage times, first-forward time, peak allocated device memory and weight reuse counters. The audio, chunk and MP4 scopes overlap. Use the whole request for latency and do not add nested timers. Warm each workload before measuring it.

Performance mode can change generated video and audio for the same seed. The compatible path aims to preserve the native output. Test with the target checkpoint and workload.

The plugin preserves Omni's loader, prompt handling, scheduler, process groups, request-level controls and AdaLN runtime cache. Use a dense `FLASH_ATTN` backend and transformer INT8 to exercise the accelerated attention path. Requests with unsupported attention layouts, packed batches, reference isolation or compact K/V use the native block. The VAE path needs the checkpoint's tile decoder and streamed MP4 output. `keep_steps` stays unset by default in Omni. The xGen CLI retains its default of 100. This adapter introduces no automatic reference truncation.

### Ref2VA example

```bash
export MINDIE_SD_FA_TYPE=ascend_laser_attention
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
vllm serve "$MODEL" --omni --host 127.0.0.1 --port 9098 \
  --trust-remote-code --task-type ref2va --num-gpus 8 --usp 8 --ring 1 \
  --text-encoder-tp-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --vae-patch-parallel-size 8 --enable-distributed-layerwise-offload \
  --dlo-no-use-allgather --dlo-resident-layers 50 \
  --enable-diffusion-pipeline-profiler \
  --diffusion-quantization-config '{"transformer":{"method":"int8"}}' \
  --diffusion-attention-backend FLASH_ATTN
```

The tested wheel uses Linux AArch64, CPython 3.12, PyTorch 2.13, torch_npu 2.13.0.post1 and CANN 9.3.0.P253. Rebuild native extensions for other stacks. Run this check in fresh processes from the checkout root with the wheel installed.

```bash
XGEN_OMNI_ENABLE=0 python x_vllm_omni/tests/check_install.py
XGEN_OMNI_ENABLE=1 XGEN_OMNI_PROFILE=compatible python x_vllm_omni/tests/check_install.py
env -u XGEN_OMNI_PROFILE XGEN_OMNI_ENABLE=1 python x_vllm_omni/tests/check_install.py
```

Use a trusted checkpoint. To compare modes, replay the same seed, prompt, images, reference video, sampler, steps and video codec options against `POST /v1/videos/sync`. Keep engine startup and warmup separate. For a 20-step Euler run with 50 DiT blocks, check each rank's `XGEN_H3` events for 1,000 SP8 dispatches, 2,000 F2BC calls, 1,000 SwiGLU calls and no native block fallbacks. The expected VcLaser schedule is 50 FP16-PV, 100 INT8-PV and 850 7-bit PV operations with K-group 4096 per rank. Only the output owner publishes frames. Verify the plugin was discovered in the worker process.

## Build from the xGen checkout

Use the target Ascend container. Set `BUNDLE` to an empty staging directory and source the CANN environment. The [VcLaser v6 build](../x_base/x_base/operator/vc_laser_int8pv/README.md) needs the stock vendor OPP from vc-attention. Supply the gain and bridge libraries from the same vendor build, linked against the target PyTorch and torch_npu. The resulting directory should contain these files.

```text
libh3_quanta2a_ops.so
libvc_laser_gain_head_cache.so
libvc_laser_quant_pv_runtime_cores_bridge.so
opp/
  op_api/
  op_impl/
  op_proto/
```

```bash
mkdir -p "$BUNDLE"
bash tools/build_vclaser_int8pv_override.sh --soc Ascend910B3 --out "$BUNDLE/opp"
cp "$VC_LIB_DIR/libvc_laser_gain_head_cache.so" "$BUNDLE/"
cp "$VC_LIB_DIR/libvc_laser_quant_pv_runtime_cores_bridge.so" "$BUNDLE/"
KERNEL=x_base/x_base/operator/npu_fusion/f5_quanta2a
cmake -S "$KERNEL" -B "$KERNEL/build" -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python)" -DCMAKE_PREFIX_PATH="$ASCEND_HOME_PATH"
cmake --build "$KERNEL/build" -j4
cp "$KERNEL/build/libh3_quanta2a_ops.so" "$BUNDLE/"
XGEN_OMNI_BUILD_BUNDLE="$BUNDLE" python -m pip wheel --no-deps --no-build-isolation \
  -w dist ./x_vllm_omni
```

Omit `XGEN_OMNI_BUILD_BUNDLE` for a Python-only wheel and point `XGEN_OMNI_BUNDLE` to that directory at runtime for performance mode. A missing performance bundle raises an installation error. Build from a clean source directory to avoid stale artifacts. The wheel includes the shared Python operators and does not require importing xGen's standalone service.

Run the discovery tests from the repository root with `PYTHONPATH=x_vllm_omni python -m pytest -q x_vllm_omni/tests`.

## Ascend 950 DT (V0.7.4)

On **8 × Ascend 950 DT (96 GiB/card)** with unmodified `vllm-omni` (`v0.35.0rc2+`, PyTorch 2.13, CANN 9.3.0.P253), the plugin exposes three profiles that require **zero changes to vLLM-Omni** and **no 910B3 VcLaser vendor OPP**:

| Profile (`XGEN_OMNI_PROFILE`) | Preset Alias | Omni Quant Flag | DiT & Attention Backend |
| --- | --- | --- | --- |
| `950_s0_base` (`950_bf16`) | `S0_base` | *(none — BF16)* | Keeps Omni BF16 DiT calculation precision + xGen 950DT lossless Triton Mod V2 / Cross-Block / QK-RoPE / `npu_swiglu` + overlapped PHAA SP8 (`XGEN_950_OMNI_PHAA_CHUNKS=7`, 2-block pacing) + M1 bit-exact BF16 Ascend C FA + 50-layer BF16 residency (early 26 GiB AdaLN CPU offload) + paired batched ND VAE + FP32 Audio VAE |
| `950_step1` (`950_step1_adaln_int8`) | `Step1_adaln_int8` | `--diffusion-quantization-config '{"transformer":{"method":"int8"}}'` | INT8 GEMM (direct-residency `FRACTAL_NZ` prepacked) + 950DT fused Residual/RMSNorm/AdaLN/Dynamic-INT8-Quant + QK-RoPE + overlapped PHAA SP8 + Ascend C HiF8 M4.3 FA + Omni native W8A8 `final_layer.adaln_proj` + FP32 Audio VAE |
| `950_step5a3` (`950_step5a3_adaln_int8`) | `Step5a3_adaln_int8` | `--diffusion-quantization-config '{"transformer":{"method":"int8"}}'` | `950_step1` + Ascend C HiF8 M4.3 Block-Sparse Attention (`sp=0.70`, dense steps `0..1` and `16..19`, `mask_reuse=2`, compact text/audio protected spans via `XGEN_950_BSA_MAX_PREFIX_RATIO=0.15` to prevent multi-ref Top-K starvation) |

> **950 DT defaults & hardware boundaries**:
> - **Reference resize alignment**: When a Ref2VA request omits `reference_resize_mode`, the 950 DT plugin defaults it to `"max"` (short edge `<= 2048`, matching standalone `--h3_reference_image_resize_mode max`; override with explicit request parameter or `XGEN_OMNI_REF_RESIZE_MODE=none`).
> - **ND VAE decoder & FP32 Audio VAE**: Ascend 950 DT FP16/BF16 `F.linear` requires native ND weights (never call 910B3 `pack_decoder` on 950 DT), and Audio VAE stays strictly FP32 across all hardware.
> - **PHAA memory pacing**: `XGEN_950_PHAA_MAX_INFLIGHT=2` (default) bounds cross-stream lookahead under `expandable_segments:True` + `TASK_QUEUE_ENABLE=2`, keeping peak HBM around `43–48 GiB / 96 GiB` even on heavy ref-video + 6-image workloads.

Build the three Ascend 950 DT Ascend C attention extensions once, install the plugin, and launch with [omni_950_xgen.sh](../tools/h3_sp8/omni_950_xgen.sh) (see [950 DT V0.7.4 Handoff](../docs/H3-NPU-950DT-V074-HANDOFF.md)):

```bash
bash tools/build_h3_950dt_ops.sh --soc Ascend950DT_9582 --out ./build/h3-950dt-ops
XGEN_OMNI_950_BUILD_BUNDLE=./build/h3-950dt-ops python -m pip wheel --no-deps --no-build-isolation -w dist ./x_vllm_omni
python -m pip install --no-deps ./dist/xgen_vllm_omni-*.whl
XGEN_OMNI_ENABLE=1 XGEN_OMNI_PROFILE=950_step1 python x_vllm_omni/tests/check_install.py

# Important on 8 x Ascend 950 DT: never export HCCL_NPU_SOCKET_PORT_RANGE=auto
export H3_OMNI_MODEL=/path/to/MiniMax-H3
bash tools/h3_sp8/omni_950_xgen.sh Step1_adaln_int8 ref2va
```
