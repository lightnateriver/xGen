# Experimental H3 block executor

For resident SP8 inference, start with the [50-layer stack](#resident-sp8-stack-exp-347).
Python remains the default. The [V0.7.3 benchmark](#v073-benchmark-on-910b3)
compares the original Python path with both C++ stream configurations.

The initial prototype runs one complete MiniMax-H3 transformer block. It reuses
the installed NPU dynamic quantization/INT8 GEMM, `npu_rms_norm`, partial RoPE operations,
VC ExpCast full-chain attention and HCCL. It adds no new device kernel and changes
no default pipeline.

The first protocol is EXP-339: frozen v0.7.2 source, 910C/9392, SP8, PHAA2 (4/3
heads per rank), BF16 activations, six INT8 projections, precomputed BF16 AdaLN
tables, no attention mask, no adapter/offload hooks. Numerical/performance status
is maintained in `op/experiments/EXP-339.md`; compilation alone is not device
qualification. Other hardware, backend, precision and parallel layouts are not
implicitly supported.

`block.cpp` owns the entire block computation from input hidden states through
both residuals and the FFN. Its inputs include the six already cached AdaLN
tables for the current timestep; selection of those prepared tables stays at the
request boundary. Only block0 is substituted in the initial experiment; the other
49 blocks, scheduler, encoders and VAE remain the original implementation.

## Preparation and execution

Build once outside request execution using the matching Torch, torch_npu, CANN,
C++ ABI and headers, for example from the repository root:

```bash
python x_base/x_base/operator/h3_block_executor/build.py --output /your/cache/h3-block
```

The exact tested build receipt and flags are retained with EXP-339. Load VC ExpCast before
constructing the executor, and register its custom OPP providers before the first
ACLNN operation, following the installed provider's contract.

```python
from x_base.operator.h3_block_executor import load_executor, prepare_block

native = load_executor("/absolute/path/h3_block_executor_native.so")
executor = prepare_block(block, native)
tables = block.adaln_proj(temb)  # precomputed table lookup, not a new projection
output = executor.run(hidden_states, list(tables), adaln_indices,
                      rotary_emb[0], rotary_emb[1], sequence_padding)
```

Keep preparation outside the timed forward. The model must have completed its
normal setup, including creation of the original processor communication stream.
Changing weights, LoRA, device placement, parallel groups or processor settings
requires a newly prepared executor. Unsupported inputs fail explicitly; an error
after communication begins must terminate the whole distributed request.

## Streams and ownership

The executor uses the caller's current NPU stream and the prepared processor
communication stream. It preserves the original next-gather-before-current-return
ordering and final communication-stream host join. Cross-stream temporaries remain
owned until that join; newly allocated local outputs rely on their allocation
stream. Borrowed runtime inputs are recorded on their actual consuming stream.

The returned output is asynchronous on the caller's stream. A consumer on another
stream must establish its wait and record the output's consuming stream. The
executor owns its prepared weights and group; callers must finish outstanding
device work before changing or destroying execution state. There is no shared
workspace pool, graph capture, Rust bridge, or Python callback in the native
forward. Removing the final host join is a separate future candidate.

## Validation scope

The experiment compares full BF16 block0 outputs at all 20 real case01 timesteps,
then checks non-default-stream use, immediate input release and an ordered output
consumer. Paired block API timings use the same three real step inputs and cached
tables, with matching request fusion context on the Python control. Whole-request
and DiT timings with only block0 replaced check regression; they cannot predict
the speed of a future 50-block executor. Final media decodability and numerical
equality have separate meanings from semantic quality.

EXP-339 results (910C/SP8/PHAA2/case01): all 160 complete BF16 block0
comparisons and 24 stream/consumer checks passed. Prepared block API medians
changed by -4.03%, -1.10%, and +0.30% in latency for real steps 1/10/20;
negative pairs are retained. Replacing only block0 changed the full DiT median
from 33.336s to 33.363s, so this version has no demonstrated whole-DiT speedup.
All ten generated media files had identical hashes. It remains an opt-in
prototype. The original test coordinator's teardown false alarm and independent
CPU terminal audit are retained separately in the experiment report.


## Platform-preserving follow-up (EXP-341)

The v0.7.2 `cbdea3c` follow-up preserves the B1 PHAA2 fused path and B3
PHAA7 pipeline, INT8 PV policy, and original cross-layer fusion boundary.
Both platforms completed T2VA and five-image Ref2VA: exact block/DiT/stream
checks and complete media decoding passed after full warmup. Four paired
whole-model samples have small, mixed latency changes; this does not establish
a stable speedup. That experiment substituted only block0. The 910C follow-up
was paused by the user.

EXP-341 measured individual blocks. Its platform-specific adapters and libraries
are external to this repository.

## Resident SP8 stack (EXP-347)

The original SP8 trials used v0.7.2-temp at commit cbdea3c. The B3 rerun
used V0.7.3 at commit 6c8d1d1. Build the stack separately on each host,
with the same torch, torch_npu, CANN and device libraries used for inference.
The original block and stack builds share an extension name. Use one build per
process and separate output directories.

```sh
python -m x_base.operator.h3_block_executor.build --stack --output /work/h3-stack
```

Run on all eight ranks after a complete Python prime, with the 50 resident
blocks frozen, the 300 bias-free INT8 weights in format 29, BF16 AdaLN cache
installed, VC loaded, `--h3-opts all`, and an unchanged process group.
Use the configuration from the matched experiment for the device. Supply
the B3 EXP335 operator libraries before binding any nonzero GEMM mask.
The FFN up dispatcher also resolves the earlier out/down operator schema.
Use the five matching libraries from the same verified B3 run.

```python
from pathlib import Path
import torch

def load_b3_gemm(directory):
    for name in ("libh3_mem_noself_fine.so", "libh3_mem_noself_outdown.so",
                 "libh3_mem_noself_geometry.so", "libh3_mem_noself_dispatch.so",
                 "previous_outdown-libh3_geometry_outdown.so"):
        torch.ops.load_library(str(Path(directory, name).resolve(strict=True)))
```

```python
from x_base.operator.h3_block_executor import load_executor
from x_base.operator.h3_block_executor.stack import H3StackPlan

native = load_executor("/work/h3-stack/h3_block_executor_native.so")
plan = H3StackPlan(manager.pipe.transformer, native)
with plan.request():
    result = manager.infer(args)
```

Use one context for each 20-step request on the preparing stream. Execute
outside the context to use the original Python path. Prime a new process and
prepare again for a different checkpoint, device, SP group or B3 sequence
geometry. Keep the model immutable throughout. Training, offload, adapters,
block hooks, concurrent requests and graph capture are outside this scope.
No request caches a previous denoising output.

The B1 path starts V exchange before Q/K and retires communication per layer.
The B3 path retains residual fusion across layers. It uses the original
first three steps and optionally changes the P7 head partition from step four.
The four GEMM mask bits select QKV, output, FFN up and FFN down in that order.
Check each new partition and GEMM selection for exact outputs on all ranks.
For example, the 3/3/1 partition failed the byte comparison for five-image
Ref2VA in EXP-347. Use the tested settings below for that input.

### Optional V/Q packing stream on 910B3

Build the stack extension and install its matching Python wrapper together.
Pass `vq_overlap` to `H3StackPlan` at preparation time on **every rank**.
Keep the model, head partition, GEMM selection and SP group fixed while
comparing modes. The default is `"off"`.

| Mode | Work on the extra NPU stream | Work on the caller stream |
| --- | --- | --- |
| `"off"` | None | Submit all packing and collective calls |
| `"pack"` | Pack V and Q and enqueue their exchanges | Project V/Q/K, launch K transfers, unpack V/Q and run attention |
| `"unpack"` | Also unpack received V/Q into the attention layout | Project V/Q/K, launch K transfers and run attention |

One stream is shared by the early and late layer groups in a plan. Each
projection publishes its output with an event. The side stream waits on V
before packing V and on Q before applying the Q norm, RoPE and quantization.
The caller waits for the side stream after submitting the three K chunks.
The process group, collective order (V, Q, K0–2, O0–2), precision and
communication sizes stay unchanged. The HCCL backend manages its own
transport streams. This option changes where dependent work is submitted.

Use one input geometry per process. Prime the pipeline before binding a
plan. Warm each mode separately and compare the full 20-step trajectory
against Python before measuring. A passing trial at one step does not
establish safety for a different model, sequence length or head split.
Measure peak reserved memory and allocator retries alongside latency.
The extra stream is unsupported on the B1 path.

### V0.7.3 benchmark on 910B3

The same eight devices ran Python and both C++ configurations with PHAA7,
text TP8, BF16 activations, 300 INT8 NZ29 projections and VC attention.
Both C++ paths used `gemm_mask=15` and 2/3/2 heads for steps 1–3.
The table reports median DiT seconds across four interleaved rounds after
warmup. Each request uses the slowest rank's elapsed time over all 20 steps.

| 5 s preset | Heads from step 4 | Python | C++ `off` | C++ `unpack` | Best reduction vs Python |
| --- | --- | ---: | ---: | ---: | ---: |
| T2VA `case_01` | 3/3/1 | 27.068 | 26.845 | 26.774 | 1.087% |
| Ref2VA `matrix-40`, five images | 2/3/2 | 81.822 | 80.904 | 80.923 | 1.122% |

The extra stream reduced T2VA time by 0.264% relative to `off` in four of
four rounds. For five images, it increased median time by 0.024% and won
one round. Leave `vq_overlap="off"` for that case.

Both inputs used 1344 × 768, 124 frames at 24 fps and seed 42. The benchmark
primed with seed 43, warmed Python, checked each C++ path for all 20 steps,
released diagnostic caches and warmed all paths again. Across both cases,
640 full-stack comparisons, 1,280 DiT output comparisons and 48 cross-stream
checks matched Python byte for byte. No allocator retries occurred during
timed rounds. Measurements stop before decoding and saving.
