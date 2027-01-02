#!/usr/bin/env bash
set -euo pipefail
# Standalone 8-card SP8 acceptance verification for MiniMax-H3 v8 (A17_sharedqkv_w8a8_t0_a0).
# Requires ONLY this xGen checkout + H3_MODEL + H3_CASE_DIR (zero external repo dependencies).
BRAID_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XGEN_ROOT="$(cd "$BRAID_DIR/../.." && pwd)"
OUT_DIR="${1:-/tmp/h3_v8_acceptance_$(date +%Y%m%d_%H%M%S)}"
H3_MODEL="${H3_MODEL:?Set H3_MODEL to MiniMax-H3 diffusers model directory}"
H3_CASE_DIR="${H3_CASE_DIR:?Set H3_CASE_DIR to a Ref2VA case directory (prompt.json + ref*.png)}"
SO_DIR="${H3_DENSE_FA_SO_DIR:-$BRAID_DIR/kernels/dense_fa/build}"
NPROC="${H3_NPROC:-8}"

export H3_MODEL H3_CASE_DIR H3_DENSE_FA_SO_DIR="$SO_DIR"
export H3_NPU950_OPS_DIR="${H3_NPU950_OPS_DIR:-$BRAID_DIR/ops}"
export PYTHONPATH="$BRAID_DIR:$XGEN_ROOT/x_base:$XGEN_ROOT/x_diffusers:${PYTHONPATH:-}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/h3_triton_cache}"
export XGEN_DEVICE=npu OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export COMBINED_ENABLE=1 TASK_QUEUE_ENABLE=2 MEMORY_FRAGMENTATION=1 ENCRYPTION_WEIGHT=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=256 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=1800
export H3_FAST_MEMORY_RELEASE=1 H3_PARALLEL_REF_LOAD=1 H3_TILES_MP4_OPT=1 H3_MP4_PRESET=ultrafast H3_MP4_CRF=18
export H3_VAE_ENC_BATCH=1 H3_CACHE_LOCAL_SPAN=1 H3_FAST_TIMESTEPS=1
export H3_VAE_ENCODER_RESIDENT=1 H3_AUDIO_VAE_RESIDENT=1 H3_VAE_DECODER_RESIDENT=1 H3_TEXT_ENCODER_RESIDENT=1

[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ] && source /usr/local/Ascend/ascend-toolkit/set_env.sh || true
if ! ls "$SO_DIR"/h3_fa_m43_ext*.so >/dev/null 2>&1; then
  bash "$BRAID_DIR/kernels/dense_fa/build_dense_fa_950.sh"
fi

mkdir -p "$OUT_DIR/BF16_warm" "$OUT_DIR/v8_A17" "$OUT_DIR/qc" "$TRITON_CACHE_DIR"
BF16_OPTS="{\"mode\":\"bf16_warm\",\"text_encoder_tp\":$NPROC,\"case_dir\":\"$H3_CASE_DIR\"}"
V8_OPTS="{\"mode\":\"v8_iso50\",\"text_encoder_tp\":$NPROC,\"case_dir\":\"$H3_CASE_DIR\",\"adaln_mode\":\"triton_ub_v2\",\"attn_backend\":\"m43_dense_hif8\",\"use_fused_gate_norm2\":true,\"tail_steps\":0,\"bf16_anchors\":[],\"patch_vae\":true,\"scale_alg\":0,\"force_int8_projs\":[\"to_q\",\"to_k\",\"to_v\",\"to_out\",\"wo\",\"out_proj\"]}"

echo "[1/3] Running BF16_warm (strict 50/50)..."
H3_RUN="$OUT_DIR/BF16_warm" python3 -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port=29871 --max_restarts=0 \
  "$BRAID_DIR/run_w10_sp8_v8.py" BF16_warm "$BF16_OPTS" 2>&1 | tee "$OUT_DIR/BF16_warm/run.log"
sleep 8

echo "[2/3] Running v8_A17 (strict 50/50, 100% Dense FA)..."
H3_RUN="$OUT_DIR/v8_A17" python3 -m torch.distributed.run --nnodes=1 --node_rank=0 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port=29872 --max_restarts=0 \
  "$BRAID_DIR/run_w10_sp8_v8.py" v8_A17 "$V8_OPTS" 2>&1 | tee "$OUT_DIR/v8_A17/run.log"

echo "[3/3] Running h3_qc v2.2 Gate 1 + Gate 2 evidence audit..."
cat << JSON > "$OUT_DIR/qc/manifest.json"
[{"id":"v8_A17","base":"$OUT_DIR/BF16_warm/BF16_warm_formal-50step.mp4","cand":"$OUT_DIR/v8_A17/v8_A17_formal-50step.mp4","sparsity":0.0}]
JSON
python3 "$BRAID_DIR/qc/h3_quant_audit.py" --manifest "$OUT_DIR/qc/manifest.json" \
  --evidence-dir "$OUT_DIR/qc" --workers 2 --out-json "$OUT_DIR/qc/qc_result.json" 2>&1 | tee "$OUT_DIR/qc/audit.log"
echo "[STANDALONE_ACCEPTANCE_DONE] Results in $OUT_DIR"
