#!/usr/bin/env bash
# From the repository root, after activating the standalone NPU environment.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
recipe=${1:-peak}
sample=${2:-image5}
repeats=${3:-1}
case "$recipe:$sample" in
  peak:image5|peak:image10|matched:image5|matched:image10|matched:video5|matched:all) ;;
  *) echo "usage: bash tools/h3_sp8/xgen.sh [peak image5|peak image10|matched {image5,image10,video5,all}] [repeats]" >&2
     echo "  N: H3_NPUS=8 (default) or 4 / 2 / 1; H3_DEVICES overrides 0..N-1" >&2
     exit 2 ;;
esac
[[ $repeats =~ ^[1-9][0-9]*$ && $# -le 3 ]] || exit 2
# Rank count. 56 heads must split evenly across the SP group and the text encoder
# is TP'd the same way, so only these sizes are supported. N stays explicit: it is
# never inferred from the allocation, so an 8-card entry cannot silently drop to a
# smaller group when fewer cards are visible.
npus=${H3_NPUS:-${N_NPUS:-8}}
case "$npus" in
    1|2|4|8) ;;
    *) echo "H3_NPUS must be 1, 2, 4 or 8, got '$npus' (56 heads / text-encoder TP)" >&2; exit 2 ;;
esac
devices=${H3_DEVICES:-$(seq -s, 0 $((npus - 1)))}
IFS=, read -r -a _devices <<<"$devices"
[[ ${#_devices[@]} == "$npus" ]] \
    || { echo "H3_DEVICES needs $npus ids, got '$devices'" >&2; exit 2; }
export H3_NOISE_MODE="${H3_NOISE_MODE:-omni}" H3_FINAL_ADALN="${H3_FINAL_ADALN:-int8}"
case "$H3_NOISE_MODE:$H3_FINAL_ADALN" in
    omni:int8|omni:bf16|legacy:int8|legacy:bf16) ;;
    *) echo "Expected H3_NOISE_MODE=omni|legacy and H3_FINAL_ADALN=int8|bf16" >&2; exit 2 ;;
esac
: "${H3_MODEL:?Diffusers MiniMax-H3 root}" "${H3_DIT:?stripped Ref2VA weights}"
: "${H3_ADALN:?paired 21-point table}"
: "${H3_INPUTS:?reference inputs}" "${H3_RUN:?new run directory}"
for file in "$H3_MODEL/model_index.json" "$H3_DIT/config.json" "$H3_ADALN" "$H3_INPUTS/prompt.txt" \
    "$H3_INPUTS"/ref0{1..5}.png; do
    [[ -s "$file" ]] || { echo "missing $file" >&2; exit 1; }
done
export PYTHONPATH="$root/x_base:$root/x_diffusers${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" && "$ASCEND_RT_VISIBLE_DEVICES" != "$devices" ]]; then
    echo "SP$npus requires assigned devices $devices (got '$ASCEND_RT_VISIBLE_DEVICES')." >&2
    exit 2
fi
export XGEN_DEVICE=npu ASCEND_RT_VISIBLE_DEVICES="$devices" H3_NPUS="$npus"
export OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export COMBINED_ENABLE=1 TASK_QUEUE_ENABLE=2 MEMORY_FRAGMENTATION=1 ENCRYPTION_WEIGHT=false
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True INF_NAN_MODE_FORCE_DISABLE=1
export HCCL_BUFFSIZE=512 HCCL_CONNECT_TIMEOUT=180 HCCL_EXEC_TIMEOUT=1800 HCCL_DETERMINISTIC=true
source "$root/tools/h3_sp8/vc_env.sh"
export H3_FAST_MEMORY_RELEASE=1 H3_PARALLEL_REF_LOAD=1
export H3_TILES_MP4_OPT=1 H3_MP4_PRESET=ultrafast H3_MP4_CRF=18
export H3_MATMUL_NZ=1 H3_VAE_BATCH_TILES=1
export H3_FUSED_RESIDUAL_NORM=1 H3_FUSED_FINALNORM_OSEND=1
export H3_F2BC_FAST=1 H3_SWIGLU_FAST=1 H3_VAE_ENC_BATCH=1 H3_VAE_VIT_OPT=1
export H3_CACHE_LOCAL_SPAN=1 H3_FAST_TIMESTEPS=1
export H3_VAE_ENCODER_RESIDENT=1 H3_AUDIO_VAE_RESIDENT=1 H3_VAE_DECODER_RESIDENT=1
if [[ "$recipe" == peak ]]; then
    unset DEBUG_TIME
    export H3_TEXT_ENCODER_RESIDENT=1 H3_PREPARE_LATENTS_OVERLAP=1
else
    export H3_TEXT_ENCODER_RESIDENT=0 H3_PREPARE_LATENTS_OVERLAP=0 DEBUG_TIME=1
fi
mkdir -p -- "$(dirname -- "$H3_RUN")"
# An outer orchestrator may pre-create the run directory. Accept it while it is
# empty; refuse to mix into an existing run unless H3_RUN_REUSE=1 (append mode).
if [[ ! -e "$H3_RUN" ]]; then
    mkdir -- "$H3_RUN"
elif [[ -n "$(ls -A -- "$H3_RUN")" && "${H3_RUN_REUSE:-0}" != 1 ]]; then
    echo "H3_RUN already holds a run: $H3_RUN (set H3_RUN_REUSE=1 to append)" >&2
    exit 1
fi
echo "SP$npus devices=$devices recipe=$recipe sample=$sample repeats=$repeats H3_RUN=$H3_RUN"
python -m torch.distributed.run --standalone --nproc_per_node="$npus" --max_restarts=0 \
    "$root/tools/h3_sp8/run_xgen.py" "$recipe" "$sample" "$repeats" 2>&1 | tee -a "$H3_RUN/run.log"
