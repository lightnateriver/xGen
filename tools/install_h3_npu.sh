#!/usr/bin/env bash
# Install the standalone MiniMax-H3 video stack in a new checkout, without network access.
set -euo pipefail
if [[ $# != 1 || $1 == -h || $1 == --help ]]; then
    echo "Usage: bash tools/install_h3_npu.sh <vc-attention-git-directory | vc-attention.tar>"
    echo "Load CANN, select a free build device and use Python 3.12 with the video dependencies."
    [[ $# == 1 ]] && exit 0
    exit 2
fi
fail() { echo "ERROR: $*" >&2; exit 1; }
: "${ASCEND_HOME_PATH:?Source CANN set_env.sh first}"
for tool in python git cmake make g++ opc ffmpeg ffprobe; do
    command -v "$tool" >/dev/null || fail "Missing $tool"
done
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_path=$(realpath -- "$1")
cd "$root"
dest="$root/build/h3-npu"
vc="$dest/vc-attention"
pin=161108e910d86b4db954d5fb18b221ce876e2bed
[[ "$root" != *:* && "$root" != *" "* ]] || fail "Use a checkout path without spaces or colons"
[[ ! -e "$dest" ]] || fail "$dest exists. Use a fresh checkout or source $dest/env.sh after a successful build."
for dir in x_base/x_base/operator/npu_fusion/*/build; do
    [[ ! -e "$dir" ]] || fail "Existing build in $dir. Use a fresh checkout."
done
[[ -z "${VC_ATTENTION_ASCEND_BUNDLE:-}${H3_VC_ATTN_OPT_DIR:-}${H3_VC_ATTN_STOCK_DIR:-}" ]] ||
    fail "Use a new shell without previous VC settings"
IFS=: read -r -a old_opps <<< "${ASCEND_CUSTOM_OPP_PATH:-}"
for path in "${old_opps[@]}"; do
    [[ ! -d "$path/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl" ]] ||
        fail "Previous VC in ASCEND_CUSTOM_OPP_PATH: $path"
done
export PIP_NO_INDEX=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONNOUSERSITE=1
export XGEN_DEVICE=npu CCACHE_DISABLE=1
python -c 'import hashlib, tarfile, sys; sys.exit(0 if hasattr(hashlib, "file_digest") and hasattr(tarfile, "data_filter") else "Use Python 3.12 with archive filtering support")'
mkdir -p "$root/build"
mkdir "$dest"
exec > >(tee "$dest/install.log") 2>&1
if [[ -d "$source_path" ]]; then
    git -C "$source_path" -c core.autocrlf=false -c core.eol=lf archive --format=tar \
        --output="$dest/vc-attention.tar" "$pin" -- . ':(exclude)results' ':(exclude)reports' ':(exclude)experiments'
    source_path="$dest/vc-attention.tar"
fi
[[ "$(git get-tar-commit-id < "$source_path")" == "$pin" ]] || fail "Expected VC source commit $pin"
python - "$source_path" "$vc" <<'PY'
import hashlib, sys, tarfile
from pathlib import Path

with tarfile.open(sys.argv[1], 'r:') as tar:
    # Hash normalized paths and raw Git blobs independent of tar timestamps and Git version.
    files = {}
    for member in tar:
        if member.isdir():
            continue
        if not member.isfile() or member.name in files:
            raise SystemExit(f"Unexpected VC archive entry: {member.name}")
        files[member.name] = hashlib.file_digest(tar.extractfile(member), 'sha256').hexdigest()
    manifest = ''.join(f'{files[k]}  {k}\n' for k in sorted(files)).encode()
    if hashlib.sha256(manifest).hexdigest() != '91adc2a5ab9a5086dbca5fa0b8916c0f516afe8b3f48c0671dcb0a55c5081180':
        raise SystemExit("VC source tree mismatch. See docs/H3-VC-INSTALL.md for the exact git archive command.")
    Path(sys.argv[2]).with_name("vc-source.sha256").write_bytes(manifest)
    tar.extractall(sys.argv[2], filter='data')
    print('VC_SOURCE_OK', len(files))
PY

# Share the framework wheels only. Do not run the source interpreter's editable .pth hooks.
python -m venv "$dest/venv"
packages=$("$dest/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
python -c 'import site; print(*site.getsitepackages(), sep="\n")' > "$packages/zz-framework.pth"
source "$dest/venv/bin/activate"
(
    cd "$dest"
    python - <<'PY'
from importlib import metadata, util
for name in ('vc_attention', 'x_base', 'x_diffusers'):
    if util.find_spec(name) is not None:
        raise SystemExit(f"Conflicting {name} package. Check PYTHONPATH and the framework environment.")
for name in ('torch', 'torch_npu', 'diffusers', 'transformers', 'accelerate', 'setuptools', 'wheel'):
    print(name, metadata.version(name))
PY
)
python -m pip install --use-pep517 --no-deps --no-build-isolation --ignore-installed -e ./x_base -e ./x_diffusers
VC_ATTENTION_BUILD_ASCEND=1 VC_ATTENTION_BUILD_DEVICE=0 VC_ATTENTION_BUILD_JOBS="${BUILD_JOBS:-4}" \
    python -m pip install --no-deps --no-build-isolation -v -e "$vc"

python - "$vc" <<'PY'
import json, sys
from pathlib import Path
from vc_attention import load_ascend_expcast
from vc_attention.ascend.bundle import source_root
import torch

root = Path(sys.argv[1])
def result(name):
    return json.loads((root / 'results' / (name + '.json')).read_bytes())

base = result('ascend_expcast_install')
qk = result('ascend_package_row8_tail_build')
steps = qk['dependencies'] + base['dependencies']
if source_root() != root or len(steps) != 9 or any(x['action'] != 'build' for x in steps):
    raise SystemExit('Expected a clean VC build from the selected source')
if qk['status'] != 'passed' or base['status'] != 'passed' or not base['validation']['both_public_apis_passed']:
    raise SystemExit('VC native smoke test failed')
backend = load_ascend_expcast()
if not (callable(backend) and backend.info.get('expcast')
        and hasattr(torch.ops.vc_laser_gain_head_cache, 'build_gains')
        and hasattr(torch.ops.vc_laser_quant_pv_runtime_cores, 'la')):
    raise SystemExit('Missing ExpCast, gain or bridge')
stock = Path(result('mindie_laser_quant_pv_runtime_cores_build')['vendor_root']).resolve()
if not stock.is_relative_to(root) or not (stock / 'op_api/lib/libcust_opapi.so').is_file():
    raise SystemExit('Unexpected VC vendor path')
(root.parent / 'vendor.txt').write_text(str(stock))
(root.parent / 'soc.txt').write_text(base['runtime']['runtime_soc'])
print('VC_BASE_OK', backend.info['soc'], backend.info['bundle_id'])
PY
soc=$(<"$dest/soc.txt")
stock=$(<"$dest/vendor.txt")
opt="$dest/vclaser_int8pv_override_$soc"
PYTHON=python BUILD_JOBS="${BUILD_JOBS:-6}" bash tools/build_h3_optimizations.sh
libs=(x_base/x_base/operator/npu_fusion/*/build/libh3*.so)
[[ ${#libs[@]} == 8 && -s x_base/x_base/operator/npu_fusion/f5_quanta2a/build/libh3_quanta2a_ops.so ]] ||
    fail "Expected eight xGen fusion libraries including f5"
sha256sum "${libs[@]}" > "$dest/fusion.sha256"
bash tools/build_vclaser_int8pv_override.sh --soc "$soc" --stock-opp "$stock" --out "$opt"
test -s "$opt/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/vc_laser_int8pv_vec.h"
{
    printf 'source %q\n' "$dest/venv/bin/activate"
    printf 'export XGEN_DEVICE=npu PYTHONNOUSERSITE=1\n'
    # CANN can leave an empty PYTHONPATH entry, making the checkout root a namespace package.
    printf 'export PYTHONPATH=%q:%q${PYTHONPATH:+:$PYTHONPATH}\n' "$root/x_base" "$root/x_diffusers"
    printf 'export H3_VC_ATTN_STOCK_DIR=%q\n' "$stock"
    printf 'export H3_VC_ATTN_OPT_DIR=%q\n' "$opt"
    printf 'export H3_VC_ATTN_OPT=1\n'
} > "$dest/env.sh"
echo "H3_NPU_READY $soc | 9 VC components | 8 fusion libraries | VcLaser v6"
printf 'source %q\n' "$dest/env.sh"
