"""Check an offline installation created by install_h3_npu.sh without allocating devices."""
import argparse
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/h3-npu"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fusion_checksums():
    """Check the installed package without importing Torch or initializing a device."""
    from importlib.metadata import version
    import xgen_ops
    from xgen_ops.loader import LIBRARIES

    require(version("xgen-ops") == getattr(xgen_ops, "__version__", None) == "0.7.3",
            "Expected xgen-ops 0.7.3 in the active Python environment")
    root = Path(xgen_ops.__file__).resolve().parent
    record = xgen_ops.loader.build_record()
    libs = record["libraries"]
    require(len(libs) == 8 and set(libs) == {spec.path for spec in LIBRARIES.values()},
            "Expected eight xgen_ops fusion libraries matching native.json")
    rows = []
    for name, expected in sorted(libs.items()):
        with (root / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == expected, f"Rebuilt or corrupt xgen_ops library: {name}")
        rows.append(f"{digest}  {name}\n")
    return "".join(rows)


def check_install():
    require(Path(sys.prefix).resolve() == (BUILD / "venv").resolve(), "source build/h3-npu/env.sh first")
    require(os.getenv("ASCEND_HOME_PATH"), "Load the CANN toolkit environment")
    for name in ("ffmpeg", "ffprobe"):
        require(shutil.which(name), f"Missing {name}")
    vc = BUILD / "vc-attention"
    for name, source in (("vc_attention", vc), ("x_base", ROOT / "x_base"), ("x_diffusers", ROOT / "x_diffusers")):
        spec = find_spec(name)
        require(spec and spec.origin and Path(spec.origin).resolve().is_relative_to(source),
                f"{name} import must resolve under {source}. Check PYTHONPATH and editable installs.")
    report = json.loads((vc / "results/ascend_expcast_install.json").read_bytes())
    require(report["status"] == "passed" and report["validation"]["both_public_apis_passed"],
            "VC native validation failed")
    soc = (BUILD / "soc.txt").read_text().strip()
    stock = Path((BUILD / "vendor.txt").read_text().strip())
    opt = BUILD / f"vclaser_int8pv_override_{soc}"
    for key, path in (("STOCK", stock), ("OPT", opt)):
        var = f"H3_VC_ATTN_{key}_DIR"
        require(os.environ.get(var) == str(path), f"{var} must point to {path}")
        require((path / "op_api/lib/libcust_opapi.so").is_file(), f"Missing op_api under {path}")
    marker = "op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/vc_laser_int8pv_vec.h"
    require((opt / marker).is_file(), f"Missing v6 marker in {opt}")
    binaries = list((opt / "op_impl/ai_core/tbe/kernel").glob(
        "*/vc_laser_quant_pv_runtime_cores_attention/VcLaserQuantPvRuntimeCoresAttention_*.o"))
    require(any(p.stat().st_size for p in binaries), "Missing v6 kernel binary")
    require((BUILD / "fusion.sha256").read_text() == fusion_checksums(),
            "xgen_ops changed since installation. Check the active Python environment.")
    print(f"INSTALL_OK {soc}: import locations, VC validation record, v6 OPP and eight fusion checksums")


def check_assets():
    from safetensors import safe_open

    model = Path(os.getenv("H3_MODEL", ROOT / "weights/base"))
    dit = Path(os.getenv("H3_DIT", ROOT / "model-cache/base-ref2va"))
    table = Path(os.getenv("H3_ADALN", ROOT / "model-cache/ref2va-21step.safetensors"))
    for path in (model / "model_index.json", dit / "config.json", table):
        require(path.is_file() and path.stat().st_size, f"Missing {path}")
    require(any(dit.glob("*.safetensors")), f"Missing stripped weights under {dit}")
    with safe_open(table, framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        expected = dict(model_variant="Ref2VA", num_steps="21", num_eval_steps="20", num_blocks="50")
        require(all(meta.get(k) == v for k, v in expected.items()), "Expected the 21-point Ref2VA Base table")
        require({"final_w8a8_timesteps", "final_w8a8_rows"}.issubset(file.keys()),
                "This table lacks INT8 final rows. Generate a fresh pair with tools/prepare_h3_cache.sh")
    print("ASSETS_OK Ref2VA 20 steps, 21 points, INT8 final rows. Confirm both assets came from the same model.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", action="store_true", help="also check the freshly prepared Ref2VA assets")
    parser.add_argument("--record-fusion", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.record_fusion:
            require(Path(sys.prefix).resolve() == (BUILD / "venv").resolve(), "Use the installer environment")
            checksums = fusion_checksums()
            with (BUILD / "fusion.sha256").open("x") as out:
                out.write(checksums)
            raise SystemExit(0)
        check_install()
        if args.assets:
            check_assets()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        raise SystemExit(f"Preflight failed: {exc}") from exc
