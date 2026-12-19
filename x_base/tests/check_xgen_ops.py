"""Exercise xGen adapters against the installed xgen_ops, with a single visible NPU.

Optional reference: a worker JSON from xgen_ops/tests/compare_builds.py.
The adapter and the raw baseline must run in separate processes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


def check():
    import torch
    import torch_npu  # noqa: F401
    import xgen_ops

    # As in the Meta suite, avoid importing the model stack and third-party attention providers.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "x_base/operator"))
    try:
        from npu_fusion import quanta2a_ops as fast
        from npu_fusion.runtime import Diagnostics, Kernels
    finally:
        sys.path.pop(0)
    torch.npu.set_device(0)
    if xgen_ops.loaded_libraries():
        raise RuntimeError("Run in a fresh process to exercise lazy registration")
    torch.manual_seed(1234)
    bf = torch.bfloat16

    def sample(*shape, dtype=bf):
        return torch.randn(shape, dtype=torch.float32).to(dtype).npu()

    def digest(t):
        data = t.cpu().contiguous()
        if data.is_floating_point() and not data.isfinite().all():
            raise ValueError("Found non-finite output")
        return [str(data.dtype), list(data.shape), hashlib.sha256(data.view(torch.uint8).numpy()).hexdigest()]

    x, y = sample(1, 97, 5376), sample(1, 97, 5376)
    runtime = Kernels(Diagnostics())
    gate = runtime.get("gate_residual", x)
    norm = runtime.get("norm_quant", x)
    rope = runtime.get("rope", x)
    swiglu = runtime.get("swiglu", x)
    phaa = runtime.get("phaa_layout", x)
    merge_quant = runtime.get("merge_quant", x)
    preprocess = runtime.get("laser_preprocess", x)
    if runtime.diagnostics.fallbacks:
        raise RuntimeError(runtime.diagnostics.fallbacks)
    table = sample(3, 5376)
    idx = (torch.arange(97) % 3).npu()
    u = sample(1, 97, 28672)
    w = sample(5376, dtype=torch.float32)
    q, k, v = [sample(1, 1024, 8, 128) for _ in range(3)]
    cos, sin = [sample(1024, 96, dtype=torch.float32) for _ in range(2)]
    weight = sample(128)
    pre = sample(1, 2, 257, 128)
    layout = sample(7, 4, 97, 1, 256)
    out = torch.empty(1, 97, 7168, dtype=bf, device="npu")
    half = sample(1, 129, 8, 64, dtype=torch.float16)
    freq = sample(129, 48, dtype=torch.float32)
    back = sample(8, 7, 97, 128)
    ab = [z.contiguous() for z in back.split([3, 4], dim=1)]
    abc = [z.contiguous() for z in back.split([2, 3, 2], dim=1)]
    qi, ki, vh, scales = fast.qk_rope_quant(q, k, v, weight, weight, cos, sin, 897)
    qa, ka, va, sa = [t.unsqueeze(1) for t in (qi, ki, vh, scales)]
    qs, ks = (sa[:, :, i].contiguous() for i in range(2))
    packed, _ = fast.qk_single_v2_head_slice(q, weight, cos, sin, 8, 0, 1, 897)
    splits = [1024] * 8
    src = sample(1, 17, 56, 128)
    sends = [torch.empty(7, 4, 17, 1, 2, 128, dtype=bf, device="npu") for _ in range(3)]
    attention = sample(1, 2, 67, 128)
    send = torch.empty(4, 17, 1, 256, dtype=bf, device="npu")
    stats = torch.ones(1, 1, 8192, device="npu", dtype=torch.float32)
    raw = sample(1, 1, 8192, 128, dtype=torch.float32)

    def merge():
        phaa.merge_back(layout, out)
        return out

    def pack():
        phaa.pack_qkv(src, src, src, *sends)
        return tuple(sends)

    def pack_back():
        phaa.pack_back(attention, send, S=17, L=67)
        return send

    def unpack_v5():
        a, carrier, b = fast.post_a2a_unpack_vq_int8v5_uneven(packed, va, 1, splits, 8192, 8)
        # The FP16 carrier stores INT8 payload and eight scale/mean/bias sections.
        # Bytes beyond these fields are unused and have no defined contents.
        return a, carrier.view(torch.uint8).flatten()[:8192 * 128 + 8 * 1536], b

    cases = {
        "swiglu": lambda: swiglu.swiglu_quantize_reuse(u),
        "gate": lambda: gate.gate_residual(x, y, table, idx),
        "norm": lambda: norm.norm_affine_quant(x, w, table, table, idx, cached=True),
        "res_norm": lambda: norm.residual_norm_affine_quant(x, y, table, w, table, table, idx),
        "rope": lambda: rope.partial_rope_pair(q, k, cos, sin),
        "merge": merge,
        "pack": pack,
        "back": pack_back,
        "merge_quant": lambda: merge_quant.merge_quant(layout),
        "pre": lambda: preprocess.preprocess(pre, pre, pre),
        "qk": lambda: fast.qk_rope_quant(q, k, v, weight, weight, cos, sin, 897),
        "unpack": lambda: fast.post_a2a_unpack(qa, ka, va, sa),
        "v_pack": lambda: fast.v_pack_bhsd(v, 897),
        "qk_single": lambda: fast.qk_single_rope_quant(q, weight, cos, sin, 897),
        "qk_v2": lambda: fast.qk_single_v2(q, weight, cos, sin, 897),
        "slice": lambda: fast.qk_single_v2_head_slice(q, weight, cos, sin, 8, 0, 1, 897, eps=1e-5, pack_scale=0),
        "unpack_vq": lambda: fast.post_a2a_unpack_vq(qa, va, qs),
        "unpack_k": lambda: fast.post_a2a_unpack_k(ka, ks),
        "pack_vq": lambda: fast.post_a2a_unpack_vq_pack(packed, va, 1024),
        "pack_k": lambda: fast.post_a2a_unpack_k_pack(packed, 1024),
        "pack_vq_split": lambda: fast.post_a2a_unpack_vq_pack_uneven(packed, va, 1, splits),
        "pack_k_split": lambda: fast.post_a2a_unpack_k_pack_uneven(packed, 1, splits),
        "group_k": lambda: fast.post_a2a_unpack_k_pack_kgroup_uneven(packed, 1, splits, 8),
        "int8v5": unpack_v5,
        "fast_norm": lambda: fast.f2bc_fast_norm(x, w, table, table, idx),
        "fast_res": lambda: fast.f2bc_fast_res(x, y, table, w, table, table, idx),
        "fast_swiglu": lambda: fast.swiglu_fast(u),
        "gate_first": lambda: fast.swiglu_gate_first(u),
        "vae": lambda: fast.vae_qknorm_rope_bnsd(half, half, half, freq, freq),
        "sp8": lambda: fast.sp8_merge_quant(back),
        "split": lambda: fast.sp8_merge_quant_split(*ab),
        "split3": lambda: fast.sp8_merge_quant_split3(*abc),
        "send": lambda: fast.finalnorm_o_send(raw, stats, 8, 1024),
        "send_uneven": lambda: fast.finalnorm_o_send_uneven(raw, stats, [896, 1152] * 4),
    }

    def hashes(fn):
        value = fn()
        return [digest(t) for t in (value if isinstance(value, tuple) else (value,))]

    with torch.inference_mode(), patch.dict(os.environ, H3_SWIGLU_FAST="0", H3_F2BC_FAST="0"):
        outputs = {key: hashes(fn) for key, fn in cases.items()}
        with patch.dict(os.environ, H3_SWIGLU_FAST="1", H3_SWIGLU_FAST_TILE="4800",
                        H3_F2BC_FAST="1", H3_F2BC_FAST_EXACT_RES="0"):
            for regular, direct in (("swiglu", "fast_swiglu"), ("norm", "fast_norm"), ("res_norm", "fast_res")):
                if hashes(cases[regular]) != outputs[direct]:
                    raise AssertionError(f"Incorrect fast path for {regular}")

    libraries = xgen_ops.loaded_libraries()
    root = Path(xgen_ops.__file__).resolve().parent
    expected = json.loads((root / "build/native.json").read_text())["libraries"]
    actual = {str(Path(path).resolve().relative_to(root)): hashlib.sha256(Path(path).read_bytes()).hexdigest()
              for path in libraries.values()}
    registered = {str(Path(p).resolve()) for p in torch.ops.loaded_libraries if Path(p).name.startswith("libh3_")}
    if len(libraries) != 8 or actual != expected or registered != set(libraries.values()):
        raise AssertionError("Expected only the eight registered libraries from xgen_ops")
    return {"soc": torch.npu.get_device_name(0), "libraries": actual, "outputs": outputs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    outputs = result["outputs"]
    if args.reference:
        reference = json.loads(args.reference.read_bytes())["outputs"]
        errors = sorted(k for k in outputs.keys() | reference.keys() if outputs.get(k) != reference.get(k))
        if errors:
            raise AssertionError(f"Adapter output mismatch: {errors}")
    print(result["soc"], "8 libraries", len(outputs), "APIs", sum(map(len, outputs.values())),
          "outputs, 3 fast paths", "reference exact" if args.reference else "smoke passed")
