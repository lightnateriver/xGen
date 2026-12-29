"""Discovery and dispatch contract tests for Ascend 950 DT x_vllm_omni profiles."""
import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from x_vllm_omni import plugin


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    for key in ("XGEN_OMNI_ENABLE", "XGEN_OMNI_PROFILE", "XGEN_OMNI_BUNDLE", "XGEN_OMNI_950_BUNDLE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/other-vendor")
    monkeypatch.setattr(plugin, "_registered", False)
    registry = ModuleType("vllm_omni.diffusion.registry")
    registry.register_diffusion_model = Mock()
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    return registry.register_diffusion_model


@pytest.mark.parametrize(
    "profile,expected_pipeline",
    [
        ("950_s0_base", "Ascend950BasePipeline"),
        ("950_bf16", "Ascend950BasePipeline"),
        ("950_step1", "Ascend950Step1Pipeline"),
        ("950_step1_adaln_int8", "Ascend950Step1Pipeline"),
        ("950_step5a3", "Ascend950Step5a3Pipeline"),
        ("950_step5a3_adaln_int8", "Ascend950Step5a3Pipeline"),
    ],
)
def test_950dt_profiles_register_without_910b3_vendor_bundle(profile, expected_pipeline, environment, monkeypatch):
    monkeypatch.setenv("XGEN_OMNI_ENABLE", "1")
    monkeypatch.setenv("XGEN_OMNI_PROFILE", profile)
    plugin.register()
    plugin.register()  # idempotent
    assert [call.args for call in environment.call_args_list] == [
        (arch, "x_vllm_omni.pipeline", expected_pipeline) for arch in plugin.ARCHITECTURES
    ]
    # Must NOT touch ASCEND_CUSTOM_OPP_PATH (910B3 VcLaser vendor OPP is never needed on 950DT)
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/other-vendor"


def _load_dit950_helpers():
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "x_vllm_omni" / "dit_950.py"
    ns = {}
    code = src.read_text(encoding="utf-8")
    start = code.index("def _extract_prefix_len(")
    end = code.index("\n\ndef _rms_norm_adaln_950_bf16(")
    exec(code[start:end], {"Any": object}, ns)
    return ns


def test_950dt_prefix_len_extraction():
    ns = _load_dit950_helpers()
    fn = ns["_extract_prefix_len"]
    assert fn(None, (256, 1024, 300), 10000) == 1580
    layout = SimpleNamespace(video_spans=[SimpleNamespace(start=2048)])
    assert fn(layout, None, 10000) == 2048
    layout_tuple = SimpleNamespace(video_spans=[(1536, 9000)])
    assert fn(layout_tuple, (), 10000) == 1536
    assert fn(None, None, 10000) == 0


def test_950dt_bsa_protected_spans_avoids_multiref_starvation():
    ns = _load_dit950_helpers()
    fn = ns["_extract_bsa_protected_spans"]
    # Small T2VA / single-small-ref prefix (<= 15% of L) stays one contiguous dense span
    assert fn(None, (240, 200), 32000) == ((0, 1464),)
    # Heavy multi-ref + ref-video Ref2VA: text(240), ref_audio(490), ref_vid(42000),
    # 5 ref imgs (12000 each), target_audio(520); total prefix = 103,250 out of L=200,000 (~51.6%).
    segs = (240, 490, 42000, 12000, 12000, 12000, 12000, 12000, 520)
    spans = fn(None, segs, 200000)
    # Text + ref_audio merged into compact head span, target_audio preserved at [102730, 103250),
    # giant visual ref segments NOT forced dense!
    assert spans == ((0, 1264), (102730, 103250))
    # Silent video (enable_audio=False): last segment is a giant 15k visual ref -> NOT marked dense!
    silent_segs = (240, 15000, 15000, 15000)
    assert fn(None, silent_segs, 100000) == ((0, 1264),)


def test_950dt_bsa_budget_preserves_video_topk_under_large_prefix():
    from pathlib import Path
    import importlib.util
    bsa_path = Path(__file__).resolve().parents[2] / "x_base" / "x_base" / "operator" / "npu_950" / "bsa_fast_950.py"
    spec = importlib.util.spec_from_file_location("bsa_fast_950_test", bsa_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    L = 200000
    nbq = (L + 127) // 128
    nbv = (L + 511) // 512
    # 1. With protected_spans (heavy multi-ref Omni Ref2VA): text + target audio dense, >=100 adaptive Top-K blocks!
    dq, dv, k_keep = mod._resolve_bsa_budget(
        L, nbq, nbv, prefix_len=103250, extra_prefix=1024, local_radius=1, sparsity=0.70,
        protected_spans=((0, 1264), (102730, 103250)),
    )
    assert len(dv) <= 6
    assert 0 in dv and (102730 // 512) in dv
    assert (102730 // 128) in dq
    adaptive_slots = k_keep - len(dv) - 3
    assert adaptive_slots >= 100
    assert k_keep == int(round(0.30 * nbv))

    # 2. Even WITHOUT protected_spans (naive giant prefix_len=120000), max_prefix_ratio caps pref_v
    # so adaptive video-to-video Top-K slots are NEVER starved to 0!
    dq2, dv2, k_keep2 = mod._resolve_bsa_budget(
        L, nbq, nbv, prefix_len=120000, extra_prefix=1024, local_radius=1, sparsity=0.70,
        protected_spans=None,
    )
    assert len(dv2) <= int(0.15 * nbv)
    assert (k_keep2 - len(dv2) - 3) >= 50
    assert k_keep2 == int(round(0.30 * nbv))

    # 3. Standalone small prefix (text+audio=800) stays identical to legacy uncapped behavior.
    dq3, dv3, k_keep3 = mod._resolve_bsa_budget(
        150000, (150000 + 127) // 128, (150000 + 511) // 512,
        prefix_len=800, extra_prefix=1024, local_radius=1, sparsity=0.70,
        protected_spans=None,
    )
    assert dq3 == tuple(range((1824 + 127) // 128))
    assert dv3 == tuple(range((1824 + 511) // 512))
    assert k_keep3 == int(round(0.30 * ((150000 + 511) // 512)))


def test_950dt_phaa_chunks_parity_and_pacing(monkeypatch):
    import math
    import torch
    import torch.nn.functional as F
    from collections import Counter
    from contextlib import nullcontext
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "x_vllm_omni" / "dit_950.py").read_text(encoding="utf-8")
    start = src.index("def _sp8_ulysses_qkv(")
    end = src.index("\n\ndef unsupported_reason_950(")

    sync_calls = []

    class FakeEvent:
        def record(self, stream=None):
            pass

        def synchronize(self):
            sync_calls.append(1)

    class FakeStream:
        def wait_event(self, ev):
            pass

        def wait_stream(self, st):
            pass

    fake_npu = SimpleNamespace(
        Stream=lambda device=None: FakeStream(),
        Event=FakeEvent,
        current_stream=lambda: FakeStream(),
        stream=lambda s: nullcontext(),
    )
    monkeypatch.setattr(torch, "npu", fake_npu, raising=False)

    ns = {
        "os": os,
        "math": math,
        "torch": torch,
        "F": F,
        "dist": SimpleNamespace(all_to_all_single=lambda out, inp, group=None: out.copy_(inp)),
        "load_950_ext": lambda *a, **kw: None,
        "_import_950_mod": lambda *a, **kw: None,
        "_get_comm_stream_950": lambda dev: FakeStream(),
        "_COMM_PACING_EVENTS": {},
    }
    exec("from __future__ import annotations\n" + src[start:end], ns)
    fn = ns["_sp8_phaa_attention_950"]

    torch.manual_seed(0)
    t_local, packed_total, max_seqlen = 16, 128, 120
    q = torch.randn(t_local, 56, 128, dtype=torch.bfloat16)
    k = torch.randn(t_local, 56, 128, dtype=torch.bfloat16)
    v = torch.randn(t_local, 56, 128, dtype=torch.bfloat16)

    outs = {}
    for chunks in (1, 2, 7):
        monkeypatch.setenv("XGEN_950_OMNI_PHAA_CHUNKS", str(chunks))
        monkeypatch.setenv("XGEN_950_PHAA_MAX_INFLIGHT", "2")
        hits = Counter()
        outs[chunks] = fn(
            q, k, v, group=None, max_seqlen=max_seqlen, packed_total=packed_total,
            mode="s0_base", step=0, layer_index=0, prefix_len=0, protected_spans=None, hits=hits,
        )
        if chunks > 1:
            assert hits["phaa_950_blocks"] == 1
    assert torch.allclose(outs[1], outs[2], atol=1e-3, rtol=1e-3)
    assert torch.allclose(outs[1], outs[7], atol=1e-3, rtol=1e-3)

    # Third PHAA call triggers host pacing synchronize() once max_in_flight=2 is reached.
    monkeypatch.setenv("XGEN_950_OMNI_PHAA_CHUNKS", "7")
    fn(
        q, k, v, group=None, max_seqlen=max_seqlen, packed_total=packed_total,
        mode="s0_base", step=0, layer_index=1, prefix_len=0, protected_spans=None, hits=Counter(),
    )
    assert len(sync_calls) == 1


def test_950dt_pipeline_never_calls_pack_decoder():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "x_vllm_omni" / "pipeline.py").read_text(encoding="utf-8")
    cls_src = src[src.index("class _Ascend950Pipeline("):]
    assert "pack_decoder(" not in cls_src

