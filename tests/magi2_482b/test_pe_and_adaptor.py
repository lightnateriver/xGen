"""Tests for MAGI-2 482B third-party PE, T2VA/I2VA/R2VA CLI/adaptor, SP8 checks, and HTTP server."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "x_diffusers", REPO_ROOT / "x_base", REPO_ROOT / "server" / "video"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from x_diffusers.adaptor.config import parse_args as xgen_parse_args
from x_diffusers.adaptor.magi2_482b_adaptor import build_magi2_request, is_magi2_482b_model
from x_diffusers.framework.magi2_482b.enhancer import (
    LLMClient,
    PEConfig,
    PromptEnhancer,
    enhance_prompt,
    extract_json_text,
    reset_default_enhancer,
)
from x_diffusers.framework.magi2_482b.magi2_config import Magi2Config
from x_diffusers.framework.magi2_482b.pipeline import (
    Request,
    infer_task_type,
    validate_sp_topology,
)


def _load_infer_cli():
    spec = importlib.util.spec_from_file_location(
        "infer_magi2_482b_mod", REPO_ROOT / "example" / "diffusers" / "infer_magi2_482b.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeLLMClient(LLMClient):
    def __init__(self, responses, fail_on_modes=()):
        self.responses = list(responses)
        self.fail_on_modes = set(fail_on_modes)
        self.calls = []

    def chat_completion(self, messages, **kwargs):
        rf = kwargs.get("response_format")
        mode = rf.get("type") if isinstance(rf, dict) else "none"
        self.calls.append({"messages": messages, "kwargs": kwargs, "mode": mode})
        if mode in self.fail_on_modes:
            raise RuntimeError(f"400 Bad Request: response_format {mode} is unsupported by provider")
        return self.responses.pop(0)


def _sample_t2v_json() -> dict:
    p = REPO_ROOT / "example" / "diffusers" / "assets" / "magi2_482b" / "sample_enhanced_t2v.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _sample_i2v_json() -> dict:
    return {
        "global_caption": {"core_caption": "A girl walks from forest to sea."},
        "reference_bank": [{"reference_identifier": "ref_girl", "label": "Girl"}],
        "shot_timeline": [{"shot_identifier": "shot_1", "time_range_seconds": [0.0, 10.0]}],
        "audio_event_timeline": [{"audio_id": "a1", "description": "waves"}],
        "visible_text": [],
        "generation_requirements": ["keep anime style"],
    }


def test_pe_t2v_strict_and_third_party_fallback(monkeypatch):
    payload = json.dumps(_sample_t2v_json())
    client = _FakeLLMClient([payload])
    enh = PromptEnhancer(client, model="custom-third-party-llm", response_mode="auto")
    md = enh.enhance("A barista serves espresso in the rain.")
    assert "# global_layer" in md and "# dynamic_layer" in md
    assert client.calls[0]["mode"] == "json_schema"
    assert client.calls[0]["kwargs"]["model"] == "custom-third-party-llm"

    # Third-party endpoint that rejects json_schema and wraps JSON in markdown code fences:
    fenced = f"Here is the result:\n```json\n{payload}\n```"
    fb_client = _FakeLLMClient([fenced], fail_on_modes=("json_schema",))
    enh_fb = PromptEnhancer(fb_client, model="deepseek-chat", response_mode="auto")
    with pytest.warns(UserWarning, match="falling back"):
        md2 = enh_fb.enhance("A barista serves espresso.")
    assert md2 == md
    assert [c["mode"] for c in fb_client.calls] == ["json_schema", "json_object"]


def test_pe_i2v_image_url_and_no_key_skip(monkeypatch, tmp_path):
    img_path = tmp_path / "first.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img_path)

    client = _FakeLLMClient([json.dumps(_sample_i2v_json())])
    md = enhance_prompt("Camera pans up.", str(img_path), pe_config=PEConfig(model="qwen-vl-max"), client=client)
    assert "# global_caption" in md and "# shot_timeline" in md
    user_parts = client.calls[0]["messages"][0]["content"]
    assert len(user_parts) == 2 and user_parts[1]["type"] == "image_url"
    assert user_parts[1]["image_url"]["url"].startswith("data:image/png;base64,")

    # No API key -> skips cleanly with warning
    reset_default_enhancer()
    monkeypatch.delenv("MAGI2_PE_API_KEY", raising=False)
    with pytest.warns(UserWarning, match="MAGI2_PE_API_KEY"):
        out = enhance_prompt("raw prompt", None)
    assert out == "raw prompt"


def test_extract_json_text():
    assert json.loads(extract_json_text('```json\n{"a": 1}\n```')) == {"a": 1}
    assert json.loads(extract_json_text('prefix {"a": [1, 2]} suffix')) == {"a": [1, 2]}


def test_sp8_topology_validation():
    cfg = Magi2Config()
    validate_sp_topology(8, cfg, world_size=8)
    validate_sp_topology(4, cfg, world_size=4)
    with pytest.raises(ValueError, match="requires world_size=8"):
        validate_sp_topology(8, cfg, world_size=4)
    with pytest.raises(ValueError, match="Unsupported MAGI-2 SP=16"):
        validate_sp_topology(16, cfg, world_size=16)


def test_cli_t2va_i2va_r2va_and_official_samples(tmp_path):
    cli = _load_infer_cli()
    assets = REPO_ROOT / "example" / "diffusers" / "assets" / "magi2_482b"

    # Official T2VA JSON sample (10s)
    args_t2va = cli.parser().parse_args([
        "--task-type", "t2va", "--sp", "8", "--seconds", "10",
        "--prompt-file", str(assets / "sample_enhanced_t2v.json"),
        "--output", str(tmp_path),
    ])
    jobs = list(cli.requests(args_t2va))
    assert len(jobs) == 1
    req, dest = jobs[0]
    assert infer_task_type(req) == "t2va" and req.seconds == 10.0
    assert "# global_layer" in req.prompt

    # Official I2VA sample_000 (10s)
    args_i2va = cli.parser().parse_args([
        "--task-type", "i2va", "--sp", "8", "--seconds", "10",
        "--prompt-file", str(assets / "sample_000.txt"),
        "--image", str(assets / "sample_000.jpeg"),
        "--output", str(tmp_path),
    ])
    req_i2va, _ = list(cli.requests(args_i2va))[0]
    assert infer_task_type(req_i2va) == "i2va" and req_i2va.image == str(assets / "sample_000.jpeg")

    # R2VA convenience flags (10s)
    args_r2va = cli.parser().parse_args([
        "--task-type", "r2va", "--sp", "8", "--seconds", "10",
        "--prompt", "ref_1 walks across the coast.",
        "--reference-images", str(assets / "sample_000.jpeg"),
        "--output", str(tmp_path),
    ])
    req_r2va, _ = list(cli.requests(args_r2va))[0]
    assert infer_task_type(req_r2va) == "r2va"
    assert req_r2va.reference_groups == [{"image_path": str(assets / "sample_000.jpeg")}]

    # Mismatched task_type fails explicitly
    bad = cli.parser().parse_args([
        "--task-type", "i2va", "--prompt", "no image supplied", "--output", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="resolved to task_type='t2va'"):
        list(cli.requests(bad))


def test_unified_xgen_adaptor_args(tmp_path):
    assets = REPO_ROOT / "example" / "diffusers" / "assets" / "magi2_482b"
    assert is_magi2_482b_model("MAGI-2") and is_magi2_482b_model("MAGI-2-482B")
    assert not is_magi2_482b_model("MiniMax-H3")

    args = xgen_parse_args(
        bootstrap_environment=False,
        argv=[
            "--model", "MAGI-2",
            "--task_type", "r2va",
            "--sp", "8",
            "--magi2_resolution", "540p",
            "--magi2_fps", "25",
            "--magi2_seconds", "10",
            "--magi2_block_prefetch",
            "--magi2_enhance_prompt",
            "--magi2_pe_base_url", "https://api.example.com/v1",
            "--magi2_pe_model", "gpt-4.1",
            "--magi2_pe_response_mode", "json_object",
            "--prompt", "ref_1 stands by the window.",
            "--reference_paths", str(assets / "sample_000.jpeg"),
        ],
    )
    req = build_magi2_request(args)
    assert infer_task_type(req) == "r2va"
    assert req.resolution == "540p" and req.seconds == 10.0 and req.fps == 25.0
    assert req.pe_config is not None and req.pe_config.base_url == "https://api.example.com/v1"
    assert req.pe_config.model == "gpt-4.1" and req.pe_config.response_mode == "json_object"


def test_grouped_experts_inverse_permutation_equivalence():
    torch.manual_seed(0)
    flat = torch.randint(0, 256, (1024,), dtype=torch.long)
    order_int = torch.argsort(flat)
    order_fp32 = torch.argsort(flat.float())
    # Sorted expert buckets must match identically
    assert torch.equal(flat[order_int], flat[order_fp32])
    # O(N) inverse scatter must equal torch.argsort(order)
    inv_fast = torch.empty_like(order_fp32)
    inv_fast[order_fp32] = torch.arange(order_fp32.numel(), dtype=order_fp32.dtype)
    assert torch.equal(inv_fast, torch.argsort(order_fp32))


def test_magi2_http_server_routes(tmp_path):
    pytest.importorskip("flask")
    import magi2_482b_server as srv

    recorded = []

    class _FakeRunner:
        def health(self):
            return {"status": "ok", "model": "MAGI-2-482B", "dit_attn_sp": 8}

        def execute_rank0(self, req, out_path):
            recorded.append((req, out_path))
            Path(out_path).write_bytes(b"fake-mp4")
            return {"output_path": out_path, "elapsed_s": 0.12}

    app = srv.create_app(_FakeRunner(), output_dir=tmp_path)
    client = app.test_client()

    r = client.get("/health")
    assert r.status_code == 200 and r.get_json()["dit_attn_sp"] == 8

    # T2VA with prompt_json + custom third-party PE config
    r = client.post("/v1/generate", json={
        "task_type": "t2va",
        "prompt_json": _sample_t2v_json(),
        "resolution": "540p",
        "seconds": 10,
        "pe_base_url": "https://api.example.com/v1",
        "pe_model": "qwen-max",
    })
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok" and body["task_type"] == "t2va" and body["seconds"] == 10.0

    # I2VA with base64 image data URI
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (255, 0, 0)).save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    r = client.post("/v1/generate", json={"task_type": "i2va", "prompt": "zoom in", "image": b64, "seconds": 10})
    assert r.status_code == 200 and r.get_json()["task_type"] == "i2va"

    # R2VA with base64 reference image
    r = client.post("/v1/generate", json={
        "task_type": "r2va",
        "prompt": "ref_1 waves at camera",
        "reference_groups": [{"image_path": b64}],
        "seconds": 10,
    })
    assert r.status_code == 200 and r.get_json()["task_type"] == "r2va"

    # Invalid task_type mismatch -> 400
    r = client.post("/v1/generate", json={"task_type": "r2va", "prompt": "missing refs"})
    assert r.status_code == 400
