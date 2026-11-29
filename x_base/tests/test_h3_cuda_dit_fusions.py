"""Real CUDA numerical checks; skipped when the supported accelerator is absent."""
import importlib.util
from pathlib import Path
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM103/SM120 required")
ROOT = Path(__file__).resolve().parents[1] / "x_base/operator"


def operator(name):
    if torch.cuda.get_device_capability() not in ((10, 3), (12, 0)):
        pytest.skip("Automatic H3 CUDA DiT defaults target SM103/SM120")
    key = "h3_cuda_test_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, ROOT / (name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


@pytest.mark.parametrize("batch,sequence,width", [(1, 7, 128), (2, 31, 5376), (1, 19, 7168)])
@pytest.mark.parametrize("residual", [False, True])
def test_rms_adaln_and_gated_residual_keep_bf16_intermediates(batch, sequence, width, residual):
    fused = operator("h3_norm_adaln").rms_adaln
    torch.manual_seed(42)
    x = torch.randn(batch, sequence, width, device="cuda", dtype=torch.bfloat16)
    norm = torch.nn.RMSNorm(width, eps=1e-6, device="cuda", dtype=torch.bfloat16)
    # Match chunked, noncontiguous AdaLN rows from a six-way projection.
    shift, scale, gate = torch.randn(3, 6 * width, device="cuda", dtype=torch.bfloat16).chunk(6, -1)[:3]
    indices = torch.arange(sequence, device="cuda") % 3
    branch = torch.randn_like(x) if residual else None
    with torch.no_grad():
        actual_residual, actual = fused(x, norm, shift, scale, indices,
                                       branch=branch, gate=gate if residual else None)
        expected_residual = x if branch is None else x + branch * gate.index_select(0, indices)
        expected = norm(expected_residual) * (1 + scale.index_select(0, indices)) + shift.index_select(0, indices)
    torch.testing.assert_close(actual_residual, expected_residual, rtol=0, atol=0)
    # Reduction order can differ; compare at BF16 precision, not FP32 bit identity.
    torch.testing.assert_close(actual, expected, rtol=0.008, atol=0.03125)
    assert actual.dtype == actual_residual.dtype == torch.bfloat16


def test_norm_metadata_and_forward_hooks_fall_back():
    fused = operator("h3_norm_adaln").rms_adaln
    x = torch.randn(1, 7, 128, device="cuda", dtype=torch.bfloat16)
    norm = torch.nn.RMSNorm(128, eps=1e-6, device="cuda", dtype=torch.bfloat16)
    table = torch.randn(3, 128, device="cuda", dtype=torch.bfloat16)
    indices = torch.arange(7, device="cuda") % 3
    with torch.no_grad():
        assert fused(x, norm, table[:, :-1], table, indices) is None
        assert fused(x, norm, table, table, indices.float()) is None
        assert fused(x, norm, table, table, indices, branch=x) is None
        assert fused(x, norm, table, table, indices, gate=table) is None
        hook = norm.register_forward_hook(lambda *args: None)
        try:
            assert fused(x, norm, table, table, indices) is None
        finally:
            hook.remove()


@pytest.mark.parametrize("width", [32, 5376, 14336])
def test_both_swiglu_layouts_and_existing_amax_path(width):
    fused = operator("h3_swiglu")
    torch.manual_seed(7)
    packed = torch.randn(2, 31, 2 * width, device="cuda", dtype=torch.bfloat16)
    first, second = packed.chunk(2, -1)
    value_first = first * torch.nn.functional.silu(second)
    gate_first = torch.nn.functional.silu(first) * second
    actual = fused.value_first_swiglu(packed)
    old_layout, amax = fused.gate_first_swiglu(packed, with_amax=True)
    torch.testing.assert_close(actual, value_first, rtol=0.008, atol=0.008)
    torch.testing.assert_close(old_layout, gate_first, rtol=0.008, atol=0.008)
    torch.testing.assert_close(amax, old_layout.float().abs().amax(), rtol=0, atol=0)
    assert actual.dtype == old_layout.dtype == torch.bfloat16
