"""CPU checks of H3 policy dispatch and the actual weight-conversion boundaries."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from x_diffusers.adaptor import config, validation
from x_diffusers.framework.h3_config import H3ExecutionOptions

ROOT = Path(__file__).resolve().parents[2]


def load_file(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses resolve their annotations through the defining module.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


def mechanism(relative, name, **scope):
    path = ROOT / relative
    node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                if getattr(node, "name", None) == name)
    scope.update(torch=torch, nn=nn, H3ExecutionOptions=H3ExecutionOptions)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def projection(dtype=torch.bfloat16):
    return nn.Linear(16, 16, dtype=dtype)


def block():
    result = nn.Module()
    result.attn = nn.Module()
    result.attn.fused_projections = False
    for name in ("to_q", "to_k", "to_v"):
        setattr(result.attn, name, projection())
    result.attn.to_out = nn.Sequential(projection())
    result.ff = nn.Module()
    up = nn.Module()
    up.proj = projection()
    result.ff.net = nn.Sequential(up, nn.Identity(), projection())
    result.adaln_proj = nn.Module()
    result.adaln_proj.hidden_size = 16
    result.adaln_proj.linear = projection()
    return result


def test_cuda_fp8_converts_only_existing_main_and_refiner_ffn_layers():
    fp8 = load_file("h3_fp8_scope", "x_base/x_base/operator/h3_fp8.py")
    owner = load_file("h3_owner_scope", "x_base/x_base/operator/h3_adaln_owner.py")
    model = nn.Module()
    model.transformer_blocks = nn.ModuleList(block() for _ in range(50))
    model.config = SimpleNamespace(num_layers=50)
    model.token_refiner = nn.Module()
    model.token_refiner.refiner_blocks = nn.ModuleList(block() for _ in range(2))
    for name in ("proj_in", "audio_proj_in", "context_embedder", "time_embedder", "norm_out"):
        setattr(model, name, projection())
    model.proj_out = projection(torch.float32)
    model.audio_proj_out = projection(torch.float32)
    untouched = {name: layer.weight.detach().clone() for name, layer in model.named_modules()
                 if isinstance(layer, nn.Linear) and not name.startswith("transformer_blocks.")}
    prepare = mechanism("x_diffusers/x_diffusers/framework/transformer/minimax_h3.py", "prepare_transformer",
                        create_attention_backend=Mock(), install_dit_fusions=Mock(),
                        configure_execution_defaults=Mock(), _install_extended_dit_fusions=Mock(), logger=Mock())
    convert = mechanism("x_diffusers/x_diffusers/framework/transformer/minimax_h3.py", "convert_ffn")
    modules = {"x_base.operator.h3_fp8": fp8, "x_base.operator.h3_adaln_owner": owner}
    with (patch.dict(sys.modules, modules), patch.object(torch.distributed, "get_world_size", return_value=8),
          patch.object(torch.distributed, "get_rank", return_value=0)):
        prepare(SimpleNamespace(transformer=model),
                H3ExecutionOptions(backend="cuda", matmul_quant="fp8"), "cpu")
        assert sum(isinstance(layer, fp8.H3FP8Linear) for layer in model.modules()) == 200
        # The separate converter still limits input-refiner FP8 to FFN only.
        group = object()
        assert convert(model.token_refiner, group) == 4
    assert sum(isinstance(layer, fp8.H3FP8Linear) for layer in model.modules()) == 204
    for name, original in untouched.items():
        layer = model.get_submodule(name)
        if ".ff.net." in name:
            assert isinstance(layer, fp8.H3FP8Linear)
            assert layer.activation_group is group
        else:
            torch.testing.assert_close(layer.weight, original, rtol=0, atol=0)
    for layer in model.transformer_blocks:
        assert layer.attn.to_q is layer.attn.to_k is layer.attn.to_v is None
        assert isinstance(layer.attn.to_qkv, fp8.H3FP8Linear)
        assert isinstance(layer.attn.to_out[0], fp8.H3FP8Linear)
        assert isinstance(layer.adaln_proj, owner.H3OwnedAdaLN)
        if layer.adaln_proj.linear is not None:
            assert layer.adaln_proj.linear.weight.dtype == torch.bfloat16


def test_npu_int8_retains_original_token_refiner_and_sensitive_layer_exclusions():
    with patch("importlib.resources.files", return_value=ROOT / "x_base/x_base/config"):
        loader = load_file("h3_quant_config_scope", "x_base/x_base/config/config_loader.py")
    class MiniMaxH3Transformer3DModel(nn.Module):
        pass
    policy = loader.quant_config_manager.get_config_for_model(MiniMaxH3Transformer3DModel())
    for name in ("token_refiner.refiner_blocks.0.ff.net.0.proj", "token_refiner.refiner_blocks.0.attn.to_q",
                 "transformer_blocks.0.adaln_proj.linear", "norm_out.linear", "context_embedder",
                 "proj_in", "audio_proj_in", "proj_out", "audio_proj_out", "time_embedder.linear"):
        assert not policy.should_quantize(name, projection()), name
    for name in ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_out.0",
                 "transformer_blocks.0.ff.net.0.proj", "transformer_blocks.0.ff.net.2"):
        assert policy.should_quantize(name, projection()), name


@pytest.mark.parametrize("backend,quant,expected_ffn", [("cuda", "none", "bf16"),
    ("cuda", "fp8", "fp8"), ("npu", "int8", "bf16"), ("npu", "none", "bf16")])
def test_model_policy_derives_ffn_precision(backend, quant, expected_ffn):
    assert H3ExecutionOptions(backend=backend, matmul_quant=quant).input_refiner_ffn == expected_ffn


def test_fp8_dispatch_skips_generic_npu_quantization_and_checks_preparation():
    manager = Mock()
    apply = mechanism("x_diffusers/x_diffusers/adaptor/load_pipe.py", "_apply_matmul_quant",
                      device_type=lambda: "cuda", matmul_manager=manager)
    args = SimpleNamespace(model="MiniMax-H3", matmul_quant="fp8", vae_matmul_quant="none",
                           conv3d_w8a8=False, rope_fused=False)
    pipe = SimpleNamespace(transformer=SimpleNamespace(_h3_matmul_quant="fp8"))
    apply(pipe, args)
    manager.enable_online_dynamic_quant.assert_not_called()
    pipe.transformer = object()
    with pytest.raises(ValueError, match="prepared CUDA H3"):
        apply(pipe, args)


def test_int8_dispatch_keeps_generic_quantizer_and_transformer_alias():
    manager = Mock()
    apply = mechanism("x_diffusers/x_diffusers/adaptor/load_pipe.py", "_apply_matmul_quant",
                      device_type=lambda: "npu", matmul_manager=manager, WAN_22_FLAG="Wan2.2")
    original = object()
    pipe = SimpleNamespace(transformer=original, transformer_ref=original)
    args = SimpleNamespace(model="MiniMax-H3", matmul_quant="int8", joint=False,
                           vae_matmul_quant="none", conv3d_w8a8=False, rope_fused=False)
    apply(pipe, args)
    manager.enable_online_dynamic_quant.assert_called_once_with(original, dtype="int8")
    assert pipe.transformer is pipe.transformer_ref is manager.enable_online_dynamic_quant.return_value


@pytest.mark.parametrize("quant", ["fp8", "none", "int8"])
def test_only_fp8_policy_keeps_the_existing_text_tp_fp8_adapter(quant):
    path = ROOT / "x_diffusers/x_diffusers/adaptor/load_pipe.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if getattr(node, "name", None) == "parallelism_ability")
    branch = next(node for node in function.body if isinstance(node, ast.If)
                  and any(isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                          and child.func.id == "prepare_text_tp" for child in ast.walk(node)))
    enable, prepare = Mock(), Mock()
    pipe = SimpleNamespace(text_encoder=SimpleNamespace(_tp_offload_applied=True))
    scope = dict(args=SimpleNamespace(text_encoder_tp=8, matmul_quant=quant), pipe=pipe,
                 is_minimax_h3=True, logger=Mock())
    with patch.dict(sys.modules, {
        "x_base": SimpleNamespace(enable_tp=Mock()),
        "x_diffusers.framework.h3_encoders": SimpleNamespace(enable_text_tp=enable),
        "x_diffusers.framework.transformer.minimax_h3": SimpleNamespace(prepare_text_tp=prepare),
    }):
        exec(compile(ast.Module(body=[branch], type_ignores=[]), str(path), "exec"), scope)
    enable.assert_called_once_with(pipe, 8)
    assert prepare.call_count == (1 if quant == "fp8" else 0)


def test_cuda_fp8_uses_existing_pipeline_validation_without_allocating_devices():
    args = config.parse_args(argv=["--model", "MiniMax-H3", "--task_type", "ref2va", "--sp", "8",
        "--text_encoder_tp", "8", "--matmul_quant", "fp8", "--atten", "sage",
        "--h3_cuda_adaln_mode", "owner"], bootstrap_environment=False)
    with (patch.object(torch.distributed, "is_initialized", return_value=True),
          patch.object(torch.distributed, "get_world_size", return_value=8)):
        validation.validate_pipeline_args(args, "cuda")
    assert args.matmul_quant == "fp8"
    assert args.h3_cuda_vae_sp


@pytest.mark.parametrize("backend,model,quant", [("npu", "MiniMax-H3", "fp8"),
    ("cuda", "Wan2.2-T2V-A14B", "fp8"), ("cuda", "MiniMax-H3", "int8")])
def test_unsupported_device_policies_fail_before_loading(backend, model, quant):
    with pytest.raises(ValueError, match="CUDA"):
        validation.resolve_h3_quantization(SimpleNamespace(model=model, matmul_quant=quant), backend)
