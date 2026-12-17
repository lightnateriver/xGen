"""Component-owned defaults and the remaining explicit operator/resource contracts."""
import ast
import argparse
from dataclasses import replace
import io
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from x_diffusers.adaptor import config, validation
from x_diffusers.framework.h3_config import H3ExecutionOptions, H3ParallelSettings

ROOT = Path(__file__).resolve().parents[2]


def mechanism(relative, name, **scope):
    path = ROOT / "x_diffusers/x_diffusers/framework" / relative
    node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                if getattr(node, "name", None) == name)
    scope["H3ExecutionOptions"] = H3ExecutionOptions
    scope.setdefault("logger", Mock())
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[name]


def hardware_profile_args(filename, request=None):
    """Exercise real HTTP config serialization/building without importing server backends."""
    from typing import Any, Dict, List, Optional
    import sys

    path = ROOT / "server/video/video_server.py"
    service_class = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                         if isinstance(node, ast.ClassDef) and node.name == "VideoGenerationService")
    methods = [node for node in service_class.body
               if getattr(node, "name", None) in
               ("_config_to_arg_list", "_build_args", "_update_basic_config", "_update_path_config")]
    scope = dict(Any=Any, Dict=Dict, List=List, Optional=Optional, sys=sys,
                 parse_args=config.parse_args, MMH3_RESOLUTION_MAP={"768p": {"16:9": (1344, 768)}})
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(path), "exec"), scope)
    profile = json.loads((ROOT / "example/diffusers/configs" / filename).read_text(encoding="utf-8"))
    service = SimpleNamespace(default_config=profile, maas=False)
    for name in ("_config_to_arg_list", "_update_basic_config", "_update_path_config"):
        setattr(service, name, MethodType(scope[name], service))
    return scope["_build_args"](service, {"prompt": "hardware profile check"} | (request or {}), save_path="unused.mp4")


class ComponentDefaultTests(unittest.TestCase):
    def test_cuda_dit_defaults_are_automatic_idempotent_and_independent_of_attention(self):
        class SwiGLU:
            def forward(self, value):
                return value
        capability = Mock(return_value=(12, 0))
        fused_block, fused_activation = (lambda *a: None), (lambda *a: None)
        call = mechanism("transformer/minimax_h3.py", "_install_extended_dit_fusions",
                         torch=SimpleNamespace(device=lambda value: SimpleNamespace(type=value.split(":")[0]),
                                               cuda=SimpleNamespace(get_device_capability=capability)),
                         SwiGLU=SwiGLU, MethodType=MethodType, _extended_dit_block=fused_block,
                         _value_first_swiglu=fused_activation)
        for attention in ("none", "cudnn", "sage"):
            activation = SwiGLU()
            block = SimpleNamespace(forward=Mock(), ff=SimpleNamespace(net=[activation]))
            previous_block, previous_activation = block.forward, activation.forward
            model = SimpleNamespace(transformer_blocks=[block])
            options = H3ExecutionOptions(backend="cuda", matmul_quant="fp8", atten=attention, sp=8, world_size=8)
            self.assertTrue(call(model, options, "cuda:0"))
            self.assertIs(block._h3_previous_affine, previous_block)
            self.assertEqual(activation._h3_eager_swiglu_forward, previous_activation)
            self.assertIs(block.forward.__func__, fused_block)
            self.assertIs(activation.forward.__func__, fused_activation)
            installed = block.forward
            self.assertTrue(call(model, options, "cuda:0"))
            self.assertIs(block.forward, installed)
            self.assertTrue(model._h3_rope_table_enabled)
        self.assertEqual(capability.call_count, 3)

    def test_cuda_dit_defaults_keep_npu_and_unsupported_layouts_on_existing_paths(self):
        capability = Mock(return_value=(9, 0))
        call = mechanism("transformer/minimax_h3.py", "_install_extended_dit_fusions",
                         torch=SimpleNamespace(device=lambda value: SimpleNamespace(type=value.split(":")[0]),
                                               cuda=SimpleNamespace(get_device_capability=capability)))
        base = H3ExecutionOptions(backend="cuda", matmul_quant="fp8", sp=8, world_size=8)
        for changes in ({"backend": "npu", "matmul_quant": "int8"}, {"matmul_quant": "none"},
                        {"dtype": "fp16"}, {"h3_refiner": True}, {"fsdp": "transformer"},
                        {"inf_vram_blocks_num": 1}, {"sp": 1, "world_size": 1},
                        {"sp": 4, "world_size": 4}, {"h3_parallel_mode": "tp_cp"},
                        {"h3_parallel_mode": "tp_cp_shared"}, {"h3_parallel_mode": "tp_sp"}):
            model = SimpleNamespace()
            self.assertFalse(call(model, replace(base, **changes), "cuda:0"))
            self.assertFalse(hasattr(model, "_h3_rope_table_enabled"))
        capability.assert_not_called()
        self.assertFalse(call(SimpleNamespace(), base, "cpu"))
        capability.assert_not_called()
        self.assertFalse(call(SimpleNamespace(), base, "cuda:0"))
        capability.assert_called_once_with("cuda:0")

    def test_http_requests_cannot_override_startup_quantization(self):
        for filename, requested, expected in (("h3_cuda5090_ref2va.example.json", "none", "fp8"),
                                               ("h3_npu_b3_ref2va.example.json", "fp8", "int8")):
            args = hardware_profile_args(filename, {"matmul_quant": requested})
            self.assertEqual(args.matmul_quant, expected)

    def test_http_cli_quantization_override_preserves_explicit_none(self):
        path = ROOT / "server/video/video_server.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if getattr(node, "name", None) == "_apply_mmh3_config")
        scope = dict(VideoGenerationService=SimpleNamespace, logger=Mock())
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        service = SimpleNamespace(default_config={"matmul_quant": "fp8"})
        scope["_apply_mmh3_config"](service, SimpleNamespace(matmul_quant=None), 0)
        self.assertEqual(service.default_config["matmul_quant"], "fp8")
        scope["_apply_mmh3_config"](service, SimpleNamespace(matmul_quant="none"), 0)
        self.assertEqual(service.default_config["matmul_quant"], "none")

    def test_refiner_ffn_installer_follows_the_model_quantization_policy(self):
        install = Mock()
        call = mechanism("transformer/minimax_h3.py", "configure_execution_defaults",
                         torch=SimpleNamespace(bfloat16="bf16"), install_input_refiner=install,
                         install_ff_chunking=Mock())
        for backend, quant, expected in (("cuda", "fp8", "fp8"), ("cuda", "none", "bf16"),
                                          ("npu", "int8", "bf16")):
            model = SimpleNamespace(transformer_blocks=[], token_refiner=SimpleNamespace(
                refiner_blocks=[SimpleNamespace(attn=SimpleNamespace(heads=16))],
                parameters=lambda: iter([SimpleNamespace(dtype="bf16")])))
            call(model, H3ExecutionOptions(backend=backend, matmul_quant=quant, sp=8, world_size=8))
            self.assertEqual(install.call_args.kwargs["ffn"], expected)

    def test_attention_policy_maps_components_independently_of_linear_precision(self):
        for backend, atten, expected in (("cuda", "sage", ("sage", "cudnn")),
                                         ("cuda", "cudnn", ("cudnn", "cudnn")),
                                         ("cuda", "none", ("none", "none")),
                                         ("npu", "vc", ("vc", "vc")),
                                         ("npu", "laser", ("laser", "laser"))):
            for precision in ("none", "fp8", "int8"):
                options = H3ExecutionOptions(backend=backend, atten=atten, matmul_quant=precision)
                self.assertEqual(options.attention_backends, expected)

    def test_explicit_attention_overrides_full_preset_independently_of_quantization(self):
        for precision in ("none", "fp8"):
            for atten in ("none", "cudnn", "sage"):
                args = config.parse_args(argv=["--model", "MiniMax-H3", "--task_type", "ref2va",
                    "--sp", "8", "--text_encoder_tp", "8", "--matmul_quant", precision,
                    "--h3_cuda_preset", "sage-fp8-full-parallel", "--atten", atten], bootstrap_environment=False)
                validation.resolve_h3_quantization(args, "cuda")
                self.assertEqual(args.atten, atten)
                before = validation.h3_startup_key(args)
                validation.resolve_h3_quantization(args, "cuda")
                self.assertEqual(validation.h3_startup_key(args), before)

    def test_omitted_attention_uses_recipe_defaults_and_non_h3_keeps_none(self):
        for quant, preset, expected in ((None, "sage-fp8-full-parallel", "sage"),
                                         ("fp8", "none", "none"), ("none", "none", "none")):
            argv = ["--model", "MiniMax-H3", "--task_type", "ref2va", "--h3_cuda_preset", preset]
            if quant is not None:
                argv += ["--matmul_quant", quant]
            args = config.parse_args(argv=argv, bootstrap_environment=False)
            validation.resolve_h3_options(args, "cuda")
            self.assertEqual(args.atten, expected)
        self.assertEqual(config.parse_args(argv=[], bootstrap_environment=False).atten, "none")

    def test_refiner_installer_uses_global_component_mapping(self):
        install = Mock()
        call = mechanism("transformer/minimax_h3.py", "configure_execution_defaults",
                         torch=SimpleNamespace(bfloat16="bf16"), install_input_refiner=install,
                         install_ff_chunking=Mock())
        for backend, atten, expected in (("cuda", "sage", "cudnn"), ("cuda", "none", "none"),
                                         ("cuda", "cudnn", "cudnn"), ("npu", "vc", "vc")):
            model = SimpleNamespace(transformer_blocks=[], token_refiner=SimpleNamespace(
                refiner_blocks=[SimpleNamespace(attn=SimpleNamespace(heads=16))],
                parameters=lambda: iter([SimpleNamespace(dtype="bf16")])))
            call(model, H3ExecutionOptions(backend=backend, atten=atten, sp=8, world_size=8))
            self.assertEqual(install.call_args.kwargs["attention"], expected)
            self.assertEqual(model._h3_attention_backends, (atten, expected))
        model = SimpleNamespace()
        call(model, H3ExecutionOptions(backend="cuda", atten="sage"))
        self.assertEqual(model._h3_attention_backends, ("sage", "sage"))

    def test_main_dit_factory_selects_kernel_from_attention_policy(self):
        sage, dense, manager = Mock(), Mock(), Mock()
        call = mechanism("transformer/minimax_h3.py", "create_attention_backend")
        modules = {"x_base.operator.h3_sage_cuda": SimpleNamespace(H3SageCUDA=sage),
                   "x_base.operator.h3_dense_cuda": SimpleNamespace(H3DenseCUDA=dense),
                   "x_base": SimpleNamespace(attention_manager=manager)}
        with patch.dict("sys.modules", modules):
            self.assertIs(call("sage"), sage.return_value)
            self.assertIs(call("cudnn"), dense.return_value)
            native = call("none")
            self.assertIs(native("q", "k", "v", attn_mask="mask", head_offset=4), manager.attention.return_value)
        manager.attention.assert_called_once_with("q", "k", "v", attn_mask="mask")

    def test_global_cudnn_dispatch_preserves_sdpa_arguments_and_resets(self):
        path = ROOT / "x_base/x_base/operator/attention.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(node, ast.ClassDef) and node.name == "AttentionManager")
        scope = {"__package__": "x_base.operator", "base_attention_infer": Mock()}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        manager = scope["AttentionManager"]()
        dense = Mock()
        with patch.dict("sys.modules", {"x_base.operator.h3_dense_cuda": SimpleNamespace(H3DenseCUDA=lambda: dense)}):
            manager.configure_cuda_attention("cudnn")
        q = SimpleNamespace(is_cuda=True)
        self.assertIs(manager.attention(q, "k", "v", attn_mask="mask", dropout_p=0.2,
                                       is_causal=True, scale=0.5), dense.return_value)
        dense.assert_called_once_with(q, "k", "v", attn_mask="mask", dropout_p=0.2, is_causal=True, scale=0.5)
        manager.configure_cuda_attention("none")
        self.assertIsNone(manager.cuda_dense_attention)
        manager.attention(q, "k", "v")
        scope["base_attention_infer"].assert_called_once()
        with patch.dict("sys.modules", {"x_base.operator.h3_dense_cuda": SimpleNamespace(H3DenseCUDA=lambda: dense)}):
            manager.configure_cuda_attention("cudnn")
        manager.disable_sage_attention()
        self.assertIsNone(manager.cuda_dense_attention)

    def test_http_attention_override_preserves_explicit_none(self):
        path = ROOT / "server/video/video_server.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if getattr(node, "name", None) == "_apply_mmh3_config")
        scope = dict(VideoGenerationService=SimpleNamespace, logger=Mock())
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        service = SimpleNamespace(default_config={"atten": "sage"})
        scope["_apply_mmh3_config"](service, SimpleNamespace(atten=None), 0)
        self.assertEqual(service.default_config["atten"], "sage")
        scope["_apply_mmh3_config"](service, SimpleNamespace(atten="none"), 0)
        self.assertEqual(service.default_config["atten"], "none")

    def test_removed_flags_and_negative_spellings_are_rejected(self):
        args = config.parse_args(argv=[], bootstrap_environment=False)
        self.assertFalse(set(vars(args)).intersection(config.H3_RETIRED_OPTIONS))
        for name in config.H3_RETIRED_OPTIONS:
            for prefix in ("--", "--no-"):
                with self.subTest(flag=prefix + name), patch("sys.stderr", new=io.StringIO()):
                    with self.assertRaises(SystemExit) as failure:
                        config.parse_args(argv=[prefix + name], bootstrap_environment=False)
                    self.assertEqual(failure.exception.code, 2)

    def test_json_and_programmatic_old_switches_are_rejected(self):
        for name in config.H3_RETIRED_OPTIONS:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "removed options"):
                validation.normalize_h3_mapping({name: False})
        with self.assertRaisesRegex(ValueError, "removed options"):
            validation.resolve_h3_options(SimpleNamespace(h3_features="full-parallel"), "npu")

    def test_resource_aliases_keep_one_destination_and_detect_conflicts(self):
        args = config.parse_args(argv=["--h3_dit_residency", "conditioning",
                                       "--h3_refiner_ff_chunk_size", "2048"], bootstrap_environment=False)
        self.assertEqual(args.h3_cuda_dit_residency, "conditioning")
        self.assertEqual(args.h3_cuda_refiner_ff_chunk_size, 2048)
        self.assertEqual(validation.normalize_h3_mapping({"h3_dit_residency": "resident"}),
                         {"h3_cuda_dit_residency": "resident"})
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            validation.normalize_h3_mapping({"h3_dit_residency": "resident", "h3_cuda_dit_residency": "reference"})

    def test_supported_layouts_enable_component_defaults(self):
        for world in (2, 4, 8):
            with self.subTest(world=world):
                self.assertTrue(H3ExecutionOptions(sp=world, world_size=world).component_parallel)
        for mode, tp, cp in (("tp_cp", 2, 4), ("tp_cp_shared", 8, 8), ("tp_sp", 2, 8)):
            self.assertTrue(H3ExecutionOptions(h3_parallel_mode=mode, world_size=8,
                            parallel=H3ParallelSettings(mode=mode, tp=tp, cp=cp)).component_parallel)

    def test_single_card_dp_and_external_memory_owners_keep_native_components(self):
        base = H3ExecutionOptions(sp=8, world_size=8)
        for changes in ({"sp": 1, "world_size": 1}, {"world_size": 3}, {"world_size": 16},
                        {"sp": 1}, {"dtype": "fp32"}, {"fsdp": "transformer"}, {"inf_vram_blocks_num": 2}):
            with self.subTest(changes=changes):
                self.assertFalse(replace(base, **changes).component_parallel)

    def test_loader_derives_capabilities_from_the_process_group_and_preserves_memory_policy(self):
        path = ROOT / "x_diffusers/x_diffusers/adaptor/load_pipe.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if getattr(node, "name", None) == "resolve_h3_execution_options")
        scope = {"dist": SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 8)}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        resolved = []
        keys = []
        for policy in (None, "resident", "conditioning", "reference"):
            args = config.parse_args(argv=["--model", "MiniMax-H3", "--task_type", "ref2va", "--sp", "8"],
                                     bootstrap_environment=False)
            args.h3_cuda_dit_residency = policy
            validation.resolve_h3_options(args, "npu")
            pipe = SimpleNamespace()
            with patch.dict("sys.modules", {"x_base.device": SimpleNamespace(device_type=lambda: "npu")}):
                options = scope["resolve_h3_execution_options"](args, pipe)
                self.assertIs(scope["resolve_h3_execution_options"](args, pipe), options)
                self.assertTrue(options.component_parallel)
                self.assertEqual(options.world_size, 8)
                self.assertEqual(options.h3_cuda_dit_residency, policy or "resident")
                resolved.append(options)
                keys.append(validation.h3_startup_key(args))
                args.sp = 4
                with self.assertRaisesRegex(ValueError, "Restart"):
                    scope["resolve_h3_execution_options"](args, pipe)
        self.assertEqual(resolved[0], resolved[1])
        self.assertEqual(keys[0], keys[1])

    def test_default_and_explicit_resident_share_one_startup_policy(self):
        for backend in ("cuda", "npu"):
            arguments = ["--model", "MiniMax-H3", "--task_type", "ref2va", "--sp", "8", "--matmul_quant", "none"]
            default = config.parse_args(argv=arguments, bootstrap_environment=False)
            explicit = config.parse_args(argv=arguments + ["--h3_dit_residency", "resident"], bootstrap_environment=False)
            manager = SimpleNamespace(pipe=None)
            with patch.object(validation, "_distributed", return_value=SimpleNamespace(is_initialized=lambda: False)):
                validation.validate_h3_manager(manager, default, backend)
                manager.pipe = SimpleNamespace()
                validation.validate_h3_manager(manager, explicit, backend)
            self.assertEqual(default.h3_cuda_dit_residency, "resident")
            self.assertFalse(default.h3_cuda_conditioning_offload or default.h3_cuda_reference_offload)
            self.assertEqual(validation.h3_startup_key(default), validation.h3_startup_key(explicit))

    def test_inherit_is_rejected_by_offline_service_and_programmatic_entrypoints(self):
        parser = argparse.ArgumentParser()
        config.add_h3_cuda_arguments(parser, service=True)
        config.add_h3_aliases(parser)
        for parse in (lambda: config.parse_args(argv=["--h3_dit_residency", "inherit"], bootstrap_environment=False),
                      lambda: parser.parse_args(["--h3_dit_residency", "inherit"])):
            with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit) as failure:
                parse()
            self.assertEqual(failure.exception.code, 2)
        args = SimpleNamespace(model="MiniMax-H3", h3_cuda_dit_residency="inherit")
        with self.assertRaisesRegex(ValueError, "resident, conditioning or reference"):
            validation.resolve_h3_options(args, "npu")

    def test_base_residency_keeps_external_weight_managers_and_refiner_in_control(self):
        retain = Mock()
        transformer = SimpleNamespace(**{name: Mock() for name in
                                      ("initialize", "prepare_block", "prepare_shared_block", "configure_execution_defaults")})
        call = mechanism("pipeline/minimax_h3.py", "configure_model", logger=Mock())
        device = SimpleNamespace(type="npu")
        modules = {"torch": SimpleNamespace(device=lambda value: device),
                   "x_diffusers.framework.transformer.minimax_h3": transformer,
                   "x_diffusers.framework.offload": SimpleNamespace(retain_module=retain)}
        for changes in ({}, {"h3_cuda_dit_residency": "resident"}, {"h3_cuda_dit_residency": "conditioning"},
                        {"h3_cuda_dit_residency": "reference"}, {"fsdp": "transformer"},
                        {"inf_vram_blocks_num": 2}, {"h3_refiner": True}):
            with self.subTest(changes=changes), patch.dict("sys.modules", modules):
                retain.reset_mock()
                model = SimpleNamespace()
                call(SimpleNamespace(transformer=model), H3ExecutionOptions(**changes), "npu:0")
                if any(key in changes for key in ("fsdp", "inf_vram_blocks_num", "h3_refiner")):
                    retain.assert_not_called()
                else:
                    retain.assert_called_once_with(model, device)

    def test_h3_loader_does_not_install_implicit_dit_block_offload(self):
        path = ROOT / "x_diffusers/x_diffusers/adaptor/load_pipe.py"
        loader = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                      if getattr(node, "name", None) == "load_minimax_h3_pipe")
        calls = [node for node in ast.walk(loader) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "enable_group_offload"
                 and ast.unparse(node.func.value) == "pipe.transformer"]
        self.assertEqual(calls, [])

    def test_service_lora_weight_ownership_is_resolved_before_component_loading(self):
        path = ROOT / "x_diffusers/x_diffusers/adaptor/load_pipe.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if getattr(node, "name", None) == "load_pipe")
        seen = []
        scope = {"initialize_framework": Mock(), "_load_pipe_components": lambda args: seen.append(args.fsdp),
                 "_finish_pipeline": Mock()}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        args = SimpleNamespace(model="MiniMax-H3", lora_path_list=["adapter"], fsdp=None)
        options = SimpleNamespace(lora_after_setup=True, fsdp_for_lora="text_encoder")
        scope["load_pipe"](args, build_options=options)
        self.assertEqual(seen, ["text_encoder"])

    def test_transformer_owns_projection_cache_and_refiner_defaults(self):
        install = Mock()
        call = mechanism("transformer/minimax_h3.py", "configure_execution_defaults",
                         torch=SimpleNamespace(bfloat16="bf16"), install_input_refiner=install,
                         install_ff_chunking=Mock())
        model = SimpleNamespace(transformer_blocks=[SimpleNamespace(attn=SimpleNamespace())],
                                token_refiner=SimpleNamespace(refiner_blocks=[SimpleNamespace(attn=SimpleNamespace(heads=16))],
                                parameters=lambda: iter([SimpleNamespace(dtype="bf16")])))
        install.side_effect = lambda model, *a, **k: setattr(model.token_refiner, "_h3_sp_metrics", {"attention_backend": "none"})
        for _ in range(2):
            call(model, H3ExecutionOptions(sp=8, world_size=8))
        self.assertTrue(model._h3_cuda_local_input and model._h3_cuda_local_output)
        self.assertTrue(model._h3_precompute_conditioning)
        install.assert_called_once_with(model, "custom", sp=True, attention="none", ffn="bf16")

    def test_transformer_does_not_install_sp_on_single_card(self):
        install = Mock()
        call = mechanism("transformer/minimax_h3.py", "configure_execution_defaults",
                         torch=SimpleNamespace(bfloat16="bf16"), install_input_refiner=install, install_ff_chunking=Mock())
        model = SimpleNamespace()
        call(model, H3ExecutionOptions())
        install.assert_not_called()
        self.assertFalse(hasattr(model, "_h3_precompute_conditioning"))

    def test_npu_default_profiles_leave_refiner_ffn_unchunked(self):
        for task in ("t2va", "fl2va", "ref2va"):
            with self.subTest(task=task):
                name = "h3_npu_b3_ref2va.example.json" if task == "ref2va" else "h3_npu_base.example.json"
                startup = validation.normalize_h3_mapping(json.loads(
                    (ROOT / "example/diffusers/configs" / name).read_text(encoding="utf-8")))
                args = config.parse_args(argv=["--model", "MiniMax-H3", "--task_type", task],
                                         namespace=SimpleNamespace(**startup), bootstrap_environment=False)
                validation.resolve_h3_quantization(args, "npu")
                chunk = Mock()
                call = mechanism("transformer/minimax_h3.py", "configure_execution_defaults",
                                 torch=SimpleNamespace(bfloat16="bf16"), install_input_refiner=Mock(),
                                 install_ff_chunking=chunk)
                model = SimpleNamespace(transformer_blocks=[], token_refiner=SimpleNamespace(
                    refiner_blocks=[SimpleNamespace(attn=SimpleNamespace(heads=16))],
                    parameters=lambda: iter([SimpleNamespace(dtype="bf16")])))
                call(model, H3ExecutionOptions(sp=8, world_size=8,
                     h3_cuda_refiner_ff_chunk_size=args.h3_cuda_refiner_ff_chunk_size))
                self.assertEqual(args.h3_cuda_refiner_ff_chunk_size, 0)
                chunk.assert_not_called()

    def test_hardware_profiles_build_service_arguments_and_keep_device_policies_separate(self):
        cases = (("cuda", "h3_cuda5090_ref2va.example.json", "fp8", "sage", "cudnn", "fp8", "none"),
                 ("npu", "h3_npu_b3_ref2va.example.json", "int8", "vc", "vc", "bf16", "all"))
        built = []
        for backend, filename, quant, attention, ref_attention, ref_ffn, fusions in cases:
            with self.subTest(backend=backend):
                args = hardware_profile_args(filename)
                validation.resolve_h3_quantization(args, backend)
                with patch.object(validation, "_distributed", return_value=SimpleNamespace(is_initialized=lambda: False)):
                    validation.validate_h3_vae(args, backend)
                self.assertEqual((args.matmul_quant, args.atten), (quant, attention))
                self.assertEqual(H3ExecutionOptions(backend=backend, atten=args.atten).attention_backends, (attention, ref_attention))
                self.assertEqual(H3ExecutionOptions(backend=backend, matmul_quant=args.matmul_quant).input_refiner_ffn, ref_ffn)
                self.assertEqual(args.h3_opts, fusions)
                self.assertEqual(bool(validation.validate_h3_npu_fusions(args, backend)), backend == "npu")
                self.assertEqual(args.h3_cuda_refiner_ff_chunk_size, 0)
                self.assertEqual(args.h3_cuda_dit_residency, "auto" if backend == "npu" else "resident")
                self.assertEqual(args.phaa_num, 7 if backend == "npu" else 2)
                self.assertEqual(args.h3_vae_backend, "tiles")
                self.assertEqual(args.vae_matmul_quant, "none")
                self.assertEqual(args.h3_reference_image_resize_mode, "max")
                self.assertEqual(args.h3_vae_model_path, None)
                built.append(args)
        common = ("model", "task_type", "dtype", "sp", "text_encoder_tp", "num_inference_steps",
                  "width", "height", "frames", "save_fps", "seed")
        self.assertEqual(tuple(getattr(built[0], name) for name in common),
                         tuple(getattr(built[1], name) for name in common))
        self.assertEqual((built[0].sp, built[0].frames, built[0].num_inference_steps), (8, 120, 20))

    def test_cuda_ref2va_can_explicitly_enable_refiner_ffn_chunking(self):
        args = config.parse_args(argv=["--model", "MiniMax-H3", "--task_type", "ref2va", "--sp", "8",
                                       "--matmul_quant", "fp8", "--h3_refiner_ff_chunk_size", "2048"],
                                 bootstrap_environment=False)
        validation.resolve_h3_quantization(args, "cuda")
        chunk = Mock()
        call = mechanism("transformer/minimax_h3.py", "configure_execution_defaults",
                         torch=SimpleNamespace(bfloat16="bf16"), install_input_refiner=Mock(), install_ff_chunking=chunk)
        model = SimpleNamespace(transformer_blocks=[], token_refiner=SimpleNamespace(
            refiner_blocks=[SimpleNamespace(attn=SimpleNamespace(heads=16))],
            parameters=lambda: iter([SimpleNamespace(dtype="bf16")])))
        call(model, H3ExecutionOptions(sp=8, world_size=8, matmul_quant=args.matmul_quant,
             h3_cuda_refiner_ff_chunk_size=args.h3_cuda_refiner_ff_chunk_size))
        chunk.assert_called_once_with(model, 2048)

    def test_vision_is_owned_by_the_visual_component(self):
        install = Mock()
        call = mechanism("h3_encoders.py", "configure_vision", install_vision_sp=install)
        visual = SimpleNamespace(config=SimpleNamespace(num_heads=16))
        call(visual, H3ExecutionOptions(sp=8, world_size=8), lambda: "group")
        self.assertIs(install.call_args.args[0], visual)
        self.assertEqual(install.call_args.args[1](), "group")
        install.reset_mock()
        visual.config.num_heads = 3
        call(visual, H3ExecutionOptions(sp=8, world_size=8), lambda: "group")
        install.assert_not_called()

    def test_adaptor_supplies_groups_to_each_component_after_sp_is_created(self):
        path = ROOT / "x_diffusers/x_diffusers/adaptor/load_pipe.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if getattr(node, "name", None) == "parallelism_ability")
        events = []
        vision = Mock(side_effect=lambda *a: events.append("vision"))
        vaes = Mock(side_effect=lambda *a, **k: events.append("vaes"))
        lifecycle = Mock(side_effect=lambda *a: events.append("lifecycle"))
        pipe = SimpleNamespace(transformer=SimpleNamespace(parallel_manager=SimpleNamespace(sp_group="group", sp_size=8)),
                               text_encoder=SimpleNamespace(model=SimpleNamespace(visual=object())), vae=object(), audio_vae=object(),
                               enable_sp=Mock(side_effect=lambda *a, **k: events.append("sp")))
        options = H3ExecutionOptions(sp=8, world_size=8)
        scope = dict(WAN_22_FLAG="Wan2.2", device_type=lambda: "npu", VAE_TILING=False,
                     torch=SimpleNamespace(device=lambda *a: "npu:0", get_device_module=lambda *a: SimpleNamespace(current_device=lambda: 0)),
                     resolve_h3_execution_options=Mock(return_value=options))
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        args = SimpleNamespace(model="MiniMax-H3", sp=8, ulysses_degree=8, ring_degree=1,
                               phaa_num=0, text_encoder_tp=1, vae_lightning="none", fsdp=None, joint=False)
        modules = {"x_diffusers.framework.h3_encoders": SimpleNamespace(configure_vision=vision),
                   "x_diffusers.framework.vae.minimax_h3": SimpleNamespace(configure_vaes=vaes),
                   "x_diffusers.framework.pipeline.minimax_h3": SimpleNamespace(configure_request_lifecycle=lifecycle)}
        with patch.dict("sys.modules", modules):
            scope["parallelism_ability"](pipe, args)
        self.assertEqual(events, ["sp", "vision", "vaes", "lifecycle"])
        self.assertEqual(vision.call_args.args[:2], (pipe.text_encoder.model.visual, options))
        self.assertEqual(vaes.call_args.args[:4], (pipe.vae, pipe.audio_vae, options, "npu:0"))
        self.assertEqual(vaes.call_args.args[4](), "group")
        self.assertEqual(vaes.call_args.kwargs, {"stage_weights": True})

    def test_vae_defaults_preserve_decode_strategy_and_refiner_staging(self):
        for refiner, quant in ((False, "none"), (False, "int8"), (True, "none"), (True, "int8")):
            for backend in ("legacy", "partition", "tiles"):
                with self.subTest(refiner=refiner, backend=backend, quant=quant):
                    video, audio = Mock(), Mock()
                    vae = SimpleNamespace(decoder=Mock(), post_quant_conv=Mock(),
                                          encoder=Mock(), quant_conv=Mock())
                    audio_vae = SimpleNamespace(decode=Mock(), to=Mock())
                    video.side_effect = lambda vae, *a, **k: setattr(vae, "_h3_encoder_parallel_metrics", {})
                    audio.side_effect = lambda vae, *a, **k: setattr(vae, "_h3_parallel_metrics", {})
                    call = mechanism("vae/minimax_h3.py", "configure_vaes", install_video_encoder=video,
                                     os=SimpleNamespace(environ={}),
                                     install_audio_parallel=audio, torch=SimpleNamespace(device=lambda value: value),
                                     wraps=lambda fn: lambda wrapped: wrapped, offload_audio=Mock())
                    options = H3ExecutionOptions(sp=8, world_size=8, matmul_quant=quant,
                                                 h3_vae_backend=backend, h3_refiner=refiner)
                    for _ in range(2):
                        call(vae, audio_vae, options, "npu:0", lambda: "group", stage_weights=not refiner)
                    self.assertEqual(video.call_count, 1)
                    self.assertEqual(audio.call_count, 1)
                    self.assertEqual(video.call_args.kwargs, {"stage_weights": not refiner})
                    self.assertEqual(audio.call_args.args[3:5], (True, "long"))
                    self.assertEqual(audio.call_args.kwargs, {"stage_weights": not refiner})
                    for module in (vae.decoder, vae.post_quant_conv):
                        self.assertEqual(module.to.call_count, int(not refiner and backend != "tiles"))
                    for module in (vae.encoder, vae.quant_conv, audio_vae):
                        if refiner:
                            module.to.assert_called_once_with("npu:0")
                        else:
                            module.to.assert_not_called()
                    self.assertEqual(bool(getattr(audio_vae, "_h3_decode_staged", False)), not refiner)

    def test_vae_default_does_not_require_a_distributed_group_on_single_card(self):
        video, audio = Mock(), Mock()
        call = mechanism("vae/minimax_h3.py", "configure_vaes", install_video_encoder=video, install_audio_parallel=audio)
        call(object(), object(), H3ExecutionOptions(), "npu:0", None)
        video.assert_not_called()
        audio.assert_not_called()

    def test_npu_keeps_precision_and_rejects_cuda_refiner_kernels(self):
        for field, value in (("atten", "cudnn"), ("matmul_quant", "fp8")):
            args = SimpleNamespace(**(dict(model="MiniMax-H3", task_type="ref2va", sp=8, matmul_quant="int8") | {field: value}))
            with self.assertRaisesRegex(ValueError, "CUDA"):
                validation.resolve_h3_quantization(args, "npu")
            self.assertEqual(args.matmul_quant, "fp8" if field == "matmul_quant" else "int8")

    def test_npu_experimental_layouts_keep_int8_operator_guard(self):
        for mode, tp, cp in (("tp_cp", 2, 4), ("tp_cp_shared", 8, 8), ("tp_sp", 2, 8)):
            args = SimpleNamespace(model="MiniMax-H3", task_type="ref2va", h3_parallel_mode=mode,
                                   h3_dit_tp=tp, sp=cp, matmul_quant="none")
            actual = validation.resolve_parallel_config(args, "npu", 8)
            self.assertEqual((actual.tp, actual.cp, actual.cp_comm), (tp, cp, "bf16"))
            self.assertTrue(H3ExecutionOptions(h3_parallel_mode=mode, sp=cp, world_size=8,
                                               parallel=actual).component_parallel)
            args.matmul_quant = "int8"
            with self.assertRaisesRegex(ValueError, "operator adapter"):
                validation.resolve_parallel_config(args, "npu", 8)

    def test_refiner_coordinator_owns_weight_staging(self):
        args = SimpleNamespace(model="MiniMax-H3", h3_refiner=True, h3_cuda_conditioning_offload=True)
        with self.assertRaisesRegex(ValueError, "owns residency"):
            validation.validate_h3_execution(args, "npu")

    def test_explicit_residency_cannot_override_external_weight_management(self):
        for field, value in (("fsdp", "transformer"), ("inf_vram_blocks_num", 2)):
            args = SimpleNamespace(model="MiniMax-H3", _h3_residency_explicit=True, **{field: value})
            with self.assertRaisesRegex(ValueError, "conflicts"):
                validation.validate_h3_execution(args, "npu")

    def test_resident_service_rejects_changed_layout_weights_and_memory_policy(self):
        args = config.parse_args(argv=["--model", "MiniMax-H3", "--task_type", "ref2va", "--sp", "8",
                                       "--matmul_quant", "none"], bootstrap_environment=False)
        manager = SimpleNamespace(pipe=None)
        with patch.object(validation, "_distributed", return_value=SimpleNamespace(is_initialized=lambda: False)):
            validation.validate_h3_manager(manager, args, "npu")
            manager.pipe = SimpleNamespace()
            validation.validate_h3_manager(manager, args, "npu")
            for field, value in (("sp", 4), ("pretrained_model_name_or_path", "other"),
                                 ("h3_cuda_dit_residency", "conditioning"), ("fsdp", "transformer"),
                                 ("inf_vram_blocks_num", 2)):
                changed = SimpleNamespace(**(vars(args) | {field: value}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    validation.validate_h3_manager(manager, changed, "npu")


if __name__ == "__main__":
    unittest.main()
