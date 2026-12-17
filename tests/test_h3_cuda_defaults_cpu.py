"""CPU checks of CUDA-default routing, eager fallbacks and request cache lifetime.

Accelerator kernels are replaced by CPU references in block-routing tests;
actual Triton numerical checks live in x_base/tests/test_h3_cuda_dit_fusions.py.
"""
import ast
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from diffusers.models.activations import SwiGLU
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock

ROOT = Path(__file__).resolve().parents[1]


def mechanisms():
    path = ROOT / "x_diffusers/x_diffusers/framework/transformer/minimax_h3.py"
    names = {"_version", "request_rope_table", "_compute_rope", "h3_inference_context",
             "_h3_fusion_context", "_extended_dit_block", "_value_first_swiglu"}
    scope = dict(torch=torch, contextmanager=contextmanager, os=SimpleNamespace(environ={}),
                 _ROPE_TABLE=ContextVar("test_h3_rope", default=None), logger=logging.getLogger(__name__))
    nodes = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


def rope_model(enabled=True):
    return SimpleNamespace(_h3_rope_table_enabled=enabled,
        rope=Mock(side_effect=lambda positions: (positions.float().sin(), positions.float().cos())))


class RoPECacheTests(unittest.TestCase):
    def setUp(self):
        self.scope = mechanisms()
        self.compute = self.scope["_compute_rope"]
        self.context = self.scope["h3_inference_context"]
        self.state = self.scope["_ROPE_TABLE"]

    def test_twenty_steps_build_once_then_release_and_rebuild_next_request(self):
        model = rope_model()
        positions = torch.arange(27).reshape(9, 3)
        with torch.no_grad(), self.context(model):
            first = self.compute(model, positions)
            for _ in range(19):
                self.assertIs(self.compute(model, positions.clone()), first)
            state = self.state.get()
        self.assertEqual(model.rope.call_count, 1)
        self.assertEqual(model._h3_rope_table_stats, {"builds": 1, "hits": 19})
        self.assertIsNone(self.state.get())
        self.assertEqual(state, {})
        with torch.no_grad(), self.context(model):
            self.assertIsNot(self.compute(model, positions), first)
        self.assertEqual(model.rope.call_count, 2)

    def test_mutation_and_changed_dtype_or_shape_rebuild_the_table(self):
        model = rope_model()
        positions = torch.arange(27).reshape(9, 3)
        with torch.no_grad(), self.context(model):
            first = self.compute(model, positions)
            positions.add_(1)
            second = self.compute(model, positions)
            self.assertIsNot(second, first)
            self.assertIs(self.compute(model, positions.clone()), second)
            self.compute(model, positions.float())
            self.compute(model, positions[:5].contiguous())
        self.assertEqual(model._h3_rope_table_stats, {"builds": 4, "hits": 1})

    def test_inference_mode_tensors_without_versions_detect_in_place_changes(self):
        model = rope_model()
        with torch.inference_mode(), self.context(model):
            positions = torch.arange(12).reshape(4, 3)
            first = self.compute(model, positions)
            positions.add_(1)
            second = self.compute(model, positions)
            self.assertIsNot(second, first)
            self.assertIs(self.compute(model, positions.clone()), second)
        self.assertEqual(model._h3_rope_table_stats, {"builds": 2, "hits": 1})

    def test_nested_models_are_isolated_and_same_model_reuses_outer_scope(self):
        first, second = rope_model(), rope_model()
        positions = torch.arange(12).reshape(4, 3)
        with torch.no_grad(), self.context(first):
            table = self.compute(first, positions)
            outer = self.state.get()
            with self.context(first):
                self.assertIs(self.compute(first, positions), table)
            self.assertIs(self.state.get(), outer)
            with self.context(second):
                self.assertIsNot(self.compute(second, positions), table)
            self.assertIs(self.state.get(), outer)
            self.assertIs(self.compute(first, positions), table)
        self.assertEqual(first._h3_rope_table_stats, {"builds": 1, "hits": 2})
        self.assertEqual(second._h3_rope_table_stats, {"builds": 1, "hits": 0})

    def test_inference_failure_clears_cached_tensors(self):
        model = rope_model()
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            with torch.no_grad(), self.context(model):
                self.compute(model, torch.arange(12).reshape(4, 3))
                state = self.state.get()
                raise RuntimeError("inference failed")
        self.assertIsNone(self.state.get())
        self.assertEqual(state, {})
        self.assertEqual(model._h3_rope_table_stats, {"builds": 1, "hits": 0})

    def test_disabled_and_gradient_paths_do_not_cache(self):
        for enabled in (False, True):
            model = rope_model(enabled)
            positions = torch.arange(12).reshape(4, 3)
            with self.context(model):
                self.compute(model, positions)
                self.compute(model, positions)
            self.assertEqual(model.rope.call_count, 2)
            self.assertIsNone(self.state.get())


class BlockFallbackTests(unittest.TestCase):
    def test_original_diffusers_block_matches_all_fallback_combinations(self):
        torch.manual_seed(42)
        block = MiniMaxH3TransformerBlock(hidden_size=16, num_attention_heads=2,
            attention_head_dim=8, ffn_dim=32, time_embed_dim=16, norm_eps=1e-6,
            qk_norm_eps=1e-6).to(torch.bfloat16).eval()
        x, temb = torch.randn(1, 9, 16).bfloat16(), torch.randn(3, 16).bfloat16()
        indices = torch.arange(9) % 3
        scope = mechanisms()
        path = ROOT / "x_base/x_base/operator/h3_indexed_affine.py"
        node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                    if getattr(node, "name", None) == "_apply")
        affine_scope = {"torch": torch}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), affine_scope)
        with torch.no_grad():
            expected = block(x, temb, indices, None)
        original = Mock(wraps=block.forward)
        block._h3_previous_affine = original
        for fallbacks in ((), (1,), (2,), (1, 2)):
            with self.subTest(fallbacks=fallbacks):
                calls = []
                def reference(value, norm, shift, scale, tags, *, branch=None, gate=None):
                    calls.append(len(calls) + 1)
                    if len(calls) in fallbacks:
                        return None
                    residual = value if branch is None else value + branch * gate.index_select(0, tags)
                    return residual, norm(residual) * (1 + scale.index_select(0, tags)) + shift.index_select(0, tags)
                seen = []
                hook = block.adaln_proj.register_forward_hook(lambda *args: seen.append(True))
                modules = {"x_base.operator.h3_norm_adaln": SimpleNamespace(rms_adaln=reference),
                           "x_base.operator.h3_indexed_affine": SimpleNamespace(_apply=affine_scope["_apply"])}
                try:
                    with patch.dict(sys.modules, modules), torch.no_grad():
                        actual = scope["_extended_dit_block"](block, x, temb, indices, None)
                finally:
                    hook.remove()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(calls, [1, 2])
                # A fallback must not repeat rank-owner AdaLN collectives.
                self.assertEqual(len(seen), 1)
                original.assert_not_called()
        with torch.enable_grad():
            scope["_extended_dit_block"](block, x, temb, indices, None)
        original.assert_called_once()

    def test_swiglu_cpu_and_gradient_fallbacks_use_the_original_layout(self):
        torch.manual_seed(7)
        activation = SwiGLU(16, 32).to(torch.bfloat16)
        activation._h3_eager_swiglu_forward = activation.forward
        x = torch.randn(2, 5, 16).bfloat16()
        call = mechanisms()["_value_first_swiglu"]
        for gradients in (True, False):
            with torch.set_grad_enabled(gradients):
                expected = activation(x)
                actual = call(activation, x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(actual.requires_grad, expected.requires_grad)


if __name__ == "__main__":
    unittest.main()
