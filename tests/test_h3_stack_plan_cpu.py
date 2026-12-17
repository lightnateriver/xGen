"""Request lifecycle and policy checks. These tests use no device libraries."""
import importlib.util
import os
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


def load_stack():
    root = Path(__file__).resolve().parents[1] / "x_base/x_base/operator/h3_block_executor"
    package = importlib.util.spec_from_file_location("_h3_test", root / "__init__.py")
    module = importlib.util.module_from_spec(package)
    with patch.dict(sys.modules, {"_h3_test": module}):
        package.loader.exec_module(module)
        return __import__("_h3_test.stack", fromlist=["stack"])


stack = load_stack()


class TestVQOverlap(unittest.TestCase):
    def test_off_does_not_allocate_and_unsupported_policies_fail(self):
        npu = SimpleNamespace(Stream=Mock())
        for b3 in (True, False):
            self.assertIsNone(stack._vq_stream(npu, 0, b3, "off"))
        for b3, policy in ((False, "pack"), (False, "unpack"), (True, "unknown")):
            with self.assertRaisesRegex(ValueError, "VQ overlap"):
                stack._vq_stream(npu, 0, b3, policy)
        npu.Stream.assert_not_called()

    def test_one_stream_per_plan_for_both_head_partitions(self):
        device = object()
        stream = SimpleNamespace(stream_id=17, device_index=3)
        npu = SimpleNamespace(current_stream=object, get_device_name=lambda d: "Ascend910B3",
                              Stream=Mock(return_value=stream))
        attn = SimpleNamespace(to_q=SimpleNamespace(weight=SimpleNamespace(device=device)),
                               processor=object(), parallel_manager=SimpleNamespace(sp_size=8),
                               norm_q=SimpleNamespace(eps=1e-6), norm_k=SimpleNamespace(eps=1e-6))
        block = SimpleNamespace(attn=attn, modules=lambda: [])
        model = SimpleNamespace(transformer_blocks=[block] * 50, _adaln_cache=object())
        modules = {
            "torch": SimpleNamespace(npu=npu),
            "torch_npu": SimpleNamespace(),
            "x_base.operator.matmul": SimpleNamespace(WeightQuantLinearModule=object),
            "x_base.operator.npu_fusion": SimpleNamespace(
                capabilities=SimpleNamespace(get_vector_blocks=lambda d: 40)),
            "x_base.operator.vc_attention": SimpleNamespace(is_vc_int8pv_ready=lambda: True),
        }
        for policy in ("off", "pack", "unpack"):
            layers = []

            def prepare(*args, **kwargs):
                layers.append(Mock())
                return layers[-1]

            npu.Stream.reset_mock()
            with (self.subTest(policy=policy), patch.dict(sys.modules, modules),
                  patch.dict(os.environ, stack._B3, clear=True), patch.object(stack, "_binding", return_value=()),
                  patch.object(stack, "_b3_buffers", return_value=([], [], (8 * 4864, 37929))),
                  patch.object(stack, "prepare_block", prepare)):
                plan = stack.H3StackPlan(model, SimpleNamespace(forward_stack=object()),
                                         late_heads=(3, 3, 1), vq_overlap=policy)
                self.assertEqual(len(layers), 100)
                if policy == "off":
                    npu.Stream.assert_not_called()
                    for layer in layers:
                        layer.select_vq_stream.assert_not_called()
                else:
                    npu.Stream.assert_called_once_with(device=device)
                    self.assertIs(plan._vq_stream, stream)
                    for layer in layers:
                        layer.select_vq_stream.assert_called_once_with(17, 3, policy == "unpack")


class TestStackPlan(unittest.TestCase):
    def setUp(self):
        self.plan = p = stack.H3StackPlan.__new__(stack.H3StackPlan)
        p._lock = threading.Lock()
        p._b3 = True
        p._binding = ()
        p._geometry = (8 * 4864, 37929)
        p._stream = object()
        p._cache = SimpleNamespace(has_current=True)
        p._early, p._late = object(), object()
        p._native = SimpleNamespace(forward_stack=lambda route, *args: route)
        p._model = SimpleNamespace(_adaln_cache=p._cache, _h3_request_active=True,
                                   transformer_blocks=[], _h3_step_idx=0)
        self.x = SimpleNamespace(size=lambda dim: 4864)
        base = SimpleNamespace(get_pad=lambda key: 8 * 4864 - 37929,
                               attention_manager=SimpleNamespace(is_vc_attention=True),
                               is_phaa_enabled=lambda: True, get_phaa_split_num=lambda: 7)
        torch = SimpleNamespace(is_grad_enabled=lambda: False,
                                npu=SimpleNamespace(current_stream=lambda: p._stream))
        patches = [patch.dict(os.environ, stack._B3, clear=True),
                   patch.dict(sys.modules, {"torch": torch, "x_base": base}),
                   patch.object(stack, "_binding", return_value=())]
        for mock in patches:
            mock.start()
            self.addCleanup(mock.stop)

    def step(self, n, mask=None):
        model = self.plan._model
        model._h3_step_idx = n
        return model._h3_native_stack(model, self.x, None, None, (None, None), mask)

    def test_routing_and_reset(self):
        for _ in range(2):
            with self.plan.request():
                routes = [self.step(i) for i in range(20)]
            self.assertEqual(routes, [self.plan._early] * 3 + [self.plan._late] * 17)
            self.assertFalse(hasattr(self.plan._model, "_h3_native_stack"))

    def test_failure_and_nested_use_restore_python(self):
        with self.assertRaisesRegex(RuntimeError, "20 DiT"):
            with self.plan.request():
                self.step(0)
                with self.assertRaisesRegex(RuntimeError, "Concurrent"):
                    with self.plan.request():
                        self.fail("A plan must have a single owner")
        self.assertFalse(hasattr(self.plan._model, "_h3_native_stack"))
        with self.assertRaisesRegex(RuntimeError, "Unsupported"):
            with self.plan.request():
                self.step(0, mask=object())
        self.assertFalse(self.plan._lock.locked())

    def test_disallow_schedule_or_shape_drift(self):
        with self.assertRaisesRegex(RuntimeError, "step"):
            with self.plan.request():
                self.step(1)
        self.x.size = lambda dim: 9472
        with self.assertRaisesRegex(RuntimeError, "geometry"):
            with self.plan.request():
                self.step(0)
        self.assertFalse(hasattr(self.plan._model, "_h3_native_stack"))

    def test_reject_rebound_weights_and_policy(self):
        with patch.object(stack, "_binding", return_value=("replacement",)):
            with self.assertRaisesRegex(RuntimeError, "changed"):
                with self.plan.request():
                    self.fail("Stale weight binding")
        with patch.dict(os.environ, H3_VC_KGROUP="1"):
            with self.assertRaisesRegex(ValueError, "H3_VC_KGROUP"):
                with self.plan.request():
                    self.fail("Stale policy")
        self.assertFalse(self.plan._lock.locked())


if __name__ == "__main__":
    unittest.main()
