"""CPU tests for dispatch and fallback. No PyTorch, CANN, or compiled .so needed."""
import importlib
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "x_base/operator"))
try:
    from npu_fusion import loader, nq2, partial_rope, quanta2a_ops, swiglu_quant
finally:
    sys.path.pop(0)


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.ops = Mock()
        self.ops.__version__ = "0.7.3"
        self.f5 = Mock()
        self.ops.quanta2a_ops = self.f5
        self.x = Mock(requires_grad=False, device="npu:0")
        self.x.dim.return_value = 3
        self.x.size.return_value = 5376
        self.addCleanup(loader.backend.cache_clear)
        loader.backend.cache_clear()
        self.addCleanup(self.clear_f5)
        self.clear_f5()
        self.enterContext(patch.dict(sys.modules, xgen_ops=self.ops))
        self.enterContext(patch.dict(os.environ, H3_F2BC_FAST="0", H3_SWIGLU_FAST="0"))

    @staticmethod
    def clear_f5():
        for name in quanta2a_ops.__all__:
            vars(quanta2a_ops).pop(name, None)

    def test_lazy_missing_package(self):
        with patch.dict(sys.modules, xgen_ops=None):
            with self.assertRaisesRegex(ImportError, "pip install"):
                loader.backend()

    def test_rejects_wrong_package_before_registration(self):
        self.ops.__version__ = "0.7.1"
        with self.assertRaisesRegex(ImportError, "xgen-ops==0.7.3"):
            loader.backend()
        self.ops.loader.load.assert_not_called()

    def test_preflight_and_dispatch_errors(self):
        torch = SimpleNamespace(bfloat16=object(), npu=Mock())
        torch.npu.get_device_name.return_value = "Ascend910B3"
        with patch.dict(sys.modules, {"torch": torch, "xgen_ops.target": Mock()}):
            name = "npu_fusion.runtime"
            sys.modules.pop(name, None)
            rt = importlib.import_module(name)
            diagnostics = rt.Diagnostics()
            kernels = rt.Kernels(diagnostics)
            self.ops.loader.load.side_effect = FileNotFoundError("missing .so")
            self.assertIsNone(kernels.get("gate_residual", self.x))
            self.assertTrue(diagnostics.fallbacks)
            self.ops.loader.load.side_effect = None
            fn = kernels.get("rope", self.x).partial_rope_pair
            self.ops.loader.load.assert_called_with("rope")
            self.ops.partial_rope.side_effect = RuntimeError("execution failed")
            with self.assertRaisesRegex(RuntimeError, "execution failed"):
                fn(*([self.x] * 4))

    def test_rope_and_layout_checks(self):
        with self.assertRaises(ValueError):
            partial_rope.partial_rope_pair(*([self.x] * 4), rotary_dim=32)
        with patch.dict(sys.modules, torch=Mock()):
            layout = importlib.import_module("npu_fusion.phaa_layout")
            with self.assertRaises(ValueError):
                layout.pack_back(self.x, self.x, S=17, L=67, W=8)
            layout.pack_back(self.x, self.x, S=17, L=67, blocks=4)
            self.ops.pack_back.assert_called_once_with(self.x, self.x, S=17, L=67, tile=64, blocks=4)

    def test_normal_and_fast_paths(self):
        x = self.x
        swiglu_quant.swiglu_quantize_reuse(x, blocks=2)
        self.ops.swiglu_quant.assert_called_once_with(x, tile=4096, blocks=2, scale_mode=1)
        with patch.dict(os.environ, H3_F2BC_FAST="1", H3_F2BC_FAST_EXACT_RES="1",
                        H3_SWIGLU_FAST="1", H3_SWIGLU_FAST_TILE="4096"):
            swiglu_quant.swiglu_quantize_reuse(x)
            self.f5.swiglu_fast.assert_called_once_with(x, tile=4096, blocks=None)
            nq2.residual_norm_affine_quant(*([x] * 7), blocks=3)
            self.f5.f2bc_fast_res.assert_called_once_with(*([x] * 7), eps=1e-5, blocks=3, flags=1)
            x.size.return_value = 5377
            nq2.norm_affine_quant(*([x] * 5), cached=True)
            self.ops.norm_affine_quant.assert_called_once()
            self.f5.f2bc_fast_norm.assert_not_called()
            x.requires_grad = True
            with self.assertRaises(ValueError):
                swiglu_quant.swiglu_quantize_reuse(x)

    def test_f5_forwards_whole_api(self):
        self.assertEqual(len(quanta2a_ops.__all__), 25)  # 24 operators and load_from_path
        for name in quanta2a_ops.__all__:
            self.assertIs(getattr(quanta2a_ops, name), getattr(self.f5, name))


if __name__ == "__main__":
    unittest.main(verbosity=2)
