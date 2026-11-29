"""Two-tier routing, native staging transitions and startup contracts, without devices."""
import ast
from collections import Counter
from contextlib import nullcontext
from functools import wraps
import math
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

from x_diffusers.adaptor import config, h3_runtime, validation
from x_diffusers.adaptor.h3_npu_residency import (
    LONG_VIDEO_BYTES, SHORT_VIDEO_BYTES, NPUReferenceResidency, ReferenceFeatures,
    install_auto_residency, select_residency,
)
from x_diffusers.framework.h3_config import H3ExecutionOptions

ROOT = Path(__file__).resolve().parents[2]


def arguments(*extra):
    return config.parse_args(argv=[
        "--model", "MiniMax-H3", "--task_type", "ref2va", "--sp", "8", "--text_encoder_tp", "8",
        "--h3-opts", "all", "--dtype", "bf16", "--matmul_quant", "int8", "--atten", "vc", "--phaa_num", "7",
        "--num_inference_steps", "20", "--h3_vae_backend", "tiles", "--vae_matmul_quant", "none",
        "--h3_dit_residency", "auto", *extra,
    ], bootstrap_environment=False)


class RoutingTests(unittest.TestCase):
    def test_inclusive_boundaries_and_each_independent_resource_axis(self):
        pure = ReferenceFeatures(114194, 336664)
        short = ReferenceFeatures(104698, 408728, SHORT_VIDEO_BYTES, 165888, 4)
        long = ReferenceFeatures(144873, 471153, LONG_VIDEO_BYTES, 480256, 3)
        for feature in (pure, short):
            self.assertEqual(select_residency(feature)[0], "resident")
        self.assertEqual(select_residency(long), ("reference", "reference_encoding_offload", True))
        for feature in (
            ReferenceFeatures(114195, 336664), ReferenceFeatures(114194, 336665),
            ReferenceFeatures(100000, 336665),
            ReferenceFeatures(104699, 408728, SHORT_VIDEO_BYTES, 165888, 4),
            ReferenceFeatures(104698, 408729, SHORT_VIDEO_BYTES, 165888, 4),
            ReferenceFeatures(7657, 84085, SHORT_VIDEO_BYTES + 1),
            ReferenceFeatures(7657, 84085, 0, 165889, 1),
            ReferenceFeatures(7657, 84085, 0, 100000, 5),
        ):
            with self.subTest(features=feature):
                self.assertEqual(select_residency(feature)[0], "reference")
        for index, limit in enumerate((144873, 471153, LONG_VIDEO_BYTES, 480256, 3)):
            values = [144873, 471153, LONG_VIDEO_BYTES, 480256, 3]
            values[index] = limit + 1
            self.assertEqual(select_residency(ReferenceFeatures(*values)),
                             ("reference", "reference_encoding_offload", False))

    def test_audio_only_geometry_does_not_use_the_pure_image_threshold(self):
        self.assertEqual(select_residency(ReferenceFeatures(110000, 300000, 0, 100000, 1))[0], "reference")
        for invalid in (ReferenceFeatures(-1, 1), ReferenceFeatures(1.0, 1), ReferenceFeatures(True, 1)):
            with self.assertRaises(ValueError):
                select_residency(invalid)

    def test_auto_is_idempotent_startup_policy_and_manual_override_stays_fixed(self):
        args = arguments()
        for _ in range(3):
            validation.resolve_h3_options(args, "npu")
            self.assertEqual(args.h3_cuda_dit_residency, "auto")
            self.assertFalse(args.h3_cuda_reference_offload or args.h3_cuda_conditioning_offload)
        key = validation.h3_startup_key(args)
        validation.resolve_h3_options(args, "npu")
        self.assertEqual(key, validation.h3_startup_key(args))
        for mode, flags in (("resident", (False, False)), ("reference", (True, True))):
            manual = arguments("--h3_dit_residency", mode)
            validation.resolve_h3_options(manual, "npu")
            self.assertEqual(manual.h3_cuda_dit_residency, mode)
            self.assertEqual((manual.h3_cuda_conditioning_offload, manual.h3_cuda_reference_offload), flags)

    def test_unsupported_startup_combinations_fail_before_loading(self):
        for backend, extra in (("cuda", ()), ("npu", ("--task_type", "t2va")),
                               ("npu", ("--phaa_num", "2")), ("npu", ("--h3_refiner_ff_chunk_size", "2048")),
                               ("npu", ("--h3_condition_overlap",)), ("npu", ("--h3_reference_offload",)),
                               ("npu", ("--h3-opts", "none")), ("npu", ("--no-h3-opt-rope",)),
                               ("npu", ("--matmul_quant", "none")),
                               ("npu", ("--h3_vae_backend", "legacy")),
                               ("npu", ("--num_inference_steps", "50"))):
            with self.subTest(backend=backend, extra=extra), self.assertRaises(ValueError):
                validation.resolve_h3_options(arguments(*extra), backend)

    def test_installation_requires_eight_ranks_and_single_owner(self):
        pipe = SimpleNamespace()
        with self.assertRaisesRegex(ValueError, "eight"):
            install_auto_residency(pipe, H3ExecutionOptions(world_size=4, h3_cuda_dit_residency="auto"))
        options = H3ExecutionOptions(world_size=8, h3_cuda_dit_residency="auto")
        install_auto_residency(pipe, options)
        self.assertIs(pipe._h3_reference_setup_callback.__self__, pipe._h3_npu_residency)
        with self.assertRaisesRegex(ValueError, "already installed"):
            install_auto_residency(pipe, options)


class WorkloadTests(unittest.TestCase):
    """Execute the model estimator with metadata-only processor and VAE boundaries."""

    def setUp(self):
        tree = ast.parse((ROOT / "x_diffusers/x_diffusers/framework/pipeline/minimax_h3.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "H3ReferenceWorkload")
        scope = dict(math=math)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<model-workload>", "exec"), scope)
        self.workload = scope["H3ReferenceWorkload"]()
        self.encoder = SimpleNamespace(
            _sample_video_condition_frames=Mock(return_value=([0, 1], [0.0, 0.5])),
            _build_presentation=Mock(return_value=(list(range(10)), None)),
        )
        self.image_processor = type("ImageProcessor", (), {"__module__": "h3_test_image_processor"})()
        self.video_processor = type("VideoProcessor", (), {"__module__": "h3_test_video_processor"})()
        for processor in (self.image_processor, self.video_processor):
            processor.patch_size = 2
            processor.merge_size = 2
            processor.size = dict(shortest_edge=16, longest_edge=1024)
        self.video_processor.temporal_patch_size = 2
        self.components = SimpleNamespace(
            processor=SimpleNamespace(image_processor=self.image_processor, video_processor=self.video_processor),
            tokenizer=object(), patch_size=(1, 2, 2), vae_spatial_compression_ratio=8,
            vae_latents_per_chunk=5, vae_frames_per_chunk=17, fps=24, audio_channels=2,
            audio_vae=SimpleNamespace(config={}),
        )
        self.meta_model = SimpleNamespace(encode=Mock(side_effect=lambda value, **kw: (
            SimpleNamespace(mode=lambda: SimpleNamespace(shape=(2, 1, value.shape[-1] // 4))),)))
        self.audio_factory = Mock(return_value=self.meta_model)
        self.empty = Mock(side_effect=lambda *shape, device: SimpleNamespace(shape=shape))
        self.device = Mock(side_effect=lambda name: nullcontext())
        self.modules = {
            "diffusers.modular_pipelines.minimax_h3.encoders": SimpleNamespace(MiniMaxH3Ref2VATextEncoderStep=self.encoder),
            "diffusers.modular_pipelines.minimax_h3.modular_pipeline": SimpleNamespace(
                video_latent_num_frames=lambda f, c, l: (f - l) // c * l + 2,
                audio_latent_num_frames=lambda f: round(f / 24 * 40)),
            "h3_test_image_processor": SimpleNamespace(smart_resize=Mock(return_value=(8, 8))),
            "h3_test_video_processor": SimpleNamespace(smart_resize=Mock(return_value=(8, 8))),
            "torch": SimpleNamespace(device=self.device, empty=self.empty, no_grad=nullcontext),
            "diffusers": SimpleNamespace(AutoencoderKLMiniMaxH3Audio=SimpleNamespace(from_config=self.audio_factory)),
        }

    def measure(self, refs):
        with patch.dict("sys.modules", self.modules):
            return self.workload(self.components, dict(
                normalized_references=refs, prompt="full prompt", num_frames=124, height=64, width=64))

    def test_mixed_media_counts_normalized_shapes_and_preserves_presentation_order(self):
        refs = [SimpleNamespace(kind="image", image=SimpleNamespace(size=(64, 64)), has_audio=False),
                SimpleNamespace(kind="video", frames=SimpleNamespace(shape=(128, 64, 64, 3)),
                                has_audio=True, audio=SimpleNamespace(shape=(2, 400))),
                SimpleNamespace(kind="audio", has_audio=True, audio=SimpleNamespace(shape=(2, 200)))]
        features = self.measure(refs)
        # 128 reference frames snap down to 124, then produce 37 latent frames.
        # DiT rows: prompt 10 + image 16 + video 592 + audio 300 + output 592 + output audio 414.
        self.assertEqual(features, ReferenceFeatures(10, 1924, 124 * 64 * 64 * 12, 400, 2))
        call = self.encoder._build_presentation.call_args.args
        self.assertIs(call[2], refs)
        self.assertEqual(call[3:], ([4], [4], [[0.0, 0.5]]))
        self.assertEqual(call[1], "full prompt")
        self.device.assert_called_once_with("meta")
        self.audio_factory.assert_called_once_with(self.components.audio_vae.config)
        self.assertTrue(all(call.kwargs["device"] == "meta" for call in self.empty.call_args_list))
        self.measure(refs)
        self.audio_factory.assert_called_once()

    def test_short_video_matches_native_temporal_padding_and_single_frame_path(self):
        for frames, latent_frames in ((1, 1), (8, 2), (17, 2), (18, 7), (21, 7), (22, 7)):
            with self.subTest(frames=frames):
                feature = self.measure([SimpleNamespace(
                    kind="video", frames=SimpleNamespace(shape=(frames, 64, 64, 3)), has_audio=False)])
                self.assertEqual(feature.dit_tokens, 10 + latent_frames * 16 + 592 + 414)
                self.assertEqual(feature.largest_video_bytes, frames * 64 * 64 * 12)
        self.audio_factory.assert_not_called()

    def test_setup_callback_observes_normalized_media_and_aligned_frames(self):
        class Reference:
            kind = "image"

        class NativeSetup:
            max_images, max_videos, max_audios, max_references = 9, 3, 3, 12

            def get_block_state(self, state):
                return state["block"]

            def set_block_state(self, state, block):
                state.update(vars(block))

            def __call__(self, components, state):
                state["native_normalized"] = True
                return components, state

        tree = ast.parse((ROOT / "x_diffusers/x_diffusers/framework/pipeline/minimax_h3.py").read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "H3ReferenceSetupStep")
        scope = dict(MiniMaxH3Ref2VASetupStep=NativeSetup, MiniMaxH3Reference=Reference, Counter=Counter,
                     REFERENCE_RESIZE_MODES=("diffusers", "max", "match"),
                     torch=SimpleNamespace(no_grad=lambda: lambda function: function),
                     align_num_frames=lambda f, c, l: ((f - l + c - 1) // c) * c + l)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "<reference-setup>", "exec"), scope)
        step = scope["H3ReferenceSetupStep"]()
        normalized = object()
        step._normalize_reference = Mock(return_value=normalized)
        block = SimpleNamespace(h3_reference_image_resize_mode="max", references=[Reference()],
                                num_frames=120, height=768, width=1344)
        state = dict(block=block)
        observed = []
        callback = Mock(side_effect=lambda components, current: observed.append(dict(current)))
        components = SimpleNamespace(canvas_multiple=32, vae_frames_per_chunk=17, vae_latents_per_chunk=5,
                                     fps=24, min_duration=5, max_duration=15, _h3_reference_setup_callback=callback)
        self.assertEqual(step(components, state), (components, state))
        callback.assert_called_once_with(components, state)
        self.assertEqual(observed[0]["num_frames"], 124)
        self.assertEqual(observed[0]["normalized_references"], [normalized])
        callback.reset_mock()
        block.references = []
        with self.assertRaisesRegex(ValueError, "decoded"):
            step(components, state)
        callback.assert_not_called()
        block.h3_reference_image_resize_mode = None
        step(components, state)
        callback.assert_called_once_with(components, state)
        self.assertTrue(observed[-1]["native_normalized"])


class FakeModel:
    def __init__(self):
        self.place = "npu:0"
        self.moves = []
        self.hooks = []

    def to(self, device):
        self.place = str(device)
        self.moves.append(self.place)

    def register_forward_pre_hook(self, callback):
        self.hooks.append(callback)

    def __call__(self, value):
        for hook in self.hooks:
            hook(self, (value,))
        assert self.place == "npu:0"
        return value + 3


class FakePipe:
    fps = 24

    def __init__(self):
        self.transformer = FakeModel()
        self.error = None
        self.error_stage = None
        self.skip_dit = False
        self.text_encoder = SimpleNamespace(model=SimpleNamespace(forward=self.encode))
        self.vae = SimpleNamespace(decode=Mock())
        self._execution_device = "npu:0"

    def encode(self, value):
        selected = self._h3_request_dit_residency
        assert self.transformer.place == ("cpu" if selected == "reference" else "npu:0")
        if self.error_stage == "encoder":
            raise self.error
        return value + 1

    def __call__(self, *, output, **parameters):
        state = dict(width=1344, height=768, **parameters)
        self._h3_reference_setup_callback(self, state)
        self.text_encoder.model.forward(7)
        if self.error_stage == "references":
            raise self.error
        if self.skip_dit:
            return None
        assert self.transformer.place == ("cpu" if self._h3_request_dit_residency == "reference" else "npu:0")
        return self.transformer(9), self.transformer(10)


class StagingIntegrationTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse((ROOT / "x_diffusers/x_diffusers/framework/pipeline/minimax_h3.py").read_text(encoding="utf-8"))
        names = {"install_conditioning_staging", "configure_request_lifecycle"}
        nodes = [node for node in tree.body if getattr(node, "name", None) in names]
        accelerator = SimpleNamespace(synchronize=Mock(), empty_cache=Mock(), memory_allocated=lambda: 0)
        torch = SimpleNamespace(device=lambda device: SimpleNamespace(type="npu"), get_device_module=lambda _: accelerator)
        scope = dict(torch=torch, wraps=wraps, gc=SimpleNamespace(collect=Mock()), time=time,
                     logger=Mock(), H3ExecutionOptions=H3ExecutionOptions)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "<native-staging>", "exec"), scope)
        self.pipe = FakePipe()
        scope["configure_request_lifecycle"](self.pipe, H3ExecutionOptions(h3_cuda_dit_residency="auto"), "npu:0")
        owner = self.owner = NPUReferenceResidency(self.pipe)
        self.pipe._h3_npu_residency = owner
        self.pipe._h3_reference_setup_callback = owner.prepare
        owner.features = lambda components, state: state["features"]
        self.args = arguments()

    def run_request(self, features):
        return h3_runtime.run_video_request(self.pipe, self.args, dict(num_frames=124, features=features), output="latents")

    def test_resident_reference_resident_switches_preserve_weights_and_restore_once(self):
        small = ReferenceFeatures(1730, 40448)
        big = ReferenceFeatures(120000, 400000, SHORT_VIDEO_BYTES + 1)
        for features, expected in ((small, "resident"), (big, "reference"), (small, "resident"), (big, "reference")):
            self.assertEqual(self.run_request(features), (12, 13))
            self.assertEqual(self.pipe._h3_npu_residency_last["selected"], expected)
            self.assertIsNone(self.pipe._h3_request_dit_residency)
            self.assertFalse(self.owner.active)
        self.assertEqual(self.pipe.transformer.moves, ["cpu", "npu:0", "cpu", "npu:0"])
        self.assertEqual(self.pipe._h3_cuda_conditioning_staging["calls"], 2)
        self.assertEqual(len(self.pipe.transformer.hooks), 1)
        self.assertEqual(self.args.h3_cuda_dit_residency, "auto")

    def test_failed_reference_path_keeps_original_error_and_retires_cpu_weights(self):
        for stage in ("encoder", "references"):
            with self.subTest(stage=stage):
                self.setUp()
                error = self.pipe.error = RuntimeError("original error")
                self.pipe.error_stage = stage
                with self.assertRaises(RuntimeError) as caught:
                    self.run_request(ReferenceFeatures(120000, 400000))
                self.assertIs(caught.exception, error)
                self.assertEqual(self.pipe.transformer.moves, ["cpu"])
                self.assertTrue(self.owner.failed)
                self.assertIsNone(self.pipe._h3_request_dit_residency)
                with self.assertRaisesRegex(RuntimeError, "Restart"):
                    self.run_request(ReferenceFeatures(1730, 40448))

    def test_pre_encoding_input_error_does_not_retire_a_resident_worker(self):
        original = self.owner.features
        self.owner.features = Mock(side_effect=ValueError("invalid references"))
        with self.assertRaisesRegex(ValueError, "invalid references"):
            self.run_request(None)
        self.assertFalse(self.owner.failed)
        self.assertEqual(self.pipe.transformer.moves, [])
        self.owner.features = original
        self.assertEqual(self.run_request(ReferenceFeatures(1730, 40448)), (12, 13))

    def test_missing_selection_and_concurrent_requests_are_rejected(self):
        self.pipe._h3_request_dit_residency = None
        with self.assertRaisesRegex(RuntimeError, "has not selected"):
            self.pipe.text_encoder.model.forward(7)
        with self.owner.request():
            with self.assertRaisesRegex(RuntimeError, "concurrent"):
                with self.owner.request():
                    self.fail("concurrent request admitted")
        self.assertFalse(self.owner.active)

    def test_early_success_cannot_leave_cpu_weights_for_the_next_resident_request(self):
        self.pipe.skip_dit = True
        with self.assertRaisesRegex(RuntimeError, "before DiT weights were restored"):
            self.run_request(ReferenceFeatures(120000, 400000))
        self.assertTrue(self.owner.failed)
        self.assertEqual(self.pipe.transformer.moves, ["cpu"])
        self.assertIsNone(self.pipe._h3_request_dit_residency)

    def test_other_output_geometry_uses_offload_and_reports_unqualified_capacity(self):
        self.owner.features = lambda *args: ReferenceFeatures(1730, 40448)
        with self.owner.request(), self.assertLogs("x_diffusers.adaptor.h3_npu_residency", level="WARNING"):
            self.owner.prepare(self.pipe, dict(width=768, height=1344, num_frames=124))
            self.assertEqual(self.pipe._h3_request_dit_residency, "reference")
            self.assertFalse(self.pipe._h3_npu_residency_last["within_calibration_limits"])


if __name__ == "__main__":
    unittest.main()
