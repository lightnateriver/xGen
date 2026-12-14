"""Real Diffusers component, temporal parity and two-process tile decode on CPU."""
import ast
from datetime import timedelta
import json
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import sys
import tempfile
import traceback
import time
from functools import wraps
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
import torch.distributed as dist
from diffusers import AutoencoderKLMiniMaxH3
from diffusers.modular_pipelines import ComponentSpec, ModularPipelineBlocks

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "x_diffusers"))
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


def mechanisms(collectives=None):
    """Execute real mechanisms without importing accelerator patch registries."""
    path = ROOT / "x_diffusers/x_diffusers/framework/vae/minimax_h3.py"
    names = {"iter_h3_decode_chunks", "decode_spatial_tiles", "H3StreamVAE", "install_video_encoder"}
    functions = [node for node in ast.parse(path.read_text(encoding="utf-8")).body
                 if getattr(node, "name", None) in names]
    scope = dict(os=os, torch=torch, dist=collectives or dist, wraps=wraps, math=math, time=time,
                 logger=logging.getLogger(__name__))
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**scope)


def tiny_vae():
    torch.manual_seed(123)
    vae = AutoencoderKLMiniMaxH3(
        latent_channels=2, block_out_channels=(4,), layers_per_block=1,
        spatial_downsample_factors=(2,), temporal_downsample_factors=(4,), norm_num_groups=1,
        decoder_num_layers=1, decoder_num_attention_heads=2, decoder_attention_head_dim=8,
        decoder_num_register_tokens=1, decoder_ffn_mult=1, latents_mean=(.2, -.1), latents_std=(.5, 1.25),
    ).eval()
    with torch.no_grad():
        for block in vae.decoder.transformer_blocks:
            block.scale1.fill_(.125)
            block.scale2.fill_(.125)
    return vae


def reference(vae, latent):
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
    with torch.no_grad():
        raw = vae.decode(latent * std + mean, return_dict=False)[0]
    return (raw.float() * torch.tensor(STD).view(1, 3, 1, 1, 1)
            + torch.tensor(MEAN).view(1, 3, 1, 1, 1)).clamp(0, 1)


class VaeBlock(ModularPipelineBlocks):
    @property
    def expected_components(self):
        return [ComponentSpec("vae", AutoencoderKLMiniMaxH3)]


class StoreCollectives:
    """Test-only CPU collectives where Windows wheels have no Gloo transport.

    Use a real cross-process FileStore to exercise tile ownership, tensor
    exchange and failure ordering. Linux CI runs the same assertions on Gloo.
    """
    ReduceOp = dist.ReduceOp

    def __init__(self, rank, rendezvous):
        self.rank, self.sequence = rank, 0
        self.store = dist.FileStore(rendezvous, 2)
        self.store.set_timeout(timedelta(seconds=20))
        self.group = SimpleNamespace(WORLD="file-store")

    def get_rank(self, group=None):
        return self.rank

    def get_world_size(self, group=None):
        return 2

    def exchange(self, value):
        key = str(self.sequence)
        self.sequence += 1
        self.store.set(f"{key}/{self.rank}", pickle.dumps(value.detach().numpy(), protocol=5))
        return [torch.from_numpy(pickle.loads(self.store.get(f"{key}/{rank}"))) for rank in range(2)]

    def all_gather(self, received, value, group=None):
        for target, source in zip(received, self.exchange(value)):
            target.copy_(source)

    def all_reduce(self, value, op, group=None):
        values = torch.stack(self.exchange(value))
        value.copy_(values.amin(0) if op == self.ReduceOp.MIN else values.amax(0))


def tile_worker(rank, rendezvous, reports):
    torch.set_num_threads(1)
    try:
        if os.name == "nt":
            collectives = StoreCollectives(rank, rendezvous)
        else:
            dist.init_process_group("gloo", init_method=Path(rendezvous).as_uri(),
                                    rank=rank, world_size=2, timeout=timedelta(seconds=20))
            collectives = dist
        vae = tiny_vae()
        vae.enable_tiling(tile_sample_min_height=4, tile_sample_min_width=4,
                          tile_sample_min_overlap_height=2, tile_sample_min_overlap_width=2)
        adapter = mechanisms(collectives).H3StreamVAE(vae, pixel_mean=MEAN, pixel_std=STD,
                                                    group=collectives.group.WORLD)
        for height, width in ((4, 4), (1, 1)):
            # Nine tiles exercise uneven ownership; one tile leaves a rank idle.
            latent = torch.randn(1, 2, 8, height, width)
            expected = reference(vae, latent)
            chunks = []
            adapter.decode_with_chunks(latent, on_chunk=lambda value: chunks.append(value.clone()))
            if rank == 0:
                torch.testing.assert_close(torch.cat(chunks, dim=2), expected, rtol=0, atol=0)
            else:
                assert chunks == []
            try:
                adapter.decode_with_chunks(latent, on_chunk=None if rank else (lambda _frames: None))
            except TypeError:
                pass
            else:
                raise AssertionError("invalid callback was not rejected on every rank")
            def fail(_frames):
                raise RuntimeError("consumer injected")
            try:
                adapter.decode_with_chunks(latent, on_chunk=fail)
            except RuntimeError as error:
                assert "consumer" in str(error)
            else:
                raise AssertionError("consumer failure did not reach every rank")
            # Reuse after failure also proves all outstanding gathers finished.
            adapter.decode_with_chunks(latent, on_chunk=lambda _frames: None)
        # Encoding uses the original grid/stitch order, including uneven ownership,
        # batch packing, and native fallback for insufficient or unequal tiles.
        api = mechanisms(collectives)
        for height, width in ((32, 32), (16, 16), (31, 31)):
            encoder = tiny_vae()
            encoder.enable_tiling(tile_sample_min_height=16, tile_sample_min_width=16,
                                  tile_sample_min_overlap_height=8, tile_sample_min_overlap_width=8)
            pixels = torch.randn(2, 3, 8, height, width)
            with torch.no_grad():
                expected = encoder.encode(pixels).latent_dist.parameters
                api.install_video_encoder(encoder, lambda: collectives.group.WORLD, "cpu", stage_weights=False)
                actual = encoder.encode(pixels).latent_dist.parameters
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            metrics = encoder._h3_encoder_parallel_metrics
            parallel_case = height == 32 and width == 32
            assert (metrics["valid_tiles"] > 0) == parallel_case, metrics
            assert (metrics["fallback_clips"] > 0) != parallel_case, metrics
        reports.put(None)
    except BaseException:
        reports.put(traceback.format_exc())
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class StreamDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.api = mechanisms()

    def test_chunks_match_diffusers_padding_overlap_and_rgb_normalization(self):
        vae = tiny_vae()
        vae.disable_tiling()
        adapter = self.api.H3StreamVAE(vae, pixel_mean=MEAN, pixel_std=STD)
        identities = [id(parameter) for parameter in vae.parameters()]
        for length in (3, 5, 7, 8, 11, 12, 13, 37, 72, 107):
            with self.subTest(latent_frames=length):
                latent = torch.randn(1, 2, length, 2, 3)
                chunks = []
                adapter.decode_with_chunks(latent, on_chunk=lambda frames: chunks.append(frames.clone()))
                actual = torch.cat(chunks, dim=2)
                torch.testing.assert_close(actual, reference(vae, latent), rtol=0, atol=0)
                self.assertLessEqual(max(chunk.shape[2] for chunk in chunks), vae.config.clip_length)
                self.assertEqual([id(parameter) for parameter in vae.parameters()], identities)
                self.assertIs(adapter.vae, vae)

    def test_full_output_preserves_batch_slicing(self):
        vae = tiny_vae()
        vae.disable_tiling()
        vae.use_slicing = True
        latent = torch.randn(2, 2, 8, 2, 2)
        adapter = self.api.H3StreamVAE(vae, pixel_mean=MEAN, pixel_std=STD)
        torch.testing.assert_close(adapter.decode_latent(latent), reference(vae, latent), rtol=0, atol=0)

    def test_diffusers_index_and_optional_override_load_only_one_vae(self):
        path = ROOT / "x_diffusers/x_diffusers/adaptor/load_pipe.py"
        function = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                        if getattr(node, "name", None) == "load_h3_components")
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vae = tiny_vae()
            vae.save_pretrained(root / "declared_component")
            replacement = root / "replacement"
            vae.save_pretrained(replacement)
            spec = {"type_hint": ["diffusers", "AutoencoderKLMiniMaxH3"],
                    "pretrained_model_name_or_path": str(root), "subfolder": "declared_component",
                    "variant": None, "revision": None}
            (root / "modular_model_index.json").write_text(json.dumps({
                "_class_name": "ModularPipeline", "vae": ["diffusers", "AutoencoderKLMiniMaxH3", spec]
            }))
            for override in (None, str(replacement)):
                with self.subTest(override=override):
                    pipe = VaeBlock().init_pipeline(str(root))
                    args = SimpleNamespace(pretrained_model_name_or_path=str(root), task_type="t2va",
                                           h3_vae_model_path=override)
                    load = AutoencoderKLMiniMaxH3.from_pretrained
                    with patch.object(AutoencoderKLMiniMaxH3, "from_pretrained", wraps=load) as constructor:
                        scope["load_h3_components"](pipe, args, {"default": torch.float32})
                    self.assertEqual(constructor.call_count, 1)
                    self.assertIsInstance(pipe.vae, AutoencoderKLMiniMaxH3)
                    torch.testing.assert_close(pipe.vae.decoder.proj_out.weight, vae.decoder.proj_out.weight)
                    adapter = self.api.H3StreamVAE(pipe.vae, pixel_mean=MEAN, pixel_std=STD)
                    self.assertIs(adapter.vae, pipe.vae)

    @unittest.skipUnless(dist.is_available() and (os.name == "nt" or dist.is_gloo_available()), "CPU distributed support is required")
    def test_two_process_encode_decode_tiles_and_consumer_failure(self):
        print("Two-process transport: " + ("FileStore test collectives (Windows)" if os.name == "nt" else "Gloo"), flush=True)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rendezvous = str(Path(directory.name) / "rendezvous")
        context = mp.get_context("spawn")
        reports = context.Queue()
        processes = [context.Process(target=tile_worker, args=(rank, rendezvous, reports)) for rank in range(2)]
        for process in processes:
            process.start()
        try:
            for process in processes:
                process.join(timeout=60)
            messages = [reports.get(timeout=2) for _ in processes]
            self.assertEqual([process.exitcode for process in processes], [0, 0], messages)
            self.assertEqual(messages, [None, None])
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)
            reports.close()


if __name__ == "__main__":
    unittest.main()
