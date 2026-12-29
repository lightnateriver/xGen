"""MiniMax-H3 adapters for vLLM-Omni v0.35.0rc1. The engine owns all ranks."""
from contextlib import contextmanager
import json
import logging
import os
import time

import torch
import torch.distributed as dist
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence, minimax_h3_packed_sequence_ref2va_blocks,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    MiniMaxH3Pipeline,
    get_minimax_h3_post_process_func as get_minimax_h3_post_process_func,
)

from .dit import REQUEST, RequestState, XGenDiT, accelerate_blocks
from .dit_950 import (
    XGen950BaseDiT,
    XGen950Step1DiT,
    XGen950Step5a3DiT,
    accelerate_blocks_950,
)
from .vae import install_vae
from .padding import sp8_padded_length
from .resident import (
    enable_residency,
    enable_residency_950,
    internal_format,
    offload_adaln_once_950,
    pack_block,
    pack_decoder,
    pack_direct_950_once,
    prefill,
    timed,
)

logger = logging.getLogger("vllm_omni.xgen")


def aligned_length(kw):
    """Round only the padding, keeping Omni's true attention length and temporal positions."""
    common = {key: kw[key] for key in ("latent_t", "latent_h", "latent_w", "audio_t")}
    common["text_len"] = int(kw["text_embeddings"].shape[0])
    if kw["task"] == "ref2va":
        if not kw.get("ref_blocks"):
            return None
        packed = minimax_h3_packed_sequence_ref2va_blocks(
            **common, ref_blocks=kw["ref_blocks"], temporal_offset=kw.get("temporal_offset", 0.0),
            media_time_origin=kw.get("media_time_origin"),
        )
    elif kw["task"] in ("t2va", "fl2va"):
        fl = kw["task"] == "fl2va"
        packed = minimax_h3_packed_sequence(
            **common, include_keyframe_cond=fl,
            keyframe_frame_indices=kw.get("keyframe_frame_indices") if fl else None,
            frame_count=kw["num_frames"] if fl else None,
        )
    else:
        return None
    length = int(packed["seq_len"])
    return sp8_padded_length(length)


class CompatiblePipeline(MiniMaxH3Pipeline):
    """Keep Omni's numeric path. Share xGen's owner-only streaming and tile scheduling."""

    profile = "compatible"

    def __init__(self, *, od_config, prefix=""):
        super().__init__(od_config=od_config, prefix=prefix)
        pc = self.parallel_config
        self._sp8 = (
            self.device.type == "npu" and pc.ulysses_degree == 8 and pc.ring_degree == 1
            and pc.tensor_parallel_size == 1
        )
        if self._sp8 and self.video_vae is not None:
            is_950 = self.profile.startswith("950_")
            install_vae(self.video_vae, fast=self.profile == "performance" or is_950, use_950=is_950)

    @contextmanager
    def _trace(self, phase):
        if REQUEST.get() is not None:
            yield
            return
        state = RequestState()
        state.profiling = ((self.profile == "performance" or self.profile.startswith("950_"))
                           and self._sp8
                           and self.od_config.enable_diffusion_pipeline_profiler)
        if state.profiling:
            torch.npu.reset_peak_memory_stats(self.device)
        token = REQUEST.set(state)
        start = time.monotonic()
        try:
            yield
        finally:
            REQUEST.reset(token)
            if state.profiling:
                state.hits["peak_allocated_bytes"] = torch.npu.max_memory_allocated(self.device)
                if getattr(state, "mp4_session", None) is not None:
                    stats = state.mp4_session.transfer_stats()
                    if stats is not None:
                        state.hits["chunk_transfers"] = stats.transfers
                        state.seconds["chunk_copy_wait"] = stats.copy_wait_seconds
                        state.seconds["chunk_slot_wait"] = stats.slot_wait_seconds
            logger.info("XGEN_H3 %s", json.dumps({
                "rank": dist.get_rank() if dist.is_initialized() else 0, "profile": self.profile,
                "seconds": {k: round(v, 6) for k, v in state.seconds.items()},
                "phase": phase, "hits": dict(state.hits), "elapsed": round(time.monotonic() - start, 4),
            }, sort_keys=True))

    def forward(self, request):
        with self._trace("forward"):
            return super().forward(request)

    def prepare_encode(self, state, **kwargs):
        with self._trace("encode"):
            return super().prepare_encode(state, **kwargs)

    def denoise_step(self, input_batch, *, states=None):
        with self._trace("step"):
            return super().denoise_step(input_batch, states=states)

    def post_decode(self, state, **kwargs):
        with self._trace("decode"):
            return super().post_decode(state, **kwargs)

    def decode_to_mp4(self, video_latent, audio_latent, **kwargs):
        if self._sp8:
            kwargs.setdefault("max_pending", 4)
        with timed(REQUEST.get(), "audio_video_mp4"):
            return super().decode_to_mp4(video_latent, audio_latent, **kwargs)


class PerformancePipeline(CompatiblePipeline):
    """Use the same native scheduler, weight loader, request and output as compatible."""

    profile = "performance"
    _transformer_cls = XGenDiT

    def __init__(self, *, od_config, prefix=""):
        super().__init__(od_config=od_config, prefix=prefix)
        # When both task checkpoints are loaded, Omni builds a separate Ref2VA DiT.
        ref = getattr(self, "transformers_ref", None)
        if self._sp8 and ref is not None and ref is not self.transformer:
            accelerate_blocks(ref)
        self._resident = self._sp8 and isinstance(self.transformer, XGenDiT) and enable_residency(self)
        self._loaded_vae = set()
        self._decoder_nz = 0
        logger.info("xGen H3 resident=%s partition=%s", self._resident, self.partition)

    @contextmanager
    def _resident_dit_layers_on_device(self, *, enabled=True):
        state = REQUEST.get()
        if not self._resident or not enabled or state is None:
            with super()._resident_dit_layers_on_device(enabled=enabled):
                yield
            return
        controller = self._dlo_residency_controller
        group = controller._resident_layer_group
        copy = not group._gpu_buffers
        with timed(state, "dit_load"):
            controller.load_resident_layers()
        try:
            if copy:
                state.hits["dit_upload_bytes"] += sum(t.nbytes for g in group._gpu_buffers for t in g.values())
            else:
                state.hits["dit_reuse"] += 1
            with timed(state, "dit_nz"), internal_format():
                for block in self.transformer.blocks:
                    pack_block(block, self.device, state)
            cache = self.transformer.adaln_cache
            hits, misses = cache.hits, cache.misses
            yield
            state.hits["adaln_hits"] += cache.hits - hits
            state.hits["adaln_misses"] += cache.misses - misses
        finally:
            with timed(state, "dit_release"):
                controller.offload_resident_layers()

    @contextmanager
    def _component_on_device(self, component):
        state = REQUEST.get()
        video = self.video_vae
        if component is self.audio_vae:
            name = "audio"
        elif video is not None and (component is video or component is video.encoder_component):
            # encode_media supplies the whole VAE even for encode-only work.
            name = "encoder"
        elif video is not None and component is video.decoder_component:
            name = "decoder"
        else:
            name = None
        if not self._resident or name is None or state is None:
            with super()._component_on_device(component):
                yield
            return
        if name not in self._loaded_vae:
            with timed(state, name + "_load"):
                if (name == "decoder" and video.decode_dtype == torch.float16
                        and video._decoder_stager is not None and getattr(video.model, "use_vit_decoder", False)):
                    self._decoder_nz = pack_decoder(video, self.device)
                elif name == "encoder":
                    video.encoder_component.load_to_device()
                else:
                    component.load_to_device()
            self._loaded_vae.add(name)
            state.hits[name + "_load"] += 1
        else:
            state.hits[name + "_reuse"] += 1
        if name == "decoder":
            state.hits["decoder_nz"] = self._decoder_nz
        with timed(state, name + "_active"):
            yield

    def _release_stage_cache(self):
        if getattr(self, "_resident", False) and self._dlo_component_cache is not None:
            self._dlo_component_cache.release_if_needed()
        else:
            super()._release_stage_cache()

    def _build_denoise_inputs(self, **kwargs):
        if (self._sp8 and kwargs.get("pad_seq_len") is None and not kwargs.get("guide_blocks")
                and kwargs.get("keep_steps") is None and not kwargs.get("refine")):
            kwargs["pad_seq_len"] = aligned_length(kwargs)
        inputs = super()._build_denoise_inputs(**kwargs)
        state = REQUEST.get()
        if self._resident and state is not None:
            with timed(state, "adaln_prefill"):
                prefill(self.transformer, inputs, state)
        return inputs


class _Ascend950Pipeline(CompatiblePipeline):
    """Base Ascend 950 DT MiniMax-H3 pipeline using xGen 950DT Triton + Ascend C kernels."""

    _xgen_950_quant_int8: bool = True
    _xgen_950_pack_nz: bool = False

    def __init__(self, *, od_config, prefix=""):
        super().__init__(od_config=od_config, prefix=prefix)
        ref = getattr(self, "transformers_ref", None)
        mode = getattr(self._transformer_cls, "_xgen_950_mode", "step1")
        if self._sp8 and ref is not None and ref is not self.transformer:
            accelerate_blocks_950(ref, mode)
        res_mode = (
            enable_residency_950(self, quant_int8=self._xgen_950_quant_int8)
            if (self._sp8 and isinstance(self.transformer, self._transformer_cls))
            else False
        )
        self._resident_mode_950 = res_mode  # "direct" | "dlo" | False
        self._resident = res_mode == "dlo"
        self._loaded_vae = set()
        self._decoder_nz = 0
        logger.info(
            "xGen 950DT H3 profile=%s resident_mode=%s partition=%s quant_int8=%s pack_nz=%s",
            self.profile, self._resident_mode_950, self.partition,
            self._xgen_950_quant_int8, self._use_pack_nz_950(),
        )

    def _use_pack_nz_950(self) -> bool:
        env = os.environ.get("XGEN_OMNI_950_PACK_NZ", "").strip()
        if env in ("0", "1"):
            return env == "1"
        return bool(self._xgen_950_pack_nz)

    @staticmethod
    def _apply_default_ref_resize_mode(sampling_params):
        """Align default ref-image resize mode to standalone 'max' (short edge <= 2048).

        No-op for <=2K references (rain 1344x768, bicycle 2560x1440); prevents 12-22 MP raw
        photos from exploding sequence length when callers omit ``reference_resize_mode``.
        Explicit caller overrides and ``XGEN_OMNI_REF_RESIZE_MODE=none`` are always honored.
        """
        mode = os.environ.get("XGEN_OMNI_REF_RESIZE_MODE", "max").strip().lower()
        if mode not in ("max", "match", "diffusers") or sampling_params is None:
            return
        extra = getattr(sampling_params, "extra_args", None)
        if extra is None:
            try:
                sampling_params.extra_args = {"reference_resize_mode": mode}
            except Exception:
                return
        elif isinstance(extra, dict) and extra.get("reference_resize_mode") is None:
            if "reference_resize_mode" not in extra:
                updated = dict(extra)
                updated["reference_resize_mode"] = mode
                try:
                    sampling_params.extra_args = updated
                except Exception:
                    extra["reference_resize_mode"] = mode
        else:
            return
        state = REQUEST.get()
        if state is not None:
            state.hits["ref_resize_mode_default"] += 1

    def forward(self, request):
        with self._trace("forward"):
            if self._resident_mode_950 == "direct" and self.transformer is not None:
                offload_adaln_once_950(self.transformer, REQUEST.get())
            self._apply_default_ref_resize_mode(getattr(request, "sampling_params", None))
            return super(CompatiblePipeline, self).forward(request)

    def prepare_encode(self, state, **kwargs):
        with self._trace("encode"):
            if self._resident_mode_950 == "direct" and self.transformer is not None:
                offload_adaln_once_950(self.transformer, REQUEST.get())
            self._apply_default_ref_resize_mode(getattr(state, "sampling", None))
            return super(CompatiblePipeline, self).prepare_encode(state, **kwargs)

    @contextmanager
    def _resident_dit_layers_on_device(self, *, enabled=True):
        state = REQUEST.get()
        if not self._resident or not enabled or state is None:
            with super()._resident_dit_layers_on_device(enabled=enabled):
                yield
            return
        controller = self._dlo_residency_controller
        group = controller._resident_layer_group
        copy = not group._gpu_buffers
        with timed(state, "dit_load"):
            controller.load_resident_layers()
        try:
            if copy:
                state.hits["dit_upload_bytes"] += sum(t.nbytes for g in group._gpu_buffers for t in g.values())
            else:
                state.hits["dit_reuse"] += 1
            if self._xgen_950_quant_int8 and self._use_pack_nz_950():
                with timed(state, "dit_nz"), internal_format():
                    for block in self.transformer.blocks:
                        pack_block(block, self.device, state)
            cache = self.transformer.adaln_cache
            hits, misses = cache.hits, cache.misses
            yield
            state.hits["adaln_hits"] += cache.hits - hits
            state.hits["adaln_misses"] += cache.misses - misses
        finally:
            with timed(state, "dit_release"):
                controller.offload_resident_layers()

    @contextmanager
    def _component_on_device(self, component):
        state = REQUEST.get()
        video = self.video_vae
        if component is self.audio_vae:
            name = "audio"
        elif video is not None and (component is video or component is video.encoder_component):
            name = "encoder"
        elif video is not None and component is video.decoder_component:
            name = "decoder"
        else:
            name = None
        if not self._resident or name is None or state is None:
            with super()._component_on_device(component):
                yield
            return
        if name not in self._loaded_vae:
            with timed(state, name + "_load"):
                # Ascend 950 DT FP16/BF16 F.linear rejects FRACTAL_NZ (format 29);
                # keep ViT VAE decoder weights in native ND layout (matches x_diffusers).
                if name == "encoder":
                    video.encoder_component.load_to_device()
                else:
                    component.load_to_device()
            self._loaded_vae.add(name)
            state.hits[name + "_load"] += 1
        else:
            state.hits[name + "_reuse"] += 1
        with timed(state, name + "_active"):
            yield

    def _release_stage_cache(self):
        if getattr(self, "_resident", False) and self._dlo_component_cache is not None:
            self._dlo_component_cache.release_if_needed()
        else:
            super()._release_stage_cache()

    def _build_denoise_inputs(self, **kwargs):
        if (self._sp8 and kwargs.get("pad_seq_len") is None and not kwargs.get("guide_blocks")
                and kwargs.get("keep_steps") is None and not kwargs.get("refine")):
            kwargs["pad_seq_len"] = aligned_length(kwargs)
        inputs = super()._build_denoise_inputs(**kwargs)
        state = REQUEST.get()
        if self._resident_mode_950 == "direct" and state is not None:
            offload_adaln_once_950(self.transformer, state)
            if self._xgen_950_quant_int8 and self._use_pack_nz_950():
                pack_direct_950_once(self.transformer, self.device, state)
            with timed(state, "adaln_prefill"):
                prefill(self.transformer, inputs, state)
        elif self._resident and state is not None:
            with timed(state, "adaln_prefill"):
                prefill(self.transformer, inputs, state)
        return inputs


class Ascend950BasePipeline(_Ascend950Pipeline):
    """Ascend 950 DT S0_base: keeps Omni BF16 DiT calculation precision + xGen 950DT lossless acceleration."""

    profile = "950_s0_base"
    _transformer_cls = XGen950BaseDiT
    _xgen_950_quant_int8 = False
    _xgen_950_pack_nz = False


class Ascend950Step1Pipeline(_Ascend950Pipeline):
    """Ascend 950 DT Step1_adaln_int8: INT8 GEMM + HiF8 M4.3 fused FA + 950DT Triton fusions."""

    profile = "950_step1"
    _transformer_cls = XGen950Step1DiT
    _xgen_950_quant_int8 = True
    _xgen_950_pack_nz = True


class Ascend950Step5a3Pipeline(_Ascend950Pipeline):
    """Ascend 950 DT Step5a3_adaln_int8: Step1 + INT8 NZ + HiF8 M4.3 BSA (sp=0.70, skip=2, end=16)."""

    profile = "950_step5a3"
    _transformer_cls = XGen950Step5a3DiT
    _xgen_950_quant_int8 = True
    _xgen_950_pack_nz = True
