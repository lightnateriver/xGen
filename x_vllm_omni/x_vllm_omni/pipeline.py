"""MiniMax-H3 adapters for vLLM-Omni v0.35.0rc1. The engine owns all ranks."""
from contextlib import contextmanager
import json
import logging
import time

import torch.distributed as dist
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence, minimax_h3_packed_sequence_ref2va_blocks,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    MiniMaxH3Pipeline,
    get_minimax_h3_post_process_func as get_minimax_h3_post_process_func,
)

from .dit import REQUEST, RequestState, XGenDiT, accelerate_blocks
from .vae import install_vae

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
    return (length + 4095) // 4096 * 4096 if 4096 <= length <= 262144 else None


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
            install_vae(self.video_vae, fast=self.profile == "performance")

    @contextmanager
    def _trace(self, phase):
        if REQUEST.get() is not None:
            yield
            return
        state = RequestState()
        token = REQUEST.set(state)
        start = time.monotonic()
        try:
            yield
        finally:
            REQUEST.reset(token)
            logger.info("XGEN_H3 %s", json.dumps({
                "rank": dist.get_rank() if dist.is_initialized() else 0, "profile": self.profile,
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

    def _build_denoise_inputs(self, **kwargs):
        if (self._sp8 and kwargs.get("pad_seq_len") is None and not kwargs.get("guide_blocks")
                and kwargs.get("keep_steps") is None and not kwargs.get("refine")):
            kwargs["pad_seq_len"] = aligned_length(kwargs)
        return super()._build_denoise_inputs(**kwargs)
