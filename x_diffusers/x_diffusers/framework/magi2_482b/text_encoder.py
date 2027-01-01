# Adapted for xGen from SandAI-org/MAGI-2 @ 7d76568. See docs/MAGI2-482B.md for changes.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE in this package.

"""Joint prompt / reference encoder: Qwen3.5-27B reads the reference images and videos and the prompt in one chat
message, and the DiT is conditioned on the hidden states (two layers below the top) of the prompt part.

The message is

    <rules> "ref_1 / figure_1: " <image> "\n" "ref_2 / video_1: " <video> "\n" "ref_3 / audio_1: [音频素材]\n" ...
    "User Prompt:\n" <prompt>

and the features are those of the tokens from the prompt on (the "suffix"). Audio has no Qwen input: its slot is a
text placeholder, the waveform reaches the DiT through the audio VAE.
"""

from __future__ import annotations

import math
import subprocess
import time
from typing import Any

import torch
import torch.distributed as dist
from PIL import Image

from . import parallel

from .references import (
    FFMPEG,
    MAX_REFERENCE_SECONDS,
    load_image,
    media_seconds,
    video_size,
)

# The conditioning text format, verbatim: changing (or translating) it changes the features.
RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
# Qwen samples reference videos at 2 fps, at most 768 frames.
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
TRANSFORMERS_VERSION = "5.17.0"
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # hidden_states[-3] of the 64 decoder layers
FEATURE_DIM = 5120


def _size_value(size, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor) -> tuple[list[Image.Image], float]:
    """The first 30 s of ``path`` sampled at up to 2 fps, at the size Qwen's own resize gives it."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"cannot find the duration of {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    command = [
        FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1",
        "-t", f"{MAX_REFERENCE_SECONDS:g}", "-i", str(path), "-map", "0:V:0", "-an", "-sn",
        "-vf", f"fps={fps:.10f},scale={width}:{height}:flags=lanczos", "-frames:v", str(max_frames),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ]  # fmt: skip
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode the Qwen frames of {path}")
    frames = [Image.frombytes("RGB", (width, height), stdout[i : i + frame_bytes]) for i in range(0, len(stdout), frame_bytes)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


def _find(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


class JointTextEncoder:
    """Qwen3.5 features of the prompt, read with the reference media in context.

    Memory / parallel modes:
    - ``offload=False, layer_offload=False``: resident on ``device``.
    - ``offload=True, layer_offload=False``: whole-model host offload between calls.
    - ``layer_offload=True``: keep all 64 decoder layers on host and stream one layer at a time to
      ``device`` during :meth:`encode` (~4-6 GiB peak HBM on 910B3, ~100x faster than CPU).
    - ``tp_parallel=True`` (when ``world_size > 1`` and ``world_size`` divides 16/24/48/17408):
      shard all 64 decoder layers across all ranks (~6.75 GiB/rank on 8x910B3) and data-parallel
      multi-image vision encoding across ranks, then offload back to host before DiT denoising.
    """

    def __init__(
        self,
        model_path: str,
        device: torch.device | str,
        offload: bool = True,
        layer_offload: bool = False,
        tp_parallel: bool = False,
    ) -> None:
        import transformers
        from transformers import AutoProcessor, Qwen3_5Model

        # Other versions run without error but build different inputs (chat template, video sampling), so the
        # features, and with them the generations, quietly change.
        if transformers.__version__ != TRANSFORMERS_VERSION:
            raise RuntimeError(
                f"the text encoder needs transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}"
            )
        dev = torch.device(device)
        self.device = device
        ws = parallel.world_size()
        self.tp_size = ws if (tp_parallel and ws > 1 and dev.type != "cpu" and 16 % ws == 0 and 24 % ws == 0) else 1
        self.tp_rank = parallel.rank() if self.tp_size > 1 else 0
        # In TP8 mode each rank holds only ~6.75 GiB of decoder weights (+~1.5 GiB shared),
        # so whole-model offload (0.3s H2D before encode, freed right after) beats layer-by-layer streaming!
        if self.tp_size > 1:
            self.layer_offload = False
            self.offload = True
        else:
            self.layer_offload = bool(layer_offload and dev.type != "cpu")
            self.offload = bool(offload and not self.layer_offload and dev.type != "cpu")
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = Qwen3_5Model.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        text = self.model.config.text_config
        if text.num_hidden_layers != 64 or text.hidden_size != FEATURE_DIM:
            raise ValueError("the text encoder must be Qwen3.5-27B: 64 decoder layers of width 5120")
        self.model = self.model.eval().requires_grad_(False)
        self._tp_hooks: list[Any] = []
        if self.tp_size > 1:
            self._apply_tp_sharding()
        # Moving to the device keeps these host tensors, so offloading only has to point the module back at them.
        self._host = {name: t.data for name, t in self._tensors()}
        if not self.offload and not self.layer_offload:
            self.model.to(device)

    def _apply_tp_sharding(self) -> None:
        """Shard Qwen3.5-27B's 64 decoder layers (GatedDeltaNet, Full GQA Attention, MLP) cleanly across TP ranks."""
        ws, r = self.tp_size, self.tp_rank
        lm = getattr(self.model, "language_model", self.model)
        layers = getattr(lm, "layers", [])

        def _all_reduce_hook(_mod, _args, output):
            if isinstance(output, tuple):
                dist.all_reduce(output[0])
                return output
            dist.all_reduce(output)
            return output

        for layer in layers:
            # 1. MLP (gate_proj/up_proj col-parallel, down_proj row-parallel + all_reduce)
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                inter = mlp.intermediate_size
                local_inter = inter // ws
                s, e = r * local_inter, (r + 1) * local_inter
                mlp.gate_proj.weight = torch.nn.Parameter(mlp.gate_proj.weight.data[s:e].contiguous(), requires_grad=False)
                mlp.up_proj.weight = torch.nn.Parameter(mlp.up_proj.weight.data[s:e].contiguous(), requires_grad=False)
                mlp.down_proj.weight = torch.nn.Parameter(mlp.down_proj.weight.data[:, s:e].contiguous(), requires_grad=False)
                mlp.gate_proj.out_features = local_inter
                mlp.up_proj.out_features = local_inter
                mlp.down_proj.in_features = local_inter
                mlp.intermediate_size = local_inter
                self._tp_hooks.append(mlp.down_proj.register_forward_hook(_all_reduce_hook))

            # 2. Full Attention (24 Q heads -> 24/ws, 4 KV heads -> replicated across ws/4 ranks)
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                hd = attn.head_dim
                total_q_heads = attn.q_proj.out_features // (hd * 2)
                total_kv_heads = attn.k_proj.out_features // hd
                local_q_heads = total_q_heads // ws
                qs, qe = r * local_q_heads * (hd * 2), (r + 1) * local_q_heads * (hd * 2)
                os_, oe = r * local_q_heads * hd, (r + 1) * local_q_heads * hd
                if total_kv_heads >= ws:
                    local_kv_heads = total_kv_heads // ws
                    kvs, kve = r * local_kv_heads * hd, (r + 1) * local_kv_heads * hd
                else:
                    # e.g. 4 KV heads on TP8 -> 2 ranks share each KV head (1 KV head / rank)
                    local_kv_heads = 1
                    kv_idx = r // (ws // total_kv_heads)
                    kvs, kve = kv_idx * hd, (kv_idx + 1) * hd
                attn.q_proj.weight = torch.nn.Parameter(attn.q_proj.weight.data[qs:qe].contiguous(), requires_grad=False)
                attn.k_proj.weight = torch.nn.Parameter(attn.k_proj.weight.data[kvs:kve].contiguous(), requires_grad=False)
                attn.v_proj.weight = torch.nn.Parameter(attn.v_proj.weight.data[kvs:kve].contiguous(), requires_grad=False)
                attn.o_proj.weight = torch.nn.Parameter(attn.o_proj.weight.data[:, os_:oe].contiguous(), requires_grad=False)
                attn.q_proj.out_features = qe - qs
                attn.k_proj.out_features = kve - kvs
                attn.v_proj.out_features = kve - kvs
                attn.o_proj.in_features = oe - os_
                attn.num_key_value_groups = local_q_heads // local_kv_heads
                self._tp_hooks.append(attn.o_proj.register_forward_hook(_all_reduce_hook))

            # 3. GatedDeltaNet linear_attention (16 K heads -> 16/ws, 48 V heads -> 48/ws)
            lin = getattr(layer, "linear_attn", None)
            if lin is not None:
                lk = lin.num_k_heads // ws
                lv = lin.num_v_heads // ws
                hk, hv = lin.head_k_dim, lin.head_v_dim
                kd_all, vd_all = lin.key_dim, lin.value_dim
                lkd, lvd = lk * hk, lv * hv
                ks, ke = r * lkd, (r + 1) * lkd
                vs, ve = r * lvd, (r + 1) * lvd
                vh_s, vh_e = r * lv, (r + 1) * lv

                def _slice_qkv(w: torch.Tensor) -> torch.Tensor:
                    q_part = w[ks:ke]
                    k_part = w[kd_all + ks : kd_all + ke]
                    v_part = w[2 * kd_all + vs : 2 * kd_all + ve]
                    return torch.cat([q_part, k_part, v_part], dim=0).contiguous()

                lin.in_proj_qkv.weight = torch.nn.Parameter(_slice_qkv(lin.in_proj_qkv.weight.data), requires_grad=False)
                lin.conv1d.weight = torch.nn.Parameter(_slice_qkv(lin.conv1d.weight.data), requires_grad=False)
                lin.in_proj_z.weight = torch.nn.Parameter(lin.in_proj_z.weight.data[vs:ve].contiguous(), requires_grad=False)
                lin.in_proj_b.weight = torch.nn.Parameter(lin.in_proj_b.weight.data[vh_s:vh_e].contiguous(), requires_grad=False)
                lin.in_proj_a.weight = torch.nn.Parameter(lin.in_proj_a.weight.data[vh_s:vh_e].contiguous(), requires_grad=False)
                lin.dt_bias = torch.nn.Parameter(lin.dt_bias.data[vh_s:vh_e].contiguous(), requires_grad=False)
                lin.A_log = torch.nn.Parameter(lin.A_log.data[vh_s:vh_e].contiguous(), requires_grad=False)
                lin.out_proj.weight = torch.nn.Parameter(lin.out_proj.weight.data[:, vs:ve].contiguous(), requires_grad=False)

                lin.num_k_heads = lk
                lin.num_v_heads = lv
                lin.key_dim = lkd
                lin.value_dim = lvd
                lin.conv_dim = 2 * lkd + lvd
                lin.in_proj_qkv.out_features = lin.conv_dim
                lin.conv1d.in_channels = lin.conv_dim
                lin.conv1d.out_channels = lin.conv_dim
                lin.conv1d.groups = lin.conv_dim
                lin.in_proj_z.out_features = lvd
                lin.in_proj_b.out_features = lv
                lin.in_proj_a.out_features = lv
                lin.out_proj.in_features = lvd
                self._tp_hooks.append(lin.out_proj.register_forward_hook(_all_reduce_hook))

    def _tensors(self):
        return [*self.model.named_parameters(), *self.model.named_buffers()]

    def _to_host(self) -> None:
        for name, t in self._tensors():
            t.data = self._host[name]
        if torch.device(self.device).type != "cpu":
            torch.get_device_module(self.device).empty_cache()

    def _decoder_layers(self) -> list[tuple[str, torch.nn.Module]]:
        lm = getattr(self.model, "language_model", self.model)
        layers = getattr(lm, "layers", None)
        if layers is None:
            return []
        prefix = "language_model.layers" if lm is not self.model else "layers"
        return [(f"{prefix}.{idx}", layer) for idx, layer in enumerate(layers)]

    def _install_layer_offload_hooks(self) -> list[Any]:
        """Stage non-layer submodules on device and stream each decoder layer one-by-one."""
        named_layers = self._decoder_layers()
        if not named_layers:
            self.model.to(self.device)
            return []
        layer_tensor_ids: set[int] = set()
        layer_entries: list[tuple[torch.nn.Module, list[tuple[str, torch.Tensor]]]] = []
        for prefix, layer in named_layers:
            entries = [
                (f"{prefix}.{name}", tensor)
                for name, tensor in [*layer.named_parameters(), *layer.named_buffers()]
                if f"{prefix}.{name}" in self._host
            ]
            for _, tensor in entries:
                layer_tensor_ids.add(id(tensor))
            layer_entries.append((layer, entries))

        for name, tensor in self._tensors():
            if id(tensor) not in layer_tensor_ids:
                tensor.data = self._host[name].to(self.device)

        handles: list[Any] = []
        for layer, entries in layer_entries:
            def _pre(_mod, _args, _entries=entries):
                for full_name, tensor in _entries:
                    tensor.data = self._host[full_name].to(self.device)

            def _post(_mod, _args, _output, _entries=entries):
                for full_name, tensor in _entries:
                    tensor.data = self._host[full_name]

            handles.append(layer.register_forward_pre_hook(_pre))
            handles.append(layer.register_forward_hook(_post))
        return handles

    def _inputs(self, prompt: str, groups: list[dict]) -> tuple[dict, int]:
        """Processor tensors of the joint message and the index of the first prompt token."""
        from transformers.video_utils import VideoMetadata

        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            path = group[kind + "_path"]
            if kind == "image":
                content.append({"type": "image", "image": load_image(path)})
            elif kind == "video":
                frames, fps = _qwen_video_frames(path, self.processor)
                content.append({"type": "video", "video": frames})
                w, h = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=w,
                        height=h,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})
        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        # The chat template tokenizes "\n" + prompt together (BPE may merge them) and trims trailing whitespace; the
        # transformer expects the two tokenized apart, so the tail after the label is rebuilt.
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _embed(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Input embeddings and 3D positions, the vision tower run one image / video at a time (HF batches them all
        and keeps their features through every layer)."""
        model, ids = self.model, inputs["input_ids"]
        embeds = model.get_input_embeddings()(ids)
        for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
            if key not in inputs:
                continue
            grid_thw = inputs[f"{kind}_grid_thw"]
            slots = (
                (ids[0] == getattr(model.config, f"{kind}_token_id"))
                .nonzero()
                .squeeze(1)
                .split((grid_thw.prod(-1) // model.visual.spatial_merge_size**2).tolist())
            )
            items = list(zip(inputs[key].split(grid_thw.prod(-1).tolist()), grid_thw.split(1), slots))
            if self.tp_size > 1 and len(items) > 1:
                # Data-parallel multi-image / multi-video ViT encoding across TP ranks (e.g. 5 ref images in R2VA -> 5x faster!).
                local_feats: dict[int, torch.Tensor] = {}
                for idx, (pixels, grid, _at) in enumerate(items):
                    if idx % self.tp_size == self.tp_rank:
                        features = getattr(model, f"get_{kind}_features")(
                            pixels.to(self.device), grid, return_dict=True
                        )
                        local_feats[idx] = features.pooler_output[0].to(embeds.dtype).contiguous()
                for idx, (_pixels, _grid, at) in enumerate(items):
                    owner = idx % self.tp_size
                    buf = local_feats[idx] if self.tp_rank == owner else torch.empty(
                        (at.numel(), embeds.shape[-1]), dtype=embeds.dtype, device=self.device
                    )
                    dist.broadcast(buf, src=owner)
                    embeds[0, at] = buf
            else:
                for pixels, grid, at in items:
                    features = getattr(model, f"get_{kind}_features")(pixels.to(self.device), grid, return_dict=True)
                    embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
        positions = model.compute_3d_position_ids(
            input_ids=ids,
            inputs_embeds=embeds,
            image_grid_thw=inputs.get("image_grid_thw"),
            video_grid_thw=inputs.get("video_grid_thw"),
            attention_mask=inputs["attention_mask"],
            mm_token_type_ids=inputs["mm_token_type_ids"],
        )
        return embeds, positions

    @torch.inference_mode()
    def encode(self, prompt: str, groups: list[dict]) -> torch.Tensor:
        """[L, 5120] bf16 features of the prompt tokens (on the host)."""
        started = time.perf_counter()
        inputs, prompt_start = self._inputs(prompt, groups)
        inputs = {
            k: v if k.startswith("pixel_values") else v.to(self.device)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }
        handles: list[Any] = []
        use_layer_offload = self.layer_offload
        if not use_layer_offload and self.offload and torch.device(self.device).type != "cpu":
            free_b, _ = torch.get_device_module(self.device).mem_get_info(self.device)
            need_b = sum(t.nbytes for t in self._host.values()) + 4 * 2**30
            if free_b < need_b:
                use_layer_offload = True
        if use_layer_offload:
            handles = self._install_layer_offload_hooks()
        elif self.offload:
            self.model.to(self.device)
        try:
            embeds, positions = self._embed(inputs)
            result = self.model(
                inputs_embeds=embeds,
                position_ids=positions,
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_hidden_states=[FEATURE_LAYER],
            )
            feature = result.hidden_states[-3][0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)
        finally:
            for handle in handles:
                handle.remove()
            if self.layer_offload or self.offload:
                self._to_host()
        if not torch.isfinite(feature).all():
            raise ValueError("the text encoder returned nonfinite features")
        if parallel.is_main():
            print(
                f"[magi2] Qwen3.5-27B encoded {tuple(feature.shape)} in {time.perf_counter() - started:.2f}s "
                f"(device={self.device}, tp={self.tp_size}, layer_offload={self.layer_offload})",
                flush=True,
            )
        return feature
