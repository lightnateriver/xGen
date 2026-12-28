# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 SandAI. All Rights Reserved.
"""MAGI-2 Qwen3.5-27B prompt conditioning with isolated TP=4/8 sharding for 950 DT."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import skip_init

from .parallel import Magi2ParallelGroup

logger = logging.getLogger("xgen.magi2.conditioning")


def _strip_empty(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: v
            for k, v in ((k, _strip_empty(v)) for k, v in obj.items())
            if v is not None and v != [] and v != {}
        }
    if isinstance(obj, list):
        return [_strip_empty(v) for v in obj if v is not None]
    return obj


def _one_line(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).split())


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _pick(values: dict[str, Any], keys: Iterable[str]) -> list[tuple[str, Any]]:
    return [(k, values[k]) for k in keys if k in values and values[k] not in (None, [], {})]


def json_to_compact_markdown(raw_json: str | dict[str, Any]) -> str:
    """Convert MAGI structured prompt JSON into training-time compact markdown."""
    obj = json.loads(raw_json.strip()) if isinstance(raw_json, str) else raw_json
    obj = _strip_empty(obj)
    if not isinstance(obj, dict) or "global_layer" not in obj:
        return raw_json if isinstance(raw_json, str) else json.dumps(raw_json, ensure_ascii=False)

    global_layer = _as_dict(obj.get("global_layer"))
    dynamic_layer = _as_dict(obj.get("dynamic_layer"))
    reference_layer = obj.get("reference_layer", [])

    lines: list[str] = []
    context = _one_line(global_layer.get("context"))
    description = _one_line(global_layer.get("description"))
    if context or description:
        lines.append(f"context: {context}" if context else "context")
        if description:
            lines.append(description)

    aesthetics = _as_dict(global_layer.get("aesthetics"))
    aesthetic_parts = []
    for label, key in (("style", "style"), ("mood", "mood_atmosphere"), ("color", "color_scheme")):
        val = _one_line(aesthetics.get(key))
        if val:
            aesthetic_parts.append(f"{label}={val}")
    if aesthetic_parts:
        lines.append("aesthetics: " + "; ".join(aesthetic_parts))

    audio = _as_dict(global_layer.get("audio_baseline"))
    dialogue = _as_dict(audio.get("dialogue"))
    audio_parts = []
    language = _one_line(dialogue.get("language"))
    speakers = _as_list(dialogue.get("speaker_tags"))
    ambience = _one_line(audio.get("ambience"))
    if language:
        audio_parts.append(f"language={language}")
    if speakers:
        audio_parts.append("speakers=" + ",".join(map(_one_line, speakers)))
    if ambience:
        audio_parts.append(f"ambience={ambience}")
    if audio_parts:
        lines.append("audio: " + "; ".join(audio_parts))

    subjects = global_layer.get("alive_subjects_static")
    if isinstance(subjects, list) and subjects:
        lines.append("subjects:")
        for subject in subjects:
            if not isinstance(subject, dict):
                continue
            sid = _one_line(subject.get("subject_id"))
            desc = _one_line(subject.get("description"))
            pos = _one_line(subject.get("position"))
            ori = _one_line(subject.get("orientation"))
            attrs = [
                f"{k}={_one_line(v)}"
                for k, v in _pick(
                    _as_dict(subject.get("visual_attributes")),
                    ["gender", "age_group", "ethnicity", "clothing", "appearance_details"],
                )
                if _one_line(v)
            ]
            row = " - " + " | ".join(p for p in (sid, desc) if p)
            extra = "; ".join(p for p in (pos, ori) if p)
            if extra:
                row += f" ({extra})"
            if attrs:
                row += " :: " + "; ".join(attrs)
            lines.append(row)

    objects = global_layer.get("objects_static")
    if isinstance(objects, list) and objects:
        lines.append("objects:")
        for item in objects:
            if not isinstance(item, dict):
                continue
            oid = _one_line(item.get("object_id"))
            desc = _one_line(item.get("description"))
            sc = _one_line(item.get("shape_and_color"))
            pos = _one_line(item.get("position"))
            row = " - " + " | ".join(p for p in (oid, desc) if p)
            details = "; ".join(p for p in (sc, pos) if p)
            if details:
                row += " :: " + details
            lines.append(row)

    segments = dynamic_layer.get("timeline_segments")
    if isinstance(segments, list) and segments:
        lines.append("timeline:")
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            basic = _as_dict(seg.get("segment_basic_info"))
            ts = _one_line(basic.get("timestamp_range"))
            desc = _one_line(basic.get("segment_description"))
            head = f" - {ts}" if ts else " -"
            if desc:
                head += f" {desc}"
            lines.append(head.rstrip())
            for dl in _as_dict(seg.get("audio")).get("dialogue_lines", []) or []:
                if not isinstance(dl, dict):
                    continue
                speaker = _one_line(dl.get("speaker"))
                text = _one_line(dl.get("text"))
                dts = _one_line(dl.get("timestamp"))
                if text:
                    line = (f"   - dialogue {speaker}: " if speaker else "   - dialogue: ") + text
                    if dts:
                        line += f" ({dts})"
                    lines.append(line)
            for alive in seg.get("alive_subjects", []) or []:
                if not isinstance(alive, dict):
                    continue
                sid = _one_line(alive.get("subject_id"))
                act = _as_dict(alive.get("action"))
                parts = [
                    p
                    for p in (
                        _one_line(act.get("primary_action")),
                        _one_line(act.get("interaction")),
                        _one_line(act.get("facial_expression")),
                    )
                    if p
                ]
                if parts:
                    lines.append(f"   - action {sid}: " + "; ".join(parts))
            for item in seg.get("objects", []) or []:
                if not isinstance(item, dict):
                    continue
                oid = _one_line(item.get("object_id"))
                st = _as_dict(item.get("dynamic_state"))
                parts = [p for p in (_one_line(st.get("state_change")), _one_line(st.get("motion_detail"))) if p]
                if parts:
                    lines.append(f"   - objects {oid}: " + "; ".join(parts))

    if isinstance(reference_layer, list):
        lines.extend(str(line) for line in reference_layer if str(line).strip())
    return "\n".join(line for line in lines if line.strip())


def normalize_prompt(prompt: str) -> str:
    try:
        parsed = json.loads(prompt)
    except (json.JSONDecodeError, TypeError):
        return prompt
    if isinstance(parsed, (dict, list)):
        return json_to_compact_markdown(prompt)
    return prompt


# ---------------------------------------------------------------------------
# Isolated Tensor Parallelism for Qwen3.5-27B (TP=4 or TP=8 with KV replication)
# ---------------------------------------------------------------------------

_COLWISE = "colwise"
_ROWWISE = "rowwise"
_COLWISE_GATHER = "colwise_gather_output"
_SUPPORTED_STYLES = (_COLWISE, _ROWWISE, _COLWISE_GATHER)
_KV_PROJECTIONS = ("k_proj", "v_proj")


class _RowShardedLinear(nn.Linear):
    tp_group: Magi2ParallelGroup

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        out = F.linear(input_, self.weight)
        if self.tp_group.world_size > 1:
            dist.all_reduce(out, group=self.tp_group.group)
        if self.bias is not None:
            out = out + self.bias
        return out


class _GatherShardedLinear(nn.Linear):
    tp_group: Magi2ParallelGroup

    def forward(self, input_: torch.Tensor) -> torch.Tensor:
        local = F.linear(input_, self.weight, self.bias).contiguous()
        if self.tp_group.world_size == 1:
            return local
        gathered = [torch.empty_like(local) for _ in range(self.tp_group.world_size)]
        dist.all_gather(gathered, local, group=self.tp_group.group)
        return torch.cat(gathered, dim=-1)


def _shard_linear(src: nn.Linear, style: str, group: Magi2ParallelGroup) -> nn.Linear:
    tp_size, tp_rank = group.world_size, group.rank
    if style in (_COLWISE, _COLWISE_GATHER):
        cls = _GatherShardedLinear if style == _COLWISE_GATHER else nn.Linear
        in_f, out_f = src.in_features, src.out_features // tp_size
        part = slice(tp_rank * out_f, (tp_rank + 1) * out_f)
        weight, bias = src.weight[part], None if src.bias is None else src.bias[part]
    else:
        cls, in_f, out_f = _RowShardedLinear, src.in_features // tp_size, src.out_features
        part = slice(tp_rank * in_f, (tp_rank + 1) * in_f)
        weight, bias = src.weight[:, part], src.bias
    dst = skip_init(cls, in_f, out_f, bias=src.bias is not None, device=src.weight.device, dtype=src.weight.dtype)
    with torch.no_grad():
        dst.weight.copy_(weight)
        if bias is not None:
            dst.bias.copy_(bias)
    dst.requires_grad_(False)
    if isinstance(dst, (_RowShardedLinear, _GatherShardedLinear)):
        dst.tp_group = group
    return dst


def _replicate_kv_linear(src: nn.Linear, head_dim: int, num_kv_heads: int, group: Magi2ParallelGroup) -> nn.Linear:
    kv_index = group.rank * num_kv_heads // group.world_size
    part = slice(kv_index * head_dim, (kv_index + 1) * head_dim)
    dst = skip_init(
        nn.Linear, src.in_features, head_dim, bias=src.bias is not None, device=src.weight.device, dtype=src.weight.dtype
    )
    with torch.no_grad():
        dst.weight.copy_(src.weight[part])
        if src.bias is not None:
            dst.bias.copy_(src.bias[part])
    dst.requires_grad_(False)
    return dst


def shard_qwen35_text_encoder(
    model: nn.Module,
    group: Magi2ParallelGroup,
    *,
    replicate_kv: bool = True,
) -> nn.Module:
    """In-place TP sharding for Qwen3.5-27B (handles Gated DeltaNet & 4-KV-head GQA @ TP=8)."""
    tp_size = group.world_size
    if tp_size <= 1:
        return model
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("Text encoder has no Hugging Face config for TP sharding")
    text_cfg = cfg.get_text_config(decoder=True) if hasattr(cfg, "get_text_config") else cfg
    plan = getattr(text_cfg, "base_model_tp_plan", None) or getattr(cfg, "base_model_tp_plan", None)
    if not plan:
        plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
            "layers.*.self_attn.v_proj": "colwise",
            "layers.*.self_attn.o_proj": "rowwise",
            "layers.*.mlp.gate_proj": "colwise",
            "layers.*.mlp.up_proj": "colwise",
            "layers.*.mlp.down_proj": "rowwise",
        }
    plan = {p: s for p, s in plan.items() if not str(s).startswith("replicated")}
    num_heads = int(text_cfg.num_attention_heads)
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", None) or num_heads)
    head_dim = int(getattr(text_cfg, "head_dim", None) or text_cfg.hidden_size // num_heads)
    kv_replicated = (num_kv_heads % tp_size) != 0
    if kv_replicated and not (replicate_kv and tp_size % num_kv_heads == 0):
        raise ValueError(f"text_encoder_tp={tp_size} incompatible with num_kv_heads={num_kv_heads}")

    rules = [(re.compile(r"(?:^|\.)" + re.escape(p).replace(r"\*", r"\d+") + "$"), s) for p, s in plan.items()]
    targets: list[tuple[str, str]] = []
    for name, module in model.named_modules():
        if type(module) is not nn.Linear:
            continue
        for regex, style in rules:
            if regex.search(name):
                if style not in _SUPPORTED_STYLES:
                    raise NotImplementedError(f"Unsupported text-encoder TP style {style!r} at {name}")
                targets.append((name, style))
                break

    for name, style in targets:
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        src = getattr(parent, child_name)
        if kv_replicated and child_name in _KV_PROJECTIONS:
            setattr(parent, child_name, _replicate_kv_linear(src, head_dim, num_kv_heads, group))
            parent.num_key_value_groups = num_heads // tp_size
        else:
            setattr(parent, child_name, _shard_linear(src, style, group))

    logger.info("Sharded %s across text_encoder TP=%d (%d linears)", type(model).__name__, tp_size, len(targets))
    return model


class Magi2Qwen35TextEncoder(nn.Module):
    """Qwen3.5-27B text feature extractor for MAGI-2 Preview."""

    def __init__(
        self,
        model_path: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 7000,
        skip_layer: int = 2,
        local_files_only: bool = True,
        tp_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__()
        from tokenizers import Regex, pre_tokenizers
        from transformers import AutoTokenizer, Qwen3_5TextModel

        self.max_length = max_length
        self.skip_layer = skip_layer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            padding_side="right",
            local_files_only=local_files_only,
        )
        cjk_split = pre_tokenizers.Split(
            pattern=Regex(
                r"([\u1100-\u11ff\u2e80-\ua4cf\ua840-\uD7AF"
                r"\uF900-\uFAFF\uFE30-\uFE4F\uFF65-\uFFDC\U00020000-\U0002FFFF])"
            ),
            behavior="isolated",
        )
        original = self.tokenizer.backend_tokenizer.pre_tokenizer
        self.tokenizer.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk_split, original])

        self.text_model = Qwen3_5TextModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )
        self.text_model.eval().requires_grad_(False)
        if tp_group is not None and tp_group.world_size > 1:
            shard_qwen35_text_encoder(self.text_model, tp_group, replicate_kv=True)

    def _tokenize(self, prompt: str, *, offsets: bool = False):
        return self.tokenizer(
            [normalize_prompt(prompt)],
            return_tensors="pt",
            padding="longest",
            return_offsets_mapping=offsets,
            max_length=self.max_length,
            truncation=True,
        )

    def get_target_token_indices(self, prompt: str, target: str | None) -> list[int] | None:
        if not target:
            return None
        normalized = normalize_prompt(prompt)
        offsets = self._tokenize(prompt, offsets=True)["offset_mapping"][0]
        start = normalized.find(target)
        if start < 0:
            return None
        end = start + len(target)
        indices = []
        for idx, (ts, te) in enumerate(offsets.tolist()):
            if ts == 0 and te == 0 and idx != 0:
                continue
            if max(ts, start) < min(te, end):
                indices.append(idx)
        return indices

    def pool_figure_tokens(
        self,
        prompt: str,
        targets: list[str],
        text_features: torch.Tensor,
    ) -> torch.Tensor:
        embeddings = []
        for target in targets:
            indices = self.get_target_token_indices(prompt, target)
            if indices:
                embeddings.append(text_features[0, indices].mean(dim=0).clone())
            else:
                embeddings.append(text_features.new_zeros(text_features.shape[-1]))
        return torch.stack(embeddings)

    @torch.inference_mode()
    def encode(self, prompt: str) -> torch.Tensor:
        inputs = self._tokenize(prompt)
        device = next(self.text_model.parameters()).device
        inputs = inputs.to(device)
        outputs = self.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            output_hidden_states=True,
            return_dict=True,
        )
        if self.skip_layer == 0:
            return outputs.last_hidden_state
        return outputs.hidden_states[-(self.skip_layer + 1)]

    forward = encode
