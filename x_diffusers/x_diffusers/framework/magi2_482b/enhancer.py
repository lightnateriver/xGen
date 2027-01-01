# Adapted for xGen from SandAI-org/MAGI-2.
# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Prompt enhancement (PE) for MAGI-2 482B inference.

Rewrites a short user prompt into the dense structured caption the video model
expects. T2V and I2V use different caption templates / JSON schemas; both render
the model JSON to readable Markdown via ``pe_markdown``.

Supports ANY third-party OpenAI-compatible LLM/VLM API via environment variables
(``MAGI2_PE_API_KEY``, ``MAGI2_PE_BASE_URL``, ``MAGI2_PE_MODEL``,
``MAGI2_PE_RESPONSE_MODE``, ``MAGI2_PE_TIMEOUT``) or explicit ``PEConfig`` / CLI
overrides. In ``auto`` response mode, strict ``json_schema`` is attempted first
and gracefully falls back to ``json_object`` / raw JSON extraction for providers
that do not implement OpenAI structured ``json_schema``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from .pe_markdown import render_markdown
from .pe_schemas import I2V_RESPONSE_SCHEMA, T2V_RESPONSE_SCHEMA

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

API_KEY_ENV = "MAGI2_PE_API_KEY"
BASE_URL_ENV = "MAGI2_PE_BASE_URL"
MODEL_ENV = "MAGI2_PE_MODEL"
RESPONSE_MODE_ENV = "MAGI2_PE_RESPONSE_MODE"
TIMEOUT_ENV = "MAGI2_PE_TIMEOUT"

DEFAULT_MODEL = "gemini-3.1-pro-preview"
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_RESPONSE_MODE = "auto"
PE_RESPONSE_MODES = ("auto", "json_schema", "json_object", "none")
MAX_OUTPUT_TOKENS = 16384


@dataclass(frozen=True)
class PEConfig:
    """Third-party OpenAI-compatible PE endpoint settings."""

    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None
    response_mode: Optional[str] = None
    timeout: Optional[float] = None
    max_output_tokens: int = MAX_OUTPUT_TOKENS

    def resolved(self) -> "PEConfig":
        api_key = self.api_key if self.api_key is not None else os.environ.get(API_KEY_ENV)
        base_url = self.base_url or os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL
        model = self.model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL
        mode = (self.response_mode or os.environ.get(RESPONSE_MODE_ENV) or DEFAULT_RESPONSE_MODE).lower()
        if mode not in PE_RESPONSE_MODES:
            raise ValueError(f"Unsupported PE response_mode {mode!r}; expected {PE_RESPONSE_MODES}")
        timeout_env = os.environ.get(TIMEOUT_ENV)
        timeout = float(self.timeout if self.timeout is not None else (timeout_env if timeout_env else 180.0))
        return PEConfig(
            api_key=api_key,
            base_url=base_url,
            model=model,
            response_mode=mode,
            timeout=timeout,
            max_output_tokens=self.max_output_tokens,
        )


@dataclass(frozen=True)
class TaskSpec:
    """Per-task PE configuration (template + response schema)."""

    name: str  # "t2v" | "i2v"
    template_path: Path
    response_schema_name: str
    response_schema: dict[str, Any]
    required_top_level_keys: tuple[str, ...]


T2V_TASK = TaskSpec(
    name="t2v",
    template_path=PROMPT_DIR / "t2v.md",
    response_schema_name="T2VEnhanceResult",
    response_schema=T2V_RESPONSE_SCHEMA,
    required_top_level_keys=("global_layer", "dynamic_layer"),
)

I2V_TASK = TaskSpec(
    name="i2v",
    template_path=PROMPT_DIR / "i2v.md",
    response_schema_name="I2VEnhanceResult",
    response_schema=I2V_RESPONSE_SCHEMA,
    required_top_level_keys=(
        "global_caption",
        "reference_bank",
        "shot_timeline",
        "audio_event_timeline",
        "visible_text",
        "generation_requirements",
    ),
)


def to_image_url(image: str | Image.Image) -> str:
    """Turn a PIL image or local path into a data URL; pass http(s)/data URLs through."""
    if isinstance(image, str):
        if image.startswith(("http://", "https://", "data:")):
            return image
        path = Path(image).expanduser()
        mime = {
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(path.suffix.lower(), "image/jpeg")
        data = path.read_bytes()
    else:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        mime, data = "image/jpeg", buffer.getvalue()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def extract_json_text(raw: str) -> str:
    """Strip optional Markdown code fences or leading/trailing prose around a JSON object."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1].strip()
    return text


class LLMClient(ABC):
    """LLM transport used by :class:`PromptEnhancer`.

    Implement :meth:`chat_completion` for your provider. ``messages`` follow the
    OpenAI chat format (``role`` + ``content``); ``kwargs`` may include
    ``model``, ``max_tokens``, and ``response_format``.
    """

    @abstractmethod
    def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    """OpenAI-compatible client supporting any third-party or self-hosted endpoint."""

    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL, timeout: float = 180.0):
        import openai

        self.base_url = base_url
        self.timeout = timeout
        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        response = self.client.chat.completions.create(messages=messages, **kwargs)
        return response.choices[0].message.content or ""


def _is_unsupported_response_format_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = ("response_format", "json_schema", "structured output", "unsupported", "invalid_request", "400")
    return any(m in msg for m in markers)


class PromptEnhancer:
    """Run the T2V / I2V PE pipeline against any :class:`LLMClient`."""

    def __init__(
        self,
        client: LLMClient,
        model: str = DEFAULT_MODEL,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        response_mode: str = DEFAULT_RESPONSE_MODE,
    ):
        if response_mode not in PE_RESPONSE_MODES:
            raise ValueError(f"Unsupported response_mode {response_mode!r}; expected {PE_RESPONSE_MODES}")
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.response_mode = response_mode

    def _call_with_mode(self, messages: list[dict[str, Any]], task: TaskSpec) -> str:
        base_kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
        }
        schema_fmt = {
            "type": "json_schema",
            "json_schema": {
                "name": task.response_schema_name,
                "schema": task.response_schema,
                "strict": True,
            },
        }
        if self.response_mode == "json_schema":
            return self.client.chat_completion(messages=messages, response_format=schema_fmt, **base_kwargs)
        if self.response_mode == "json_object":
            return self.client.chat_completion(
                messages=messages, response_format={"type": "json_object"}, **base_kwargs
            )
        if self.response_mode == "none":
            return self.client.chat_completion(messages=messages, **base_kwargs)

        # auto: try strict json_schema -> json_object -> plain text JSON
        for fmt in (schema_fmt, {"type": "json_object"}, None):
            kwargs = dict(base_kwargs)
            if fmt is not None:
                kwargs["response_format"] = fmt
            try:
                return self.client.chat_completion(messages=messages, **kwargs)
            except Exception as exc:
                if fmt is None or not _is_unsupported_response_format_error(exc):
                    raise
                warnings.warn(f"PE endpoint rejected response_format={fmt['type']}; falling back ({exc})")
        raise RuntimeError("Unreachable PE fallback state")

    def enhance(self, prompt: str, image: Optional[str | Image.Image] = None) -> str:
        task = I2V_TASK if image is not None else T2V_TASK
        pe_prompt = (
            task.template_path.read_text(encoding="utf-8")
            .replace("{user_input_text}", prompt)
            .replace("{variation_seed}", "")
        )

        user_content: list[dict[str, Any]] = [{"type": "text", "text": pe_prompt}]
        if image is not None:
            user_content.append(
                {"type": "image_url", "image_url": {"url": to_image_url(image)}}
            )

        result_text = self._call_with_mode([{"role": "user", "content": user_content}], task)
        json_text = extract_json_text(result_text)

        try:
            pe_result = json.loads(json_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse {task.name} PE JSON: {exc}, response: {result_text}"
            ) from exc
        if not isinstance(pe_result, dict):
            raise ValueError(f"{task.name} PE response must be a JSON object")
        missing = [key for key in task.required_top_level_keys if key not in pe_result]
        if missing:
            raise ValueError(
                f"{task.name} PE response missing required fields {missing}: {result_text}"
            )

        return render_markdown(pe_result)


_default_enhancer: Optional[PromptEnhancer] = None
_default_enhancer_key: Optional[tuple] = None


def reset_default_enhancer() -> None:
    """Clear the cached default PromptEnhancer (useful in tests or after env updates)."""
    global _default_enhancer, _default_enhancer_key
    _default_enhancer = None
    _default_enhancer_key = None


def enhance_prompt(
    prompt: str,
    image: Optional[str | Image.Image] = None,
    *,
    pe_config: Optional[PEConfig] = None,
    client: Optional[LLMClient] = None,
) -> str:
    """Enhance a prompt; I2V when ``image`` is set, otherwise T2V.

    Supports any third-party OpenAI-compatible API via ``pe_config`` or environment variables
    (``MAGI2_PE_API_KEY``, ``MAGI2_PE_BASE_URL``, ``MAGI2_PE_MODEL``, ``MAGI2_PE_RESPONSE_MODE``).
    Returns ``prompt`` unchanged, with a warning, when no API key and no custom ``client`` is set.
    """
    global _default_enhancer, _default_enhancer_key
    cfg = (pe_config or PEConfig()).resolved()
    if client is not None:
        enhancer = PromptEnhancer(
            client,
            model=cfg.model or DEFAULT_MODEL,
            max_output_tokens=cfg.max_output_tokens,
            response_mode=cfg.response_mode or DEFAULT_RESPONSE_MODE,
        )
        return enhancer.enhance(prompt, image)

    if not cfg.api_key:
        warnings.warn(f"{API_KEY_ENV} is not set: prompt enhancement is skipped and the prompt is used as given")
        return prompt

    key = (cfg.api_key, cfg.base_url, cfg.model, cfg.response_mode, cfg.timeout, cfg.max_output_tokens)
    if _default_enhancer is None or _default_enhancer_key != key:
        oa_client = OpenAICompatibleClient(cfg.api_key, cfg.base_url or DEFAULT_BASE_URL, timeout=cfg.timeout or 180.0)
        _default_enhancer = PromptEnhancer(
            oa_client,
            model=cfg.model or DEFAULT_MODEL,
            max_output_tokens=cfg.max_output_tokens,
            response_mode=cfg.response_mode or DEFAULT_RESPONSE_MODE,
        )
        _default_enhancer_key = key
    return _default_enhancer.enhance(prompt, image)
