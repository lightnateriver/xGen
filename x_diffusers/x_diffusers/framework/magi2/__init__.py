# SPDX-License-Identifier: Apache-2.0
"""Isolated native MAGI-2 Preview implementation for xGen (Ascend 950 DT)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "MAGI2_GENERATION_CONFIG": (".configuration", "MAGI2_GENERATION_CONFIG"),
    "MAGI2_PREVIEW_CONFIG": (".configuration", "MAGI2_PREVIEW_CONFIG"),
    "Magi2GenerationConfig": (".configuration", "Magi2GenerationConfig"),
    "Magi2MHCConfig": (".configuration", "Magi2MHCConfig"),
    "Magi2MoEConfig": (".configuration", "Magi2MoEConfig"),
    "Magi2PreviewConfig": (".configuration", "Magi2PreviewConfig"),
    "Magi2RuntimeConfig": (".configuration", "Magi2RuntimeConfig"),
    "Magi2PreviewPipeline": (".pipeline", "Magi2PreviewPipeline"),
    "init_magi2_env": (".runtime_950", "init_magi2_env"),
    "is_ascend_950": (".runtime_950", "is_ascend_950"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
