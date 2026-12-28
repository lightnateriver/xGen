# SPDX-License-Identifier: Apache-2.0
"""Lightweight CPU/Device staging for MAGI-2 auxiliary components on Ascend 950 DT."""

from __future__ import annotations

import torch
import torch.nn as nn

from .runtime_950 import empty_device_cache


class Magi2StagedComponent(nn.Module):
    """Holds an auxiliary component on CPU and stages it to/from accelerator on demand."""

    def __init__(
        self,
        module: nn.Module,
        device: torch.device | str,
        *,
        resident: bool = False,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()
        self.module = module
        self.target_device = torch.device(device)
        self.resident = resident
        self.pin_memory = pin_memory
        self._on_device = False
        if self.resident and not isinstance(module, nn.Identity):
            self.load_to_device()

    def load_to_device(self) -> None:
        if self._on_device or isinstance(self.module, nn.Identity):
            return
        self.module.to(self.target_device)
        self._on_device = True

    def offload_to_cpu(self) -> None:
        if self.resident or not self._on_device or isinstance(self.module, nn.Identity):
            return
        self.module.to("cpu")
        self._on_device = False
        empty_device_cache()

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)
