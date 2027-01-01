# Adapted for xGen from SandAI-org/MAGI-2 @ 7d76568. See docs/MAGI2-482B.md for changes.
# Copyright (c) 2025 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the LICENSE in this package.

"""Minimal logging helpers for MAGI-2 inference."""

import os

import torch
import torch.distributed as dist


def print_rank_0(message, *args, **kwargs):
    """Print only on rank 0 (or when not distributed)."""
    if dist.is_available() and dist.is_initialized():
        if dist.get_rank() != 0:
            return
    elif int(os.getenv("RANK", "0")) != 0:
        return
    print(message, *args, **kwargs)


def print_mem_info_rank_0(prefix: str, device: torch.device):
    if device.type != "cpu":
        backend = torch.get_device_module(device)
        alloc = backend.memory_allocated() / (1024**3)
        reserved = backend.memory_reserved() / (1024**3)
        print_rank_0(f"{prefix} {device.type} memory: {alloc:.1f} GiB allocated, {reserved:.1f} GiB reserved")
