"""Merge and quantize. Communication stays in the framework."""
from . import loader


def library_path():
    return loader.library_path("merge")


def merge_quant(back_recv, *, blocks=None):
    return loader.backend().merge_quant(back_recv, blocks=blocks)
