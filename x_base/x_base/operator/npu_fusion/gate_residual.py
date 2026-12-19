"""Indexed residual update using the installed Ascend operators."""
from . import loader


def library_path():
    return loader.library_path("gate")


def gate_residual(residual, branch, gate_table, indices, *, tile=5376, blocks=None):
    return loader.backend().gate_residual(residual, branch, gate_table, indices, tile=tile, blocks=blocks)
