"""Prepare the two-head H3 Laser input."""
from . import loader


def library_path():
    return loader.library_path("preprocess")


def preprocess(q, k, v, *, tile=64, blocks=None):
    return loader.backend().preprocess(q, k, v, tile=tile, blocks=blocks)
