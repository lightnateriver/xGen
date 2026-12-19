"""Keep the H3 rotary-dimension contract at the model boundary."""
from . import loader


def library_path():
    return loader.library_path("rope")


def partial_rope_pair(q, k, cos, sin, *, rotary_dim=96, tile_heads=32, blocks=None):
    if rotary_dim != 96:
        raise ValueError("Only rotary_dim=96 supported")
    return loader.backend().partial_rope(q, k, cos, sin, tile_heads=tile_heads, blocks=blocks)
