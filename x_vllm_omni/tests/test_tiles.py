"""Check temporal tail handling independently of the H3 weights and accelerator."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def load_tiles():
    file = Path(__file__).resolve().parents[2] / "x_base/x_base/operator/npu_fusion/tiles.py"
    spec = importlib.util.spec_from_file_location("paired_tiles", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.dist = SimpleNamespace(get_world_size=lambda group: 1, get_rank=lambda group: 0)
    return module


@pytest.mark.parametrize("tokens,frames", [(37, 124), (38, 128), (72, 243), (107, 362)])
def test_temporal_pairs_preserve_frames_and_spatial_order(tokens, frames):
    tiles = load_tiles()
    z = torch.arange(tokens, dtype=torch.float32).view(1, 1, tokens, 1, 1)
    z = z + torch.arange(4).view(1, 1, 1, 2, 2) * 1000
    axis = ([0, 1], [1, 1], [0])
    geometry = tiles.Geometry(5, 3, 2, 17, 3, 5)

    def decode(batch_size, pair_size):
        chunks = tiles.decode_paired_tiles(
            z, object(), ratio=1, temporal_ratio=4, geometry=geometry, grid=(axis, axis),
            decode_tile=lambda tile: tile.repeat_interleave(4, dim=2),
            stitch=lambda rows, y, x: torch.cat([torch.cat(row, dim=-1) for row in rows], dim=-2),
            blend=lambda prev, cur, length, dim: cur, batch_size=batch_size, pair_size=pair_size,
        )
        return torch.cat(list(chunks), dim=2)

    serial, paired = decode(1, 1), decode(4, 2)
    assert paired.shape == (1, 1, frames, 2, 2)
    torch.testing.assert_close(paired, serial, rtol=0, atol=0)
    assert torch.all(paired[..., 1, 1] - paired[..., 0, 0] == 3000)
    assert torch.all(paired[:, :, 1:] >= paired[:, :, :-1])
