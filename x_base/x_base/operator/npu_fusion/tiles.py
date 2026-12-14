"""Shared H3 paired temporal / spatial decode on an explicit VAE group."""
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Geometry:
    tokens_chunk_size: int
    token_drop: int
    token_overlap: int
    clip_length: int
    frame_pre_padding: int
    frame_overlap: int


def decode_paired_tiles(z, group, *, ratio, temporal_ratio, geometry, grid, decode_tile, stitch, blend,
                        batch_size=None, pair_size=None):
    """Yield raw decoder frames on the output owner, draining every rank in lockstep."""
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    (y, hs, yo), (x_pos, ws, xo) = grid
    num_tiles = len(y) * len(x_pos)
    tokens = geometry.tokens_chunk_size
    drop = geometry.token_drop
    t_ratio = temporal_ratio
    chunk_frames = tokens * t_ratio
    pad = (-(z.shape[2] + drop)) % tokens
    count = (z.shape[2] + drop + pad) // tokens - int(drop > 0)
    if count < 1:
        raise ValueError("H3 VAE latent sequence is too short for temporal decode")
    original_tokens = z.shape[2]
    z_pad = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2) if pad else z
    tail = geometry.clip_length % t_ratio
    pad_frames = sum(tail if tail and (original_tokens + k) % tokens == 0 else t_ratio for k in range(pad))
    remaining = count * (chunk_frames - geometry.frame_pre_padding) + (geometry.frame_overlap if drop > 0 else 0) - pad_frames
    overlap = None
    batch_sz = max(1, int(batch_size or os.environ.get("H3_VAE_TILE_BATCH", "4")))
    pair_size = max(1, int(pair_size or os.environ.get("H3_VAE_CHUNK_PAIR", "2")))
    for p_start in range(0, count, pair_size):
        p_idxs = list(range(p_start, min(p_start + pair_size, count)))
        total_tasks = len(p_idxs) * num_tiles
        per_rank = (total_tasks + world - 1) // world
        my_tiles = []
        for k in range(per_rank):
            tid = min(rank * per_rank + k, total_tasks - 1)
            c_off, s_id = divmod(tid, num_tiles)
            c_idx = p_idxs[c_off]
            i, j = divmod(s_id, len(x_pos))
            t_start = c_idx * tokens
            top, left = y[i] // ratio, x_pos[j] // ratio
            my_tiles.append(z_pad[:, :, t_start:t_start + tokens + geometry.token_overlap,
                                  top:top + hs[i] // ratio, left:left + ws[j] // ratio])
        decoded_parts = []
        for s in range(0, len(my_tiles), batch_sz):
            sub = torch.cat(my_tiles[s:s + batch_sz], dim=0).contiguous()
            decoded_parts.append(decode_tile(sub))
        local_stack = torch.cat(decoded_parts, dim=0).contiguous()

        if rank == 0:
            gathered = [torch.empty_like(local_stack) for _ in range(world)]
            gathered[0].copy_(local_stack)
            reqs = [dist.irecv(gathered[r], src=dist.get_global_rank(group, r), group=group) for r in range(1, world)]
            for req in reqs:
                req.wait()
            flat = [g[k:k+1] for g in gathered for k in range(per_rank)][:total_tasks]
            for c_off in range(len(p_idxs)):
                clip_tiles = flat[c_off * num_tiles:(c_off + 1) * num_tiles]
                rows = [clip_tiles[s:s + len(x_pos)] for s in range(0, num_tiles, len(x_pos))]
                clip = stitch(rows, yo, xo)
                for part in range(int(drop > 0) + 1):
                    chunk = clip[:, :, part * chunk_frames:(part + 1) * chunk_frames]
                    chunk = chunk[:, :, geometry.frame_pre_padding:]
                    if part:
                        overlap = chunk
                        continue
                    if overlap is not None:
                        chunk = blend(overlap, chunk, geometry.frame_overlap, dim=-3)
                    frames = min(chunk.shape[2], max(0, remaining))
                    if frames:
                        yield chunk[:, :, :frames]
                        remaining -= frames
        else:
            dist.send(local_stack, dst=dist.get_global_rank(group, 0), group=group)
            for _ in p_idxs:
                yield None
    if rank == 0 and overlap is not None and remaining > 0:
        frames = min(overlap.shape[2], remaining)
        if frames:
            yield overlap[:, :, :frames]
            remaining -= frames
    if rank == 0 and remaining > 0:
        raise RuntimeError("H3 VAE decoder output does not match its temporal geometry")
