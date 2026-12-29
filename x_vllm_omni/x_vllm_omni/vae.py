"""Instance-local H3 VAE optimizations. Omni owns the codec and the output contract."""
from functools import wraps

import torch
import torch.distributed as dist
from torch import nn

from .dit import REQUEST, load_kernels
from .kernels import quanta2a_ops as ops
from .kernels.tiles import Geometry, decode_paired_tiles
from .resident import timed


def _stitch(blend, rows, y_overlap, x_overlap):
    out = []
    for i, row in enumerate(rows):
        parts = []
        for j, tile in enumerate(row):
            if i:
                tile = blend(rows[i - 1][j], tile, y_overlap[i - 1], dim=-2)
            if j:
                tile = blend(row[j - 1], tile, x_overlap[j - 1], dim=-1)
            if i < len(y_overlap) and y_overlap[i]:
                tile = tile[..., :-y_overlap[i], :]
            if j < len(x_overlap) and x_overlap[j]:
                tile = tile[..., :, :-x_overlap[j]]
            parts.append(tile)
        out.append(torch.cat(parts, dim=-1))
    return torch.cat(out, dim=-2)


def _decode(vae, native, fast):
    model = vae.model

    def decode_impl(z, *, on_chunk):
        state = REQUEST.get()
        if (state is None or z.device.type != "npu" or z.shape[0] != 1 or not callable(on_chunk)
                or not vae.is_distributed_enabled() or vae.parallel_size != 8
                or not model.decoder_tiling or getattr(model, "isolated_first_frame", False)):
            return native(z, on_chunk=on_chunk)
        group = vae._native_parallel_state().get("sp_process_group")
        if group is None or dist.get_world_size(group) != 8:
            return native(z, on_chunk=on_chunk)
        grid = tuple(model.split_tiles(n * model.vae_ratio, True) for n in z.shape[-2:])
        if any(len(set(sizes)) != 1 for _, sizes, _ in grid) or vae._decoder_tile_count(z) < 8:
            return native(z, on_chunk=on_chunk)
        geometry = Geometry(**{field: getattr(model, field) for field in Geometry.__annotations__})
        if z.shape[2] < geometry.tokens_chunk_size + geometry.token_overlap:
            return native(z, on_chunk=on_chunk)

        def stitch(rows, y, x):
            return _stitch(model.blend, rows, y, x)

        state.hits["paired_decode"] += 1
        chunks = decode_paired_tiles(
            vae._denormalize_latent(z), group, ratio=model.vae_ratio, temporal_ratio=model.vae_ratio_t,
            geometry=geometry, grid=grid, decode_tile=model.decode, stitch=stitch, blend=model.blend,
            batch_size=4 if fast else 1, pair_size=2,
        )
        # Drain matching P2P operations on every rank even if the owner cannot write its MP4.
        error = None
        for chunk in chunks:
            if chunk is None or error is not None:
                continue
            try:
                frames = vae._normalize_decoded_frames(vae._revert_decoded(chunk))
                on_chunk(frames.contiguous())
                state.hits["frames"] += int(frames.shape[2])
            except BaseException as exc:
                error = exc
        failed = torch.tensor([int(error is not None)], dtype=torch.int32, device=z.device)
        dist.broadcast(failed, src=dist.get_global_rank(group, 0), group=group)
        if failed.item():
            if error is not None:
                raise error
            raise RuntimeError("H3 video chunk callback failed on the VAE output rank")

    @wraps(native)
    def decode(z, *, on_chunk):
        state = REQUEST.get()
        if state is not None and state.profiling:
            session = getattr(on_chunk, "__self__", None)
            if callable(getattr(session, "transfer_stats", None)):
                state.mp4_session = session
        with timed(state, "video_chunks"):
            return decode_impl(z, on_chunk=on_chunk)

    return decode


def _encoder_tiles(native):
    @wraps(native)
    def run(tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        state = REQUEST.get()
        if (state is None or not tile_indices or stack_tiling or tiles[0].shape[2] != 1
                or len({tiles[i].shape for i in tile_indices}) != 1):
            return native(tiles, tile_indices, forward_fn, stack_tiling, cls_agg)
        state.hits["reference_tiles"] += len(tile_indices)
        result = []
        for i in range(0, len(tile_indices), 4):
            result.extend(native(tiles, tile_indices[i:i + 4], forward_fn, True, cls_agg))
        return result

    return run


def _attention(attn):
    original = attn.forward

    @wraps(original)
    def forward(hidden_states, rotary_pos_emb=None, pack_info=None):
        state = REQUEST.get()
        if (state is None or hidden_states.device.type != "npu" or pack_info
                or not isinstance(rotary_pos_emb, (tuple, list)) or len(rotary_pos_emb) != 2):
            return original(hidden_states, rotary_pos_emb, pack_info or {})
        b, seq, _ = hidden_states.shape
        cos, sin = rotary_pos_emb
        if (cos.ndim != 4 or cos.shape[1:] != (seq, 1, 48)
                or cos.shape != sin.shape or cos.shape[0] not in (1, b)):
            return original(hidden_states, rotary_pos_emb, pack_info or {})
        import torch_npu

        qkv = attn.to_qkv(hidden_states)
        if qkv.dtype != torch.float16:
            return original(hidden_states, rotary_pos_emb, pack_info or {})
        load_kernels()
        q, k, v = qkv.view(b, seq, -1, 192).chunk(3, dim=-1)
        # All tiles in one batch have the same position grid.
        qb, kb, vb = ops.vae_qknorm_rope_bnsd(
            q.contiguous(), k.contiguous(), v.contiguous(),
            cos[0, :, 0].contiguous().float(), sin[0, :, 0].contiguous().float(),
            eps=float(attn.norm_q.eps or 1e-5),
        )
        output = torch_npu.npu_prompt_flash_attention(
            qb, kb, vb, num_heads=q.shape[2], input_layout="BNSD", scale_value=0.125,
        )
        state.hits["vae_qknorm_rope"] += 1
        if state.hits["vae_qknorm_rope"] % 12 == 0:
            event = torch.npu.Event()
            event.record()
            if state.previous is not None:
                state.previous.synchronize()
            state.previous = event
        return attn.to_out(output.transpose(1, 2).reshape(b, seq, -1))

    return forward


def _swiglu(ff):
    original = ff.forward

    @wraps(original)
    def forward(hidden_states):
        state = REQUEST.get()
        if state is None or hidden_states.device.type != "npu":
            return original(hidden_states)
        import torch_npu

        state.hits["vae_swiglu"] += 1
        return ff.w2(torch_npu.npu_swiglu(ff.w1(hidden_states), dim=-1))

    return forward


def install_vae(vae, *, fast, use_950=False):
    model = vae.model
    if not getattr(model, "use_vit_decoder", False) or getattr(vae, "encode_only", False):
        return
    vae.decode_with_chunks = _decode(vae, vae.decode_with_chunks, fast)
    if not fast:
        return
    model._run_tile_tasks = _encoder_tiles(model._run_tile_tasks)
    if not use_950 and vae.decode_dtype != torch.float16:
        return
    if use_950 and vae.decode_dtype not in (torch.float16, torch.bfloat16):
        return
    for module in model.decoder.modules():
        if (not use_950 and vae.decode_dtype == torch.float16
                and type(module).__name__ == "Attention" and module.dim_head == 64
                and not module.spatial_parallel
                and all(isinstance(norm, nn.RMSNorm) and norm.weight is None
                        for norm in (module.norm_q, module.norm_k))):
            module.forward = _attention(module)
        elif (type(module).__name__ == "FeedForward" and module.use_gated
              and isinstance(module.act_fn, nn.SiLU)):
            module.forward = _swiglu(module)
