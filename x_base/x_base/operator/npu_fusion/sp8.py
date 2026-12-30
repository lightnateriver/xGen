"""Shared eight-rank H3 dense attention for xGen and vLLM-Omni.

The caller owns the process group, request padding, layer weights and step.
Projection callbacks accept pre-quantized activations and per-token scales.
"""
import logging
import math
import os

import torch
import torch.distributed as dist

from . import quanta2a_ops

logger = logging.getLogger(__name__)


class SP8Attention:
    _quant_a2a_pool = {}
    _quant_a2a_pool_order = []

    @classmethod
    def _pool_get(cls, key):
        pool = cls._quant_a2a_pool.get(key)
        if pool is not None:
            order = cls._quant_a2a_pool_order
            if not order or order[-1] != key:
                try:
                    order.remove(key)
                except ValueError:
                    pass
                order.append(key)
        return pool

    @classmethod
    def _pool_put(cls, key, pool):
        max_entries = max(1, int(os.environ.get("H3_QUANT_A2A_POOL_MAX", "2")))
        order = cls._quant_a2a_pool_order
        if key in cls._quant_a2a_pool:
            try:
                order.remove(key)
            except ValueError:
                pass
        cls._quant_a2a_pool[key] = pool
        order.append(key)
        while len(order) > max_entries:
            evict_key = order.pop(0)
            cls._quant_a2a_pool.pop(evict_key, None)

    @staticmethod
    def _call_vc_laser(qs_h, ks_h, qi_h, ki_h, vh_h, scale, S_padded, S_real, int8pv_magic=None):
        if int8pv_magic is not None:
            S_kv_pad = ki_h.size(2)
            coeff, rf = torch.ops.vc_laser_gain_head_cache.build_gains(qs_h, ks_h, scale)
            rf.reshape(-1)[1 : 1 + int8pv_magic.numel()].copy_(int8pv_magic)
            keys_arg = S_kv_pad if (S_kv_pad - S_real >= 256) else S_real
            return torch.ops.vc_laser_quant_pv_runtime_cores.la(
                qi_h, ki_h, vh_h, coeff, rf, scale, keys_arg, True,
            )
        if S_padded - S_real >= 256:
            # VcLaser requires S_kv_padded - S_real < 256; slice K/V/ks_h to minimal 256-aligned valid tail.
            S_kv_pad = ((S_real + 255) // 256) * 256
            ks_h = ks_h[..., : S_kv_pad // 128].contiguous()
            ki_h = ki_h[:, :, :S_kv_pad, :].contiguous()
            vh_h = vh_h[:, :, :S_kv_pad, :].contiguous()
        coeff, rf = torch.ops.vc_laser_gain_head_cache.build_gains(qs_h, ks_h, scale)
        return torch.ops.vc_laser_quant_pv_runtime_cores.la(
            qi_h, ki_h, vh_h, coeff, rf, scale, S_real, True,
        )

    def run_sp8(
        self, attn, x_q, x_s, x_shape, cos, sin, sp_group, *,
        pad, sq_splits, split_chunks, step, quant_matmul, int8pv_ready,
        options=os.environ, hits=None, sp_size=8,
    ):
        import torch_npu

        B, Sq, _ = x_shape
        # sp_size is the caller's rank count (SP8 historically, SP4 after the
        # head-cache port); every shape below is derived from it.
        H, D = 56, 128
        P = H // sp_size
        sp_rank = dist.get_rank(sp_group)
        is_uneven = sq_splits is not None
        splits = tuple(sq_splits) if is_uneven else (Sq,) * sp_size
        S_padded = sum(splits)
        S_real = S_padded - pad
        rank_start = sum(splits[:sp_rank])
        valid_local = max(0, min(Sq, S_real - rank_start))
        eps = float(attn.norm_q.eps if attn.norm_q.eps is not None else 1e-5)
        qk_mode = int(options.get("H3_QK_ROPE_V2_MODE", "5"))
        exts = tuple(s + (((s // 128) * 32 + 127) // 128) for s in splits)
        ext_sq = exts[sp_rank]
        tot_ext = sum(exts)
        pool_key = (sp_group, x_q.device.index, sp_size, P, splits, split_chunks, "c10", is_uneven)
        pool = self._pool_get(pool_key)
        if pool is None:
            if sp_rank == 0:
                logger.info(
                    "H3_CYCLE9_PIPE_ACTIVE: uneven=%s splits=%s head_split=%s S_real=%d S_padded=%d",
                    is_uneven, splits, split_chunks, S_real, S_padded,
                )
            def _nd(t):
                if torch_npu.get_npu_format(t) != 2:
                    t = torch_npu.npu_format_cast(t, 2)
                return t
            if not is_uneven:
                pool = {
                    "vh_r": _nd(torch.empty((sp_size, P, Sq, D), device=x_q.device, dtype=torch.float16)),
                    "qi_r": _nd(torch.empty((sp_size, P, ext_sq, D), device=x_q.device, dtype=torch.int8)),
                    "k_r": [_nd(torch.empty((sp_size, pc, ext_sq, D), device=x_q.device, dtype=torch.int8)) for pc in split_chunks],
                    "o_r": [_nd(torch.empty((sp_size, pc, Sq, D), device=x_q.device, dtype=torch.bfloat16)) for pc in split_chunks],
                }
            else:
                pool = {
                    "vh_r": _nd(torch.empty((P * S_padded, D), device=x_q.device, dtype=torch.float16)),
                    "qi_r": _nd(torch.empty((P * tot_ext, D), device=x_q.device, dtype=torch.int8)),
                    "v_out": [P * s for s in splits],
                    "v_in": [P * Sq] * sp_size,
                    "q_out": [P * e for e in exts],
                    "q_in": [P * ext_sq] * sp_size,
                }
                if split_chunks is not None:
                    pool.update({
                        "k_r": [_nd(torch.empty((pc * tot_ext, D), device=x_q.device, dtype=torch.int8)) for pc in split_chunks],
                        "o_r": [_nd(torch.empty((sp_size, pc, Sq, D), device=x_q.device, dtype=torch.bfloat16)) for pc in split_chunks],
                        "k_out": [[pc * e for e in exts] for pc in split_chunks],
                        "k_in": [[pc * ext_sq] * sp_size for pc in split_chunks],
                        "o_in": [[pc * s for s in splits] for pc in split_chunks],
                        "o_out": [[pc * Sq] * sp_size for pc in split_chunks],
                    })
                else:
                    pool.update({
                        "ki_r": _nd(torch.empty((P * tot_ext, D), device=x_q.device, dtype=torch.int8)),
                        "o_r": _nd(torch.empty((sp_size, P, Sq, D), device=x_q.device, dtype=torch.bfloat16)),
                        "o_in": [P * s for s in splits], "o_out": [P * Sq] * sp_size,
                    })
            self._pool_put(pool_key, pool)

        cos_c = cos.contiguous()
        sin_c = sin.contiguous()
        scale = 1.0 / math.sqrt(D)

        v = quant_matmul(x_q, x_s, attn.to_v, x_shape).unflatten(-1, (H, D)).contiguous()
        vh_s = quanta2a_ops.v_pack_bhsd(v, valid_local)
        if not is_uneven:
            wv = dist.all_to_all_single(pool["vh_r"], vh_s, group=sp_group, async_op=True)
        else:
            wv = dist.all_to_all_single(pool["vh_r"], vh_s.reshape(-1, D), pool["v_out"], pool["v_in"], group=sp_group, async_op=True)
        del v

        q = quant_matmul(x_q, x_s, attn.to_q, x_shape).unflatten(-1, (H, D)).contiguous()
        qi_s, _ = quanta2a_ops.qk_single_v2(
            q, attn.norm_q.weight.detach().contiguous(), cos_c, sin_c, valid_local,
            eps=eps, pack_scale=qk_mode,
        )
        if not is_uneven:
            wq_i = dist.all_to_all_single(pool["qi_r"], qi_s.view(sp_size, P, ext_sq, D), group=sp_group, async_op=True)
        else:
            wq_i = dist.all_to_all_single(pool["qi_r"], qi_s.reshape(-1, D), pool["q_out"], pool["q_in"], group=sp_group, async_op=True)
        del q

        k = quant_matmul(x_q, x_s, attn.to_k, x_shape).unflatten(-1, (H, D)).contiguous()
        wk_w = attn.norm_k.weight.detach().contiguous()
        if split_chunks is not None:
            wk_list = []
            h_off = 0
            for ci, pc in enumerate(split_chunks):
                ks_c, _ = quanta2a_ops.qk_single_v2_head_slice(
                    k, wk_w, cos_c, sin_c, sp_size, h_off, pc, valid_local, eps=eps, pack_scale=qk_mode,
                )
                if not is_uneven:
                    wk_c = dist.all_to_all_single(pool["k_r"][ci], ks_c, group=sp_group, async_op=True)
                else:
                    wk_c = dist.all_to_all_single(
                        pool["k_r"][ci], ks_c.reshape(-1, D),
                        pool["k_out"][ci], pool["k_in"][ci], group=sp_group, async_op=True,
                    )
                wk_list.append(wk_c)
                h_off += pc
            del k

            wv.wait()
            wq_i.wait()
            _cfg = pool.get("int8pv_cfg")
            if _cfg is None:
                _cfg = (
                    int(options.get("H3_VC_INT8_PV", "0")),
                    int(options.get("H3_VC_INT8_PV_MIN_STEP", "0")),
                    int(options.get("H3_VC_INT8_PV_MAX_STEP", "999")),
                    int(options.get("H3_VC_INT8_PV_MAX_LAYER", "50")),
                    int(options.get("H3_VC_INT8_PV_MIN_LAYER", "0")),
                    int(options.get("H3_VC_INT8_PV_7BIT_MIN_STEP", "999")),
                    int(options.get("H3_VC_KGROUP", "1")),
                    int(options.get("H3_VC_KGROUP_MAX_LAYER", "50")),
                    int(options.get("H3_VC_KGROUP_MIN_STEP", "0")),
                    bool(int8pv_ready()),
                )
                pool["int8pv_cfg"] = _cfg
            int8_pv_sb, _min_step, _max_step, _max_layer, _min_layer, _p7_min_step, _k_group, _k_group_max_layer, _k_group_min_step, _i8_ready = _cfg
            _blk_i = getattr(attn, "_block_idx", 0)
            _step_i = step
            _sb_tok = int8_pv_sb * 128 if int8_pv_sb in (8, 16, 32) else 4096
            S_kv_pad = ((S_real + _sb_tok - 1) // _sb_tok) * _sb_tok if S_real > 0 else 0
            use_int8_pv = (
                _i8_ready
                and int8_pv_sb in (8, 16, 32)
                and B == 1
                and S_real > 0
                and 4096 <= S_kv_pad <= 262144
                and (S_padded % 256 == 0)
                and (_min_step <= _step_i <= _max_step)
                and (_min_layer <= _blk_i < _max_layer)
            )
            use_p7 = use_int8_pv and (_step_i >= _p7_min_step)
            use_kgroup = (
                use_int8_pv and _k_group > 1
                and (_blk_i < _k_group_max_layer)
                and (_step_i >= _k_group_min_step)
            )
            if hits is not None:
                mode = "pv16"
                if use_int8_pv:
                    mode = "pv7" if use_p7 else "pv8"
                    if use_kgroup:
                        mode += f"_k{_k_group * 128}"
                hits[mode] += 1
            if use_int8_pv:
                _eff_sb = (100 + int8_pv_sb) if use_p7 else int8_pv_sb
                _magic_tag = 0x49505700 if use_p7 else 0x49505600
                _wl_val = S_kv_pad - S_real
                i8_key = (_eff_sb, S_padded, S_kv_pad, S_real)
                if pool.get("int8pv_key") != i8_key:
                    import struct as _struct
                    _magic_f32 = _struct.unpack("<f", _struct.pack("<I", _magic_tag | int8_pv_sb))[0]
                    _wl_word = (0x574C0000 | _wl_val) if _wl_val >= 256 else 0
                    _wl_f32 = _struct.unpack("<f", _struct.pack("<I", _wl_word))[0]
                    pool["int8pv_key"] = i8_key
                    pool["int8pv_magic"] = torch.tensor([_magic_f32, _wl_f32], dtype=torch.float32, device=x_q.device)
                    if sp_rank == 0:
                        logger.info("H3_VC_INT8_PV_ACTIVE: fused=1 sb=%d p7=%d kg=%d S_padded=%d S_kv_pad=%d S_real=%d wl=%d P=%d first_step=%d first_layer=%d",
                                    int8_pv_sb, int(use_p7), _k_group if use_kgroup else 1, S_padded, S_kv_pad, S_real, _wl_val, P, _step_i, _blk_i)
                # Single fused Ascend C kernel: Q unpack + Q scale gather + zero-mean INT8 V quant + 128x128 transpose + V5/V6 metadata!
                qi_h, vh_h, qs_h = quanta2a_ops.post_a2a_unpack_vq_int8v5_uneven(
                    pool["qi_r"], pool["vh_r"], P, splits, S_real, _eff_sb
                )
            elif not is_uneven and (Sq % 1024 == 0):
                qi_h, vh_h, qs_h = quanta2a_ops.post_a2a_unpack_vq_pack(pool["qi_r"], pool["vh_r"], Sq)
            else:
                qi_h, vh_h, qs_h = quanta2a_ops.post_a2a_unpack_vq_pack_uneven(pool["qi_r"], pool["vh_r"], P, splits)

            wo_list = []
            h_off = 0
            n_chunks = len(split_chunks)
            for ci, pc in enumerate(split_chunks):
                wk_list[ci].wait()
                if use_int8_pv:
                    k_h, ks_h = quanta2a_ops.post_a2a_unpack_k_pack_kgroup_uneven(
                        pool["k_r"][ci], pc, splits, _k_group if use_kgroup else 1, out_sq=S_kv_pad, s_real=S_real
                    )
                elif not is_uneven and (Sq % 1024 == 0):
                    k_h, ks_h = quanta2a_ops.post_a2a_unpack_k_pack(pool["k_r"][ci], Sq)
                else:
                    k_h, ks_h = quanta2a_ops.post_a2a_unpack_k_pack_uneven(pool["k_r"][ci], pc, splits)
                h_end = h_off + pc
                raw_c, st_c = self._call_vc_laser(
                    qs_h[:, h_off:h_end], ks_h, qi_h[:, h_off:h_end], k_h, vh_h[:, h_off:h_end],
                    scale, S_padded, S_real, pool["int8pv_magic"] if use_int8_pv else None,
                )
                if not is_uneven:
                    o_send_c = quanta2a_ops.finalnorm_o_send(raw_c, st_c, sp_size, Sq)
                    del raw_c, st_c
                    if ci < n_chunks - 1:
                        wo_list.append(dist.all_to_all_single(pool["o_r"][ci], o_send_c, group=sp_group, async_op=True))
                    else:
                        dist.all_to_all_single(pool["o_r"][ci], o_send_c, group=sp_group)
                else:
                    o_send_c = quanta2a_ops.finalnorm_o_send_uneven(raw_c, st_c, splits)
                    del raw_c, st_c
                    if ci < n_chunks - 1:
                        wo_list.append(dist.all_to_all_single(
                            pool["o_r"][ci].view(-1, D), o_send_c,
                            pool["o_out"][ci], pool["o_in"][ci], group=sp_group, async_op=True,
                        ))
                    else:
                        dist.all_to_all_single(
                            pool["o_r"][ci].view(-1, D), o_send_c,
                            pool["o_out"][ci], pool["o_in"][ci], group=sp_group,
                        )
                h_off = h_end
            for wo in wo_list:
                wo.wait()
            if n_chunks == 2:
                q_out, s_out = quanta2a_ops.sp8_merge_quant_split(pool["o_r"][0], pool["o_r"][1])
            else:
                q_out, s_out = quanta2a_ops.sp8_merge_quant_split3(pool["o_r"][0], pool["o_r"][1], pool["o_r"][2])
        else:
            ki_s, _ = quanta2a_ops.qk_single_v2(
                k, wk_w, cos_c, sin_c, valid_local, eps=eps, pack_scale=qk_mode,
            )
            wki = dist.all_to_all_single(pool["ki_r"], ki_s.reshape(-1, D), pool["q_out"], pool["q_in"], group=sp_group, async_op=True)
            del k
            wv.wait()
            wq_i.wait()
            qi_h, vh_h, qs_h = quanta2a_ops.post_a2a_unpack_vq_pack_uneven(pool["qi_r"], pool["vh_r"], P, splits)
            wki.wait()
            ki_h, ks_h = quanta2a_ops.post_a2a_unpack_k_pack_uneven(pool["ki_r"], P, splits)
            raw_out, stats = self._call_vc_laser(
                qs_h, ks_h, qi_h, ki_h, vh_h, scale, S_padded, S_real,
            )
            o_send = quanta2a_ops.finalnorm_o_send_uneven(raw_out, stats, splits)
            dist.all_to_all_single(pool["o_r"].view(-1, D), o_send, pool["o_out"], pool["o_in"], group=sp_group)
            q_out, s_out = quanta2a_ops.sp8_merge_quant(pool["o_r"])

        hidden_states = quant_matmul(q_out, s_out, attn.to_out[0], (B, Sq, H * D))
        hidden_states = attn.to_out[1](hidden_states)

        lag = int(options.get("H3_QUANT_A2A_LAG", "1"))
        if lag > 0:
            ev_q = pool.setdefault("ev_ring", [])
            ev_cur = torch.npu.Event()
            ev_cur.record()
            ev_q.append(ev_cur)
            if len(ev_q) > lag:
                ev_q.pop(0).synchronize()
        return hidden_states
