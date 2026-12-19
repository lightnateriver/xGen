"""Expose xgen_ops F5 functions lazily, including in the standalone Omni wheel."""
from . import loader

__all__ = (
    "load_from_path",
    "qk_rope_quant",
    "post_a2a_unpack",
    "sp8_merge_quant",
    "finalnorm_o_send",
    "f2bc_fast_norm",
    "f2bc_fast_res",
    "swiglu_fast",
    "swiglu_gate_first",
    "vae_qknorm_rope_bnsd",
    "v_pack_bhsd",
    "qk_single_rope_quant",
    "post_a2a_unpack_vq",
    "post_a2a_unpack_k",
    "qk_single_v2",
    "post_a2a_unpack_vq_pack",
    "post_a2a_unpack_k_pack",
    "qk_single_v2_head_slice",
    "post_a2a_unpack_vq_pack_uneven",
    "post_a2a_unpack_k_pack_uneven",
    "finalnorm_o_send_uneven",
    "sp8_merge_quant_split",
    "sp8_merge_quant_split3",
    "post_a2a_unpack_vq_int8v5_uneven",
    "post_a2a_unpack_k_pack_kgroup_uneven",
)


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    # Avoid importing the accelerator package during CPU/other backend startup.
    loader.backend()
    from xgen_ops import quanta2a_ops
    function = getattr(quanta2a_ops, name)
    globals()[name] = function
    return function
