# Source from the B3 Ref2VA launchers. Leave residency and condition overlap to the caller.
: "${H3_VC_ATTN_OPT_DIR:?Source build/h3-npu/env.sh or set the VcLaser v6 override directory}"
if [[ ! -s "$H3_VC_ATTN_OPT_DIR/op_impl/ai_core/tbe/vc_laser_quant_pv_runtime_cores_impl/vc_laser_int8pv_vec.h" ]]; then
    echo "Missing VcLaser v6 marker under $H3_VC_ATTN_OPT_DIR" >&2
    return 1
fi
if [[ -n "${H3_VC_ATTN_STOCK_DIR:-}" && ! -s "$H3_VC_ATTN_STOCK_DIR/op_api/lib/libcust_opapi.so" ]]; then
    echo "Missing VC stock OPP under $H3_VC_ATTN_STOCK_DIR" >&2
    return 1
fi
export H3_VC_ATTN_OPT=1
export ASCEND_CUSTOM_OPP_PATH="$H3_VC_ATTN_OPT_DIR${H3_VC_ATTN_STOCK_DIR:+:$H3_VC_ATTN_STOCK_DIR}${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export H3_QUANT_A2A=1 H3_QUANT_A2A_LAG=0 H3_QUANTA2A_FUSED_OPS=1
export H3_QUANT_A2A_PIPE=1 H3_QUANT_A2A_SPLIT=2,3,2
export H3_QK_ROPE_V2=1 H3_QK_ROPE_V2_MODE=5
export H3_VC_INT8_PV=32 H3_VC_INT8_PV_MIN_STEP=1 H3_VC_INT8_PV_7BIT_MIN_STEP=3
export H3_VC_KGROUP=32 H3_VC_KGROUP_MIN_STEP=3 H3_VC_KGROUP_MAX_LAYER=50
unset H3_SP8_SQ_SPLITS
