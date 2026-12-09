# Dense VcLaser v6 (`INT8-PV + K-Group 4096`) Ascend C Override Sources

This directory contains the pure source overlay for the dense **`VcLaser v6`**
(`VcLaserQuantPvRuntimeCoresAttention`) INT8-QK + 8-bit/7-bit INT8-PV kernel
used by MiniMax-H3 `v0.7.2-temp`.

## Supported Ascend Platforms

- **Ascend 910B1** (`Ascend910B1`, 24 Cube / 48 AIV, OPP subdir `ascend910b`)
- **Ascend 910B2 / 910B2C** (`Ascend910B2` / `Ascend910B2C`, 24 Cube / 48 AIV, OPP subdir `ascend910b`)
- **Ascend 910B3 / 910B4** (`Ascend910B3` / `Ascend910B4`, 20 Cube / 40 AIV, OPP subdir `ascend910b`)
- **Ascend 910C** (`Ascend910_9392` / `Ascend910_9391` / `Ascend910_9382` / `Ascend910_9381`, 24 Cube / 48 AIV per die, OPP subdir `ascend910_93`)

Core launch geometry (`coreNumPerGroup * coreGroupNum == get_block_num()`) is
resolved dynamically at runtime from the stock host tiling (`GetCoreNumAic()`).

## Key Capabilities

- **Dual dense INT8-PV modes** gated by `k_scale_gm[1]` magic word:
  - `0x49505600 | sec_blocks`: 8-bit shifted INT8-PV (`P in [-125, 125]`)
  - `0x49505700 | sec_blocks`: 7-bit unsigned INT8-PV (`P in [0, 125]`, zero V-bias)
  - Unset (`0`): 100% untouched standard FP16-PV fallback
- **Arbitrary tail masking (`0..4095`)** via `0x574C0000 | window_len` in `k_scale_gm[2]`
  for full multi-shape SP8 generalization (`S1 != S2`, arbitrary duration/references).

## Build Instructions

Install `vc-attention` first, then run from repository root:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash tools/build_vclaser_int8pv_override.sh
# Or explicitly specify target SoC / stock OPP directory:
# bash tools/build_vclaser_int8pv_override.sh --soc Ascend910B1 \
#   --stock-opp /path/to/packages/vendors/vc_laser_quant_pv_runtime_cores
```
