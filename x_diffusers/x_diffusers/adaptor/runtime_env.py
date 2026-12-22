import logging
import os
import torch
from x_base.device import device_type, is_ascend_950, set_ascend_allow_internal_format

if device_type() == "npu":
    import torch_npu
    from torch_npu.contrib import transfer_to_npu

    # PyTorch 2.13 distributed_c10d.broadcast() indexes
    # torch.cuda.get_device_capability(device)[0] >= 9; torch_npu 2.13 returns
    # None on Ascend 950, causing TypeError. Return (8, 0) fallback when None.
    _orig_npu_get_device_capability = getattr(torch_npu.npu, "get_device_capability", None)
    if callable(_orig_npu_get_device_capability):
        def _safe_npu_get_device_capability(device=None):
            cap = _orig_npu_get_device_capability(device)
            return cap if cap is not None else (8, 0)

        torch_npu.npu.get_device_capability = _safe_npu_get_device_capability
        torch.cuda.get_device_capability = _safe_npu_get_device_capability
import torch.distributed as dist

from x_base.cfg_parallelism.utils import init_CFG_Parallel

logger = logging.getLogger("infer")


def init_env():
    from x_diffusers.framework import initialize_framework

    initialize_framework()
    if device_type() == "cuda":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        torch.set_num_threads(24)
        dist.init_process_group(backend="nccl", init_method="env://")
        return

    local_rank = int(os.getenv('RANK', 0))
    world_size = int(os.getenv('WORLD_SIZE', 1))
    torch_npu.npu.set_device(local_rank)

    # Ascend 950 / A5 split-domain UB guard: HCCL_NPU_SOCKET_PORT_RANGE=auto
    # triggers EI0006 timeout in HcclBroadcast across dual UB domains.
    if is_ascend_950() and os.environ.get("HCCL_NPU_SOCKET_PORT_RANGE", "").lower() == "auto":
        logger.warning("Ascend 950 detected: unsetting HCCL_NPU_SOCKET_PORT_RANGE=auto to avoid UB EI0006")
        os.environ.pop("HCCL_NPU_SOCKET_PORT_RANGE", None)

    set_ascend_allow_internal_format(False)
    torch.npu.set_compile_mode(jit_compile=False)

    torch.set_num_threads(24)
    dist.init_process_group(backend='nccl', init_method='env://', world_size=world_size, rank=local_rank)


def init_cfg_env(cfg_parallel_size):
    """
    初始化cfg并行环境
    """
    init_env()
    init_CFG_Parallel(cfg_parallel_size)
