"""Experimental complete H3 block executor; explicit opt-in, no import-time build."""
from pathlib import Path
import importlib.util


def load_executor(path):
    """Load a separately built, matching extension. Never builds in forward."""
    path = Path(path).resolve(strict=True)
    spec = importlib.util.spec_from_file_location("h3_block_executor_native", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare_block(block, native, *, allow_current_stream=False):
    """Resolve stable module state once; table selection remains request input."""
    import torch
    from x_base.operator.matmul import WeightQuantLinearModule

    projections = [block.attn.to_q, block.attn.to_k, block.attn.to_v,
                   block.attn.to_out[0], block.ff.net[0].proj, block.ff.net[2]]
    norms = [block.norm1, block.norm2, block.attn.norm_q, block.attn.norm_k]
    if block.training or any(type(layer) is not WeightQuantLinearModule for layer in projections):
        raise ValueError("Inference with six native INT8 projections required")
    if any(type(norm) is not torch.nn.RMSNorm for norm in norms):
        raise ValueError("Four native RMSNorm modules required")
    if any(module._forward_hooks or module._forward_pre_hooks for module in block.modules()):
        raise ValueError("Hooks/offload/adapters require the original block")
    if any(layer.weight.requires_grad for layer in projections):
        raise ValueError("Frozen inference weights required")
    processor = block.attn.processor
    stream = getattr(processor, "comm_stream", None)
    if stream is None:
        if not allow_current_stream:
            raise ValueError("A PHAA communication stream is required")
        stream = torch.npu.current_stream()
    return native.H3BlockExecutor(
        [layer.weight.detach() for layer in projections],
        [layer.antiquant_scale.detach() for layer in projections],
        [None if layer.bias is None else layer.bias.detach() for layer in projections],
        [norm.weight.detach() for norm in norms], [float(norm.eps) for norm in norms],
        block.attn.parallel_manager.sp_group, stream.stream_id, stream.device_index,
    )
