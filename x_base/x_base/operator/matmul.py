import os
import gc
import logging
import math

import numpy as np
import torch
from torch import nn
from x_base.device import device_type

if device_type() == "npu":
    import torch_npu
import torch.distributed as dist
from typing import Union, Tuple, Optional

import torch.nn.functional as F
try:
    from hadamard_transform import hadamard_transform
except ImportError:
    hadamard_transform = None
# 量化配置管理
from x_base.config import quant_config_manager, QuantLayerConfig

try:
    from fast_hadamard_npu import fast_hadamard_inplace
except ImportError:
    print("fast_hadamard_npu not install")
try:
    import turing_cloud_ops
except ImportError:
    print("turing_cloud_ops not install")

logging.basicConfig(level=logging.INFO)

# Ascend npu_quant_matmul hardware/operator output-feature cap (H3 adaln_proj is 96768 > 65535).
NPU_QUANT_MATMUL_MAX_OUT_FEATURES = 65535


class WeightQuantLinearModule(nn.Module):
    def __init__(self, weight, bias, name=None):
        super(WeightQuantLinearModule, self).__init__()
        keep_on_npu = weight.device.type == "npu"
        w_npu = weight if keep_on_npu else weight.npu()
        quant_weight, pertoken_weight_scale = torch_npu.npu_dynamic_quant(w_npu)
        if keep_on_npu:
            self.register_parameter('weight', torch.nn.Parameter(quant_weight.contiguous(), requires_grad=False))
            self.register_parameter('antiquant_scale', torch.nn.Parameter(pertoken_weight_scale.contiguous(), requires_grad=False))
            if bias is not None:
                self.register_parameter('bias', torch.nn.Parameter(bias.to(quant_weight.device).contiguous(), requires_grad=False))
            else:
                self.register_parameter('bias', None)
        else:
            # Copy to CPU then immediately free NPU tensors to reduce peak NPU memory
            w_cpu = quant_weight.cpu()
            scale_cpu = pertoken_weight_scale.cpu()
            del quant_weight, pertoken_weight_scale
            self.register_parameter('weight', torch.nn.Parameter(w_cpu, requires_grad=False))
            self.register_parameter('antiquant_scale', torch.nn.Parameter(scale_cpu, requires_grad=False))
            if bias is not None:
                self.register_parameter('bias', torch.nn.Parameter(bias.cpu(), requires_grad=False))
            else:
                self.register_parameter('bias', None)
        self.out_features, self.in_features = self.weight.shape

    def swap_output_halves_for_swiglu(self) -> bool:
        if self.weight.ndim != 2 or self.weight.shape[0] % 2 != 0:
            return False
        half = self.weight.shape[0] // 2
        with torch.no_grad():
            for t in (self.weight.data, self.antiquant_scale.data):
                first = t[:half].clone()
                t[:half].copy_(t[half:])
                t[half:].copy_(first)
            if self.bias is not None and self.bias.shape[0] == self.weight.shape[0]:
                first = self.bias.data[:half].clone()
                self.bias.data[:half].copy_(self.bias.data[half:])
                self.bias.data[half:].copy_(first)
        return True

    def forward(self, x):
        ori_shape = x.shape
        ori_dtype = x.dtype
        x = x.reshape(-1, ori_shape[-1])
        # npu_dynamic_quant only supports BF16/FP16 — cast FP32 to BF16
        if x.dtype == torch.float32:
            x = x.to(torch.bfloat16)
            ori_dtype = torch.bfloat16
        x_int8, pertoken_scale = torch_npu.npu_dynamic_quant(x)
        if self.weight.dtype != torch.int8:
            self.weight.data = self.weight.data.to(torch.int8)
        out = torch_npu.npu_quant_matmul(x_int8, self.weight.t(), self.antiquant_scale, bias=self.bias,
                                         pertoken_scale=pertoken_scale, output_dtype=ori_dtype)
        out = out.reshape(*ori_shape[:-1], -1)
        return out


class WeightQuantLinearModule_w4a4(nn.Module):
    def __init__(self, weight, bias, name=None):
        super(WeightQuantLinearModule_w4a4, self).__init__()
        d0, d1 = weight.shape
        next_power = 1
        while next_power < d1:
            next_power <<= 1
        self.d1 = d1
        self.next_power = next_power

        weight = F.pad(weight, (0, self.next_power - self.d1))
        weight = hadamard_transform(weight)

        self.pad_size = self.next_power - self.d1

        self.register_parameter('weight', torch.nn.Parameter(weight.cpu(), requires_grad=False))
        self.register_parameter('bias', torch.nn.Parameter(bias.to(torch.float32).cpu(), requires_grad=False))

        self.out_features, self.in_features = weight.shape
        del weight

        self.dtype = torch.bfloat16
        self.name = name

        self.is_first_init = True

    def smoothquant(self, x, w, ori_dtype, alpha=0.575):
        x = F.pad(x, (0, self.pad_size))
        x = hadamard_transform(x)

        x_scale = torch.amax(torch.abs(x), dim=0, keepdim=True)
        w_scale = torch.amax(torch.abs(w), dim=0, keepdim=True)
        x_scale = torch.abs(x_scale).clamp(min=1e-3, max=1e3)
        w_scale = torch.abs(w_scale).clamp(min=1e-8, max=1e3)

        scale = (x_scale) ** alpha / (w_scale + 1e-5) ** (1 - alpha)
        self.smooth_scale = scale

        x_smooth = x / scale
        w_smooth = w * scale

        x_quant, pertoken_scale = torch_npu.npu_dynamic_quant(x_smooth, dst_type=torch.quint4x2)
        quant_weight, w4a4_pertoken_weight_scale = torch_npu.npu_dynamic_quant(w_smooth.npu(), dst_type=torch.quint4x2)

        self.weight = torch.nn.Parameter(quant_weight, requires_grad=False)
        self.weight_scale = w4a4_pertoken_weight_scale
        self.is_first_init = False

    def forward(self, x):
        ori_shape = x.shape
        ori_dtype = x.dtype
        x = x.reshape(-1, ori_shape[-1])

        if self.is_first_init:
            self.smoothquant(x, self.weight, ori_dtype)

        x = F.pad(x, (0, self.pad_size)).to(torch.float16)
        x = hadamard_transform(x)
        x_quant, pertoken_scale = torch_npu.npu_dynamic_quant((x / self.smooth_scale).to(ori_dtype),
                                                              dst_type=torch.quint4x2)

        if self.weight.dtype != torch.int32:
            self.weight.data = self.weight.data.to(torch.int32)

        out = torch_npu.npu_quant_matmul(x_quant, self.weight.t(), self.weight_scale, bias=self.bias,
                                         pertoken_scale=pertoken_scale.squeeze().to(torch.float32),
                                         output_dtype=ori_dtype)
        out = out.reshape(*ori_shape[:-1], -1)

        return out


def enable_weight_quant_linear(
        model: nn.Module,
        quant_config: QuantLayerConfig,
        dtype: str = 'w8a8'
) -> nn.Module:
    """启用权重量化

    根据量化配置对模型中的 Linear 层进行量化。

    Args:
        model: 待量化的模型
        quant_config: 量化层配置（指定白名单/黑名单/w4a4模式）
        dtype: 量化精度 ('w8a8' 或 'w4a4')

    Returns:
        量化后的模型
    """
    rank = dist.get_rank()
    _quant_layer_count = 0
    for name, layer in model.named_modules():
        # 使用配置判断是否量化该层
        if not quant_config.should_quantize(name, layer):
            continue

        # Skip layers whose weights have been released (e.g. adaln params in stripped checkpoint mode)
        if not hasattr(layer, 'weight') or layer.weight is None:
            continue

        # Guard against NPU quant_matmul out_features limit (e.g. H3 adaln_proj 96768 > 65535)
        if (device_type() == "npu"
                and getattr(layer, "weight", None) is not None
                and layer.weight.ndim == 2
                and layer.weight.shape[0] > NPU_QUANT_MATMUL_MAX_OUT_FEATURES):
            if rank == 0:
                logging.getLogger("matmul").info(
                    "Skipping NPU quant for %s: out_features=%d exceeds limit %d",
                    name, layer.weight.shape[0], NPU_QUANT_MATMUL_MAX_OUT_FEATURES,
                )
            continue

        # undo lora rename operation
        clean_name = name.replace(".base_layer", "")

        # Keep resident weights on NPU for Ascend 950 MXFP / fast quantization; avoid redundant D2H/H2D
        on_npu = layer.weight.device.type == "npu"
        w_src = layer.weight.data
        b_src = layer.bias.data if (hasattr(layer, 'bias') and layer.bias is not None) else None
        del layer.weight
        if hasattr(layer, 'bias') and layer.bias is not None:
            del layer.bias

        # 选择量化模块类型
        should_w4a4 = getattr(quant_config, "should_use_w4a4", None)
        if dtype == "mxfp8":
            from x_base.operator.npu_950.quant_linear_950 import Mxfp8LinearModule950
            quant_module = Mxfp8LinearModule950(w_src, b_src, name)
        elif dtype == "mxfp4":
            from x_base.operator.npu_950.quant_linear_950 import Mxfp4LinearModule950, Mxfp8LinearModule950
            mxfp4_scope = os.environ.get("XGEN_950_MXFP4_SCOPE", "all").strip().lower()
            is_qkvo = any(k in name for k in (".to_q", ".to_k", ".to_v", ".to_out"))
            if mxfp4_scope == "qkvo_mxfp8_ffn" and not is_qkvo:
                quant_module = Mxfp8LinearModule950(w_src, b_src, name)
            elif mxfp4_scope == "ffn_mxfp4_qkvo_mxfp8" and is_qkvo:
                quant_module = Mxfp8LinearModule950(w_src, b_src, name)
            elif mxfp4_scope == "ffn_mxfp4_qkvo_int8" and is_qkvo:
                quant_module = WeightQuantLinearModule(w_src if on_npu else w_src.npu(), b_src, name)
            elif mxfp4_scope == "down_mxfp4_rest_int8" and (".ff.net.2" not in name):
                quant_module = WeightQuantLinearModule(w_src if on_npu else w_src.npu(), b_src, name)
            elif mxfp4_scope == "mid_ffn_mxfp4_rest_int8":
                import re as _re
                _m = _re.search(r"transformer_blocks\.(\d+)\.", name)
                _blk = int(_m.group(1)) if _m else -1
                if is_qkvo or not (5 <= _blk <= 44) or (".ff." not in name):
                    quant_module = WeightQuantLinearModule(w_src if on_npu else w_src.npu(), b_src, name)
                else:
                    quant_module = Mxfp4LinearModule950(w_src, b_src, name)
            elif mxfp4_scope == "qkvo" and not is_qkvo:
                # Keep non-QKVO in BF16; restore deleted weight/bias and skip
                layer.weight = torch.nn.Parameter(w_src, requires_grad=False)
                if b_src is not None:
                    layer.bias = torch.nn.Parameter(b_src, requires_grad=False)
                del w_src, b_src
                continue
            else:
                quant_module = Mxfp4LinearModule950(w_src, b_src, name)
        elif dtype == "mxfp4_dual":
            from x_base.operator.npu_950.quant_linear_950 import Mxfp4DualScaleLinearModule950
            quant_module = Mxfp4DualScaleLinearModule950(w_src, b_src, name)
        elif 'w4a4' in dtype and callable(should_w4a4) and should_w4a4(name):
            quant_module = WeightQuantLinearModule_w4a4(w_src if on_npu else w_src.npu(), b_src, name)
        else:
            quant_module = WeightQuantLinearModule(w_src if on_npu else w_src.npu(), b_src, name)
        del w_src, b_src

        # 替换模块
        if '.' in clean_name:
            submodules, layer_name = clean_name.rsplit('.', 1)
            setattr(model.get_submodule(submodules), layer_name, quant_module)
        else:
            # 根层级层，直接设置在模型上
            setattr(model, clean_name, quant_module)
        del layer

        # D1: empty_cache every layer to prevent NPU caching allocator memory accumulation
        _quant_layer_count += 1
        torch.npu.empty_cache()

    return model


class QuantWanCausalConv3d(nn.Conv3d):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: Union[int, Tuple[int, int, int]],
            stride: Union[int, Tuple[int, int, int]] = 1,
            padding: Union[int, Tuple[int, int, int]] = 0,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self._padding = (self.padding[2], self.padding[2], self.padding[1], self.padding[1], 2 * self.padding[0], 0)
        self.padding = (0, 0, 0)

        self.quant_weight = True
        self.dilations = [1, 1, 1]

    def transform_5d_to_7d(self, weight_5d, n0=16, c0=32):
        n, c, d, h, w = weight_5d.shape
        n1 = n // n0
        c1 = c // c0
        weight_reshaped = weight_5d.reshape(n1, n0, c1, c0, d, h, w)
        weight_7d = weight_reshaped.permute(4, 2, 5, 6, 0, 1, 3).contiguous()

        return weight_7d

    def _quantize_on_init(self, re=True):
        original_weight = self.weight.data
        original_weight = original_weight.to(torch.bfloat16)

        weight_abs_max = torch.abs(original_weight).amax(dim=[1, 2, 3, 4])
        weight_scale = weight_abs_max / 127.0
        quant_weight = torch_npu.npu_quantize(
            original_weight, scales=weight_scale, zero_points=None, dtype=torch.qint8, axis=0, div_mode=True)
        quant_weight = self.transform_5d_to_7d(quant_weight)

        self.weight_quant = nn.Parameter(quant_weight, requires_grad=False)
        self.weight_scale = weight_scale

        self.quant_weight = False

    def forward(self, x, cache_x=None):
        # N C D H W
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            x = torch.cat([cache_x, x], dim=2)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        x = x.to(torch.bfloat16)

        x_int8, input_scale = turing_cloud_ops.cloud_dynamic_quant(x, smooth_scales=None, group_index=None, dst_type=2,
                                                                   is_symmetrical=True, quant_mode=1)

        if self.quant_weight:
            self._quantize_on_init()

        self.scale = (input_scale * self.weight_scale).to(torch.float32)
        output = turing_cloud_ops.cloud_conv3d_quant(
            x_int8,
            self.weight_quant,
            self.bias,
            self.scale,
            self.stride,
            self.padding,
            self.dilations,
        )
        return output


def enable_conv3d_quant(model):
    for name, layer in model.named_modules():
        if 'WanCausalConv3d' in layer.__class__.__name__:
            if layer.weight.shape[0] > 16 and layer.weight.shape[1] > 32:
                quant_module = QuantWanCausalConv3d(layer.in_channels, layer.out_channels, layer.kernel_size,
                                                    layer.stride, layer.padding)

                quant_module.weight.data.copy_(layer.weight.data)

                if layer.bias is not None:
                    quant_module.bias.data.copy_(layer.bias.data)
                elif quant_module.bias is not None:
                    quant_module.bias.data.zero_()
                if hasattr(layer, '_padding'):
                    quant_module._padding = layer._padding
                del layer

                submodules, layer_name = name.split('.')[:-1], name.split('.')[-1]
                setattr(model.get_submodule('.'.join(submodules)), layer_name, quant_module)
    return model


class MatmulManager:
    """量化管理器

    提供在线动态量化、VAE Conv3D 量化等功能。
    支持通过配置文件定制不同模型的量化策略。
    """

    def __init__(self):
        pass

    def enable_online_dynamic_quant(
            self,
            transformer,
            quant_config: Optional[QuantLayerConfig] = None,
            dtype: str = 'w8a8'
    ):
        """启用在线动态量化

        Args:
            transformer: 待量化的 transformer 模型
            quant_config: 量化配置，None 表示自动推断
            dtype: 量化精度 ('w8a8' 或 'w4a4')

        Returns:
            量化后的模型
        """
        try:
            cur_rank = dist.get_rank() if dist.is_initialized() else 0
            logging.info(f"Rank {cur_rank} start quantification.")

            # 自动推断配置
            if quant_config is None:
                config_name = quant_config_manager.detect_config_name(transformer)
                quant_config = quant_config_manager.get_config(config_name)
                logging.info(f"Rank {cur_rank} auto-detected quant config: {config_name}")

            model = enable_weight_quant_linear(transformer, quant_config, dtype=dtype)

            gc.collect()
            torch.npu.empty_cache()
            logging.info(f"Rank {cur_rank} finish quantification.")

        except Exception as e:
            logging.error(f"Quantization failed: {e}")
            raise ValueError("Dynamic weight modify model failed. Please try running the program again.")

        return model

    def enable_vae_conv3d_quant(self, vae):
        """启用 VAE Conv3D 量化

        Args:
            vae: VAE 模型

        Returns:
            量化后的 VAE 模型
        """
        try:
            logging.info(f"Rank {dist.get_rank()} start conv3d quantification.")

            model = enable_conv3d_quant(vae)

            gc.collect()
            torch.npu.empty_cache()
            logging.info(f"Rank {dist.get_rank()} finish conv3d quantification.")

        except Exception as e:
            logging.error(f"VAE Conv3D quantization failed: {e}")
            raise ValueError("Dynamic vae conv3d modify model failed. Please try running the program again.")

        return model

    def enable_vae_linear_quant(self, vae, dtype='int8'):
        """启用 VAE decoder Linear 层 W8A8 量化

        仅量化 decoder（ViT），不量化 encoder（纯 CNN）。
        Encoder 无 Linear 层，无需处理。

        Args:
            vae: VAE 模型
            dtype: 量化精度 ('int8', 'int4', 'mxfp4')

        Returns:
            量化后的 VAE 模型
        """
        try:
            cur_rank = dist.get_rank() if dist.is_initialized() else 0
            logging.info(f"Rank {cur_rank} start VAE Linear quantification.")

            # 自动推断配置
            config_name = quant_config_manager.detect_config_name(vae)
            if config_name is None:
                config_name = "minimax_h3_vae"
            quant_config = quant_config_manager.get_config(config_name)
            logging.info(f"Rank {cur_rank} VAE quant config: {config_name}")

            # CLI dtype → 内部 dtype 映射
            internal_dtype = {
                'int8': 'w8a8',
                'int4': 'w4a4',
                'mxfp4': 'mxfp4',
            }.get(dtype, dtype)

            if internal_dtype == 'mxfp4':
                raise ValueError(
                    "mxfp4 VAE quantization is not supported in this version. "
                    "Please use 'int8' or 'int4' instead."
                )

            # 只量化 decoder（ViT），encoder 是纯 CNN 无 Linear
            vae.decoder = enable_weight_quant_linear(vae.decoder, quant_config, dtype=internal_dtype)

            gc.collect()
            torch.npu.empty_cache()
            logging.info(f"Rank {cur_rank} finish VAE Linear quantification.")
        except Exception as e:
            logging.error(f"VAE Linear quantization failed: {e}")
            raise ValueError("VAE Linear quantization failed. Please try running the program again.")
        return vae


matmul_manager = MatmulManager()
