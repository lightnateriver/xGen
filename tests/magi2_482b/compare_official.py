"""Optional CPU comparison against a separate SandAI-org/MAGI-2 checkout at 7d76568.

Run this script in a fresh interpreter. The upstream CUDA-only FlashAttention call is
replaced by the dense PyTorch formula so the original transformer and sampler can run on CPU.
"""

import argparse
import os
import sys
import types
from importlib.machinery import ModuleSpec
from pathlib import Path
from unittest.mock import patch

import torch
from test_release import Magi2Transformer, run_latents, tiny_config, tiny_weights
from x_diffusers.framework.magi2_482b import Magi2Config


def dense_flash(q, k, v, *, softmax_scale, return_attn_probs):
    assert return_attn_probs
    repeat = q.size(2) // k.size(2)
    k, v = (t.float().repeat_interleave(repeat, dim=2).transpose(1, 2) for t in (k, v))
    scores = (q.float().transpose(1, 2) @ k.transpose(-2, -1)) * softmax_scale
    out = (scores.softmax(-1) @ v).transpose(1, 2)
    return out.to(q.dtype), scores.logsumexp(-1), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("official", type=Path, help="Local SandAI-org/MAGI-2 checkout")
    args = parser.parse_args()
    os.environ["MAGI2_CKPT_ROOT"] = str(args.official.resolve() / "ckpt")
    sys.path.insert(0, str(args.official.resolve()))
    torch.set_num_threads(1)
    # No fake module is installed in the generation path.
    flash = types.ModuleType("flash_attn")
    flash.__spec__ = ModuleSpec("flash_attn", loader=None)
    flash.flash_attn_func = dense_flash
    with patch.dict(sys.modules, flash_attn=flash):
        from inference.common.magi2_config import load_config
        from inference.pipeline import pipeline as upstream

        cfg = load_config(args.official / "configs/magi2.json")
        assert cfg.model_dump() == Magi2Config().model_dump()
        weights = tiny_weights()
        original = upstream.Magi2Transformer(tiny_config()).eval()
        port = Magi2Transformer(tiny_config()).eval()
        original.load_state_dict(weights, strict=True)
        port.load_state_dict(weights, strict=True)
        for mode in ("t2v", "i2v", "r2v"):
            expected = run_latents(original, mode, api=upstream)
            actual = run_latents(port, mode)
            err = [float((a - b).abs().max()) for a, b in zip(actual, expected)]
            print(f"{mode}: final video/audio max abs error = {err}")
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    main()
