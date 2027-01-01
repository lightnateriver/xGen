"""Pre-encode a MAGI-2 482B prompt (+ optional R2VA reference groups) with Qwen3.5-27B.

Supports plain UTF-8 prompts, official PE JSON captions (auto-rendered via ``pe_markdown``),
optional online PE expansion, and fast single-card NPU layer-streamed encoding (``--device npu-stream``).
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from x_diffusers.framework.magi2_482b.enhancer import PE_RESPONSE_MODES, PEConfig, enhance_prompt
from x_diffusers.framework.magi2_482b.pe_markdown import render_markdown
from x_diffusers.framework.magi2_482b.pipeline import groups_fingerprint
from x_diffusers.framework.magi2_482b.references import parse_groups
from x_diffusers.framework.magi2_482b.text_encoder import JointTextEncoder


def _resolve_device(choice: str) -> tuple[str, bool]:
    if choice == "cpu":
        return "cpu", False
    if choice == "npu-stream":
        import torch_npu  # noqa: F401
        return "npu:0", True
    if choice == "npu":
        import torch_npu  # noqa: F401
        return "npu:0", False
    if choice == "cuda":
        return "cuda:0", False
    # auto
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return "npu:0", True
    except Exception:
        pass
    if torch.cuda.is_available():
        return "cuda:0", True
    return "cpu", False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", "--model_path", required=True, type=Path)
    parser.add_argument("--prompt-file", "--prompt_file", required=True, type=Path,
                        help="Plain UTF-8 prompt (.txt) or official PE caption (.json)")
    parser.add_argument("--image", default=None, help="Optional I2VA first frame when --enhance-prompt is enabled")
    parser.add_argument("--reference-groups", "--reference_groups", default=None,
                        help="Optional R2VA reference groups JSON string or file path")
    parser.add_argument("--enhance-prompt", "--enhance_prompt", action="store_true",
                        help="Run official T2V/I2V prompt enhancement before Qwen3.5-27B encoding")
    parser.add_argument("--pe-base-url", "--pe_base_url", default=None)
    parser.add_argument("--pe-model", "--pe_model", default=None)
    parser.add_argument("--pe-api-key", "--pe_api_key", default=None)
    parser.add_argument("--pe-response-mode", "--pe_response_mode", choices=PE_RESPONSE_MODES, default=None)
    parser.add_argument("--device", choices=("auto", "npu-stream", "npu", "cuda", "cpu"), default="auto")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    raw = args.prompt_file.read_text(encoding="utf-8").strip()
    if not raw:
        parser.error("Prompt file is empty")
    prompt = render_markdown(raw) if args.prompt_file.suffix.lower() == ".json" else raw
    groups_raw = args.reference_groups
    if isinstance(groups_raw, str) and groups_raw.strip() and not groups_raw.lstrip().startswith("["):
        groups_raw = Path(groups_raw).read_text(encoding="utf-8")
    groups = parse_groups(groups_raw)
    if args.enhance_prompt and not groups:
        pe_cfg = PEConfig(
            api_key=args.pe_api_key,
            base_url=args.pe_base_url,
            model=args.pe_model,
            response_mode=args.pe_response_mode,
        )
        prompt = enhance_prompt(prompt, args.image, pe_config=pe_cfg)

    if args.output.suffix != ".safetensors":
        parser.error("Output must end with .safetensors")
    if args.output.exists() and not args.overwrite:
        parser.error(f"Output already exists (pass --overwrite to replace): {args.output}")

    dev, layer_offload = _resolve_device(args.device)
    encoder = JointTextEncoder(str(args.model_path / "text_encoder"), dev, offload=False, layer_offload=layer_offload)
    text = encoder.encode(prompt, groups).contiguous()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model": "Qwen3.5-27B",
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
    }
    if groups:
        metadata["groups_sha256"] = groups_fingerprint(groups)
    save_file({"text": text}, str(args.output), metadata=metadata)
    print(f"[magi2] saved text features {tuple(text.shape)} (device={dev}, layer_offload={layer_offload}) to {args.output}")


if __name__ == "__main__":
    main()
