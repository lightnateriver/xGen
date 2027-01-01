"""Command-line parameter definitions; resolved rules live in validation.py."""
H3_REFERENCE_IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
H3_REFERENCE_VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.webm', '.mkv'}
H3_REFERENCE_AUDIO_EXTS = {'.wav', '.mp3', '.flac', '.aac', '.ogg'}
H3_REFERENCE_LIMITS = {'image': 9, 'video': 3, 'audio': 3}
H3_REFERENCE_MAX_FILES = 12
H3_REFERENCE_MIN_SECONDS = 2
H3_REFERENCE_MAX_SECONDS = 15
H3_REFERENCE_IMAGE_MAX_EDGE = 5760
H3_REFERENCE_IMAGE_MAX_PIXELS = H3_REFERENCE_IMAGE_MAX_EDGE * H3_REFERENCE_IMAGE_MAX_EDGE
H3_REFERENCE_IMAGE_RESIZE_DEFAULT = "max"


import argparse

from x_diffusers.framework.h3_config import H3_KEEP_STEPS_DISABLED

H3_VAE_BACKENDS = ("legacy", "partition", "tiles")
H3_CUDA_PRESETS = ("none", "sage-fp8-full-parallel")
H3_CUDA_BOOL_OPTIONS = (
    "h3_cuda_conditioning_offload",
    "h3_cuda_reference_offload",
    "h3_cuda_phaa_fp8",
    "h3_cuda_phaa_direct_pack",
)
H3_CUDA_STARTUP_OPTIONS = H3_CUDA_BOOL_OPTIONS + (
    "h3_cuda_preset",
    "h3_cuda_dit_residency",
    "h3_cuda_refiner_ff_chunk_size",
    "h3_cuda_adaln_mode",
    "h3_cuda_adaln_dir",
    "h3_reference_image_short_edge",
    "h3_condition_overlap",
    "h3_condition_overlap_timeout",
    "h3_vae_torch_compile",
)
H3_OPTION_ALIASES = {
    "h3_" + name: "h3_cuda_" + name
    for name in ("conditioning_offload", "reference_offload", "dit_residency",
                 "refiner_ff_chunk_size")
}
H3_RETIRED_OPTIONS = ("h3_features", "h3_cuda_precision") + tuple(
    prefix + name for prefix in ("h3_", "h3_cuda_")
    for name in ("local_input", "local_output", "precompute_conditioning", "vision_sp",
                 "vae_encoder_parallel", "audio_encoder_parallel", "audio_decoder_parallel",
                 "input_refiner_sp", "input_refiner", "input_refiner_attention", "input_refiner_ffn", "dit_fusions")
)

H3_NPU_FUSION_FEATURES = (
    "swiglu",
    "gate_residual",
    "norm_quant",
    "rope",
    "phaa_layout",
    "laser_preprocess",
    "text_cache",
    "shared_qkv",
    "merge_quant",
)


def parse_args(namespace=None, mode="infer", *, bootstrap_environment=True, argv=None):
    parser = argparse.ArgumentParser(description="AscendX-Video inference script")

    parser = add_network_args(parser)
    parser = add_inference_args(parser)
    parser = add_wan_vace_args(parser)
    parser = add_minimax_h3_args(parser)
    parser = add_h3_refiner_arguments(parser)
    parser = add_h3_attention_arguments(parser)
    parser = add_magi2_482b_args(parser)
    parser = add_abilities_args(parser)
    if mode == "benchmark":
        parser = add_benchmark_args(parser)

    add_h3_aliases(parser)
    args = parser.parse_args(args=argv, namespace=namespace)
    if args.model != "MiniMax-H3" and args.atten is None:
        args.atten = "none"
    if args.model != "MiniMax-H3" and args.matmul_quant is None:
        args.matmul_quant = "none"
    from x_diffusers.adaptor.validation import (
        resolve_h3_npu_features,
        h3_reference_image_resize_mode,
    )

    try:
        resolve_h3_npu_features(args)
        args.h3_reference_image_resize_mode = h3_reference_image_resize_mode(args)
    except ValueError as error:
        parser.error(str(error))
    if bootstrap_environment:
        from .validation import bootstrap_cli_options

        bootstrap_cli_options(args)

    return args


def add_network_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="AscendX-Video network args")
    group.add_argument(
        "--model", type=str, default="Wan2.2-T2V-A14B", help="Model for inference."
    )
    group.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="Wan-AI/Wan2.2-T2V-14B-Diffusers",
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    group.add_argument(
        "--task_type",
        type=str,
        default="t2v",
        choices=["t2v", "i2v", "t2i", "t2va", "fl2va", "ref2va", "i2va", "r2va"],
        help="Task type (supports t2va, i2va, r2va for MAGI-2).",
    )
    group.add_argument(
        "--dtype", type=str, default="bf16", choices=["fp16", "bf16", "fp32"]
    )
    return parser


def add_inference_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="Inference args")
    group.add_argument(
        "--prompt",
        type=str,
        default="A cat and a dog baking a cake together",
        help="The text prompt for video generation.",
    )
    group.add_argument(
        "--negative_prompt",
        type=str,
        default="Briqht tones, overexposed, static",
        help="The negative text prompt for video generation.",
    )
    group.add_argument(
        "--height",
        type=int,
        default=480,
        help="The resolution for the generated video height.",
    )
    group.add_argument(
        "--width",
        type=int,
        default=832,
        help="The resolution for the generated video width.",
    )
    group.add_argument(
        "--frames", type=int, default=81, help="The length of the generated video."
    )
    group.add_argument(
        "--num_inference_steps",
        type=int,
        default=40,
        help="The number of steps for sampling.",
    )
    group.add_argument(
        "--true_cfg_scale",
        type=float,
        default=4.0,
        help="Guidance scale as defined in [Classifier-Free Diffusion Guidance]Classifier-free guidance is enabled by setting `true_cfg_scale > 1` and a provided `negative_prompt`",
    )
    group.add_argument(
        "--guidance_scale",
        type=float,
        default=None,
        help="The scale factor for the guidance term.",
    )
    group.add_argument(
        "--guidance_scale_2",
        type=float,
        default=None,
        help="The scale factor for the guidance_scale_2 term.",
    )
    group.add_argument(
        "--flow_shift",
        type=float,
        default=3.0,
        help="Shift factor for flow matching schedulers.",
    )
    group.add_argument(
        "--seed",
        type=int,
        default=42,
        help="The random seed for generating video, if None, we init a random seed.",
    )
    group.add_argument(
        "--save_fps",
        type=int,
        default=16,
        help="The frame of per sec for export videos.",
    )
    group.add_argument(
        "--save_path",
        type=str,
        default="./output.mp4",
        help="Path to save the generated video.",
    )
    group.add_argument(
        "--i2v_image_path",
        type=str,
        default="",
        help="The reference image for video generation",
    )
    group.add_argument(
        "--i2v_image_preprocess",
        type=str,
        default="wan",
        choices=["wan", "raw"],
        help="Whether to resize the original image and change the video resolution accordingly.",
    )
    group.add_argument(
        "--batch_input_dir",
        type=str,
        default="",
        help="Directory of batch input cases, each containing image.jpg and prompt.txt",
    )
    group.add_argument(
        "--batch_sample_size",
        type=int,
        default=0,
        help="Number of cases sampled with --seed; 0 processes the full dataset",
    )
    return parser


def add_wan_vace_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="Wan2.1 VACE args")
    group.add_argument(
        "--vace_task",
        type=str,
        default="",
        choices=[
            "t2v",
            "i2v",
            "v2lf",
            "flf2v",
            "random2v",
            "inpaint",
            "outpaint",
            "openpose",
            "iwri",
        ],
        help="The vace task to run.",
    )
    group.add_argument(
        "--image_path", type=str, default="", help="The image for vace video generation"
    )
    group.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="The path of the videos to be processed, separated by commas if there are multiple.",
    )
    group.add_argument(
        "--first_frame_path",
        type=str,
        default="",
        help="The first reference frame for video generation.",
    )
    group.add_argument(
        "--last_frame_path",
        type=str,
        default="",
        help="The last reference frame for video generation.",
    )
    group.add_argument(
        "--image_path_list",
        nargs="+",
        default=None,
        help="The image path list for the random2v task.",
    )
    group.add_argument(
        "--frame_indices",
        type=int,
        nargs="+",
        default=[0, 45, 70],
        help="Random indices of some frames for the random2v task.",
    )
    group.add_argument(
        "--directions",
        type=str,
        nargs="+",
        default=["left", "right"],
        help="The directions for the outpaint task.",
    )
    group.add_argument(
        "--expand_ratio",
        type=float,
        default=0.25,
        help="The expand ratio for the outpaint task.",
    )
    return parser


def add_minimax_h3_args(parser: argparse.ArgumentParser):
    add_h3_cuda_arguments(parser)
    add_h3_parallel_arguments(parser)
    group = parser.add_argument_group(title="MiniMax-H3 args")
    add_h3_npu_arguments(group)
    group.add_argument(
        "--h3_cuda_linear_tp",
        type=int,
        choices=(1, 2),
        default=1,
        help="Experimental CUDA H3: TP2 linear projections with unchanged SP8 attention; BF16 pair communication",
    )
    group.add_argument(
        "--h3_cuda_conditioning_offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Experimental CUDA FP8 Ref2VA memory option: stage DiT on CPU during text/vision conditioning, then restore unchanged weights before DiT. Default off; incurs D2H/H2D transfers.",
    )
    group.add_argument(
        "--h3_cuda_refiner_ff_chunk_size",
        type=int,
        default=0,
        help="Experimental CUDA FP8 Ref2VA input-refiner FFN token chunk size (128..32768, multiple of 128). Zero preserves the original FFN; 8192 bounds temporaries without changing attention or weights.",
    )
    group.add_argument(
        "--h3_cuda_reference_offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Experimental CUDA FP8 Ref2VA: keep DiT on CPU through reference VAE encoding, restore before first DiT. Requires conditioning_offload; default keeps its original restore-after-Qwen boundary.",
    )
    group.add_argument(
        "--h3_turbo8",
        action="store_true",
        help="Experimental LightX2V 768p preset with prepared Base assets",
    )
    group.add_argument(
        "--h3_turbo_sla_lora",
        type=str,
        default=None,
        help="Native LightX2V FL2VA 768p Turbo-SLA safetensors. Requires 4 steps, BF16, "
        "atten=none and full-KV Ulysses. Uses a portable BF16 sparse reference backend.",
    )
    group.add_argument(
        "--keyframe_image",
        type=str,
        default="",
        help="First keyframe image path for the fl2va task.",
    )
    group.add_argument(
        "--keyframe_last_image",
        type=str,
        default="",
        help="Last keyframe image path for the fl2va_last_frame task.",
    )
    group.add_argument(
        "--reference_paths",
        nargs="+",
        default=None,
        help="Reference media paths for the ref2va task (images, videos, or audio files).",
    )
    group.add_argument(
        "--h3_reference_image_short_edge",
        type=int,
        default=None,
        help="Ref2VA Base fixed image short edge: 32..2048, multiple of 32; overrides default max sizing",
    )
    from x_diffusers.framework.h3_config import REFERENCE_RESIZE_MODES

    group.add_argument(
        "--h3_reference_image_resize_mode",
        choices=REFERENCE_RESIZE_MODES,
        default=None,
        help="Ref2VA Base image sizing: diffusers, max (default; short edge capped at 2048), or match; fixed short edge takes precedence when mode is unset",
    )
    group.add_argument(
        "--audio_save_path",
        type=str,
        default="",
        help="Path to save the generated audio. If empty, derived from --save_path.",
    )
    group.add_argument(
        "--rope_table_cache",
        action="store_true",
        default=False,
        help="Enable RoPE table cache: reuse cos/sin frequency tables "
        "across denoise steps when position_ids are unchanged. "
        "Only effective for MiniMax-H3 model.",
    )
    return parser


def add_benchmark_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="Benchmarking args")
    group.add_argument("--config", type=str, required=True)
    return parser


def add_abilities_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="Inference abilities")

    group.add_argument("--sp", type=int, default=1, help="Sequence parallel number.")
    group.add_argument(
        "--ulysses_degree",
        type=int,
        default=None,
        help="Ulysses sequence parallel number.",
    )
    group.add_argument(
        "--ring_degree", type=int, default=None, help="Ring sequence parallel number."
    )
    group.add_argument("--phaa_num", type=int, default=0, help="PHAA number.")
    group.add_argument(
        "--turbo_mode",
        type=str,
        default="default",
        choices=["default", "faiz", "next_faiz"],
        help="Use different turbo mode inference.",
    )
    group.add_argument(
        "--vae_lightning",
        type=str,
        default="none",
        choices=["none", "decoder", "encoder", "encoder_and_decoder"],
        help="Non-H3 Light VAE target: none/decoder/encoder/encoder_and_decoder. MiniMax-H3 uses --h3_vae_backend partition instead.",
    )
    group.add_argument(
        "--vae_output_dir",
        type=str,
        default="",
        help="Codec output result directory name. If not specified, the results will not be saved. Currently this only applies to the encoder.",
    )
    group.add_argument(
        "--h3_vae_backend",
        choices=H3_VAE_BACKENDS,
        default=None,
        help="H3 VAE decode: legacy keeps the existing path; partition splits the canvas across ranks; tiles dispatches the VAE's existing tiles with streaming output. Recommended CUDA FP8 profiles default to tiles; other offline paths default to legacy.",
    )
    group.add_argument(
        "--h3_vae_torch_compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Opt-in Torch Compiler for the CUDA tiles H3 VAE decoder tile subgraph; default off and CUDA-only.",
    )
    group.add_argument(
        "--h3_vae_model_path",
        default=None,
        help="Optional Diffusers VAE component source override; otherwise use the main model's component index.",
    )
    group.add_argument(
        "--vae_pad_mode",
        type=str,
        default="all_sides_valid",
        choices=["none", "tail_only", "all_sides", "all_sides_valid"],
        help="Padding strategy when VAE parallel acceleration is enabled.",
    )
    group.add_argument(
        "--vae_pad_content",
        type=str,
        default="constant",
        choices=["constant", "reflect", "replicate"],
        help="The padding value when VAE parallel acceleration is enabled and `vae_pad_mode = all_sides`.",
    )
    group.add_argument(
        "--vae_pad_latent_size",
        type=int,
        default=8,
        help="Latent space padding size when VAE parallel acceleration is enabled.",
    )
    group.add_argument(
        "--vae_use_blend",
        action="store_true",
        default=False,
        help="Whether to perform linear blending on overlapping boundaries when VAE parallel acceleration is enabled.",
    )
    group.add_argument(
        "--frame_interpolation",
        action="store_true",
        default=False,
        help="Frame interpolation without using sr model.",
    )
    group.add_argument(
        "--frame_interpolation_sr",
        action="store_true",
        default=False,
        help="Frame interpolation using sr model.",
    )
    group.add_argument(
        "--frame_model_path",
        type=str,
        default="./weights/IFRNet_S_Vimeo90K.pth",
        help="Frame interpolation Model Path.",
    )
    group.add_argument("--x", action="store_true", default=False, help="Use x model")
    group.add_argument(
        "--x_model_path",
        type=str,
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers_x",
        help="Path to x model",
    )
    group.add_argument(
        "--x_model_path_2",
        type=str,
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers_x_2",
        help="Path to x model",
    )
    group.add_argument(
        "--joint", action="store_true", default=False, help="Use joint inference"
    )
    group.add_argument(
        "--ten_second",
        action="store_true",
        default=False,
        help="Generate ten second video",
    )
    group.add_argument(
        "--ten_second_model_id_t2v",
        type=str,
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers",
        help="Wan2.2_t2v_path",
    )
    group.add_argument(
        "--ten_second_model_path",
        type=str,
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers_x",
        help="Wan2.2_t2v_distill_path",
    )
    group.add_argument(
        "--ten_second_model_path_2",
        type=str,
        default="Wan-AI/Wan2.1-T2V-14B-Diffusers_x_2",
        help="Wan2.2_t2v_distill_path_2",
    )
    group.add_argument(
        "--pusa_lora",
        type=str,
        default="Wan-AI/pytorch_lora_weights_high.safetensors",
        help="pusa_lora",
    )
    group.add_argument(
        "--pusa_lora2",
        type=str,
        default="Wan-AI/pytorch_lora_weights_low.safetensors",
        help="pusa_lora2",
    )
    group.add_argument(
        "--joint_model_path",
        type=str,
        default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers_joint",
        help="Path to joint model",
    )
    parser.add_argument(
        "--fsdp",
        type=str,
        nargs="?",
        const="all",
        choices=["all", "text_encoder", "transformer"],
        help="Enable Fully Sharded Data Parallel (FSDP). "
        "The default is the all model, with options for text_encoder and transformer models",
    )
    group.add_argument(
        "--atten",
        choices=[
            "none",
            "cudnn",
            "sage",
            "laser",
            "vc",
            "rainfusion",
            "sparse",
            "mxfp4",
            "sparge",
            "npu_fa",
            "npu_quant_fa",
            "npu_bsa",
        ],
        default=None,
        help="Attention policy: none (base), cudnn (CUDA dense), sage, laser, vc, rainfusion, sparse, mxfp4, sparge, npu_fa, npu_quant_fa, npu_bsa. Omitted uses the model recipe.",
    )
    group.add_argument(
        "--rainfusion_ratio",
        default=0.0,
        type=float,
        help="The ratio of skip timesteps of rainfusion attention."
        "If num_inference_steps is 40 and rainfusion_ratio is 0.375, the skip_timesteps is 15.",
    )
    group.add_argument(
        "--rainfusion_sparsity",
        default=0.8,
        type=float,
        help="Sparsity ratio for rainfusion rf_v2 attention. Higher = more blocks dropped = faster. Range [0, 1).",
    )
    group.add_argument(
        "--ada_sparsity",
        default=0.7,
        type=float,
        help="Proportion of invalid/uncomputed elements in the attention matrix",
    )
    group.add_argument(
        "--matmul_quant",
        choices=["none", "fp8", "int8", "int4", "mxfp8", "mxfp4", "mxfp4_dual"],
        default=None,
        help="Model Linear quantization policy; omitted uses the model recipe. NPU 950DT supports int8, mxfp8, mxfp4, mxfp4_dual. Model rules preserve sensitive layers.",
    )
    group.add_argument(
        "--conv3d_w8a8",
        action="store_true",
        default=False,
        help="Enable conv3d quantization (A8W8)",
    )
    group.add_argument(
        "--vae_matmul_quant",
        type=str,
        default="none",
        choices=["none", "int8", "int4", "mxfp4"],
        help="VAE decoder Linear quantization dtype (default: none)",
    )
    group.add_argument(
        "--rope_fused",
        action="store_true",
        default=False,
        help="Enable fused rope operator",
    )
    group.add_argument(
        "--adaln_cache_file",
        type=str,
        default=None,
        help="Path to precomputed AdaLN cache file (safetensors). "
        "Enables AdaLN schedule cache: loads all tables at init time, "
        "skips adaln_proj computation during inference. Cache miss = error.",
    )
    group.add_argument(
        "--adaln_offload",
        action="store_true",
        default=False,
        help="NOT YET IMPLEMENTED — AdaLN weight offload (no effect, kept for future use)",
    )
    group.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help="Path to a custom transformer checkpoint directory (containing "
        "safetensors index file). When set, transformer weights are loaded "
        "from this directory instead of the default pretrained_model_name_or_path/transformer/. "
        "Can be used alone (full checkpoint, adaln computed on-the-fly) or together "
        "with --adaln_cache_file (pre-stripped checkpoint + cache for memory optimization).",
    )
    group.add_argument(
        "--h3_nvfp4_checkpoint",
        type=str,
        default=None,
        help="Experimental CUDA FL2VA path to a FastVideo pruned NVFP4 safetensors file.",
    )
    group.add_argument(
        "--h3_nvfp4_resident",
        action="store_true",
        help="Keep the packed CUDA H3 DiT on device instead of streaming blocks from CPU.",
    )
    group.add_argument(
        "--h3_nvfp4_compile",
        action="store_true",
        help="Experimentally compile repeated resident CUDA H3 DiT blocks.",
    )
    group.add_argument(
        "--h3_cuda_vae_sp",
        action="store_true",
        help="Experimentally use existing H3 VAE sequence parallel decode on CUDA.",
    )
    group.add_argument(
        "--lora_path_list",
        nargs="+",
        default=None,
        help="List of path to load lora weights.",
    )
    group.add_argument(
        "--lora_scale_weight_list",
        nargs="+",
        default=None,
        help="List of lora scale weights.",
    )
    group.add_argument(
        "--lora_transformer_list",
        nargs="+",
        default=None,
        type=int,
        choices=[0, 1, 2],
        help="The list of which transformer need load lora, 0 means all transformer, 1 means transformer_1, 2 means transformer_2.",
    )
    group.add_argument(
        "--fuse_lora", action="store_true", default=False, help="Fuse lora weights."
    )
    group.add_argument(
        "--server", action="store_true", default=False, help="Use API server"
    )
    group.add_argument(
        "--inf_vram_blocks_num",
        type=int,
        default=0,
        help="if > 0, enable Inifinity VRAM and sets the number of blocks to keep in VRAM. 0 disables offloading",
    )
    group.add_argument("--seedvr2_model_dir", type=str, default="../weights/SeedVR2")
    group.add_argument(
        "--seedvr2_model_name", type=str, default="seedvr2_ema_7b_fp16.safetensors"
    )
    group.add_argument(
        "--adopt_sr",
        action="store_true",
        default=False,
        help="if adopt super-resolution",
    )
    group.add_argument(
        "--resolution",
        type=int,
        default=1080,
        choices=[1080, 720],
        help="generate video with specified resolution.",
    )
    group.add_argument(
        "--ada_brighten",
        action="store_true",
        default=False,
        help="Adaptively adjusts and restores input image brightness for video generation",
    )
    group.add_argument(
        "--save_memory",
        action="store_true",
        default=False,
        help="apply save memory for offloadmanager",
    )
    group.add_argument(
        "--cfg_parallel_size",
        default=1,
        type=int,
        choices=[1, 2],
        help="Number of cfg parallel, 1 means not use cfg parallel",
    )
    group.add_argument(
        "--text_encoder_tp",
        type=int,
        default=1,
        help="Tensor parallel size for text encoder (e.g. Qwen3-VL). "
        "Splits text encoder weights across NPU cards. "
        "Conflicts with --fsdp text_encoder/all.",
    )
    group.add_argument(
        "--cache_dit",
        action="store_true",
        default=False,
        help="use cache_dit",
    )
    return parser


def add_h3_attention_arguments(parser, *, offline=True):
    group = parser.add_argument_group(
        "Experimental H3 Base attention (disabled by default)"
    )
    group.add_argument(
        "--h3_attention", choices=("legacy", "spark", "veda"), default="legacy"
    )
    group.add_argument(
        "--h3_veda_predictor", default=None, help="Published Veda predictor safetensors"
    )
    if offline:
        group.add_argument(
            "--h3_veda_sparsity",
            type=float,
            choices=(0.7, 0.9),
            default=0.9,
            help="Experimental Veda nominal block sparsity",
        )
    return parser


def add_h3_cuda_arguments(parser, *, service=False):
    group = parser.add_argument_group("Composable CUDA H3 options")
    group.add_argument(
        "--h3_cuda_preset",
        choices=H3_CUDA_PRESETS,
        default=None,
        help="CUDA H3 Base defaults to sage-fp8-full-parallel; none disables the preset",
    )
    group.add_argument(
        "--h3_cuda_adaln_mode",
        choices=("auto", "table", "owner"),
        default=None,
        help="CUDA AdaLN: auto selects tables for the full Sage preset; owner retains rank-owned weights",
    )
    group.add_argument(
        "--h3_cuda_adaln_dir",
        default=None,
        help="Prepared CUDA AdaLN directory; defaults to MODEL/xgen-adaln/fl2va|ref2va",
    )
    group.add_argument(
        "--h3_cuda_dit_residency",
        choices=("resident", "conditioning", "reference", "auto"),
        default=None,
        help="H3 Base DiT placement (default: resident). NPU Ref2VA auto selects resident/reference from normalized inputs; conditioning/reference explicitly stage weights on CPU.",
    )
    group.add_argument(
        "--h3_cuda_phaa_fp8",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override PHAA FP8 wire; omitted inherits XGEN_PHAA_FP8",
    )
    group.add_argument(
        "--h3_cuda_phaa_direct_pack",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Read mixed QKV strides directly, avoiding BF16 contiguous copies",
    )
    if service:
        for name in H3_CUDA_BOOL_OPTIONS:
            if name not in (
                "h3_cuda_phaa_fp8",
                "h3_cuda_phaa_direct_pack",
            ):
                group.add_argument(
                    "--" + name, action=argparse.BooleanOptionalAction, default=None
                )
        group.add_argument("--h3_cuda_refiner_ff_chunk_size", type=int, default=None)
    return parser


def add_h3_aliases(parser):
    """Aliases use one argparse destination and preserve explicit --no-* values."""
    if "--h3_noise_mode" not in parser._option_string_actions:
        parser.add_argument(
            "--h3_noise_mode", choices=("omni", "legacy"), default="omni",
            help="NPU Base T2VA/FL2VA/Ref2VA: restart the CPU generator for each Omni noise stream "
                 "or use the previous single sequential generator.",
        )
    if "--h3_final_adaln" not in parser._option_string_actions:
        parser.add_argument(
            "--h3_final_adaln", choices=("int8", "bf16"), default="int8",
            help="NPU Base T2VA/FL2VA/Ref2VA schedule cache: Omni W8A8 output projection (default) "
                 "or the original BF16 final rows. Does not change DiT block tables.",
        )
    if "--h3_keep_steps" not in parser._option_string_actions:
        parser.add_argument(
            "--h3_keep_steps", "--keep_steps", type=int, default=H3_KEEP_STEPS_DISABLED,
            help=(
                "Ref2VA on NPU: retain video reference frames for these leading DiT steps. "
                f"{H3_KEEP_STEPS_DISABLED} disables this feature and is the default."
            ),
        )
    if "--h3_condition_overlap" not in parser._option_string_actions:
        parser.add_argument(
            "--h3_condition_overlap",
            action=argparse.BooleanOptionalAction,
            default=argparse.SUPPRESS,
            help="EXPERIMENTAL: overlap Ref2VA text/vision and reference VAE encoding on CUDA/NPU; defaults off",
        )
        parser.add_argument(
            "--h3_condition_overlap_timeout",
            type=float,
            default=argparse.SUPPRESS,
            help="Seconds to join reference encoding/CPU collectives (default600); not a DiT or whole-request timeout",
        )
    for public, legacy in H3_OPTION_ALIASES.items():
        for prefix in ("--", "--no-"):
            old, new = (prefix + legacy, prefix + public)
            action = parser._option_string_actions.get(old)
            if action is not None and new not in parser._option_string_actions:
                action.option_strings.append(new)
                parser._option_string_actions[new] = action
    return parser


def add_h3_npu_arguments(group):
    group.add_argument(
        "--h3-opts",
        "--h3_opts",
        default=None,
        help="NPU H3 fusions: comma-separated names, all, none or -feature. Defaults to H3_OPT_FEATURES.",
    )
    for name in H3_NPU_FUSION_FEATURES:
        flag = "--h3-opt-" + name.replace("_", "-")
        group.add_argument(
            flag,
            "--h3_opt_" + name,
            dest="h3_opt_" + name,
            action=argparse.BooleanOptionalAction,
            default=None,
        )


def add_h3_parallel_arguments(parser):
    group = parser.add_argument_group("Experimental H3 DiT parallelism")
    group.add_argument(
        "--h3_parallel_mode",
        choices=("sp", "tp_cp", "tp_cp_shared", "tp_sp"),
        default="sp",
    )
    group.add_argument("--h3_dit_tp", type=int, default=1)
    group.add_argument("--h3_tp_comm", choices=("bf16", "fp8"), default="bf16")
    group.add_argument("--h3_cp_comm", choices=("auto", "bf16", "fp8"), default="auto")
    group.add_argument(
        "--h3_tp_comm_chunk_elements",
        type=int,
        default=262144,
        help="FP8 TP packet elements (128..4194304, multiple of 128); larger packets use more scratch memory. Default preserves the initial implementation.",
    )
    group.add_argument(
        "--h3_parallel_warmup_mib",
        type=int,
        default=0,
        help="Experimental: initialize DiT collectives before weights move to CUDA; CP buffer MiB per rank (0 disables, maximum 1024). Initialization only, requires tp_cp.",
    )
    return parser


def add_h3_refiner_arguments(parser):
    group = parser.add_argument_group("Experimental H3 Refiner (disabled by default)")
    group.add_argument(
        "--h3_refiner",
        action="store_true",
        help="EXPERIMENTAL: H3 latent -> Regenerate 2K; restart to disable",
    )
    group.add_argument(
        "--h3_refiner_weights", default=None, help="Open-H3-Regenerate-2K source bundle"
    )
    group.add_argument(
        "--h3_refiner_prepared",
        default=None,
        help="Prepared Refiner transformer and AdaLN assets",
    )
    group.add_argument("--h3_refiner_seconds", type=int, choices=(5, 10, 15), default=5)
    group.add_argument(
        "--h3_refiner_loading", choices=("prefetch", "sync"), default="prefetch"
    )
    return parser


def add_magi2_482b_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group(title="MAGI-2 482B args (T2VA / I2VA / R2VA + PE)")
    group.add_argument(
        "--prompt_file",
        "--prompt-file",
        dest="prompt_file",
        type=str,
        default=None,
        help="MAGI-2 prompt file (.txt or official PE .json caption).",
    )
    group.add_argument(
        "--magi2_resolution",
        "--magi2-resolution",
        dest="magi2_resolution",
        choices=("540p", "720p"),
        default=None,
        help="MAGI-2 native resolution tier (540p or 720p).",
    )
    group.add_argument(
        "--magi2_aspect_ratio",
        "--magi2-aspect-ratio",
        dest="magi2_aspect_ratio",
        choices=("16:9", "9:16", "4:3", "3:4", "1:1", "21:9"),
        default=None,
        help="MAGI-2 output aspect ratio.",
    )
    group.add_argument(
        "--magi2_fps",
        "--magi2-fps",
        dest="magi2_fps",
        type=float,
        choices=(25.0, 12.5),
        default=25.0,
        help="MAGI-2 frame rate (25 or 12.5 fps).",
    )
    group.add_argument(
        "--magi2_seconds",
        "--magi2-seconds",
        dest="magi2_seconds",
        type=float,
        default=10.0,
        help="MAGI-2 clip duration in seconds (recommended 4-30s, default 10s).",
    )
    group.add_argument(
        "--magi2_video_decoder",
        "--magi2-video-decoder",
        dest="magi2_video_decoder",
        choices=("turbo", "wan"),
        default="turbo",
        help="MAGI-2 video decoder backend (turbo Turbo-VAED or wan Wan2.2 VAE).",
    )
    group.add_argument(
        "--magi2_block_prefetch",
        "--magi2-block-prefetch",
        dest="magi2_block_prefetch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable xGen two-slot MoE BlockPrefetch for 64 GiB 910B3 nodes.",
    )
    group.add_argument(
        "--magi2_pin_memory",
        "--magi2-pin-memory",
        dest="magi2_pin_memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use pinned host staging buffers with MAGI-2 BlockPrefetch.",
    )
    group.add_argument(
        "--magi2_enhance_prompt",
        "--magi2-enhance-prompt",
        dest="magi2_enhance_prompt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable LLM/VLM Prompt Enhancement via any OpenAI-compatible API (skipped for R2VA).",
    )
    group.add_argument("--magi2_pe_base_url", "--magi2-pe-base-url", dest="magi2_pe_base_url", type=str, default=None,
                       help="Third-party OpenAI-compatible PE API base URL (overrides MAGI2_PE_BASE_URL).")
    group.add_argument("--magi2_pe_model", "--magi2-pe-model", dest="magi2_pe_model", type=str, default=None,
                       help="Third-party PE LLM/VLM model name (overrides MAGI2_PE_MODEL).")
    group.add_argument("--magi2_pe_api_key", "--magi2-pe-api-key", dest="magi2_pe_api_key", type=str, default=None,
                       help="Third-party PE API key (overrides MAGI2_PE_API_KEY).")
    group.add_argument("--magi2_pe_response_mode", "--magi2-pe-response-mode", dest="magi2_pe_response_mode",
                       choices=("auto", "json_schema", "json_object", "none"), default=None,
                       help="Structured output mode for third-party PE endpoint.")
    group.add_argument(
        "--magi2_text_encoder_mode",
        "--magi2-text-encoder-mode",
        dest="magi2_text_encoder_mode",
        choices=("auto", "npu-stream", "cpu", "device"),
        default="auto",
        help="Qwen3.5-27B text encoder placement mode.",
    )
    group.add_argument(
        "--magi2_text_features",
        "--magi2-text-features",
        dest="magi2_text_features",
        type=str,
        default=None,
        help="Optional pre-encoded Qwen3.5-27B .safetensors feature path.",
    )
    group.add_argument(
        "--magi2_reference_groups",
        "--magi2-reference-groups",
        dest="magi2_reference_groups",
        type=str,
        default=None,
        help="MAGI-2 R2VA reference_groups JSON array string or JSON file path.",
    )
    group.add_argument(
        "--magi2_save_latents",
        "--magi2-save-latents",
        dest="magi2_save_latents",
        action="store_true",
        default=False,
        help="Save raw denoised MAGI-2 audio/video latents alongside MP4 output.",
    )
    return parser
