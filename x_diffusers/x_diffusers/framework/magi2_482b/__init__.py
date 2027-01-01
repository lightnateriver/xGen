"""xGen support for the MAGI-2 482B release (T2VA / I2VA / R2VA + PE). See adjacent LICENSE and NOTICE."""

from .enhancer import (
    I2V_TASK,
    PE_RESPONSE_MODES,
    T2V_TASK,
    LLMClient,
    OpenAICompatibleClient,
    PEConfig,
    PromptEnhancer,
    enhance_prompt,
    reset_default_enhancer,
)
from .magi2_config import Magi2Config, ModelConfig, load_config
from .pe_markdown import render_markdown
from .pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    TEXT_ENCODER_MODES,
    Magi2BasePipeline,
    Request,
    infer_task_type,
    validate_sp_topology,
)

__all__ = [
    "ASPECT_RATIOS",
    "FRAME_RATES",
    "I2V_TASK",
    "LLMClient",
    "Magi2BasePipeline",
    "Magi2Config",
    "ModelConfig",
    "OpenAICompatibleClient",
    "PEConfig",
    "PE_RESPONSE_MODES",
    "PromptEnhancer",
    "Request",
    "SIZES",
    "T2V_TASK",
    "TEXT_ENCODER_MODES",
    "enhance_prompt",
    "infer_task_type",
    "load_config",
    "render_markdown",
    "reset_default_enhancer",
    "validate_sp_topology",
]
