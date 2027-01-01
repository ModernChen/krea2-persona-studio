"""Pluggable workflow blocks for comfy_modular."""

from .base import WorkflowBlock
from .h3_fun_controlnet import (
    H3_FUN_CONTROLNET_DEFAULT_PATCH,
    H3_FUN_CONTROLNET_HF_PATH,
    H3_FUN_CONTROLNET_HF_REPO,
    H3FunControlNetBlock,
)
from .krea2_controlnet import Krea2ControlNetBlock
from .krea2_edit import Krea2EditBlock
from .krea2_nag import Krea2NAGBlock
from .krea2_style import Krea2StyleTransferBlock
from .lora_stack import LoraStackBlock
from .motion_context import MotionContextPostBlock, MotionContextPreBlock
from .rewriter import build_local_rewrite_graph, maybe_rewrite_prompt
from .upscale import UpscaleBlock

__all__ = [
    "H3_FUN_CONTROLNET_DEFAULT_PATCH",
    "H3_FUN_CONTROLNET_HF_PATH",
    "H3_FUN_CONTROLNET_HF_REPO",
    "H3FunControlNetBlock",
    "Krea2ControlNetBlock",
    "Krea2EditBlock",
    "Krea2NAGBlock",
    "Krea2StyleTransferBlock",
    "LoraStackBlock",
    "MotionContextPostBlock",
    "MotionContextPreBlock",
    "UpscaleBlock",
    "WorkflowBlock",
    "build_local_rewrite_graph",
    "maybe_rewrite_prompt",
]
