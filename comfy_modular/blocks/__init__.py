"""Pluggable workflow blocks for comfy_modular."""

from .base import WorkflowBlock
from .lora_stack import LoraStackBlock

__all__ = ["LoraStackBlock", "WorkflowBlock"]
