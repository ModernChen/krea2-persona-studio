"""Modular ComfyUI API & UI Workflow Compiler and Headless Execution Client.

Provides a semantic graph builder (ComfyGraph + PipeContext), pluggable
functional blocks, model adapters, automatic ComfyUI UI canvas export,
and a stdlib-only HTTP/WebSocket client for Colab or local ComfyUI servers.
"""

from .client import ComfyAPIError, ComfyClient, ComfyMonitor, RunResult, StatsTracker
from .compiler import CompiledWorkflow, WorkflowCompiler, create_default_compiler
from .context import N_ENC, N_SAMP, N_SAVE, NodeRef, PipeContext, resolve_dimensions
from .gpu_profile import detect_gpu_tier, resolve_video_quality
from .graph import ComfyGraph, GraphNode, GraphValidationError
from .ui_exporter import export_ui_workflow

__all__ = [
    "ComfyAPIError",
    "ComfyClient",
    "ComfyGraph",
    "ComfyMonitor",
    "CompiledWorkflow",
    "GraphNode",
    "GraphValidationError",
    "N_ENC",
    "N_SAMP",
    "N_SAVE",
    "NodeRef",
    "PipeContext",
    "RunResult",
    "StatsTracker",
    "WorkflowCompiler",
    "create_default_compiler",
    "detect_gpu_tier",
    "export_ui_workflow",
    "resolve_dimensions",
    "resolve_video_quality",
]
