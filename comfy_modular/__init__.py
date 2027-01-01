"""Modular ComfyUI API & UI Workflow Compiler and Headless Execution Client.

Provides a semantic graph builder (ComfyGraph + PipeContext), pluggable
functional blocks, model adapters, automatic ComfyUI UI canvas export,
and a stdlib-only HTTP/WebSocket client for Colab or local ComfyUI servers.
"""

from .client import ComfyAPIError, ComfyClient, ComfyMonitor, RunResult, StatsTracker
from .compiler import CompiledWorkflow, WorkflowCompiler, create_default_compiler
from .context import N_ENC, N_SAMP, N_SAVE, NodeRef, PipeContext, resolve_dimensions
from .gpu_profile import (
    DEFAULT_TELA_VERSION,
    TELA_SUPPORTED_ARCHES,
    detect_gpu_tier,
    resolve_h3_backend,
    resolve_tela_quant,
    resolve_video_quality,
)
from .graph import ComfyGraph, GraphNode, GraphValidationError
from .tela_client import (
    PLATO_KEY_PRESETS,
    TELA_DIT_SPECS,
    TELA_FUN_CONTROLNET_SPEC,
    TelaClient,
    TelaError,
    build_tela_render_command,
    resolve_tela_size_from_mp,
    run_tela_render_cli,
)
from .ui_exporter import export_ui_workflow

__all__ = [
    "ComfyAPIError",
    "ComfyClient",
    "ComfyGraph",
    "ComfyMonitor",
    "CompiledWorkflow",
    "DEFAULT_TELA_VERSION",
    "GraphNode",
    "GraphValidationError",
    "N_ENC",
    "N_SAMP",
    "N_SAVE",
    "NodeRef",
    "PLATO_KEY_PRESETS",
    "PipeContext",
    "RunResult",
    "StatsTracker",
    "TELA_DIT_SPECS",
    "TELA_FUN_CONTROLNET_SPEC",
    "TELA_SUPPORTED_ARCHES",
    "TelaClient",
    "TelaError",
    "WorkflowCompiler",
    "build_tela_render_command",
    "create_default_compiler",
    "detect_gpu_tier",
    "export_ui_workflow",
    "resolve_dimensions",
    "resolve_h3_backend",
    "resolve_tela_quant",
    "resolve_tela_size_from_mp",
    "resolve_video_quality",
    "run_tela_render_cli",
]
