"""Protocol definition for ComfyUI ModelAdapters."""

from __future__ import annotations

from typing import Any, Dict, Protocol, Tuple

from ..context import PipeContext
from ..graph import ComfyGraph


class ModelAdapter(Protocol):
    """Encapsulates model-family loaders, conditioning, sampling, decoding, and saving."""

    name: str
    default_task: str
    supported_tasks: Tuple[str, ...]

    def build_loaders(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        ...

    def build_conditioning(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        ...

    def build_sampler(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        ...

    def build_decode(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        ...

    def build_save(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        ...
