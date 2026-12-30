"""Protocol definition for pluggable ComfyUI workflow blocks."""

from __future__ import annotations

from typing import Any, Dict, Literal, Protocol

from ..context import PipeContext
from ..graph import ComfyGraph

BlockStage = Literal["model", "pre_sampler", "post_decode"]


class WorkflowBlock(Protocol):
    """Interface implemented by every modular workflow block."""

    name: str
    stage: BlockStage

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        """Return True if this block should emit nodes for the given TaskSpec."""
        ...

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        """Mutate graph and update ctx channels in place."""
        ...
