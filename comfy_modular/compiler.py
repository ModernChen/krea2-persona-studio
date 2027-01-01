"""WorkflowCompiler: orchestrates ModelAdapters, WorkflowBlocks, and exporters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .adapters.base import ModelAdapter
from .blocks.base import WorkflowBlock
from .context import CONTRACT_NODE_IDS, PipeContext
from .graph import ComfyGraph
from .ui_exporter import export_ui_workflow


@dataclass
class CompiledWorkflow:
    """Result returned by WorkflowCompiler.compile()."""

    graph: ComfyGraph
    api_prompt: Dict[str, Dict[str, Any]]
    ui_workflow: Optional[Dict[str, Any]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class WorkflowCompiler:
    """Registry-driven compiler that turns a TaskSpec dict into a validated ComfyUI graph."""

    def __init__(self) -> None:
        self._adapters: Dict[str, ModelAdapter] = {}
        self._blocks: List[WorkflowBlock] = []

    def register_adapter(self, adapter: ModelAdapter) -> None:
        self._adapters[adapter.name] = adapter

    def register_block(self, block: WorkflowBlock) -> None:
        self._blocks.append(block)

    def get_adapter(self, name: str) -> ModelAdapter:
        if name not in self._adapters:
            available = ", ".join(sorted(self._adapters)) or "(none)"
            raise KeyError(f"Unknown adapter '{name}'. Registered adapters: {available}")
        return self._adapters[name]

    def list_adapters(self) -> List[str]:
        return sorted(self._adapters.keys())

    def list_blocks(self) -> List[Dict[str, str]]:
        return [{"name": b.name, "stage": b.stage} for b in self._blocks]

    def _run_stage_blocks(
        self,
        stage: str,
        graph: ComfyGraph,
        ctx: PipeContext,
        spec: Dict[str, Any],
        applied: List[str],
    ) -> None:
        for block in self._blocks:
            if block.stage != stage:
                continue
            if block.is_enabled(spec):
                before_keys = set(graph.nodes.keys())
                block.apply(graph, ctx, spec)
                if set(graph.nodes.keys()) != before_keys:
                    applied.append(block.name)

    def compile(self, spec: Dict[str, Any]) -> CompiledWorkflow:
        """Compile a TaskSpec dictionary into API JSON (and optionally UI JSON)."""
        if not isinstance(spec, dict):
            raise ValueError("TaskSpec must be a JSON object / dict.")

        adapter_name = str(spec.get("adapter") or "krea2_turbo")
        adapter = self.get_adapter(adapter_name)

        task = str(spec.get("task") or adapter.default_task)
        if task not in adapter.supported_tasks:
            raise ValueError(
                f"Adapter '{adapter.name}' does not support task '{task}'. "
                f"Supported: {', '.join(adapter.supported_tasks)}"
            )

        graph = ComfyGraph()
        ctx = PipeContext(meta={"adapter": adapter.name, "task": task})
        applied_blocks: List[str] = []

        # 1. Base loaders (UNET / CLIP / VAE)
        adapter.build_loaders(graph, ctx, spec)
        # 2. Model-space blocks (e.g., LoRA stack)
        self._run_stage_blocks("model", graph, ctx, spec, applied_blocks)
        # 3. Conditioning & initial latent (must create contracted node 'ienc')
        adapter.build_conditioning(graph, ctx, spec)
        # 4. Pre-sampler blocks (e.g., Edit, ControlNet, Style, NAG, MotionContext)
        self._run_stage_blocks("pre_sampler", graph, ctx, spec, applied_blocks)
        # 5. Sampling (must create contracted node 'isamp')
        adapter.build_sampler(graph, ctx, spec)
        # 6. Decode latent -> image/audio
        adapter.build_decode(graph, ctx, spec)
        # 7. Post-decode blocks (e.g., MotionContextTrim, Upscale/Two-Pass)
        self._run_stage_blocks("post_decode", graph, ctx, spec, applied_blocks)
        # 8. Final output (must create contracted node 'isave')
        adapter.build_save(graph, ctx, spec)

        # Validate structure & contract IDs before returning
        graph.assert_valid(required_ids=CONTRACT_NODE_IDS)

        output_cfg = spec.get("output") or {}
        export_ui = bool(output_cfg.get("export_ui_json", False))
        ui_workflow = export_ui_workflow(graph) if export_ui else None

        ctx.meta["applied_blocks"] = applied_blocks
        ctx.meta["node_count"] = len(graph)
        ctx.meta["contract_nodes"] = list(CONTRACT_NODE_IDS)

        return CompiledWorkflow(
            graph=graph,
            api_prompt=graph.to_api_dict(),
            ui_workflow=ui_workflow,
            meta=ctx.meta,
        )


def create_default_compiler() -> WorkflowCompiler:
    """Create a WorkflowCompiler pre-loaded with Phase 1-4 adapters and blocks."""
    from .adapters.krea2 import Krea2Adapter
    from .adapters.minimax_h3 import MiniMaxH3Adapter
    from .adapters.ph3_image import PH3ImageAdapter
    from .blocks.h3_fun_controlnet import H3FunControlNetBlock
    from .blocks.krea2_controlnet import Krea2ControlNetBlock
    from .blocks.krea2_edit import Krea2EditBlock
    from .blocks.krea2_nag import Krea2NAGBlock
    from .blocks.krea2_style import Krea2StyleTransferBlock
    from .blocks.lora_stack import LoraStackBlock
    from .blocks.motion_context import MotionContextPostBlock, MotionContextPreBlock
    from .blocks.upscale import UpscaleBlock

    compiler = WorkflowCompiler()
    compiler.register_adapter(Krea2Adapter(variant="turbo"))
    compiler.register_adapter(Krea2Adapter(variant="raw"))
    compiler.register_adapter(PH3ImageAdapter())
    compiler.register_adapter(MiniMaxH3Adapter())

    # Stage: model
    compiler.register_block(LoraStackBlock())
    # Stage: pre_sampler
    compiler.register_block(Krea2EditBlock())
    compiler.register_block(Krea2ControlNetBlock())
    compiler.register_block(Krea2StyleTransferBlock())
    compiler.register_block(Krea2NAGBlock())
    compiler.register_block(H3FunControlNetBlock())
    compiler.register_block(MotionContextPreBlock())
    # Stage: post_decode
    compiler.register_block(MotionContextPostBlock())
    compiler.register_block(UpscaleBlock())
    return compiler
