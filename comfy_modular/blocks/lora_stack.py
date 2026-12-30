"""LoraStackBlock: dynamic multi-LoRA chaining with group multiplier scaling.

Disabled or zero-strength LoRAs are completely omitted from the graph (zero
dead nodes), replacing brittle manual bypass/mute wiring.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..context import PipeContext, ref
from ..graph import ComfyGraph


class LoraStackBlock:
    """Chains 0..N LoRA loaders onto ctx.model with optional group multipliers."""

    name = "lora_stack"
    stage = "model"

    @staticmethod
    def _active_loras(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
        modules = spec.get("modules") or {}
        raw_loras = modules.get("loras") or []
        group_mults = modules.get("group_multipliers") or {}

        active: List[Dict[str, Any]] = []
        for entry in raw_loras:
            if not isinstance(entry, dict):
                continue
            if not entry.get("enabled", True):
                continue
            lora_name = str(entry.get("name") or "").strip()
            if not lora_name:
                continue

            base_strength = float(entry.get("strength", 1.0))
            group = str(entry.get("group") or "default")
            mult = float(group_mults.get(group, 1.0))
            effective_strength = round(base_strength * mult, 4)

            if effective_strength == 0.0:
                continue

            active.append(
                {
                    "name": lora_name,
                    "strength": effective_strength,
                    "group": group,
                    "loader": str(entry.get("loader") or "model_only"),
                }
            )
        return active

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return len(self._active_loras(spec)) > 0

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.model is None:
            raise ValueError("LoraStackBlock requires ctx.model to be populated first.")

        active = self._active_loras(spec)
        applied_summary: List[Dict[str, Any]] = []

        for idx, lora in enumerate(active):
            class_type = (
                "LoraLoaderBypassModelOnly"
                if lora["loader"] == "bypass"
                else "LoraLoaderModelOnly"
            )
            nid = graph.add(
                f"lora_{idx}",
                class_type,
                title=f"LoRA [{lora['group']}]: {lora['name']}",
                group="Model & LoRA",
                model=ctx.model,
                lora_name=lora["name"],
                strength_model=lora["strength"],
            )
            ctx.model = ref(nid, 0)
            applied_summary.append(
                {
                    "node_id": nid,
                    "name": lora["name"],
                    "strength": lora["strength"],
                    "group": lora["group"],
                }
            )

        ctx.meta["active_loras"] = applied_summary
