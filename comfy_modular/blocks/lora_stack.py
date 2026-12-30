"""LoraStackBlock: dynamic multi-LoRA chaining with group multiplier scaling.

Supports both adapter-declared preset LoRAs (via ctx.meta['preset_loras']) and
user-declared spec['modules']['loras'], plus per-group multipliers and
`disabled_loras` overrides. Disabled or zero-strength LoRAs are completely
omitted from the graph (zero dead nodes).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..context import PipeContext, ref
from ..graph import ComfyGraph


class LoraStackBlock:
    """Chains 0..N LoRA loaders onto ctx.model with optional group multipliers."""

    name = "lora_stack"
    stage = "model"

    @staticmethod
    def _active_loras(
        spec: Dict[str, Any],
        ctx: Optional[PipeContext] = None,
    ) -> List[Dict[str, Any]]:
        modules = spec.get("modules") or {}
        preset_loras = (ctx.meta.get("preset_loras") or []) if ctx else []
        user_loras = modules.get("loras") or []

        preset_mults = (ctx.meta.get("preset_group_multipliers") or {}) if ctx else {}
        user_mults = modules.get("group_multipliers") or {}
        group_mults = {**preset_mults, **user_mults}

        disabled_names = {
            str(n).strip()
            for n in (modules.get("disabled_loras") or [])
            if str(n).strip()
        }
        strength_overrides = modules.get("lora_overrides") or {}

        active: List[Dict[str, Any]] = []
        for entry in list(preset_loras) + list(user_loras):
            if not isinstance(entry, dict):
                continue
            if not entry.get("enabled", True):
                continue
            lora_name = str(entry.get("name") or "").strip()
            if not lora_name or lora_name in disabled_names:
                continue

            raw_strength = strength_overrides.get(lora_name, entry.get("strength", 1.0))
            base_strength = float(raw_strength)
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
        # Actual preset expansion may occur during adapter.build_loaders(); return True
        # whenever user loras exist OR an adapter may supply preset_loras (checked in apply).
        modules = spec.get("modules") or {}
        if modules.get("loras"):
            return True
        if str(spec.get("adapter") or "") == "minimax_h3":
            return True
        return False

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        active = self._active_loras(spec, ctx)
        if not active:
            return
        if ctx.model is None:
            raise ValueError("LoraStackBlock requires ctx.model to be populated first.")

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
