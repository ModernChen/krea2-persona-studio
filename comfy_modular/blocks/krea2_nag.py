"""Krea2NAGBlock: Normalized Attention Guidance for Krea 2 Turbo (CFG=1 negative guidance).

Backed by iljung1106/ComfyUI-Krea2-NAG (`Krea2NormalizedAttentionGuidance`).
Allows 8-step Krea 2 Turbo generations (where CFG=1 disables standard negative
conditioning) to apply negative prompt steering cleanly.
"""

from __future__ import annotations

from typing import Any, Dict

from ..context import PipeContext, ref
from ..graph import ComfyGraph


class Krea2NAGBlock:
    """Patches ctx.model with Krea2NormalizedAttentionGuidance when enabled."""

    name = "krea2_nag"
    stage = "pre_sampler"

    @staticmethod
    def _cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
        return ((spec.get("modules") or {}).get("krea2_nag") or {})

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        cfg = self._cfg(spec)
        if not cfg.get("enabled", False):
            return False
        neg_text = str(cfg.get("negative_prompt") or spec.get("negative_prompt") or "").strip()
        return bool(neg_text)

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.model is None or ctx.clip is None:
            raise ValueError("Krea2NAGBlock requires ctx.model and ctx.clip.")

        cfg = self._cfg(spec)
        neg_text = str(cfg.get("negative_prompt") or spec.get("negative_prompt") or "").strip()

        neg_id = graph.add(
            "nag_neg",
            "CLIPTextEncode",
            title="NAG Negative Prompt (Turbo)",
            group="Prompt & Conditioning",
            clip=ctx.clip,
            text=neg_text,
        )

        patch_id = graph.add(
            "nag_patch",
            "Krea2NormalizedAttentionGuidance",
            title="Krea 2 NAG (Turbo Negative Guidance)",
            group="Model & LoRA",
            model=ctx.model,
            nag_negative=ref(neg_id, 0),
            phi=float(cfg.get("phi", 4.0)),
            tau=float(cfg.get("tau", 2.5)),
            alpha=float(cfg.get("alpha", 0.25)),
            sigma_start=float(cfg.get("sigma_start", 1000.0)),
            sigma_end=float(cfg.get("sigma_end", 0.0)),
        )
        ctx.model = ref(patch_id, 0)
        ctx.meta["krea2_nag"] = {
            "phi": float(cfg.get("phi", 4.0)),
            "tau": float(cfg.get("tau", 2.5)),
            "alpha": float(cfg.get("alpha", 0.25)),
        }
