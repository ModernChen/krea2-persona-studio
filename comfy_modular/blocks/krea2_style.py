"""Krea2StyleTransferBlock: training-free style reference transfer for Krea 2.

Backed by nkxx188/ComfyUI-Krea2-StyleTransfer:
  - Krea2StyleReference
  - Krea2StyleTransfer
"""

from __future__ import annotations

from typing import Any, Dict

from ..context import PipeContext, ref
from ..graph import ComfyGraph

RECOMMENDED_DEFAULTS: Dict[str, Any] = {
    "mode": "recommended",
    "style_strength": 1.0,
    "value_adain_strength": 0.65,
    "ref_value_mix": 1.0,
    "ref_k_strength": 1.06,
    "rf_mode": "flowturbo_pc",
    "gamma": 0.5,
    "beta": 2.5,
    "high_scale_start": 1.04,
    "high_scale_end": 0.0,
    "low_scale_start": 1.0,
    "low_scale_end": 1.10,
    "adain_strength": 0.85,
    "blocks": "7-27",
}


class Krea2StyleTransferBlock:
    """Injects a training-free style reference image into Krea 2 sampling."""

    name = "krea2_style"
    stage = "pre_sampler"

    @staticmethod
    def _cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
        return ((spec.get("modules") or {}).get("krea2_style") or {})

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(self._cfg(spec).get("enabled", False))

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.model, ctx.clip, ctx.vae, ctx.latent)):
            raise ValueError("Krea2StyleTransferBlock requires model, clip, vae, and latent.")

        cfg = self._cfg(spec)
        image_name = str(cfg.get("image") or "").strip()
        if not image_name:
            raise ValueError("krea2_style requires 'image' (style reference filename).")

        img_id = graph.add(
            "style_img",
            "LoadImage",
            title="Load Style Reference Image",
            group="Control & Reference",
            image=image_name,
        )
        ref_id = graph.add(
            "style_ref",
            "Krea2StyleReference",
            title="Krea 2 Style Reference",
            group="Control & Reference",
            vae=ctx.vae,
            target_latent=ctx.latent,
            reference_image=ref(img_id, 0),
            fit=str(cfg.get("fit") or "crop"),
            upscale_method=str(cfg.get("upscale_method") or "lanczos"),
        )
        cond_id = graph.add(
            "style_cond",
            "CLIPTextEncode",
            title="Style Reference Caption",
            group="Control & Reference",
            clip=ctx.clip,
            text=str(cfg.get("ref_prompt") or ""),
        )

        params = dict(RECOMMENDED_DEFAULTS)
        for key in params:
            if key in cfg and cfg[key] is not None:
                params[key] = cfg[key]

        patch_id = graph.add(
            "style_patch",
            "Krea2StyleTransfer",
            title="Krea 2 Style Transfer",
            group="Control & Reference",
            model=ctx.model,
            reference_latent=ref(ref_id, 0),
            ref_conditioning=ref(cond_id, 0),
            **params,
        )
        ctx.model = ref(patch_id, 0)
        ctx.meta.setdefault("expected_images", []).append(
            {"node_id": img_id, "comfy_name": image_name}
        )
        ctx.meta["krea2_style"] = {
            "image": image_name,
            "mode": params["mode"],
            "style_strength": params["style_strength"],
        }
