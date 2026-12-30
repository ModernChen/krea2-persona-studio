"""Krea2ControlNetBlock: Krea 2 Control-LoRA guidance (Depth / Pose / Canny / Normal).

Backed by facok/comfyui-krea2-controlnet:
  - Krea2ControlImageEncode
  - Krea2ControlLoRALoader
  - Krea2ControlApply
"""

from __future__ import annotations

from typing import Any, Dict

from ..context import PipeContext, ref
from ..graph import ComfyGraph


class Krea2ControlNetBlock:
    """Attaches a Krea 2 Control-LoRA and encoded control image onto ctx.model."""

    name = "krea2_controlnet"
    stage = "pre_sampler"

    @staticmethod
    def _cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
        return ((spec.get("modules") or {}).get("krea2_controlnet") or {})

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(self._cfg(spec).get("enabled", False))

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.model is None or ctx.vae is None or ctx.latent is None:
            raise ValueError("Krea2ControlNetBlock requires ctx.model, ctx.vae, and ctx.latent.")

        cfg = self._cfg(spec)
        lora_name = str(cfg.get("lora_name") or "").strip()
        image_name = str(cfg.get("image") or "").strip()
        if not lora_name:
            raise ValueError("krea2_controlnet requires 'lora_name'.")
        if not image_name:
            raise ValueError("krea2_controlnet requires 'image' (control map filename).")

        control_type = str(cfg.get("control_type") or "pose").lower()
        # Upstream recommendation: depth maps default to grayscale + per_image_minmax;
        # pose/canny/lineart/normal default to rgb + none.
        default_channel = "grayscale" if control_type == "depth" else "rgb"
        default_norm = "per_image_minmax" if control_type == "depth" else "none"

        img_id = graph.add(
            "ctrl_img",
            "LoadImage",
            title=f"Load Control Image ({control_type})",
            group="Control & Reference",
            image=image_name,
        )
        enc_id = graph.add(
            "ctrl_enc",
            "Krea2ControlImageEncode",
            title="Krea 2 Control Image Encode",
            group="Control & Reference",
            control_image=ref(img_id, 0),
            vae=ctx.vae,
            latent=ctx.latent,
            resize=str(cfg.get("resize") or "match_latent_size"),
            upscale_method=str(cfg.get("upscale_method") or "lanczos"),
            crop=str(cfg.get("crop") or "center"),
            channel_mode=str(cfg.get("channel_mode") or default_channel),
            normalize=str(cfg.get("normalize") or default_norm),
            invert=bool(cfg.get("invert", False)),
            batch_mode=str(cfg.get("batch_mode") or "independent_images"),
        )
        lora_id = graph.add(
            "ctrl_lora",
            "Krea2ControlLoRALoader",
            title=f"Krea 2 Control LoRA ({lora_name})",
            group="Control & Reference",
            model=ctx.model,
            lora_name=lora_name,
            strength=float(cfg.get("strength", 1.0)),
        )
        apply_id = graph.add(
            "ctrl_apply",
            "Krea2ControlApply",
            title="Krea 2 Control Apply",
            group="Control & Reference",
            model=ref(lora_id, 0),
            control_latent=ref(enc_id, 0),
        )

        ctx.model = ref(apply_id, 0)
        ctx.meta.setdefault("expected_images", []).append(
            {"node_id": img_id, "comfy_name": image_name}
        )
        ctx.meta["krea2_controlnet"] = {
            "control_type": control_type,
            "lora_name": lora_name,
            "strength": float(cfg.get("strength", 1.0)),
        }
