"""UpscaleBlock: post-decode pixel upscale + optional Two-Pass Krea 2 latent refiner.

Supports:
  1. Model-based pixel upscale (`UpscaleModelLoader` + `ImageUpscaleWithModel`)
  2. Optional scale ratio normalization (`ImageScaleBy`, e.g., scale=1.5 on a 4x model)
  3. Optional Two-Pass refinement (`VAEEncode` -> low-denoise `KSampler` -> `VAEDecode`)
     matching the community's popular Krea 2 Dual-Sampler high-res texture workflow.
"""

from __future__ import annotations

from typing import Any, Dict

from ..context import PipeContext, ref
from ..graph import ComfyGraph


class UpscaleBlock:
    """Post-decode upscale & optional two-pass refinement block."""

    name = "upscale"
    stage = "post_decode"

    @staticmethod
    def _cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
        return ((spec.get("modules") or {}).get("upscale") or {})

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(self._cfg(spec).get("enabled", False))

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.image is None:
            raise ValueError("UpscaleBlock requires ctx.image to be populated before post_decode.")

        cfg = self._cfg(spec)
        model_name = str(cfg.get("model") or "4x-UltraSharp.pth")
        model_native_scale = float(cfg.get("model_scale", 4.0))
        target_scale = float(cfg.get("scale", 2.0))

        up_model_id = graph.add(
            "up_model",
            "UpscaleModelLoader",
            title=f"Load Upscale Model ({model_name})",
            group="Post-Processing",
            model_name=model_name,
        )
        up_img_id = graph.add(
            "up_apply",
            "ImageUpscaleWithModel",
            title="Upscale Image",
            group="Post-Processing",
            upscale_model=ref(up_model_id, 0),
            image=ctx.image,
        )
        current_img = ref(up_img_id, 0)

        # Normalize scale when target_scale differs from native model scale (e.g. 1.5x or 2x on 4x model)
        if target_scale > 0 and abs(target_scale - model_native_scale) > 0.01:
            scale_by = round(target_scale / model_native_scale, 4)
            scale_id = graph.add(
                "up_scale_by",
                "ImageScaleBy",
                title=f"Normalize Scale ({target_scale:g}x)",
                group="Post-Processing",
                image=current_img,
                upscale_method=str(cfg.get("upscale_method") or "lanczos"),
                scale_by=scale_by,
            )
            current_img = ref(scale_id, 0)

        # Optional Two-Pass Dual-Sampler high-resolution refinement
        refine_enabled = bool(cfg.get("refine", False))
        if refine_enabled:
            if any(x is None for x in (ctx.model, ctx.vae, ctx.positive, ctx.negative)):
                raise ValueError("UpscaleBlock refine=True requires model, vae, positive, and negative.")

            enc_id = graph.add(
                "refine_enc",
                "VAEEncode",
                title="Two-Pass Refine VAE Encode",
                group="Post-Processing",
                pixels=current_img,
                vae=ctx.vae,
            )
            refine_steps = int(cfg.get("refine_steps", 4))
            refine_denoise = float(cfg.get("refine_denoise", 0.22))
            refine_cfg = float(cfg.get("refine_cfg", ctx.meta.get("cfg", 1.0)))
            refine_seed = int(cfg.get("refine_seed", int(ctx.meta.get("seed", 42)) + 1))

            samp_id = graph.add(
                "refine_samp",
                "KSampler",
                title=f"Two-Pass Refiner ({refine_steps} steps / denoise {refine_denoise:g})",
                group="Post-Processing",
                model=ctx.model,
                positive=ctx.positive,
                negative=ctx.negative,
                latent_image=ref(enc_id, 0),
                seed=refine_seed,
                steps=refine_steps,
                cfg=refine_cfg,
                sampler_name=str(cfg.get("sampler_name") or "euler"),
                scheduler=str(cfg.get("scheduler") or "simple"),
                denoise=refine_denoise,
            )
            dec_id = graph.add(
                "refine_dec",
                "VAEDecode",
                title="Two-Pass Refine VAE Decode",
                group="Post-Processing",
                samples=ref(samp_id, 0),
                vae=ctx.vae,
            )
            current_img = ref(dec_id, 0)

        ctx.image = current_img
        ctx.meta["upscale"] = {
            "model": model_name,
            "scale": target_scale,
            "refine": refine_enabled,
        }
