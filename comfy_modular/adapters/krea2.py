"""Krea2Adapter: supports Krea-2-Turbo (8-step fast) and Krea-2-Raw.

Matches the node semantics of workflows/ComfyUI_Krea2_Turbo_LoRA_Workflow.json
while exposing contracted node IDs (ienc, isamp, isave) and supporting both
text-to-image (t2i) and image-to-image (i2i).
"""

from __future__ import annotations

import random
from typing import Any, Dict, Tuple

from ..context import N_ENC, N_SAMP, N_SAVE, PipeContext, ref, resolve_dimensions
from ..graph import ComfyGraph

KREA2_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "turbo": {
        "unet": "krea2_turbo_fp8_scaled.safetensors",
        "clip": "qwen3vl_4b_fp8_scaled.safetensors",
        "vae": "qwen_image_vae.safetensors",
        "steps": 8,
        "cfg": 1.0,
        "sampler_name": "euler",
        "scheduler": "simple",
    },
    "raw": {
        "unet": "krea2_raw_fp8_scaled.safetensors",
        "clip": "qwen3vl_4b_fp8_scaled.safetensors",
        "vae": "qwen_image_vae.safetensors",
        "steps": 28,
        "cfg": 3.5,
        "sampler_name": "euler",
        "scheduler": "simple",
    },
}


class Krea2Adapter:
    """Adapter for Krea 2 Turbo and Raw image generation in ComfyUI."""

    default_task = "t2i"
    supported_tasks: Tuple[str, ...] = ("t2i", "i2i")

    def __init__(self, variant: str = "turbo") -> None:
        if variant not in KREA2_DEFAULTS:
            raise ValueError(f"Unsupported Krea 2 variant '{variant}'. Expected 'turbo' or 'raw'.")
        self.variant = variant
        self.name = f"krea2_{variant}"
        self.defaults = KREA2_DEFAULTS[variant]

    def build_loaders(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        models = spec.get("models") or {}
        unet_name = str(models.get("unet") or self.defaults["unet"])
        clip_name = str(models.get("clip") or self.defaults["clip"])
        vae_name = str(models.get("vae") or self.defaults["vae"])
        weight_dtype = str(models.get("weight_dtype") or "default")

        unet_id = graph.add(
            "unet",
            "UNETLoader",
            title=f"Load Krea-2 ({self.variant.title()}) UNET",
            group="Model & LoRA",
            unet_name=unet_name,
            weight_dtype=weight_dtype,
        )
        clip_id = graph.add(
            "clip",
            "CLIPLoader",
            title="Load Qwen3-VL CLIP (krea2)",
            group="Model & LoRA",
            clip_name=clip_name,
            type="krea2",
            device="default",
        )
        vae_id = graph.add(
            "vae",
            "VAELoader",
            title="Load Krea-2 VAE",
            group="Model & LoRA",
            vae_name=vae_name,
        )

        ctx.model = ref(unet_id, 0)
        ctx.clip = ref(clip_id, 0)
        ctx.vae = ref(vae_id, 0)

    def build_conditioning(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.clip is None or ctx.vae is None:
            raise ValueError("Krea2Adapter requires ctx.clip and ctx.vae before conditioning.")

        prompt = str(spec.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("TaskSpec 'prompt' must be a non-empty string.")

        negative_prompt = str(spec.get("negative_prompt") or "").strip()
        sampler_cfg = spec.get("sampler") or {}
        cfg_val = float(sampler_cfg.get("cfg") if sampler_cfg.get("cfg") is not None else self.defaults["cfg"])

        # Contracted node 'ienc': primary positive text encoder
        graph.add(
            N_ENC,
            "CLIPTextEncode",
            title="Prompt (Positive)",
            group="Prompt & Conditioning",
            clip=ctx.clip,
            text=prompt,
        )
        ctx.positive = ref(N_ENC, 0)

        # Turbo / CFG<=1 uses ConditioningZeroOut; Raw with negative prompt encodes it
        if cfg_val <= 1.0 or not negative_prompt:
            neg_id = graph.add(
                "neg_zero",
                "ConditioningZeroOut",
                title="Negative (ZeroOut)",
                group="Prompt & Conditioning",
                conditioning=ctx.positive,
            )
            ctx.negative = ref(neg_id, 0)
        else:
            neg_id = graph.add(
                "neg_enc",
                "CLIPTextEncode",
                title="Prompt (Negative)",
                group="Prompt & Conditioning",
                clip=ctx.clip,
                text=negative_prompt,
            )
            ctx.negative = ref(neg_id, 0)

        width, height = resolve_dimensions(spec.get("size"), default_long_side=1024, multiple=32)
        batch_size = max(1, int(spec.get("batch_size") or 1))
        ctx.meta["width"] = width
        ctx.meta["height"] = height
        ctx.meta["batch_size"] = batch_size

        task = ctx.meta.get("task", self.default_task)
        if task == "i2i":
            init_img = self._find_init_image(spec)
            load_id = graph.add(
                "init_img",
                "LoadImage",
                title="Load Init Image (Img2Img)",
                group="Prompt & Conditioning",
                image=init_img,
            )
            scale_id = graph.add(
                "init_scale",
                "ImageScale",
                title="Resize Init Image",
                group="Prompt & Conditioning",
                image=ref(load_id, 0),
                upscale_method="lanczos",
                width=width,
                height=height,
                crop="center",
            )
            enc_id = graph.add(
                "init_latent",
                "VAEEncode",
                title="Encode Init Image to Latent",
                group="Prompt & Conditioning",
                pixels=ref(scale_id, 0),
                vae=ctx.vae,
            )
            ctx.latent = ref(enc_id, 0)
            ctx.meta.setdefault("expected_images", []).append(
                {"node_id": load_id, "comfy_name": init_img}
            )
        else:
            latent_id = graph.add(
                "empty_latent",
                "EmptyLatentImage",
                title=f"Empty Latent ({width}x{height})",
                group="Prompt & Conditioning",
                width=width,
                height=height,
                batch_size=batch_size,
            )
            ctx.latent = ref(latent_id, 0)

    @staticmethod
    def _find_init_image(spec: Dict[str, Any]) -> str:
        inputs = spec.get("inputs") or {}
        images = inputs.get("images") or []
        for img in images:
            if isinstance(img, dict) and img.get("role") in ("init", "ref", None):
                name = str(img.get("comfy_name") or "").strip()
                if name:
                    return name
        raise ValueError("Task 'i2i' requires at least one image in spec['inputs']['images'].")

    def build_sampler(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.model, ctx.positive, ctx.negative, ctx.latent)):
            raise ValueError("Krea2Adapter requires model, positive, negative, and latent before sampling.")

        sampler_cfg = spec.get("sampler") or {}
        raw_seed = sampler_cfg.get("seed", -1)
        if raw_seed in (None, "", -1):
            seed = random.randint(0, 2**48 - 1)
            seed_control = "randomize"
        else:
            seed = int(raw_seed)
            seed_control = "fixed"

        steps = int(sampler_cfg.get("steps") or self.defaults["steps"])
        cfg_val = float(sampler_cfg.get("cfg") if sampler_cfg.get("cfg") is not None else self.defaults["cfg"])
        sampler_name = str(sampler_cfg.get("sampler_name") or self.defaults["sampler_name"])
        scheduler = str(sampler_cfg.get("scheduler") or self.defaults["scheduler"])

        task = ctx.meta.get("task", self.default_task)
        default_denoise = 0.75 if task == "i2i" else 1.0
        denoise = float(
            sampler_cfg.get("denoise") if sampler_cfg.get("denoise") is not None else default_denoise
        )

        # Contracted node 'isamp': primary sampler
        graph.add(
            N_SAMP,
            "KSampler",
            title=f"KSampler (Krea-2 {self.variant.title()}: {steps} steps / CFG {cfg_val:g})",
            group="Sampling",
            model=ctx.model,
            positive=ctx.positive,
            negative=ctx.negative,
            latent_image=ctx.latent,
            seed=seed,
            steps=steps,
            cfg=cfg_val,
            sampler_name=sampler_name,
            scheduler=scheduler,
            denoise=denoise,
        )
        ctx.latent = ref(N_SAMP, 0)
        ctx.meta["seed"] = seed
        ctx.meta["seed_control"] = seed_control
        ctx.meta["steps"] = steps
        ctx.meta["cfg"] = cfg_val
        ctx.meta["denoise"] = denoise

    def build_decode(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.latent is None or ctx.vae is None:
            raise ValueError("Krea2Adapter requires ctx.latent and ctx.vae before decoding.")

        dec_id = graph.add(
            "decode",
            "VAEDecode",
            title="VAE Decode",
            group="Output",
            samples=ctx.latent,
            vae=ctx.vae,
        )
        ctx.image = ref(dec_id, 0)

    def build_save(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.image is None:
            raise ValueError("Krea2Adapter requires ctx.image before saving.")

        output_cfg = spec.get("output") or {}
        prefix = str(output_cfg.get("filename_prefix") or f"Krea2_{self.variant.title()}")

        # Contracted node 'isave': final output node
        graph.add(
            N_SAVE,
            "SaveImage",
            title="Save Image",
            group="Output",
            images=ctx.image,
            filename_prefix=prefix,
        )
        ctx.meta["filename_prefix"] = prefix
