"""PH3ImageAdapter: PrunaAI P-H3-Image text-to-image and multi-image editing (up to 8 refs).

Shares the exact same MiniMax H3 PRISM UNET as MiniMaxH3Adapter (saving ~19 GB
on Colab) by bypass-loading the P-H3-Image LoRA (`LoraLoaderBypassModelOnly`),
applying SigmaShift (1.0, 1.0), and sampling with the official 8-step
ManualSigmas schedule via SamplerCustomAdvanced.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Tuple

from ..context import N_ENC, N_SAMP, N_SAVE, PipeContext, ref, resolve_dimensions
from ..graph import ComfyGraph

PH3_DEFAULTS: Dict[str, Any] = {
    "unet": "Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors",
    "lora": "p-h3-image_lora_bf16.safetensors",
    "clip": "p-h3-image_text_encoder_int8_convrot.safetensors",
    "vae": "p-h3-image_vae_int8_convrot.safetensors",
    "sigmas": "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0",
    "sampler_name": "euler",
}


class PH3ImageAdapter:
    """Adapter for P-H3-Image T2I and up-to-8-image reference editing."""

    name = "ph3_image"
    default_task = "t2i"
    supported_tasks: Tuple[str, ...] = ("t2i", "edit")

    def build_loaders(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        models = spec.get("models") or {}
        unet_name = str(models.get("unet") or PH3_DEFAULTS["unet"])
        lora_name = str(models.get("ph3_lora") or models.get("lora") or PH3_DEFAULTS["lora"])
        clip_name = str(models.get("clip") or PH3_DEFAULTS["clip"])
        vae_name = str(models.get("vae") or PH3_DEFAULTS["vae"])

        unet_id = graph.add(
            "unet",
            "UNETLoader",
            title="Load Shared H3 PRISM UNET",
            group="Model & LoRA",
            unet_name=unet_name,
            weight_dtype="default",
        )
        # P-H3-Image MUST use LoraLoaderBypassModelOnly and stays isolated from H3 video LoRAs
        lora_id = graph.add(
            "ph3_lora",
            "LoraLoaderBypassModelOnly",
            title="P-H3-Image Bypass LoRA",
            group="Model & LoRA",
            model=ref(unet_id, 0),
            lora_name=lora_name,
            strength_model=float(models.get("lora_strength", 1.0)),
        )
        shift_id = graph.add(
            "ph3_shift",
            "MiniMaxH3SigmaShift",
            title="P-H3 Sigma Shift (1/1)",
            group="Model & LoRA",
            model=ref(lora_id, 0),
            shift_video=1.0,
            shift_audio=1.0,
        )
        clip_id = graph.add(
            "clip",
            "CLIPLoader",
            title="Load P-H3-Image Text Encoder",
            group="Model & LoRA",
            clip_name=clip_name,
            type="minimax",
            device="default",
        )
        vae_id = graph.add(
            "vae",
            "VAELoader",
            title="Load P-H3-Image VAE",
            group="Model & LoRA",
            vae_name=vae_name,
        )

        ctx.model = ref(shift_id, 0)
        ctx.clip = ref(clip_id, 0)
        ctx.vae = ref(vae_id, 0)

    @staticmethod
    def _collect_refs(spec: Dict[str, Any]) -> List[str]:
        images = (spec.get("inputs") or {}).get("images") or []
        names: List[str] = []
        for item in images:
            if isinstance(item, dict):
                name = str(item.get("comfy_name") or "").strip()
                if name:
                    names.append(name)
            elif isinstance(item, str) and item.strip():
                names.append(item.strip())
        if len(names) > 8:
            raise ValueError(f"P-H3-Image supports at most 8 reference images, got {len(names)}.")
        return names

    def build_conditioning(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.clip is None or ctx.vae is None:
            raise ValueError("PH3ImageAdapter requires ctx.clip and ctx.vae.")

        prompt = str(spec.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("TaskSpec 'prompt' must be a non-empty string.")

        refs = self._collect_refs(spec)
        if ctx.meta.get("task") == "edit" and not refs:
            raise ValueError("PH3ImageAdapter task='edit' requires at least one image in inputs.images.")

        width, height = resolve_dimensions(spec.get("size"), default_long_side=1344, multiple=32)
        ctx.meta["width"] = width
        ctx.meta["height"] = height
        ctx.meta["steps"] = 8

        # Contracted node 'ienc': PH3ImageConditioning outputs (CONDITIONING, LATENT)
        graph.add(
            N_ENC,
            "PH3ImageConditioning",
            title="P-H3 Image Conditioning",
            group="Prompt & Conditioning",
            clip=ctx.clip,
            vae=ctx.vae,
            prompt=prompt,
            width=width,
            height=height,
        )

        # Dynamically wire 1..8 reference images into autogrow slots images.image_N
        for idx, img_name in enumerate(refs, start=1):
            load_id = graph.add(
                f"ir{idx}",
                "LoadImage",
                title=f"Reference Image {idx}",
                group="Control & Reference",
                image=img_name,
            )
            slot_key = f"images.image_{idx}"
            graph.set_input(N_ENC, slot_key, ref(load_id, 0))
            ctx.meta.setdefault("expected_images", []).append(
                {"node_id": load_id, "comfy_name": img_name, "enc_slot": slot_key}
            )

        ctx.positive = ref(N_ENC, 0)
        ctx.latent = ref(N_ENC, 1)

    def build_sampler(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.model, ctx.positive, ctx.latent)):
            raise ValueError("PH3ImageAdapter requires model, positive, and latent before sampling.")

        sampler_cfg = spec.get("sampler") or {}
        raw_seed = sampler_cfg.get("seed", -1)
        seed = random.randint(0, 2**48 - 1) if raw_seed in (None, "", -1) else int(raw_seed)
        sigmas = str(sampler_cfg.get("sigmas") or PH3_DEFAULTS["sigmas"])
        sampler_name = str(sampler_cfg.get("sampler_name") or PH3_DEFAULTS["sampler_name"])

        guider_id = graph.add(
            "ph3_guider",
            "BasicGuider",
            title="Basic Guider",
            group="Sampling",
            model=ctx.model,
            conditioning=ctx.positive,
        )
        noise_id = graph.add(
            "ph3_noise",
            "RandomNoise",
            title="Random Noise",
            group="Sampling",
            noise_seed=seed,
        )
        sel_id = graph.add(
            "ph3_ksel",
            "KSamplerSelect",
            title="Sampler Select",
            group="Sampling",
            sampler_name=sampler_name,
        )
        sig_id = graph.add(
            "ph3_sigmas",
            "ManualSigmas",
            title="P-H3 8-Step Sigmas",
            group="Sampling",
            sigmas=sigmas,
        )

        # Contracted node 'isamp'
        graph.add(
            N_SAMP,
            "SamplerCustomAdvanced",
            title="P-H3 Sampler (8 steps)",
            group="Sampling",
            noise=ref(noise_id, 0),
            guider=ref(guider_id, 0),
            sampler=ref(sel_id, 0),
            sigmas=ref(sig_id, 0),
            latent_image=ctx.latent,
        )
        ctx.latent = ref(N_SAMP, 0)
        ctx.meta["seed"] = seed
        ctx.meta["steps"] = max(1, len([s for s in sigmas.split(",") if s.strip()]) - 1)

    def build_decode(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.latent is None or ctx.vae is None:
            raise ValueError("PH3ImageAdapter requires latent and vae before decoding.")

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
            raise ValueError("PH3ImageAdapter requires ctx.image before saving.")

        output_cfg = spec.get("output") or {}
        prefix = str(output_cfg.get("filename_prefix") or "PH3_Image/img")
        graph.add(
            N_SAVE,
            "SaveImage",
            title="Save Image",
            group="Output",
            images=ctx.image,
            filename_prefix=prefix,
        )
        ctx.meta["filename_prefix"] = prefix
