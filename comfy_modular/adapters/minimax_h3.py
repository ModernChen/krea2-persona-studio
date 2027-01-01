"""MiniMaxH3Adapter: audio-video generation with 3 acceleration profiles.

Handles MiniMax H3's diverse acceleration & functional LoRA ecosystem cleanly
via 3 named `acceleration_profile` presets + grouped LoraStackBlock expansion:

  1. `prism_lite` (default, ~37 GB):
       Merged PRISM int8 UNET with 0 extra LoRAs, BlockSparseAttention, and
       single-pass 6-step KSampler (res_multistep / simple). Ideal for talking
       digital humans and tight Colab disk budgets.
  2. `toybox_selflift` (~50 GB):
       PRISM int8 UNET + drama/accel LoRAs (pika_flex, Mystic, turbo_v4_Dasiwa)
       + optional `action` LoRA group scaled by `intensity` (off/low/mid/high)
       + T8 Semantic Bridge + SigmaShift(12, 3) + SelfLiftH3Sampler (8 or 12 steps).
  3. `custom`:
       Zero forced LoRAs — 100% controlled by spec['modules']['loras'] and
       explicit sampler/shift overrides, future-proofing against new community
       acceleration LoRAs.

Supported tasks:
  - `ref2va`: Reference-to-Video+Audio (up to 9 images, 3 videos, 3 audios)
  - `t2va`, `i2va`, `fl2va`, `l2va`: Text / First-frame / First+Last / Last-frame
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..context import N_ENC, N_SAMP, N_SAVE, PipeContext, ref, resolve_dimensions
from ..graph import ComfyGraph

H3_BASE_MODELS: Dict[str, str] = {
    "unet": "Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors",
    "clip": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "semantic_bridge": "t8_compat/BUNNY_H3_ActionLogic_Bridge_V1_T8_Compat.safetensors",
    "latent_upscaler": "minimax_h3_latent_upscaler_3d_fp16_V2.safetensors",
    "fun_controlnet": "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors",
}

H3_INTENSITY_MULTIPLIERS: Dict[str, float] = {
    "off": 0.0,
    "low": 0.6,
    "mid": 1.0,
    "high": 1.3,
}

H3_ACCELERATION_PROFILES: Dict[str, Dict[str, Any]] = {
    "prism_lite": {
        "description": "Lightweight 37GB setup: merged PRISM int8 UNET (0 extra LoRAs) + 6-step KSampler.",
        "loras": [],
        "use_attention_backend": False,
        "use_block_sparse": True,
        "use_sigma_shift": False,
        "use_semantic_bridge": False,
        "use_selflift": False,
        "steps": 6,
        "cfg": 1.0,
        "sampler_name": "res_multistep",
        "scheduler": "simple",
    },
    "toybox_selflift": {
        "description": "High-quality 50GB setup: drama+accel LoRAs + optional action intensity + Semantic Bridge + SelfLift.",
        "loras": [
            {"name": "pika_h3_flex_ref2va_v1_bf16.safetensors", "strength": 1.0, "group": "drama"},
            {"name": "MysticXXX_MMH3-V2.safetensors", "strength": 0.35, "group": "drama"},
            {
                "name": "minimax_h3_turbo_v4_step600_ema_DasiwaREF2VAHybridV1_0_curveproj1025_compat_v001.safetensors",
                "strength": 1.0,
                "group": "accel",
            },
            {"name": "H3_Combat_V2.safetensors", "strength": 0.65, "group": "action"},
            {"name": "Motion_Repair.safetensors", "strength": 0.35, "group": "action"},
            {"name": "H3_SPEED_slider.safetensors", "strength": 2.0, "group": "action"},
        ],
        "use_attention_backend": True,
        "use_block_sparse": True,
        "use_sigma_shift": True,
        "shift_video": 12.0,
        "shift_audio": 3.0,
        "use_semantic_bridge": True,
        "use_selflift": True,
        "steps_fast": (8, 4),
        "steps_normal": (12, 6),
        "cfg": 1.0,
        "sampler_name": "euler",
        "scheduler": "simple",
        "lowres_scale": 0.6,
    },
    "custom": {
        "description": "Zero forced LoRAs — supply any future acceleration/style LoRAs via modules.loras.",
        "loras": [],
        "use_attention_backend": False,
        "use_block_sparse": True,
        "use_sigma_shift": False,
        "use_semantic_bridge": False,
        "use_selflift": False,
        "steps": 6,
        "cfg": 1.0,
        "sampler_name": "euler",
        "scheduler": "simple",
    },
}

H3_FRAME_EXPR = "max(5, round(a * 24)) + (5 - (max(5, round(a * 24)) % 17)) % 17"


def check_h3_profile_files(
    models_root: str | Path,
    profile: str = "prism_lite",
    *,
    include_controlnet: bool = False,
) -> List[str]:
    """Return list of missing relative model files for the requested H3 profile."""
    if profile not in H3_ACCELERATION_PROFILES:
        raise ValueError(f"Unknown H3 acceleration_profile '{profile}'.")
    root = Path(models_root)
    p = H3_ACCELERATION_PROFILES[profile]
    required = [
        f"diffusion_models/{H3_BASE_MODELS['unet']}",
        f"text_encoders/{H3_BASE_MODELS['clip']}",
        f"vae/{H3_BASE_MODELS['vae']}",
        f"vae/{H3_BASE_MODELS['audio_vae']}",
    ]
    for lora in p["loras"]:
        required.append(f"loras/{lora['name']}")
    if p.get("use_semantic_bridge"):
        required.append(f"semantic_bridge/{H3_BASE_MODELS['semantic_bridge']}")
    if p.get("use_selflift"):
        required.append(f"latent_upscale_models/{H3_BASE_MODELS['latent_upscaler']}")
    if include_controlnet:
        required.append(f"model_patches/{H3_BASE_MODELS['fun_controlnet']}")
    return [rel for rel in required if not (root / rel).is_file()]


class MiniMaxH3Adapter:
    """Adapter for MiniMax H3 audio-video generation (Ref2VA / I2VA / FL2VA / L2VA / T2VA)."""

    name = "minimax_h3"
    default_task = "ref2va"
    supported_tasks: Tuple[str, ...] = ("ref2va", "t2va", "i2va", "fl2va", "l2va")

    @staticmethod
    def _resolve_profile(spec: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        h3_cfg = spec.get("h3") or {}
        profile_name = str(h3_cfg.get("acceleration_profile") or spec.get("acceleration_profile") or "prism_lite")
        if profile_name not in H3_ACCELERATION_PROFILES:
            valid = ", ".join(sorted(H3_ACCELERATION_PROFILES))
            raise ValueError(f"Unknown H3 acceleration_profile '{profile_name}'. Expected one of: {valid}")
        return profile_name, dict(H3_ACCELERATION_PROFILES[profile_name])

    def build_loaders(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        models = spec.get("models") or {}
        h3_cfg = spec.get("h3") or {}
        profile_name, profile = self._resolve_profile(spec)

        unet_id = graph.add(
            "unet",
            "UNETLoader",
            title=f"Load MiniMax H3 UNET ({profile_name})",
            group="Model & LoRA",
            unet_name=str(models.get("unet") or H3_BASE_MODELS["unet"]),
            weight_dtype="default",
        )
        clip_id = graph.add(
            "clip",
            "CLIPLoader",
            title="Load Qwen3-VL 32B (minimax)",
            group="Model & LoRA",
            clip_name=str(models.get("clip") or H3_BASE_MODELS["clip"]),
            type="minimax",
            device="default",
        )
        vae_id = graph.add(
            "vae",
            "VAELoader",
            title="Load H3 Video VAE",
            group="Model & LoRA",
            vae_name=str(models.get("vae") or H3_BASE_MODELS["vae"]),
        )
        avae_id = graph.add(
            "audio_vae",
            "VAELoader",
            title="Load H3 Audio VAE",
            group="Model & LoRA",
            vae_name=str(models.get("audio_vae") or H3_BASE_MODELS["audio_vae"]),
        )

        ctx.model = ref(unet_id, 0)
        ctx.clip = ref(clip_id, 0)
        ctx.vae = ref(vae_id, 0)
        ctx.audio_vae = ref(avae_id, 0)

        # Hand preset LoRAs & action intensity multiplier over to LoraStackBlock (stage='model')
        intensity = str(h3_cfg.get("intensity") or spec.get("intensity") or "off").lower()
        if intensity not in H3_INTENSITY_MULTIPLIERS:
            raise ValueError(f"Unknown H3 intensity '{intensity}'. Expected off/low/mid/high.")

        ctx.meta["acceleration_profile"] = profile_name
        ctx.meta["h3_profile"] = profile
        ctx.meta["intensity"] = intensity
        ctx.meta["fps"] = 24.0
        ctx.meta["preset_loras"] = [dict(l) for l in profile["loras"]]
        ctx.meta["preset_group_multipliers"] = {"action": H3_INTENSITY_MULTIPLIERS[intensity]}

    def build_conditioning(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.model, ctx.clip, ctx.vae, ctx.audio_vae)):
            raise ValueError("MiniMaxH3Adapter requires model, clip, vae, and audio_vae.")

        prompt = str(spec.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("TaskSpec 'prompt' must be a non-empty string.")

        h3_cfg = spec.get("h3") or {}
        profile = ctx.meta["h3_profile"]
        task = ctx.meta.get("task", self.default_task)

        # Post-LoRA model patches (exact upstream order: AttentionBackend -> BlockSparse -> SigmaShift)
        if profile.get("use_attention_backend") or h3_cfg.get("attention_backend"):
            att_id = graph.add(
                "h3_attn_backend",
                "ModelAttentionBackend",
                title="H3 Attention Backend",
                group="Model & LoRA",
                model=ctx.model,
                attention=str(h3_cfg.get("attention_backend") or "comfy kitchen attention"),
            )
            ctx.model = ref(att_id, 0)

        if profile.get("use_block_sparse", True) and h3_cfg.get("block_sparse", True):
            bs_id = graph.add(
                "h3_block_sparse",
                "BlockSparseAttention",
                title="Block Sparse Attention (sol-attn)",
                group="Model & LoRA",
                model=ctx.model,
                selection="sol-attn",
                **{
                    "selection.tau": float(h3_cfg.get("sparse_tau", 1.3)),
                    "start_percent": float(h3_cfg.get("sparse_start", 0.2)),
                    "end_percent": float(h3_cfg.get("sparse_end", 1.0)),
                    "dense_blocks": "",
                    "min_tokens": int(h3_cfg.get("sparse_min_tokens", 12288)),
                    "extra_tokens": int(h3_cfg.get("sparse_extra_tokens", 256)),
                    "sink_conditioning": "exact_kv_and_rows",
                    "verbose": False,
                },
            )
            ctx.model = ref(bs_id, 0)

        use_shift = bool(
            h3_cfg.get("use_sigma_shift")
            if h3_cfg.get("use_sigma_shift") is not None
            else profile.get("use_sigma_shift", False)
        )
        if use_shift:
            shift_id = graph.add(
                "h3_sigma_shift",
                "MiniMaxH3SigmaShift",
                title="MiniMax H3 Sigma Shift",
                group="Model & LoRA",
                model=ctx.model,
                shift_video=float(h3_cfg.get("shift_video", profile.get("shift_video", 12.0))),
                shift_audio=float(h3_cfg.get("shift_audio", profile.get("shift_audio", 3.0))),
            )
            ctx.model = ref(shift_id, 0)

        # Video dimensions & frame count (aligned to H3's 17k+5 frame rule)
        size_cfg = spec.get("size") or {"aspect": "16:9", "megapixels": 0.4}
        width, height = resolve_dimensions(size_cfg, default_long_side=832, multiple=32)
        seconds = float(spec.get("duration_seconds") or h3_cfg.get("seconds") or 10.0)
        ctx.meta["width"] = width
        ctx.meta["height"] = height
        ctx.meta["duration_seconds"] = seconds

        sec_id = graph.add(
            "h3_seconds",
            "PrimitiveFloat",
            title="Video Duration (Seconds)",
            group="Prompt & Conditioning",
            value=seconds,
        )
        len_id = graph.add(
            "h3_len",
            "ComfyMathExpression",
            title="H3 Aligned Frame Count",
            group="Prompt & Conditioning",
            expression=H3_FRAME_EXPR,
            **{"values.a": ref(sec_id, 0)},
        )

        inputs_cfg = spec.get("inputs") or {}
        if task == "ref2va":
            graph.add(
                N_ENC,
                "MiniMaxH3ReferenceToVideo",
                title="MiniMax H3 Reference to Video",
                group="Prompt & Conditioning",
                prompt=prompt,
                width=width,
                height=height,
                length=ref(len_id, 1),
                ref_image_size="match",
                clip=ctx.clip,
                vae=ctx.vae,
                audio_vae=ctx.audio_vae,
            )
            ref_imgs = [x for x in (inputs_cfg.get("images") or []) if isinstance(x, dict) and x.get("comfy_name")]
            ref_vids = [
                x for x in (inputs_cfg.get("videos") or [])
                if isinstance(x, dict) and x.get("comfy_name") and x.get("role") != "extend_tail"
            ]
            ref_auds = [x for x in (inputs_cfg.get("audios") or []) if isinstance(x, dict) and x.get("comfy_name")]

            if len(ref_imgs) > 9:
                raise ValueError("MiniMax H3 Ref2VA supports at most 9 reference images.")
            if len(ref_vids) > 3:
                raise ValueError("MiniMax H3 Ref2VA supports at most 3 reference videos.")
            if len(ref_auds) > 3:
                raise ValueError("MiniMax H3 Ref2VA supports at most 3 reference audios.")

            for idx, item in enumerate(ref_imgs):
                lid = graph.add(
                    f"ri{idx}",
                    "LoadImage",
                    title=f"Ref Image {idx + 1}",
                    group="Control & Reference",
                    image=str(item["comfy_name"]),
                )
                slot = f"ref_images.ref_image_{idx}"
                graph.set_input(N_ENC, slot, ref(lid, 0))
                ctx.meta.setdefault("expected_images", []).append(
                    {"node_id": lid, "comfy_name": str(item["comfy_name"]), "enc_slot": slot}
                )

            for idx, item in enumerate(ref_vids):
                vid_id = graph.add(
                    f"rv{idx}",
                    "LoadVideo",
                    title=f"Ref Video {idx + 1}",
                    group="Control & Reference",
                    file=str(item["comfy_name"]),
                )
                comp_id = graph.add(
                    f"rc{idx}",
                    "GetVideoComponents",
                    title=f"Split Ref Video {idx + 1}",
                    group="Control & Reference",
                    video=ref(vid_id, 0),
                )
                graph.set_input(N_ENC, f"ref_videos.ref_video_{idx}", ref(comp_id, 0))
                default_use_audio = item.get("role") != "clay"
                if item.get("use_audio", default_use_audio):
                    graph.set_input(N_ENC, f"ref_video_audios.ref_video_audio_{idx}", ref(comp_id, 1))

            for idx, item in enumerate(ref_auds):
                aid = graph.add(
                    f"ra{idx}",
                    "LoadAudio",
                    title=f"Ref Audio {idx + 1}",
                    group="Control & Reference",
                    audio=str(item["comfy_name"]),
                )
                graph.set_input(N_ENC, f"ref_audios.ref_audio_{idx}", ref(aid, 0))
        else:
            # T2VA / I2VA / FL2VA / L2VA via MiniMaxH3ImageToVideo
            graph.add(
                N_ENC,
                "MiniMaxH3ImageToVideo",
                title=f"MiniMax H3 ({task.upper()})",
                group="Prompt & Conditioning",
                clip=ctx.clip,
                vae=ctx.vae,
                prompt=prompt,
                width=width,
                height=height,
                length=ref(len_id, 1),
            )
            slot_map = {
                "i2va": ["first_frame"],
                "fl2va": ["first_frame", "last_frame"],
                "l2va": ["last_frame"],
            }.get(task, [])
            imgs = [x for x in (inputs_cfg.get("images") or []) if isinstance(x, dict) and x.get("comfy_name")]
            if len(imgs) < len(slot_map):
                raise ValueError(f"Task '{task}' requires {len(slot_map)} keyframe image(s), got {len(imgs)}.")

            for idx, (slot_name, item) in enumerate(zip(slot_map, imgs)):
                kf_id = graph.add(
                    f"kf{idx}",
                    "LoadImage",
                    title=f"Keyframe ({slot_name})",
                    group="Control & Reference",
                    image=str(item["comfy_name"]),
                )
                ks_id = graph.add(
                    f"ks{idx}",
                    "ImageScale",
                    title=f"Resize Keyframe ({width}x{height})",
                    group="Control & Reference",
                    image=ref(kf_id, 0),
                    upscale_method="lanczos",
                    width=width,
                    height=height,
                    crop="center",
                )
                graph.set_input(N_ENC, slot_name, ref(ks_id, 0))
                ctx.meta.setdefault("expected_images", []).append(
                    {"node_id": kf_id, "comfy_name": str(item["comfy_name"])}
                )

        ctx.positive = ref(N_ENC, 0)
        ctx.latent = ref(N_ENC, 1)

        neg_id = graph.add(
            "neg_zero",
            "ConditioningZeroOut",
            title="Negative (ZeroOut)",
            group="Prompt & Conditioning",
            conditioning=ctx.positive,
        )
        ctx.negative = ref(neg_id, 0)

        # Optional T8 Semantic Bridge (enabled by default in toybox_selflift)
        use_bridge = bool(
            h3_cfg.get("semantic_bridge")
            if h3_cfg.get("semantic_bridge") is not None
            else profile.get("use_semantic_bridge", False)
        )
        if use_bridge:
            bcfg_id = graph.add(
                "h3_bridge_cfg",
                "MiniMaxH3SemanticBridgeConfigT8",
                title="H3 Semantic Bridge Config (T8)",
                group="Prompt & Conditioning",
                model_name=str(h3_cfg.get("semantic_bridge_model") or H3_BASE_MODELS["semantic_bridge"]),
                enabled=True,
                alpha=float(h3_cfg.get("semantic_bridge_alpha", 0.1)),
                magnitude_match="per_token",
                token_scope="all_tokens",
                device="auto",
                chunk_tokens=256,
            )
            bapp_id = graph.add(
                "h3_bridge_apply",
                "MiniMaxH3SemanticBridgeApplyT8",
                title="H3 Semantic Bridge Apply (T8)",
                group="Prompt & Conditioning",
                conditioning=ctx.positive,
                semantic_bridge=ref(bcfg_id, 0),
            )
            ctx.positive = ref(bapp_id, 0)

    def build_sampler(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.model, ctx.positive, ctx.negative, ctx.latent, ctx.vae)):
            raise ValueError("MiniMaxH3Adapter requires model, positive, negative, latent, and vae.")

        profile = ctx.meta["h3_profile"]
        sampler_cfg = spec.get("sampler") or {}
        raw_seed = sampler_cfg.get("seed", -1)
        seed = random.randint(0, 2**48 - 1) if raw_seed in (None, "", -1) else int(raw_seed)
        cfg_val = float(sampler_cfg.get("cfg") if sampler_cfg.get("cfg") is not None else profile.get("cfg", 1.0))

        use_selflift = bool(
            sampler_cfg.get("use_selflift")
            if sampler_cfg.get("use_selflift") is not None
            else profile.get("use_selflift", False)
        )

        if use_selflift:
            highres_tiling = bool(sampler_cfg.get("highres_tiling", False))
            if highres_tiling and bool(((spec.get("modules") or {}).get("h3_fun_controlnet") or {}).get("enabled", False)):
                raise ValueError(
                    "SelfLiftH3Sampler 'highres_tiling=True' is incompatible with 'h3_fun_controlnet' "
                    "(upstream comfyui-SelfLift does not support highres_tiling with ControlNet)."
                )
            fast_mode = bool(sampler_cfg.get("fast_mode", True))
            def_total, def_low = profile.get("steps_fast", (8, 4)) if fast_mode else profile.get("steps_normal", (12, 6))
            steps = int(sampler_cfg.get("steps") or def_total)
            transition_step = int(sampler_cfg.get("transition_step") or min(def_low, max(1, steps // 2)))
            sampler_name = str(sampler_cfg.get("sampler_name") or profile.get("sampler_name", "euler"))
            scheduler = str(sampler_cfg.get("scheduler") or profile.get("scheduler", "simple"))

            ksel_id = graph.add(
                "h3_ksel",
                "KSamplerSelect",
                title="Sampler Select",
                group="Sampling",
                sampler_name=sampler_name,
            )
            sched_id = graph.add(
                "h3_sched",
                "BasicScheduler",
                title=f"Basic Scheduler ({steps} steps)",
                group="Sampling",
                model=ctx.model,
                scheduler=scheduler,
                steps=steps,
                denoise=float(sampler_cfg.get("denoise", 1.0)),
            )
            graph.add(
                N_SAMP,
                "SelfLiftH3Sampler",
                title=f"SelfLift H3 Sampler ({steps} steps / split {transition_step})",
                group="Sampling",
                model=ctx.model,
                positive=ctx.positive,
                negative=ctx.negative,
                vae=ctx.vae,
                latent_image=ctx.latent,
                sampler=ref(ksel_id, 0),
                sigmas=ref(sched_id, 0),
                seed=seed,
                cfg=cfg_val,
                transition_step=transition_step,
                lowres_scale=float(sampler_cfg.get("lowres_scale", profile.get("lowres_scale", 0.6))),
                rho=0,
                w_min=0.5,
                w_max=1.0,
                upscaler_model=str(sampler_cfg.get("upscaler_model") or H3_BASE_MODELS["latent_upscaler"]),
                highres_tiling=highres_tiling,
                upscaler_unload=True,
            )
            ctx.meta["steps"] = steps
            ctx.meta["transition_step"] = transition_step
            ctx.meta["use_selflift"] = True
        else:
            steps = int(sampler_cfg.get("steps") or profile.get("steps", 6))
            sampler_name = str(sampler_cfg.get("sampler_name") or profile.get("sampler_name", "res_multistep"))
            scheduler = str(sampler_cfg.get("scheduler") or profile.get("scheduler", "simple"))
            graph.add(
                N_SAMP,
                "KSampler",
                title=f"KSampler (H3 {ctx.meta['acceleration_profile']}: {steps} steps)",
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
                denoise=float(sampler_cfg.get("denoise", 1.0)),
            )
            ctx.meta["steps"] = steps
            ctx.meta["use_selflift"] = False

        ctx.latent = ref(N_SAMP, 0)
        ctx.meta["seed"] = seed
        ctx.meta["cfg"] = cfg_val

    def build_decode(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.latent, ctx.vae, ctx.audio_vae)):
            raise ValueError("MiniMaxH3Adapter requires latent, vae, and audio_vae before decoding.")

        vdec_id = graph.add(
            "decode",
            "VAEDecode",
            title="H3 Video VAE Decode",
            group="Output",
            samples=ctx.latent,
            vae=ctx.vae,
        )
        adec_id = graph.add(
            "adecode",
            "VAEDecodeAudio",
            title="H3 Audio VAE Decode",
            group="Output",
            samples=ctx.latent,
            vae=ctx.audio_vae,
        )
        ctx.image = ref(vdec_id, 0)
        ctx.audio = ref(adec_id, 0)

    def build_save(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.image is None or ctx.audio is None:
            raise ValueError("MiniMaxH3Adapter requires ctx.image and ctx.audio before saving.")

        output_cfg = spec.get("output") or {}
        prefix = str(output_cfg.get("filename_prefix") or "H3_Modular/clip")
        fps = float(ctx.meta.get("fps", 24.0))

        cv_id = graph.add(
            "cv",
            "CreateVideo",
            title="Mux Video & Audio (24fps)",
            group="Output",
            images=ctx.image,
            audio=ctx.audio,
            fps=fps,
        )
        graph.add(
            N_SAVE,
            "SaveVideo",
            title="Save H3 Video (MP4)",
            group="Output",
            video=ref(cv_id, 0),
            filename_prefix=prefix,
            format="mp4",
            **{"format.codec": "h264"},
        )
        ctx.meta["filename_prefix"] = prefix
