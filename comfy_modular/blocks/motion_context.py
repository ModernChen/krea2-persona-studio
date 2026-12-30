"""Paired MiniMax H3 MotionContext extension blocks (pre-sampler airlock + post-decode trim).

Backed by NikoDemon80/ComfyUI-H3-Motion-Context:
  - Pre-sampler (`MotionContextPreBlock`): loads the tail clip of a source video,
    extracts frames & audio, and pins `context_length` frames into `ctx.positive`
    conditioning before sampling.
  - Post-decode (`MotionContextPostBlock`): trims those exact pinned frames back off
    `ctx.image` and `ctx.audio` after VAE decoding so the new clip seamlessly joins
    onto the original video.
"""

from __future__ import annotations

from typing import Any, Dict

from ..context import PipeContext, ref
from ..graph import ComfyGraph


def _mc_cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
    return ((spec.get("modules") or {}).get("motion_context") or {})


def _find_tail_video(spec: Dict[str, Any], cfg: Dict[str, Any]) -> str:
    tail = str(cfg.get("tail_video") or "").strip()
    if tail:
        return tail
    for v in (spec.get("inputs") or {}).get("videos") or []:
        if isinstance(v, dict) and v.get("role") == "extend_tail":
            name = str(v.get("comfy_name") or "").strip()
            if name:
                return name
    raise ValueError("motion_context requires 'tail_video' or a video input with role='extend_tail'.")


class MotionContextPreBlock:
    """Pins source video tail into positive conditioning prior to sampling."""

    name = "motion_context_pre"
    stage = "pre_sampler"

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(_mc_cfg(spec).get("enabled", False))

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.positive, ctx.vae, ctx.latent, ctx.audio_vae)):
            raise ValueError(
                "MotionContextPreBlock requires positive, vae, latent, and audio_vae (MiniMax H3)."
            )

        cfg = _mc_cfg(spec)
        tail_video = _find_tail_video(spec, cfg)
        ctx_len = str(cfg.get("context_length", "22"))
        audio_ctx_len = int(cfg.get("audio_context_length", 24))

        ev_id = graph.add(
            "ev",
            "LoadVideo",
            title="Load Source Video Tail",
            group="Control & Reference",
            file=tail_video,
        )
        ec_id = graph.add(
            "ec",
            "GetVideoComponents",
            title="Split Tail Video & Audio",
            group="Control & Reference",
            video=ref(ev_id, 0),
        )
        mc_id = graph.add(
            "mc",
            "MiniMaxH3MotionContext",
            title=f"H3 Motion Context ({ctx_len} frames)",
            group="Control & Reference",
            conditioning=ctx.positive,
            vae=ctx.vae,
            latent=ctx.latent,
            context_length=ctx_len,
            audio_context_length=audio_ctx_len,
            context_frames=ref(ec_id, 0),
            audio_vae=ctx.audio_vae,
            context_audio=ref(ec_id, 1),
        )

        ctx.positive = ref(mc_id, 0)
        ctx.meta["motion_context_trim_ref"] = ref(mc_id, 1)
        ctx.meta["motion_context"] = {
            "tail_video": tail_video,
            "context_length": ctx_len,
            "audio_context_length": audio_ctx_len,
        }


class MotionContextPostBlock:
    """Trims pinned MotionContext frames from decoded video and audio before saving."""

    name = "motion_context_post"
    stage = "post_decode"

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(_mc_cfg(spec).get("enabled", False))

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        trim_ref = ctx.meta.get("motion_context_trim_ref")
        if trim_ref is None or ctx.image is None or ctx.audio is None:
            return

        cfg = _mc_cfg(spec)
        fps = float(cfg.get("fps", ctx.meta.get("fps", 24.0)))
        mt_id = graph.add(
            "mt",
            "MiniMaxH3MotionContextTrim",
            title="Trim Motion Context Overlap",
            group="Post-Processing",
            images=ctx.image,
            trim_frames=trim_ref,
            audio=ctx.audio,
            fps=fps,
            match_tail=bool(cfg.get("match_tail", True)),
        )
        ctx.image = ref(mt_id, 0)
        ctx.audio = ref(mt_id, 1)
