"""H3FunControlNetBlock: MiniMax H3 Fun ControlNet Union (Depth / Pose / Canny / Clay).

Uses ComfyUI 0.35+ built-in core nodes (zero extra custom nodes required):
  - `ModelPatchLoader` (loads patch from `models/model_patches/`)
  - `LoadVideo` + `GetVideoComponents` (decodes 24fps control video into IMAGE frames)
  - Optional built-in `Canny` preprocessor (extracts clean contours directly from
    raw 3D white/grey clay renders without requiring a separate Z-Depth pass)
  - Optional `LoadImage` slot 1 (`MASK`, derived from the PNG alpha channel as
    `1 - alpha`) for masked inpainting; opaque RGB black/white PNGs without an
    alpha channel evaluate to an all-zero mask in ComfyUI
  - `MiniMaxH3FunControlNetApply` (injects structural control onto `ctx.model`)

Ordering safety:
  This block runs at stage='pre_sampler', which executes AFTER
  `MiniMaxH3Adapter.build_conditioning()` applies `BlockSparseAttention`.
  This preserves the required `BlockSparseAttention -> MiniMaxH3FunControlNetApply`
  order and avoids upstream sparse-attention patch clobbering (ComfyUI#16344).
"""

from __future__ import annotations

from typing import Any, Dict

from ..context import PipeContext, ref
from ..graph import ComfyGraph

H3_FUN_CONTROLNET_DEFAULT_PATCH = "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors"
H3_FUN_CONTROLNET_HF_REPO = "Comfy-Org/MiniMax-H3"
H3_FUN_CONTROLNET_HF_PATH = f"model_patches/{H3_FUN_CONTROLNET_DEFAULT_PATCH}"


class H3FunControlNetBlock:
    """Attaches a MiniMax H3 Fun ControlNet Union patch onto ctx.model.

    Notes:
      - Only compatible with ``adapter == "minimax_h3"``.
      - ``mask_image`` is wired from ``LoadImage`` output slot 1 (alpha channel
        ``MASK``). Provide an RGBA PNG whose transparency encodes the masked
        region; opaque RGB grayscale PNGs produce an empty mask.
    """

    name = "h3_fun_controlnet"
    stage = "pre_sampler"

    @staticmethod
    def _cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
        return (spec.get("modules") or {}).get("h3_fun_controlnet") or {}

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(self._cfg(spec).get("enabled", False))

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if ctx.meta.get("adapter") != "minimax_h3":
            raise ValueError(
                f"H3FunControlNetBlock only supports adapter 'minimax_h3', got '{ctx.meta.get('adapter')}'."
            )
        if ctx.model is None or ctx.vae is None:
            raise ValueError("H3FunControlNetBlock requires ctx.model and ctx.vae (MiniMax H3).")

        cfg = self._cfg(spec)
        patch_name = str(cfg.get("patch_name") or H3_FUN_CONTROLNET_DEFAULT_PATCH).strip()
        control_video = str(cfg.get("control_video") or "").strip()
        mask_image = str(cfg.get("mask_image") or "").strip()
        source_video = str(cfg.get("source_video") or "").strip()

        if not control_video and not mask_image:
            raise ValueError("h3_fun_controlnet requires 'control_video' (or 'mask_image').")

        strength = float(cfg.get("strength", 1.0))
        if strength < 0.0:
            raise ValueError(f"h3_fun_controlnet 'strength' must be >= 0.0, got {strength}.")

        start_percent = float(cfg.get("start_percent", 0.0))
        # Releasing control around 0.8 (or 0.6-0.7 for smooth clay/depth maps)
        # lets final denoising steps synthesize natural skin/fabric micro-textures.
        end_percent = float(cfg.get("end_percent", 0.8))
        if start_percent < 0.0 or end_percent > 1.0 or start_percent > end_percent:
            raise ValueError(
                "h3_fun_controlnet requires 0.0 <= start_percent <= end_percent <= 1.0, "
                f"got start_percent={start_percent}, end_percent={end_percent}."
            )

        preprocess = str(cfg.get("preprocess") or "none").strip().lower()
        if preprocess not in ("none", "canny"):
            raise ValueError(f"Unsupported h3_fun_controlnet preprocess '{preprocess}'. Expected 'none' or 'canny'.")

        canny_low = 0.15
        canny_high = 0.45
        if preprocess == "canny":
            canny_low = float(cfg.get("canny_low", 0.15))
            canny_high = float(cfg.get("canny_high", 0.45))
            if not (0.01 <= canny_low < canny_high <= 0.99):
                raise ValueError(
                    "h3_fun_controlnet requires 0.01 <= canny_low < canny_high <= 0.99 "
                    f"when preprocess='canny', got canny_low={canny_low}, canny_high={canny_high}."
                )

        patch_id = graph.add(
            "h3_ctrl_patch",
            "ModelPatchLoader",
            title=f"Load H3 ControlNet Patch ({patch_name})",
            group="Control & Reference",
            name=patch_name,
        )

        apply_inputs: Dict[str, Any] = {
            "model": ctx.model,
            "model_patch": ref(patch_id, 0),
            "vae": ctx.vae,
            "strength": strength,
            "start_percent": start_percent,
            "end_percent": end_percent,
        }

        if control_video:
            vid_id = graph.add(
                "h3_ctrl_vid",
                "LoadVideo",
                title="Load H3 Control Video (Clay/Depth/Pose)",
                group="Control & Reference",
                file=control_video,
            )
            comp_id = graph.add(
                "h3_ctrl_comp",
                "GetVideoComponents",
                title="Extract Control Video Frames",
                group="Control & Reference",
                video=ref(vid_id, 0),
            )
            frames_ref = ref(comp_id, 0)

            if preprocess == "canny":
                canny_id = graph.add(
                    "h3_ctrl_canny",
                    "Canny",
                    title="Extract Clay/Structure Canny Edges",
                    group="Control & Reference",
                    image=frames_ref,
                    low_threshold=canny_low,
                    high_threshold=canny_high,
                )
                frames_ref = ref(canny_id, 0)

            apply_inputs["control_video"] = frames_ref

        if mask_image:
            mask_id = graph.add(
                "h3_ctrl_mask",
                "LoadImage",
                title="Load H3 Inpaint Mask",
                group="Control & Reference",
                image=mask_image,
            )
            apply_inputs["mask"] = ref(mask_id, 1)
            ctx.meta.setdefault("expected_images", []).append(
                {"node_id": mask_id, "comfy_name": mask_image}
            )
            if source_video:
                src_vid_id = graph.add(
                    "h3_ctrl_src_vid",
                    "LoadVideo",
                    title="Load H3 Inpaint Source Video",
                    group="Control & Reference",
                    file=source_video,
                )
                src_comp_id = graph.add(
                    "h3_ctrl_src_comp",
                    "GetVideoComponents",
                    title="Extract Inpaint Source Frames",
                    group="Control & Reference",
                    video=ref(src_vid_id, 0),
                )
                apply_inputs["source_video"] = ref(src_comp_id, 0)

        apply_id = graph.add(
            "h3_ctrl_apply",
            "MiniMaxH3FunControlNetApply",
            title=f"Apply H3 Fun ControlNet ({preprocess}, {strength:g})",
            group="Control & Reference",
            **apply_inputs,
        )

        ctx.model = ref(apply_id, 0)
        ctx.meta["h3_fun_controlnet"] = {
            "patch_name": patch_name,
            "control_video": control_video or None,
            "preprocess": preprocess,
            "strength": strength,
            "start_percent": start_percent,
            "end_percent": end_percent,
            "has_mask": bool(mask_image),
        }
