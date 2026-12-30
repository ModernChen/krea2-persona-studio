"""Krea2EditBlock: identity-preserving instruction editing for Krea 2.

Supports both leading community backends via `backend`:
  - "krea2edit" (default): lbouaraba/comfyui-krea2edit
      (`Krea2EditGroundedEncode` + `Krea2EditModelPatch`, up to 2 refs)
  - "ostris": ostris/ComfyUI-Krea2-Ostris-Edit
      (`TextEncodeKrea2OstrisEdit` + `Krea2OstrisEditModelPatch`, up to 3 refs + kv_cache)

Replaces the contracted conditioning node `ienc` in-place while preserving
all downstream links (`neg_zero`, `isamp`) and registers every reference image
for post-run `verify_wiring()`.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..context import N_ENC, PipeContext, ref
from ..graph import ComfyGraph


class Krea2EditBlock:
    """Upgrades a Krea 2 generation graph into an instruction-based identity editor."""

    name = "krea2_edit"
    stage = "pre_sampler"

    @staticmethod
    def _cfg(spec: Dict[str, Any]) -> Dict[str, Any]:
        return ((spec.get("modules") or {}).get("krea2_edit") or {})

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(self._cfg(spec).get("enabled", False))

    @staticmethod
    def _collect_images(spec: Dict[str, Any], cfg: Dict[str, Any]) -> List[str]:
        imgs: List[str] = []
        raw = cfg.get("images")
        if isinstance(raw, list):
            for x in raw:
                if isinstance(x, str) and x.strip():
                    imgs.append(x.strip())
                elif isinstance(x, dict) and str(x.get("comfy_name") or "").strip():
                    imgs.append(str(x["comfy_name"]).strip())
        elif isinstance(cfg.get("image"), str) and cfg["image"].strip():
            imgs.append(cfg["image"].strip())

        if not imgs:
            for item in (spec.get("inputs") or {}).get("images") or []:
                if isinstance(item, dict) and str(item.get("comfy_name") or "").strip():
                    imgs.append(str(item["comfy_name"]).strip())
        if not imgs:
            raise ValueError("krea2_edit requires at least one reference image.")
        return imgs

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        if any(x is None for x in (ctx.model, ctx.clip, ctx.vae, ctx.latent)):
            raise ValueError("Krea2EditBlock requires model, clip, vae, and latent.")

        cfg = self._cfg(spec)
        backend = str(cfg.get("backend") or "krea2edit").lower()
        images = self._collect_images(spec, cfg)
        prompt = str(spec.get("prompt") or "").strip()

        if backend == "ostris":
            self._apply_ostris(graph, ctx, cfg, prompt, images)
        elif backend == "krea2edit":
            self._apply_krea2edit(graph, ctx, cfg, prompt, images)
        else:
            raise ValueError(f"Unknown krea2_edit backend '{backend}'. Expected 'krea2edit' or 'ostris'.")

    def _apply_krea2edit(
        self,
        graph: ComfyGraph,
        ctx: PipeContext,
        cfg: Dict[str, Any],
        prompt: str,
        images: List[str],
    ) -> None:
        img_a = images[0]
        load_a = graph.add(
            "edit_img_a",
            "LoadImage",
            title="Edit Source Image (Primary)",
            group="Control & Reference",
            image=img_a,
        )
        lat_a = graph.add(
            "edit_lat_a",
            "VAEEncode",
            title="Encode Edit Source Latent",
            group="Control & Reference",
            pixels=ref(load_a, 0),
            vae=ctx.vae,
        )
        ctx.meta.setdefault("expected_images", []).append(
            {"node_id": load_a, "comfy_name": img_a, "enc_slot": "image"}
        )

        enc_inputs: Dict[str, Any] = {
            "clip": ctx.clip,
            "prompt": prompt,
            "image": ref(load_a, 0),
            "grounding_px": int(cfg.get("grounding_px", 768)),
            "system_prompt": str(cfg.get("system_prompt") or ""),
        }
        patch_inputs: Dict[str, Any] = {
            "model": ctx.model,
            "source_latent": ref(lat_a, 0),
            "vae": ctx.vae,
            "source_image": ref(load_a, 0),
            "target_latent": ctx.latent,
            "ref_boost": float(cfg.get("ref_boost", 1.0)),
            "fit_mode": str(cfg.get("fit_mode") or "fit"),
        }

        if len(images) >= 2:
            img_b = images[1]
            load_b = graph.add(
                "edit_img_b",
                "LoadImage",
                title="Edit Secondary Image (Subject)",
                group="Control & Reference",
                image=img_b,
            )
            lat_b = graph.add(
                "edit_lat_b",
                "VAEEncode",
                title="Encode Secondary Edit Latent",
                group="Control & Reference",
                pixels=ref(load_b, 0),
                vae=ctx.vae,
            )
            enc_inputs["image_b"] = ref(load_b, 0)
            patch_inputs["source_latent_b"] = ref(lat_b, 0)
            patch_inputs["source_image_b"] = ref(load_b, 0)
            patch_inputs["ref_boost_a"] = float(cfg.get("ref_boost_a", 1.0))
            ctx.meta["expected_images"].append(
                {"node_id": load_b, "comfy_name": img_b, "enc_slot": "image_b"}
            )

        # Replace contracted node 'ienc' with grounded encoder
        graph.add(
            N_ENC,
            "Krea2EditGroundedEncode",
            title="Krea 2 Edit Grounded Encode",
            group="Prompt & Conditioning",
            overwrite=True,
            **enc_inputs,
        )
        ctx.positive = ref(N_ENC, 0)

        patch_id = graph.add(
            "edit_patch",
            "Krea2EditModelPatch",
            title="Krea 2 Edit Model Patch",
            group="Control & Reference",
            **patch_inputs,
        )
        ctx.model = ref(patch_id, 0)
        ctx.meta["krea2_edit"] = {"backend": "krea2edit", "num_refs": min(2, len(images))}

    def _apply_ostris(
        self,
        graph: ComfyGraph,
        ctx: PipeContext,
        cfg: Dict[str, Any],
        prompt: str,
        images: List[str],
    ) -> None:
        enc_inputs: Dict[str, Any] = {
            "clip": ctx.clip,
            "prompt": prompt,
            "vae": ctx.vae,
        }
        for idx, img_name in enumerate(images[:3], start=1):
            load_id = graph.add(
                f"edit_img_{idx}",
                "LoadImage",
                title=f"Ostris Edit Reference {idx}",
                group="Control & Reference",
                image=img_name,
            )
            slot = f"image{idx}"
            enc_inputs[slot] = ref(load_id, 0)
            ctx.meta.setdefault("expected_images", []).append(
                {"node_id": load_id, "comfy_name": img_name, "enc_slot": slot}
            )

        graph.add(
            N_ENC,
            "TextEncodeKrea2OstrisEdit",
            title="Text Encode Krea 2 Ostris Edit",
            group="Prompt & Conditioning",
            overwrite=True,
            **enc_inputs,
        )
        ctx.positive = ref(N_ENC, 0)

        patch_id = graph.add(
            "edit_patch",
            "Krea2OstrisEditModelPatch",
            title="Krea 2 Ostris Edit Model Patch",
            group="Control & Reference",
            model=ctx.model,
            kv_cache=bool(cfg.get("kv_cache", False)),
        )
        ctx.model = ref(patch_id, 0)
        ctx.meta["krea2_edit"] = {
            "backend": "ostris",
            "num_refs": min(3, len(images)),
            "kv_cache": bool(cfg.get("kv_cache", False)),
        }
