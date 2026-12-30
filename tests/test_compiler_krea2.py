"""Offline unit tests for WorkflowCompiler, Krea2Adapter, and LoraStackBlock."""

from __future__ import annotations

import unittest
from typing import Any, Dict

from comfy_modular import N_ENC, N_SAMP, N_SAVE, PipeContext, create_default_compiler
from comfy_modular.context import ref
from comfy_modular.graph import ComfyGraph


class DummyPostFXBlock:
    """Test custom post-decode block verifying pluggable architecture without touching adapters."""

    name = "dummy_post_fx"
    stage = "post_decode"

    def is_enabled(self, spec: Dict[str, Any]) -> bool:
        return bool(((spec.get("modules") or {}).get("custom_post_fx") or {}).get("enabled", False))

    def apply(self, graph: ComfyGraph, ctx: PipeContext, spec: Dict[str, Any]) -> None:
        fx_cfg = (spec.get("modules") or {}).get("custom_post_fx") or {}
        loader_id = graph.add(
            "fx_model",
            "UpscaleModelLoader",
            group="Post-Processing",
            model_name=fx_cfg.get("model", "4x-UltraSharp.pth"),
        )
        fx_id = graph.add(
            "fx_apply",
            "ImageUpscaleWithModel",
            group="Post-Processing",
            upscale_model=ref(loader_id, 0),
            image=ctx.image,
        )
        ctx.image = ref(fx_id, 0)


class TestKrea2Compiler(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = create_default_compiler()

    def test_krea2_turbo_zero_loras_omits_lora_nodes(self) -> None:
        spec = {
            "adapter": "krea2_turbo",
            "task": "t2i",
            "prompt": "k2char, studio portrait",
            "sampler": {"seed": 123},
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertIn(N_ENC, api)
        self.assertIn(N_SAMP, api)
        self.assertIn(N_SAVE, api)
        self.assertEqual(api[N_SAMP]["inputs"]["model"], ["unet", 0])
        self.assertEqual(api[N_SAMP]["inputs"]["steps"], 8)
        self.assertEqual(api[N_SAMP]["inputs"]["cfg"], 1.0)
        self.assertFalse(any(n["class_type"].startswith("LoraLoader") for n in api.values()))
        self.assertEqual(res.meta["applied_blocks"], [])

    def test_krea2_turbo_lora_stack_filtering_and_group_multipliers(self) -> None:
        spec = {
            "adapter": "krea2_turbo",
            "task": "t2i",
            "prompt": "k2char, golden hour street portrait",
            "sampler": {"seed": 42},
            "modules": {
                "loras": [
                    {"name": "char.safetensors", "strength": 0.95, "group": "character", "enabled": True},
                    {"name": "disabled.safetensors", "strength": 0.8, "group": "style", "enabled": False},
                    {"name": "zero_group.safetensors", "strength": 0.5, "group": "muted", "enabled": True},
                    {"name": "action.safetensors", "strength": 0.5, "group": "action", "enabled": True},
                ],
                "group_multipliers": {
                    "character": 1.0,
                    "muted": 0.0,
                    "action": 0.6,
                },
            },
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        # Only char (lora_0) and action (lora_1) should exist
        self.assertIn("lora_0", api)
        self.assertIn("lora_1", api)
        self.assertNotIn("lora_2", api)

        self.assertEqual(api["lora_0"]["inputs"]["model"], ["unet", 0])
        self.assertEqual(api["lora_0"]["inputs"]["lora_name"], "char.safetensors")
        self.assertAlmostEqual(api["lora_0"]["inputs"]["strength_model"], 0.95)

        self.assertEqual(api["lora_1"]["inputs"]["model"], ["lora_0", 0])
        self.assertEqual(api["lora_1"]["inputs"]["lora_name"], "action.safetensors")
        self.assertAlmostEqual(api["lora_1"]["inputs"]["strength_model"], 0.3)

        self.assertEqual(api[N_SAMP]["inputs"]["model"], ["lora_1", 0])
        self.assertEqual(res.meta["applied_blocks"], ["lora_stack"])

    def test_krea2_raw_uses_negative_clip_encode(self) -> None:
        spec = {
            "adapter": "krea2_raw",
            "task": "t2i",
            "prompt": "k2char, editorial photo",
            "negative_prompt": "blurry, watermark",
            "sampler": {"seed": 7},
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertIn("neg_enc", api)
        self.assertNotIn("neg_zero", api)
        self.assertEqual(api["neg_enc"]["class_type"], "CLIPTextEncode")
        self.assertEqual(api["neg_enc"]["inputs"]["text"], "blurry, watermark")
        self.assertEqual(api[N_SAMP]["inputs"]["negative"], ["neg_enc", 0])
        self.assertEqual(api[N_SAMP]["inputs"]["steps"], 28)
        self.assertEqual(api[N_SAMP]["inputs"]["cfg"], 3.5)

    def test_krea2_i2i_wiring_and_default_denoise(self) -> None:
        spec = {
            "adapter": "krea2_turbo",
            "task": "i2i",
            "prompt": "k2char, change coat to navy wool",
            "size": {"aspect": "3:4", "long_side": 1024},
            "inputs": {"images": [{"comfy_name": "anchor.png", "role": "init"}]},
            "sampler": {"seed": 99},
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertIn("init_img", api)
        self.assertIn("init_scale", api)
        self.assertIn("init_latent", api)
        self.assertNotIn("empty_latent", api)
        self.assertEqual(api["init_img"]["inputs"]["image"], "anchor.png")
        self.assertEqual(api[N_SAMP]["inputs"]["latent_image"], ["init_latent", 0])
        self.assertAlmostEqual(api[N_SAMP]["inputs"]["denoise"], 0.75)

    def test_custom_post_decode_block_plugs_cleanly(self) -> None:
        self.compiler.register_block(DummyPostFXBlock())

        base_spec = {
            "adapter": "krea2_turbo",
            "prompt": "k2char, portrait",
            "sampler": {"seed": 1},
            "modules": {"custom_post_fx": {"enabled": False}},
        }
        res_off = self.compiler.compile(base_spec)
        self.assertNotIn("fx_apply", res_off.api_prompt)
        self.assertEqual(res_off.api_prompt[N_SAVE]["inputs"]["images"], ["decode", 0])

        base_spec["modules"]["custom_post_fx"]["enabled"] = True
        res_on = self.compiler.compile(base_spec)
        self.assertIn("fx_apply", res_on.api_prompt)
        self.assertEqual(res_on.api_prompt["fx_apply"]["inputs"]["image"], ["decode", 0])
        self.assertEqual(res_on.api_prompt[N_SAVE]["inputs"]["images"], ["fx_apply", 0])


if __name__ == "__main__":
    unittest.main()
