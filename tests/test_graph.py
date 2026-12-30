"""Offline unit tests for ComfyGraph, bypass(), validation, and dimension utilities."""

from __future__ import annotations

import unittest

from comfy_modular.context import resolve_dimensions
from comfy_modular.graph import ComfyGraph, GraphValidationError


class TestResolveDimensions(unittest.TestCase):
    def test_explicit_dimensions_rounded_to_32(self) -> None:
        self.assertEqual(resolve_dimensions({"width": 1000, "height": 1500}), (992, 1504))

    def test_aspect_and_long_side(self) -> None:
        self.assertEqual(resolve_dimensions({"aspect": "3:4", "long_side": 1344}), (1024, 1344))
        self.assertEqual(resolve_dimensions({"aspect": "16:9", "long_side": 1280}), (1280, 704))

    def test_megapixels_mode(self) -> None:
        w, h = resolve_dimensions({"aspect": "16:9", "megapixels": 0.4})
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)
        self.assertGreater(w, h)


class TestComfyGraph(unittest.TestCase):
    def test_bypass_single_and_fanout_consumers(self) -> None:
        g = ComfyGraph()
        g.add("unet", "UNETLoader", unet_name="base.safetensors")
        g.add("lora_a", "LoraLoaderModelOnly", model=("unet", 0), lora_name="a.safetensors", strength_model=0.8)
        g.add("lora_b", "LoraLoaderModelOnly", model=("lora_a", 0), lora_name="b.safetensors", strength_model=0.5)
        g.add("sched", "BasicScheduler", model=("lora_b", 0), steps=8)
        g.add("isamp", "KSampler", model=("lora_b", 0))

        g.bypass("lora_b", input_port="model")

        self.assertFalse(g.has("lora_b"))
        self.assertEqual(g.get("sched").inputs["model"], ["lora_a", 0])
        self.assertEqual(g.get("isamp").inputs["model"], ["lora_a", 0])

        g.bypass("lora_a", input_port="model")
        self.assertFalse(g.has("lora_a"))
        self.assertEqual(g.get("sched").inputs["model"], ["unet", 0])
        self.assertEqual(g.get("isamp").inputs["model"], ["unet", 0])

    def test_from_api_dict_and_bypass_numeric_template(self) -> None:
        template = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors"}},
            "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "x.safetensors", "strength_model": 1.0}},
            "3": {"class_type": "KSampler", "inputs": {"model": ["2", 0]}},
        }
        g = ComfyGraph.from_api_dict(template)
        g.bypass("2", input_port="model")
        out = g.to_api_dict()
        self.assertNotIn("2", out)
        self.assertEqual(out["3"]["inputs"]["model"], ["1", 0])

    def test_validation_catches_missing_contracts_and_dangling_links(self) -> None:
        g = ComfyGraph()
        g.add("a", "CLIPTextEncode", clip=("missing_clip", 0), text="hi")
        errors = g.validate()
        self.assertTrue(any("ienc" in e for e in errors))
        self.assertTrue(any("missing_clip" in e for e in errors))

    def test_validation_catches_cycle(self) -> None:
        g = ComfyGraph()
        g.add("ienc", "NodeA", x=("isamp", 0))
        g.add("isamp", "NodeB", x=("ienc", 0))
        g.add("isave", "SaveImage", images=("isamp", 0))
        with self.assertRaises(GraphValidationError) as ctx:
            g.assert_valid()
        self.assertTrue(any("Cycle" in e for e in ctx.exception.errors))

    def test_validation_catches_self_loop(self) -> None:
        g = ComfyGraph()
        g.add("ienc", "NodeA", x=("ienc", 0))
        g.add("isamp", "NodeB", x=("ienc", 0))
        g.add("isave", "SaveImage", images=("isamp", 0))
        errors = g.validate()
        self.assertTrue(any("self-loop" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
