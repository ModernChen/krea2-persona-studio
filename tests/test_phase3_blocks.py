"""Offline unit & mock-server tests for all Phase 3 pluggable blocks and rewriter."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List

from comfy_modular import ComfyClient, N_ENC, N_SAMP, N_SAVE, create_default_compiler
from comfy_modular.blocks.rewriter import build_local_rewrite_graph, maybe_rewrite_prompt


class TestPhase3Blocks(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = create_default_compiler()

    def test_nag_block_for_krea2_turbo(self) -> None:
        # Disabled -> zero NAG nodes
        spec_off = {
            "adapter": "krea2_turbo",
            "prompt": "k2char, editorial portrait",
            "negative_prompt": "plastic skin, blurry",
            "sampler": {"seed": 1},
            "modules": {"krea2_nag": {"enabled": False}},
        }
        res_off = self.compiler.compile(spec_off)
        self.assertNotIn("nag_patch", res_off.api_prompt)

        # Enabled -> patches model with Krea2NormalizedAttentionGuidance
        spec_on = dict(spec_off, modules={"krea2_nag": {"enabled": True, "phi": 5.0, "alpha": 0.3}})
        res_on = self.compiler.compile(spec_on)
        api = res_on.api_prompt
        self.assertIn("nag_neg", api)
        self.assertIn("nag_patch", api)
        self.assertEqual(api["nag_patch"]["class_type"], "Krea2NormalizedAttentionGuidance")
        self.assertEqual(api["nag_patch"]["inputs"]["nag_negative"], ["nag_neg", 0])
        self.assertEqual(api["nag_patch"]["inputs"]["phi"], 5.0)
        self.assertEqual(api[N_SAMP]["inputs"]["model"], ["nag_patch", 0])

    def test_controlnet_block_depth_vs_pose_defaults(self) -> None:
        spec_depth = {
            "adapter": "krea2_turbo",
            "prompt": "k2char, architectural studio",
            "sampler": {"seed": 2},
            "modules": {
                "krea2_controlnet": {
                    "enabled": True,
                    "control_type": "depth",
                    "lora_name": "Krea-2-depth-controlnet.safetensors",
                    "image": "depth_map.png",
                    "strength": 0.85,
                }
            },
        }
        res = self.compiler.compile(spec_depth)
        api = res.api_prompt
        self.assertEqual(api["ctrl_enc"]["class_type"], "Krea2ControlImageEncode")
        self.assertEqual(api["ctrl_enc"]["inputs"]["channel_mode"], "grayscale")
        self.assertEqual(api["ctrl_enc"]["inputs"]["normalize"], "per_image_minmax")
        self.assertEqual(api["ctrl_lora"]["class_type"], "Krea2ControlLoRALoader")
        self.assertEqual(api["ctrl_apply"]["class_type"], "Krea2ControlApply")
        self.assertEqual(api[N_SAMP]["inputs"]["model"], ["ctrl_apply", 0])
        self.assertTrue(any(e["comfy_name"] == "depth_map.png" for e in res.meta["expected_images"]))

        spec_pose = dict(
            spec_depth,
            modules={
                "krea2_controlnet": {
                    "enabled": True,
                    "control_type": "pose",
                    "lora_name": "krea2_pose.safetensors",
                    "image": "pose.png",
                }
            },
        )
        res_pose = self.compiler.compile(spec_pose)
        self.assertEqual(res_pose.api_prompt["ctrl_enc"]["inputs"]["channel_mode"], "rgb")
        self.assertEqual(res_pose.api_prompt["ctrl_enc"]["inputs"]["normalize"], "none")

    def test_style_transfer_block(self) -> None:
        spec = {
            "adapter": "krea2_turbo",
            "prompt": "k2char, night street portrait",
            "sampler": {"seed": 3},
            "modules": {
                "krea2_style": {
                    "enabled": True,
                    "image": "wong_kar_wai_ref.jpg",
                    "style_strength": 0.9,
                }
            },
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt
        self.assertEqual(api["style_ref"]["class_type"], "Krea2StyleReference")
        self.assertEqual(api["style_patch"]["class_type"], "Krea2StyleTransfer")
        self.assertEqual(api["style_patch"]["inputs"]["style_strength"], 0.9)
        self.assertEqual(api[N_SAMP]["inputs"]["model"], ["style_patch", 0])

    def test_edit_block_krea2edit_and_ostris_backends(self) -> None:
        # 1) lbouaraba/comfyui-krea2edit (2 refs)
        spec_k2e = {
            "adapter": "krea2_turbo",
            "prompt": "change jacket to cream wool trench coat",
            "sampler": {"seed": 4},
            "modules": {
                "krea2_edit": {
                    "enabled": True,
                    "backend": "krea2edit",
                    "images": ["scene.png", "subject.png"],
                    "ref_boost": 1.15,
                }
            },
        }
        res_k2e = self.compiler.compile(spec_k2e)
        api_k2e = res_k2e.api_prompt
        self.assertEqual(api_k2e[N_ENC]["class_type"], "Krea2EditGroundedEncode")
        self.assertEqual(api_k2e[N_ENC]["inputs"]["image"], ["edit_img_a", 0])
        self.assertEqual(api_k2e[N_ENC]["inputs"]["image_b"], ["edit_img_b", 0])
        self.assertEqual(api_k2e["edit_patch"]["class_type"], "Krea2EditModelPatch")
        self.assertEqual(api_k2e[N_SAMP]["inputs"]["model"], ["edit_patch", 0])
        self.assertEqual(len(res_k2e.meta["expected_images"]), 2)

        # 2) ostris/ComfyUI-Krea2-Ostris-Edit (3 refs + kv_cache)
        spec_ostris = {
            "adapter": "krea2_turbo",
            "prompt": "place subject from Picture 1 into cafe from Picture 2",
            "sampler": {"seed": 5},
            "modules": {
                "krea2_edit": {
                    "enabled": True,
                    "backend": "ostris",
                    "images": ["p1.png", "p2.png", "p3.png"],
                    "kv_cache": True,
                }
            },
        }
        res_ostris = self.compiler.compile(spec_ostris)
        api_ostris = res_ostris.api_prompt
        self.assertEqual(api_ostris[N_ENC]["class_type"], "TextEncodeKrea2OstrisEdit")
        self.assertEqual(api_ostris[N_ENC]["inputs"]["image3"], ["edit_img_3", 0])
        self.assertEqual(api_ostris["edit_patch"]["class_type"], "Krea2OstrisEditModelPatch")
        self.assertTrue(api_ostris["edit_patch"]["inputs"]["kv_cache"])

    def test_upscale_block_with_two_pass_refinement(self) -> None:
        spec = {
            "adapter": "krea2_turbo",
            "prompt": "k2char, close-up film portrait",
            "sampler": {"seed": 10},
            "modules": {
                "upscale": {
                    "enabled": True,
                    "model": "4x-UltraSharp.pth",
                    "scale": 1.5,
                    "refine": True,
                    "refine_steps": 4,
                    "refine_denoise": 0.2,
                }
            },
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt
        self.assertEqual(api["up_apply"]["inputs"]["image"], ["decode", 0])
        self.assertEqual(api["up_scale_by"]["class_type"], "ImageScaleBy")
        self.assertAlmostEqual(api["up_scale_by"]["inputs"]["scale_by"], 0.375)
        self.assertEqual(api["refine_enc"]["inputs"]["pixels"], ["up_scale_by", 0])
        self.assertEqual(api["refine_samp"]["inputs"]["steps"], 4)
        self.assertAlmostEqual(api["refine_samp"]["inputs"]["denoise"], 0.2)
        self.assertEqual(api[N_SAVE]["inputs"]["images"], ["refine_dec", 0])

    def test_all_blocks_combined_with_ui_export(self) -> None:
        spec = {
            "adapter": "krea2_turbo",
            "prompt": "k2char, cinematic rainy Tokyo street",
            "negative_prompt": "plastic skin, overprocessed",
            "size": {"aspect": "3:4", "long_side": 1344},
            "sampler": {"seed": 42, "steps": 8, "cfg": 1.0},
            "modules": {
                "loras": [{"name": "char_BEST.safetensors", "strength": 0.95, "group": "character"}],
                "krea2_controlnet": {
                    "enabled": True,
                    "control_type": "pose",
                    "lora_name": "krea2_pose.safetensors",
                    "image": "pose.png",
                },
                "krea2_style": {"enabled": True, "image": "style.jpg"},
                "krea2_nag": {"enabled": True},
                "upscale": {"enabled": True, "scale": 2.0, "refine": True},
            },
            "output": {"filename_prefix": "Krea2_FullStack", "export_ui_json": True},
        }
        res = self.compiler.compile(spec)
        self.assertEqual(
            res.meta["applied_blocks"],
            ["lora_stack", "krea2_controlnet", "krea2_style", "krea2_nag", "upscale"],
        )
        ui = res.ui_workflow
        self.assertIsNotNone(ui)
        assert ui is not None

        nodes_by_id = {n["id"]: n for n in ui["nodes"]}
        for link in ui["links"]:
            link_id, src_id, src_slot, dst_id, dst_slot, _ = link
            self.assertIn(link_id, nodes_by_id[src_id]["outputs"][src_slot]["links"])
            self.assertEqual(nodes_by_id[dst_id]["inputs"][dst_slot]["link"], link_id)
            self.assertLess(nodes_by_id[src_id]["pos"][0], nodes_by_id[dst_id]["pos"][0])

        group_titles = {g["title"] for g in ui["groups"]}
        self.assertTrue({"Model & LoRA", "Control & Reference", "Prompt & Conditioning", "Sampling", "Post-Processing", "Output"}.issubset(group_titles))


class TestLocalPromptRewriter(unittest.TestCase):
    def test_local_rewrite_graph_and_free_vram(self) -> None:
        g = build_local_rewrite_graph("k2char in a cafe", seed=11)
        api = g.to_api_dict()
        self.assertEqual(api["rw_clip"]["class_type"], "CLIPLoader")
        self.assertEqual(api["rw_gen"]["class_type"], "TextGenerate")
        self.assertEqual(api["rw_out"]["class_type"], "PreviewAny")

        free_calls: List[Dict[str, Any]] = []

        class RewriterMockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _json(self, obj: Any) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:  # noqa: N802
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/prompt":
                    self._json({"prompt_id": "rw-1"})
                elif self.path == "/free":
                    free_calls.append(json.loads(body.decode("utf-8")))
                    self._json({"ok": True})

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/history/rw-1":
                    self._json(
                        {
                            "rw-1": {
                                "status": {"status_str": "success"},
                                "outputs": {
                                    "rw_out": {
                                        "text": ["<think>internal</think>k2char, warm sunlit Parisian cafe portrait, 35mm film"]
                                    }
                                },
                            }
                        }
                    )

        server = ThreadingHTTPServer(("127.0.0.1", 0), RewriterMockHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            client = ComfyClient(f"http://127.0.0.1:{server.server_address[1]}", enable_ws=False)
            spec = {
                "prompt": "k2char cafe",
                "modules": {"rewriter": {"enabled": True, "provider": "local", "free_after": True}},
            }
            rewritten = maybe_rewrite_prompt(spec, client=client)
            self.assertEqual(rewritten, "k2char, warm sunlit Parisian cafe portrait, 35mm film")
            self.assertEqual(len(free_calls), 1)
            self.assertTrue(free_calls[0]["unload_models"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
