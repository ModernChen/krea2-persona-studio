"""Offline unit tests for MiniMax H3 clay/grey-model video references and Fun ControlNet Union."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from comfy_modular import (
    N_ENC,
    N_SAMP,
    N_SAVE,
    TELA_FUN_CONTROLNET_SPEC,
    build_tela_render_command,
    create_default_compiler,
)
from comfy_modular.adapters.minimax_h3 import check_h3_profile_files
from comfy_modular.blocks.h3_fun_controlnet import H3_FUN_CONTROLNET_DEFAULT_PATCH
from comfy_modular.web_server import StudioBackend, resolve_video_mentions


class TestH3FunControlNetBlock(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = create_default_compiler()

    def test_direct_depth_or_clay_control_video_and_sparse_ordering(self) -> None:
        spec = {
            "adapter": "minimax_h3",
            "task": "ref2va",
            "prompt": "subject_definitions:\n<Subject 1> from <Picture 1>.\nsummary:\nRealistic film render.",
            "duration_seconds": 8,
            "h3": {"acceleration_profile": "prism_lite"},
            "sampler": {"seed": 7},
            "inputs": {"images": [{"comfy_name": "char.png", "role": "ref"}]},
            "modules": {
                "h3_fun_controlnet": {
                    "enabled": True,
                    "control_video": "blender_depth_24fps.mp4",
                    "preprocess": "none",
                    "strength": 0.9,
                    "start_percent": 0.0,
                    "end_percent": 0.75,
                }
            },
            "output": {"export_ui_json": True},
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertIn("h3_fun_controlnet", res.meta["applied_blocks"])
        self.assertEqual(api["h3_ctrl_patch"]["class_type"], "ModelPatchLoader")
        self.assertEqual(api["h3_ctrl_patch"]["inputs"]["name"], H3_FUN_CONTROLNET_DEFAULT_PATCH)
        self.assertEqual(api["h3_ctrl_vid"]["class_type"], "LoadVideo")
        self.assertEqual(api["h3_ctrl_vid"]["inputs"]["file"], "blender_depth_24fps.mp4")
        self.assertEqual(api["h3_ctrl_comp"]["class_type"], "GetVideoComponents")
        self.assertNotIn("h3_ctrl_canny", api)

        apply_node = api["h3_ctrl_apply"]
        self.assertEqual(apply_node["class_type"], "MiniMaxH3FunControlNetApply")
        # Crucial ordering check: BlockSparseAttention MUST feed into FunControlNetApply, not vice versa
        self.assertEqual(apply_node["inputs"]["model"], ["h3_block_sparse", 0])
        self.assertEqual(apply_node["inputs"]["model_patch"], ["h3_ctrl_patch", 0])
        self.assertEqual(apply_node["inputs"]["vae"], ["vae", 0])
        self.assertEqual(apply_node["inputs"]["control_video"], ["h3_ctrl_comp", 0])
        self.assertAlmostEqual(apply_node["inputs"]["strength"], 0.9)
        self.assertAlmostEqual(apply_node["inputs"]["end_percent"], 0.75)
        self.assertEqual(api[N_SAMP]["inputs"]["model"], ["h3_ctrl_apply", 0])

        # Verify UI JSON export links are all structurally valid
        ui = res.ui_workflow
        assert ui is not None
        nodes_by_id = {n["id"]: n for n in ui["nodes"]}
        for link in ui["links"]:
            link_id, src_id, src_slot, dst_id, dst_slot, _ = link
            self.assertIn(link_id, nodes_by_id[src_id]["outputs"][src_slot]["links"])
            self.assertEqual(nodes_by_id[dst_id]["inputs"][dst_slot]["link"], link_id)

    def test_clay_canny_preprocessor_and_preset_spec_file(self) -> None:
        preset_path = Path(__file__).resolve().parent.parent / "workflows" / "specs" / "minimax_h3_clay_controlnet.json"
        spec = json.loads(preset_path.read_text(encoding="utf-8"))
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertEqual(api["h3_ctrl_canny"]["class_type"], "Canny")
        self.assertEqual(api["h3_ctrl_canny"]["inputs"]["image"], ["h3_ctrl_comp", 0])
        self.assertEqual(api["h3_ctrl_apply"]["inputs"]["control_video"], ["h3_ctrl_canny", 0])
        self.assertEqual(api[N_ENC]["class_type"], "MiniMaxH3ReferenceToVideo")
        self.assertEqual(api[N_SAVE]["class_type"], "SaveVideo")

    def test_mask_and_source_video_inpainting(self) -> None:
        spec = {
            "adapter": "minimax_h3",
            "task": "ref2va",
            "prompt": "Replace foreground subject with photorealistic actor.",
            "modules": {
                "h3_fun_controlnet": {
                    "enabled": True,
                    "mask_image": "fg_mask.png",
                    "source_video": "plate.mp4",
                    "strength": 1.0,
                }
            },
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertEqual(api["h3_ctrl_mask"]["class_type"], "LoadImage")
        self.assertEqual(api["h3_ctrl_apply"]["inputs"]["mask"], ["h3_ctrl_mask", 1])
        self.assertEqual(api["h3_ctrl_apply"]["inputs"]["source_video"], ["h3_ctrl_src_comp", 0])
        self.assertNotIn("control_video", api["h3_ctrl_apply"]["inputs"])

    def test_rejects_missing_control_video_and_mask(self) -> None:
        spec = {
            "adapter": "minimax_h3",
            "task": "ref2va",
            "prompt": "test",
            "modules": {"h3_fun_controlnet": {"enabled": True}},
        }
        with self.assertRaises(ValueError):
            self.compiler.compile(spec)

    def test_check_h3_profile_files_include_controlnet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_base = check_h3_profile_files(tmp, "prism_lite", include_controlnet=False)
            missing_with_cn = check_h3_profile_files(tmp, "prism_lite", include_controlnet=True)
            self.assertEqual(len(missing_with_cn), len(missing_base) + 1)
            self.assertIn(f"model_patches/{H3_FUN_CONTROLNET_DEFAULT_PATCH}", missing_with_cn)


class TestTelaClayAndControlNet(unittest.TestCase):
    def test_tela_ref_video_and_int8_controlnet_flags(self) -> None:
        cmd = build_tela_render_command(
            prompt="Replace grey clay figure with <Picture 1>.",
            out_path="/tmp/out.mp4",
            ref_images=["/tmp/char.png"],
            ref_videos=["/tmp/clay.mp4"],
            quant="int8",
            controlnet=TELA_FUN_CONTROLNET_SPEC["filename"],
            control_video="/tmp/depth.mp4",
            control_strength=0.95,
            control_start=0.0,
            control_end=0.8,
        )
        self.assertIn("--ref", cmd)
        self.assertIn("/tmp/char.png", cmd)
        self.assertIn("/tmp/clay.mp4", cmd)
        self.assertIn("--controlnet", cmd)
        cn_idx = cmd.index("--controlnet")
        self.assertEqual(cmd[cn_idx + 1], f"{TELA_FUN_CONTROLNET_SPEC['filename']}:0.95:0:0.8")
        self.assertIn("--control", cmd)
        self.assertEqual(cmd[cmd.index("--control") + 1], "/tmp/depth.mp4")

    def test_tela_controlnet_rejects_int4_upfront(self) -> None:
        with self.assertRaises(ValueError):
            build_tela_render_command(
                prompt="test",
                out_path="/tmp/out.mp4",
                quant="int4",
                controlnet=TELA_FUN_CONTROLNET_SPEC["filename"],
                control_video="/tmp/depth.mp4",
            )


class TestWebConsoleClayVideoRouting(unittest.TestCase):
    def test_resolve_video_mentions(self) -> None:
        vids = [{"id": "v1", "file": "clay_a.mp4"}, {"id": "v2", "file": "clay_b.mp4"}]
        rewritten, chosen = resolve_video_mentions("Follow @影片2 camera then @Video1 pose", vids)
        self.assertEqual(rewritten, "Follow <Video 1> camera then <Video 2> pose")
        self.assertEqual([v["id"] for v in chosen], ["v2", "v1"])

    def test_backend_routes_ref_video_and_fun_controlnet_and_patches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loras_dir = root / "models" / "loras"
            patches_dir = root / "models" / "model_patches"
            loras_dir.mkdir(parents=True)
            patches_dir.mkdir(parents=True)
            (patches_dir / H3_FUN_CONTROLNET_DEFAULT_PATCH).write_bytes(b"fake")

            backend = StudioBackend(
                comfy_url="http://127.0.0.1:1",
                data_dir=root / "data",
                loras_dir=loras_dir,
                enable_ws=False,
            )
            try:
                self.assertEqual(backend.scan_model_patches(), [H3_FUN_CONTROLNET_DEFAULT_PATCH])

                img = backend.add_asset("hero.png", b"\x89PNG\r\n\x1a\n")
                vid = backend.add_asset("clay_walk.mp4", b"ftypmp42")
                self.assertEqual(img["media_type"], "image")
                self.assertEqual(vid["media_type"], "video")

                # Mode 1: Native Ref2VA clay video reference (no ControlNet)
                ref_compiled = backend.compile_spec(
                    {
                        "adapter": "minimax_h3",
                        "task": "ref2va",
                        "prompt": "Replace grey clay in @影片1 with @圖片1.",
                        "h3": {"acceleration_profile": "prism_lite", "ref_video_use_audio": False},
                    },
                    tray_ids=[img["id"], vid["id"]],
                )
                enc_inputs = ref_compiled["api_prompt"][N_ENC]["inputs"]
                self.assertIn("<Picture 1>", enc_inputs["prompt"])
                self.assertIn("<Video 1>", enc_inputs["prompt"])
                self.assertEqual(enc_inputs["ref_videos.ref_video_0"], ["rc0", 0])
                self.assertNotIn("ref_video_audios.ref_video_audio_0", enc_inputs)

                # Mode 2: H3 Fun ControlNet Union auto-picks selected video and avoids double-feeding ref_video
                cn_compiled = backend.compile_spec(
                    {
                        "adapter": "minimax_h3",
                        "task": "ref2va",
                        "prompt": "Photorealistic shot of @圖片1 following structure control.",
                        "h3": {"acceleration_profile": "prism_lite"},
                        "modules": {
                            "h3_fun_controlnet": {
                                "enabled": True,
                                "preprocess": "canny",
                                "strength": 1.0,
                                "end_percent": 0.8,
                            }
                        },
                    },
                    tray_ids=[img["id"], vid["id"]],
                )
                cn_api = cn_compiled["api_prompt"]
                self.assertEqual(cn_api["h3_ctrl_vid"]["inputs"]["file"], vid["file"])
                self.assertEqual(cn_api["h3_ctrl_canny"]["class_type"], "Canny")
                self.assertNotIn("ref_videos.ref_video_0", cn_api[N_ENC]["inputs"])
            finally:
                backend.close()

    def test_studio_notebook_includes_clay_and_controlnet_params(self) -> None:
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "Krea2_H3_Studio.ipynb"
        raw = nb_path.read_text(encoding="utf-8")
        self.assertIn("INSTALL_H3_CONTROLNET", raw)
        self.assertIn("CLAY_VIDEO_PATH", raw)
        self.assertIn("CLAY_CONTROL_MODE", raw)
        self.assertIn("controlnet_canny", raw)
        self.assertIn("model_patches_dir", raw)


if __name__ == "__main__":
    unittest.main()
