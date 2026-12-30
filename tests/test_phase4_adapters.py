"""Offline unit tests for Phase 4: PH3ImageAdapter, MiniMaxH3Adapter (3 profiles), MotionContext, and Studio Notebook."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from comfy_modular import N_ENC, N_SAMP, N_SAVE, create_default_compiler
from comfy_modular.adapters.minimax_h3 import check_h3_profile_files


class TestPH3ImageAdapter(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = create_default_compiler()

    def test_ph3_edit_with_multiple_refs_and_ui_export(self) -> None:
        spec = {
            "adapter": "ph3_image",
            "task": "edit",
            "prompt": "Place <Picture 1> woman in <Picture 2> sunlit library wearing <Picture 3> coat.",
            "size": {"aspect": "3:4", "long_side": 1344},
            "sampler": {"seed": 77},
            "inputs": {
                "images": [
                    {"comfy_name": "face.png"},
                    {"comfy_name": "library.jpg"},
                    {"comfy_name": "coat.png"},
                ]
            },
            "output": {"filename_prefix": "PH3/test", "export_ui_json": True},
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertEqual(api["ph3_lora"]["class_type"], "LoraLoaderBypassModelOnly")
        self.assertEqual(api["ph3_shift"]["inputs"]["shift_video"], 1.0)
        self.assertEqual(api[N_ENC]["class_type"], "PH3ImageConditioning")
        self.assertEqual(api[N_ENC]["inputs"]["images.image_1"], ["ir1", 0])
        self.assertEqual(api[N_ENC]["inputs"]["images.image_3"], ["ir3", 0])
        self.assertEqual(api[N_SAMP]["class_type"], "SamplerCustomAdvanced")
        self.assertEqual(api[N_SAVE]["class_type"], "SaveImage")
        self.assertEqual(len(res.meta["expected_images"]), 3)

        # Verify UI JSON export integrity
        ui = res.ui_workflow
        assert ui is not None
        self.assertEqual(ui["version"], 0.4)
        nodes_by_id = {n["id"]: n for n in ui["nodes"]}
        for link in ui["links"]:
            link_id, src_id, src_slot, dst_id, dst_slot, _ = link
            self.assertIn(link_id, nodes_by_id[src_id]["outputs"][src_slot]["links"])
            self.assertEqual(nodes_by_id[dst_id]["inputs"][dst_slot]["link"], link_id)

    def test_ph3_rejects_more_than_8_refs(self) -> None:
        spec = {
            "adapter": "ph3_image",
            "task": "edit",
            "prompt": "combine all",
            "inputs": {"images": [{"comfy_name": f"img{i}.png"} for i in range(9)]},
        }
        with self.assertRaises(ValueError):
            self.compiler.compile(spec)


class TestMiniMaxH3Adapter(unittest.TestCase):
    def setUp(self) -> None:
        self.compiler = create_default_compiler()

    def test_prism_lite_profile_has_zero_extra_loras_and_6_step_ksampler(self) -> None:
        spec = {
            "adapter": "minimax_h3",
            "task": "ref2va",
            "prompt": "subject_definitions:\n<Subject 1> speaks Chinese warmly.",
            "duration_seconds": 10,
            "h3": {"acceleration_profile": "prism_lite"},
            "sampler": {"seed": 42},
            "inputs": {"images": [{"comfy_name": "portrait.png", "role": "ref"}]},
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertFalse(any(n["class_type"].startswith("LoraLoader") for n in api.values()))
        self.assertIn("h3_block_sparse", api)
        self.assertEqual(api[N_ENC]["class_type"], "MiniMaxH3ReferenceToVideo")
        self.assertEqual(api[N_ENC]["inputs"]["ref_images.ref_image_0"], ["ri0", 0])
        self.assertEqual(api[N_SAMP]["class_type"], "KSampler")
        self.assertEqual(api[N_SAMP]["inputs"]["steps"], 6)
        self.assertEqual(api[N_SAMP]["inputs"]["sampler_name"], "res_multistep")
        self.assertEqual(api[N_SAVE]["class_type"], "SaveVideo")
        self.assertEqual(res.meta["applied_blocks"], [])

    def test_toybox_selflift_intensity_off_vs_high_and_overrides(self) -> None:
        base_spec = {
            "adapter": "minimax_h3",
            "task": "ref2va",
            "prompt": "cinematic action scene",
            "duration_seconds": 12,
            "h3": {"acceleration_profile": "toybox_selflift", "intensity": "off"},
            "sampler": {"seed": 11, "fast_mode": True},
            "inputs": {"images": [{"comfy_name": "hero.png", "role": "ref"}]},
        }
        res_off = self.compiler.compile(base_spec)
        api_off = res_off.api_prompt

        # intensity='off' -> 3 drama/accel LoRAs only (action LoRAs omitted completely)
        lora_nodes_off = [n for n in api_off.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertEqual(len(lora_nodes_off), 3)
        self.assertEqual(api_off[N_SAMP]["class_type"], "SelfLiftH3Sampler")
        self.assertEqual(api_off["h3_sched"]["inputs"]["steps"], 8)
        self.assertEqual(api_off[N_SAMP]["inputs"]["transition_step"], 4)
        self.assertIn("h3_bridge_apply", api_off)

        # intensity='high' + normal mode (12/6) + disable Mystic + override Combat strength
        spec_high = {
            **base_spec,
            "h3": {"acceleration_profile": "toybox_selflift", "intensity": "high"},
            "sampler": {"seed": 11, "fast_mode": False},
            "modules": {
                "disabled_loras": ["MysticXXX_MMH3-V2.safetensors"],
                "lora_overrides": {"H3_Combat_V2.safetensors": 0.5},
            },
        }
        res_high = self.compiler.compile(spec_high)
        api_high = res_high.api_prompt
        loras_by_name = {
            n["inputs"]["lora_name"]: n["inputs"]["strength_model"]
            for n in api_high.values()
            if n["class_type"] == "LoraLoaderModelOnly"
        }
        self.assertNotIn("MysticXXX_MMH3-V2.safetensors", loras_by_name)
        self.assertEqual(len(loras_by_name), 5)  # 6 preset - 1 disabled
        # Overridden base 0.5 * high multiplier 1.3 = 0.65
        self.assertAlmostEqual(loras_by_name["H3_Combat_V2.safetensors"], 0.65)
        self.assertEqual(api_high["h3_sched"]["inputs"]["steps"], 12)
        self.assertEqual(api_high[N_SAMP]["inputs"]["transition_step"], 6)

    def test_custom_profile_accepts_future_accel_lora_only(self) -> None:
        spec = {
            "adapter": "minimax_h3",
            "task": "t2va",
            "prompt": "ocean waves at sunset",
            "duration_seconds": 6,
            "h3": {"acceleration_profile": "custom", "use_sigma_shift": True, "shift_video": 9.0},
            "sampler": {"seed": 3, "steps": 4, "sampler_name": "euler"},
            "modules": {
                "loras": [{"name": "future_h3_4step_turbo.safetensors", "strength": 1.0, "group": "accel"}]
            },
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt
        lora_names = [n["inputs"]["lora_name"] for n in api.values() if n["class_type"] == "LoraLoaderModelOnly"]
        self.assertEqual(lora_names, ["future_h3_4step_turbo.safetensors"])
        self.assertEqual(api["h3_sigma_shift"]["inputs"]["shift_video"], 9.0)
        self.assertEqual(api[N_SAMP]["inputs"]["steps"], 4)

    def test_fl2va_keyframes_and_motion_context_extension_with_ui_export(self) -> None:
        spec = {
            "adapter": "minimax_h3",
            "task": "fl2va",
            "prompt": "smooth transition from dawn to dusk",
            "duration_seconds": 8,
            "h3": {"acceleration_profile": "toybox_selflift", "intensity": "low"},
            "sampler": {"seed": 55, "fast_mode": True},
            "inputs": {
                "images": [
                    {"comfy_name": "first.png", "role": "first_frame"},
                    {"comfy_name": "last.png", "role": "last_frame"},
                ],
                "videos": [{"comfy_name": "prev_tail.mp4", "role": "extend_tail"}],
            },
            "modules": {
                "motion_context": {"enabled": True, "context_length": "22", "audio_context_length": 24}
            },
            "output": {"filename_prefix": "H3/extend", "export_ui_json": True},
        }
        res = self.compiler.compile(spec)
        api = res.api_prompt

        self.assertEqual(api[N_ENC]["class_type"], "MiniMaxH3ImageToVideo")
        self.assertEqual(api[N_ENC]["inputs"]["first_frame"], ["ks0", 0])
        self.assertEqual(api[N_ENC]["inputs"]["last_frame"], ["ks1", 0])

        # MotionContext pre-sampler & post-decode paired wiring
        self.assertEqual(api["mc"]["class_type"], "MiniMaxH3MotionContext")
        self.assertEqual(api["mc"]["inputs"]["conditioning"], ["h3_bridge_apply", 0])
        self.assertEqual(api[N_SAMP]["inputs"]["positive"], ["mc", 0])
        self.assertEqual(api["mt"]["class_type"], "MiniMaxH3MotionContextTrim")
        self.assertEqual(api["mt"]["inputs"]["trim_frames"], ["mc", 1])
        self.assertEqual(api["cv"]["inputs"]["images"], ["mt", 0])
        self.assertEqual(api["cv"]["inputs"]["audio"], ["mt", 1])

        # UI JSON export validates cleanly
        ui = res.ui_workflow
        assert ui is not None
        nodes_by_id = {n["id"]: n for n in ui["nodes"]}
        for link in ui["links"]:
            link_id, src_id, src_slot, dst_id, dst_slot, _ = link
            self.assertIn(link_id, nodes_by_id[src_id]["outputs"][src_slot]["links"])
            self.assertEqual(nodes_by_id[dst_id]["inputs"][dst_slot]["link"], link_id)

    def test_check_h3_profile_files_and_studio_notebook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_lite = check_h3_profile_files(tmp, "prism_lite")
            missing_full = check_h3_profile_files(tmp, "toybox_selflift")
            self.assertEqual(len(missing_lite), 4)
            self.assertGreater(len(missing_full), len(missing_lite))

        studio_nb = Path(__file__).resolve().parent.parent / "notebooks" / "Krea2_H3_Studio.ipynb"
        self.assertTrue(studio_nb.is_file())
        nb = json.loads(studio_nb.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        all_src = ""
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
                compile(src, f"studio_cell_{idx}", "exec")
                all_src += src + "\n"
        for marker in ("safe_required_gb", "shutil.rmtree(HF_TMP", "free_after=free_between", "RESOLVED_H3_PROFILE", "AUTO_DISCONNECT_WHEN_DONE", "comfy_vram_flags"):
            self.assertIn(marker, all_src)


if __name__ == "__main__":
    unittest.main()
