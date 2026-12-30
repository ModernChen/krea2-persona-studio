"""Offline unit tests for ComfyUI Canvas UI JSON (v0.4) exporter and CLI."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from comfy_modular import create_default_compiler
from comfy_modular.cli import main as cli_main


class TestUIExporter(unittest.TestCase):
    def test_ui_export_structure_links_and_layout(self) -> None:
        compiler = create_default_compiler()
        spec = {
            "adapter": "krea2_turbo",
            "task": "t2i",
            "prompt": "k2char, portrait",
            "size": {"aspect": "3:4", "long_side": 1344},
            "sampler": {"seed": 42, "steps": 8, "cfg": 1.0},
            "modules": {
                "loras": [
                    {"name": "char_BEST.safetensors", "strength": 0.95, "group": "character", "enabled": True},
                    {"name": "style.safetensors", "strength": 0.35, "group": "style", "enabled": True},
                ]
            },
            "output": {"filename_prefix": "Krea2_Test", "export_ui_json": True},
        }

        res = compiler.compile(spec)
        ui = res.ui_workflow
        self.assertIsNotNone(ui)
        assert ui is not None

        self.assertEqual(ui["version"], 0.4)
        self.assertEqual(ui["last_node_id"], len(ui["nodes"]))
        self.assertEqual(ui["last_link_id"], len(ui["links"]))
        self.assertGreaterEqual(len(ui["groups"]), 3)

        nodes_by_id = {n["id"]: n for n in ui["nodes"]}

        # Every link must match source output links and destination input slot
        for link in ui["links"]:
            link_id, src_id, src_slot, dst_id, dst_slot, _ = link
            src_node = nodes_by_id[src_id]
            dst_node = nodes_by_id[dst_id]

            self.assertIn(link_id, src_node["outputs"][src_slot]["links"])
            self.assertEqual(dst_node["inputs"][dst_slot]["link"], link_id)
            # Left-to-right topological column layout invariant
            self.assertLess(src_node["pos"][0], dst_node["pos"][0])

        # Verify KSampler widget order matches ComfyUI frontend (7 widgets incl. control_after_generate)
        ksampler = next(n for n in ui["nodes"] if n["type"] == "KSampler")
        self.assertEqual(
            ksampler["widgets_values"],
            [42, "randomize", 8, 1.0, "euler", "simple", 1.0],
        )

        # Verify contract map recorded in extra
        contract_map = ui["extra"]["comfy_modular"]["contract_map"]
        self.assertEqual(set(contract_map.keys()), {"ienc", "isamp", "isave"})

    def test_cli_compile_and_validate_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            spec_path = tmp_dir / "spec.json"
            api_path = tmp_dir / "out_api.json"
            ui_path = tmp_dir / "out_ui.json"

            spec_path.write_text(
                json.dumps(
                    {
                        "adapter": "krea2_turbo",
                        "prompt": "k2char, outdoor cafe portrait",
                        "sampler": {"seed": 77},
                        "modules": {
                            "loras": [{"name": "char.safetensors", "strength": 0.9}]
                        },
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                cli_main(["compile", str(spec_path), "--out-api", str(api_path), "--out-ui", str(ui_path)]),
                0,
            )
            self.assertTrue(api_path.is_file())
            self.assertTrue(ui_path.is_file())

            # Validate compiled API file via CLI
            self.assertEqual(cli_main(["validate", str(api_path)]), 0)


if __name__ == "__main__":
    unittest.main()
