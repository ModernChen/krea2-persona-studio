"""Offline unit & mock-server integration tests for Phase 2 (ComfyClient, WS monitor, CLI, Notebook builder)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from comfy_modular import ComfyClient, ComfyMonitor, StatsTracker, create_default_compiler
from comfy_modular.cli import main as cli_main
from comfy_modular.context import N_SAMP, N_SAVE


class _MockComfyState:
    def __init__(self) -> None:
        self.prompts: Dict[str, Dict[str, Any]] = {}
        self.uploads: List[str] = []
        self.free_calls: List[Dict[str, Any]] = []
        self.poll_counts: Dict[str, int] = {}
        self.fake_png = b"\x89PNG\r\n\x1a\nFAKEPNGDATA"


def _make_handler(state: _MockComfyState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/system_stats":
                self._send_json({"devices": [{"name": "NVIDIA L4", "vram_total": 24 * 1024**3}]})
                return
            if parsed.path.startswith("/history/"):
                pid = parsed.path.split("/history/", 1)[1]
                state.poll_counts[pid] = state.poll_counts.get(pid, 0) + 1
                if pid in state.prompts and state.poll_counts[pid] >= 2:
                    self._send_json(
                        {
                            pid: {
                                "prompt": [0, pid, state.prompts[pid]],
                                "status": {"status_str": "success", "completed": True},
                                "outputs": {
                                    N_SAVE: {
                                        "images": [
                                            {
                                                "filename": "krea2_out_0001.png",
                                                "subfolder": "",
                                                "type": "output",
                                            }
                                        ]
                                    }
                                },
                            }
                        }
                    )
                else:
                    self._send_json({})
                return
            if parsed.path == "/view":
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(state.fake_png)))
                self.end_headers()
                self.wfile.write(state.fake_png)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            if self.path == "/prompt":
                payload = json.loads(body.decode("utf-8"))
                pid = f"mock-pid-{len(state.prompts) + 1}"
                state.prompts[pid] = payload["prompt"]
                self._send_json({"prompt_id": pid})
                return
            if self.path == "/free":
                state.free_calls.append(json.loads(body.decode("utf-8")))
                self._send_json({"ok": True})
                return
            if self.path == "/upload/image":
                text = body.decode("latin1")
                marker = 'filename="'
                idx = text.find(marker)
                fname = "uploaded.png"
                if idx != -1:
                    end = text.find('"', idx + len(marker))
                    fname = text[idx + len(marker) : end]
                state.uploads.append(fname)
                self._send_json({"name": fname, "subfolder": "", "type": "input"})
                return
            self.send_response(404)
            self.end_headers()

    return Handler


class TestComfyClientMockServer(unittest.TestCase):
    def setUp(self) -> None:
        self.state = _MockComfyState()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self.state))
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_client_health_upload_run_download_and_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            init_img = tmp_dir / "portrait.png"
            init_img.write_bytes(self.state.fake_png)

            client = ComfyClient(self.url, stats_path=tmp_dir / "stats.json", enable_ws=False)
            ok, msg = client.health_check()
            self.assertTrue(ok)
            self.assertIn("NVIDIA L4", msg)

            uploaded = client.upload_image(init_img)
            self.assertEqual(uploaded, "portrait.png")

            spec = {
                "adapter": "krea2_turbo",
                "task": "i2i",
                "prompt": "k2char, golden hour portrait",
                "inputs": {"images": [{"comfy_name": uploaded, "role": "init"}]},
                "sampler": {"seed": 123, "steps": 8},
                "output": {"filename_prefix": "Krea2_Mock"},
            }
            compiled = create_default_compiler().compile(spec)
            progress_events: List[Dict[str, Any]] = []

            res = client.run_compiled(
                compiled,
                out_dir=tmp_dir / "downloads",
                poll_interval=0.05,
                on_progress=progress_events.append,
                free_after=True,
            )

            self.assertEqual(res.wiring_warnings, [])
            self.assertEqual(len(res.downloaded_paths), 1)
            self.assertEqual(res.downloaded_paths[0].read_bytes(), self.state.fake_png)
            self.assertGreaterEqual(len(progress_events), 1)
            self.assertEqual(len(self.state.free_calls), 1)
            self.assertTrue(self.state.free_calls[0]["unload_models"])

    def test_cli_status_run_and_free(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            spec_path = tmp_dir / "spec.json"
            spec_path.write_text(
                json.dumps(
                    {
                        "adapter": "krea2_turbo",
                        "prompt": "k2char, studio headshot",
                        "sampler": {"seed": 9},
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(cli_main(["status", "--url", self.url]), 0)
            self.assertEqual(
                cli_main(
                    [
                        "run",
                        str(spec_path),
                        "--url",
                        self.url,
                        "--out-dir",
                        str(tmp_dir / "out"),
                        "--poll-interval",
                        "0.05",
                        "--no-ws",
                        "--free-after",
                    ]
                ),
                0,
            )
            self.assertTrue((tmp_dir / "out" / "krea2_out_0001.png").is_file())
            self.assertEqual(cli_main(["free", "--url", self.url]), 0)


class TestMonitorAndStats(unittest.TestCase):
    def test_monitor_events_and_stats_learning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stats_path = Path(tmp) / "stats.json"
            tracker = StatsTracker(stats_path)
            monitor = ComfyMonitor("http://127.0.0.1:8188")

            pid = "p1"
            meta = {"adapter": "krea2_turbo", "width": 1024, "height": 1024, "steps": 4}

            monitor.handle({"type": "execution_start", "data": {"prompt_id": pid}}, now=100.0)
            monitor.handle({"type": "executing", "data": {"prompt_id": pid, "node": "unet"}}, now=100.0)
            monitor.handle({"type": "executing", "data": {"prompt_id": pid, "node": N_SAMP}}, now=103.0)
            monitor.handle({"type": "progress", "data": {"prompt_id": pid, "node": N_SAMP, "value": 1, "max": 4}}, now=105.0)
            monitor.handle({"type": "progress", "data": {"prompt_id": pid, "node": N_SAMP, "value": 2, "max": 4}}, now=107.0)

            eta = tracker.estimate_eta(meta, monitor.snapshot(pid), now=107.0)
            self.assertEqual(eta["stage"], "sampling")
            self.assertEqual(eta["step"], 2)
            self.assertGreater(eta["eta_sec"], 0.0)

            monitor.handle({"type": "executing", "data": {"prompt_id": pid, "node": "decode"}}, now=111.0)
            monitor.handle({"type": "execution_success", "data": {"prompt_id": pid}}, now=113.0)

            tracker.learn(meta, monitor.snapshot(pid))
            self.assertTrue(stats_path.is_file())
            saved = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["krea2_turbo"]["runs"], 1)

    def test_verify_wiring_detects_missing_dynamic_slot_and_wrong_image(self) -> None:
        fake_entry = {
            "prompt": [
                0,
                "p2",
                {
                    "ienc": {"class_type": "PH3ImageConditioning", "inputs": {}},
                    "init_img": {"class_type": "LoadImage", "inputs": {"image": "wrong.png"}},
                },
            ]
        }
        warnings = ComfyClient.verify_wiring(
            fake_entry,
            [
                {"node_id": "init_img", "comfy_name": "expected.png"},
                {"enc_slot": "images.image_1", "comfy_name": "ref1.png"},
            ],
        )
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("expected.png" in w for w in warnings))
        self.assertTrue(any("images.image_1" in w for w in warnings))


class TestNotebookBuilder(unittest.TestCase):
    def test_generated_notebook_valid_and_compilable(self) -> None:
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "Krea2_Modular_ComfyUI.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreaterEqual(len(nb["cells"]), 6)

        all_source = ""
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
                compile(src, f"notebook_cell_{idx}", "exec")
                all_source += src + "\n"

        # Verify all 5 recommended Krea 2 community packs and Colab proxy fix are present
        for token in (
            "INSTALL_KREA2_NAG",
            "INSTALL_KREA2_CONTROLNET",
            "INSTALL_KREA2_STYLE",
            "INSTALL_KREA2_EDIT",
            "INSTALL_REBALANCE_REGIONAL",
            "colab_userdata_slash_fix",
            "--output-directory",
        ):
            self.assertIn(token, all_source)


if __name__ == "__main__":
    unittest.main()
