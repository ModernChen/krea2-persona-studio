"""Offline & mock-server integration tests for Phase 5: Web Console & DriveAgentWorker comfy_run."""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import time
import unittest
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

from comfy_modular.context import N_SAVE
from comfy_modular.web_server import StudioBackend, make_http_server, resolve_image_mentions
from pipeline.agent_worker import DriveAgentWorker


class _MockComfyState:
    def __init__(self) -> None:
        self.prompts: Dict[str, Dict[str, Any]] = {}
        self.free_calls: List[Dict[str, Any]] = []
        self.fake_png = b"\x89PNG\r\n\x1a\nPHASE5PNG"


def _make_mock_comfy_handler(state: _MockComfyState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/system_stats":
                self._json({"devices": [{"name": "NVIDIA L4", "vram_total": 24 * 1024**3}]})
                return
            if parsed.path.startswith("/history/"):
                pid = parsed.path.split("/history/", 1)[1]
                if pid in state.prompts:
                    self._json(
                        {
                            pid: {
                                "prompt": [0, pid, state.prompts[pid]],
                                "status": {"status_str": "success", "completed": True},
                                "outputs": {
                                    N_SAVE: {
                                        "images": [
                                            {"filename": "phase5_out.png", "subfolder": "", "type": "output"}
                                        ]
                                    }
                                },
                            }
                        }
                    )
                else:
                    self._json({})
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
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/prompt":
                pid = f"p5-{len(state.prompts) + 1}"
                state.prompts[pid] = json.loads(body.decode("utf-8"))["prompt"]
                self._json({"prompt_id": pid})
                return
            if self.path == "/free":
                state.free_calls.append(json.loads(body.decode("utf-8")))
                self._json({"ok": True})
                return
            if self.path == "/upload/image":
                self._json({"name": "uploaded_ref.png", "subfolder": "", "type": "input"})
                return
            self.send_response(404)
            self.end_headers()

    return Handler


class TestPhase5WebConsoleAndAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.comfy_state = _MockComfyState()
        self.comfy_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_comfy_handler(self.comfy_state))
        self.comfy_url = f"http://127.0.0.1:{self.comfy_srv.server_address[1]}"
        threading.Thread(target=self.comfy_srv.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self.comfy_srv.shutdown()
        self.comfy_srv.server_close()

    def test_resolve_image_mentions(self) -> None:
        tray = [{"id": "a", "file": "a.png"}, {"id": "b", "file": "b.png"}]
        text, chosen = resolve_image_mentions("讓 @圖片2 穿上 @圖片1 的外套，再看一次 @圖片2", tray, tag_format="picture")
        self.assertEqual(text, "讓 <Picture 1> 穿上 <Picture 2> 的外套，再看一次 <Picture 1>")
        self.assertEqual([c["id"] for c in chosen], ["b", "a"])

    def test_web_console_http_endpoints_and_job_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            loras_dir = tmp_dir / "loras"
            loras_dir.mkdir()
            (loras_dir / "luna_BEST.safetensors").write_bytes(b"fake")

            backend = StudioBackend(
                comfy_url=self.comfy_url,
                data_dir=tmp_dir / "data",
                loras_dir=loras_dir,
                enable_ws=False,
            )
            httpd = make_http_server(backend, host="127.0.0.1", port=0)
            base_url = f"http://127.0.0.1:{httpd.server_address[1]}"
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            try:
                # 1. Index HTML
                html = urllib.request.urlopen(base_url + "/").read().decode("utf-8")
                self.assertIn("Modular ComfyUI Studio", html)

                # 2. Status & LoRA scan
                st = json.loads(urllib.request.urlopen(base_url + "/api/status").read())
                self.assertTrue(st["comfy_online"])
                self.assertIn("minimax_h3", st["adapters"])
                self.assertEqual(st["loras"], ["luna_BEST.safetensors"])

                # 3. Upload asset
                req = urllib.request.Request(
                    base_url + "/api/assets",
                    data=json.dumps(
                        {
                            "filename": "anchor.png",
                            "data_base64": base64.b64encode(self.comfy_state.fake_png).decode("ascii"),
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                asset = json.loads(urllib.request.urlopen(req).read())
                self.assertIn("id", asset)

                # 4. Compile preview with @圖片1
                comp_req = urllib.request.Request(
                    base_url + "/api/compile",
                    data=json.dumps(
                        {
                            "tray_ids": [asset["id"]],
                            "spec": {
                                "adapter": "ph3_image",
                                "task": "edit",
                                "prompt": "Edit @圖片1 to golden hour lighting",
                                "sampler": {"seed": 7},
                            },
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                compiled = json.loads(urllib.request.urlopen(comp_req).read())
                self.assertIn("<Picture 1>", compiled["api_prompt"]["ienc"]["inputs"]["prompt"])
                self.assertEqual(compiled["ui_workflow"]["version"], 0.4)

                # 5. Submit live job and wait for completion
                job_req = urllib.request.Request(
                    base_url + "/api/jobs",
                    data=json.dumps(
                        {
                            "free_after": True,
                            "spec": {
                                "adapter": "krea2_turbo",
                                "task": "t2i",
                                "prompt": "k2char, warm cafe portrait",
                                "sampler": {"seed": 42},
                            },
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                created = json.loads(urllib.request.urlopen(job_req).read())
                job_id = created["id"]

                done_job = None
                for _ in range(40):
                    jobs = json.loads(urllib.request.urlopen(base_url + "/api/jobs").read())["jobs"]
                    match = next(j for j in jobs if j["id"] == job_id)
                    if match["status"] in ("done", "error"):
                        done_job = match
                        break
                    time.sleep(0.05)

                self.assertIsNotNone(done_job)
                assert done_job is not None
                self.assertEqual(done_job["status"], "done", done_job.get("error"))
                self.assertEqual(len(done_job["outputs"]), 1)
                self.assertTrue(done_job["ui_workflow_url"].endswith("_ui.json"))
                self.assertGreaterEqual(len(self.comfy_state.free_calls), 1)
            finally:
                backend.close()
                httpd.shutdown()
                httpd.server_close()

    def test_drive_agent_worker_comfy_compile_and_comfy_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            queue_root = tmp_dir / "agent_queue"
            out_dir = tmp_dir / "generated"

            worker = DriveAgentWorker(
                queue_root=str(queue_root),
                output_dir=str(out_dir),
                comfy_url=self.comfy_url,
                poll_interval_sec=0.1,
            )
            worker.ensure_dirs()

            # 1) comfy_compile
            compile_job_path = queue_root / "inbox" / "job_compile_1.json"
            compile_job_path.write_text(
                json.dumps(
                    {
                        "id": "job_compile_1",
                        "action": "comfy_compile",
                        "spec": {
                            "adapter": "krea2_turbo",
                            "prompt": "k2char, editorial portrait",
                            "sampler": {"seed": 1},
                        },
                    }
                ),
                encoding="utf-8",
            )
            worker._process_job_file(str(compile_job_path))
            receipt_c = json.loads((queue_root / "outbox" / "job_compile_1.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt_c["status"], "done")
            self.assertEqual(receipt_c["ui_workflow"]["version"], 0.4)

            # 2) comfy_run
            run_job_path = queue_root / "inbox" / "job_run_1.json"
            run_job_path.write_text(
                json.dumps(
                    {
                        "id": "job_run_1",
                        "action": "comfy_run",
                        "free_after": True,
                        "enable_ws": False,
                        "poll_interval": 0.05,
                        "spec": {
                            "adapter": "krea2_turbo",
                            "task": "t2i",
                            "prompt": "k2char, golden hour street portrait",
                            "sampler": {"seed": 88},
                        },
                    }
                ),
                encoding="utf-8",
            )
            worker._process_job_file(str(run_job_path))
            receipt_r = json.loads((queue_root / "outbox" / "job_run_1.json").read_text(encoding="utf-8"))
            self.assertEqual(receipt_r["status"], "done", receipt_r.get("error"))
            self.assertEqual(receipt_r["adapter"], "krea2_turbo")
            self.assertEqual(len(receipt_r["files"]), 1)
            self.assertTrue(Path(receipt_r["files"][0]["path"]).is_file())
            self.assertTrue(Path(receipt_r["ui_workflow_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
