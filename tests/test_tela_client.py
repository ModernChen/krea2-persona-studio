"""Unit tests for TelaClient, CLI command builder, Plato Keys, Studio notebook, and colab tela-video."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from comfy_modular.tela_client import (
    PLATO_KEY_PRESETS,
    TelaClient,
    build_tela_render_command,
    parse_tela_doctor_json,
    resolve_tela_size_from_mp,
)
from pipeline import colab_cli_client as cli_mod
from pipeline import drive_storage as ds


class TestTelaClientAndBuilder(unittest.TestCase):
    def test_resolve_tela_size_from_mp_multiples_of_32(self) -> None:
        s480 = resolve_tela_size_from_mp(0.4, "16:9")
        w, h = [int(x) for x in s480.split("x")]
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)
        self.assertGreater(w, h)

        self.assertEqual(resolve_tela_size_from_mp(0.9, "850x490"), "832x480")

    def test_parse_tela_doctor_json(self) -> None:
        parsed = parse_tela_doctor_json('banner\n{"gpu":"NVIDIA L4","sm":"sm_89","ok":true}\n')
        self.assertEqual(parsed["sm"], "sm_89")
        self.assertTrue(parsed["ok"])
        self.assertEqual(parse_tela_doctor_json("not json"), {})

    def test_build_tela_render_command_int4_with_plato_key(self) -> None:
        pk = PLATO_KEY_PRESETS["4b"]
        cmd = build_tela_render_command(
            prompt="subject_definitions: test",
            out_path="/tmp/out.mp4",
            tela_bin="/root/.local/bin/tela",
            ref_images=["/content/portrait.png"],
            seconds=8.0,
            size="832x480",
            quant="int4",
            steps=6,
            seed=42,
            plato_key=pk["key_filename"],
            text_encoder=pk["encoder_filename"],
            upscaler="relayvsr",
            models_dir="/content/ComfyUI/models",
        )
        self.assertEqual(cmd[:2], ["/root/.local/bin/tela", "render"])
        self.assertIn("minimax-h3-ref2va-int4.safetensors", cmd)
        self.assertIn("dit=w4a8", cmd)
        self.assertIn("pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch", cmd)
        self.assertIn("--plato-key", cmd)
        self.assertIn("qwen3vl_4b_to_h3_32b_ridge.safetensors", cmd)
        self.assertIn("--text-encoder", cmd)
        self.assertIn("qwen3vl_4b_bf16.safetensors", cmd)
        self.assertIn("--upscaler", cmd)
        self.assertIn("relayvsr", cmd)
        self.assertIn("--ref", cmd)
        self.assertIn("/content/portrait.png", cmd)

    def test_tela_client_http_video_lifecycle_and_free_vram(self) -> None:
        state = {"polls": 0, "freed": False, "deleted": False, "last_payload": None}

        class MockTelaHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _send_json(self, code: int, obj: dict) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):  # noqa: N802
                if self.path == "/health":
                    return self._send_json(200, {"status": "ok", "version": "0.6.3"})
                if self.path == "/v1/videos/vid_123":
                    state["polls"] += 1
                    if state["polls"] == 1:
                        return self._send_json(200, {"id": "vid_123", "status": "in_progress", "progress": 50.0})
                    return self._send_json(200, {"id": "vid_123", "status": "completed", "progress": 100.0})
                if self.path == "/v1/videos/vid_123/content":
                    body = b"FAKE_MP4_BYTES"
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length else b"{}"
                if self.path == "/free":
                    state["freed"] = True
                    return self._send_json(200, {"ok": True})
                if self.path == "/v1/videos":
                    state["last_payload"] = json.loads(raw.decode("utf-8"))
                    return self._send_json(202, {"id": "vid_123", "status": "queued"})
                self.send_response(404)
                self.end_headers()

            def do_DELETE(self):  # noqa: N802
                if self.path == "/v1/videos/vid_123":
                    state["deleted"] = True
                    return self._send_json(200, {"deleted": True})
                self.send_response(404)
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), MockTelaHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                ref_png = Path(td) / "ref.png"
                ref_png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
                out_mp4 = Path(td) / "result.mp4"

                client = TelaClient(f"http://127.0.0.1:{port}")
                self.assertTrue(client.is_ready())

                progress_events = []
                saved = client.render_video_ref2va(
                    prompt="A woman smiling at a cafe",
                    out_path=out_mp4,
                    ref_images=[ref_png],
                    seconds=6.0,
                    size="832x480",
                    plato_key="qwen3vl_4b_to_h3_32b_ridge.safetensors",
                    text_encoder="qwen3vl_4b_bf16.safetensors",
                    poll_interval=0.05,
                    free_after=True,
                    on_progress=progress_events.append,
                )
                self.assertEqual(saved.read_bytes(), b"FAKE_MP4_BYTES")
                self.assertTrue(state["deleted"])
                self.assertTrue(state["freed"])
                self.assertGreaterEqual(len(progress_events), 2)
                self.assertEqual(state["last_payload"]["plato_key"], "qwen3vl_4b_to_h3_32b_ridge.safetensors")
                self.assertTrue(state["last_payload"]["refs"][0]["url"].startswith("data:image/png;base64,"))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_studio_notebook_has_tela_auto_backend_and_plato_keys(self) -> None:
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "Krea2_H3_Studio.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        full_code = "\n".join(
            "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"]
            if c.get("cell_type") == "code"
        )
        for token in ("H3_BACKEND = 'auto'", "TELA_PLATO_KEY", "resolve_h3_backend", "run_tela_render_cli"):
            self.assertIn(token, full_code)

    def test_colab_cli_tela_video_rejects_a100_before_allocation(self) -> None:
        self.assertEqual(cli_mod.validate_tela_gpu("L4"), "L4")
        self.assertEqual(cli_mod.validate_tela_gpu("G4"), "G4")
        for bad_gpu in ("A100", "H100", "T4", "CPU"):
            with self.assertRaises(ValueError):
                cli_mod.validate_tela_gpu(bad_gpu)

        with patch.object(cli_mod, "ensure_session") as mock_ensure:
            with self.assertRaises(ValueError):
                cli_mod.cmd_tela_video(prompt="test", gpu="A100")
            mock_ensure.assert_not_called()

    def test_colab_cli_tela_video_end_to_end_with_auto_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ref_img = Path(td) / "portrait.png"
            ref_img.write_bytes(b"fake-png")
            out_dir = Path(td) / "local_out"

            def fake_dl(session, remote_path, local_path):
                Path(local_path).write_bytes(b"FAKE_VIDEO")
                return {"local_path": local_path, "size": 10}

            result_stdout = (
                cli_mod._RESULT_PREFIX
                + json.dumps(
                    {
                        "status": "done",
                        "job_id": "tela_test",
                        "remote_path": "/content/tela_out/tela_test/tela_h3.mp4",
                        "filename": "tela_h3.mp4",
                        "size_bytes": 10,
                        "elapsed_sec": 19.4,
                    }
                )
                + "\n"
            )

            with patch.object(cli_mod, "get_drive_storage", return_value=ds.NoopDriveBackend()), patch.object(
                cli_mod, "ensure_session", return_value={"session": "krea2", "created": True, "gpu": "L4"}
            ), patch.object(
                cli_mod,
                "bootstrap_tela_env",
                return_value={
                    "ready": True,
                    "tela_bin": "/root/.local/bin/tela",
                    "models_dir": "/content/tela_models",
                    "gpu_name": "NVIDIA L4",
                    "vram_gb": 22.5,
                    "quant": "int4",
                    "plato_key": "4b",
                },
            ), patch.object(cli_mod, "upload_file_to_colab") as mock_up, patch.object(
                cli_mod, "colab_exec_python", return_value=result_stdout
            ), patch.object(cli_mod, "download_file_from_colab", side_effect=fake_dl), patch.object(
                cli_mod, "cmd_stop"
            ) as mock_stop:
                res = cli_mod.cmd_tela_video(
                    prompt="A woman speaking in a cafe",
                    ref_image=str(ref_img),
                    gpu="L4",
                    plato_key="4b",
                    save_local_dir=str(out_dir),
                    auto_stop=True,
                )

            self.assertEqual(res["engine"], "tela")
            self.assertEqual(res["quant"], "int4")
            self.assertEqual(res["plato_key"], "4b")
            self.assertTrue((out_dir / "tela_h3.mp4").is_file())
            mock_up.assert_called_once()
            mock_stop.assert_called_once_with(session="krea2")


if __name__ == "__main__":
    unittest.main()
