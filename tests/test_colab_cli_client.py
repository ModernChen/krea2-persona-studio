"""Unit tests for pipeline.colab_cli_client (mocking colab CLI and gdrive CLI)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from pipeline import colab_cli_client as mod


def _completed(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=["colab"], returncode=returncode, stdout=stdout, stderr=stderr)


class TestColabCliClientParsers(unittest.TestCase):
    def test_normalize_gpu_valid_and_invalid(self) -> None:
        self.assertEqual(mod.normalize_gpu("l4"), "L4")
        self.assertEqual(mod.normalize_gpu("A100"), "A100")
        self.assertIsNone(mod.normalize_gpu("cpu"))
        self.assertIsNone(mod.normalize_gpu("NONE"))
        self.assertIsNone(mod.normalize_gpu(None))
        with self.assertRaises(ValueError):
            mod.normalize_gpu("RTX4090")

    def test_parse_whoami_and_usage_strip_keyring_warnings(self) -> None:
        raw_who = (
            "Warning: Could not read the OAuth token from the OS keyring (No backend).\n"
            "Warning: Could not save the OAuth token to the OS keyring (No backend).\n"
            "Auth provider: oauth2\n"
            "Email:         user@example.com\n"
            "Expires in:    58m\n"
            "Scopes:\n"
            "  - https://www.googleapis.com/auth/colaboratory\n"
            "  - openid\n"
        )
        who = mod.parse_whoami(raw_who)
        self.assertTrue(who["authenticated"])
        self.assertEqual(who["email"], "user@example.com")
        self.assertEqual(who["expires_in"], "58m")
        self.assertIn("https://www.googleapis.com/auth/colaboratory", who["scopes"])

        raw_usage = (
            "Warning: Could not read the OAuth token from the OS keyring (No backend).\n"
            "Current balance: 199.37 compute units\n"
            "Usage rate: 1.96/hr\n"
            "Active assignments: 1\n"
        )
        usage = mod.parse_usage(raw_usage)
        self.assertAlmostEqual(usage["balance_cu"], 199.37)
        self.assertAlmostEqual(usage["usage_rate_per_hr"], 1.96)
        self.assertEqual(usage["active_assignments"], 1)

    def test_parse_sessions(self) -> None:
        self.assertEqual(mod.parse_sessions("[colab] No active sessions found on server.\n"), [])
        table = (
            "Session    Hardware   Endpoint\n"
            "---------------------------------\n"
            "krea2      L4         gpu-l4-abc\n"
        )
        parsed = mod.parse_sessions(table)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["name"], "krea2")


class TestColabCliClientTransfersAndLifecycle(unittest.TestCase):
    def test_ensure_session_reuses_active_session(self) -> None:
        with patch.object(mod, "is_session_active", return_value=True), patch.object(
            mod, "run_colab"
        ) as mock_run:
            info = mod.ensure_session("krea2", gpu="L4")
            self.assertFalse(info["created"])
            mock_run.assert_not_called()

    def test_ensure_session_allocates_new_gpu(self) -> None:
        with patch.object(mod, "is_session_active", return_value=False), patch.object(
            mod, "run_colab", return_value=_completed("[colab] Session READY.")
        ) as mock_run:
            info = mod.ensure_session("krea2", gpu="A100", high_mem=True)
            self.assertTrue(info["created"])
            self.assertEqual(info["gpu"], "A100")
            mock_run.assert_called_once_with(
                ["new", "-s", "krea2", "--gpu", "A100", "--high-mem"], check=True
            )

    def test_upload_file_skips_when_remote_sha_matches(self) -> None:
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"hello-lora-weights")
            local_path = tf.name
        try:
            expected_sha = hashlib.sha256(b"hello-lora-weights").hexdigest()
            probe_out = f"{mod._PROBE_PREFIX}{json.dumps({'exists': True, 'size': 18, 'sha256': expected_sha})}\n"
            with patch.object(mod, "colab_exec_python", return_value=probe_out), patch.object(
                mod, "run_colab"
            ) as mock_run:
                res = mod.upload_file_to_colab("krea2", local_path, "/content/loras/test.safetensors")
                self.assertTrue(res["skipped"])
                mock_run.assert_not_called()
        finally:
            os.remove(local_path)

    def test_upload_file_chunks_when_above_threshold(self) -> None:
        payload = b"A" * 100
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(payload)
            local_path = tf.name
        try:
            expected_sha = hashlib.sha256(payload).hexdigest()
            probe_miss = f"{mod._PROBE_PREFIX}{json.dumps({'exists': False})}\n"
            reassemble_ok = f"{mod._PROBE_PREFIX}{json.dumps({'ok': True, 'size': 100, 'sha256': expected_sha})}\n"
            exec_side_effects = [probe_miss, "", reassemble_ok]
            uploaded_parts = []

            def fake_run_colab(args, **kwargs):
                if args[0] == "upload":
                    uploaded_parts.append(args[4])
                return _completed()

            with patch.object(mod, "CHUNK_THRESHOLD_BYTES", 32), patch.object(
                mod, "CHUNK_SIZE_BYTES", 40
            ), patch.object(mod, "colab_exec_python", side_effect=exec_side_effects), patch.object(
                mod, "run_colab", side_effect=fake_run_colab
            ):
                res = mod.upload_file_to_colab("krea2", local_path, "/content/loras/big.safetensors")
                self.assertTrue(res["chunked"])
                self.assertEqual(res["parts"], 3)  # 40 + 40 + 20
                self.assertEqual(len(uploaded_parts), 3)
        finally:
            os.remove(local_path)

    def test_sync_hf_token_does_not_leak_in_exec_code(self) -> None:
        secret_token = "hf_super_secret_unit_test_token_12345"
        exec_calls = []

        def fake_exec(session, code, **kwargs):
            exec_calls.append(code)
            return ""

        with patch.object(mod, "resolve_hf_token", return_value=secret_token), patch.object(
            mod, "run_colab", return_value=_completed()
        ) as mock_run, patch.object(mod, "colab_exec_python", side_effect=fake_exec):
            ok = mod.sync_hf_token_to_colab("krea2")
            self.assertTrue(ok)
            mock_run.assert_called_once()
            upload_args = mock_run.call_args[0][0]
            self.assertEqual(upload_args[0], "upload")
            self.assertEqual(upload_args[-1], "/content/.hf_token")
            for call_arg in upload_args:
                self.assertNotIn(secret_token, str(call_arg))
            for code in exec_calls:
                self.assertNotIn(secret_token, code)

    def test_cmd_generate_auto_stop_runs_even_on_failure(self) -> None:
        with patch.object(
            mod, "ensure_session", return_value={"session": "krea2", "created": True, "gpu": "L4"}
        ), patch.object(
            mod,
            "bootstrap_colab_env",
            return_value={"ready": True, "gpu_name": "NVIDIA L4", "vram_gb": 22.5},
        ), patch.object(
            mod, "prepare_lora_on_colab", return_value=("", {})
        ), patch.object(
            mod, "colab_exec_python", side_effect=RuntimeError("Simulated CUDA OOM")
        ), patch.object(
            mod, "cmd_stop", return_value={"status": "stopped"}
        ) as mock_stop:
            with self.assertRaises(RuntimeError):
                mod.cmd_generate(prompt="portrait test", auto_stop=True)
            mock_stop.assert_called_once_with(session="krea2")

    def test_cmd_generate_success_uploads_to_drive(self) -> None:
        fake_result = {
            "status": "done",
            "job_id": "job_test_1",
            "model": "krea/Krea-2-Turbo",
            "memory_mode": "fp8_layerwise_casting+model_offload",
            "width": 896,
            "height": 1152,
            "lora_path": "",
            "lora_weight": None,
            "files": [
                {
                    "remote_path": "/content/krea2_out/job_test_1/krea2_01_seed42.png",
                    "filename": "krea2_01_seed42.png",
                    "meta_remote_path": "/content/krea2_out/job_test_1/krea2_01_seed42.json",
                    "seed": 42,
                    "elapsed_sec": 8.4,
                }
            ],
        }
        uploaded = []

        def fake_download(session, remote_path, local_path):
            with open(local_path, "wb") as f:
                f.write(b"fake-png-bytes")
            return {"local_path": local_path, "size": 14, "chunked": False}

        def fake_gdrive(args, **kwargs):
            uploaded.append(args)
            return "{}"

        with patch.object(
            mod, "ensure_session", return_value={"session": "krea2", "created": False, "gpu": "L4"}
        ), patch.object(
            mod,
            "bootstrap_colab_env",
            return_value={"ready": True, "gpu_name": "NVIDIA L4", "vram_gb": 22.5},
        ), patch.object(
            mod, "prepare_lora_on_colab", return_value=("", {})
        ), patch.object(
            mod, "colab_exec_python", return_value=f"{mod._RESULT_PREFIX}{json.dumps(fake_result)}\n"
        ), patch.object(
            mod, "download_file_from_colab", side_effect=fake_download
        ), patch.object(
            mod,
            "resolve_drive_root",
            return_value={
                "root_id": "root1",
                "generated_id": "gen1",
                "outputs_id": "out1",
                "input_photos_id": "inp1",
                "generated_folder_url": "https://drive.google.com/drive/folders/gen1",
            },
        ), patch.object(
            mod, "_run_gdrive", side_effect=fake_gdrive
        ), patch.object(
            mod, "cmd_stop"
        ) as mock_stop:
            res = mod.cmd_generate(prompt="editorial portrait", num_images=1, auto_stop=False)
            self.assertEqual(res["status"], "done")
            self.assertEqual(res["drive_uploaded"], ["krea2_01_seed42.png"])
            self.assertEqual(res["generated_folder_url"], "https://drive.google.com/drive/folders/gen1")
            self.assertEqual(len(uploaded), 2)  # PNG + JSON metadata
            mock_stop.assert_not_called()

    def test_list_drive_loras_discovers_best_lora_and_trigger(self) -> None:
        def fake_gdrive(args, **kwargs):
            if args[:3] == ["readonly", "ls", "outputs_id"]:
                return json.dumps(
                    [{"id": "proj1", "name": "anna_v1", "mimeType": "application/vnd.google-apps.folder"}]
                )
            if args[:3] == ["readonly", "ls", "best_id"]:
                return json.dumps(
                    [{"id": "lora1", "name": "anna_v1_BEST.safetensors", "size": "204800000"}]
                )
            if args[:2] == ["readonly", "download"] and args[2] == "cfg1":
                out_path = args[4]
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump({"trigger_word": "annk2", "gender_or_subject": "woman"}, f)
                return ""
            return "[]"

        def fake_find_child(parent_id, name, folders_only=False):
            if parent_id == "proj1" and name == "config.json":
                return {"id": "cfg1", "name": "config.json"}
            if parent_id == "proj1" and name == "BEST_LORA":
                return {"id": "best_id", "name": "BEST_LORA"}
            return None

        with patch.object(
            mod,
            "resolve_drive_root",
            return_value={"root_id": "root1", "outputs_id": "outputs_id"},
        ), patch.object(mod, "_run_gdrive", side_effect=fake_gdrive), patch.object(
            mod, "_find_child", side_effect=fake_find_child
        ):
            loras = mod.list_drive_loras()
            self.assertEqual(len(loras), 1)
            self.assertEqual(loras[0]["project"], "anna_v1")
            self.assertEqual(loras[0]["trigger_word"], "annk2")
            self.assertEqual(loras[0]["file_id"], "lora1")


if __name__ == "__main__":
    unittest.main()
