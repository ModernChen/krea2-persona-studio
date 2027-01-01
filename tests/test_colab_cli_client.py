"""Unit tests for pipeline.colab_cli_client and pipeline.drive_storage."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline import colab_cli_client as mod
from pipeline import drive_storage as ds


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

    def test_multi_model_presets_and_aliases(self) -> None:
        from pipeline.infer import resolve_model_preset

        z = resolve_model_preset("z-image-turbo")
        self.assertEqual(z["repo_id"], "Tongyi-MAI/Z-Image-Turbo")
        self.assertEqual(z["pipeline_class"], "ZImagePipeline")
        self.assertFalse(z["gated"])
        self.assertEqual(resolve_model_preset("zit")["repo_id"], "Tongyi-MAI/Z-Image-Turbo")

        q = resolve_model_preset("qwen-image-turbo")
        self.assertEqual(q["repo_id"], "Qwen/Qwen-Image-2.1-Turbo")
        self.assertIsNone(q["default_guidance"])
        self.assertFalse(q["gated"])

        f = resolve_model_preset("flux2-klein")
        self.assertEqual(f["repo_id"], "black-forest-labs/FLUX.2-klein-4B")
        self.assertEqual(f["default_steps"], 4)
        self.assertFalse(f["gated"])

    def test_ui_gradio_exposes_all_model_presets_and_defaults(self) -> None:
        from pipeline.infer import MODEL_PRESETS
        from pipeline.ui_gradio import MODEL_LABELS, get_model_ui_defaults, normalize_ui_model_key

        self.assertEqual(set(MODEL_LABELS.values()), set(MODEL_PRESETS.keys()))

        self.assertEqual(normalize_ui_model_key("klein"), "flux2-klein")
        self.assertEqual(normalize_ui_model_key("zit"), "z-image-turbo")
        self.assertEqual(normalize_ui_model_key("qwen"), "qwen-image-turbo")

        steps_k, cfg_k, hint_k = get_model_ui_defaults("flux2-klein")
        self.assertEqual(steps_k, 4)
        self.assertEqual(cfg_k, 1.0)
        self.assertIn("無法直接載入 Krea-2 人物 LoRA", hint_k)

        steps_q, cfg_q, _ = get_model_ui_defaults("qwen-image-turbo")
        self.assertEqual(steps_q, 8)
        self.assertEqual(cfg_q, -1.0)

        steps_t, cfg_t, hint_t = get_model_ui_defaults("turbo")
        self.assertEqual(steps_t, 8)
        self.assertEqual(cfg_t, 0.0)
        self.assertIn("完整相容", hint_t)

    def test_inference_notebook_valid_and_supports_open_models(self) -> None:
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "Krea2_Colab_Inference.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 1)
        src = "".join(code_cells[0]["source"])
        compile(src, str(nb_path), "exec")
        for preset in ("turbo", "raw", "flux2-klein", "z-image-turbo", "qwen-image-turbo"):
            self.assertIn(f'"{preset}"', src)
        self.assertIn("needs_gated_token", src)


class TestDriveStorageDualBackend(unittest.TestCase):
    def test_auto_detection_prefers_gdrive_then_rclone_then_none(self) -> None:
        with patch.object(ds.shutil, "which", side_effect=lambda name: "/usr/bin/rclone" if name == "rclone" else None), patch.object(
            ds, "_rclone_remote_exists", return_value=True
        ):
            storage = ds.get_drive_storage("auto", rclone_remote="gdrive")
            self.assertIsInstance(storage, ds.RcloneBackend)
            self.assertEqual(storage.backend_name, "rclone")

        with patch.object(ds.shutil, "which", return_value=None):
            storage = ds.get_drive_storage("auto")
            self.assertIsInstance(storage, ds.NoopDriveBackend)
            self.assertEqual(storage.backend_name, "none")

    def test_rclone_backend_lists_loras_and_uploads(self) -> None:
        backend = ds.RcloneBackend(remote="gdrive", root_folder="Krea2_AutoPipeline", rclone_bin="/usr/bin/rclone")
        calls = []

        def fake_run(args, check=True):
            calls.append(args)
            if args == ["lsjson", "gdrive:Krea2_AutoPipeline/outputs"]:
                return _completed(json.dumps([{"Name": "anna_v1", "IsDir": True}]))
            if args == ["cat", "gdrive:Krea2_AutoPipeline/outputs/anna_v1/config.json"]:
                return _completed(json.dumps({"trigger_word": "annk2", "gender_or_subject": "woman"}))
            if args == ["lsjson", "gdrive:Krea2_AutoPipeline/outputs/anna_v1/BEST_LORA"]:
                return _completed(
                    json.dumps([{"Name": "anna_v1_BEST.safetensors", "IsDir": False, "Size": 204800000, "ID": "id1"}])
                )
            if args == ["lsjson", "gdrive:Krea2_AutoPipeline/loras"]:
                return _completed("[]")
            if args == ["cat", "gdrive:Krea2_AutoPipeline/.hf_token"]:
                return _completed("hf_test_from_rclone\n")
            return _completed()

        with patch.object(backend, "_run", side_effect=fake_run):
            loras = backend.list_loras()
            self.assertEqual(len(loras), 1)
            self.assertEqual(loras[0]["project"], "anna_v1")
            self.assertEqual(loras[0]["trigger_word"], "annk2")
            self.assertEqual(loras[0]["rclone_path"], "gdrive:Krea2_AutoPipeline/outputs/anna_v1/BEST_LORA/anna_v1_BEST.safetensors")

            self.assertEqual(backend.fetch_hf_token(), "hf_test_from_rclone")
            dest = backend.upload_generated_file("/tmp/out_01.png")
            self.assertEqual(dest, "gdrive:Krea2_AutoPipeline/generated")
            self.assertIn(["copyto", "/tmp/out_01.png", "gdrive:Krea2_AutoPipeline/generated/out_01.png"], calls)


class TestColabCliClientTransfersAndLifecycle(unittest.TestCase):
    def test_ensure_colab_token_from_env_writes_mode_600(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tok_path = os.path.join(td, "token.json")
            with patch.object(mod, "LEGACY_TOKEN_PATH", tok_path), patch.dict(
                os.environ, {"COLAB_OAUTH_TOKEN_JSON": json.dumps({"refresh_token": "rt_dummy"})}
            ):
                created = mod.ensure_colab_token_from_env()
                self.assertTrue(created)
                self.assertTrue(os.path.isfile(tok_path))
                self.assertEqual(os.stat(tok_path).st_mode & 0o777, 0o600)
                # Second call does not overwrite existing token
                self.assertFalse(mod.ensure_colab_token_from_env())

    def test_ensure_session_reuses_active_session(self) -> None:
        with patch.object(mod, "is_session_active", return_value=True), patch.object(
            mod, "run_colab"
        ) as mock_run:
            info = mod.ensure_session("krea2", gpu="L4")
            self.assertFalse(info["created"])
            mock_run.assert_not_called()

    def test_ensure_session_allocates_new_gpu(self) -> None:
        with patch.object(mod, "is_session_active", return_value=False), patch.object(
            mod, "resolve_colab_gcp_project", return_value=""
        ), patch.object(
            mod, "_list_server_endpoints", return_value=[]
        ), patch.object(
            mod, "run_colab", return_value=_completed("[colab] Session READY.")
        ) as mock_run:
            info = mod.ensure_session("krea2", gpu="A100", high_mem=True)
            self.assertTrue(info["created"])
            self.assertEqual(info["gpu"], "A100")
            mock_run.assert_called_once_with(
                ["new", "-s", "krea2", "--gpu", "A100", "--high-mem"],
                check=True,
                extra_env={"COLAB_CLI_ASSIGN_RETRIES": "0"},
            )

    def test_ensure_session_reconciles_delayed_l4_after_503(self) -> None:
        with patch.object(mod, "is_session_active", return_value=False), patch.object(
            mod, "resolve_colab_gcp_project", return_value=""
        ), patch.object(
            mod, "_list_server_endpoints", return_value=["old-ep"]
        ), patch.object(
            mod, "run_colab", side_effect=RuntimeError("Backend returned HTTP 503 while allocating L4")
        ), patch.object(mod.time, "sleep", return_value=None), patch.object(
            mod,
            "adopt_untracked_assignment",
            side_effect=[None, {"session": "krea2", "endpoint": "gpu-l4-new", "accelerator": "L4"}],
        ) as mock_adopt:
            info = mod.ensure_session("krea2", gpu="L4", reconcile_delays=(1, 1))
            self.assertTrue(info["created"])
            self.assertTrue(info["reconciled_after_503"])
            self.assertEqual(info["endpoint"], "gpu-l4-new")
            self.assertEqual(mock_adopt.call_count, 2)

    def test_resolve_hf_token_prefers_hf_prefix(self) -> None:
        with patch.dict(
            os.environ,
            {"HF_TOKEN": "stale_non_hf_key_53_chars", "HUGGING_FACE_HUB_TOKEN": "hf_valid_token_abc"},
            clear=False,
        ):
            self.assertEqual(mod.resolve_hf_token(), "hf_valid_token_abc")

    def test_extract_orphan_endpoints_formats(self) -> None:
        sample = (
            "Warning: Could not read the OAuth token from the OS keyring\n"
            "krea2      L4         gpu-l4-normal\n"
            "[?] gpu-g4-s-1234abcd | Hardware: G4 | Shape: Standard | Variant: GPU\n"
            "│ [?] │ L4 │ gpu-l4-s-xyz789 │\n"
            "[?] gpu-g4-s-1234abcd | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(
            mod.extract_orphan_endpoints(sample),
            ["gpu-g4-s-1234abcd", "gpu-l4-s-xyz789"],
        )
        self.assertEqual(mod.extract_orphan_endpoints("[colab] No active sessions found on server.\n"), [])

    def test_ensure_session_stops_new_orphan_when_503_adoption_fails(self) -> None:
        stopped_targets = []

        def fake_run_colab(args, **kwargs):
            if args[0] == "new":
                raise RuntimeError("POST /tun/m/assign -> 503 Service Unavailable")
            if args == ["sessions"]:
                return _completed(
                    "[?] gpu-web-keep1 | Hardware: T4 | Shape: Standard | Variant: GPU\n"
                    "[?] gpu-a100-s-leak1 | Hardware: A100 | Shape: Standard | Variant: GPU\n"
                )
            if args[:2] == ["stop", "-s"]:
                stopped_targets.append(args[2])
                return _completed("Stopped.")
            return _completed()

        with patch.object(mod, "is_session_active", return_value=False), patch.object(
            mod, "resolve_colab_gcp_project", return_value=""
        ), patch.object(
            mod, "_list_server_endpoints", return_value=["gpu-web-keep1"]
        ), patch.object(mod, "adopt_untracked_assignment", return_value=None), patch.object(
            mod, "run_colab", side_effect=fake_run_colab
        ), patch.object(mod.time, "sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                mod.ensure_session("krea2", gpu="A100", reconcile_delays=(0,))

        self.assertEqual(stopped_targets, ["gpu-a100-s-leak1"])
        self.assertIn("gpu-a100-s-leak1", str(ctx.exception))

    def test_cmd_stop_all_terminates_remaining_orphan_endpoints(self) -> None:
        usage_outputs = [
            _completed("Compute units balance: 150.00\nUsage rate: 12.35/hr\nActive assignments: 1\n"),
            _completed("Compute units balance: 150.00\nUsage rate: 0.00/hr\nActive assignments: 0\n"),
        ]
        stopped_targets = []

        def fake_run_colab(args, **kwargs):
            if args == ["stop", "--all"]:
                return _completed("No tracked sessions to stop.")
            if args == ["usage"]:
                return usage_outputs.pop(0)
            if args == ["sessions"]:
                return _completed("[?] gpu-a100-s-leak99 | Hardware: A100 | Shape: Standard | Variant: GPU\n")
            if args[:2] == ["stop", "-s"]:
                stopped_targets.append(args[2])
                return _completed("Stopped.")
            return _completed()

        with patch.object(mod, "run_colab", side_effect=fake_run_colab):
            res = mod.cmd_stop(stop_all=True)

        self.assertEqual(stopped_targets, ["gpu-a100-s-leak99"])
        self.assertEqual(res["stopped_orphans"], ["gpu-a100-s-leak99"])
        self.assertEqual(res["remaining_active_assignments"], 0)
        self.assertEqual(res["status"], "stopped")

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
        with patch.object(mod, "get_drive_storage", return_value=ds.NoopDriveBackend()), patch.object(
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

    def test_cmd_generate_saves_local_for_discord_and_backs_up_via_rclone(self) -> None:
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

        class FakeRcloneStorage(ds.DriveStorage):
            backend_name = "rclone"

            def __init__(self) -> None:
                super().__init__()
                self.uploaded: list[str] = []

            def upload_generated_file(self, local_path: str) -> str:
                self.uploaded.append(os.path.basename(local_path))
                return "gdrive:Krea2_AutoPipeline/generated"

        fake_storage = FakeRcloneStorage()

        def fake_download(session, remote_path, local_path):
            with open(local_path, "wb") as f:
                f.write(b"fake-png-bytes")
            return {"local_path": local_path, "size": 14, "chunked": False}

        with tempfile.TemporaryDirectory() as local_out_dir:
            with patch.object(mod, "get_drive_storage", return_value=fake_storage), patch.object(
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
                mod, "arm_idle_watchdog", return_value={"armed": True, "idle_stop_minutes": 10}
            ) as mock_wd, patch.object(
                mod, "cmd_stop"
            ) as mock_stop:
                res = mod.cmd_generate(
                    prompt="editorial portrait",
                    num_images=1,
                    save_local_dir=local_out_dir,
                    idle_stop_minutes=10,
                    auto_stop=False,
                )
                self.assertEqual(res["status"], "done")
                self.assertEqual(res["drive_backend"], "rclone")
                self.assertEqual(res["drive_uploaded"], ["krea2_01_seed42.png"])
                self.assertEqual(fake_storage.uploaded, ["krea2_01_seed42.png", "krea2_01_seed42.json"])
                self.assertEqual(len(res["local_files"]), 1)
                self.assertTrue(os.path.isfile(res["local_files"][0]))
                mock_wd.assert_called_once_with("krea2", 10)
                mock_stop.assert_not_called()

    def test_idle_watchdog_stops_only_when_not_superseded(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with patch.object(mod, "WATCHDOG_STATE_DIR", td), patch.object(mod.time, "sleep", return_value=None):
                act_path = mod._activity_path("krea2")
                # Case 1: newer activity supersedes older watchdog
                with open(act_path, "w", encoding="utf-8") as f:
                    json.dump({"session": "krea2", "updated_at": 2000.0, "idle_minutes": 10}, f)
                with patch.object(mod, "cmd_stop") as mock_stop:
                    res = mod._run_idle_watchdog("krea2", 10, expected_ts=1000.0)
                    self.assertEqual(res["reason"], "superseded_by_newer_activity")
                    mock_stop.assert_not_called()

                # Case 2: no newer activity -> triggers cmd_stop
                with patch.object(mod, "cmd_stop", return_value={"status": "stopped"}) as mock_stop:
                    res = mod._run_idle_watchdog("krea2", 10, expected_ts=2000.0)
                    self.assertEqual(res["status"], "stopped")
                    mock_stop.assert_called_once_with(session="krea2")

    def test_optimize_krea2_memory_vram_tiers(self) -> None:
        import sys
        import types
        from pipeline import infer

        fake_torch = types.SimpleNamespace(
            float8_e4m3fn="fp8",
            bfloat16="bf16",
            device=lambda x: f"device:{x}",
        )

        def make_pipe():
            calls: list[str] = []

            class FakeVAE:
                def enable_tiling(self):
                    calls.append("vae.tiling")

            class FakeTransformer:
                def enable_layerwise_casting(self, storage_dtype, compute_dtype):
                    calls.append(f"transformer.fp8:{storage_dtype}->{compute_dtype}")

            class FakePipe:
                vae = FakeVAE()
                transformer = FakeTransformer()

                def to(self, dev):
                    calls.append(f"to:{dev}")

                def enable_model_cpu_offload(self):
                    calls.append("model_cpu_offload")

                def enable_group_offload(self, **kwargs):
                    calls.append(f"group_offload:stream={kwargs.get('use_stream')}")

                def enable_sequential_cpu_offload(self):
                    calls.append("sequential_cpu_offload")

            return FakePipe(), calls

        with patch.dict(sys.modules, {"torch": fake_torch}):
            # Z-Image-Turbo on T4 (14.6GB) -> FP8 layerwise casting + model_cpu_offload
            zit = infer.resolve_model_preset("z-image-turbo")
            pipe, calls = make_pipe()
            mode = infer.optimize_krea2_memory(
                pipe,
                vram_gb=14.6,
                dtype="bf16",
                vram_full_gb=zit["vram_full_gb"],
                vram_offload_gb=zit["vram_offload_gb"],
                vram_fp8_offload_gb=zit["vram_fp8_offload_gb"],
            )
            self.assertEqual(mode, "fp8_layerwise_casting+model_offload")
            self.assertIn("transformer.fp8:fp8->bf16", calls)
            self.assertIn("model_cpu_offload", calls)

            # Z-Image-Turbo on L4 (22.0GB) -> full_gpu_bf16
            pipe, calls = make_pipe()
            mode = infer.optimize_krea2_memory(
                pipe,
                vram_gb=22.0,
                dtype="bf16",
                vram_full_gb=zit["vram_full_gb"],
                vram_offload_gb=zit["vram_offload_gb"],
                vram_fp8_offload_gb=zit["vram_fp8_offload_gb"],
            )
            self.assertEqual(mode, "full_gpu_bf16")

            # FLUX.2-klein on T4 (14.6GB) -> unquantized model_cpu_offload
            klein = infer.resolve_model_preset("flux2-klein")
            pipe, calls = make_pipe()
            mode = infer.optimize_krea2_memory(
                pipe,
                vram_gb=14.6,
                dtype="bf16",
                vram_full_gb=klein["vram_full_gb"],
                vram_offload_gb=klein["vram_offload_gb"],
                vram_fp8_offload_gb=klein["vram_fp8_offload_gb"],
            )
            self.assertEqual(mode, "model_cpu_offload")

            # Krea-2-Turbo on L4 (22.0GB) -> FP8 layerwise casting + model_cpu_offload
            krea = infer.resolve_model_preset("turbo")
            pipe, calls = make_pipe()
            mode = infer.optimize_krea2_memory(
                pipe,
                vram_gb=22.0,
                dtype="bf16",
                vram_full_gb=krea["vram_full_gb"],
                vram_offload_gb=krea["vram_offload_gb"],
                vram_fp8_offload_gb=krea["vram_fp8_offload_gb"],
            )
            self.assertEqual(mode, "fp8_layerwise_casting+model_offload")

            # Krea-2-Turbo on T4 (14.6GB) -> block_group_offload (no vae.tiling, use_stream=False)
            pipe, calls = make_pipe()
            mode = infer.optimize_krea2_memory(
                pipe,
                vram_gb=14.6,
                dtype="bf16",
                vram_full_gb=krea["vram_full_gb"],
                vram_offload_gb=krea["vram_offload_gb"],
                vram_fp8_offload_gb=krea["vram_fp8_offload_gb"],
            )
            self.assertEqual(mode, "block_group_offload")
            self.assertNotIn("vae.tiling", calls)
            self.assertIn("group_offload:stream=False", calls)

    def test_zimage_t4_nf4_auto_selection_and_fallback(self) -> None:
        import sys
        import types
        from pipeline import infer

        fake_torch = types.SimpleNamespace(
            bfloat16="bf16",
            float32="fp32",
            float8_e4m3fn="fp8",
            cuda=types.SimpleNamespace(is_bf16_supported=lambda: True),
            device=lambda x: f"device:{x}",
        )

        class FakeVAE:
            def __init__(self) -> None:
                self.actions: list[str] = []

            def to(self, dev):
                self.actions.append(f"to:{dev}")

            def enable_tiling(self):
                self.actions.append("tiling")

        class FakePipe:
            def __init__(self) -> None:
                self.vae = FakeVAE()

        fake_pipe = FakePipe()
        with patch.dict(sys.modules, {"torch": fake_torch}), patch.object(
            infer, "detect_gpu", return_value=("Tesla T4", 14.6, False)
        ), patch.object(
            infer, "_build_bnb_nf4_quant_config", return_value="FAKE_NF4_CFG"
        ) as mock_qcfg, patch.object(
            infer, "_load_diffusers_pipeline", return_value=fake_pipe
        ) as mock_load:
            gen = infer.Krea2Generator(model="z-image-turbo")
            self.assertEqual(gen.memory_mode, "bnb_nf4_4bit_full_gpu")
            self.assertEqual(gen.gen_device, "cuda")
            mock_qcfg.assert_called_once_with(("transformer", "text_encoder"), "bf16")
            mock_load.assert_called_once_with(
                "Tongyi-MAI/Z-Image-Turbo",
                "ZImagePipeline",
                "bf16",
                quantization_config="FAKE_NF4_CFG",
            )
            self.assertEqual(fake_pipe.vae.actions, ["to:cuda", "tiling"])

    def test_public_api_project_save_and_ensure_session_routing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj_file = os.path.join(td, "public_api_project")
            with patch.object(mod, "PUBLIC_API_PROJECT_PATH", proj_file), patch.dict(
                os.environ, {"COLAB_GCP_PROJECT": ""}, clear=False
            ):
                self.assertEqual(mod.resolve_colab_gcp_project(), "")
                mod.save_colab_gcp_project("my-colab-proj-123")
                self.assertEqual(mod.resolve_colab_gcp_project(), "my-colab-proj-123")

                # 1. Paid L4 GPU uses Public API directly when project is configured (skips 30s 503 tunnel)
                with patch.object(mod, "is_session_active", return_value=False), patch.object(
                    mod,
                    "assign_via_public_api",
                    return_value={
                        "session": "krea2",
                        "created": True,
                        "via": "public_api",
                        "gpu": "L4",
                        "endpoint": "gpu-l4-pub1",
                    },
                ) as mock_pub, patch.object(mod, "run_colab") as mock_run:
                    res = mod.ensure_session("krea2", gpu="L4")
                    self.assertEqual(res["via"], "public_api")
                    self.assertEqual(res["endpoint"], "gpu-l4-pub1")
                    mock_pub.assert_called_once_with(
                        session="krea2",
                        gpu="L4",
                        high_mem=False,
                        gcp_project="my-colab-proj-123",
                    )
                    mock_run.assert_not_called()

                # 2. Standard T4 (fast-boot <5s) still uses lightweight tunnel `colab new`
                with patch.object(mod, "is_session_active", return_value=False), patch.object(
                    mod, "_list_server_endpoints", return_value=[]
                ), patch.object(mod, "assign_via_public_api") as mock_pub, patch.object(
                    mod, "run_colab", return_value=_completed("[colab] Session READY.")
                ) as mock_run:
                    res_t4 = mod.ensure_session("krea2", gpu="T4", high_mem=False)
                    self.assertEqual(res_t4["gpu"], "T4")
                    mock_pub.assert_not_called()
                    mock_run.assert_called_once()

                # 3. SERVICE_DISABLED on Public API gracefully falls back to tunnel assign
                with patch.object(mod, "is_session_active", return_value=False), patch.object(
                    mod, "_list_server_endpoints", return_value=[]
                ), patch.object(
                    mod,
                    "assign_via_public_api",
                    side_effect=RuntimeError("PUBLIC_API_HTTP_403 [SERVICE_DISABLED]: not enabled"),
                ), patch.object(
                    mod, "run_colab", return_value=_completed("[colab] Session READY.")
                ) as mock_run:
                    res_fb = mod.ensure_session("krea2", gpu="G4")
                    self.assertEqual(res_fb["gpu"], "G4")
                    mock_run.assert_called_once()

                # 4. Real NO_RUNTIMES capacity error surfaces immediately without wasting 30s on tunnel 503
                with patch.object(mod, "is_session_active", return_value=False), patch.object(
                    mod,
                    "assign_via_public_api",
                    side_effect=RuntimeError("PUBLIC_API_OP_ERROR [NO_RUNTIMES]: capacity exhausted"),
                ), patch.object(mod, "run_colab") as mock_run:
                    with self.assertRaises(RuntimeError) as ctx:
                        mod.ensure_session("krea2", gpu="L4")
                    self.assertIn("NO_RUNTIMES", str(ctx.exception))
                    mock_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
