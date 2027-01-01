"""Offline unit tests for MiniMax H3 clay/grey-model video references and Fun ControlNet Union."""

from __future__ import annotations

import http.client
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock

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
from comfy_modular.cli import _upload_local_inputs
from comfy_modular.web_server import (
    MAX_JSON_BODY_BYTES,
    MAX_UPLOAD_BYTES,
    PayloadTooLargeError,
    StudioBackend,
    make_http_server,
    resolve_video_mentions,
)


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

    def test_rejects_non_minimax_h3_adapter(self) -> None:
        for bad_adapter in ("krea2_turbo", "ph3_image"):
            spec = {
                "adapter": bad_adapter,
                "prompt": "test portrait",
                "modules": {
                    "h3_fun_controlnet": {
                        "enabled": True,
                        "control_video": "clay.mp4",
                    }
                },
            }
            with self.subTest(adapter=bad_adapter):
                with self.assertRaisesRegex(ValueError, "minimax_h3"):
                    self.compiler.compile(spec)

    def test_rejects_out_of_bounds_numeric_parameters(self) -> None:
        base_cn = {"enabled": True, "control_video": "clay.mp4"}

        bad_cases = [
            {"strength": -0.05},
            {"start_percent": -0.1, "end_percent": 0.8},
            {"start_percent": 0.0, "end_percent": 1.05},
            {"start_percent": 0.85, "end_percent": 0.5},
            {"preprocess": "canny", "canny_low": 0.0, "canny_high": 0.5},
            {"preprocess": "canny", "canny_low": 0.5, "canny_high": 0.5},
            {"preprocess": "canny", "canny_low": 0.6, "canny_high": 0.4},
            {"preprocess": "canny", "canny_low": 0.1, "canny_high": 1.0},
        ]
        for overrides in bad_cases:
            spec = {
                "adapter": "minimax_h3",
                "task": "ref2va",
                "prompt": "test bounds",
                "modules": {"h3_fun_controlnet": {**base_cn, **overrides}},
            }
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    self.compiler.compile(spec)

        # Boundary values at exact limits should compile cleanly
        valid = self.compiler.compile(
            {
                "adapter": "minimax_h3",
                "task": "ref2va",
                "prompt": "test boundary ok",
                "modules": {
                    "h3_fun_controlnet": {
                        **base_cn,
                        "strength": 0.0,
                        "start_percent": 0.0,
                        "end_percent": 1.0,
                        "preprocess": "canny",
                        "canny_low": 0.01,
                        "canny_high": 0.99,
                    }
                },
            }
        )
        self.assertAlmostEqual(valid.api_prompt["h3_ctrl_canny"]["inputs"]["low_threshold"], 0.01)
        self.assertAlmostEqual(valid.api_prompt["h3_ctrl_canny"]["inputs"]["high_threshold"], 0.99)

    def test_selflift_highres_tiling_conflicts_with_controlnet(self) -> None:
        base_spec = {
            "adapter": "minimax_h3",
            "task": "ref2va",
            "prompt": "cinematic test",
            "h3": {"acceleration_profile": "toybox_selflift"},
            "modules": {
                "h3_fun_controlnet": {
                    "enabled": True,
                    "control_video": "clay.mp4",
                }
            },
        }
        with self.assertRaisesRegex(ValueError, "highres_tiling"):
            self.compiler.compile({**base_spec, "sampler": {"highres_tiling": True}})

        # Without highres_tiling, SelfLift + ControlNet compiles cleanly
        ok = self.compiler.compile({**base_spec, "sampler": {"highres_tiling": False}})
        self.assertEqual(ok.api_prompt[N_SAMP]["class_type"], "SelfLiftH3Sampler")

    def test_clay_role_ref_video_defaults_audio_off(self) -> None:
        clay_default = self.compiler.compile(
            {
                "adapter": "minimax_h3",
                "task": "ref2va",
                "prompt": "Replace grey clay in <Video 1>.",
                "inputs": {"videos": [{"comfy_name": "clay.mp4", "role": "clay"}]},
            }
        )
        enc_clay = clay_default.api_prompt[N_ENC]["inputs"]
        self.assertEqual(enc_clay["ref_videos.ref_video_0"], ["rc0", 0])
        self.assertNotIn("ref_video_audios.ref_video_audio_0", enc_clay)

        # Explicit use_audio=True still overrides the clay default
        clay_override = self.compiler.compile(
            {
                "adapter": "minimax_h3",
                "task": "ref2va",
                "prompt": "Replace grey clay in <Video 1>.",
                "inputs": {"videos": [{"comfy_name": "clay.mp4", "role": "clay", "use_audio": True}]},
            }
        )
        self.assertEqual(
            clay_override.api_prompt[N_ENC]["inputs"]["ref_video_audios.ref_video_audio_0"],
            ["rc0", 1],
        )

        # Standard non-clay reference video keeps default use_audio=True
        normal_vid = self.compiler.compile(
            {
                "adapter": "minimax_h3",
                "task": "ref2va",
                "prompt": "Follow motion from <Video 1>.",
                "inputs": {"videos": [{"comfy_name": "actor.mp4", "role": "ref"}]},
            }
        )
        self.assertEqual(
            normal_vid.api_prompt[N_ENC]["inputs"]["ref_video_audios.ref_video_audio_0"],
            ["rc0", 1],
        )

    def test_check_h3_profile_files_include_controlnet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing_base = check_h3_profile_files(tmp, "prism_lite", include_controlnet=False)
            missing_with_cn = check_h3_profile_files(tmp, "prism_lite", include_controlnet=True)
            self.assertEqual(len(missing_with_cn), len(missing_base) + 1)
            self.assertIn(f"model_patches/{H3_FUN_CONTROLNET_DEFAULT_PATCH}", missing_with_cn)


class TestCLILocalVideoAndControlNetUploads(unittest.TestCase):
    def test_upload_local_inputs_handles_videos_and_h3_fun_controlnet(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "ref_clay.mp4").write_bytes(b"clay-bytes")
            (base / "depth.mp4").write_bytes(b"depth-bytes")
            (base / "plate.mp4").write_bytes(b"plate-bytes")
            (base / "mask.png").write_bytes(b"\x89PNG\r\n\x1a\n")

            mock_client = MagicMock()
            mock_client.upload_video.side_effect = lambda p: f"uploaded_vid_{Path(p).name}"
            mock_client.upload_image.side_effect = lambda p: f"uploaded_img_{Path(p).name}"

            spec = {
                "inputs": {
                    "videos": [
                        {"comfy_name": "ref_clay.mp4", "role": "clay"},
                        {"comfy_name": "already_remote.mp4", "role": "ref"},
                    ]
                },
                "modules": {
                    "h3_fun_controlnet": {
                        "enabled": True,
                        "control_video": "depth.mp4",
                        "source_video": "plate.mp4",
                        "mask_image": "mask.png",
                    }
                },
            }
            _upload_local_inputs(mock_client, spec, base)

            self.assertEqual(spec["inputs"]["videos"][0]["comfy_name"], "uploaded_vid_ref_clay.mp4")
            self.assertEqual(spec["inputs"]["videos"][1]["comfy_name"], "already_remote.mp4")
            cn = spec["modules"]["h3_fun_controlnet"]
            self.assertEqual(cn["control_video"], "uploaded_vid_depth.mp4")
            self.assertEqual(cn["source_video"], "uploaded_vid_plate.mp4")
            self.assertEqual(cn["mask_image"], "uploaded_img_mask.png")
            self.assertEqual(mock_client.upload_video.call_count, 3)
            self.assertEqual(mock_client.upload_image.call_count, 1)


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

    def test_tela_audio_generate_flag(self) -> None:
        cmd = build_tela_render_command(
            prompt="Replace grey clay in <Video 1>.",
            out_path="/tmp/out.mp4",
            ref_videos=["/tmp/clay.mp4"],
            audio="generate",
        )
        self.assertIn("--audio", cmd)
        self.assertEqual(cmd[cmd.index("--audio") + 1], "generate")

        for ignored in ("", "auto", "AUTO", "default", "Default"):
            with self.subTest(audio=ignored):
                cmd_no_audio = build_tela_render_command(
                    prompt="test",
                    out_path="/tmp/out.mp4",
                    audio=ignored,
                )
                self.assertNotIn("--audio", cmd_no_audio)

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

    def test_mask_and_source_video_asset_ids_and_type_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend = StudioBackend(
                comfy_url="http://127.0.0.1:1",
                data_dir=root / "data",
                enable_ws=False,
            )
            try:
                mask_img = backend.add_asset("fg_mask.png", b"\x89PNG\r\n\x1a\n")
                src_vid = backend.add_asset("plate.mp4", b"ftypmp42")

                # Valid mask_image_asset_id + source_video_asset_id (should not auto-duplicate into control_video)
                compiled = backend.compile_spec(
                    {
                        "adapter": "minimax_h3",
                        "task": "ref2va",
                        "prompt": "Inpaint foreground actor.",
                        "modules": {
                            "h3_fun_controlnet": {
                                "enabled": True,
                                "mask_image_asset_id": mask_img["id"],
                                "source_video_asset_id": src_vid["id"],
                            }
                        },
                    },
                    tray_ids=[src_vid["id"]],
                )
                api = compiled["api_prompt"]
                self.assertEqual(api["h3_ctrl_mask"]["inputs"]["image"], mask_img["file"])
                self.assertEqual(api["h3_ctrl_src_vid"]["inputs"]["file"], src_vid["file"])
                self.assertNotIn("h3_ctrl_vid", api)

                # Type mismatches raise ValueError
                with self.assertRaisesRegex(ValueError, "must reference a video asset"):
                    backend.compile_spec(
                        {
                            "adapter": "minimax_h3",
                            "prompt": "bad control_video type",
                            "modules": {
                                "h3_fun_controlnet": {
                                    "enabled": True,
                                    "control_video_asset_id": mask_img["id"],
                                }
                            },
                        }
                    )
                with self.assertRaisesRegex(ValueError, "must reference a video asset"):
                    backend.compile_spec(
                        {
                            "adapter": "minimax_h3",
                            "prompt": "bad source_video type",
                            "modules": {
                                "h3_fun_controlnet": {
                                    "enabled": True,
                                    "mask_image_asset_id": mask_img["id"],
                                    "source_video_asset_id": mask_img["id"],
                                }
                            },
                        }
                    )
                with self.assertRaisesRegex(ValueError, "must reference an image asset"):
                    backend.compile_spec(
                        {
                            "adapter": "minimax_h3",
                            "prompt": "bad mask type",
                            "modules": {
                                "h3_fun_controlnet": {
                                    "enabled": True,
                                    "mask_image_asset_id": src_vid["id"],
                                }
                            },
                        }
                    )
            finally:
                backend.close()

    def test_non_h3_adapter_gates_video_mentions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend = StudioBackend(
                comfy_url="http://127.0.0.1:1",
                data_dir=root / "data",
                enable_ws=False,
            )
            try:
                vid = backend.add_asset("clay.mp4", b"ftypmp42")
                prepared = backend._prepare_spec_with_tray(
                    {
                        "adapter": "krea2_turbo",
                        "prompt": "Portrait inspired by @影片1 mood",
                    },
                    tray_ids=[vid["id"]],
                    upload_to_comfy=False,
                )
                self.assertEqual(prepared["prompt"], "Portrait inspired by @影片1 mood")
                self.assertNotIn("videos", prepared.get("inputs") or {})

                # Also gated when minimax_h3 task != ref2va (e.g. i2va)
                prepared_i2va = backend._prepare_spec_with_tray(
                    {
                        "adapter": "minimax_h3",
                        "task": "i2va",
                        "prompt": "Animate from first frame @影片1",
                    },
                    tray_ids=[vid["id"]],
                    upload_to_comfy=False,
                )
                self.assertEqual(prepared_i2va["prompt"], "Animate from first frame @影片1")
                self.assertNotIn("videos", prepared_i2va.get("inputs") or {})
            finally:
                backend.close()

    def test_http_streaming_upload_413_range_and_job_fast_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backend = StudioBackend(
                comfy_url="http://127.0.0.1:1",
                data_dir=root / "data",
                enable_ws=False,
            )
            server = make_http_server(backend, host="127.0.0.1", port=0)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                # Direct unit guard on add_asset_stream max_bytes overflow
                with self.assertRaises(PayloadTooLargeError):
                    backend.add_asset_stream("big.mp4", io.BytesIO(b"x" * 32), 32, max_bytes=16)

                # 1. Streaming POST /api/assets/upload -> 201 Created
                payload = bytes(range(256)) * 4  # 1024 bytes deterministic pattern
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request(
                    "POST",
                    "/api/assets/upload?filename=clay_stream.mp4",
                    body=payload,
                    headers={
                        "Content-Type": "application/octet-stream",
                        "Content-Length": str(len(payload)),
                    },
                )
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 201)
                self.assertEqual(body["media_type"], "video")
                self.assertEqual(body["size"], len(payload))
                file_url = body["url"]
                conn.close()

                # 2. HTTP Range 206 (explicit, open-ended, suffix) & 416 (out-of-bounds, inverted)
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", file_url, headers={"Range": "bytes=10-19"})
                r206 = conn.getresponse()
                self.assertEqual(r206.status, 206)
                self.assertEqual(r206.getheader("Accept-Ranges"), "bytes")
                self.assertEqual(r206.getheader("Content-Range"), f"bytes 10-19/{len(payload)}")
                self.assertEqual(r206.read(), payload[10:20])

                conn.request("GET", file_url, headers={"Range": "bytes=1014-"})
                r_open = conn.getresponse()
                self.assertEqual(r_open.status, 206)
                self.assertEqual(r_open.getheader("Content-Range"), f"bytes 1014-1023/{len(payload)}")
                self.assertEqual(r_open.read(), payload[1014:])

                conn.request("GET", file_url, headers={"Range": "bytes=-8"})
                r_suf = conn.getresponse()
                self.assertEqual(r_suf.status, 206)
                self.assertEqual(r_suf.getheader("Content-Range"), f"bytes 1016-1023/{len(payload)}")
                self.assertEqual(r_suf.read(), payload[-8:])

                for bad_range in ("bytes=2000-2010", "bytes=20-10", "bytes=-0"):
                    conn.request("GET", file_url, headers={"Range": bad_range})
                    r416 = conn.getresponse()
                    r416.read()
                    self.assertEqual(r416.status, 416, msg=f"Expected 416 for {bad_range}")
                    self.assertEqual(r416.getheader("Content-Range"), f"bytes */{len(payload)}")
                conn.close()

                # 3. HTTP 413 guard on oversized streaming upload & oversized JSON body
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.putrequest("POST", "/api/assets/upload?filename=huge.mp4")
                conn.putheader("Content-Length", str(MAX_UPLOAD_BYTES + 1))
                conn.endheaders()
                r413_up = conn.getresponse()
                r413_up.read()
                self.assertEqual(r413_up.status, 413)
                conn.close()

                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.putrequest("POST", "/api/compile")
                conn.putheader("Content-Type", "application/json")
                conn.putheader("Content-Length", str(MAX_JSON_BODY_BYTES + 1))
                conn.endheaders()
                r413_json = conn.getresponse()
                r413_json.read()
                self.assertEqual(r413_json.status, 413)
                conn.close()

                # 4. POST /api/jobs synchronous dry-run fast-fail (HTTP 400, no job enqueued)
                bad_job_body = json.dumps(
                    {
                        "spec": {
                            "adapter": "minimax_h3",
                            "task": "ref2va",
                            "prompt": "missing video should fail fast",
                            "modules": {"h3_fun_controlnet": {"enabled": True}},
                        },
                        "tray_ids": [],
                    }
                ).encode("utf-8")
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request(
                    "POST",
                    "/api/jobs",
                    body=bad_job_body,
                    headers={
                        "Content-Type": "application/json",
                        "Content-Length": str(len(bad_job_body)),
                    },
                )
                r400 = conn.getresponse()
                err_payload = json.loads(r400.read().decode("utf-8"))
                self.assertEqual(r400.status, 400)
                self.assertIn("control_video", err_payload.get("error", ""))
                self.assertEqual(backend.list_jobs(), [])
                conn.close()
            finally:
                server.shutdown()
                server.server_close()
                backend.close()

    def test_studio_notebook_includes_clay_and_controlnet_params(self) -> None:
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "Krea2_H3_Studio.ipynb"
        raw = nb_path.read_text(encoding="utf-8")
        self.assertIn("INSTALL_H3_CONTROLNET", raw)
        self.assertIn("CLAY_VIDEO_PATH", raw)
        self.assertIn("CLAY_CONTROL_MODE", raw)
        self.assertIn("controlnet_canny", raw)
        self.assertIn("model_patches_dir", raw)

        nb = json.loads(raw)
        cell_sources = ["".join(c.get("source") or []) for c in nb["cells"]]

        # Cell 3: ComfyUI launch guard for ControlNet
        self.assertIn("--disable-comfy-compiler", cell_sources[3])
        # Cell 4: Pre-flight model validation, ffmpeg Canny preprocess for Tela, and audio='generate'
        self.assertIn("check_h3_profile_files", cell_sources[4])
        self.assertIn("edgedetect", cell_sources[4])
        self.assertIn("tela_audio = 'generate'", cell_sources[4])
        self.assertIn("audio=tela_audio", cell_sources[4])
        # Cell 5: Explicit notice when RESOLVED_H3_BACKEND == 'tela'
        self.assertIn("RESOLVED_H3_BACKEND') == 'tela'", cell_sources[5])
        self.assertIn("H3_BACKEND='comfyui'", cell_sources[5])


if __name__ == "__main__":
    unittest.main()
