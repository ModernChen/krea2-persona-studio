"""Zero-dependency Python client & CLI command builder for sfumato-ai/tela.

Supports:
  - MiniMax-H3 Ref2VA / T2VA video+audio rendering via `tela render` or persistent
    OpenAI-compatible `tela serve` (`/v1/videos`, `/health`, `/free`).
  - Native Plato Keys (`--plato-key`) pairing a compact Qwen3-VL 4B/8B BF16 donor
    encoder (with vision tower) against MiniMax-H3's 5120-d conditioning space,
    cutting text-encoder disk footprint by ~65-85% and speeding up prompt encoding.
  - Zero-duplicate model sharing with ComfyUI via `$COMFYUI_MODELS`.
"""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .gpu_profile import DEFAULT_TELA_VERSION

# Verified Hugging Face assets for MiniMax-H3 + Plato Keys on Tela
TELA_DIT_SPECS: Dict[str, Dict[str, str]] = {
    "int8": {
        "repo_id": "OliviaRossi/Minimax-h3_Singularity-x-10Eros-Max_PRISM",
        "hf_path": "Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors",
        "subfolder": "diffusion_models",
        "filename": "Minimax-h3_Singularity_x_10Eros-Max_PRISM_int8.safetensors",
        "quant_flag": "dit=int8",
        "lora_mode": "fold",
    },
    "int4": {
        "repo_id": "sfumato-ai/MiniMax-H3-INT4",
        "hf_path": "dit/minimax-h3-ref2va-int4.safetensors",
        "subfolder": "diffusion_models",
        "filename": "minimax-h3-ref2va-int4.safetensors",
        "quant_flag": "dit=w4a8",
        "lora_mode": "branch",
    },
    "nvfp4": {
        "repo_id": "sfumato-ai/MiniMax-H3-NVFP4",
        "hf_path": "dit/minimax-h3-ref2va-nvfp4.safetensors",
        "subfolder": "diffusion_models",
        "filename": "minimax-h3-ref2va-nvfp4.safetensors",
        "quant_flag": "dit=nvfp4",
        "lora_mode": "branch",
    },
}

TELA_SHARED_H3_FILES: List[Tuple[str, str, str]] = [
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_video_vae_int8_convrot.safetensors", "vae"),
    ("Comfy-Org/MiniMax-H3", "vae/minimax_h3_audio_vae_fp32.safetensors", "vae"),
    ("Comfy-Org/MiniMax-H3", "loras/pika_h3_flex_ref2va_v1_bf16.safetensors", "loras"),
]

# Official Plato Keys from sfumato-ai/tela-showcase paired with BF16 Qwen3-VL donor encoders
# (MUST be official BF16 with vision tower; ComfyUI qwen3vl_*_int8_convrot is rejected by Tela).
PLATO_KEY_PRESETS: Dict[str, Dict[str, str]] = {
    "4b": {
        "key_repo_id": "sfumato-ai/tela-showcase",
        "key_repo_type": "dataset",
        "key_hf_path": "plato-keys/keys/qwen3vl_4b_to_h3_32b_ridge.safetensors",
        "key_filename": "qwen3vl_4b_to_h3_32b_ridge.safetensors",
        "encoder_repo_id": "Comfy-Org/Qwen3-VL",
        "encoder_repo_type": "model",
        "encoder_hf_path": "text_encoders/qwen3vl_4b_bf16.safetensors",
        "encoder_filename": "qwen3vl_4b_bf16.safetensors",
        "disk_gb": "9.0",
    },
    "8b": {
        "key_repo_id": "sfumato-ai/tela-showcase",
        "key_repo_type": "dataset",
        "key_hf_path": "plato-keys/keys/qwen3vl_8b_to_h3_32b_ridge.safetensors",
        "key_filename": "qwen3vl_8b_to_h3_32b_ridge.safetensors",
        "encoder_repo_id": "Comfy-Org/Qwen3-VL",
        "encoder_repo_type": "model",
        "encoder_hf_path": "text_encoders/qwen3vl_8b_bf16.safetensors",
        "encoder_filename": "qwen3vl_8b_bf16.safetensors",
        "disk_gb": "17.5",
    },
}

TELA_FULL_TEXT_ENCODER_32B = {
    "repo_id": "Comfy-Org/MiniMax-H3",
    "hf_path": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "subfolder": "text_encoders",
    "filename": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
}

TELA_PIKA_REF2VA_LORA = "pika_h3_flex_ref2va_v1_bf16.safetensors"

TELA_FUN_CONTROLNET_SPEC: Dict[str, str] = {
    "repo_id": "Comfy-Org/MiniMax-H3",
    "hf_path": "model_patches/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors",
    "subfolder": "model_patches",
    "filename": "minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors",
}


class TelaError(RuntimeError):
    """Raised when `tela` CLI or `tela serve` returns an error."""


def resolve_tela_size_from_mp(megapixels: float, aspect: str = "16:9") -> str:
    """Compute a MiniMax-H3 valid WxH string (multiples of 32) from megapixels and aspect."""
    mp = max(0.2, min(2.5, float(megapixels)))
    cleaned = str(aspect or "16:9").strip().lower()
    if "x" in cleaned:
        w_s, h_s = cleaned.split("x", 1)
        w = max(256, (int(w_s) // 32) * 32)
        h = max(256, (int(h_s) // 32) * 32)
        return f"{w}x{h}"
    if ":" in cleaned:
        a_s, b_s = cleaned.split(":", 1)
        ar = float(a_s) / max(0.1, float(b_s))
    else:
        ar = 16.0 / 9.0
    total_px = mp * 1_000_000.0
    raw_w = math.sqrt(total_px * ar)
    raw_h = raw_w / ar
    w = max(256, int(round(raw_w / 32.0)) * 32)
    h = max(256, int(round(raw_h / 32.0)) * 32)
    return f"{w}x{h}"


def parse_tela_doctor_json(output: str) -> Dict[str, Any]:
    """Parse JSON emitted by `tela doctor --json`."""
    text = (output or "").strip()
    if not text:
        return {}
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}


def build_tela_render_command(
    *,
    prompt: str,
    out_path: str | Path,
    tela_bin: str = "tela",
    ref_images: Sequence[str | Path] = (),
    ref_videos: Sequence[str | Path] = (),
    seconds: float = 8.0,
    size: str = "832x480",
    quant: str = "int4",
    steps: Optional[int] = 6,
    cfg: float = 1.0,
    seed: int = -1,
    checkpoint: str = "",
    lora: str = "",
    text_encoder: str = "",
    plato_key: str = "",
    upscaler: str = "",
    controlnet: str = "",
    control_video: str | Path = "",
    control_strength: float = 1.0,
    control_start: float = 0.0,
    control_end: float = 0.8,
    audio: str = "",
    models_dir: str = "",
    vram_budget: str = "",
    spark: bool = True,
) -> List[str]:
    """Build a deterministic `tela render` argv list for MiniMax-H3 video+audio generation."""
    if not prompt or not prompt.strip():
        raise ValueError("Tela render prompt 不可為空。")

    q = str(quant or "int4").strip().lower()
    if q not in TELA_DIT_SPECS:
        raise ValueError(f"不支援的 quant='{quant}'，請選 int8 | int4 | nvfp4。")
    spec = TELA_DIT_SPECS[q]

    cn_name = str(controlnet or "").strip()
    cn_video = str(control_video or "").strip()
    if cn_name.lower() in ("none", "off"):
        cn_name = ""
    if cn_name or cn_video:
        if q != "int8":
            raise ValueError(
                f"Tela H3 ControlNet 僅支援 INT8/BF16 DiT（目前 quant='{q}'）；"
                "請改用 quant='int8' 或改走 ComfyUI 後端。"
            )
        if not cn_name:
            cn_name = TELA_FUN_CONTROLNET_SPEC["filename"]
        if not cn_video:
            raise ValueError("啟用 Tela ControlNet 時必須提供 control_video（白模／深度／骨架影片）。")

    ckpt = (checkpoint or "").strip() or spec["filename"]
    cmd: List[str] = [
        tela_bin,
        "render",
        "--checkpoint",
        ckpt,
        "--quant",
        spec["quant_flag"],
        "--prompt",
        prompt.strip(),
        "--size",
        str(size),
        "--seconds",
        str(round(float(seconds), 2)),
        "--cfg",
        str(float(cfg)),
        "--spark",
        "on" if spark else "off",
        "-o",
        str(out_path),
    ]

    if steps is not None and int(steps) > 0:
        cmd.extend(["--steps", str(int(steps))])

    if int(seed) >= 1:
        cmd.extend(["--seed", str(int(seed))])

    for ref_img in ref_images:
        cleaned = str(ref_img or "").strip()
        if cleaned:
            cmd.extend(["--ref", cleaned])

    for ref_vid in ref_videos:
        cleaned = str(ref_vid or "").strip()
        if cleaned:
            cmd.extend(["--ref", cleaned])

    if cn_name and cn_video:
        cn_spec = cn_name if ":" in cn_name else f"{cn_name}:{control_strength:g}:{control_start:g}:{control_end:g}"
        cmd.extend(["--controlnet", cn_spec, "--control", cn_video])

    audio_clean = str(audio or "").strip()
    if audio_clean and audio_clean.lower() not in ("auto", "default"):
        cmd.extend(["--audio", audio_clean])

    # Default Pika Ref2VA LoRA for 4-bit/NVFP4 checkpoints when using reference images
    eff_lora = (lora or "").strip()
    if not eff_lora and q in ("int4", "nvfp4"):
        eff_lora = f"{TELA_PIKA_REF2VA_LORA}:1.0:{spec['lora_mode']}"
    if eff_lora and eff_lora.lower() not in ("none", "off"):
        cmd.extend(["--lora", eff_lora])

    if (plato_key or "").strip():
        cmd.extend(["--plato-key", str(plato_key).strip()])
    if (text_encoder or "").strip():
        cmd.extend(["--text-encoder", str(text_encoder).strip()])
    if (upscaler or "").strip() and str(upscaler).strip().lower() not in ("none", "off"):
        cmd.extend(["--upscaler", str(upscaler).strip()])
    if (models_dir or "").strip():
        cmd.extend(["--models", str(models_dir).strip()])
    if (vram_budget or "").strip():
        cmd.extend(["--vram-budget", str(vram_budget).strip()])

    return cmd


def _encode_file_data_uri(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class TelaClient:
    """Stdlib-only HTTP client for persistent `tela serve` (/v1/videos, /health, /free)."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        *,
        api_key: str = "",
        timeout: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip()
        self.timeout = float(timeout)

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        hdrs: Dict[str, str] = {}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            hdrs.update(extra)
        return hdrs

    def _request_raw(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> bytes:
        url = f"{self.base_url}{path}"
        data: Optional[bytes] = None
        headers = self._headers()
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise TelaError(f"Tela HTTP {exc.code} on {method} {path}: {body[:400]}") from exc
        except urllib.error.URLError as exc:
            raise TelaError(f"無法連線至 Tela 服務 ({url}): {exc.reason}") from exc

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        raw = self._request_raw(method, path, json_body=json_body, timeout=timeout)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {"data": data}
        except json.JSONDecodeError as exc:
            raise TelaError(f"Tela 回傳非 JSON 回應 ({path}): {raw[:200]!r}") from exc

    def health(self) -> Dict[str, Any]:
        """Query `GET /health` on `tela serve`."""
        return self._request_json("GET", "/health", timeout=5.0)

    def is_ready(self) -> bool:
        try:
            info = self.health()
            return str(info.get("status") or "").lower() == "ok"
        except TelaError:
            return False

    def free_vram(self) -> Dict[str, Any]:
        """Call `POST /free` to unload/park Tela VRAM without stopping `tela serve`."""
        return self._request_json("POST", "/free", json_body={}, timeout=30.0)

    def render_video_ref2va(
        self,
        *,
        prompt: str,
        out_path: str | Path,
        ref_images: Sequence[str | Path] = (),
        seconds: float = 8.0,
        size: str = "832x480",
        steps: Optional[int] = 6,
        cfg: float = 1.0,
        seed: int = -1,
        lora: str = "",
        plato_key: str = "",
        text_encoder: str = "",
        upscaler: str = "",
        spark: bool = True,
        poll_interval: float = 1.5,
        max_wait_sec: float = 900.0,
        free_after: bool = False,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Path:
        """Submit async video job to `POST /v1/videos`, poll until completion, and download MP4."""
        payload: Dict[str, Any] = {
            "prompt": prompt.strip(),
            "size": str(size),
            "seconds": round(float(seconds), 2),
            "cfg": float(cfg),
            "spark": bool(spark),
        }
        if steps is not None and int(steps) > 0:
            payload["steps"] = int(steps)
        if int(seed) >= 1:
            payload["seed"] = int(seed)
        if ref_images:
            payload["refs"] = [
                {"type": "image", "url": _encode_file_data_uri(Path(p))}
                for p in ref_images
                if str(p or "").strip()
            ]
        if (lora or "").strip() and lora.strip().lower() not in ("none", "off"):
            payload["lora"] = lora.strip()
        if (plato_key or "").strip():
            payload["plato_key"] = plato_key.strip()
        if (text_encoder or "").strip():
            payload["text_encoder"] = text_encoder.strip()
        if (upscaler or "").strip() and upscaler.strip().lower() not in ("none", "off"):
            payload["upscaler"] = upscaler.strip()

        created = self._request_json("POST", "/v1/videos", json_body=payload, timeout=120.0)
        job_id = str(created.get("id") or "")
        if not job_id:
            raise TelaError(f"POST /v1/videos 未回傳 job id：{created}")

        deadline = time.monotonic() + float(max_wait_sec)
        try:
            while True:
                status_info = self._request_json("GET", f"/v1/videos/{job_id}", timeout=30.0)
                st = str(status_info.get("status") or "").lower()
                if on_progress:
                    on_progress(
                        {
                            "stage": f"tela:{st or 'running'}",
                            "progress_pct": float(status_info.get("progress") or 0.0),
                            "elapsed_sec": float(status_info.get("elapsed_s") or 0.0),
                            "job_id": job_id,
                        }
                    )
                if st in ("completed", "succeeded", "done"):
                    break
                if st in ("failed", "error", "cancelled", "canceled"):
                    raise TelaError(f"Tela 影片生成失敗 ({job_id}): {status_info.get('error') or status_info}")
                if time.monotonic() >= deadline:
                    raise TelaError(f"Tela 影片生成超過等待上限 ({max_wait_sec}s, job={job_id})")
                time.sleep(max(0.2, float(poll_interval)))

            mp4_bytes = self._request_raw("GET", f"/v1/videos/{job_id}/content", timeout=180.0)
            dest = Path(out_path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(mp4_bytes)
            return dest
        finally:
            try:
                self._request_raw("DELETE", f"/v1/videos/{job_id}", timeout=15.0)
            except Exception:
                pass
            if free_after:
                try:
                    self.free_vram()
                except Exception:
                    pass


def run_tela_render_cli(
    *,
    prompt: str,
    out_path: str | Path,
    env_extra: Optional[Dict[str, str]] = None,
    stream_output: bool = True,
    **kwargs: Any,
) -> Path:
    """Execute `tela render` directly as a subprocess and verify the output file exists."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_tela_render_command(prompt=prompt, out_path=dest, **kwargs)
    env = os.environ.copy()
    env.setdefault("TELA_OVERWRITE", "1")
    if env_extra:
        env.update(env_extra)

    if not stream_output:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        rc = proc.returncode
        tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
    else:
        tail_lines: List[str] = []
        with subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                tail_lines.append(line)
                if len(tail_lines) > 80:
                    tail_lines.pop(0)
            rc = proc.wait()
        tail = "".join(tail_lines).strip()[-1500:]

    if rc != 0:
        raise TelaError(f"tela render 失敗 (exit {rc}):\n{tail}")
    if not dest.is_file():
        raise TelaError(f"tela render 結束但找不到輸出檔：{dest}")
    return dest


__all__ = [
    "DEFAULT_TELA_VERSION",
    "PLATO_KEY_PRESETS",
    "TELA_DIT_SPECS",
    "TELA_FULL_TEXT_ENCODER_32B",
    "TELA_FUN_CONTROLNET_SPEC",
    "TELA_PIKA_REF2VA_LORA",
    "TELA_SHARED_H3_FILES",
    "TelaClient",
    "TelaError",
    "build_tela_render_command",
    "parse_tela_doctor_json",
    "resolve_tela_size_from_mp",
    "run_tela_render_cli",
]
