"""Lightweight stdlib-only Web Console (Toybox-style) for comfy_modular.

Sits on port 8190 in front of Headless ComfyUI (127.0.0.1:8188), providing:
  - Unified multi-adapter UI (Krea 2 Turbo/Raw, P-H3-Image, MiniMax H3)
  - Pluggable block toggles (LoRA Stack, NAG, ControlNet, Style, Edit, Upscale, MotionContext)
  - Asset library with @圖片N / @ImageN mention resolution
  - Background job queue sharing a single threading.Lock() with DriveAgentWorker
  - Live WebSocket progress/ETA, one-click ComfyUI UI JSON export, and /free VRAM release

Run:
    python3 -m comfy_modular.web_server --port 8190 --comfy-url http://127.0.0.1:8188
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import mimetypes
import os
import re
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .blocks.rewriter import maybe_rewrite_prompt
from .client import ComfyClient
from .compiler import WorkflowCompiler, create_default_compiler

STATIC_DIR = Path(__file__).resolve().parent / "static"
MENTION_RE = re.compile(r"@(圖片|图片|Image)\s?(\d+)", re.IGNORECASE)


def safe_child(base: Path, rel: str) -> Path:
    """Resolve a relative path strictly inside base, raising PermissionError on escape."""
    base_resolved = base.resolve()
    target = (base_resolved / rel).resolve()
    if target == base_resolved or not str(target).startswith(str(base_resolved) + os.sep):
        raise PermissionError(f"Path escapes root: {rel}")
    return target


def resolve_image_mentions(
    prompt: str,
    tray_assets: List[Dict[str, Any]],
    *,
    tag_format: str = "picture",
) -> Tuple[str, List[Dict[str, Any]]]:
    """Resolve @圖片N / @ImageN mentions against tray_assets.

    Returns (rewritten_prompt, selected_assets_in_order). If no @ mentions appear,
    all tray_assets are returned in tray order.
    """
    if not tray_assets:
        return prompt, []

    matches = list(MENTION_RE.finditer(prompt))
    if not matches:
        return prompt, list(tray_assets)

    chosen: List[Dict[str, Any]] = []
    index_map: Dict[int, int] = {}

    def _replace(m: re.Match[str]) -> str:
        raw_idx = int(m.group(2)) - 1
        if raw_idx < 0 or raw_idx >= len(tray_assets):
            return m.group(0)
        if raw_idx not in index_map:
            chosen.append(tray_assets[raw_idx])
            index_map[raw_idx] = len(chosen)
        slot_num = index_map[raw_idx]
        if tag_format == "picture":
            return f"<Picture {slot_num}>"
        return f"<image{slot_num}>"

    rewritten = MENTION_RE.sub(_replace, prompt)
    return rewritten, chosen


class StudioBackend:
    """Stateful backend coordinating asset library, job queue, compiler, and ComfyClient."""

    def __init__(
        self,
        *,
        comfy_url: str = "http://127.0.0.1:8188",
        data_dir: str | Path = "./modular_studio_data",
        loras_dir: Optional[str | Path] = None,
        gpu_lock: Optional[threading.Lock] = None,
        enable_ws: bool = True,
        compiler: Optional[WorkflowCompiler] = None,
    ) -> None:
        self.comfy_url = comfy_url.rstrip("/")
        self.data_dir = Path(data_dir)
        self.library_dir = self.data_dir / "library"
        self.outputs_dir = self.data_dir / "outputs"
        self.workflows_dir = self.data_dir / "workflows"
        self.assets_path = self.library_dir / "assets.json"
        self.jobs_path = self.data_dir / "jobs.json"
        self.stats_path = self.data_dir / "stats.json"
        self.loras_dir = Path(loras_dir) if loras_dir else None

        for d in (self.data_dir, self.library_dir, self.outputs_dir, self.workflows_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.gpu_lock = gpu_lock or threading.Lock()
        self._state_lock = threading.Lock()
        self.compiler = compiler or create_default_compiler()
        self.client = ComfyClient(self.comfy_url, stats_path=self.stats_path, enable_ws=enable_ws)
        self._live_progress: Dict[str, Dict[str, Any]] = {}

    def close(self) -> None:
        self.client.close()

    def _read_json(self, path: Path, default: Any) -> Any:
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                return copy.deepcopy(default)
        return copy.deepcopy(default)

    def _write_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def scan_loras(self) -> List[str]:
        if not self.loras_dir or not self.loras_dir.is_dir():
            return []
        return sorted(p.name for p in self.loras_dir.glob("*.safetensors"))

    def status(self) -> Dict[str, Any]:
        from .gpu_profile import detect_gpu_tier

        ok, gpu_msg = self.client.health_check()
        gpu_tier = None
        if ok:
            try:
                devices = self.client.system_stats().get("devices") or []
                if devices:
                    vram_gb = float(devices[0].get("vram_total", 0)) / (1024**3)
                    gpu_tier = detect_gpu_tier(vram_gb, str(devices[0].get("name") or ""))
            except Exception:
                pass
        return {
            "comfy_url": self.comfy_url,
            "comfy_online": ok,
            "gpu": gpu_msg,
            "gpu_tier": gpu_tier,
            "adapters": self.compiler.list_adapters(),
            "blocks": self.compiler.list_blocks(),
            "loras": self.scan_loras(),
        }

    # ---- Asset Library ----

    def list_assets(self) -> List[Dict[str, Any]]:
        with self._state_lock:
            return self._read_json(self.assets_path, [])

    def add_asset(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        clean_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name) or "upload.png"
        asset_id = uuid.uuid4().hex[:10]
        stored_name = f"{asset_id}_{clean_name}"
        dest = self.library_dir / stored_name
        dest.write_bytes(raw_bytes)

        item = {
            "id": asset_id,
            "name": clean_name,
            "file": stored_name,
            "size": len(raw_bytes),
            "created": time.time(),
            "url": f"/files/library/{stored_name}",
        }
        with self._state_lock:
            assets = self._read_json(self.assets_path, [])
            assets.insert(0, item)
            self._write_json(self.assets_path, assets)
        return item

    def delete_asset(self, asset_id: str) -> bool:
        with self._state_lock:
            assets = self._read_json(self.assets_path, [])
            kept: List[Dict[str, Any]] = []
            removed: Optional[Dict[str, Any]] = None
            for a in assets:
                if a.get("id") == asset_id:
                    removed = a
                else:
                    kept.append(a)
            if removed is None:
                return False
            self._write_json(self.assets_path, kept)
        try:
            safe_child(self.library_dir, removed["file"]).unlink(missing_ok=True)
        except Exception:
            pass
        return True

    # ---- Compile & Run ----

    def _prepare_spec_with_tray(
        self,
        spec: Dict[str, Any],
        tray_ids: Optional[List[str]] = None,
        *,
        upload_to_comfy: bool = False,
    ) -> Dict[str, Any]:
        prepared = copy.deepcopy(spec)
        if not tray_ids:
            return prepared

        assets_by_id = {a["id"]: a for a in self.list_assets()}
        tray_assets = [assets_by_id[aid] for aid in tray_ids if aid in assets_by_id]
        if not tray_assets:
            return prepared

        adapter = str(prepared.get("adapter") or "krea2_turbo")
        tag_fmt = "picture" if adapter in ("minimax_h3", "ph3_image") else "image"
        rewritten, chosen = resolve_image_mentions(
            str(prepared.get("prompt") or ""),
            tray_assets,
            tag_format=tag_fmt,
        )
        prepared["prompt"] = rewritten

        resolved_imgs: List[Dict[str, Any]] = []
        for asset in chosen:
            if upload_to_comfy:
                comfy_name = self.client.upload_image(safe_child(self.library_dir, asset["file"]))
            else:
                comfy_name = asset["file"]
            resolved_imgs.append({"comfy_name": comfy_name, "role": "ref"})

        prepared.setdefault("inputs", {})["images"] = resolved_imgs
        return prepared

    def compile_spec(
        self,
        spec: Dict[str, Any],
        *,
        tray_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        prepared = self._prepare_spec_with_tray(spec, tray_ids, upload_to_comfy=False)
        prepared.setdefault("output", {})["export_ui_json"] = True
        compiled = self.compiler.compile(prepared)
        return {
            "api_prompt": compiled.api_prompt,
            "ui_workflow": compiled.ui_workflow,
            "meta": compiled.meta,
        }

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._state_lock:
            jobs = self._read_json(self.jobs_path, [])
            live = copy.deepcopy(self._live_progress)
        for job in jobs:
            if job.get("id") in live and job.get("status") == "running":
                job["progress"] = live[job["id"]]
        return jobs

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._state_lock:
            jobs = self._read_json(self.jobs_path, [])
            for job in jobs:
                if job.get("id") == job_id:
                    job.update(fields)
                    break
            self._write_json(self.jobs_path, jobs)

    def submit_job(
        self,
        spec: Dict[str, Any],
        *,
        tray_ids: Optional[List[str]] = None,
        free_after: bool = False,
        poll_interval: float = 1.0,
    ) -> Dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        job_record: Dict[str, Any] = {
            "id": job_id,
            "created": time.time(),
            "status": "queued",
            "adapter": str(spec.get("adapter") or "krea2_turbo"),
            "task": str(spec.get("task") or ""),
            "prompt": str(spec.get("prompt") or ""),
            "outputs": [],
            "ui_workflow_url": None,
            "error": None,
        }
        with self._state_lock:
            jobs = self._read_json(self.jobs_path, [])
            jobs.insert(0, job_record)
            self._write_json(self.jobs_path, jobs[:100])

        t = threading.Thread(
            target=self._run_job_worker,
            args=(job_id, copy.deepcopy(spec), list(tray_ids or []), free_after, poll_interval),
            daemon=True,
        )
        t.start()
        return job_record

    def _run_job_worker(
        self,
        job_id: str,
        spec: Dict[str, Any],
        tray_ids: List[str],
        free_after: bool,
        poll_interval: float,
    ) -> None:
        try:
            self._update_job(job_id, status="running", started=time.time())
            with self.gpu_lock:
                prepared = self._prepare_spec_with_tray(spec, tray_ids, upload_to_comfy=True)
                if ((prepared.get("modules") or {}).get("rewriter") or {}).get("enabled", False):
                    prepared["prompt"] = maybe_rewrite_prompt(prepared, client=self.client)

                prepared.setdefault("output", {})["export_ui_json"] = True
                compiled = self.compiler.compile(prepared)

                ui_file = f"{job_id}_ui.json"
                if compiled.ui_workflow is not None:
                    (self.workflows_dir / ui_file).write_text(
                        json.dumps(compiled.ui_workflow, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )

                def _on_progress(info: Dict[str, Any]) -> None:
                    with self._state_lock:
                        self._live_progress[job_id] = info

                res = self.client.run_compiled(
                    compiled,
                    out_dir=self.outputs_dir,
                    poll_interval=poll_interval,
                    on_progress=_on_progress,
                    free_after=free_after,
                )

            out_entries = [
                {
                    "filename": p.name,
                    "url": f"/files/outputs/{p.name}",
                    "is_video": p.suffix.lower() in (".mp4", ".webm", ".mov"),
                }
                for p in res.downloaded_paths
            ]
            self._update_job(
                job_id,
                status="done",
                finished=time.time(),
                elapsed_sec=res.elapsed_sec,
                seed=res.meta.get("seed"),
                outputs=out_entries,
                wiring_warnings=res.wiring_warnings,
                ui_workflow_url=f"/files/workflows/{job_id}_ui.json",
                meta=res.meta,
            )
        except Exception as exc:
            self._update_job(job_id, status="error", finished=time.time(), error=str(exc))
        finally:
            with self._state_lock:
                self._live_progress.pop(job_id, None)


def make_http_server(
    backend: StudioBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8190,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port backed by StudioBackend."""

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            if not path.is_file():
                self._send_json({"error": "Not found"}, status=404)
                return
            mime, _ = mimetypes.guess_type(str(path))
            raw = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html")
                return
            if path == "/api/status":
                self._send_json(backend.status())
                return
            if path == "/api/assets":
                self._send_json({"assets": backend.list_assets()})
                return
            if path == "/api/jobs":
                self._send_json({"jobs": backend.list_jobs()})
                return
            if path.startswith("/files/"):
                parts = path[len("/files/") :].split("/", 1)
                if len(parts) == 2:
                    bucket, rel = parts[0], urllib.parse.unquote(parts[1])
                    root_map = {
                        "library": backend.library_dir,
                        "outputs": backend.outputs_dir,
                        "workflows": backend.workflows_dir,
                    }
                    base = root_map.get(bucket)
                    if base is not None:
                        try:
                            self._send_file(safe_child(base, rel))
                            return
                        except PermissionError:
                            self._send_json({"error": "Forbidden"}, status=403)
                            return
            self._send_json({"error": f"Unknown route: {path}"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path == "/api/assets":
                    filename = str(body.get("filename") or "image.png")
                    raw_b64 = str(body.get("data_base64") or "")
                    if "," in raw_b64:
                        raw_b64 = raw_b64.split(",", 1)[1]
                    raw_bytes = base64.b64decode(raw_b64)
                    item = backend.add_asset(filename, raw_bytes)
                    self._send_json(item, status=201)
                    return
                if path == "/api/compile":
                    spec = body.get("spec") if "spec" in body else body
                    out = backend.compile_spec(spec, tray_ids=body.get("tray_ids"))
                    self._send_json(out)
                    return
                if path == "/api/jobs":
                    spec = body.get("spec") if "spec" in body else body
                    job = backend.submit_job(
                        spec,
                        tray_ids=body.get("tray_ids"),
                        free_after=bool(body.get("free_after", False)),
                    )
                    self._send_json(job, status=202)
                    return
                if path == "/api/free":
                    backend.client.free_vram(unload_models=True, free_memory=True)
                    self._send_json({"ok": True})
                    return
                self._send_json({"error": f"Unknown route: {path}"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/api/assets/"):
                aid = parsed.path.split("/api/assets/", 1)[1]
                ok = backend.delete_asset(aid)
                self._send_json({"ok": ok}, status=200 if ok else 404)
                return
            self._send_json({"error": "Not found"}, status=404)

    return ThreadingHTTPServer((host, port), StudioHandler)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Start Modular ComfyUI Web Console (stdlib HTTP)")
    parser.add_argument("--host", default=os.environ.get("MODULAR_STUDIO_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MODULAR_STUDIO_PORT", "8190")))
    parser.add_argument("--comfy-url", default=os.environ.get("COMFY_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--data-dir", default=os.environ.get("MODULAR_STUDIO_DATA", "./modular_studio_data"))
    parser.add_argument("--loras-dir", default=os.environ.get("COMFY_LORAS_DIR", ""))
    args = parser.parse_args(argv)

    backend = StudioBackend(
        comfy_url=args.comfy_url,
        data_dir=args.data_dir,
        loras_dir=args.loras_dir or None,
    )
    server = make_http_server(backend, host=args.host, port=args.port)
    print(f"🧩 Modular ComfyUI Web Console running at http://{args.host}:{args.port} (ComfyUI: {args.comfy_url})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
