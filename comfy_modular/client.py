"""Stdlib-only Headless ComfyUI HTTP + RFC-6455 WebSocket client.

Zero third-party dependencies so it never conflicts with PyTorch or ComfyUI
inside Google Colab. Tracks live sampling steps via contracted node IDs
(ienc / isamp / isave), estimates remaining time via stats.json moving
averages, verifies executed dynamic wiring, and supports POST /free VRAM
release between multi-model stages.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import socket
import ssl
import statistics
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .compiler import CompiledWorkflow
from .context import N_ENC, N_SAMP, N_SAVE

DEFAULT_ADAPTER_STATS: Dict[str, float] = {
    "pre": 6.0,
    "step": 1.8,
    "post": 2.5,
    "runs": 0,
}


class ComfyAPIError(RuntimeError):
    """Raised when ComfyUI HTTP API or workflow execution returns an error."""


@dataclass
class RunResult:
    """Result returned by ComfyClient.run_compiled()."""

    prompt_id: str
    outputs: List[Dict[str, Any]]
    downloaded_paths: List[Path]
    elapsed_sec: float
    wiring_warnings: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


class StatsTracker:
    """Normalized moving-average timing learner persisted in stats.json."""

    REF_PIXELS = 1024 * 1024  # 1.0 MP baseline

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, float]] = self._load()

    def _load(self) -> Dict[str, Dict[str, float]]:
        if self.path and self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except Exception:
                pass
        return {}

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.path)

    def _bucket(self, adapter: str) -> Dict[str, float]:
        with self._lock:
            entry = self._data.get(adapter)
            return dict(DEFAULT_ADAPTER_STATS, **(entry or {}))

    @classmethod
    def _pixel_scale(cls, meta: Dict[str, Any]) -> float:
        w = float(meta.get("width") or 1024)
        h = float(meta.get("height") or 1024)
        base_scale = max(0.25, (w * h) / cls.REF_PIXELS)
        duration = meta.get("duration_seconds")
        if duration is not None:
            # Normalize video work relative to a 10-second reference clip
            return max(0.25, base_scale * (float(duration) / 10.0))
        return base_scale

    def estimate_eta(
        self,
        meta: Dict[str, Any],
        snapshot: Optional[Dict[str, Any]],
        *,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute current stage, step progress, elapsed time, and ETA seconds."""
        t_now = now if now is not None else time.time()
        adapter = str(meta.get("adapter") or "krea2_turbo")
        stats = self._bucket(adapter)
        scale = self._pixel_scale(meta)
        total_steps = int(meta.get("steps") or 8)

        if not snapshot or not snapshot.get("started"):
            est_total = stats["pre"] + total_steps * stats["step"] * scale + stats["post"] * scale
            return {
                "stage": "queued",
                "step": 0,
                "max_steps": total_steps,
                "elapsed_sec": 0.0,
                "eta_sec": round(est_total, 1),
                "progress_pct": 0.0,
            }

        started = float(snapshot["started"])
        elapsed = max(0.0, t_now - started)
        node = snapshot.get("node")
        steps: List[Tuple[float, int]] = snapshot.get("steps") or []
        max_steps = int(snapshot.get("max") or total_steps)

        if snapshot.get("done"):
            return {
                "stage": "done",
                "step": max_steps,
                "max_steps": max_steps,
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": 0.0,
                "progress_pct": 100.0,
            }

        if node == N_SAMP or (steps and node is None):
            cur_step = steps[-1][1] if steps else 0
            # Extrapolate per-step duration from observed median if >= 2 samples
            if len(steps) >= 2:
                deltas = [
                    (steps[i][0] - steps[i - 1][0]) / max(1, steps[i][1] - steps[i - 1][1])
                    for i in range(1, len(steps))
                    if steps[i][1] > steps[i - 1][1]
                ]
                sec_per_step = statistics.median(deltas) if deltas else stats["step"] * scale
            else:
                sec_per_step = stats["step"] * scale

            rem_steps = max(0, max_steps - cur_step)
            eta = rem_steps * sec_per_step + stats["post"] * scale
            pct = 15.0 + 75.0 * (cur_step / max(1, max_steps))
            return {
                "stage": "sampling",
                "step": cur_step,
                "max_steps": max_steps,
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round(max(0.0, eta), 1),
                "progress_pct": round(min(95.0, pct), 1),
            }

        if node in ("decode", N_SAVE) or (steps and node != N_SAMP):
            node_since = float(snapshot.get("node_since") or t_now)
            eta = max(0.5, stats["post"] * scale - (t_now - node_since))
            return {
                "stage": "decoding",
                "step": max_steps,
                "max_steps": max_steps,
                "elapsed_sec": round(elapsed, 1),
                "eta_sec": round(eta, 1),
                "progress_pct": 95.0,
            }

        # Pre-sampling (loading models / encoding prompt)
        eta = max(1.0, stats["pre"] - elapsed) + max_steps * stats["step"] * scale + stats["post"] * scale
        return {
            "stage": "preparing",
            "step": 0,
            "max_steps": max_steps,
            "elapsed_sec": round(elapsed, 1),
            "eta_sec": round(eta, 1),
            "progress_pct": 10.0,
        }

    def learn(self, meta: Dict[str, Any], snapshot: Optional[Dict[str, Any]]) -> None:
        """Update normalized moving-average timing stats after a completed run."""
        if not snapshot or not snapshot.get("started"):
            return
        adapter = str(meta.get("adapter") or "krea2_turbo")
        scale = self._pixel_scale(meta)
        steps: List[Tuple[float, int]] = snapshot.get("steps") or []
        nodes_seen: Dict[str, float] = snapshot.get("nodes_seen") or {}

        with self._lock:
            cur = dict(DEFAULT_ADAPTER_STATS, **(self._data.get(adapter) or {}))
            runs = int(cur.get("runs", 0))
            alpha = 0.35 if runs >= 2 else 0.6

            # Learn per-step time normalized to 1MP
            if len(steps) >= 2:
                deltas = [
                    (steps[i][0] - steps[i - 1][0]) / max(1, steps[i][1] - steps[i - 1][1])
                    for i in range(1, len(steps))
                    if steps[i][1] > steps[i - 1][1]
                ]
                if deltas:
                    norm_step = statistics.median(deltas) / scale
                    cur["step"] = round(cur["step"] * (1 - alpha) + norm_step * alpha, 3)

            # Learn pre/post times from node durations
            pre_time = sum(v for k, v in nodes_seen.items() if k not in (N_SAMP, "decode", N_SAVE))
            post_time = sum(v for k, v in nodes_seen.items() if k in ("decode", N_SAVE))
            if pre_time > 0.05:
                cur["pre"] = round(cur["pre"] * (1 - alpha) + pre_time * alpha, 3)
            if post_time > 0.05:
                cur["post"] = round(cur["post"] * (1 - alpha) + (post_time / scale) * alpha, 3)

            cur["runs"] = runs + 1
            self._data[adapter] = cur
            self._save()


class ComfyMonitor(threading.Thread):
    """Stdlib RFC-6455 WebSocket monitor for ComfyUI /ws?clientId=... events."""

    def __init__(self, comfy_url: str, *, client_id: Optional[str] = None) -> None:
        super().__init__(daemon=True, name="comfy-modular-ws-monitor")
        self.comfy_url = comfy_url.rstrip("/")
        self.client_id = client_id or f"comfy-modular-{uuid.uuid4().hex[:8]}"
        self.connected = False
        self._stop_event = threading.Event()
        self._mutex = threading.Lock()
        self._state: Dict[str, Dict[str, Any]] = {}
        self._sock: Optional[socket.socket] = None

    def stop(self) -> None:
        self._stop_event.set()
        sock = self._sock
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._listen_once()
            except Exception:
                pass
            self.connected = False
            self._stop_event.wait(2.0)

    def _listen_once(self) -> None:
        parsed = urllib.parse.urlparse(self.comfy_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        sock = socket.create_connection((host, port), timeout=15)
        if parsed.scheme == "https":
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        self._sock = sock

        ws_path = f"{parsed.path.rstrip('/')}/ws?clientId={self.client_id}"
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        handshake = (
            f"GET {ws_path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        sock.sendall(handshake)

        head = b""
        while b"\r\n\r\n" not in head:
            chunk = sock.recv(1024)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed prematurely")
            head += chunk
        status_line = head.split(b"\r\n", 1)[0]
        if b" 101 " not in status_line:
            raise ConnectionError(f"WebSocket handshake refused: {status_line!r}")

        buf = head.split(b"\r\n\r\n", 1)[1]
        sock.settimeout(5.0)
        self.connected = True

        def read_exact(n: int) -> bytes:
            nonlocal buf
            while len(buf) < n:
                if self._stop_event.is_set():
                    raise ConnectionError("Monitor stopped")
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    continue
                if not chunk:
                    raise ConnectionError("WebSocket closed")
                buf += chunk
            out, buf = buf[:n], buf[n:]
            return out

        while not self._stop_event.is_set():
            b1, b2 = read_exact(2)
            opcode = b1 & 0x0F
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack(">H", read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", read_exact(8))[0]
            mask = read_exact(4) if (b2 & 0x80) else None
            payload = read_exact(length)
            if mask:
                payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))

            if opcode == 8:  # close
                return
            if opcode == 9:  # ping -> masked pong
                pong_mask = os.urandom(4)
                masked = bytes(b ^ pong_mask[i % 4] for i, b in enumerate(payload))
                sock.sendall(bytes([0x8A, 0x80 | len(payload)]) + pong_mask + masked)
            elif opcode == 1:  # text JSON message
                try:
                    self.handle(json.loads(payload.decode("utf-8")))
                except Exception:
                    pass

    def handle(self, msg: Dict[str, Any], *, now: Optional[float] = None) -> None:
        """Process a single decoded ComfyUI WebSocket JSON message."""
        kind = msg.get("type")
        data = msg.get("data") or {}
        pid = data.get("prompt_id")
        if not pid:
            return
        t_now = now if now is not None else time.time()

        with self._mutex:
            st = self._state.setdefault(
                pid,
                {
                    "started": None,
                    "node": None,
                    "node_since": None,
                    "steps": [],
                    "max": 0,
                    "nodes_seen": {},
                    "done": False,
                    "finished": None,
                },
            )
            if kind == "execution_start":
                st["started"] = t_now
            elif kind == "executing":
                node = data.get("node")
                if st["node"] is not None and st["node_since"] is not None:
                    st["nodes_seen"][st["node"]] = t_now - st["node_since"]
                if st["started"] is None:
                    st["started"] = t_now
                st["node"] = node
                st["node_since"] = t_now
                if node is None:
                    st["done"] = True
                    st["finished"] = t_now
            elif kind == "progress":
                if data.get("node") == N_SAMP:
                    st["max"] = int(data.get("max") or 0)
                    val = int(data.get("value") or 0)
                    if not st["steps"] or st["steps"][-1][1] != val:
                        st["steps"].append((t_now, val))
            elif kind in ("execution_success", "execution_error", "execution_interrupted"):
                if st["node"] is not None and st["node_since"] is not None:
                    st["nodes_seen"][st["node"]] = t_now - st["node_since"]
                st["done"] = True
                st["finished"] = t_now

    def snapshot(self, prompt_id: str) -> Optional[Dict[str, Any]]:
        with self._mutex:
            st = self._state.get(prompt_id)
            return copy.deepcopy(st) if st else None


class ComfyClient:
    """Stdlib-only client for driving a Headless ComfyUI instance."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8188",
        *,
        stats_path: Optional[Path] = None,
        enable_ws: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.stats = StatsTracker(stats_path)
        self.enable_ws = enable_ws
        self._monitor: Optional[ComfyMonitor] = None

    def _ensure_monitor(self) -> Optional[ComfyMonitor]:
        if not self.enable_ws:
            return None
        if self._monitor is None or not self._monitor.is_alive():
            self._monitor = ComfyMonitor(self.base_url)
            self._monitor.start()
        return self._monitor

    def close(self) -> None:
        if self._monitor is not None:
            self._monitor.stop()
            self._monitor = None

    def _request_json(
        self,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        *,
        timeout: int = 60,
    ) -> Any:
        url = self.base_url + path
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        else:
            req = urllib.request.Request(url, method="GET")

        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:2000]
            raise ComfyAPIError(f"HTTP {exc.code} on {path}: {body}") from exc
        except Exception as exc:
            raise ComfyAPIError(f"Request failed on {url}: {exc}") from exc

    def system_stats(self, *, timeout: int = 15) -> Dict[str, Any]:
        return self._request_json("/system_stats", timeout=timeout)

    def health_check(self) -> Tuple[bool, str]:
        try:
            info = self.system_stats()
            devices = info.get("devices") or []
            if devices:
                dev = devices[0]
                vram_gb = float(dev.get("vram_total", 0)) / (1024**3)
                return True, f"{dev.get('name', 'GPU')} (VRAM {vram_gb:.1f} GiB)"
            return True, "Connected (no CUDA device reported)"
        except Exception as exc:
            return False, str(exc)

    def upload_image(
        self,
        local_path: str | Path,
        *,
        overwrite: bool = True,
        subfolder: str = "",
        timeout: int = 120,
    ) -> str:
        """Upload an image via multipart/form-data to POST /upload/image."""
        p = Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"Image not found: {p}")

        boundary = f"comfy-modular-{uuid.uuid4().hex}"
        parts: List[bytes] = []

        def add_field(name: str, val: str) -> None:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8")
            )

        add_field("overwrite", "true" if overwrite else "false")
        if subfolder:
            add_field("subfolder", subfolder)

        parts.append(
            (
                f"--{boundary}\r\n"
                f"Content-Disposition: form-data; name=\"image\"; filename=\"{p.name}\"\r\n"
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(p.read_bytes())
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)

        req = urllib.request.Request(
            self.base_url + "/upload/image",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                up = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ComfyAPIError(f"Image upload failed ({exc.code}): {exc.read().decode('utf-8', 'ignore')}") from exc

        sub = up.get("subfolder") or ""
        name = up["name"]
        return f"{sub}/{name}" if sub else name

    def upload_video(
        self,
        local_path: str | Path,
        *,
        overwrite: bool = True,
        subfolder: str = "",
        timeout: int = 300,
    ) -> str:
        """Upload a video (e.g. clay/depth/pose MP4) into ComfyUI input/ via /upload/image."""
        p = Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"Video not found: {p}")
        return self.upload_image(p, overwrite=overwrite, subfolder=subfolder, timeout=timeout)

    def queue_prompt(
        self,
        api_prompt: Dict[str, Dict[str, Any]],
        *,
        client_id: Optional[str] = None,
    ) -> str:
        body: Dict[str, Any] = {"prompt": api_prompt}
        if client_id:
            body["client_id"] = client_id
        res = self._request_json("/prompt", payload=body, timeout=60)
        if "prompt_id" not in res:
            raise ComfyAPIError(f"ComfyUI /prompt did not return prompt_id: {res}")
        return str(res["prompt_id"])

    def history(self, prompt_id: str) -> Dict[str, Any]:
        return self._request_json(f"/history/{urllib.parse.quote(prompt_id)}", timeout=30)

    def free_vram(self, *, unload_models: bool = True, free_memory: bool = True) -> None:
        """Ask ComfyUI to unload cached models and reclaim VRAM between stages."""
        self._request_json(
            "/free",
            payload={"unload_models": unload_models, "free_memory": free_memory},
            timeout=30,
        )

    def download_output(self, file_info: Dict[str, Any], dest_path: Path, *, timeout: int = 300) -> Path:
        query = urllib.parse.urlencode(
            {
                "filename": file_info["filename"],
                "subfolder": file_info.get("subfolder", ""),
                "type": file_info.get("type", "output"),
            }
        )
        url = f"{self.base_url}/view?{query}"
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            dest_path.write_bytes(resp.read())
        return dest_path

    @staticmethod
    def verify_wiring(
        history_entry: Dict[str, Any],
        expected_images: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Inspect ComfyUI's actually-executed prompt graph to ensure LoadImage / dynamic slots stayed wired.

        Inspired by minimax-h3-colab's check_image_wiring() safeguard against silent autogrow drops.
        """
        if not expected_images:
            return []
        prompt_tuple = history_entry.get("prompt") or []
        ran_graph = prompt_tuple[2] if len(prompt_tuple) >= 3 and isinstance(prompt_tuple[2], dict) else {}
        if not ran_graph:
            return ["ComfyUI history did not include executed prompt graph for wiring verification."]

        warnings: List[str] = []
        for item in expected_images:
            node_id = str(item.get("node_id") or "")
            expected_name = str(item.get("comfy_name") or "")
            slot_key = item.get("enc_slot")  # Optional dynamic slot on contracted N_ENC

            if slot_key:
                enc_node = ran_graph.get(N_ENC) or {}
                link = (enc_node.get("inputs") or {}).get(slot_key)
                if not isinstance(link, list) or len(link) != 2:
                    warnings.append(f"Contract node '{N_ENC}' is missing link on dynamic slot '{slot_key}'.")
                    continue
                node_id = str(link[0])

            src = ran_graph.get(node_id) or {}
            if src.get("class_type") != "LoadImage":
                warnings.append(
                    f"Expected LoadImage at node '{node_id}', got '{src.get('class_type')}'."
                )
            elif expected_name and (src.get("inputs") or {}).get("image") != expected_name:
                warnings.append(
                    f"LoadImage '{node_id}' loaded '{(src.get('inputs') or {}).get('image')}' "
                    f"instead of expected '{expected_name}'."
                )
        return warnings

    @staticmethod
    def _extract_error(entry: Dict[str, Any]) -> Optional[str]:
        status = entry.get("status") or {}
        if status.get("status_str") != "error":
            return None
        messages = status.get("messages") or []
        for msg in messages:
            if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error":
                detail = msg[1]
                if isinstance(detail, dict):
                    return (
                        f"Node {detail.get('node_id')} ({detail.get('node_type')}): "
                        f"{detail.get('exception_message', 'execution_error')}"
                    )
        return json.dumps(status, ensure_ascii=False)[:1000]

    @staticmethod
    def _extract_outputs(entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        outputs = entry.get("outputs") or {}
        save_out = outputs.get(N_SAVE) or {}
        files: List[Dict[str, Any]] = []
        for key in ("images", "videos", "gifs", "audio"):
            for item in save_out.get(key) or []:
                if isinstance(item, dict) and item.get("filename"):
                    files.append(item)
        # Fallback: scan any output node if contracted node produced nothing
        if not files:
            for node_out in outputs.values():
                if not isinstance(node_out, dict):
                    continue
                for key in ("images", "videos", "gifs"):
                    for item in node_out.get(key) or []:
                        if isinstance(item, dict) and item.get("filename"):
                            files.append(item)
        return files

    def run_compiled(
        self,
        compiled: CompiledWorkflow,
        *,
        out_dir: Optional[str | Path] = None,
        timeout_sec: float = 1800.0,
        poll_interval: float = 2.0,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        free_after: bool = False,
    ) -> RunResult:
        """Queue a CompiledWorkflow, track live progress/ETA, verify wiring, and fetch outputs."""
        monitor = self._ensure_monitor()
        client_id = monitor.client_id if monitor else None
        prompt_id = self.queue_prompt(compiled.api_prompt, client_id=client_id)

        t0 = time.time()
        entry: Optional[Dict[str, Any]] = None

        while True:
            hist = self.history(prompt_id)
            if prompt_id in hist:
                entry = hist[prompt_id]
                break

            if time.time() - t0 > timeout_sec:
                raise ComfyAPIError(f"Timed out waiting for prompt {prompt_id} after {timeout_sec:.0f}s.")

            if on_progress is not None:
                snap = monitor.snapshot(prompt_id) if monitor else None
                eta_info = self.stats.estimate_eta(compiled.meta, snap)
                eta_info["prompt_id"] = prompt_id
                on_progress(eta_info)

            time.sleep(poll_interval)

        err = self._extract_error(entry)
        if err:
            raise ComfyAPIError(f"ComfyUI execution failed for {prompt_id}: {err}")

        wiring_warnings = self.verify_wiring(entry, compiled.meta.get("expected_images"))
        outputs = self._extract_outputs(entry)

        downloaded: List[Path] = []
        if out_dir is not None:
            out_root = Path(out_dir)
            for item in outputs:
                dest = out_root / item["filename"]
                downloaded.append(self.download_output(item, dest))

        if monitor:
            self.stats.learn(compiled.meta, monitor.snapshot(prompt_id))

        if free_after:
            try:
                self.free_vram()
            except Exception:
                pass

        return RunResult(
            prompt_id=prompt_id,
            outputs=outputs,
            downloaded_paths=downloaded,
            elapsed_sec=round(time.time() - t0, 2),
            wiring_warnings=wiring_warnings,
            meta=copy.deepcopy(compiled.meta),
        )
