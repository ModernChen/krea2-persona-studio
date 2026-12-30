"""Background Google Drive command-queue worker running alongside Gradio Studio in Colab.

Allows Antigravity (or any Drive-connected agent) to dispatch Krea 2 image generation
and clean Colab GPU shutdown jobs while sharing the exact same loaded GPU model with
the manual Gradio WebUI via a shared threading.Lock().
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import threading
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from .infer import Krea2Generator, parse_resolution


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


class DriveAgentWorker:
    """Polls MyDrive/Krea2_AutoPipeline/agent_queue/inbox/ and executes jobs safely on the shared GPU."""

    def __init__(
        self,
        *,
        get_engine_fn: Callable[[str], Krea2Generator],
        gpu_lock: threading.Lock,
        scan_loras_fn: Callable[[], List[Dict[str, str]]],
        queue_root: str = "/content/drive/MyDrive/Krea2_AutoPipeline/agent_queue",
        output_dir: str = "/content/drive/MyDrive/Krea2_AutoPipeline/generated",
        default_model: str = "turbo",
        poll_interval_sec: float = 3.0,
        heartbeat_interval_sec: float = 20.0,
        unload_engine_fn: Optional[Callable[[], None]] = None,
    ) -> None:
        self.get_engine_fn = get_engine_fn
        self.unload_engine_fn = unload_engine_fn
        self.gpu_lock = gpu_lock
        self.scan_loras_fn = scan_loras_fn
        self.queue_root = queue_root
        self.inbox_dir = os.path.join(queue_root, "inbox")
        self.outbox_dir = os.path.join(queue_root, "outbox")
        self.processed_dir = os.path.join(queue_root, "processed")
        self.heartbeat_path = os.path.join(queue_root, "heartbeat.json")
        self.output_dir = output_dir
        self.default_model = default_model
        self.poll_interval_sec = poll_interval_sec
        self.heartbeat_interval_sec = heartbeat_interval_sec

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_heartbeat = 0.0
        self._active_model_label = default_model
        self._gpu_label = self._detect_gpu_label()

    @staticmethod
    def _detect_gpu_label() -> str:
        try:
            import torch

            if torch.cuda.is_available():
                name = torch.cuda.get_device_name(0)
                gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                return f"{name} ({gb:.1f} GB)"
        except Exception:
            pass
        return "Unknown GPU"

    def ensure_dirs(self) -> None:
        for d in (self.queue_root, self.inbox_dir, self.outbox_dir, self.processed_dir, self.output_dir):
            os.makedirs(d, exist_ok=True)

    def write_heartbeat(self, status: str = "online", extra: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {
            "status": status,
            "updated_at": _utc_now_iso(),
            "gpu": self._gpu_label,
            "active_model": self._active_model_label,
            "output_dir": self.output_dir,
            "available_loras": self.scan_loras_fn(),
        }
        if extra:
            payload.update(extra)
        try:
            _atomic_write_json(self.heartbeat_path, payload)
            self._last_heartbeat = time.time()
        except Exception as exc:
            print(f"⚠️ [AgentWorker] 更新 heartbeat 失敗：{exc}", flush=True)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self.ensure_dirs()
        self.write_heartbeat(status="online")
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="krea2-drive-agent-worker", daemon=True)
        self._thread.start()
        print(f"🤖 [AgentWorker] 背景 AI 代操通道已啟動！監聽：{self.inbox_dir}", flush=True)

    def stop(self) -> None:
        self._stop_event.set()
        self.write_heartbeat(status="offline")

    def _trigger_colab_shutdown(self) -> None:
        time.sleep(3.5)
        try:
            from google.colab import runtime  # type: ignore

            print("🛑 [AgentWorker] 正在釋放 Colab GPU（runtime.unassign）...", flush=True)
            runtime.unassign()
        except Exception as exc:
            print(f"ℹ️ [AgentWorker] 非 Colab 環境或釋放失敗（{exc}），結束背景監聽。", flush=True)
            os._exit(0)

    def _process_job_file(self, job_path: str) -> None:
        fname = os.path.basename(job_path)
        job_id = os.path.splitext(fname)[0]
        try:
            with open(job_path, "r", encoding="utf-8") as f:
                job = json.load(f)
        except Exception as exc:
            print(f"⚠️ [AgentWorker] 無法讀取任務檔 {fname}：{exc}", flush=True)
            return

        job_id = str(job.get("id") or job_id)
        action = str(job.get("action") or "generate").strip().lower()
        out_path = os.path.join(self.outbox_dir, f"{job_id}.json")
        print(f"\n📩 [AgentWorker] 收到任務 {job_id} | action={action}", flush=True)

        # Archive inbox file immediately so it won't be re-processed
        try:
            shutil.move(job_path, os.path.join(self.processed_dir, fname))
        except Exception:
            try:
                os.remove(job_path)
            except Exception:
                pass

        if action == "ping" or action == "list_loras":
            loras = self.scan_loras_fn()
            self.write_heartbeat(status="online")
            _atomic_write_json(
                out_path,
                {
                    "id": job_id,
                    "action": action,
                    "status": "done",
                    "completed_at": _utc_now_iso(),
                    "gpu": self._gpu_label,
                    "active_model": self._active_model_label,
                    "output_dir": self.output_dir,
                    "available_loras": loras,
                },
            )
            print(f"✅ [AgentWorker] 任務 {job_id} 已回覆狀態與 LoRA 清單。", flush=True)
            return

        if action == "shutdown":
            self.write_heartbeat(status="shutting_down")
            _atomic_write_json(
                out_path,
                {
                    "id": job_id,
                    "action": "shutdown",
                    "status": "shutting_down",
                    "completed_at": _utc_now_iso(),
                    "message": "已收到關機指令，3 秒後釋放 Colab GPU 停止計費。",
                },
            )
            print("🛑 [AgentWorker] 已回傳關機確認，3 秒後自動中斷 Colab 連線...", flush=True)
            self._stop_event.set()
            threading.Thread(target=self._trigger_colab_shutdown, daemon=True).start()
            return

        if action == "generate":
            prompt = str(job.get("prompt") or "").strip()
            model_key = str(job.get("model") or self.default_model).strip().lower()
            resolution = str(job.get("resolution") or "1024x1024")
            num_images = int(job.get("num_images") or 1)
            lora_path = str(job.get("lora_path") or "").strip()
            lora_weight = float(job.get("lora_weight") if job.get("lora_weight") is not None else 0.95)
            seed = int(job.get("seed") if job.get("seed") is not None else -1)
            steps = job.get("steps")
            guidance_scale = job.get("guidance_scale")
            prefix = str(job.get("prefix") or "agent").strip() or "agent"
            target_dir = str(job.get("output_dir") or self.output_dir).strip() or self.output_dir

            try:
                self.write_heartbeat(status="busy", extra={"current_job": job_id})
                width, height = parse_resolution(resolution)
                with self.gpu_lock:
                    engine = self.get_engine_fn(model_key)
                    self._active_model_label = engine.repo_id
                    engine.set_lora(lora_path, weight=lora_weight)
                    results = engine.generate(
                        prompt=prompt,
                        width=width,
                        height=height,
                        num_images=num_images,
                        steps=int(steps) if steps is not None else None,
                        guidance_scale=float(guidance_scale) if guidance_scale is not None else None,
                        seed=seed,
                        output_dir=target_dir,
                        prefix=prefix,
                    )

                files_meta = [
                    {
                        "filename": os.path.basename(item["path"]) if item.get("path") else "",
                        "path": item.get("path"),
                        "seed": item.get("seed"),
                        "elapsed_sec": item.get("elapsed_sec"),
                    }
                    for item in results
                ]
                _atomic_write_json(
                    out_path,
                    {
                        "id": job_id,
                        "action": "generate",
                        "status": "done",
                        "completed_at": _utc_now_iso(),
                        "model": self._active_model_label,
                        "prompt": prompt,
                        "resolution": f"{width}x{height}",
                        "lora_path": lora_path or None,
                        "lora_weight": lora_weight if lora_path else None,
                        "output_dir": target_dir,
                        "files": files_meta,
                        "error": None,
                    },
                )
                self.write_heartbeat(status="online")
                print(f"✅ [AgentWorker] 任務 {job_id} 生成完成（{len(files_meta)} 張），已存檔至 {target_dir}", flush=True)
            except Exception as exc:
                self.write_heartbeat(status="online")
                _atomic_write_json(
                    out_path,
                    {
                        "id": job_id,
                        "action": "generate",
                        "status": "error",
                        "completed_at": _utc_now_iso(),
                        "error": str(exc),
                        "traceback": traceback.format_exc()[-1500:],
                    },
                )
                print(f"❌ [AgentWorker] 任務 {job_id} 失敗：{exc}", flush=True)
            return

        if action == "train":
            train_cfg_dict = job.get("config") if isinstance(job.get("config"), dict) else {}
            stages_raw = str(job.get("stages") or "preprocess,caption,train,eval")
            try:
                self.write_heartbeat(status="busy", extra={"current_job": job_id, "phase": "training"})
                from .cli import parse_stages, run_pipeline
                from .config import load_config
                from .deps import install_dependencies

                cfg = load_config(overrides=train_cfg_dict)
                stages = parse_stages(stages_raw)
                with self.gpu_lock:
                    if hasattr(self, "unload_engine_fn") and callable(self.unload_engine_fn):
                        self.unload_engine_fn()
                    install_dependencies(cfg)
                    run_pipeline(cfg, stages)

                best_path = os.path.join(cfg.drive_best_dir, f"{cfg.project_name}_BEST.safetensors")
                grid_path = os.path.join(cfg.drive_eval_dir, f"{cfg.project_name}_comparison_grid.jpg")
                _atomic_write_json(
                    out_path,
                    {
                        "id": job_id,
                        "action": "train",
                        "status": "done",
                        "completed_at": _utc_now_iso(),
                        "project_name": cfg.project_name,
                        "trigger_word": cfg.trigger_word,
                        "stages": stages,
                        "best_lora_path": best_path if os.path.exists(best_path) else None,
                        "comparison_grid_path": grid_path if os.path.exists(grid_path) else None,
                        "available_loras": self.scan_loras_fn(),
                        "error": None,
                    },
                )
                self.write_heartbeat(status="online")
                print(f"✅ [AgentWorker] 訓練任務 {job_id} 完成！冠軍 LoRA：{best_path}", flush=True)
            except Exception as exc:
                self.write_heartbeat(status="online")
                _atomic_write_json(
                    out_path,
                    {
                        "id": job_id,
                        "action": "train",
                        "status": "error",
                        "completed_at": _utc_now_iso(),
                        "error": str(exc),
                        "traceback": traceback.format_exc()[-1500:],
                    },
                )
                print(f"❌ [AgentWorker] 訓練任務 {job_id} 失敗：{exc}", flush=True)
            return

        _atomic_write_json(
            out_path,
            {
                "id": job_id,
                "action": action,
                "status": "error",
                "completed_at": _utc_now_iso(),
                "error": f"不支援的 action：{action}",
            },
        )

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                if time.time() - self._last_heartbeat >= self.heartbeat_interval_sec:
                    self.write_heartbeat(status="online")

                pending = sorted(
                    p
                    for p in glob.glob(os.path.join(self.inbox_dir, "*.json"))
                    if not os.path.basename(p).endswith(".tmp")
                )
                for job_path in pending:
                    if self._stop_event.is_set():
                        break
                    self._process_job_file(job_path)
            except Exception as exc:
                print(f"⚠️ [AgentWorker] 輪詢異常：{exc}", flush=True)
            self._stop_event.wait(self.poll_interval_sec)
