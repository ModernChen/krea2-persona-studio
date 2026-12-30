"""Agent-side CLI client using the official `gdrive` plugin CLI to control the Colab Krea 2 worker.

Zero third-party Python dependencies. Includes automatic retry with backoff for transient
Drive API rate-limit errors.

Usage:
  python3 -m pipeline.agent_client init
  python3 -m pipeline.agent_client status
  python3 -m pipeline.agent_client generate --prompt "..." --resolution 896x1152 --num-images 2
  python3 -m pipeline.agent_client shutdown
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

ROOT_FOLDER_NAME = "Krea2_AutoPipeline"


def _run_gdrive(args: List[str], *, retries: int = 5) -> str:
    """Invoke `gdrive` CLI with exponential backoff on transient rate limits."""
    delay = 3.0
    for attempt in range(1, retries + 1):
        proc = subprocess.run(
            ["gdrive", *args],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return proc.stdout
        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        if ("RATE_LIMIT_EXCEEDED" in combined or "rateLimitExceeded" in combined or "429" in combined) and attempt < retries:
            time.sleep(delay)
            delay = min(20.0, delay * 1.7)
            continue
        raise RuntimeError(f"gdrive {' '.join(args)} failed (exit {proc.returncode}): {combined.strip()}")
    raise RuntimeError("gdrive command exhausted retries")


def _extract_items(raw_json: str) -> List[Dict[str, Any]]:
    data = json.loads(raw_json) if raw_json.strip() else []
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("files", "items", "results", "data"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def _find_child(parent_id: Optional[str], name: str, *, folders_only: bool = False) -> Optional[Dict[str, Any]]:
    if parent_id:
        out = _run_gdrive(["readonly", "ls", parent_id, "--max", "200", "--json"])
        items = _extract_items(out)
        matches = [
            it
            for it in items
            if it.get("name") == name
            and (not folders_only or it.get("mimeType") == "application/vnd.google-apps.folder")
        ]
    else:
        out = _run_gdrive(["readonly", "search", "--name-exact", name, "--json"])
        items = _extract_items(out)
        matches = [
            it
            for it in items
            if it.get("name") == name
            and (not folders_only or it.get("mimeType") == "application/vnd.google-apps.folder")
        ]
    if not matches:
        return None
    matches.sort(key=lambda x: str(x.get("modifiedTime") or ""), reverse=True)
    return matches[0]


def _ensure_folder(parent_id: Optional[str], name: str) -> str:
    existing = _find_child(parent_id, name, folders_only=True)
    if existing and existing.get("id"):
        return str(existing["id"])
    cmd = ["mutate", "mkdir", name]
    if parent_id:
        cmd.extend(["--parent", parent_id])
    _run_gdrive(cmd)
    created = _find_child(parent_id, name, folders_only=True)
    if not created or not created.get("id"):
        raise RuntimeError(f"建立資料夾 {name} 後無法取得其 ID。")
    return str(created["id"])


CACHE_PATH = "/tmp/krea2_drive_folders_cache.json"


def _load_cached_folders() -> Optional[Dict[str, str]]:
    if not os.path.exists(CACHE_PATH):
        return None
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if all(data.get(k) for k in ("root_id", "queue_id", "inbox_id", "outbox_id", "generated_id")):
            return data
    except Exception:
        pass
    return None


def _save_cached_folders(folders: Dict[str, str]) -> None:
    try:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(folders, f)
    except Exception:
        pass


def resolve_queue_folders(*, create: bool = False, use_cache: bool = True) -> Dict[str, str]:
    """Return Drive folder IDs for root, agent_queue, inbox, outbox, and generated."""
    if use_cache and not create:
        cached = _load_cached_folders()
        if cached:
            return cached

    if create:
        root_id = _ensure_folder(None, ROOT_FOLDER_NAME)
        queue_id = _ensure_folder(root_id, "agent_queue")
        inbox_id = _ensure_folder(queue_id, "inbox")
        outbox_id = _ensure_folder(queue_id, "outbox")
        generated_id = _ensure_folder(root_id, "generated")
        folders = {
            "root_id": root_id,
            "queue_id": queue_id,
            "inbox_id": inbox_id,
            "outbox_id": outbox_id,
            "generated_id": generated_id,
        }
        _save_cached_folders(folders)
        return folders

    root = _find_child(None, ROOT_FOLDER_NAME, folders_only=True)
    if not root:
        raise RuntimeError(f"Google Drive 找不到 {ROOT_FOLDER_NAME} 資料夾（請先啟動一次 Colab 或執行 init）。")
    root_id = str(root["id"])
    queue = _find_child(root_id, "agent_queue", folders_only=True)
    if not queue:
        raise RuntimeError("找不到 agent_queue 資料夾，請先在 Colab 啟動最新版 Krea 2 Studio。")
    queue_id = str(queue["id"])
    inbox = _find_child(queue_id, "inbox", folders_only=True)
    outbox = _find_child(queue_id, "outbox", folders_only=True)
    gen = _find_child(root_id, "generated", folders_only=True)
    folders = {
        "root_id": root_id,
        "queue_id": queue_id,
        "inbox_id": str(inbox["id"]) if inbox else "",
        "outbox_id": str(outbox["id"]) if outbox else "",
        "generated_id": str(gen["id"]) if gen else "",
    }
    if all(folders.values()):
        _save_cached_folders(folders)
    return folders


def _download_json(file_id: str) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = tf.name
    try:
        _run_gdrive(["readonly", "download", file_id, "--out", tmp_path])
        with open(tmp_path, "r", encoding="utf-8") as f:
            return json.load(f)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def _upload_json(parent_id: str, filename: str, payload: Dict[str, Any]) -> None:
    tmp_dir = tempfile.mkdtemp(prefix="krea2_job_")
    local_path = os.path.join(tmp_dir, filename)
    try:
        with open(local_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        _run_gdrive(["mutate", "upload", local_path, "--parent", parent_id])
    finally:
        if os.path.exists(local_path):
            os.remove(local_path)
        if os.path.exists(tmp_dir):
            os.rmdir(tmp_dir)


def _age_seconds(iso_str: str) -> float:
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
    except Exception:
        return 999999.0


def cmd_init() -> Dict[str, Any]:
    folders = resolve_queue_folders(create=True, use_cache=False)
    return {"ok": True, "folders": folders}


def cmd_status() -> Dict[str, Any]:
    folders = resolve_queue_folders(create=False, use_cache=True)
    hb_file = _find_child(folders["queue_id"], "heartbeat.json", folders_only=False)
    if not hb_file:
        return {
            "online": False,
            "reason": "尚未偵測到 Colab heartbeat.json，請先打開書籤並按 Ctrl+F9 啟動 Krea 2 一鍵啟動器。",
            "folders": folders,
        }
    hb = _download_json(str(hb_file["id"]))
    age = _age_seconds(str(hb.get("updated_at") or ""))
    is_online = hb.get("status") in ("online", "busy") and age <= 120.0
    return {
        "online": is_online,
        "heartbeat_age_sec": round(age, 1),
        "worker": hb,
        "generated_folder_url": (
            f"https://drive.google.com/drive/folders/{folders['generated_id']}" if folders.get("generated_id") else ""
        ),
    }


def dispatch_and_wait(payload: Dict[str, Any], *, wait_sec: int = 180) -> Dict[str, Any]:
    cached = _load_cached_folders()
    folders = cached if cached else resolve_queue_folders(create=True, use_cache=False)
    job_id = str(payload.get("id") or f"job_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}")
    payload["id"] = job_id

    _upload_json(folders["inbox_id"], f"{job_id}.json", payload)

    deadline = time.time() + max(10, int(wait_sec))
    result_name = f"{job_id}.json"
    while time.time() < deadline:
        time.sleep(5.0)
        res_file = _find_child(folders["outbox_id"], result_name, folders_only=False)
        if res_file and res_file.get("id"):
            receipt = _download_json(str(res_file["id"]))
            receipt["generated_folder_url"] = (
                f"https://drive.google.com/drive/folders/{folders['generated_id']}"
                if folders.get("generated_id")
                else ""
            )
            return receipt

    return {
        "id": job_id,
        "status": "timeout",
        "error": f"等待超過 {wait_sec} 秒仍未收到 Colab 回覆，請確認 Colab 分頁是否仍在執行中。",
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m pipeline.agent_client",
        description="Dispatch Krea 2 generation, LoRA training & GPU shutdown jobs to Colab via Google Drive queue",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="Ensure Krea2_AutoPipeline Drive folders exist")
    sub.add_parser("status", help="Check whether Colab worker is online and list available LoRAs")

    p_gen = sub.add_parser("generate", help="Dispatch an image generation job to Colab GPU")
    p_gen.add_argument("--prompt", type=str, required=True)
    p_gen.add_argument("--model", type=str, default="turbo")
    p_gen.add_argument("--resolution", type=str, default="1024x1024")
    p_gen.add_argument("--num-images", type=int, default=2)
    p_gen.add_argument("--lora-path", type=str, default="")
    p_gen.add_argument("--lora-weight", type=float, default=0.95)
    p_gen.add_argument("--seed", type=int, default=-1)
    p_gen.add_argument("--steps", type=int, default=None)
    p_gen.add_argument("--cfg", type=float, default=None)
    p_gen.add_argument("--prefix", type=str, default="agent")
    p_gen.add_argument("--wait", type=int, default=240, help="Max seconds to wait for Colab receipt")

    p_train = sub.add_parser("train", help="Dispatch a Krea-2-Raw LoRA training job to Colab GPU")
    p_train.add_argument("--project", type=str, required=True, help="Project name slug")
    p_train.add_argument("--trigger", type=str, default="k2char", help="Trigger word")
    p_train.add_argument("--subject", type=str, default="woman", choices=["woman", "man", "person"])
    p_train.add_argument("--steps", type=int, default=1500)
    p_train.add_argument("--rank", type=int, default=32, choices=[16, 32, 64])
    p_train.add_argument("--stages", type=str, default="preprocess,caption,train,eval")
    p_train.add_argument("--wait", type=int, default=3600, help="Max seconds to wait for training completion")

    p_comfy = sub.add_parser("comfy-run", help="Dispatch a modular ComfyUI TaskSpec JSON to Colab GPU")
    p_comfy.add_argument("--spec", type=str, required=True, help="Path to TaskSpec JSON file")
    p_comfy.add_argument("--comfy-url", type=str, default="http://127.0.0.1:8188")
    p_comfy.add_argument("--free-after", action="store_true", help="Free ComfyUI VRAM after completion")
    p_comfy.add_argument("--compile-only", action="store_true", help="Compile & validate without running GPU")
    p_comfy.add_argument("--wait", type=int, default=360, help="Max seconds to wait for Colab receipt")

    p_sd = sub.add_parser("shutdown", help="Ask Colab worker to cleanly release GPU (runtime.unassign)")
    p_sd.add_argument("--wait", type=int, default=60)

    args = parser.parse_args(argv)

    if args.command == "init":
        out = cmd_init()
    elif args.command == "status":
        out = cmd_status()
    elif args.command == "generate":
        payload: Dict[str, Any] = {
            "action": "generate",
            "prompt": args.prompt,
            "model": args.model,
            "resolution": args.resolution,
            "num_images": args.num_images,
            "lora_path": args.lora_path,
            "lora_weight": args.lora_weight,
            "seed": args.seed,
            "prefix": args.prefix,
        }
        if args.steps is not None:
            payload["steps"] = args.steps
        if args.cfg is not None:
            payload["guidance_scale"] = args.cfg
        out = dispatch_and_wait(payload, wait_sec=args.wait)
    elif args.command == "train":
        out = dispatch_and_wait(
            {
                "action": "train",
                "stages": args.stages,
                "config": {
                    "project_name": args.project,
                    "trigger_word": args.trigger,
                    "gender_or_subject": args.subject,
                    "train_steps": args.steps,
                    "lora_rank": args.rank,
                },
            },
            wait_sec=args.wait,
        )
    elif args.command == "comfy-run":
        with open(args.spec, "r", encoding="utf-8") as f:
            spec_obj = json.load(f)
        out = dispatch_and_wait(
            {
                "action": "comfy_compile" if args.compile_only else "comfy_run",
                "spec": spec_obj,
                "comfy_url": args.comfy_url,
                "free_after": bool(args.free_after),
                "export_ui_json": True,
            },
            wait_sec=args.wait,
        )
    elif args.command == "shutdown":
        out = dispatch_and_wait({"action": "shutdown"}, wait_sec=args.wait)
    else:
        return 1

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out.get("status") not in ("error", "timeout") else 1


if __name__ == "__main__":
    sys.exit(main())
