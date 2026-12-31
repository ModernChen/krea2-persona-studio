"""Dual-backend Google Drive storage adapter (`gdrive` CLI on Antigravity OR `rclone` on Linux VPS).

Zero third-party Python dependencies. Auto-detects the available backend so the exact same
`pipeline.colab_cli_client` commands work identically on:
  - Antigravity Remote (pre-connected `gdrive` CLI)
  - Standalone Linux VPS / Docker / Discord Agents (standard `rclone` with a configured remote)
  - Local-only mode (`none`: skip Drive backup, keep local files for direct Discord upload)

Environment variables:
  KREA2_DRIVE_BACKEND   : auto | gdrive | rclone | none   (default: auto)
  KREA2_RCLONE_REMOTE   : rclone remote name              (default: gdrive)
  KREA2_DRIVE_ROOT      : top-level Drive folder name     (default: Krea2_AutoPipeline)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

from .agent_client import (
    ROOT_FOLDER_NAME,
    _ensure_folder,
    _extract_items,
    _find_child,
    _run_gdrive,
)

DEFAULT_RCLONE_REMOTE = "gdrive"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def _rclone_remote_exists(rclone_bin: str, remote_name: str) -> bool:
    try:
        proc = subprocess.run(
            [rclone_bin, "listremotes"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return False
        wanted = f"{remote_name.rstrip(':')}:"
        return any(line.strip() == wanted for line in proc.stdout.splitlines())
    except Exception:
        return False


def _gdrive_cli_ready(gdrive_bin: str) -> bool:
    try:
        proc = subprocess.run(
            [gdrive_bin, "auth", "status"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


class DriveStorage:
    """Abstract interface for Krea2_AutoPipeline Google Drive operations."""

    backend_name: str = "none"

    def __init__(self, root_folder: str = ROOT_FOLDER_NAME) -> None:
        self.root_folder = root_folder

    def describe(self) -> Dict[str, Any]:
        return {"backend": self.backend_name, "root_folder": self.root_folder}

    def generated_folder_url(self) -> str:
        return ""

    def list_loras(self) -> List[Dict[str, Any]]:
        return []

    def download_lora(self, item: Dict[str, Any], local_path: str) -> None:
        raise RuntimeError(f"Drive backend '{self.backend_name}' 無法下載 LoRA。")

    def fetch_hf_token(self) -> str:
        return ""

    def upload_generated_file(self, local_path: str) -> str:
        return ""

    def download_input_photos(self, dest_dir: str) -> int:
        raise RuntimeError(f"Drive backend '{self.backend_name}' 無法下載訓練照片。")

    def upload_training_outputs(
        self,
        project: str,
        *,
        config_local: str,
        best_lora_locals: List[str],
        eval_locals: List[str],
    ) -> Dict[str, Any]:
        return {
            "uploaded_best_loras": [],
            "uploaded_eval_files": [],
            "project_folder_url": "",
            "best_lora_folder_url": "",
        }


class NoopDriveBackend(DriveStorage):
    """Graceful no-op backend when Drive sync is disabled or unconfigured."""

    backend_name = "none"


class GdriveCliBackend(DriveStorage):
    """Backend using Antigravity's pre-authenticated `gdrive` CLI."""

    backend_name = "gdrive"

    def _resolve_root(self, *, create: bool = False) -> Dict[str, str]:
        if create:
            root_id = _ensure_folder(None, self.root_folder)
            generated_id = _ensure_folder(root_id, "generated")
            outputs_id = _ensure_folder(root_id, "outputs")
            input_photos_id = _ensure_folder(root_id, "input_photos")
        else:
            root = _find_child(None, self.root_folder, folders_only=True)
            if not root:
                return {"root_id": "", "generated_id": "", "outputs_id": "", "input_photos_id": ""}
            root_id = str(root["id"])
            gen = _find_child(root_id, "generated", folders_only=True)
            out = _find_child(root_id, "outputs", folders_only=True)
            inp = _find_child(root_id, "input_photos", folders_only=True)
            generated_id = str(gen["id"]) if gen else ""
            outputs_id = str(out["id"]) if out else ""
            input_photos_id = str(inp["id"]) if inp else ""

        return {
            "root_id": root_id,
            "generated_id": generated_id,
            "outputs_id": outputs_id,
            "input_photos_id": input_photos_id,
        }

    def generated_folder_url(self) -> str:
        folders = self._resolve_root(create=False)
        gid = folders.get("generated_id")
        return f"https://drive.google.com/drive/folders/{gid}" if gid else ""

    def list_loras(self) -> List[Dict[str, Any]]:
        folders = self._resolve_root(create=False)
        root_id = folders.get("root_id")
        if not root_id:
            return []

        loras: List[Dict[str, Any]] = []
        outputs_id = folders.get("outputs_id")
        if outputs_id:
            projects = _extract_items(_run_gdrive(["readonly", "ls", outputs_id, "--max", "100", "--json"]))
            for proj in projects:
                if proj.get("mimeType") != "application/vnd.google-apps.folder":
                    continue
                proj_name = str(proj.get("name") or "")
                proj_id = str(proj.get("id") or "")
                if not proj_id:
                    continue

                trigger_word = ""
                subject = ""
                cfg_file = _find_child(proj_id, "config.json", folders_only=False)
                if cfg_file and cfg_file.get("id"):
                    try:
                        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
                            tmp_cfg = tf.name
                        try:
                            _run_gdrive(["readonly", "download", str(cfg_file["id"]), "--out", tmp_cfg])
                            with open(tmp_cfg, "r", encoding="utf-8") as f:
                                cfg_data = json.load(f)
                            trigger_word = str(cfg_data.get("trigger_word") or "")
                            subject = str(cfg_data.get("gender_or_subject") or "")
                        finally:
                            if os.path.exists(tmp_cfg):
                                os.remove(tmp_cfg)
                    except Exception:
                        pass

                best_dir = _find_child(proj_id, "BEST_LORA", folders_only=True)
                if best_dir and best_dir.get("id"):
                    files = _extract_items(
                        _run_gdrive(["readonly", "ls", str(best_dir["id"]), "--max", "50", "--json"])
                    )
                    for fitem in files:
                        fname = str(fitem.get("name") or "")
                        if fname.endswith(".safetensors"):
                            loras.append(
                                {
                                    "project": proj_name,
                                    "filename": fname,
                                    "file_id": str(fitem.get("id") or ""),
                                    "size": int(fitem.get("size") or 0),
                                    "trigger_word": trigger_word,
                                    "subject": subject,
                                    "source": f"{self.root_folder}/outputs/{proj_name}/BEST_LORA/{fname}",
                                }
                            )

        loras_dir = _find_child(root_id, "loras", folders_only=True)
        if loras_dir and loras_dir.get("id"):
            files = _extract_items(
                _run_gdrive(["readonly", "ls", str(loras_dir["id"]), "--max", "100", "--json"])
            )
            for fitem in files:
                fname = str(fitem.get("name") or "")
                if fname.endswith(".safetensors"):
                    loras.append(
                        {
                            "project": os.path.splitext(fname)[0],
                            "filename": fname,
                            "file_id": str(fitem.get("id") or ""),
                            "size": int(fitem.get("size") or 0),
                            "trigger_word": "",
                            "subject": "",
                            "source": f"{self.root_folder}/loras/{fname}",
                        }
                    )
        return loras

    def download_lora(self, item: Dict[str, Any], local_path: str) -> None:
        _run_gdrive(["readonly", "download", str(item["file_id"]), "--out", local_path])

    def fetch_hf_token(self) -> str:
        folders = self._resolve_root(create=False)
        root_id = folders.get("root_id")
        if not root_id:
            return ""
        tok_file = _find_child(root_id, ".hf_token", folders_only=False)
        if not tok_file or not tok_file.get("id"):
            return ""
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tmp_path = tf.name
        try:
            _run_gdrive(["readonly", "download", str(tok_file["id"]), "--out", tmp_path])
            return open(tmp_path, "r", encoding="utf-8").read().strip()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def upload_generated_file(self, local_path: str) -> str:
        folders = self._resolve_root(create=True)
        gid = folders["generated_id"]
        _run_gdrive(["mutate", "upload", local_path, "--parent", gid])
        return f"https://drive.google.com/drive/folders/{gid}"

    def download_input_photos(self, dest_dir: str) -> int:
        os.makedirs(dest_dir, exist_ok=True)
        folders = self._resolve_root(create=False)
        inp_id = folders.get("input_photos_id")
        if not inp_id:
            raise RuntimeError(f"Google Drive 找不到 {self.root_folder}/input_photos 資料夾。")
        items = _extract_items(_run_gdrive(["readonly", "ls", inp_id, "--max", "200", "--json"]))
        downloaded = 0
        for it in items:
            fname = str(it.get("name") or "")
            if fname.lower().endswith(IMG_EXTS) and it.get("id"):
                _run_gdrive(["readonly", "download", str(it["id"]), "--out", os.path.join(dest_dir, fname)])
                downloaded += 1
        return downloaded

    def upload_training_outputs(
        self,
        project: str,
        *,
        config_local: str,
        best_lora_locals: List[str],
        eval_locals: List[str],
    ) -> Dict[str, Any]:
        folders = self._resolve_root(create=True)
        proj_id = _ensure_folder(folders["outputs_id"], project)
        best_id = _ensure_folder(proj_id, "BEST_LORA")
        eval_id = _ensure_folder(proj_id, "turbo_eval")
        if config_local and os.path.isfile(config_local):
            _run_gdrive(["mutate", "upload", config_local, "--parent", proj_id])

        uploaded_loras: List[str] = []
        for path in best_lora_locals:
            _run_gdrive(["mutate", "upload", path, "--parent", best_id])
            uploaded_loras.append(os.path.basename(path))

        uploaded_eval: List[str] = []
        for path in eval_locals:
            _run_gdrive(["mutate", "upload", path, "--parent", eval_id])
            uploaded_eval.append(os.path.basename(path))

        return {
            "uploaded_best_loras": uploaded_loras,
            "uploaded_eval_files": uploaded_eval,
            "project_folder_url": f"https://drive.google.com/drive/folders/{proj_id}",
            "best_lora_folder_url": f"https://drive.google.com/drive/folders/{best_id}",
        }


class RcloneBackend(DriveStorage):
    """Backend using standard Linux `rclone` (ideal for standalone Linux VPS / Docker)."""

    backend_name = "rclone"

    def __init__(
        self,
        remote: str = DEFAULT_RCLONE_REMOTE,
        root_folder: str = ROOT_FOLDER_NAME,
        rclone_bin: Optional[str] = None,
    ) -> None:
        super().__init__(root_folder=root_folder)
        self.remote = remote.rstrip(":")
        self.rclone_bin = rclone_bin or shutil.which("rclone") or "rclone"

    def describe(self) -> Dict[str, Any]:
        return {
            "backend": self.backend_name,
            "remote": self.remote,
            "root_folder": self.root_folder,
        }

    def _rpath(self, *parts: str) -> str:
        rel = "/".join(p.strip("/") for p in (self.root_folder, *parts) if p and p.strip("/"))
        return f"{self.remote}:{rel}"

    def _run(self, args: List[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            [self.rclone_bin, *args],
            capture_output=True,
            text=True,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"rclone {' '.join(args)} failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
            )
        return proc

    def _lsjson(self, remote_path: str) -> List[Dict[str, Any]]:
        proc = self._run(["lsjson", remote_path], check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        try:
            data = json.loads(proc.stdout)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def generated_folder_url(self) -> str:
        proc = self._run(["link", self._rpath("generated")], check=False)
        if proc.returncode == 0 and proc.stdout.strip().startswith("http"):
            return proc.stdout.strip()
        return self._rpath("generated")

    def list_loras(self) -> List[Dict[str, Any]]:
        loras: List[Dict[str, Any]] = []

        # 1. Scan outputs/<project>/BEST_LORA/*.safetensors
        for proj in self._lsjson(self._rpath("outputs")):
            if not proj.get("IsDir"):
                continue
            proj_name = str(proj.get("Name") or "")
            if not proj_name:
                continue

            trigger_word = ""
            subject = ""
            cfg_proc = self._run(["cat", self._rpath("outputs", proj_name, "config.json")], check=False)
            if cfg_proc.returncode == 0 and cfg_proc.stdout.strip():
                try:
                    cfg_data = json.loads(cfg_proc.stdout)
                    trigger_word = str(cfg_data.get("trigger_word") or "")
                    subject = str(cfg_data.get("gender_or_subject") or "")
                except Exception:
                    pass

            for fitem in self._lsjson(self._rpath("outputs", proj_name, "BEST_LORA")):
                if fitem.get("IsDir"):
                    continue
                fname = str(fitem.get("Name") or "")
                if fname.endswith(".safetensors"):
                    rsrc = self._rpath("outputs", proj_name, "BEST_LORA", fname)
                    loras.append(
                        {
                            "project": proj_name,
                            "filename": fname,
                            "file_id": str(fitem.get("ID") or f"{proj_name}_{fname}"),
                            "rclone_path": rsrc,
                            "size": int(fitem.get("Size") or 0),
                            "trigger_word": trigger_word,
                            "subject": subject,
                            "source": f"{self.root_folder}/outputs/{proj_name}/BEST_LORA/{fname}",
                        }
                    )

        # 2. Scan loras/*.safetensors
        for fitem in self._lsjson(self._rpath("loras")):
            if fitem.get("IsDir"):
                continue
            fname = str(fitem.get("Name") or "")
            if fname.endswith(".safetensors"):
                rsrc = self._rpath("loras", fname)
                loras.append(
                    {
                        "project": os.path.splitext(fname)[0],
                        "filename": fname,
                        "file_id": str(fitem.get("ID") or fname),
                        "rclone_path": rsrc,
                        "size": int(fitem.get("Size") or 0),
                        "trigger_word": "",
                        "subject": "",
                        "source": f"{self.root_folder}/loras/{fname}",
                    }
                )

        return loras

    def download_lora(self, item: Dict[str, Any], local_path: str) -> None:
        rsrc = item.get("rclone_path") or f"{self.remote}:{item['source']}"
        self._run(["copyto", rsrc, local_path])

    def fetch_hf_token(self) -> str:
        proc = self._run(["cat", self._rpath(".hf_token")], check=False)
        if proc.returncode == 0:
            return proc.stdout.strip()
        return ""

    def upload_generated_file(self, local_path: str) -> str:
        fname = os.path.basename(local_path)
        self._run(["copyto", local_path, self._rpath("generated", fname)])
        return self._rpath("generated")

    def download_input_photos(self, dest_dir: str) -> int:
        os.makedirs(dest_dir, exist_ok=True)
        self._run(["copy", self._rpath("input_photos"), dest_dir])
        return sum(
            1
            for f in os.listdir(dest_dir)
            if os.path.isfile(os.path.join(dest_dir, f)) and f.lower().endswith(IMG_EXTS)
        )

    def upload_training_outputs(
        self,
        project: str,
        *,
        config_local: str,
        best_lora_locals: List[str],
        eval_locals: List[str],
    ) -> Dict[str, Any]:
        if config_local and os.path.isfile(config_local):
            self._run(["copyto", config_local, self._rpath("outputs", project, "config.json")])

        uploaded_loras: List[str] = []
        for path in best_lora_locals:
            fname = os.path.basename(path)
            self._run(["copyto", path, self._rpath("outputs", project, "BEST_LORA", fname)])
            uploaded_loras.append(fname)

        uploaded_eval: List[str] = []
        for path in eval_locals:
            fname = os.path.basename(path)
            self._run(["copyto", path, self._rpath("outputs", project, "turbo_eval", fname)])
            uploaded_eval.append(fname)

        return {
            "uploaded_best_loras": uploaded_loras,
            "uploaded_eval_files": uploaded_eval,
            "project_folder_url": self._rpath("outputs", project),
            "best_lora_folder_url": self._rpath("outputs", project, "BEST_LORA"),
        }


def get_drive_storage(
    backend: Optional[str] = None,
    *,
    rclone_remote: Optional[str] = None,
    root_folder: Optional[str] = None,
) -> DriveStorage:
    """Resolve Drive storage backend (`auto` -> `gdrive` CLI -> `rclone` -> `none`)."""
    choice = (backend or os.environ.get("KREA2_DRIVE_BACKEND") or "auto").strip().lower()
    remote = (rclone_remote or os.environ.get("KREA2_RCLONE_REMOTE") or DEFAULT_RCLONE_REMOTE).strip()
    root = (root_folder or os.environ.get("KREA2_DRIVE_ROOT") or ROOT_FOLDER_NAME).strip()

    if choice == "none":
        return NoopDriveBackend(root_folder=root)
    if choice == "gdrive":
        return GdriveCliBackend(root_folder=root)
    if choice == "rclone":
        return RcloneBackend(remote=remote, root_folder=root)
    if choice != "auto":
        raise ValueError(f"不支援的 Drive 後端：{choice!r}（可用：auto | gdrive | rclone | none）")

    gdrive_bin = shutil.which("gdrive")
    if gdrive_bin and _gdrive_cli_ready(gdrive_bin):
        return GdriveCliBackend(root_folder=root)

    rclone_bin = shutil.which("rclone")
    if rclone_bin and _rclone_remote_exists(rclone_bin, remote):
        return RcloneBackend(remote=remote, root_folder=root, rclone_bin=rclone_bin)

    return NoopDriveBackend(root_folder=root)
