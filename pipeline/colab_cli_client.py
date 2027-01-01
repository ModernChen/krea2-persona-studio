"""Zero-browser Google Colab GPU controller powered by official `google-colab-cli` + `gdrive` CLI.

Enables phone / remote-agent / headless operation of Krea 2 image generation and LoRA training
without opening the Colab web UI or clicking `drive.mount()`:

- Automatically provisions (`colab new --gpu L4|A100`), reuses warm Jupyter kernels (keeping
  loaded Krea 2 models in VRAM across consecutive prompts), and cleanly terminates runtimes
  (`colab stop`) to avoid wasting Compute Units.
- Bridges Google Drive (`Krea2_AutoPipeline/`) and the Colab VM via `gdrive` + chunked
  `colab upload` / `colab download` (handling large 200MB+ LoRA `.safetensors` safely with
  SHA-256 verification).
- Keeps `HF_TOKEN` out of command arguments and Colab CLI history by transferring it via a
  mode-0600 file to `/content/.hf_token`.

Usage:
  python3 -m pipeline.colab_cli_client status
  python3 -m pipeline.colab_cli_client list-loras
  python3 -m pipeline.colab_cli_client up --gpu L4 --session krea2
  python3 -m pipeline.colab_cli_client generate --prompt "..." --gpu L4 --resolution 896x1152 --num-images 2
  python3 -m pipeline.colab_cli_client train --project anna_v1 --trigger annk2 --gpu A100 --auto-stop
  python3 -m pipeline.colab_cli_client stop --session krea2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .agent_client import (
    ROOT_FOLDER_NAME,
    _ensure_folder,
    _extract_items,
    _find_child,
    _run_gdrive,
)
from .drive_storage import DriveStorage, get_drive_storage

DEFAULT_SESSION = "krea2"
DEFAULT_REPO_URL = "https://github.com/ModernChen/krea2-persona-studio.git"
VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")
CHUNK_THRESHOLD_BYTES = 20 * 1024 * 1024  # 20 MiB
CHUNK_SIZE_BYTES = 16 * 1024 * 1024       # 16 MiB
LORA_CACHE_DIR = "/tmp/krea2_lora_cache"
OAUTH_STATE_PATH = os.path.expanduser("~/.config/colab-cli/oauth_pending.json")
LEGACY_TOKEN_PATH = os.path.expanduser("~/.config/colab-cli/token.json")
PUBLIC_API_PROJECT_PATH = os.path.expanduser("~/.config/colab-cli/public_api_project")
WATCHDOG_STATE_DIR = os.path.expanduser("~/.config/krea2-colab")

_RESULT_PREFIX = "__KREA2_RESULT__:"
_BOOTSTRAP_PREFIX = "__KREA2_BOOTSTRAP__:"
_PROBE_PREFIX = "__KREA2_PROBE__:"


def resolve_colab_gcp_project(explicit: Optional[str] = None) -> str:
    """Resolve optional Google Cloud quota project ID for Colab Public API (`/v1beta/runtimes`)."""
    for val in (explicit, os.environ.get("COLAB_GCP_PROJECT")):
        cleaned = (val or "").strip()
        if cleaned:
            return cleaned
    if os.path.isfile(PUBLIC_API_PROJECT_PATH):
        try:
            with open(PUBLIC_API_PROJECT_PATH, "r", encoding="utf-8") as f:
                saved = f.read().strip()
            if saved:
                return saved
        except OSError:
            pass
    return ""


def save_colab_gcp_project(project_id: str) -> str:
    """Persist verified Google Cloud quota project ID (mode 0600) for zero-browser L4/G4/A100 Public API runs."""
    cleaned = (project_id or "").strip()
    if not cleaned:
        raise ValueError("project_id 不可為空。")
    os.makedirs(os.path.dirname(PUBLIC_API_PROJECT_PATH), exist_ok=True)
    with open(PUBLIC_API_PROJECT_PATH, "w", encoding="utf-8") as f:
        f.write(cleaned + "\n")
    os.chmod(PUBLIC_API_PROJECT_PATH, 0o600)
    return cleaned


def ensure_colab_token_from_env() -> bool:
    """Materialize `~/.config/colab-cli/token.json` (0600) from `COLAB_OAUTH_TOKEN_JSON` if set."""
    raw = (os.environ.get("COLAB_OAUTH_TOKEN_JSON") or "").strip()
    if not raw or os.path.isfile(LEGACY_TOKEN_PATH):
        return False
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("COLAB_OAUTH_TOKEN_JSON 必須是合法的 JSON 物件。")
    os.makedirs(os.path.dirname(LEGACY_TOKEN_PATH), exist_ok=True)
    with open(LEGACY_TOKEN_PATH, "w", encoding="utf-8") as f:
        json.dump(parsed, f)
    os.chmod(LEGACY_TOKEN_PATH, 0o600)
    return True


def _activity_path(session: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", session)
    return os.path.join(WATCHDOG_STATE_DIR, f"activity_{safe}.json")


def _watchdog_pid_path(session: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", session)
    return os.path.join(WATCHDOG_STATE_DIR, f"watchdog_{safe}.pid")


def _default_idle_stop_minutes() -> int:
    raw = (os.environ.get("KREA2_IDLE_STOP_MINUTES") or "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def cancel_idle_watchdog(session: str) -> bool:
    """Terminate any armed idle-stop watchdog for `session`."""
    pid_path = _watchdog_pid_path(session)
    act_path = _activity_path(session)
    stopped = False
    if os.path.isfile(pid_path):
        try:
            pid = int(open(pid_path, "r", encoding="utf-8").read().strip())
            if pid > 0 and pid != os.getpid():
                os.kill(pid, 15)
                stopped = True
        except Exception:
            pass
        try:
            os.remove(pid_path)
        except OSError:
            pass
    if os.path.isfile(act_path):
        try:
            os.remove(act_path)
        except OSError:
            pass
    return stopped


def arm_idle_watchdog(session: str, minutes: int) -> Dict[str, Any]:
    """Record activity timestamp and arm a detached idle-stop watchdog for `session`."""
    if minutes <= 0:
        return {"armed": False, "idle_stop_minutes": 0}
    os.makedirs(WATCHDOG_STATE_DIR, exist_ok=True)
    cancel_idle_watchdog(session)
    now = time.time()
    with open(_activity_path(session), "w", encoding="utf-8") as f:
        json.dump({"session": session, "updated_at": now, "idle_minutes": int(minutes)}, f)

    log_path = os.path.join(WATCHDOG_STATE_DIR, f"watchdog_{re.sub(r'[^a-zA-Z0-9_.-]+', '_', session)}.log")
    with open(log_path, "a", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "pipeline.colab_cli_client",
                "_watchdog",
                "-s",
                session,
                "--minutes",
                str(int(minutes)),
                "--expected-ts",
                f"{now:.6f}",
            ],
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=logf,
            start_new_session=True,
        )
    with open(_watchdog_pid_path(session), "w", encoding="utf-8") as f:
        f.write(str(proc.pid))
    return {"armed": True, "idle_stop_minutes": int(minutes), "watchdog_pid": proc.pid}


def _run_idle_watchdog(session: str, minutes: int, expected_ts: float) -> Dict[str, Any]:
    """Sleep `minutes` minutes and stop `session` if no newer activity occurred."""
    time.sleep(max(1, int(minutes)) * 60)
    act_path = _activity_path(session)
    if not os.path.isfile(act_path):
        return {"action": "skipped", "reason": "cancelled"}
    try:
        with open(act_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {"action": "skipped", "reason": "unreadable_activity"}
    if float(data.get("updated_at") or 0.0) > expected_ts + 0.01:
        return {"action": "skipped", "reason": "superseded_by_newer_activity"}
    return cmd_stop(session=session)


def find_colab_bin() -> str:
    """Locate the `colab` CLI executable."""
    override = (os.environ.get("COLAB_CLI_BIN") or "").strip()
    if override and os.path.isfile(override):
        return override
    on_path = shutil.which("colab")
    if on_path:
        return on_path
    local_bin = os.path.expanduser("~/.local/bin/colab")
    if os.path.isfile(local_bin):
        return local_bin
    raise FileNotFoundError(
        "找不到 `colab` 指令！請先安裝：uv tool install google-colab-cli"
    )


def find_colab_python() -> str:
    """Locate the Python interpreter belonging to the `google-colab-cli` installation."""
    uv_py = os.path.expanduser("~/.local/share/uv/tools/google-colab-cli/bin/python")
    if os.path.isfile(uv_py):
        return uv_py
    try:
        colab_bin = find_colab_bin()
        sibling = os.path.join(os.path.dirname(os.path.realpath(colab_bin)), "python")
        if os.path.isfile(sibling):
            return sibling
    except FileNotFoundError:
        pass
    return sys.executable


def _strip_keyring_warnings(text: str) -> str:
    """Remove repetitive headless-Linux keyring warnings from colab CLI output."""
    lines: List[str] = []
    for line in (text or "").splitlines():
        if line.startswith("Warning: Could not read the OAuth token from the OS keyring"):
            continue
        if line.startswith("Warning: Could not save the OAuth token to the OS keyring"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def normalize_gpu(gpu: Optional[str]) -> Optional[str]:
    """Validate and normalize `--gpu` value (None / 'cpu' / 'none' -> CPU runtime)."""
    if gpu is None:
        return None
    cleaned = gpu.strip().upper()
    if cleaned in ("", "NONE", "CPU"):
        return None
    if cleaned not in VALID_GPUS:
        raise ValueError(
            f"不支援的 GPU 型號：{gpu!r}。支援清單：{', '.join(VALID_GPUS)}（或留空／CPU）"
        )
    return cleaned


def run_colab(
    args: List[str],
    *,
    stdin_text: Optional[str] = None,
    check: bool = True,
    timeout: Optional[int] = None,
    extra_env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a `colab` CLI command and return the CompletedProcess."""
    ensure_colab_token_from_env()
    colab_bin = find_colab_bin()
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [colab_bin, *args],
        input=stdin_text,
        stdin=subprocess.DEVNULL if stdin_text is None else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if check and proc.returncode != 0:
        err = _strip_keyring_warnings(proc.stderr)
        out = _strip_keyring_warnings(proc.stdout)
        detail = "\n".join(p for p in (err, out) if p).strip()
        raise RuntimeError(
            f"colab {' '.join(args)} 執行失敗 (exit {proc.returncode}): {detail}"
        )
    return proc


def _extract_marked_json(stdout: str, prefix: str) -> Dict[str, Any]:
    """Extract the last JSON object printed after `prefix` in stdout."""
    for line in reversed((stdout or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith(prefix):
            raw = stripped[len(prefix):].strip()
            return json.loads(raw)
    raise RuntimeError(
        f"無法從 Colab 輸出解析 {prefix} 標記。原始輸出尾端：\n{(stdout or '')[-1200:]}"
    )


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Auth & status inspection
# ---------------------------------------------------------------------------


def parse_whoami(output: str) -> Dict[str, Any]:
    cleaned = _strip_keyring_warnings(output)
    info: Dict[str, Any] = {"authenticated": False, "email": "", "expires_in": "", "scopes": []}
    for line in cleaned.splitlines():
        s = line.strip()
        if s.startswith("Email:"):
            info["email"] = s.split(":", 1)[1].strip()
            info["authenticated"] = bool(info["email"])
        elif s.startswith("Expires in:"):
            info["expires_in"] = s.split(":", 1)[1].strip()
        elif s.startswith("- "):
            info["scopes"].append(s[2:].strip())
    return info


def parse_usage(output: str) -> Dict[str, Any]:
    cleaned = _strip_keyring_warnings(output)
    res: Dict[str, Any] = {
        "balance_cu": None,
        "usage_rate_per_hr": None,
        "active_assignments": 0,
        "raw": cleaned,
    }
    m_bal = re.search(r"Current balance:\s*([0-9.]+)", cleaned)
    if m_bal:
        res["balance_cu"] = float(m_bal.group(1))
    m_rate = re.search(r"Usage rate:\s*([0-9.]+)", cleaned)
    if m_rate:
        res["usage_rate_per_hr"] = float(m_rate.group(1))
    m_act = re.search(r"Active assignments:\s*(\d+)", cleaned)
    if m_act:
        res["active_assignments"] = int(m_act.group(1))
    return res


def parse_sessions(output: str) -> List[Dict[str, str]]:
    """Parse `colab sessions` tabular/line output into structured entries."""
    cleaned = _strip_keyring_warnings(output)
    if not cleaned or "No active sessions" in cleaned:
        return []
    entries: List[Dict[str, str]] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[colab]") or line.startswith("---") or line.startswith("==="):
            continue
        # Skip table headers like "Session  Hardware  Endpoint" or box borders
        if set(line) <= set("─│┌┐└┘├┤┬┴┼-+|= "):
            continue
        lower = line.lower()
        if ("session" in lower or "name" in lower) and ("endpoint" in lower or "hardware" in lower or "accelerator" in lower):
            continue
        # Strip rich table vertical bars if present
        if "│" in line:
            cols = [c.strip() for c in line.strip("│ ").split("│") if c.strip()]
        else:
            cols = re.split(r"\s{2,}", line)
        if not cols:
            continue
        name = cols[0].lstrip("* ").strip()
        if not name or name.startswith("Active sessions"):
            continue
        entries.append(
            {
                "name": name,
                "raw": line,
                "columns": " | ".join(cols),
            }
        )
    return entries


_ORPHAN_ENDPOINT_PREFIX_RE = re.compile(r"\[\?\]\s+((?:gpu|tpu|cpu|m)-[A-Za-z0-9_.-]+)")
_ORPHAN_ENDPOINT_ANYWHERE_RE = re.compile(r"\b((?:gpu|tpu|cpu|m)-[A-Za-z0-9_.-]{3,})\b")
_ORPHAN_ENDPOINT_GENERIC_RE = re.compile(r"\[\?\]\s+([A-Za-z0-9][A-Za-z0-9_.-]{5,})")
_ORPHAN_IGNORED_TOKENS = {"hardware", "standard", "high-ram", "variant", "endpoint", "session"}


def extract_orphan_endpoints(output: str) -> List[str]:
    """Extract untracked `[?]` orphan runtime endpoint IDs from `colab sessions` output.

    Supports both 0.8.x single-line format:
      `[?] gpu-g4-s-abc123 | Hardware: G4 | Shape: Standard | Variant: GPU`
    and tabular/box-drawn formats:
      `│ [?] │ L4 │ gpu-l4-s-abc123 │`
    """
    cleaned = _strip_keyring_warnings(output)
    if not cleaned or "[?]" not in cleaned:
        return []
    endpoints: List[str] = []
    seen = set()
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if "[?]" not in line:
            continue
        candidate = ""
        m = _ORPHAN_ENDPOINT_PREFIX_RE.search(line)
        if m:
            candidate = m.group(1)
        else:
            m2 = _ORPHAN_ENDPOINT_ANYWHERE_RE.search(line)
            if m2:
                candidate = m2.group(1)
            else:
                m3 = _ORPHAN_ENDPOINT_GENERIC_RE.search(line)
                if m3 and m3.group(1).lower() not in _ORPHAN_IGNORED_TOKENS:
                    candidate = m3.group(1)
        if candidate and candidate not in seen:
            seen.add(candidate)
            endpoints.append(candidate)
    return endpoints


def stop_orphan_endpoints(endpoints: List[str]) -> List[str]:
    """Terminate untracked `[?]` orphan endpoints via `colab stop -s <endpoint>`."""
    stopped: List[str] = []
    for ep in endpoints:
        if not ep:
            continue
        proc = run_colab(["stop", "-s", ep], check=False)
        if proc.returncode == 0:
            stopped.append(ep)
    return stopped


def get_local_sessions_json() -> Dict[str, Any]:
    path = os.path.expanduser("~/.config/colab-cli/sessions.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def is_session_active(session: str) -> bool:
    """Sync with Colab backend via `colab sessions` and check if `session` is live."""
    proc = run_colab(["sessions"], check=False)
    if proc.returncode != 0:
        return False
    # `colab sessions` auto-prunes stale entries in ~/.config/colab-cli/sessions.json
    local_sessions = get_local_sessions_json()
    if session in local_sessions:
        return True
    parsed = parse_sessions(proc.stdout)
    return any(item.get("name") == session for item in parsed)


# ---------------------------------------------------------------------------
# Drive helpers (LoRAs, HF_TOKEN, output folders)
# ---------------------------------------------------------------------------


def resolve_drive_root(*, create: bool = False) -> Dict[str, str]:
    """Return Drive IDs for Krea2_AutoPipeline and key subfolders."""
    if create:
        root_id = _ensure_folder(None, ROOT_FOLDER_NAME)
        generated_id = _ensure_folder(root_id, "generated")
        outputs_id = _ensure_folder(root_id, "outputs")
        input_photos_id = _ensure_folder(root_id, "input_photos")
    else:
        root = _find_child(None, ROOT_FOLDER_NAME, folders_only=True)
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
        "generated_folder_url": (
            f"https://drive.google.com/drive/folders/{generated_id}" if generated_id else ""
        ),
    }


def list_drive_loras() -> List[Dict[str, Any]]:
    """Discover trained LoRA `.safetensors` files stored in Google Drive (works even when Colab is offline)."""
    folders = resolve_drive_root(create=False)
    root_id = folders.get("root_id")
    if not root_id:
        return []

    loras: List[Dict[str, Any]] = []

    # 1. Scan Krea2_AutoPipeline/outputs/<project>/BEST_LORA/*.safetensors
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
                                "source": f"{ROOT_FOLDER_NAME}/outputs/{proj_name}/BEST_LORA/{fname}",
                            }
                        )

    # 2. Scan optional Krea2_AutoPipeline/loras/*.safetensors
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
                        "source": f"{ROOT_FOLDER_NAME}/loras/{fname}",
                    }
                )

    return loras


def resolve_hf_token(explicit: str = "", *, storage: Optional[DriveStorage] = None) -> str:
    """Resolve Hugging Face token from explicit arg -> env -> local cache -> Drive `.hf_token`."""
    candidates = [
        (explicit or "").strip(),
        (os.environ.get("HF_TOKEN") or "").strip(),
        (os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip(),
    ]
    # Prefer well-formed Hugging Face access tokens (`hf_...`) if multiple env vars exist
    for val in candidates:
        if val.startswith("hf_"):
            return val
    for val in candidates:
        if val:
            return val

    local_cache = os.path.expanduser("~/.cache/huggingface/token")
    if os.path.isfile(local_cache):
        try:
            val = open(local_cache, "r", encoding="utf-8").read().strip()
            if val:
                return val
        except Exception:
            pass

    # Fallback: private cache stored by Krea2_Colab_Inference.ipynb in Krea2_AutoPipeline/.hf_token
    try:
        drv = storage or get_drive_storage()
        val = drv.fetch_hf_token().strip()
        if val:
            return val
    except Exception:
        pass

    return ""


# ---------------------------------------------------------------------------
# Remote Colab exec & chunk-safe file transfer
# ---------------------------------------------------------------------------


def colab_exec_python(
    session: str,
    code: str,
    *,
    timeout: int = 300,
    wall_timeout: Optional[int] = None,
) -> str:
    """Execute Python code on the Colab kernel using a temp `.py` file with idle and optional wall timeouts."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", encoding="utf-8", delete=False) as tf:
        tf.write(code)
        script_path = tf.name
    try:
        effective_timeout = 300 if timeout == 0 else timeout
        proc = run_colab(
            ["exec", "-s", session, "--timeout", str(effective_timeout), "-f", script_path],
            check=True,
            timeout=wall_timeout,
        )
        return proc.stdout
    finally:
        if os.path.exists(script_path):
            os.remove(script_path)


def upload_file_to_colab(session: str, local_path: str, remote_path: str) -> Dict[str, Any]:
    """Upload a local file to Colab VM, automatically chunking large files (>20 MiB) with SHA-256 verification."""
    if not os.path.isfile(local_path):
        raise FileNotFoundError(f"找不到本機檔案：{local_path}")

    size = os.path.getsize(local_path)
    expected_sha = _sha256_file(local_path)
    remote_dir = os.path.dirname(remote_path) or "/content"

    # Check if remote file already exists with identical size & sha256 (avoids re-uploading 200MB LoRA!)
    probe_code = f"""
import hashlib, json, os
p = {remote_path!r}
os.makedirs({remote_dir!r}, exist_ok=True)
info = {{"exists": False}}
if os.path.isfile(p) and os.path.getsize(p) == {size}:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    info = {{"exists": True, "size": os.path.getsize(p), "sha256": h.hexdigest()}}
print({_PROBE_PREFIX!r} + json.dumps(info))
"""
    probe = _extract_marked_json(colab_exec_python(session, probe_code), _PROBE_PREFIX)
    if probe.get("exists") and probe.get("sha256") == expected_sha:
        return {"remote_path": remote_path, "size": size, "skipped": True, "chunked": False}

    if size <= CHUNK_THRESHOLD_BYTES:
        run_colab(["upload", "-s", session, local_path, remote_path], check=True)
        return {"remote_path": remote_path, "size": size, "skipped": False, "chunked": False}

    # Chunked upload for large LoRA weights / datasets
    transfer_id = uuid.uuid4().hex[:10]
    remote_chunk_dir = f"/content/.krea2_chunks/{transfer_id}"
    colab_exec_python(
        session,
        f"import os; os.makedirs({remote_chunk_dir!r}, exist_ok=True); os.makedirs({remote_dir!r}, exist_ok=True)",
    )

    tmp_dir = tempfile.mkdtemp(prefix="krea2_up_")
    part_names: List[str] = []
    try:
        with open(local_path, "rb") as src:
            idx = 0
            while True:
                data = src.read(CHUNK_SIZE_BYTES)
                if not data:
                    break
                part_name = f"part_{idx:04d}.bin"
                part_local = os.path.join(tmp_dir, part_name)
                with open(part_local, "wb") as pf:
                    pf.write(data)
                run_colab(
                    ["upload", "-s", session, part_local, f"{remote_chunk_dir}/{part_name}"],
                    check=True,
                )
                os.remove(part_local)
                part_names.append(part_name)
                idx += 1

        reassemble_code = f"""
import hashlib, json, os, shutil
chunk_dir = {remote_chunk_dir!r}
parts = {part_names!r}
dst = {remote_path!r}
expected = {expected_sha!r}
tmp_dst = dst + ".tmp"
h = hashlib.sha256()
with open(tmp_dst, "wb") as out:
    for name in parts:
        p = os.path.join(chunk_dir, name)
        with open(p, "rb") as src:
            while True:
                b = src.read(1024 * 1024)
                if not b:
                    break
                out.write(b)
                h.update(b)
actual = h.hexdigest()
shutil.rmtree(chunk_dir, ignore_errors=True)
if actual != expected:
    os.remove(tmp_dst)
    raise RuntimeError(f"SHA256 mismatch after chunked upload: {{actual}} != {{expected}}")
os.replace(tmp_dst, dst)
print({_PROBE_PREFIX!r} + json.dumps({{"ok": True, "size": os.path.getsize(dst), "sha256": actual}}))
"""
        _extract_marked_json(colab_exec_python(session, reassemble_code), _PROBE_PREFIX)
        return {
            "remote_path": remote_path,
            "size": size,
            "skipped": False,
            "chunked": True,
            "parts": len(part_names),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def download_file_from_colab(session: str, remote_path: str, local_path: str) -> Dict[str, Any]:
    """Download a file from Colab VM, automatically chunking files >20 MiB with SHA-256 verification."""
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    probe_code = f"""
import hashlib, json, os
p = {remote_path!r}
if not os.path.isfile(p):
    raise FileNotFoundError(f"Remote file not found: {{p}}")
size = os.path.getsize(p)
h = hashlib.sha256()
with open(p, "rb") as f:
    while True:
        b = f.read(1024 * 1024)
        if not b:
            break
        h.update(b)
print({_PROBE_PREFIX!r} + json.dumps({{"size": size, "sha256": h.hexdigest()}}))
"""
    info = _extract_marked_json(colab_exec_python(session, probe_code), _PROBE_PREFIX)
    size = int(info["size"])
    expected_sha = str(info["sha256"])

    if size <= CHUNK_THRESHOLD_BYTES:
        run_colab(["download", "-s", session, remote_path, local_path], check=True)
        return {"local_path": local_path, "size": size, "chunked": False}

    transfer_id = uuid.uuid4().hex[:10]
    remote_chunk_dir = f"/content/.krea2_dl_chunks/{transfer_id}"
    split_code = f"""
import json, os
src = {remote_path!r}
out_dir = {remote_chunk_dir!r}
chunk_size = {CHUNK_SIZE_BYTES}
os.makedirs(out_dir, exist_ok=True)
parts = []
with open(src, "rb") as f:
    idx = 0
    while True:
        b = f.read(chunk_size)
        if not b:
            break
        name = f"part_{{idx:04d}}.bin"
        with open(os.path.join(out_dir, name), "wb") as pf:
            pf.write(b)
        parts.append(name)
        idx += 1
print({_PROBE_PREFIX!r} + json.dumps({{"parts": parts}}))
"""
    split_info = _extract_marked_json(colab_exec_python(session, split_code), _PROBE_PREFIX)
    parts: List[str] = list(split_info["parts"])

    tmp_dir = tempfile.mkdtemp(prefix="krea2_dl_")
    try:
        h = hashlib.sha256()
        with open(local_path, "wb") as dst:
            for name in parts:
                part_local = os.path.join(tmp_dir, name)
                run_colab(
                    ["download", "-s", session, f"{remote_chunk_dir}/{name}", part_local],
                    check=True,
                )
                with open(part_local, "rb") as pf:
                    while True:
                        buf = pf.read(1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
                        h.update(buf)
                os.remove(part_local)
        if h.hexdigest() != expected_sha:
            raise RuntimeError(f"SHA256 mismatch after chunked download of {remote_path}")
        return {"local_path": local_path, "size": size, "chunked": True, "parts": len(parts)}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        try:
            colab_exec_python(
                session,
                f"import shutil; shutil.rmtree({remote_chunk_dir!r}, ignore_errors=True)",
            )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Session lifecycle & Krea 2 bootstrap
# ---------------------------------------------------------------------------


def _list_server_endpoints() -> List[str]:
    """Return currently active server assignment endpoint IDs via colab_cli Client."""
    py_bin = find_colab_python()
    script = """
import json
from colab_cli.common import state
try:
    items = state.client.list_assignments()
    print(json.dumps([a.endpoint for a in items]))
except Exception:
    print("[]")
"""
    ensure_colab_token_from_env()
    proc = subprocess.run([py_bin, "-c", script], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("["):
            try:
                data = json.loads(s)
                if isinstance(data, list):
                    return [str(x) for x in data]
            except Exception:
                pass
    return []


def adopt_untracked_assignment(
    session: str = DEFAULT_SESSION,
    *,
    endpoint: str = "",
    accelerator: Optional[str] = None,
    exclude_endpoints: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Adopt an existing server-side Colab runtime (e.g. Web UI L4/A100 or delayed 503 VM) into local StateStore."""
    py_bin = find_colab_python()
    norm_acc = normalize_gpu(accelerator) if accelerator else None
    excluded = list(exclude_endpoints or [])
    script = f"""
import json
from colab_cli.common import state
from colab_cli.state import SessionState

session_name = {session!r}
wanted_ep = {endpoint!r}
wanted_acc = {norm_acc!r}
excluded = set({excluded!r})

local_sessions, assignments = state.sync_sessions()
tracked_eps = {{s.endpoint for s in local_sessions.values()}}

candidates = []
for a in assignments:
    if wanted_ep:
        if a.endpoint == wanted_ep:
            candidates.append(a)
        continue
    if a.endpoint in excluded or a.endpoint in tracked_eps:
        continue
    if wanted_acc and a.accelerator.value.upper() != wanted_acc:
        continue
    candidates.append(a)

if not candidates:
    print("__ADOPT__:null")
else:
    chosen = candidates[0]
    shape_name = getattr(chosen.machine_shape, "name", str(chosen.machine_shape))
    variant_name = getattr(chosen.variant, "name", str(chosen.variant))
    acc_name = getattr(chosen.accelerator, "value", str(chosen.accelerator))
    s = SessionState(
        name=session_name,
        token=chosen.runtime_proxy_info.token,
        url=chosen.runtime_proxy_info.url,
        endpoint=chosen.endpoint,
        token_expires_at=chosen.runtime_proxy_info.expires_at(),
        variant=variant_name,
        accelerator=acc_name,
        machine_shape=shape_name,
    )
    state.store.add(s)
    print("__ADOPT__:" + json.dumps({{
        "session": session_name,
        "endpoint": chosen.endpoint,
        "accelerator": acc_name,
        "variant": variant_name,
        "machine_shape": shape_name,
    }}))
"""
    ensure_colab_token_from_env()
    proc = subprocess.run([py_bin, "-c", script], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return None
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("__ADOPT__:"):
            payload = s[len("__ADOPT__:"):].strip()
            return None if payload == "null" else json.loads(payload)
    return None


def cmd_attach(
    *,
    session: str = DEFAULT_SESSION,
    endpoint: str = "",
    accelerator: Optional[str] = None,
) -> Dict[str, Any]:
    """Attach an untracked running Colab runtime (e.g. opened in browser Web UI) to a local session name."""
    adopted = adopt_untracked_assignment(
        session=session,
        endpoint=endpoint,
        accelerator=accelerator,
    )
    if not adopted:
        raise RuntimeError(
            "目前 Colab 後端沒有可認領的未追蹤執行階段（請先確認 `colab sessions` 或已在網頁版連上 GPU）。"
        )
    return {"status": "attached", **adopted}


def assign_via_public_api(
    session: str = DEFAULT_SESSION,
    *,
    gpu: Optional[str] = "L4",
    high_mem: bool = False,
    gcp_project: str = "",
    wait_timeout_sec: int = 240,
) -> Dict[str, Any]:
    """Allocate a Colab runtime via async Public API (`POST /v1beta/runtimes` + `:wait`), bypassing 30s HTTP 503.

    Once the runtime is provisioned (~32-40s on L4/G4/A100), matches its proxy URL in
    `_list_assignments_tunnel()` and registers the tunnel `endpoint` in `colab-cli`'s local
    `SessionState` store so `colab exec`, `upload`, `download`, `sessions`, and `stop` work unchanged.
    Guarantees `DELETE /v1beta/runtimes/<id>?allowMissing=true` on any error to prevent orphan billing.
    """
    project_id = resolve_colab_gcp_project(gcp_project)
    if not project_id:
        raise ValueError("未設定 Colab Public API 所屬的 Google Cloud Project ID（COLAB_GCP_PROJECT）。")

    norm_gpu = normalize_gpu(gpu)
    py_bin = find_colab_python()
    script = f"""
import datetime, json, sys, time, uuid
from colab_cli.common import state
from colab_cli.state import SessionState

PROJECT_ID = {project_id!r}
SESSION_NAME = {session!r}
WANTED_GPU = {(norm_gpu or '')!r}
HIGH_MEM = {bool(high_mem)!r}
WAIT_TIMEOUT = {int(wait_timeout_sec)!r}

BASE_V1BETA = "https://colaboratory.googleapis.com/v1beta"
BASE_V1 = "https://colaboratory.googleapis.com/v1"
HEADERS = {{
    "Accept": "application/json",
    "X-Colab-Client-Agent": "colab-cli",
    "x-goog-user-project": PROJECT_ID,
}}


def api_call(method, url, timeout=65, **kwargs):
    r = state.client.session.request(method, url, headers=HEADERS, timeout=timeout, **kwargs)
    try:
        body = r.json()
    except ValueError:
        body = {{}}
    if not r.ok:
        err = body.get("error", {{}}) if isinstance(body, dict) else {{}}
        reasons = [
            d.get("reason")
            for d in (err.get("details") or [])
            if isinstance(d, dict) and d.get("reason")
        ]
        tag = ",".join(reasons) if reasons else str(err.get("status") or "")
        msg = str(err.get("message") or r.text or r.reason)[:500]
        raise RuntimeError(f"PUBLIC_API_HTTP_{{r.status_code}} [{{tag}}]: {{msg}}")
    return body


def safe_delete(rid):
    try:
        api_call("DELETE", f"{{BASE_V1BETA}}/runtimes/{{rid}}", params={{"allowMissing": "true"}}, timeout=30)
        return True
    except Exception:
        return False


specs_resp = api_call("GET", f"{{BASE_V1BETA}}/runtimespecs")
all_specs = specs_resp.get("runtimeSpecs") or []
eligible = []
for item in all_specs:
    if not item.get("eligible"):
        continue
    key = item.get("key") or {{}}
    if WANTED_GPU:
        if key.get("variant") == "VARIANT_GPU" and str(key.get("accelerator") or "").upper() == WANTED_GPU:
            eligible.append(key)
    else:
        if key.get("variant") in ("VARIANT_CPU", "VARIANT_DEFAULT", "VARIANT_UNSPECIFIED"):
            eligible.append(key)

if all_specs and not eligible:
    target_label = WANTED_GPU or "CPU"
    raise RuntimeError(f"PUBLIC_API_INELIGIBLE: 此帳號目前無法透過 Colab Public API 申請 {{target_label}}（不在 eligible runtimeSpecs 清單內）。")

if eligible:
    preferred_shape = "SHAPE_HIGHMEM" if HIGH_MEM else "SHAPE_STANDARD"
    chosen_key = sorted(eligible, key=lambda k: k.get("shape") != preferred_shape)[0]
else:
    chosen_key = {{
        "variant": "VARIANT_GPU" if WANTED_GPU else "VARIANT_CPU",
        "accelerator": WANTED_GPU if WANTED_GPU else "NONE",
        "shape": "SHAPE_HIGHMEM" if (HIGH_MEM and WANTED_GPU != "L4") else "SHAPE_STANDARD",
    }}

rid = "krea2-" + uuid.uuid4().hex[:12]
t0 = time.time()
try:
    op = api_call(
        "POST",
        f"{{BASE_V1BETA}}/runtimes",
        params={{"runtimeId": rid, "requestId": str(uuid.uuid4())}},
        json={{"runtimeSpec": chosen_key}},
    )
    while not op.get("done"):
        if time.time() - t0 > WAIT_TIMEOUT:
            raise RuntimeError(f"PUBLIC_API_TIMEOUT: 等待 Colab 配置 {{WANTED_GPU or 'CPU'}} 超過 {{WAIT_TIMEOUT}} 秒。")
        op_name = str(op.get("name") or "").lstrip("/")
        t_poll = time.time()
        try:
            op = api_call("GET", f"{{BASE_V1BETA}}/{{op_name}}:wait", params={{"timeout": "30s"}}, timeout=45)
        except RuntimeError as poll_err:
            if "PUBLIC_API_HTTP_404" in str(poll_err):
                op = api_call("GET", f"{{BASE_V1}}/{{op_name}}:wait", params={{"timeout": "30s"}}, timeout=45)
            else:
                raise
        if not op.get("done") and (time.time() - t_poll) < 3.0:
            time.sleep(3.0)

    if op.get("error"):
        err = op["error"]
        reasons = [
            d.get("reason")
            for d in (err.get("details") or [])
            if isinstance(d, dict) and d.get("reason")
        ]
        reason_str = ",".join(reasons) or f"code={{err.get('code')}}"
        msg = str(err.get("message") or "Runtime allocation failed")[:400]
        raise RuntimeError(f"PUBLIC_API_OP_ERROR [{{reason_str}}]: {{msg}}")

    rt = api_call("GET", f"{{BASE_V1BETA}}/runtimes/{{rid}}", timeout=30)
    conn = rt.get("connectionInfo") or {{}}
    target_url = str(conn.get("url") or "").rstrip("/")
    if not target_url:
        raise RuntimeError("PUBLIC_API_NO_URL: runtime 已建立但缺少 connectionInfo.url。")

    matched = None
    for _ in range(10):
        for a in state.client._list_assignments_tunnel():
            p = a.runtime_proxy_info
            if p and str(p.url or "").rstrip("/") == target_url:
                matched = a
                break
        if matched is not None:
            break
        time.sleep(3.0)

    if matched is not None:
        p = matched.runtime_proxy_info
        shape_name = getattr(matched.machine_shape, "name", str(matched.machine_shape))
        variant_name = getattr(matched.variant, "name", str(matched.variant))
        acc_name = getattr(matched.accelerator, "value", str(matched.accelerator))
        sess_state = SessionState(
            name=SESSION_NAME,
            token=p.token,
            url=p.url,
            endpoint=matched.endpoint,
            token_expires_at=p.expires_at(),
            variant=variant_name,
            accelerator=acc_name,
            machine_shape=shape_name,
        )
        endpoint_out = matched.endpoint
    elif conn.get("endpoint"):
        exp_dt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=3600)
        if conn.get("expireTime"):
            try:
                exp_dt = datetime.datetime.fromisoformat(str(conn["expireTime"]).replace("Z", "+00:00"))
            except Exception:
                pass
        acc_name = WANTED_GPU or "NONE"
        variant_name = "GPU" if WANTED_GPU else "DEFAULT"
        shape_name = "HIGH_RAM" if chosen_key.get("shape") == "SHAPE_HIGHMEM" else "STANDARD"
        endpoint_out = str(conn["endpoint"])
        sess_state = SessionState(
            name=SESSION_NAME,
            token=str(conn.get("token") or ""),
            url=str(conn["url"]),
            endpoint=endpoint_out,
            token_expires_at=exp_dt,
            variant=variant_name,
            accelerator=acc_name,
            machine_shape=shape_name,
        )
    else:
        raise RuntimeError("PUBLIC_API_TUNNEL_SYNC_FAILED: 已取得 Public API runtime，但無法同步至 tunnel endpoint。")

    state.store.add(sess_state)
    print("__PUB_ASSIGN__:" + json.dumps({{
        "session": SESSION_NAME,
        "created": True,
        "via": "public_api",
        "gcp_project": PROJECT_ID,
        "runtime_id": rid,
        "endpoint": endpoint_out,
        "gpu": acc_name,
        "machine_shape": shape_name,
        "elapsed_sec": round(time.time() - t0, 2),
    }}))
except BaseException:
    safe_delete(rid)
    raise
"""
    ensure_colab_token_from_env()
    proc = subprocess.run(
        [py_bin, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=wait_timeout_sec + 90,
    )
    if proc.returncode != 0:
        detail = _strip_keyring_warnings((proc.stderr or "") + "\n" + (proc.stdout or ""))
        raise RuntimeError(f"Colab Public API 配置 {norm_gpu or 'CPU'} 失敗：{detail[-1200:]}")
    for line in reversed(proc.stdout.splitlines()):
        s = line.strip()
        if s.startswith("__PUB_ASSIGN__:"):
            return json.loads(s[len("__PUB_ASSIGN__:"):].strip())
    raise RuntimeError(f"無法解析 Colab Public API 配置輸出：{(proc.stdout or '')[-800:]}")


def ensure_session(
    session: str = DEFAULT_SESSION,
    *,
    gpu: Optional[str] = "L4",
    high_mem: bool = False,
    reconcile_delays: Tuple[int, ...] = (5, 8, 10, 12),
    gcp_project: Optional[str] = None,
) -> Dict[str, Any]:
    """Reuse an active session or provision a new Colab runtime (Public API async bypass + Issue #398 reconciliation)."""
    cancel_idle_watchdog(session)
    norm_gpu = normalize_gpu(gpu)
    if is_session_active(session):
        return {"session": session, "created": False, "gpu": norm_gpu or "EXISTING"}

    # Bypass upstream Issue #398 (30s HTTP 503 on `/tun/m/assign` for paid/high-mem GPUs) via
    # official async Colab Public API (`/v1beta/runtimes` + `operations:wait`) whenever a GCP
    # quota project with `colaboratory.googleapis.com` enabled is configured.
    eff_project = resolve_colab_gcp_project(gcp_project)
    if eff_project and (norm_gpu in ("L4", "G4", "A100", "H100") or high_mem):
        try:
            return assign_via_public_api(
                session=session,
                gpu=norm_gpu,
                high_mem=high_mem,
                gcp_project=eff_project,
            )
        except RuntimeError as pub_exc:
            pub_msg = str(pub_exc)
            # Only fall back to legacy `/tun/m/assign` if the quota project lacks API enablement/auth;
            # on real capacity errors (`NO_RUNTIMES`, `TooManyAssignments`, `INELIGIBLE`), surface immediately.
            if any(tok in pub_msg for tok in ("SERVICE_DISABLED", "PUBLIC_API_HTTP_403", "PUBLIC_API_HTTP_401")):
                print(
                    f"⚠️ Colab Public API 尚未啟用或無權限（project={eff_project}），回退至舊版 tunnel assign...",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                raise

    known_endpoints = _list_server_endpoints()
    cmd = ["new", "-s", session]
    if norm_gpu:
        cmd.extend(["--gpu", norm_gpu])
    if high_mem:
        cmd.append("--high-mem")

    # Use COLAB_CLI_ASSIGN_RETRIES=0 so google-colab-cli v0.8.1 does not mint a duplicate
    # notebook hash after a 30s edge-proxy HTTP 503 (upstream Issue #398 / PR #399).
    try:
        run_colab(cmd, check=True, extra_env={"COLAB_CLI_ASSIGN_RETRIES": "0"})
        return {"session": session, "created": True, "gpu": norm_gpu or "CPU"}
    except RuntimeError as exc:
        msg = str(exc)
        uncertain = any(code in msg for code in ("503", "502", "504", "412", "ReadTimeout", "Connection"))
        if not uncertain:
            raise
        for delay in reconcile_delays:
            time.sleep(delay)
            adopted = adopt_untracked_assignment(
                session=session,
                accelerator=norm_gpu,
                exclude_endpoints=known_endpoints,
            )
            if adopted:
                return {
                    "session": session,
                    "created": True,
                    "reconciled_after_503": True,
                    "gpu": adopted.get("accelerator") or norm_gpu or "CPU",
                    "endpoint": adopted.get("endpoint"),
                }
        # Safety net: if adoption did not succeed, stop any newly-spawned `[?]` orphan VM so it never silently burns CU
        known_set = set(known_endpoints)
        sess_proc = run_colab(["sessions"], check=False)
        if sess_proc.returncode == 0:
            new_orphans = [
                ep for ep in extract_orphan_endpoints(sess_proc.stdout) if ep not in known_set
            ]
            if new_orphans:
                stopped = stop_orphan_endpoints(new_orphans)
                print(
                    f"🛡️ 503/412 認領失敗，已自動清理遺留孤兒 GPU 避免背景扣點：{', '.join(stopped or new_orphans)}",
                    file=sys.stderr,
                    flush=True,
                )
                raise RuntimeError(
                    f"{msg}\n🛡️ 已自動偵測並關機 503/412 遺留孤兒 GPU（避免背景扣點）：{', '.join(stopped or new_orphans)}"
                ) from exc
        raise


def sync_hf_token_to_colab(
    session: str,
    hf_token: str = "",
    *,
    storage: Optional[DriveStorage] = None,
    remote_chmod: bool = True,
) -> bool:
    """Securely upload HF_TOKEN into `/content/.hf_token` without logging it in CLI history."""
    token = resolve_hf_token(hf_token, storage=storage)
    if not token:
        return False
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as tf:
        tf.write(token)
        tmp_path = tf.name
    try:
        os.chmod(tmp_path, 0o600)
        run_colab(["upload", "-s", session, tmp_path, "/content/.hf_token"], check=True, timeout=60)
        if remote_chmod:
            colab_exec_python(
                session,
                "import os; os.chmod('/content/.hf_token', 0o600)",
                timeout=60,
                wall_timeout=90,
            )
        return True
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def bootstrap_colab_env(
    session: str,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    repo_branch: Optional[str] = None,
    install_infer_deps: bool = True,
    hf_token: str = "",
    storage: Optional[DriveStorage] = None,
) -> Dict[str, Any]:
    """Idempotently sync krea2-persona-studio, install inference deps, and log into Hugging Face."""
    branch = (repo_branch or os.environ.get("KREA2_REPO_BRANCH") or "main").strip()
    has_token = sync_hf_token_to_colab(session, hf_token=hf_token, storage=storage, remote_chmod=False)
    code = f"""
import importlib.util, json, os, subprocess, sys

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

hf_authenticated = False
if os.path.isfile("/content/.hf_token"):
    os.chmod("/content/.hf_token", 0o600)
    tok = open("/content/.hf_token", "r", encoding="utf-8").read().strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
        hf_authenticated = True
if not hf_authenticated:
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

repo_dir = "/content/krea2-persona-studio"
repo_url = {repo_url!r}
repo_branch = {branch!r}
if os.path.isdir(os.path.join(repo_dir, ".git")):
    subprocess.run(["git", "-C", repo_dir, "fetch", "--depth=1", "origin", repo_branch], check=False)
    subprocess.run(["git", "-C", repo_dir, "checkout", "-B", repo_branch, f"origin/{{repo_branch}}"], check=False)
else:
    subprocess.run(["git", "clone", "--depth=1", "--branch", repo_branch, repo_url, repo_dir], check=True)

if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

installed_now = False
if {bool(install_infer_deps)!r}:
    def _has(name):
        return importlib.util.find_spec(name) is not None

    need = not (_has("diffusers") and _has("peft") and _has("bitsandbytes") and _has("accelerate") and _has("safetensors") and _has("sentencepiece"))
    if not need:
        try:
            from diffusers import Krea2Pipeline, ZImagePipeline  # noqa: F401
        except Exception:
            need = True

    if need:
        pkgs = [
            "git+https://github.com/huggingface/diffusers.git",
            "transformers", "accelerate", "safetensors", "peft",
            "bitsandbytes", "huggingface_hub", "pillow", "pyyaml",
            "sentencepiece", "protobuf",
        ]
        try:
            subprocess.run(["uv", "pip", "install", "--system", "-q", "-U", *pkgs], check=True)
        except Exception:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)
        installed_now = True

if hf_authenticated:
    try:
        from huggingface_hub import login
        login(token=os.environ["HF_TOKEN"], add_to_git_credential=False)
    except Exception:
        pass

gpu_name = "CPU"
vram_gb = 0.0
try:
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
except Exception:
    pass

print({_BOOTSTRAP_PREFIX!r} + json.dumps({{
    "ready": True,
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
    "installed_now": installed_now,
    "hf_authenticated": hf_authenticated,
}}))
"""
    out = colab_exec_python(session, code, timeout=0)
    info = _extract_marked_json(out, _BOOTSTRAP_PREFIX)
    info["hf_token_synced"] = has_token
    if info.get("installed_now"):
        run_colab(["restart-kernel", "-s", session], check=False)
        info["kernel_restarted"] = True
    return info


def prepare_lora_on_colab(
    session: str,
    lora_spec: str,
    *,
    storage: Optional[DriveStorage] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Resolve a LoRA (remote `/content/...`, local file, or Drive project/filename/ID) and upload to Colab."""
    cleaned = (lora_spec or "").strip()
    if not cleaned:
        return "", {}
    if cleaned.startswith("/content/"):
        return cleaned, {"source": "remote_path", "remote_path": cleaned}

    if os.path.isfile(cleaned):
        remote_path = f"/content/loras/{os.path.basename(cleaned)}"
        up = upload_file_to_colab(session, cleaned, remote_path)
        return remote_path, {"source": "local_file", **up}

    # Match against Google Drive LoRAs (via gdrive CLI or rclone backend)
    drv = storage or get_drive_storage()
    loras = drv.list_loras()
    match: Optional[Dict[str, Any]] = None
    lower = cleaned.lower()
    for item in loras:
        if cleaned == item.get("file_id") or lower in (
            str(item.get("filename") or "").lower(),
            str(item.get("project") or "").lower(),
        ):
            match = item
            break
    if match is None:
        for item in loras:
            if lower in str(item.get("filename") or "").lower() or lower in str(item.get("project") or "").lower():
                match = item
                break
    if match is None:
        raise FileNotFoundError(
            f"在 Google Drive 找不到符合 '{lora_spec}' 的 LoRA（可用 list-loras 查看現有清單）。"
        )

    os.makedirs(LORA_CACHE_DIR, exist_ok=True)
    safe_id = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(match.get("file_id") or "lora"))
    cached_local = os.path.join(LORA_CACHE_DIR, f"{safe_id}_{match['filename']}")
    expected_size = int(match.get("size") or 0)
    if not (os.path.isfile(cached_local) and (expected_size == 0 or os.path.getsize(cached_local) == expected_size)):
        drv.download_lora(match, cached_local)

    remote_path = f"/content/loras/{match['filename']}"
    up = upload_file_to_colab(session, cached_local, remote_path)
    return remote_path, {
        "source": match.get("source"),
        "project": match.get("project"),
        "trigger_word": match.get("trigger_word"),
        "subject": match.get("subject"),
        **up,
    }


# ---------------------------------------------------------------------------
# High-level commands: status / up / generate / train / stop / oauth
# ---------------------------------------------------------------------------


def cmd_status(
    session: str = DEFAULT_SESSION,
    *,
    include_loras: bool = True,
    drive_backend: Optional[str] = None,
    rclone_remote: Optional[str] = None,
) -> Dict[str, Any]:
    storage = get_drive_storage(drive_backend, rclone_remote=rclone_remote)
    out: Dict[str, Any] = {
        "mode": "colab-cli",
        "session": session,
        "colab_installed": False,
        "authenticated": False,
        "public_api_project": resolve_colab_gcp_project() or None,
        "drive_storage": storage.describe(),
    }
    try:
        out["colab_bin"] = find_colab_bin()
        out["colab_installed"] = True
    except FileNotFoundError as exc:
        out["error"] = str(exc)
        return out

    who = run_colab(["whoami"], check=False)
    if who.returncode == 0:
        out.update(parse_whoami(who.stdout))
    else:
        out["auth_error"] = _strip_keyring_warnings(who.stderr or who.stdout)

    if out["authenticated"]:
        usage_proc = run_colab(["usage"], check=False)
        if usage_proc.returncode == 0:
            out["usage"] = parse_usage(usage_proc.stdout)

        sess_proc = run_colab(["sessions"], check=False)
        if sess_proc.returncode == 0:
            parsed = parse_sessions(sess_proc.stdout)
            orphans = extract_orphan_endpoints(sess_proc.stdout)
            local_map = get_local_sessions_json()
            out["sessions"] = parsed
            out["orphan_endpoints"] = orphans
            out["session_online"] = (session in local_map) or any(s.get("name") == session for s in parsed)
            if session in local_map:
                smeta = local_map[session]
                out["session_hardware"] = smeta.get("hardware") or smeta.get("accelerator") or ""

    try:
        out["generated_folder_url"] = storage.generated_folder_url()
        if include_loras:
            out["available_loras"] = storage.list_loras()
    except Exception as exc:
        out["drive_warning"] = str(exc)

    return out


def cmd_up(
    *,
    session: str = DEFAULT_SESSION,
    gpu: Optional[str] = "L4",
    high_mem: bool = False,
    bootstrap: bool = True,
    repo_url: str = DEFAULT_REPO_URL,
    drive_backend: Optional[str] = None,
    rclone_remote: Optional[str] = None,
    idle_stop_minutes: Optional[int] = None,
) -> Dict[str, Any]:
    storage = get_drive_storage(drive_backend, rclone_remote=rclone_remote)
    sess_info = ensure_session(session, gpu=gpu, high_mem=high_mem)
    boot_info: Dict[str, Any] = {}
    if bootstrap:
        boot_info = bootstrap_colab_env(
            session, repo_url=repo_url, install_infer_deps=True, storage=storage
        )
    idle_mins = _default_idle_stop_minutes() if idle_stop_minutes is None else int(idle_stop_minutes)
    watchdog = arm_idle_watchdog(session, idle_mins)
    return {
        "status": "ready",
        "session": session,
        "created": sess_info["created"],
        "requested_gpu": sess_info["gpu"],
        "drive_backend": storage.backend_name,
        "idle_watchdog": watchdog,
        **boot_info,
    }


def cmd_stop(*, session: str = DEFAULT_SESSION, stop_all: bool = False) -> Dict[str, Any]:
    cancel_idle_watchdog(session)
    args = ["stop", "--all"] if stop_all else ["stop", "-s", session]
    proc = run_colab(args, check=False)
    verify = run_colab(["usage"], check=False)
    usage = parse_usage(verify.stdout) if verify.returncode == 0 else {}

    stopped_orphans: List[str] = []
    if stop_all and (usage.get("active_assignments") or 0) > 0:
        sess_proc = run_colab(["sessions"], check=False)
        if sess_proc.returncode == 0:
            orphans = extract_orphan_endpoints(sess_proc.stdout)
            if orphans:
                stopped_orphans = stop_orphan_endpoints(orphans)
                verify2 = run_colab(["usage"], check=False)
                if verify2.returncode == 0:
                    usage = parse_usage(verify2.stdout)

    result: Dict[str, Any] = {
        "status": "stopped" if (proc.returncode == 0 or bool(stopped_orphans)) else "warning",
        "session": "ALL" if stop_all else session,
        "output": _strip_keyring_warnings(proc.stdout or proc.stderr),
        "remaining_active_assignments": usage.get("active_assignments"),
        "balance_cu": usage.get("balance_cu"),
    }
    if stopped_orphans:
        result["stopped_orphans"] = stopped_orphans
    return result


def cmd_generate(
    *,
    prompt: str,
    session: str = DEFAULT_SESSION,
    gpu: Optional[str] = "L4",
    high_mem: bool = False,
    model: str = "turbo",
    resolution: str = "896x1152",
    num_images: int = 2,
    lora: str = "",
    lora_weight: float = 0.95,
    seed: int = -1,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    prefix: str = "krea2",
    upload_to_drive: bool = True,
    save_local_dir: str = "",
    auto_stop: bool = False,
    idle_stop_minutes: Optional[int] = None,
    drive_backend: Optional[str] = None,
    rclone_remote: Optional[str] = None,
    repo_url: str = DEFAULT_REPO_URL,
) -> Dict[str, Any]:
    """End-to-end Krea 2 image generation on Colab GPU via `google-colab-cli`."""
    storage = get_drive_storage(drive_backend, rclone_remote=rclone_remote)
    effective_local_dir = (save_local_dir or os.environ.get("KREA2_DEFAULT_OUTPUT_DIR") or "").strip()
    job_id = f"job_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    sess_info = ensure_session(session, gpu=gpu, high_mem=high_mem)

    try:
        boot_info = bootstrap_colab_env(
            session, repo_url=repo_url, install_infer_deps=True, storage=storage
        )
        remote_lora_path, lora_meta = prepare_lora_on_colab(session, lora, storage=storage)
        remote_out_dir = f"/content/krea2_out/{job_id}"

        gen_code = f"""
import json, os, sys
if "/content/krea2-persona-studio" not in sys.path:
    sys.path.insert(0, "/content/krea2-persona-studio")

if os.path.isfile("/content/.hf_token") and not os.environ.get("HF_TOKEN"):
    tok = open("/content/.hf_token", "r", encoding="utf-8").read().strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok

from pipeline.infer import Krea2Generator, parse_resolution

model_name = {model!r}
engines = globals().setdefault("_KREA2_ENGINES", {{}})
if model_name not in engines:
    # Unload any other cached model first to avoid GPU OOM when switching turbo <-> raw
    if engines:
        engines.clear()
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    engines[model_name] = Krea2Generator(model=model_name)

engine = engines[model_name]
engine.set_lora({remote_lora_path!r}, weight={float(lora_weight)!r})
width, height = parse_resolution({resolution!r})
items = engine.generate(
    prompt={prompt!r},
    width=width,
    height=height,
    num_images={int(num_images)!r},
    steps={steps!r},
    guidance_scale={cfg!r},
    seed={int(seed)!r},
    output_dir={remote_out_dir!r},
    prefix={prefix!r},
)
payload = {{
    "status": "done",
    "job_id": {job_id!r},
    "model": engine.repo_id,
    "memory_mode": engine.memory_mode,
    "width": width,
    "height": height,
    "lora_path": {remote_lora_path!r},
    "lora_weight": {float(lora_weight)!r} if {remote_lora_path!r} else None,
    "files": [
        {{
            "remote_path": it["path"],
            "filename": os.path.basename(it["path"]),
            "meta_remote_path": os.path.splitext(it["path"])[0] + ".json",
            "seed": it["seed"],
            "elapsed_sec": it["elapsed_sec"],
        }}
        for it in items if it.get("path")
    ],
}}
print({_RESULT_PREFIX!r} + json.dumps(payload, ensure_ascii=False))
"""
        stdout = colab_exec_python(session, gen_code, timeout=0)
        result = _extract_marked_json(stdout, _RESULT_PREFIX)

        # Download generated PNGs + metadata JSONs
        tmp_dl_dir = effective_local_dir if effective_local_dir else tempfile.mkdtemp(prefix="krea2_gen_")
        os.makedirs(tmp_dl_dir, exist_ok=True)
        uploaded_drive_files: List[str] = []
        local_files: List[str] = []
        gen_folder_url = ""
        do_drive_upload = bool(upload_to_drive and storage.backend_name != "none")

        try:
            for fitem in result.get("files", []):
                fname = fitem["filename"]
                local_img = os.path.join(tmp_dl_dir, fname)
                download_file_from_colab(session, fitem["remote_path"], local_img)
                local_files.append(local_img)
                if do_drive_upload:
                    gen_folder_url = storage.upload_generated_file(local_img) or gen_folder_url
                    uploaded_drive_files.append(fname)

                meta_remote = fitem.get("meta_remote_path")
                if meta_remote:
                    meta_name = os.path.basename(meta_remote)
                    local_meta = os.path.join(tmp_dl_dir, meta_name)
                    try:
                        download_file_from_colab(session, meta_remote, local_meta)
                        if do_drive_upload:
                            storage.upload_generated_file(local_meta)
                    except Exception:
                        pass
        finally:
            if not effective_local_dir and os.path.isdir(tmp_dl_dir):
                shutil.rmtree(tmp_dl_dir, ignore_errors=True)

        result["session"] = session
        result["session_created"] = sess_info["created"]
        result["gpu_name"] = boot_info.get("gpu_name")
        result["vram_gb"] = boot_info.get("vram_gb")
        result["drive_backend"] = storage.backend_name
        if lora_meta:
            result["lora_meta"] = lora_meta
        if do_drive_upload:
            result["drive_uploaded"] = uploaded_drive_files
            result["generated_folder_url"] = gen_folder_url or storage.generated_folder_url()
        if effective_local_dir:
            result["local_files"] = local_files

        if not auto_stop:
            idle_mins = _default_idle_stop_minutes() if idle_stop_minutes is None else int(idle_stop_minutes)
            result["idle_watchdog"] = arm_idle_watchdog(session, idle_mins)
        return result
    finally:
        if auto_stop:
            cmd_stop(session=session)


def cmd_train(
    *,
    project: str,
    trigger: str = "k2char",
    subject: str = "woman",
    steps: int = 1500,
    rank: int = 32,
    stages: str = "preprocess,caption,train,eval",
    session: str = DEFAULT_SESSION,
    gpu: Optional[str] = "A100",
    high_mem: bool = False,
    local_photos_dir: str = "",
    save_local_dir: str = "",
    auto_stop: bool = True,
    drive_backend: Optional[str] = None,
    rclone_remote: Optional[str] = None,
    repo_url: str = DEFAULT_REPO_URL,
) -> Dict[str, Any]:
    """Run Krea-2-Raw LoRA training + Turbo evaluation on Colab GPU without `drive.mount()`."""
    storage = get_drive_storage(drive_backend, rclone_remote=rclone_remote)
    sess_info = ensure_session(session, gpu=gpu, high_mem=high_mem)
    tmp_work = tempfile.mkdtemp(prefix="krea2_train_sync_")

    try:
        boot_info = bootstrap_colab_env(
            session, repo_url=repo_url, install_infer_deps=False, storage=storage
        )

        # 1. Gather training photos (from local dir or Drive Krea2_AutoPipeline/input_photos/)
        photos_dir = local_photos_dir
        if not photos_dir:
            photos_dir = os.path.join(tmp_work, "input_photos")
            downloaded = storage.download_input_photos(photos_dir)
            if downloaded == 0:
                raise RuntimeError("Krea2_AutoPipeline/input_photos/ 內沒有找到任何訓練照片。")

        # 2. Bundle input photos into a tarball and upload once to Colab
        tar_path = os.path.join(tmp_work, "input_photos.tar.gz")
        photo_count = 0
        with tarfile.open(tar_path, "w:gz") as tar:
            for fname in sorted(os.listdir(photos_dir)):
                fpath = os.path.join(photos_dir, fname)
                if os.path.isfile(fpath) and fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    tar.add(fpath, arcname=fname)
                    photo_count += 1
        if photo_count == 0:
            raise RuntimeError(f"找不到任何圖片檔：{photos_dir}")

        remote_base = f"/content/krea2_train/{project}"
        remote_input_dir = f"{remote_base}/input_photos"
        remote_output_root = "/content/krea2_train/outputs"
        upload_file_to_colab(session, tar_path, f"{remote_base}/input_photos.tar.gz")

        cfg_payload = {
            "project_name": project,
            "trigger_word": trigger,
            "gender_or_subject": subject,
            "drive_input_dir": remote_input_dir,
            "drive_output_root": remote_output_root,
            "train_steps": int(steps),
            "lora_rank": int(rank),
            "auto_disconnect_when_done": False,
        }
        cfg_local = os.path.join(tmp_work, "config.json")
        with open(cfg_local, "w", encoding="utf-8") as f:
            json.dump(cfg_payload, f, ensure_ascii=False, indent=2)
        upload_file_to_colab(session, cfg_local, f"{remote_base}/config.json")

        # 3. Extract photos, install full training deps (ai-toolkit + insightface), and run pipeline stages
        train_code = f"""
import glob, json, os, shutil, sys, tarfile

if "/content/krea2-persona-studio" not in sys.path:
    sys.path.insert(0, "/content/krea2-persona-studio")

if os.path.isfile("/content/.hf_token"):
    tok = open("/content/.hf_token", "r", encoding="utf-8").read().strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok

remote_input = {remote_input_dir!r}
os.makedirs(remote_input, exist_ok=True)
with tarfile.open({f'{remote_base}/input_photos.tar.gz'!r}, "r:gz") as tar:
    tar.extractall(path=remote_input)

from pipeline.config import load_config
from pipeline.deps import install_dependencies
from pipeline.cli import parse_stages, run_pipeline

cfg = load_config({f'{remote_base}/config.json'!r})
install_dependencies(cfg)
run_pipeline(cfg, parse_stages({stages!r}))

best_files = sorted(glob.glob(os.path.join(cfg.drive_best_dir, "*.safetensors")))
eval_files = sorted(glob.glob(os.path.join(cfg.drive_eval_dir, "*")))
print({_RESULT_PREFIX!r} + json.dumps({{
    "status": "done",
    "project": cfg.project_name,
    "best_loras": best_files,
    "eval_files": [p for p in eval_files if os.path.isfile(p)],
}}, ensure_ascii=False))
"""
        stdout = colab_exec_python(session, train_code, timeout=0)
        res = _extract_marked_json(stdout, _RESULT_PREFIX)

        # 4. Download BEST_LORA & turbo_eval locally and back up to Drive via active backend
        dl_dir = save_local_dir if save_local_dir else os.path.join(tmp_work, "downloads")
        os.makedirs(dl_dir, exist_ok=True)

        best_locals: List[str] = []
        for remote_lora in res.get("best_loras", []):
            fname = os.path.basename(remote_lora)
            local_dst = os.path.join(dl_dir, fname)
            download_file_from_colab(session, remote_lora, local_dst)
            best_locals.append(local_dst)

        eval_locals: List[str] = []
        for remote_ev in res.get("eval_files", []):
            fname = os.path.basename(remote_ev)
            local_dst = os.path.join(dl_dir, fname)
            download_file_from_colab(session, remote_ev, local_dst)
            eval_locals.append(local_dst)

        drive_res = storage.upload_training_outputs(
            project,
            config_local=cfg_local,
            best_lora_locals=best_locals,
            eval_locals=eval_locals,
        )

        out_payload: Dict[str, Any] = {
            "status": "done",
            "session": session,
            "session_created": sess_info["created"],
            "gpu_name": boot_info.get("gpu_name"),
            "drive_backend": storage.backend_name,
            "project": project,
            "trigger_word": trigger,
            "photo_count": photo_count,
            "auto_stopped": auto_stop,
            **drive_res,
        }
        if save_local_dir:
            out_payload["local_best_loras"] = best_locals
            out_payload["local_eval_files"] = eval_locals
        return out_payload
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)
        if auto_stop:
            cmd_stop(session=session)


# ---------------------------------------------------------------------------
# Zero-browser Tela (sfumato-ai/tela) MiniMax-H3 + Plato Keys Video Runner
# ---------------------------------------------------------------------------


def validate_tela_gpu(gpu: Optional[str]) -> str:
    """Validate GPU for zero-browser Tela runs before allocating any paid Colab VM."""
    from comfy_modular.gpu_profile import TELA_SUPPORTED_COLAB_GPUS

    if gpu is None or not str(gpu).strip():
        return "L4"
    norm = normalize_gpu(gpu)
    if norm is None:
        raise ValueError(
            f"Tela 需要 CUDA GPU（Colab {', '.join(TELA_SUPPORTED_COLAB_GPUS)}），不支援 --gpu {gpu!r}。"
        )
    if norm not in TELA_SUPPORTED_COLAB_GPUS:
        raise ValueError(
            f"Tela 預編譯引擎僅支援 Colab {', '.join(TELA_SUPPORTED_COLAB_GPUS)} "
            f"（sm_89 / sm_120）；不支援 --gpu {norm}（A100 sm_80 與 H100 sm_90 官方不支援，T4 sm_75 無預編譯檔）。"
            "請改用 --gpu L4 或 --gpu G4，或在 A100/H100 上使用 Krea2_H3_Studio.ipynb（ComfyUI 後端）。"
        )
    return norm


def bootstrap_tela_env(
    session: str,
    *,
    quant: str = "auto",
    plato_key: str = "4b",
    tela_version: str = "0.6.3",
    repo_url: str = DEFAULT_REPO_URL,
    repo_branch: Optional[str] = None,
    hf_token: str = "",
    storage: Optional[DriveStorage] = None,
) -> Dict[str, Any]:
    """Install single-binary sfumato-ai/tela + H3/Plato Key weights on Colab L4/G4 (zero ComfyUI)."""
    branch = (repo_branch or os.environ.get("KREA2_REPO_BRANCH") or "main").strip()
    has_token = sync_hf_token_to_colab(session, hf_token=hf_token, storage=storage, remote_chmod=False)
    code = f"""
import importlib.util, json, os, shutil, subprocess, sys
from pathlib import Path

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
hf_auth = False
if os.path.isfile("/content/.hf_token"):
    os.chmod("/content/.hf_token", 0o600)
    tok = open("/content/.hf_token", "r", encoding="utf-8").read().strip()
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
        hf_auth = True
if not hf_auth:
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

repo_dir = "/content/krea2-persona-studio"
repo_branch = {branch!r}
if os.path.isdir(os.path.join(repo_dir, ".git")):
    subprocess.run(["git", "-C", repo_dir, "fetch", "--depth=1", "origin", repo_branch], check=False)
    subprocess.run(["git", "-C", repo_dir, "checkout", "-B", repo_branch, f"origin/{{repo_branch}}"], check=False)
else:
    subprocess.run(["git", "clone", "--depth=1", "--branch", repo_branch, {repo_url!r}, repo_dir], check=True)
if repo_dir not in sys.path:
    sys.path.insert(0, repo_dir)

import torch
if not torch.cuda.is_available():
    raise RuntimeError("Colab 執行階段沒有 CUDA GPU。")
gpu_name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)

from comfy_modular import resolve_h3_backend, resolve_tela_quant
from comfy_modular.tela_client import (
    PLATO_KEY_PRESETS,
    TELA_DIT_SPECS,
    TELA_FULL_TEXT_ENCODER_32B,
    TELA_SHARED_H3_FILES,
    parse_tela_doctor_json,
)

backend_info = resolve_h3_backend(cap, "tela")
resolved_quant = resolve_tela_quant(cap, {quant!r})
resolved_plato = {plato_key!r} if {plato_key!r} in PLATO_KEY_PRESETS else "off"

tela_bin = str(Path.home() / ".local" / "bin" / "tela")
if not Path(tela_bin).is_file() and not shutil.which("tela"):
    print("⬇️ Installing sfumato-ai/tela binary...", flush=True)
    env_inst = os.environ.copy()
    env_inst["TELA_VERSION"] = {tela_version!r}
    subprocess.run(
        ["bash", "-lc", "curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh"],
        check=True,
        env=env_inst,
    )
if shutil.which("tela"):
    tela_bin = shutil.which("tela") or tela_bin

if importlib.util.find_spec("huggingface_hub") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)

from huggingface_hub import hf_hub_download

models_root = Path("/content/tela_models")
hf_tmp = Path("/content/hf_tmp_tela")
files = []
dit = TELA_DIT_SPECS[resolved_quant]
files.append((dit["repo_id"], dit["hf_path"], dit["subfolder"], "model"))
for r_id, h_path, sub in TELA_SHARED_H3_FILES:
    files.append((r_id, h_path, sub, "model"))
if resolved_plato in PLATO_KEY_PRESETS:
    pk = PLATO_KEY_PRESETS[resolved_plato]
    files.append((pk["key_repo_id"], pk["key_hf_path"], "plato_keys", pk["key_repo_type"]))
    files.append((pk["encoder_repo_id"], pk["encoder_hf_path"], "text_encoders", pk["encoder_repo_type"]))
else:
    files.append((
        TELA_FULL_TEXT_ENCODER_32B["repo_id"],
        TELA_FULL_TEXT_ENCODER_32B["hf_path"],
        TELA_FULL_TEXT_ENCODER_32B["subfolder"],
        "model",
    ))

for idx, (r_id, h_path, sub, r_type) in enumerate(files, 1):
    target = models_root / sub / Path(h_path).name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file():
        print(f"⬇️ [{{idx}}/{{len(files)}}] Downloading {{r_id}}/{{h_path}}...", flush=True)
        got = Path(hf_hub_download(repo_id=r_id, filename=h_path, repo_type=r_type, local_dir=str(hf_tmp)))
        shutil.move(str(got), str(target))
        shutil.rmtree(hf_tmp, ignore_errors=True)

os.environ["TELA_MODELS"] = str(models_root)
doc_proc = subprocess.run([tela_bin, "doctor", "--json", "--models", str(models_root)], capture_output=True, text=True, check=False)
doctor = parse_tela_doctor_json(doc_proc.stdout)

print({_BOOTSTRAP_PREFIX!r} + json.dumps({{
    "ready": True,
    "engine": "tela",
    "tela_bin": tela_bin,
    "tela_version": {tela_version!r},
    "models_dir": str(models_root),
    "gpu_name": gpu_name,
    "compute_capability": list(cap),
    "vram_gb": vram_gb,
    "quant": resolved_quant,
    "plato_key": resolved_plato,
    "has_hf_token": {has_token!r},
    "doctor": doctor,
}}))
"""
    stdout = colab_exec_python(session, code, timeout=1200)
    return _extract_marked_json(stdout, _BOOTSTRAP_PREFIX)


def cmd_tela_video(
    *,
    prompt: str,
    ref_image: str = "",
    session: str = DEFAULT_SESSION,
    gpu: Optional[str] = "L4",
    high_mem: bool = False,
    seconds: float = 8.0,
    size: str = "832x480",
    quant: str = "auto",
    plato_key: str = "4b",
    steps: int = 6,
    seed: int = -1,
    upscaler: str = "none",
    tela_version: str = "0.6.3",
    prefix: str = "tela_h3",
    upload_to_drive: bool = True,
    save_local_dir: str = "",
    auto_stop: bool = False,
    idle_stop_minutes: Optional[int] = None,
    drive_backend: Optional[str] = None,
    rclone_remote: Optional[str] = None,
    repo_url: str = DEFAULT_REPO_URL,
) -> Dict[str, Any]:
    """Zero-browser MiniMax-H3 video+audio generation on Colab L4/G4 via sfumato-ai/tela + Plato Keys."""
    norm_gpu = validate_tela_gpu(gpu)
    storage = get_drive_storage(drive_backend, rclone_remote=rclone_remote)
    effective_local_dir = (save_local_dir or os.environ.get("KREA2_DEFAULT_OUTPUT_DIR") or "").strip()
    job_id = f"tela_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    sess_info = ensure_session(session, gpu=norm_gpu, high_mem=high_mem)

    try:
        boot_info = bootstrap_tela_env(
            session,
            quant=quant,
            plato_key=plato_key,
            tela_version=tela_version,
            repo_url=repo_url,
            storage=storage,
        )

        remote_ref_images: List[str] = []
        cleaned_ref = (ref_image or "").strip()
        if cleaned_ref:
            if cleaned_ref.startswith("/content/"):
                remote_ref_images.append(cleaned_ref)
            elif os.path.isfile(cleaned_ref):
                remote_ref = f"/content/tela_refs/{os.path.basename(cleaned_ref)}"
                upload_file_to_colab(session, cleaned_ref, remote_ref)
                remote_ref_images.append(remote_ref)
            else:
                raise FileNotFoundError(f"找不到參考圖片：{cleaned_ref}")

        resolved_quant = str(boot_info.get("quant") or "int4")
        resolved_plato = str(boot_info.get("plato_key") or "off")
        remote_out = f"/content/tela_out/{job_id}/{prefix}_{job_id}.mp4"

        render_code = f"""
import json, os, sys, time
from pathlib import Path
if "/content/krea2-persona-studio" not in sys.path:
    sys.path.insert(0, "/content/krea2-persona-studio")

from comfy_modular.tela_client import PLATO_KEY_PRESETS, run_tela_render_cli

pk_file = ""
te_file = ""
if {resolved_plato!r} in PLATO_KEY_PRESETS:
    pk = PLATO_KEY_PRESETS[{resolved_plato!r}]
    pk_file = pk["key_filename"]
    te_file = pk["encoder_filename"]

Path({remote_out!r}).parent.mkdir(parents=True, exist_ok=True)
t0 = time.time()
out_path = run_tela_render_cli(
    prompt={prompt!r},
    out_path={remote_out!r},
    tela_bin={boot_info["tela_bin"]!r},
    ref_images={remote_ref_images!r},
    seconds={float(seconds)!r},
    size={str(size)!r},
    quant={resolved_quant!r},
    steps={int(steps)!r},
    seed={int(seed)!r},
    plato_key=pk_file,
    text_encoder=te_file,
    upscaler={str(upscaler)!r},
    models_dir={boot_info["models_dir"]!r},
)
elapsed = round(time.time() - t0, 2)
print({_RESULT_PREFIX!r} + json.dumps({{
    "status": "done",
    "job_id": {job_id!r},
    "remote_path": str(out_path),
    "filename": out_path.name,
    "size_bytes": out_path.stat().st_size,
    "elapsed_sec": elapsed,
}}, ensure_ascii=False))
"""
        stdout = colab_exec_python(session, render_code, timeout=1800)
        res = _extract_marked_json(stdout, _RESULT_PREFIX)

        if effective_local_dir:
            os.makedirs(effective_local_dir, exist_ok=True)
            local_mp4 = os.path.join(effective_local_dir, res["filename"])
            download_file_from_colab(session, res["remote_path"], local_mp4)
            drive_dest = storage.upload_generated_file(local_mp4) if upload_to_drive else ""
            local_saved = local_mp4
        else:
            tmp_dir = tempfile.mkdtemp(prefix="tela_dl_")
            try:
                local_mp4 = os.path.join(tmp_dir, res["filename"])
                download_file_from_colab(session, res["remote_path"], local_mp4)
                drive_dest = storage.upload_generated_file(local_mp4) if upload_to_drive else ""
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            local_saved = ""

        idle_mins = _default_idle_stop_minutes() if idle_stop_minutes is None else int(idle_stop_minutes)
        watchdog = {"armed": False, "reason": "auto_stop"} if auto_stop else arm_idle_watchdog(session, idle_mins)

        out: Dict[str, Any] = {
            "status": "done",
            "engine": "tela",
            "session": session,
            "session_created": sess_info["created"],
            "gpu_name": boot_info.get("gpu_name"),
            "vram_gb": boot_info.get("vram_gb"),
            "quant": resolved_quant,
            "plato_key": resolved_plato,
            "size": size,
            "seconds": float(seconds),
            "elapsed_sec": res["elapsed_sec"],
            "filename": res["filename"],
            "size_bytes": res["size_bytes"],
            "drive_backend": storage.backend_name,
            "drive_dest": drive_dest,
            "generated_folder_url": storage.generated_folder_url() if upload_to_drive else "",
            "auto_stopped": auto_stop,
            "idle_watchdog": watchdog,
        }
        if local_saved:
            out["local_path"] = local_saved
        return out
    finally:
        if auto_stop:
            cmd_stop(session=session)


# ---------------------------------------------------------------------------
# Headless OAuth2 helpers (for fresh Antigravity Remote VMs)
# ---------------------------------------------------------------------------


def cmd_oauth_init() -> Dict[str, Any]:
    """Generate a Google OAuth2 authorization URL and persist the PKCE code_verifier locally."""
    py_bin = find_colab_python()
    script = f"""
import json, os
from importlib import resources
from google_auth_oauthlib.flow import InstalledAppFlow
from colab_cli import auth

config = json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text())
flow = InstalledAppFlow.from_client_config(config, auth.PUBLIC_SCOPES)
flow.redirect_uri = auth.REMOTE_REDIRECT_URI
auth_url, state = flow.authorization_url(prompt="consent", token_usage="remote")

state_path = {OAUTH_STATE_PATH!r}
os.makedirs(os.path.dirname(state_path), exist_ok=True)
with open(state_path, "w", encoding="utf-8") as f:
    json.dump({{"state": state, "code_verifier": flow.code_verifier}}, f)
os.chmod(state_path, 0o600)
print(json.dumps({{"auth_url": auth_url, "state_saved": True}}))
"""
    proc = subprocess.run([py_bin, "-c", script], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def cmd_oauth_exchange(
    *,
    env_var: str = "COLAB_OAUTH_CODE",
    drive_doc_name: str = "",
    trash_drive_doc: bool = True,
) -> Dict[str, Any]:
    """Exchange an authorization code (from env var or temporary Drive doc) for `~/.config/colab-cli/token.json`."""
    if not os.path.isfile(OAUTH_STATE_PATH):
        raise FileNotFoundError("找不到進行中的 OAuth state，請先執行 `oauth-init`。")

    tmp_code_file: Optional[str] = None
    doc_id = ""
    try:
        if drive_doc_name:
            folders = resolve_drive_root(create=False)
            root_id = folders.get("root_id")
            if not root_id:
                raise RuntimeError(f"找不到 Google Drive 的 {ROOT_FOLDER_NAME} 資料夾。")
            items = _extract_items(_run_gdrive(["readonly", "ls", root_id, "--max", "100", "--json"]))
            target = next(
                (it for it in items if str(it.get("name") or "").lower() == drive_doc_name.lower()),
                None,
            )
            if not target or not target.get("id"):
                raise FileNotFoundError(f"在 {ROOT_FOLDER_NAME} 找不到暫存檔案 '{drive_doc_name}'。")
            doc_id = str(target["id"])
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tf:
                tmp_code_file = tf.name
            if target.get("mimeType") == "application/vnd.google-apps.document":
                _run_gdrive(["readonly", "export", doc_id, tmp_code_file, "--format", "txt"])
            else:
                _run_gdrive(["readonly", "download", doc_id, "--out", tmp_code_file])
            raw_code = open(tmp_code_file, "r", encoding="utf-8-sig").read()
        else:
            raw_code = os.environ.get(env_var) or ""
            if not raw_code.strip():
                raise ValueError(f"未設定環境變數 {env_var}，也沒有指定 --drive-doc。")

        code = "".join(raw_code.split())
        py_bin = find_colab_python()
        script = f"""
import json, os
from importlib import resources
from google_auth_oauthlib.flow import InstalledAppFlow
from colab_cli import auth

with open({OAUTH_STATE_PATH!r}, "r", encoding="utf-8") as f:
    saved = json.load(f)

config = json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text())
flow = InstalledAppFlow.from_client_config(config, auth.PUBLIC_SCOPES)
flow.redirect_uri = auth.REMOTE_REDIRECT_URI
flow.code_verifier = saved["code_verifier"]
flow.oauth2session.scope = None
token = flow.fetch_token(code=os.environ["_COLAB_EXCHANGE_CODE"])
flow.oauth2session.scope = token.get("scope")
creds = flow.credentials

token_path = auth.LEGACY_TOKEN_PATH
os.makedirs(os.path.dirname(token_path), exist_ok=True)
with open(token_path, "w", encoding="utf-8") as f:
    f.write(creds.to_json())
os.chmod(token_path, 0o600)
print(json.dumps({{"ok": True, "valid": bool(creds.valid), "has_refresh_token": bool(creds.refresh_token)}}))
"""
        env = os.environ.copy()
        env["_COLAB_EXCHANGE_CODE"] = code
        proc = subprocess.run([py_bin, "-c", script], capture_output=True, text=True, check=True, env=env)
        result = json.loads(proc.stdout.strip())
        if doc_id and trash_drive_doc:
            _run_gdrive(["mutate", "trash", doc_id])
            result["drive_doc_trashed"] = True
        return result
    finally:
        if tmp_code_file and os.path.exists(tmp_code_file):
            os.remove(tmp_code_file)
        if os.path.exists(OAUTH_STATE_PATH):
            os.remove(OAUTH_STATE_PATH)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m pipeline.colab_cli_client",
        description="Zero-browser Krea 2 Colab GPU controller via google-colab-cli + gdrive/rclone",
    )
    parser.add_argument(
        "--drive-backend",
        default=None,
        choices=["auto", "gdrive", "rclone", "none"],
        help="Drive backup backend (default: env KREA2_DRIVE_BACKEND or auto)",
    )
    parser.add_argument(
        "--rclone-remote",
        default=None,
        help="rclone remote name when using rclone backend (default: env KREA2_RCLONE_REMOTE or gdrive)",
    )
    parser.add_argument(
        "--gcp-project",
        default="",
        help="Google Cloud project ID with colaboratory.googleapis.com enabled to bypass Issue #398 30s 503 (or env COLAB_GCP_PROJECT)",
    )
    parser.add_argument(
        "--save-gcp-project",
        action="store_true",
        help="Persist --gcp-project to ~/.config/colab-cli/public_api_project (mode 0600)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_st = sub.add_parser("status", help="Show Colab auth, CU balance, active sessions, and Drive LoRAs")
    p_st.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_st.add_argument("--no-loras", action="store_true")

    sub.add_parser("list-loras", help="List trained LoRAs available on Google Drive")

    p_up = sub.add_parser("up", help="Provision or reuse a Colab GPU session and bootstrap Krea 2 env")
    p_up.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_up.add_argument("--gpu", default="L4", help="T4 | L4 | G4 | A100 | H100 | CPU")
    p_up.add_argument("--high-mem", action="store_true")
    p_up.add_argument("--no-bootstrap", action="store_true")
    p_up.add_argument("--idle-stop-minutes", type=int, default=None, help="Auto-stop GPU after N idle minutes")
    p_up.add_argument("--repo-url", default=DEFAULT_REPO_URL)

    p_gen = sub.add_parser("generate", help="Generate Krea 2 images on Colab GPU, save locally, and back up to Drive")
    p_gen.add_argument("--prompt", required=True)
    p_gen.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_gen.add_argument("--gpu", default="L4", help="GPU to allocate if session is not running")
    p_gen.add_argument("--high-mem", action="store_true")
    p_gen.add_argument(
        "--model",
        default="turbo",
        help="turbo | raw | flux2-klein | z-image-turbo | qwen-image-turbo | HF repo id",
    )
    p_gen.add_argument("--resolution", default="896x1152")
    p_gen.add_argument("--num-images", type=int, default=2)
    p_gen.add_argument("--lora", default="", help="Drive LoRA name/project/ID, local path, or /content/... path")
    p_gen.add_argument("--lora-weight", type=float, default=0.95)
    p_gen.add_argument("--seed", type=int, default=-1)
    p_gen.add_argument("--steps", type=int, default=None)
    p_gen.add_argument("--cfg", type=float, default=None)
    p_gen.add_argument("--prefix", default="krea2")
    p_gen.add_argument("--no-drive-upload", action="store_true")
    p_gen.add_argument("--save-local", default="", help="Local folder to keep downloaded PNGs (e.g. for Discord upload)")
    p_gen.add_argument("--auto-stop", action="store_true", help="Automatically stop Colab VM immediately when done")
    p_gen.add_argument("--idle-stop-minutes", type=int, default=None, help="Auto-stop GPU after N idle minutes (VPS guard)")
    p_gen.add_argument("--repo-url", default=DEFAULT_REPO_URL)

    p_tr = sub.add_parser("train", help="Run Krea-2-Raw LoRA training + Turbo eval on Colab GPU")
    p_tr.add_argument("--project", required=True)
    p_tr.add_argument("--trigger", default="k2char")
    p_tr.add_argument("--subject", default="woman", choices=["woman", "man", "person"])
    p_tr.add_argument("--steps", type=int, default=1500)
    p_tr.add_argument("--rank", type=int, default=32, choices=[16, 32, 64])
    p_tr.add_argument("--stages", default="preprocess,caption,train,eval")
    p_tr.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_tr.add_argument("--gpu", default="A100")
    p_tr.add_argument("--high-mem", action="store_true")
    p_tr.add_argument("--local-photos-dir", default="")
    p_tr.add_argument("--save-local", default="", help="Optional local folder to keep downloaded BEST_LORA and eval images")
    p_tr.add_argument("--keep", action="store_true", help="Keep Colab VM alive after training (default: auto-stop)")
    p_tr.add_argument("--repo-url", default=DEFAULT_REPO_URL)

    p_att = sub.add_parser("attach", help="Adopt an existing untracked Colab runtime (e.g. Web UI L4/A100 or delayed 503 VM)")
    p_att.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_att.add_argument("--endpoint", default="", help="Optional server endpoint ID from `colab sessions`")
    p_att.add_argument("--gpu", default="", help="Optional accelerator filter (e.g. L4, A100)")

    p_tv = sub.add_parser(
        "tela-video",
        help="Zero-browser MiniMax-H3 video+audio via sfumato-ai/tela + Plato Keys on Colab L4/G4 (zero ComfyUI)",
    )
    p_tv.add_argument("--prompt", required=True, help="MiniMax-H3 structured prompt")
    p_tv.add_argument("--ref-image", default="", help="Optional local or /content/... reference portrait image")
    p_tv.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_tv.add_argument("--gpu", default="L4", help="L4 | G4 (A100/H100/T4 rejected before allocation)")
    p_tv.add_argument("--high-mem", action="store_true")
    p_tv.add_argument("--seconds", type=float, default=8.0)
    p_tv.add_argument("--size", default="832x480", help="WxH multiple of 32 (e.g. 832x480, 1280x704)")
    p_tv.add_argument("--quant", default="auto", choices=["auto", "int4", "int8", "nvfp4"])
    p_tv.add_argument("--plato-key", default="4b", choices=["off", "4b", "8b"])
    p_tv.add_argument("--steps", type=int, default=6)
    p_tv.add_argument("--seed", type=int, default=-1)
    p_tv.add_argument("--upscaler", default="none", choices=["none", "relayvsr", "seedvr2"])
    p_tv.add_argument("--tela-version", default="0.6.3")
    p_tv.add_argument("--prefix", default="tela_h3")
    p_tv.add_argument("--no-drive-upload", action="store_true")
    p_tv.add_argument("--save-local", default="", help="Local folder to keep downloaded MP4")
    p_tv.add_argument("--auto-stop", action="store_true", help="Automatically stop Colab VM immediately when done")
    p_tv.add_argument("--idle-stop-minutes", type=int, default=None)
    p_tv.add_argument("--repo-url", default=DEFAULT_REPO_URL)

    p_stop = sub.add_parser("stop", help="Stop Colab session and verify 0 active assignments")
    p_stop.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_stop.add_argument("--all", action="store_true", dest="stop_all")

    p_url = sub.add_parser("url", help="Print browser URL attaching to the active Colab session")
    p_url.add_argument("-s", "--session", default=DEFAULT_SESSION)

    sub.add_parser("oauth-init", help="Start headless remote OAuth2 flow and print authorization URL")
    p_ex = sub.add_parser("oauth-exchange", help="Complete OAuth2 flow using env var or Drive doc")
    p_ex.add_argument("--env-var", default="COLAB_OAUTH_CODE")
    p_ex.add_argument("--drive-doc", default="", help="Temp Google Doc name inside Krea2_AutoPipeline")
    p_ex.add_argument("--keep-drive-doc", action="store_true")

    p_wd = sub.add_parser("_watchdog", help=argparse.SUPPRESS)
    p_wd.add_argument("-s", "--session", default=DEFAULT_SESSION)
    p_wd.add_argument("--minutes", type=int, required=True)
    p_wd.add_argument("--expected-ts", type=float, required=True)

    args = parser.parse_args(argv)
    if (args.gcp_project or "").strip():
        os.environ["COLAB_GCP_PROJECT"] = args.gcp_project.strip()
        if args.save_gcp_project:
            save_colab_gcp_project(args.gcp_project.strip())

    if args.command == "status":
        out = cmd_status(
            args.session,
            include_loras=not args.no_loras,
            drive_backend=args.drive_backend,
            rclone_remote=args.rclone_remote,
        )
    elif args.command == "list-loras":
        storage = get_drive_storage(args.drive_backend, rclone_remote=args.rclone_remote)
        out = {"drive_storage": storage.describe(), "loras": storage.list_loras()}
    elif args.command == "up":
        out = cmd_up(
            session=args.session,
            gpu=args.gpu,
            high_mem=args.high_mem,
            bootstrap=not args.no_bootstrap,
            repo_url=args.repo_url,
            drive_backend=args.drive_backend,
            rclone_remote=args.rclone_remote,
            idle_stop_minutes=args.idle_stop_minutes,
        )
    elif args.command == "generate":
        out = cmd_generate(
            prompt=args.prompt,
            session=args.session,
            gpu=args.gpu,
            high_mem=args.high_mem,
            model=args.model,
            resolution=args.resolution,
            num_images=args.num_images,
            lora=args.lora,
            lora_weight=args.lora_weight,
            seed=args.seed,
            steps=args.steps,
            cfg=args.cfg,
            prefix=args.prefix,
            upload_to_drive=not args.no_drive_upload,
            save_local_dir=args.save_local,
            auto_stop=args.auto_stop,
            idle_stop_minutes=args.idle_stop_minutes,
            drive_backend=args.drive_backend,
            rclone_remote=args.rclone_remote,
            repo_url=args.repo_url,
        )
    elif args.command == "train":
        out = cmd_train(
            project=args.project,
            trigger=args.trigger,
            subject=args.subject,
            steps=args.steps,
            rank=args.rank,
            stages=args.stages,
            session=args.session,
            gpu=args.gpu,
            high_mem=args.high_mem,
            local_photos_dir=args.local_photos_dir,
            save_local_dir=args.save_local,
            auto_stop=not args.keep,
            drive_backend=args.drive_backend,
            rclone_remote=args.rclone_remote,
            repo_url=args.repo_url,
        )
    elif args.command == "attach":
        out = cmd_attach(
            session=args.session,
            endpoint=args.endpoint,
            accelerator=args.gpu or None,
        )
    elif args.command == "tela-video":
        out = cmd_tela_video(
            prompt=args.prompt,
            ref_image=args.ref_image,
            session=args.session,
            gpu=args.gpu,
            high_mem=args.high_mem,
            seconds=args.seconds,
            size=args.size,
            quant=args.quant,
            plato_key=args.plato_key,
            steps=args.steps,
            seed=args.seed,
            upscaler=args.upscaler,
            tela_version=args.tela_version,
            prefix=args.prefix,
            upload_to_drive=not args.no_drive_upload,
            save_local_dir=args.save_local,
            auto_stop=args.auto_stop,
            idle_stop_minutes=args.idle_stop_minutes,
            drive_backend=args.drive_backend,
            rclone_remote=args.rclone_remote,
            repo_url=args.repo_url,
        )
    elif args.command == "stop":
        out = cmd_stop(session=args.session, stop_all=args.stop_all)
    elif args.command == "url":
        proc = run_colab(["url", "-s", args.session], check=True)
        out = {"session": args.session, "url": _strip_keyring_warnings(proc.stdout)}
    elif args.command == "oauth-init":
        out = cmd_oauth_init()
    elif args.command == "oauth-exchange":
        out = cmd_oauth_exchange(
            env_var=args.env_var,
            drive_doc_name=args.drive_doc,
            trash_drive_doc=not args.keep_drive_doc,
        )
    elif args.command == "_watchdog":
        out = _run_idle_watchdog(args.session, args.minutes, args.expected_ts)
    else:
        return 1

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
