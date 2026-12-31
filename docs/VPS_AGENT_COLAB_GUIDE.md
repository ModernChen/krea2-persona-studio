---
doc_type: agent_operator_spec
title: "Krea 2 Persona Studio — Linux VPS + Discord Agent Operator Spec (google-colab-cli + rclone)"
version: "2.0"
target_repo: "ModernChen/krea2-persona-studio"
companion_human_guide: "vps_agent_colab_human_guide.html"
status: ready
---

# Krea 2 Persona Studio — Cloud VPS Agent Operator Specification

This document is the authoritative operating manual for an AI Agent running on a **Linux VPS connected to Discord** to operate **Google Colab GPUs (`L4` / `A100`)** via `google-colab-cli` and simultaneously back up all artifacts to **Google Drive** via `rclone`.

---

## 1. System Invariants & Hard Constraints

- **MUST** run every `pipeline.colab_cli_client` command with `cwd` set to the root of `krea2-persona-studio`.
- **MUST** pass `--save-local <dir>` (or export `KREA2_DEFAULT_OUTPUT_DIR`) on `generate` so downloaded PNG files remain on VPS disk for immediate attachment to Discord.
- **MUST** keep `idle_stop_minutes` armed (e.g. `KREA2_IDLE_STOP_MINUTES=10` or `--idle-stop-minutes 10`) on every `generate` / `up` call unless `--auto-stop` is passed, so forgotten Colab GPUs never burn Compute Units indefinitely.
- **MUST** inspect `status` before dispatching heavy GPU jobs to verify `authenticated == true`, `balance_cu > 0`, and available LoRAs + `trigger_word`.
- **MUST** pass `--auto-stop` (default on `train`) for long LoRA training jobs so the A100/L4 terminates even if training raises an exception.
- **NEVER** print, log, or echo `HF_TOKEN`, `COLAB_OAUTH_TOKEN_JSON`, `~/.config/colab-cli/token.json`, or `rclone.conf` into Discord channels or public logs.
- **NEVER** invoke interactive `colab drivemount`, `colab repl`, or bare `colab ssh` from an agent — Drive sync is handled out-of-band via `rclone` + chunked `colab upload` / `colab download`.
- **NEVER** pass an unvalidated GPU name (`--gpu` only accepts `T4`, `L4`, `G4`, `A100`, `H100`, or `CPU`).

---

## 2. Architecture & Data Flow

```text
[User on Mobile Discord]
        │  Natural language prompt / command
        ▼
[Linux VPS Agent (CPU-only, 24/7)]
  ├── CLI: python3 -m pipeline.colab_cli_client ...
  ├── Local output dir: $KREA2_DEFAULT_OUTPUT_DIR/*.png ──► Attach PNGs directly to Discord reply
  ├── Drive backup (rclone): gdrive:Krea2_AutoPipeline/ ──► Backup generated/ & outputs/<proj>/BEST_LORA/
  ├── Idle Watchdog: auto `colab stop -s krea2` after N idle minutes
  └── Colab Control Plane (google-colab-cli over HTTPS/WS)
          │
          ▼
[Google Colab GPU Runtime (L4 24GB / A100 40-80GB)]
  ├── /content/krea2-persona-studio  (auto git clone/pull)
  ├── /content/.hf_token             (mode 0600, auto-injected)
  ├── /content/loras/*.safetensors   (chunked 16MiB SHA-256 upload, dedup-skipped on reuse)
  ├── Warm IPython Kernel globals["_KREA2_ENGINES"] (keeps 12.9B Krea 2 hot in VRAM across prompts)
  └── /content/krea2_out/<job_id>/   (PNG + JSON metadata downloaded to VPS)
```

---

## 3. One-Time Linux VPS Provisioning (Human or Setup Agent)

Run once on the Ubuntu/Debian Linux VPS:

```bash
# 1. Clone repository
git clone https://github.com/ModernChen/krea2-persona-studio.git ~/krea2-persona-studio
cd ~/krea2-persona-studio

# 2. Install uv + official google-colab-cli
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install google-colab-cli

# 3. Install & authorize rclone for Google Drive backup (name remote: "gdrive")
sudo apt-get update && sudo apt-get install -y rclone
rclone config
# -> New remote -> name: gdrive -> storage: drive -> scope: 1 (Full access) -> follow auth flow
# Verify Drive access:
rclone lsd gdrive:Krea2_AutoPipeline

# 4. One-time Colab OAuth2 login (remote copy-paste flow, works headless over SSH)
python3 -m pipeline.colab_cli_client oauth-init
# Open printed auth_url in browser -> approve -> copy code
COLAB_OAUTH_CODE="<paste_one_time_code>" python3 -m pipeline.colab_cli_client oauth-exchange

# 5. Persist environment variables for the VPS Agent process (e.g. ~/.bashrc or systemd EnvironmentFile)
cat <<'EOF' > ~/.config/krea2-colab/vps.env
export PATH="$HOME/.local/bin:$PATH"
export HF_TOKEN="hf_your_token_here"
export KREA2_DRIVE_BACKEND="rclone"
export KREA2_RCLONE_REMOTE="gdrive"
export KREA2_DRIVE_ROOT="Krea2_AutoPipeline"
export KREA2_DEFAULT_OUTPUT_DIR="/var/tmp/krea2_discord_out"
export KREA2_IDLE_STOP_MINUTES="10"
EOF
chmod 600 ~/.config/krea2-colab/vps.env
```

> **Container / Ephemeral Secret Alternative**: If running inside Docker without persistent `~/.config/colab-cli/token.json`, pass the JSON string via env var `COLAB_OAUTH_TOKEN_JSON`; `colab_cli_client` automatically materializes `~/.config/colab-cli/token.json` (`chmod 0600`) on first call.

### Pre-flight Acceptance Check
```bash
source ~/.config/krea2-colab/vps.env
cd ~/krea2-persona-studio
python3 -m pipeline.colab_cli_client status
```
Expected assertions:
- `colab_installed == true`
- `authenticated == true`
- `drive_storage.backend == "rclone"`
- `usage.balance_cu > 0`

---

## 4. Exact CLI Interface & JSON Output Contracts

All commands print **pure JSON** to `stdout` and exit `0` on success.

### 4.1 Check Status, Compute Units & Available LoRAs
```bash
python3 -m pipeline.colab_cli_client status
```
Output schema:
```json
{
  "mode": "colab-cli",
  "session": "krea2",
  "colab_installed": true,
  "authenticated": true,
  "email": "user@gmail.com",
  "drive_storage": { "backend": "rclone", "remote": "gdrive", "root_folder": "Krea2_AutoPipeline" },
  "usage": { "balance_cu": 199.37, "usage_rate_per_hr": 0.0, "active_assignments": 0 },
  "session_online": false,
  "generated_folder_url": "gdrive:Krea2_AutoPipeline/generated",
  "available_loras": [
    {
      "project": "anna_v1",
      "filename": "anna_v1_BEST.safetensors",
      "file_id": "...",
      "rclone_path": "gdrive:Krea2_AutoPipeline/outputs/anna_v1/BEST_LORA/anna_v1_BEST.safetensors",
      "size": 204800000,
      "trigger_word": "annk2",
      "subject": "woman"
    }
  ]
}
```

### 4.2 Generate Images (Discord Direct Attach + Simultaneous Drive Backup)
Translate user intent to a photorealistic English prompt.
Aspect-ratio mapping:
- `1:1` -> `1024x1024`
- `3:4` (portrait / mobile default) -> `896x1152`
- `4:3` -> `1152x896`
- `9:16` -> `768x1344`
- `16:9` -> `1344x768`

If the user specifies a trained character LoRA:
1. Resolve matching entry from `available_loras` (or `list-loras`).
2. Prepend `<trigger_word>, single <subject>, ` to `--prompt`.
3. Pass `--lora <project_or_filename>` and `--lora-weight 0.95`.

Command:
```bash
python3 -m pipeline.colab_cli_client generate \
  --prompt "<English photorealistic prompt>" \
  --gpu L4 \
  --model turbo \
  --resolution 896x1152 \
  --num-images 2 \
  --lora "<optional project/filename/local_path>" \
  --lora-weight 0.95 \
  --save-local "${KREA2_DEFAULT_OUTPUT_DIR:-/var/tmp/krea2_discord_out}" \
  --idle-stop-minutes 10
```
- Add `--auto-stop` if the user explicitly says "one-shot / stop immediately after generating".
- Add `--seed <int>` when user asks to keep or iterate on a previous seed.
- First cold run on L4 takes ~2–3 min (provision + install diffusers + download Krea 2 Turbo). Subsequent prompts on the same warm session finish in **~10–15 sec** because `globals()["_KREA2_ENGINES"]` stays loaded in VRAM.

Output schema:
```json
{
  "status": "done",
  "job_id": "job_20261231_032000_a1b2c3",
  "model": "krea/Krea-2-Turbo",
  "width": 896,
  "height": 1152,
  "gpu_name": "NVIDIA L4",
  "drive_backend": "rclone",
  "drive_uploaded": ["krea2_20261231_032000_01_seed42.png"],
  "generated_folder_url": "gdrive:Krea2_AutoPipeline/generated",
  "local_files": ["/var/tmp/krea2_discord_out/krea2_20261231_032000_01_seed42.png"],
  "files": [{ "filename": "...", "seed": 42, "elapsed_sec": 8.4 }],
  "idle_watchdog": { "armed": true, "idle_stop_minutes": 10, "watchdog_pid": 12345 }
}
```
**Agent Post-Action (Discord)**:
1. Attach every path in `local_files` directly as image files in the Discord reply.
2. Include `seed`, resolution, GPU name, and confirm Drive backup (`drive_uploaded`).
3. Note that the GPU remains warm for 10 minutes for fast follow-up tweaks and will **auto-stop** if idle (or stop immediately if the user replies "關機" / "stop").

### 4.3 Remote Krea-2-Raw LoRA Training (Auto-Stops by Default)
```bash
python3 -m pipeline.colab_cli_client train \
  --project "<project_slug>" \
  --trigger "<trigger_word>" \
  --subject woman \
  --gpu A100 \
  --steps 1500 \
  --rank 32 \
  --stages preprocess,caption,train,eval \
  --save-local /var/tmp/krea2_train_out
```
- Pulls photos from `Krea2_AutoPipeline/input_photos/` via `rclone` (or pass `--local-photos-dir <dir>` if photos were uploaded via Discord).
- Automatically uploads `BEST_LORA/<project>_BEST.safetensors`, `config.json`, and `turbo_eval/` to Google Drive (`rclone`), saves local copies to `--save-local`, and calls `colab stop` in `finally`.
- Agent should attach the `turbo_eval/` contact sheet PNG from `local_eval_files` to Discord when complete.

### 4.4 Explicit GPU Shutdown
```bash
python3 -m pipeline.colab_cli_client stop -s krea2
# Emergency stop all sessions:
python3 -m pipeline.colab_cli_client stop --all
```
Verify `remaining_active_assignments == 0` and report `balance_cu` to Discord.

---

## 5. Error Handling & Recovery Matrix

| Symptom / Error | Root Cause | Agent Recovery Action |
| --- | --- | --- |
| `HF_TOKEN` 401 / gated repo error | Missing `HF_TOKEN` or unaccepted model terms | Remind user to accept `krea/Krea-2-Turbo` & `krea/Krea-2-Raw` on Hugging Face and verify `HF_TOKEN` in `vps.env`. |
| HTTP 400 on `colab new --gpu A100` | Insufficient Colab tier/quota for A100 | Retry once with `--gpu L4` (or notify user of `balance_cu`). |
| `authenticated: false` / HTTP 401 | Expired or revoked OAuth token | Run `oauth-init`, DM the auth link to user, complete `oauth-exchange`. |
| `drive_storage.backend == "none"` | `rclone` remote not configured | Continue saving `local_files` for Discord, warn user to run `rclone config` named `gdrive`. |
| Idle VM still running after crash | Process killed before `finally` | Run `python3 -m pipeline.colab_cli_client stop --all` and confirm `remaining_active_assignments == 0`. |

---

## 6. Phased Deployment & Verification Checklist

1. **Phase 1 — VPS Dependencies**: Install `uv`, `google-colab-cli`, `rclone`, clone `ModernChen/krea2-persona-studio`. Verify `python3 -m unittest discover -s tests` exits `0` (`53 tests OK`).
2. **Phase 2 — Credentials & Storage**: Configure `rclone` (`gdrive`), complete `oauth-init`/`oauth-exchange`, set `HF_TOKEN` in `~/.config/krea2-colab/vps.env`. Verify `python3 -m pipeline.colab_cli_client status` shows `authenticated: true` and `drive_storage.backend: "rclone"`.
3. **Phase 3 — Live End-to-End Smoke Test**: Run 1-image `generate --gpu L4 --num-images 1 --auto-stop`, verify local PNG exists in `KREA2_DEFAULT_OUTPUT_DIR`, verify file appears in `gdrive:Krea2_AutoPipeline/generated/`, and verify `remaining_active_assignments == 0`.
4. **Phase 4 — Discord Agent Wiring**: Load this file (`docs/VPS_AGENT_COLAB_GUIDE.md`) into the VPS Discord Agent's system prompt / skills folder and test a natural-language Discord request.

---

## 7. Open Decisions

- `DEC-01`: **rclone remote name** — Default is `gdrive` (`KREA2_RCLONE_REMOTE=gdrive`). If the VPS already uses another `rclone` remote name (e.g. `my_drive`), update `KREA2_RCLONE_REMOTE` in `vps.env`.
- `DEC-02`: **Idle auto-stop timeout** — Recommended default is `10` minutes (`KREA2_IDLE_STOP_MINUTES=10`) to balance warm-kernel fast iteration (~15s/image) against Compute Unit cost; set `0` + `--auto-stop` for strict zero-idle billing.
- `DEC-03`: **Discord file size limit** — Single Krea 2 PNG at `896x1152` is typically 1.5–3.5 MB (well within Discord's 10 MB free attachment limit). For multi-image batches (>4 images), attach in groups or upload a compressed JPEG preview while full PNG stays on Google Drive.
