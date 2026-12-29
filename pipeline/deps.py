"""Environment bootstrap: install ostris/ai-toolkit, Diffusers, Qwen3-VL, spandrel, InsightFace."""

from __future__ import annotations

import os
import subprocess
import sys

from .config import PipelineConfig, resolve_secret


def _run(cmd: str, cwd: str | None = None) -> None:
    print(f"▶ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def install_dependencies(cfg: PipelineConfig, hf_token: str = "") -> None:
    """Clone ostris/ai-toolkit, install required Python packages, and log into Hugging Face."""
    if not os.path.exists(cfg.ai_toolkit_dir):
        _run(f"git clone https://github.com/ostris/ai-toolkit.git {cfg.ai_toolkit_dir}")
        _run("git submodule update --init --recursive", cwd=cfg.ai_toolkit_dir)
    else:
        print("ℹ️ ai-toolkit 已存在，跳過 clone。")

    pip = f"{sys.executable} -m pip"
    _run(f"{pip} install -q -r {os.path.join(cfg.ai_toolkit_dir, 'requirements.txt')}")
    _run(
        f"{pip} install -q -U git+https://github.com/huggingface/diffusers.git "
        "transformers accelerate safetensors qwen-vl-utils pillow pyyaml huggingface_hub"
    )

    if cfg.enable_auto_character_gen:
        _run(f"{pip} install -q -U google-genai")

    if cfg.auto_upscale_lowres:
        _run(f"{pip} install -q spandrel")

    if cfg.enable_insightface_scoring:
        _run(f"{pip} install -q insightface onnxruntime-gpu opencv-python-headless numpy")

    token = resolve_secret("HF_TOKEN", hf_token)
    if token:
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)
        print("✅ Hugging Face 驗證登入完成！")
    else:
        print("⚠️ 尚未提供 HF_TOKEN（執行訓練／驗收前請確認已設定 HF_TOKEN）。")

    print("✅ 所有套件與環境設定完成！")
