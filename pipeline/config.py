"""Configuration dataclass, JSON loader, directory setup, and GPU detection."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, Optional, Tuple


@dataclass
class PipelineConfig:
    # Core project settings
    project_name: str = "my_krea2_portrait_v1"
    trigger_word: str = "k2char"
    gender_or_subject: str = "woman"

    # Storage paths
    drive_input_dir: str = "/content/drive/MyDrive/Krea2_AutoPipeline/input_photos"
    drive_output_root: str = "/content/drive/MyDrive/Krea2_AutoPipeline/outputs"
    work_root_base: str = "/content/work"
    ai_toolkit_dir: str = "/content/ai-toolkit"
    comfyui_lora_drive_dir: str = ""

    # Stage 0: Optional Gemini Nano Banana 3 auto character generation
    enable_auto_character_gen: bool = False
    gemini_image_model: str = "gemini-nano-banana-3"
    character_design_prompt: str = (
        "A 25-year-old Taiwanese woman with natural soft features, "
        "shoulder-length dark brown hair, warm expressive eyes, subtle freckles, "
        "natural realistic skin texture, candid photography look"
    )
    auto_gen_num_images: int = 16

    # Stage 1: Preprocessing & free Real-ESRGAN upscaling
    auto_upscale_lowres: bool = True
    upscale_min_short_side: int = 1024
    max_image_side: int = 1536

    # Stage 2: Qwen3-VL auto-captioning
    run_auto_caption: bool = True
    overwrite_existing_captions: bool = False

    # Stage 3: Krea-2-Raw LoRA training
    train_steps: int = 1500
    save_every_steps: int = 250
    lora_rank: int = 32
    learning_rate: float = 0.0001
    enable_dop: bool = True

    # Stage 4: Krea-2-Turbo eval + InsightFace scoring
    run_turbo_eval: bool = True
    enable_insightface_scoring: bool = True
    eval_lora_weight: float = 1.0
    eval_seed: int = 42
    max_ckpts_to_eval: int = 5

    # Stage 5: Runtime management
    auto_disconnect_when_done: bool = False

    @property
    def work_root(self) -> str:
        return os.path.join(self.work_root_base, self.project_name)

    @property
    def clean_dataset_dir(self) -> str:
        return os.path.join(self.work_root, "dataset")

    @property
    def drive_project_dir(self) -> str:
        return os.path.join(self.drive_output_root, self.project_name)

    @property
    def drive_ckpt_dir(self) -> str:
        return os.path.join(self.drive_project_dir, "checkpoints")

    @property
    def drive_eval_dir(self) -> str:
        return os.path.join(self.drive_project_dir, "turbo_eval")

    @property
    def drive_best_dir(self) -> str:
        return os.path.join(self.drive_project_dir, "BEST_LORA")

    def ensure_directories(self) -> None:
        for d in [
            self.work_root,
            self.clean_dataset_dir,
            self.drive_input_dir,
            self.drive_project_dir,
            self.drive_ckpt_dir,
            self.drive_eval_dir,
            self.drive_best_dir,
        ]:
            os.makedirs(d, exist_ok=True)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_config(
    config_path: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> PipelineConfig:
    """Load PipelineConfig from an optional JSON file and apply non-None overrides."""
    valid_keys = {f.name for f in fields(PipelineConfig)}
    merged: Dict[str, Any] = {}

    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict):
            for k, v in raw.items():
                if k in valid_keys and v is not None:
                    merged[k] = v

    if overrides:
        for k, v in overrides.items():
            if k in valid_keys and v is not None:
                merged[k] = v

    return PipelineConfig(**merged)


def detect_gpu() -> Tuple[str, float, bool]:
    """Return (gpu_name, vram_gb, is_high_vram) and verify CUDA availability."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "❌ 未偵測到 GPU！請點右上角『變更執行階段類型』切換為 L4 或 A100 GPU。"
        )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    is_high_vram = vram_gb >= 38.0  # A100 40GB / 80GB
    return gpu_name, vram_gb, is_high_vram


def resolve_secret(name: str, fallback: str = "") -> str:
    """Resolve secret from fallback -> env var -> Colab userdata."""
    val = (fallback or "").strip()
    if val:
        return val
    env_val = (os.environ.get(name) or "").strip()
    if env_val:
        return env_val
    try:
        from google.colab import userdata  # type: ignore

        return (userdata.get(name) or "").strip()
    except Exception:
        return ""
