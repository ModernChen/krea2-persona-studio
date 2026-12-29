"""Stage 3: Build ostris/ai-toolkit YAML config, run Krea-2-Raw LoRA training, verify lora_B convergence."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List

from .config import PipelineConfig, detect_gpu


def build_ai_toolkit_config(cfg: PipelineConfig, is_high_vram: bool) -> Dict[str, Any]:
    """Construct Krea-2-Raw LoRA training config adhering to Krea 2 best practices."""
    sample_prompts = [
        f"{cfg.trigger_word}, single {cfg.gender_or_subject}, close-up candid portrait, soft natural window light, shallow depth of field, film grain",
        f"{cfg.trigger_word}, single {cfg.gender_or_subject}, wearing a tailored black wool coat, walking on a rainy Tokyo street at night, neon reflections, 35mm photography",
        f"a candid portrait of a {cfg.gender_or_subject}, soft natural window light, shallow depth of field",
    ]

    return {
        "job": "extension",
        "config": {
            "name": cfg.project_name,
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": cfg.drive_ckpt_dir,
                    "device": "cuda:0",
                    "trigger_word": cfg.trigger_word,
                    "network": {
                        "type": "lora",
                        "linear": int(cfg.lora_rank),
                        "linear_alpha": int(cfg.lora_rank),
                    },
                    "save": {
                        "dtype": "float16",
                        "save_every": int(cfg.save_every_steps),
                        "max_step_saves_to_keep": 12,
                        "push_to_hub": False,
                    },
                    "datasets": [
                        {
                            "folder_path": cfg.clean_dataset_dir,
                            "caption_ext": "txt",
                            "caption_dropout_rate": 0.05,
                            "cache_latents_to_disk": True,
                            "resolution": [512, 768, 1024],
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "steps": int(cfg.train_steps),
                        "gradient_accumulation": 1,
                        "train_unet": True,
                        "train_text_encoder": False,  # Krea 2 requires False
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "timestep_type": "linear",  # Critical for Krea 2
                        "content_or_style": "balanced",
                        "optimizer": "adamw8bit",
                        "lr": float(cfg.learning_rate),
                        "optimizer_params": {
                            "weight_decay": 1e-5,
                        },
                        "diff_output_preservation": bool(cfg.enable_dop),
                        "diff_output_preservation_class": cfg.gender_or_subject,
                        "ema_config": {
                            "use_ema": False,
                            "ema_decay": 0.99,
                        },
                        "dtype": "bf16",
                        "skip_first_sample": True,
                    },
                    "model": {
                        "name_or_path": "krea/Krea-2-Raw",
                        "arch": "krea2",
                        "quantize": not is_high_vram,
                        "qtype": "qfloat8",
                        "quantize_te": True,
                        "low_vram": not is_high_vram,
                    },
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": int(cfg.save_every_steps) * 2,
                        "width": 1024,
                        "height": 1024,
                        "prompts": sample_prompts,
                        "neg": "",
                        "seed": int(cfg.eval_seed),
                        "walk_seed": False,
                        "guidance_scale": 4.0,
                        "sample_steps": 28,
                    },
                }
            ],
        },
    }


def run_stage3_train(cfg: PipelineConfig) -> List[str]:
    """Run Krea-2-Raw LoRA training via ostris/ai-toolkit and return valid checkpoint paths."""
    import torch
    import yaml
    from safetensors.torch import load_file

    cfg.ensure_directories()
    gpu_name, vram_gb, is_high_vram = detect_gpu()
    print(f"⚡ 訓練硬體：{gpu_name} ({vram_gb:.1f} GB) -> {'A100 高速模式' if is_high_vram else 'L4/24GB 量化模式'}")

    train_cfg = build_ai_toolkit_config(cfg, is_high_vram=is_high_vram)
    config_path = os.path.join(cfg.work_root, "krea2_auto_train.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(train_cfg, f, sort_keys=False, allow_unicode=True)

    shutil.copy2(config_path, os.path.join(cfg.drive_project_dir, "krea2_auto_train.yaml"))
    print(f"📝 訓練設定已產生：{config_path}")
    print("🚀 開始訓練 Krea-2-Raw LoRA（若 log 出現兩次載入資料集，為 DOP 防污染機制正常現象）...")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    run_py = os.path.join(cfg.ai_toolkit_dir, "run.py")
    subprocess.run([sys.executable, run_py, config_path], check=True, cwd=cfg.ai_toolkit_dir, env=env)

    saved_ckpts = sorted(glob.glob(os.path.join(cfg.drive_ckpt_dir, "**", "*.safetensors"), recursive=True))
    print(f"\n🔎 訓練完成！共找到 {len(saved_ckpts)} 個 Checkpoint，執行權重健康檢查：")
    valid_ckpts: List[str] = []

    for ckpt in saved_ckpts:
        sd = load_file(ckpt)
        b_tensors = [v for k, v in sd.items() if "lora_B" in k or "lora_up" in k]
        max_norm = max((t.float().abs().max().item() for t in b_tensors), default=0.0)
        status = "✅ 正常收斂" if max_norm > 1e-6 else "❌ 警告：lora_B 全為 0"
        print(f"  - {os.path.basename(ckpt)} | max |lora_B| = {max_norm:.5f} | {status}")
        if max_norm > 1e-6:
            valid_ckpts.append(ckpt)

    if not valid_ckpts:
        raise RuntimeError("❌ 所有 Checkpoint 皆未正常更新權重，請檢查訓練 Log！")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"✅ Stage 3 訓練完成！有效 Checkpoint 數量：{len(valid_ckpts)}")
    return valid_ckpts
