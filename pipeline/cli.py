"""Unified command-line entry point for the modular Krea 2 LoRA training pipeline."""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

from .config import PipelineConfig, load_config, resolve_secret

ALL_STAGES = ["autogen", "preprocess", "caption", "train", "eval"]


def parse_stages(raw: str) -> List[str]:
    cleaned = (raw or "all").strip().lower()
    if cleaned == "all":
        return list(ALL_STAGES)
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    invalid = [p for p in parts if p not in ALL_STAGES]
    if invalid:
        raise ValueError(f"不支援的階段名稱：{invalid}，可用階段：{ALL_STAGES}")
    return parts


def run_pipeline(cfg: PipelineConfig, stages: List[str]) -> None:
    cfg.ensure_directories()

    if any(s in stages for s in ("caption", "train", "eval")):
        token = resolve_secret("HF_TOKEN")
        if not token:
            raise ValueError(
                "❌ 找不到 HF_TOKEN！請在 Colab 左側『密鑰 (Secrets)』新增 HF_TOKEN 或設定環境變數。"
            )
        os.environ["HF_TOKEN"] = token
        os.environ["HUGGING_FACE_HUB_TOKEN"] = token

    print("=" * 64)
    print(f"🚀 Persona Studio — Krea 2 模組化自動管線 | 專案：{cfg.project_name}")
    print(f"📌 執行階段：{', '.join(stages)}")
    print(f"📁 照片來源：{cfg.drive_input_dir}")
    print(f"💾 輸出目錄：{cfg.drive_project_dir}")
    print("=" * 64)

    for stage in stages:
        print(f"\n--- ▶ Stage: {stage} ---")
        if stage == "autogen":
            from .autogen import run_stage0_autogen

            run_stage0_autogen(cfg)
        elif stage == "preprocess":
            from .preprocess import run_stage1_preprocess

            run_stage1_preprocess(cfg)
        elif stage == "caption":
            from .caption import run_stage2_caption

            run_stage2_caption(cfg)
        elif stage == "train":
            from .train_krea2 import run_stage3_train

            run_stage3_train(cfg)
        elif stage == "eval":
            from .evaluate import run_stage4_evaluate

            run_stage4_evaluate(cfg)

    print("\n" + "=" * 64)
    print(f"🎉 指定階段執行完畢！專案：{cfg.project_name}")
    print(f"🏆 冠軍 LoRA：{cfg.drive_best_dir}/{cfg.project_name}_BEST.safetensors")
    print(f"🖼️ 驗收總表與評分報告：{cfg.drive_eval_dir}")
    print("=" * 64)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.cli",
        description="Modular Krea 2 real-person LoRA training & Turbo evaluation pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Install ai-toolkit, diffusers, spandrel, insightface & HF login")
    p_setup.add_argument("--config", type=str, default=None, help="Path to config.json")

    p_run = sub.add_parser("run", help="Run all or selected pipeline stages")
    p_run.add_argument("--config", type=str, default=None, help="Path to config.json")
    p_run.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages: all | autogen,preprocess,caption,train,eval",
    )

    p_show = sub.add_parser("show-config", help="Print resolved JSON configuration")
    p_show.add_argument("--config", type=str, default=None, help="Path to config.json")

    args = parser.parse_args(argv)
    cfg = load_config(args.config)

    if args.command == "setup":
        from .deps import install_dependencies

        install_dependencies(cfg)
        return 0

    if args.command == "show-config":
        import json

        print(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "run":
        stages = parse_stages(args.stages)
        run_pipeline(cfg, stages)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
