"""Stage 2: Identity-safe auto-captioning with Qwen3-VL-4B-Instruct for Krea 2 LoRA training."""

from __future__ import annotations

import gc
import glob
import os
import shutil

from PIL import Image

from .config import PipelineConfig

CAPTION_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"


def run_stage2_caption(cfg: PipelineConfig) -> int:
    """Generate Krea 2 identity-safe captions (.txt) for all clean dataset images."""
    img_paths = sorted(glob.glob(os.path.join(cfg.clean_dataset_dir, "*.jpg")))
    if not img_paths:
        raise RuntimeError(f"❌ 在 {cfg.clean_dataset_dir} 找不到已前處理的照片，請先執行 preprocess 階段。")

    need_caption = [
        p
        for p in img_paths
        if cfg.overwrite_existing_captions or not os.path.exists(os.path.splitext(p)[0] + ".txt")
    ]

    if not cfg.run_auto_caption:
        print("⏭️ 已關閉自動打標，為沒有 .txt 的圖片補上預設觸發詞標籤...")
        for p in need_caption:
            txt_path = os.path.splitext(p)[0] + ".txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(f"{cfg.trigger_word}, a candid photo of a {cfg.gender_or_subject}")
        return len(need_caption)

    if not need_caption:
        print("ℹ️ 所有圖片皆已有 .txt 標註檔，跳過自動打標。")
        return 0

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    print(f"🤖 載入 {CAPTION_MODEL_ID}（與 Krea 2 共用快取），準備標註 {len(need_caption)} 張照片...")
    processor = AutoProcessor.from_pretrained(CAPTION_MODEL_ID)
    vlm = AutoModelForImageTextToText.from_pretrained(
        CAPTION_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    caption_instruction = (
        f"Describe this photo of a single {cfg.gender_or_subject} in ONE concise English paragraph "
        "for portrait LoRA training. Focus ONLY on variable scene details: framing (close-up, half-body, or full-body), "
        "camera angle, pose, facial expression, hairstyle styling/accessories, clothing, lighting, background, and camera focus/texture. "
        "CRITICAL RULE: Do NOT describe permanent identity traits such as ethnicity, age, face shape, eye color, nose/lips shape, or skin tone. "
        "Do NOT start with 'This image shows' or 'The photo depicts'. Output only the descriptive sentence."
    )

    for i, img_path in enumerate(need_caption, start=1):
        image = Image.open(img_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": caption_instruction},
                ],
            }
        ]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(vlm.device)

        with torch.inference_mode():
            out_ids = vlm.generate(**inputs, max_new_tokens=110, do_sample=False)
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        desc = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        desc = " ".join(desc.splitlines()).strip()

        final_caption = f"{cfg.trigger_word}, single {cfg.gender_or_subject}, {desc}"
        txt_path = os.path.splitext(img_path)[0] + ".txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(final_caption)

        if i <= 3 or i == len(need_caption):
            print(f"  [{i}/{len(need_caption)}] {os.path.basename(img_path)} -> {final_caption[:120]}...")

    caption_backup_dir = os.path.join(cfg.drive_project_dir, "captions_backup")
    os.makedirs(caption_backup_dir, exist_ok=True)
    for txt_file in glob.glob(os.path.join(cfg.clean_dataset_dir, "*.txt")):
        shutil.copy2(txt_file, os.path.join(caption_backup_dir, os.path.basename(txt_file)))

    del vlm, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"✅ Stage 2 自動打標完成並已備份至：{caption_backup_dir}")
    return len(need_caption)
