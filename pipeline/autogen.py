"""Stage 0 (Optional): Auto-generate consistent multi-angle character photos via Gemini API."""

from __future__ import annotations

import glob
import io
import os
import time
from typing import Optional

from PIL import Image

from .config import PipelineConfig, resolve_secret

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}

SHOT_RECIPES = [
    "close-up front-facing portrait, neutral relaxed expression, soft natural window light, blurred indoor room background, 85mm lens candid photo",
    "close-up 3/4 angle portrait looking slightly off-camera, gentle smile, warm afternoon sunlight, bokeh street background, 35mm film photography",
    "close-up side-profile portrait, calm expression, soft overcast outdoor daylight, park trees softly blurred behind",
    "close-up portrait wearing casual gray crew-neck t-shirt, soft smile, modern cafe interior background, warm ambient light",
    "close-up portrait in cool blue twilight light near a city window, serious natural gaze, sharp skin texture",
    "close-up slightly low-angle portrait, laughing naturally, bright sunny outdoor plaza, crisp natural shadows",
    "close-up portrait wearing thin-rim glasses and beige knit sweater, neutral expression, minimalist bright studio wall",
    "half-body shot wearing denim jacket over white tee, standing on a pedestrian crosswalk, cloudy daylight, 50mm lens",
    "half-body shot wearing olive linen shirt, sitting at a wooden desk by a window, relaxed candid posture",
    "half-body shot wearing dark navy blazer, subtle confident smile, modern glass office lobby background, soft diffused lighting",
    "half-body shot wearing sporty zip-up hoodie, looking back over shoulder, seaside boardwalk at golden hour",
    "half-body shot wearing black turtleneck sweater, holding a ceramic coffee cup, cozy bookstore aisle background",
    "full-body candid shot standing naturally on a city sidewalk, wearing casual trench coat, jeans and white sneakers, clear natural proportions",
    "full-body shot walking in an urban park pathway, wearing light summer shirt and trousers, dappled sunlight through trees",
    "full-body shot standing near an outdoor concrete staircase, wearing minimalist streetwear jacket and sneakers, overcast soft daylight",
    "full-body shot standing in a bright minimalist gallery space, wearing smart-casual outfit, balanced natural lighting",
]


def _extract_image(resp) -> Optional[Image.Image]:
    for cand in resp.candidates or []:
        for part in cand.content.parts or []:
            if getattr(part, "inline_data", None) and part.inline_data.data:
                return Image.open(io.BytesIO(part.inline_data.data)).convert("RGB")
    return None


def run_stage0_autogen(cfg: PipelineConfig, gemini_api_key: str = "") -> int:
    """Optionally generate a multi-angle character dataset into cfg.drive_input_dir."""
    if not cfg.enable_auto_character_gen:
        print("⏭️ 未開啟 Stage 0 自動建角，直接使用 Drive 內現有的照片。")
        return 0

    api_key = resolve_secret("GEMINI_API_KEY", gemini_api_key)
    if not api_key:
        raise ValueError(
            "❌ 已開啟 Stage 0 自動建角，但找不到 GEMINI_API_KEY！請設定於環境變數或 Colab Secrets。"
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    existing_refs = sorted(
        p
        for p in glob.glob(os.path.join(cfg.drive_input_dir, "*"))
        if os.path.splitext(p)[1].lower() in VALID_EXTS
    )

    anchor_path = os.path.join(cfg.drive_input_dir, "00_anchor_ref.jpg")
    if existing_refs:
        anchor_img = Image.open(existing_refs[0]).convert("RGB")
        print(
            f"🔒 偵測到基準臉參考圖：{os.path.basename(existing_refs[0])}，"
            "將以這張臉鎖定身份生成多角度組圖！"
        )
    else:
        print(f"✨ 先用 {cfg.gemini_image_model} 建立第 1 張『基準定妝臉』...")
        anchor_prompt = (
            f"Photorealistic candid close-up portrait of {cfg.character_design_prompt}. "
            "Front-facing, clear unobstructed face, natural daylight, neutral soft background, "
            "shot on 85mm camera, authentic skin pores and natural lighting, no studio airbrushing."
        )
        resp = client.models.generate_content(
            model=cfg.gemini_image_model,
            contents=[anchor_prompt],
            config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
        )
        anchor_img = _extract_image(resp)
        if anchor_img is None:
            raise RuntimeError("❌ 建立基準臉失敗，請檢查 GEMINI_API_KEY 權限或模型名稱。")
        anchor_img.save(anchor_path, "JPEG", quality=95)
        print(f"✅ 基準臉已儲存：{anchor_path}")

    target_count = min(int(cfg.auto_gen_num_images), len(SHOT_RECIPES))
    generated = 0
    print(f"🎬 開始依據基準臉生成 {target_count} 張多元角度／服裝／場景訓練組圖...")

    for idx in range(target_count):
        out_path = os.path.join(cfg.drive_input_dir, f"autogen_{idx + 1:02d}.jpg")
        if os.path.exists(out_path):
            print(f"  [{idx + 1}/{target_count}] 已存在，略過：{os.path.basename(out_path)}")
            continue

        shot = SHOT_RECIPES[idx]
        gen_prompt = (
            "Generate a new candid real-world photograph of the EXACT same person shown in the reference image. "
            "Keep the exact facial identity, bone structure, eyes, nose, lips, and age consistent, "
            f"while changing the scene to: {shot}. "
            "Natural realistic skin texture, authentic photography, no artificial smoothness, single person only."
        )
        try:
            resp = client.models.generate_content(
                model=cfg.gemini_image_model,
                contents=[anchor_img, gen_prompt],
                config=types.GenerateContentConfig(response_modalities=["IMAGE"]),
            )
            im = _extract_image(resp)
            if im is not None:
                im.save(out_path, "JPEG", quality=95)
                generated += 1
                print(f"  ✅ [{idx + 1}/{target_count}] 已生成：{os.path.basename(out_path)}")
            else:
                print(f"  ⚠️ [{idx + 1}/{target_count}] 未回傳圖片（可能觸發安全濾網），跳過。")
        except Exception as exc:
            print(f"  ⚠️ [{idx + 1}/{target_count}] 生成失敗：{exc}")
        time.sleep(1.5)

    print(f"🎉 Stage 0 完成！共新生成 {generated} 張，存放於：{cfg.drive_input_dir}")
    return generated
