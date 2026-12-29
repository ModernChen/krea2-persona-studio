"""Stage 1: Dataset cleaning, EXIF transpose, validation, and free Real-ESRGAN upscaling."""

from __future__ import annotations

import gc
import glob
import os
import shutil
import urllib.request
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

from .config import PipelineConfig

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
REALESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"


def _load_realesrgan(weights_dir: str = "/content/models/upscale"):
    import torch
    from spandrel import ModelLoader

    os.makedirs(weights_dir, exist_ok=True)
    weights_path = os.path.join(weights_dir, "RealESRGAN_x4plus.pth")
    if not os.path.exists(weights_path):
        print("⬇️ 偵測到低畫質照片，下載免費開源 RealESRGAN_x4plus.pth (~64MB)...")
        urllib.request.urlretrieve(REALESRGAN_URL, weights_path)

    loaded = ModelLoader().load_from_file(weights_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded.model.eval().to(device)
    return loaded, device


def _upscale_pil_tiled(pil_img: Image.Image, loaded, device: str, tile: int = 512, pad: int = 32) -> Image.Image:
    import torch

    scale = getattr(loaded, "scale", 4)
    arr = np.array(pil_img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    _, c, h, w = t.shape
    out = torch.zeros((1, c, h * scale, w * scale), dtype=torch.float32, device="cpu")

    with torch.inference_mode():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                y0 = max(y - pad, 0)
                x0 = max(x - pad, 0)
                y1 = min(y + tile + pad, h)
                x1 = min(x + tile + pad, w)
                patch = t[:, :, y0:y1, x0:x1]
                pred = loaded(patch).clamp(0.0, 1.0).cpu()
                oy0 = (y - y0) * scale
                ox0 = (x - x0) * scale
                oy1 = oy0 + min(tile, h - y) * scale
                ox1 = ox0 + min(tile, w - x) * scale
                out[
                    :,
                    :,
                    y * scale : min(y + tile, h) * scale,
                    x * scale : min(x + tile, w) * scale,
                ] = pred[:, :, oy0:oy1, ox0:ox1]

    out_np = (out.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(out_np)


def run_stage1_preprocess(cfg: PipelineConfig) -> Dict[str, object]:
    """Clean, EXIF-fix, optionally upscale low-res photos, and write clean JPGs into cfg.clean_dataset_dir."""
    cfg.ensure_directories()

    raw_files = sorted(
        p
        for p in glob.glob(os.path.join(cfg.drive_input_dir, "*"))
        if os.path.splitext(p)[1].lower() in VALID_EXTS
    )
    if not raw_files:
        raise RuntimeError(
            f"❌ 在 {cfg.drive_input_dir} 找不到任何圖片！\n"
            "請先上傳 15～30 張人物照片（或開啟 Stage 0 自動建角）。"
        )

    print(f"🔍 找到 {len(raw_files)} 張原始照片，開始檢查解析度與前處理...")
    for old_f in glob.glob(os.path.join(cfg.clean_dataset_dir, "*")):
        os.remove(old_f)

    sr_model = None
    sr_device = "cpu"
    upscaled_count = 0
    upscaled_preview_dir = os.path.join(cfg.drive_project_dir, "upscaled_preview")

    kept = 0
    skipped: List[Tuple[str, str]] = []

    for idx, src_path in enumerate(raw_files, start=1):
        try:
            with Image.open(src_path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                w, h = img.size
                min_allowed = 256 if cfg.auto_upscale_lowres else 384
                if min(w, h) < min_allowed:
                    skipped.append((os.path.basename(src_path), f"解析度過低 ({w}x{h})"))
                    continue

                did_upscale = False
                if cfg.auto_upscale_lowres and min(w, h) < int(cfg.upscale_min_short_side):
                    print(
                        f"  ✨ [{os.path.basename(src_path)}] 偵測到低解析度 ({w}x{h})，"
                        "執行 Real-ESRGAN 保真放大..."
                    )
                    if sr_model is None:
                        sr_model, sr_device = _load_realesrgan()
                    img = _upscale_pil_tiled(img, sr_model, sr_device)
                    did_upscale = True
                    upscaled_count += 1
                    w, h = img.size

                max_side = max(w, h)
                if max_side > int(cfg.max_image_side):
                    scale = float(cfg.max_image_side) / max_side
                    img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

                base_name = f"{idx:03d}"
                dst_img = os.path.join(cfg.clean_dataset_dir, f"{base_name}.jpg")
                img.save(dst_img, "JPEG", quality=95)
                kept += 1

                if did_upscale:
                    os.makedirs(upscaled_preview_dir, exist_ok=True)
                    img.save(
                        os.path.join(upscaled_preview_dir, f"{base_name}_upscaled.jpg"),
                        "JPEG",
                        quality=95,
                    )

                src_txt = os.path.splitext(src_path)[0] + ".txt"
                dst_txt = os.path.join(cfg.clean_dataset_dir, f"{base_name}.txt")
                if os.path.exists(src_txt) and not cfg.overwrite_existing_captions:
                    shutil.copy2(src_txt, dst_txt)
        except Exception as exc:
            skipped.append((os.path.basename(src_path), f"無法讀取: {exc}"))

    if sr_model is not None:
        del sr_model
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        print(f"✨ 共完成 {upscaled_count} 張低畫質原圖保真放大（已備份預覽至：{upscaled_preview_dir}）")

    print(f"✅ Stage 1 前處理完成：有效照片 {kept} 張，略過 {len(skipped)} 張。")
    for name, reason in skipped:
        print(f"   ⚠️ 略過 {name} -> {reason}")
    if kept < 8:
        print("⚠️ 提醒：照片少於 8 張，建議至少準備 15～25 張不同角度與服裝的照片效果最佳！")

    return {"kept": kept, "upscaled": upscaled_count, "skipped": skipped}
