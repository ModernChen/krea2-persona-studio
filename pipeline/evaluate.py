"""Stage 4: Krea-2-Turbo (8-step) evaluation, InsightFace ArcFace scoring, comparison grid & winner picker."""

from __future__ import annotations

import gc
import glob
import json
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

from .config import PipelineConfig, detect_gpu


def build_eval_suite(cfg: PipelineConfig) -> List[Tuple[str, str]]:
    """Return the 4-prompt acceptance test suite (in-dist, 2x generalization, no-trigger control)."""
    return [
        (
            "1_InDist_Portrait",
            f"{cfg.trigger_word}, single {cfg.gender_or_subject}, natural studio close-up portrait, soft daylight, crisp eye details, 85mm lens photo",
        ),
        (
            "2_Gen_NewScene",
            f"{cfg.trigger_word}, single {cfg.gender_or_subject}, wearing a beige trench coat, sitting at an outdoor Parisian coffee shop in golden hour sunlight, candid 35mm film photo",
        ),
        (
            "3_Gen_ActionStyle",
            f"{cfg.trigger_word}, single {cfg.gender_or_subject}, wearing sporty jacket on a windy seaside boardwalk at sunset, warm cinematic lighting, sharp focus",
        ),
        (
            "4_Control_NoTrigger",
            f"a candid outdoor portrait of a random {cfg.gender_or_subject} in a coffee shop, natural daylight, 35mm photo",
        ),
    ]


def _render_comparison_grid(
    eval_suite: List[Tuple[str, str]],
    row_labels: List[str],
    rows_images: List[List[Any]],
    winner_name: str,
    score_map: Dict[str, Dict[str, Any]],
):
    from PIL import Image, ImageDraw, ImageFont

    thumb = 512
    header_h = 52
    label_w = 280
    cols = len(eval_suite)
    rows = len(rows_images)

    grid = Image.new("RGB", (label_w + cols * thumb, header_h + rows * thumb), (22, 22, 26))
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()

    for c_idx, (tag, _) in enumerate(eval_suite):
        draw.text((label_w + c_idx * thumb + 12, 18), tag, fill=(240, 240, 245), font=font)

    for r_idx, (r_label, r_imgs) in enumerate(zip(row_labels, rows_images)):
        y0 = header_h + r_idx * thumb
        is_winner = r_label == winner_name
        label_color = (255, 215, 0) if is_winner else (235, 235, 240)
        title_line = f"[WINNER] {r_label}" if is_winner else r_label
        draw.text((12, y0 + thumb // 2 - 22), title_line[:32], fill=label_color, font=font)
        if r_label in score_map:
            s = score_map[r_label]
            draw.text((12, y0 + thumb // 2 + 2), f"Score: {s['final_score']:.3f}", fill=label_color, font=font)
            draw.text(
                (12, y0 + thumb // 2 + 20),
                f"Sim: {s['avg_likeness']:.3f} | Leak: {s['control_leak']:.3f}",
                fill=(180, 190, 205),
                font=font,
            )

        for c_idx, im in enumerate(r_imgs):
            resized = im.resize((thumb, thumb), Image.Resampling.LANCZOS)
            grid.paste(resized, (label_w + c_idx * thumb, y0))

    return grid


def run_stage4_evaluate(cfg: PipelineConfig) -> Optional[Dict[str, Any]]:
    """Verify checkpoints on Krea-2-Turbo, score with InsightFace, save comparison grid & BEST_LORA."""
    if not cfg.run_turbo_eval:
        print("⏭️ 已設定跳過 Turbo 自動驗收測試。")
        return None

    import torch
    from diffusers import Krea2Pipeline

    from .infer import optimize_krea2_memory

    cfg.ensure_directories()
    _, vram_gb, is_high_vram = detect_gpu()

    all_ckpts = sorted(glob.glob(os.path.join(cfg.drive_ckpt_dir, "**", "*.safetensors"), recursive=True))
    if not all_ckpts:
        raise FileNotFoundError(f"❌ 在 {cfg.drive_ckpt_dir} 找不到任何 .safetensors 檔案！")

    eval_ckpts = all_ckpts[-int(cfg.max_ckpts_to_eval) :]
    print(f"🧪 準備在 Krea-2-Turbo（8 steps / CFG 0.0）上驗收 {len(eval_ckpts)} 個 Checkpoint：")
    for c in eval_ckpts:
        print("  •", os.path.basename(c))

    eval_suite = build_eval_suite(cfg)

    print("⬇️ 載入 krea/Krea-2-Turbo 推論管線...")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = Krea2Pipeline.from_pretrained("krea/Krea-2-Turbo", torch_dtype=dtype)
    mem_mode = optimize_krea2_memory(pipe, vram_gb=vram_gb, dtype=dtype)
    print(f"  ⚡ Turbo 驗收記憶體模式：{mem_mode}")

    gen_device = "cuda" if is_high_vram else "cpu"
    rows_images: List[List[Any]] = []
    row_labels: List[str] = []
    ckpt_gen_paths: Dict[str, Dict[str, str]] = {}

    # 1. Base control (no LoRA)
    print("🎨 [Base 無 LoRA] 生成基準對照圖...")
    base_row: List[Any] = []
    for tag, prompt in eval_suite:
        gen = torch.Generator(device=gen_device).manual_seed(int(cfg.eval_seed))
        img = pipe(
            prompt=prompt,
            width=1024,
            height=1024,
            num_inference_steps=8,
            guidance_scale=0.0,
            generator=gen,
        ).images[0]
        img.save(os.path.join(cfg.drive_eval_dir, f"00_BASE_{tag}.jpg"), quality=95)
        base_row.append(img)
    rows_images.append(base_row)
    row_labels.append("BASE (No LoRA)")

    # 2. Evaluate each checkpoint
    for ckpt_path in eval_ckpts:
        ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
        print(f"🎨 [{ckpt_name}] 載入 LoRA (weight={cfg.eval_lora_weight}) 並生成驗收圖...")
        pipe.unload_lora_weights()
        pipe.load_lora_weights(ckpt_path, adapter_name="portrait")
        pipe.set_adapters(["portrait"], adapter_weights=[float(cfg.eval_lora_weight)])

        ckpt_row: List[Any] = []
        ckpt_gen_paths[ckpt_path] = {}
        for tag, prompt in eval_suite:
            gen = torch.Generator(device=gen_device).manual_seed(int(cfg.eval_seed))
            img = pipe(
                prompt=prompt,
                width=1024,
                height=1024,
                num_inference_steps=8,
                guidance_scale=0.0,
                generator=gen,
            ).images[0]
            out_path = os.path.join(cfg.drive_eval_dir, f"{ckpt_name}_{tag}.jpg")
            img.save(out_path, quality=95)
            ckpt_row.append(img)
            ckpt_gen_paths[ckpt_path][tag] = out_path

        rows_images.append(ckpt_row)
        row_labels.append(ckpt_name)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # 3. InsightFace (ArcFace) automatic identity scoring & winner selection
    winner_ckpt = eval_ckpts[-1]
    score_map: Dict[str, Dict[str, Any]] = {}
    rankings: List[Dict[str, Any]] = []

    if cfg.enable_insightface_scoring:
        print("\n🧠 載入 InsightFace (buffalo_l) 計算五官餘弦相似度並自動排名...")
        import cv2
        import numpy as np
        from insightface.app import FaceAnalysis

        fa = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        fa.prepare(ctx_id=0, det_size=(640, 640))

        def get_largest_face_emb(path: str) -> Optional[np.ndarray]:
            bgr = cv2.imread(path)
            if bgr is None:
                return None
            faces = fa.get(bgr)
            if not faces:
                return None
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            emb = face.normed_embedding
            return emb / (np.linalg.norm(emb) + 1e-8)

        ref_sources = sorted(glob.glob(os.path.join(cfg.clean_dataset_dir, "*.jpg")))
        if not ref_sources:
            ref_sources = sorted(glob.glob(os.path.join(cfg.drive_input_dir, "*")))

        ref_embs = [e for rp in ref_sources if (e := get_largest_face_emb(rp)) is not None]

        if not ref_embs:
            print("⚠️ 訓練集照片無法偵測到清晰人臉，略過自動評分，預設採用最後一個 Checkpoint。")
        else:
            ref_centroid = np.mean(ref_embs, axis=0)
            ref_centroid = ref_centroid / (np.linalg.norm(ref_centroid) + 1e-8)
            print(f"  ✅ 已從 {len(ref_embs)} 張原始照片建立人物基準五官特徵向量。")

            for ckpt_path in eval_ckpts:
                ckpt_name = os.path.splitext(os.path.basename(ckpt_path))[0]
                paths = ckpt_gen_paths[ckpt_path]

                trig_sims: List[float] = []
                for tag in ["1_InDist_Portrait", "2_Gen_NewScene", "3_Gen_ActionStyle"]:
                    e = get_largest_face_emb(paths[tag])
                    if e is not None:
                        trig_sims.append(float(np.dot(e, ref_centroid)))
                avg_likeness = float(np.mean(trig_sims)) if trig_sims else 0.0

                ctrl_e = get_largest_face_emb(paths["4_Control_NoTrigger"])
                ctrl_leak = float(np.dot(ctrl_e, ref_centroid)) if ctrl_e is not None else 0.0

                leak_penalty = max(0.0, ctrl_leak - 0.35) * 0.8
                final_score = avg_likeness - leak_penalty

                rec = {
                    "checkpoint": ckpt_name,
                    "path": ckpt_path,
                    "avg_likeness": round(avg_likeness, 4),
                    "control_leak": round(ctrl_leak, 4),
                    "final_score": round(final_score, 4),
                }
                rankings.append(rec)
                score_map[ckpt_name] = rec

            rankings.sort(key=lambda x: x["final_score"], reverse=True)
            winner_ckpt = rankings[0]["path"]

            print("\n📊 === InsightFace 自動評分排行榜（越高越像且越不污染底模）===")
            for rank_i, r in enumerate(rankings, start=1):
                crown = "🏆 [冠軍]" if rank_i == 1 else f"#{rank_i}     "
                print(
                    f"  {crown} {r['checkpoint']} | "
                    f"綜合分: {r['final_score']:.3f} | "
                    f"五官相似度: {r['avg_likeness']:.3f} | "
                    f"無觸發詞污染度: {r['control_leak']:.3f}"
                )

            report_path = os.path.join(cfg.drive_eval_dir, f"{cfg.project_name}_eval_report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump({"winner": rankings[0], "rankings": rankings}, f, ensure_ascii=False, indent=2)
            print(f"📄 評分報告已存檔：{report_path}")

    # 4. Save visual comparison grid
    winner_name = os.path.splitext(os.path.basename(winner_ckpt))[0]
    grid = _render_comparison_grid(eval_suite, row_labels, rows_images, winner_name, score_map)
    grid_path = os.path.join(cfg.drive_eval_dir, f"{cfg.project_name}_comparison_grid.jpg")
    grid.save(grid_path, quality=92)
    print(f"\n✅ 驗收對比總表已存回 Google Drive：{grid_path}")

    # 5. Copy BEST LoRA to BEST_LORA/ and optional ComfyUI loras folder
    best_dst = os.path.join(cfg.drive_best_dir, f"{cfg.project_name}_BEST.safetensors")
    shutil.copy2(winner_ckpt, best_dst)
    print(f"🏆 冠軍 LoRA 已獨立存檔至：{best_dst}")

    if cfg.comfyui_lora_drive_dir.strip():
        os.makedirs(cfg.comfyui_lora_drive_dir, exist_ok=True)
        comfy_dst = os.path.join(cfg.comfyui_lora_drive_dir, f"{cfg.project_name}_BEST.safetensors")
        shutil.copy2(winner_ckpt, comfy_dst)
        print(f"📦 已自動同步冠軍 LoRA 至 ComfyUI 資料夾：{comfy_dst}")

    return {
        "winner_ckpt": winner_ckpt,
        "best_dst": best_dst,
        "grid_path": grid_path,
        "rankings": rankings,
    }
