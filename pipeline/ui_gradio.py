"""Gradio Studio WebUI for interactive Krea 2 (Turbo / Raw) image generation & LoRA hot-swapping."""

from __future__ import annotations

import glob
import inspect
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from .infer import Krea2Generator, MODEL_ALIASES, MODEL_PRESETS, parse_resolution, resolve_model_preset

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/Krea2_AutoPipeline"

ASPECT_PRESETS: Dict[str, str] = {
    "1:1 正方 (1024×1024)": "1024x1024",
    "3:4 直式人像 (896×1152)": "896x1152",
    "4:3 橫式寫真 (1152×896)": "1152x896",
    "9:16 手機直屏 (768×1344)": "768x1344",
    "16:9 寬銀幕 (1344×768)": "1344x768",
}

MODEL_LABELS: Dict[str, str] = {
    "⚡ Krea-2-Turbo（8 步・L4 FP8・推薦搭配人物 LoRA）": "turbo",
    "🎨 Krea-2-Raw（28 步精細・搭配人物 LoRA）": "raw",
    "🚀 FLUX.2-klein-4B（4 步極速・少 B 全駐 L4・免 LoRA 試構圖）": "flux2-klein",
    "✨ Z-Image-Turbo（9 步寫實・6B 全駐 L4・免 LoRA）": "z-image-turbo",
    "🖼️ Qwen-Image-2.1-Turbo（8 步・大 B 降顯存・免 Token）": "qwen-image-turbo",
}

KREA2_MODEL_KEYS = {"turbo", "raw"}


def normalize_ui_model_key(model_or_label: str) -> str:
    """Resolve a Gradio radio label, preset key, or alias to a canonical MODEL_PRESETS key."""
    raw = (model_or_label or "turbo").strip()
    if raw in MODEL_LABELS:
        return MODEL_LABELS[raw]
    lowered = raw.lower()
    canonical = MODEL_ALIASES.get(lowered, lowered)
    return canonical if canonical in MODEL_PRESETS else "turbo"


def get_model_ui_defaults(model_or_label: str) -> Tuple[int, float, str]:
    """Return (default_steps, slider_cfg, model_hint_markdown) for a model label/key.

    A slider_cfg of -1.0 signals 'use checkpoint built-in guidance schedule' (passes None to pipeline).
    """
    key = normalize_ui_model_key(model_or_label)
    preset = resolve_model_preset(key)
    steps = int(preset["default_steps"])
    raw_cfg = preset.get("default_guidance")
    slider_cfg = -1.0 if raw_cfg is None else float(raw_cfg)

    if key in KREA2_MODEL_KEYS:
        hint = (
            "💡 **Krea 2 底模**：完整相容你訓練的 Krea-2 人物 LoRA（L4 自動啟用 FP8 降顯存，A100 走原生 BF16）。"
        )
    elif key in ("flux2-klein", "z-image-turbo"):
        hint = (
            "🚀 **少 B 輕量底模（L4 全駐 VRAM 免搬運）**：適合免 LoRA 快速試 Prompt／抽構圖；"
            "注意：**無法直接載入 Krea-2 人物 LoRA**，使用前建議上方 LoRA 保持「不使用 LoRA」。"
        )
    else:
        hint = (
            "🖼️ **開放式大 B 底模（免 HF Token）**：CFG 預設 `-1`（使用模型內建排程）；"
            "注意：**無法直接載入 Krea-2 人物 LoRA**。"
        )
    return steps, slider_cfg, hint

SCENE_PRESETS: List[Tuple[str, str]] = [
    (
        "☕ 巴黎黃金咖啡廳",
        "wearing a beige trench coat, sitting at an outdoor Parisian coffee shop during golden hour sunlight, candid 35mm film portrait, authentic skin texture, shallow depth of field",
    ),
    (
        "🪟 自然窗光特寫",
        "close-up front-facing portrait by a sunlit window, relaxed gentle smile, soft natural daylight, crisp eye catchlights, 85mm portrait lens, realistic skin pores",
    ),
    (
        "🌃 東京雨夜街拍",
        "wearing a tailored black wool coat, walking on a rainy Tokyo street at night, glowing neon bokeh reflections, cinematic 35mm film photography",
    ),
    (
        "🌊 海濱夕陽回眸",
        "half-body shot wearing a casual light jacket, looking back over shoulder naturally on a windy seaside boardwalk at sunset, warm golden light, film grain",
    ),
    (
        "🖼️ 美術館極簡全身",
        "full-body candid portrait standing in a bright minimalist contemporary art gallery, wearing smart-casual outfit, clean architectural daylight",
    ),
    (
        "📸 膠片街頭抓拍",
        "half-body candid street portrait wearing denim jacket over white tee on a lively city crosswalk, soft overcast daylight, 50mm documentary photography",
    ),
]

NO_LORA_LABEL = "不使用 LoRA（純 Krea 2 底模）"

STUDIO_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif&family=JetBrains+Mono:wght@400;500&family=Noto+Sans+TC:wght@400;500;600;700&display=swap');

:root, .dark {
  --body-background-fill: #0c0d10 !important;
  --background-fill-primary: #14161b !important;
  --background-fill-secondary: #1b1e25 !important;
  --border-color-primary: #262a34 !important;
  --body-text-color: #f3f1eb !important;
  --body-text-color-subdued: #9aa0ae !important;
  --color-accent: #e5a93c !important;
  --button-primary-background-fill: linear-gradient(135deg, #e5a93c, #c6861d) !important;
  --button-primary-background-fill-hover: linear-gradient(135deg, #f0bc58, #d8962a) !important;
  --button-primary-text-color: #12100b !important;
  --font: 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif !important;
  --font-mono: 'JetBrains Mono', ui-monospace, monospace !important;
}

body, .gradio-container {
  background: #0c0d10 !important;
  color: #f3f1eb !important;
  font-family: 'Noto Sans TC', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.studio-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 16px 20px;
  margin-bottom: 12px;
  background: #14161b;
  border: 1px solid #262a34;
  border-radius: 14px;
}

.studio-brand {
  display: flex;
  align-items: center;
  gap: 14px;
}

.studio-mark {
  width: 40px;
  height: 40px;
  border-radius: 10px;
  background: linear-gradient(135deg, #e5a93c, #b67618);
  color: #12100b;
  font-family: 'JetBrains Mono', monospace;
  font-weight: 700;
  font-size: 16px;
  display: flex;
  align-items: center;
  justify-content: center;
}

.studio-title {
  margin: 0 !important;
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-size: 26px !important;
  font-weight: 400 !important;
  color: #f3f1eb !important;
  line-height: 1.1 !important;
}

.studio-sub {
  margin: 3px 0 0 0 !important;
  font-size: 12.5px !important;
  color: #9aa0ae !important;
}

.studio-card {
  background: #14161b !important;
  border: 1px solid #262a34 !important;
  border-radius: 12px !important;
  padding: 14px !important;
}

.preset-btn {
  min-height: 36px !important;
  font-size: 12.5px !important;
  border-radius: 999px !important;
}

.generate-btn {
  min-height: 48px !important;
  font-size: 15px !important;
  font-weight: 700 !important;
  border-radius: 10px !important;
}
"""


def _read_trigger_for_lora(lora_path: str) -> Tuple[str, str]:
    """Try to discover (trigger_word, subject) from neighboring krea2_auto_train.yaml or config.json."""
    cur = os.path.dirname(os.path.abspath(lora_path))
    for _ in range(3):
        yaml_path = os.path.join(cur, "krea2_auto_train.yaml")
        if os.path.exists(yaml_path):
            try:
                import yaml

                with open(yaml_path, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                proc = (data.get("config", {}).get("process") or [{}])[0]
                trig = str(proc.get("trigger_word") or "").strip()
                subj = str(proc.get("train", {}).get("diff_output_preservation_class") or "person").strip()
                if trig:
                    return trig, subj
            except Exception:
                pass
        cfg_path = os.path.join(cur, "config.json")
        if os.path.exists(cfg_path):
            try:
                import json

                with open(cfg_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                trig = str(data.get("trigger_word") or "").strip()
                subj = str(data.get("gender_or_subject") or "person").strip()
                if trig:
                    return trig, subj
            except Exception:
                pass
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return "", "person"


def scan_lora_files(search_roots: Optional[List[str]] = None) -> Dict[str, str]:
    """Return mapping of friendly UI label -> absolute .safetensors path, prioritizing BEST_LORA files."""
    roots = search_roots or [
        os.path.join(DEFAULT_DRIVE_ROOT, "outputs"),
        os.path.join(DEFAULT_DRIVE_ROOT, "loras"),
        "/content/loras",
    ]
    found: List[str] = []
    seen = set()
    for root in roots:
        if not root or not os.path.exists(root):
            continue
        for path in sorted(glob.glob(os.path.join(root, "**", "*.safetensors"), recursive=True)):
            ap = os.path.abspath(path)
            if ap not in seen:
                seen.add(ap)
                found.append(ap)

    # Put BEST_LORA files first
    found.sort(key=lambda p: (0 if "BEST_LORA" in p or "_BEST." in os.path.basename(p) else 1, os.path.basename(p)))

    mapping: Dict[str, str] = {NO_LORA_LABEL: ""}
    for p in found:
        fname = os.path.basename(p)
        is_best = "BEST_LORA" in p or "_BEST." in fname
        project_hint = os.path.basename(os.path.dirname(os.path.dirname(p)))
        prefix = "🏆 冠軍 | " if is_best else "🔹 "
        label = f"{prefix}{fname}" + (f"  ({project_hint})" if project_hint and project_hint not in fname else "")
        # Ensure unique label
        if label in mapping:
            label = f"{label} [{os.path.basename(os.path.dirname(p))}]"
        mapping[label] = p
    return mapping


def compose_preset_prompt(scene_body: str, trigger_word: str = "", subject: str = "woman") -> str:
    trig = (trigger_word or "").strip()
    subj = (subject or "person").strip()
    if trig:
        return f"{trig}, single {subj}, {scene_body}"
    return f"A photorealistic portrait of a {subj}, {scene_body}"


def list_history_images(output_dir: str, limit: int = 40) -> List[Tuple[str, str]]:
    if not output_dir or not os.path.exists(output_dir):
        return []
    files = sorted(
        [
            p
            for p in glob.glob(os.path.join(output_dir, "*"))
            if os.path.splitext(p)[1].lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ],
        key=lambda p: os.path.getmtime(p),
        reverse=True,
    )[:limit]
    return [(p, os.path.basename(p)) for p in files]


def scan_lora_catalog(search_roots: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """Return structured list of available LoRA files with auto-discovered trigger words for AI agents."""
    mapping = scan_lora_files(search_roots)
    catalog: List[Dict[str, str]] = []
    for label, path in mapping.items():
        if not path:
            continue
        trig, subj = _read_trigger_for_lora(path)
        catalog.append(
            {
                "label": label,
                "filename": os.path.basename(path),
                "path": path,
                "trigger_word": trig,
                "subject": subj,
            }
        )
    return catalog


def create_gradio_app(
    default_model: str = "turbo",
    output_dir: Optional[str] = None,
    lora_search_roots: Optional[List[str]] = None,
    gpu_lock: Optional[threading.Lock] = None,
):
    """Build and return the Gradio Blocks studio app, model loader, and shared GPU lock."""
    import gradio as gr

    shared_lock = gpu_lock or threading.Lock()
    resolved_out_dir = output_dir or (
        os.path.join(DEFAULT_DRIVE_ROOT, "generated")
        if os.path.exists("/content/drive/MyDrive")
        else "/content/generated"
    )

    runtime_state: Dict[str, Any] = {
        "engine": None,
        "model_key": None,
        "lora_map": scan_lora_files(lora_search_roots),
        "last_seed": -1,
    }

    def _get_or_load_engine(model_key: str) -> Krea2Generator:
        if runtime_state["engine"] is not None and runtime_state["model_key"] == model_key:
            return runtime_state["engine"]
        if runtime_state["engine"] is not None:
            import gc
            import torch

            del runtime_state["engine"]
            runtime_state["engine"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        engine = Krea2Generator(model=model_key)
        runtime_state["engine"] = engine
        runtime_state["model_key"] = model_key
        return engine

    def _unload_engine() -> None:
        if runtime_state["engine"] is not None:
            import gc
            import torch

            del runtime_state["engine"]
            runtime_state["engine"] = None
            runtime_state["model_key"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("🧹 已釋放推論模型顯存以供訓練使用。", flush=True)

    def on_refresh_loras():
        runtime_state["lora_map"] = scan_lora_files(lora_search_roots)
        choices = list(runtime_state["lora_map"].keys())
        count = max(0, len(choices) - 1)
        note = f"✅ 已掃描完畢：找到 {count} 個 LoRA 權重檔。" if count > 0 else "ℹ️ 目前 Drive 尚無訓練好的 LoRA，可先用純底模生圖。"
        return gr.update(choices=choices, value=choices[0]), note

    def on_select_lora(selected_label: str, cur_trigger: str, cur_subject: str):
        path = runtime_state["lora_map"].get(selected_label, "")
        if not path:
            return "", cur_trigger, cur_subject, "目前模式：純 Krea 2 底模（未掛載 LoRA）"
        trig, subj = _read_trigger_for_lora(path)
        new_trig = trig or cur_trigger
        new_subj = subj if subj in ("woman", "man", "person") else cur_subject
        hint = f"🔌 已選擇 LoRA：{os.path.basename(path)}" + (f"（自動偵測觸發詞：`{trig}`）" if trig else "")
        return path, new_trig, new_subj, hint

    def on_model_change(model_label: str):
        return get_model_ui_defaults(model_label)

    def on_generate(
        prompt: str,
        model_label: str,
        aspect_label: str,
        num_images: int,
        lora_label: str,
        custom_lora_path: str,
        lora_weight: float,
        seed: int,
        steps: int,
        cfg_scale: float,
        save_dir: str,
        progress=gr.Progress(track_tqdm=False),
    ):
        if not prompt or not prompt.strip():
            raise gr.Error("請先輸入生圖提示詞，或點選下方的一鍵場景模板！")

        model_key = normalize_ui_model_key(model_label)
        effective_lora = (custom_lora_path or "").strip() or runtime_state["lora_map"].get(lora_label, "")
        effective_cfg = None if float(cfg_scale) < 0 else float(cfg_scale)
        width, height = parse_resolution(ASPECT_PRESETS.get(aspect_label, "1024x1024"))
        target_dir = (save_dir or resolved_out_dir).strip()

        progress(0.10, desc=f"等待 GPU 就緒並載入模型 ({model_key})...")
        with shared_lock:
            engine = _get_or_load_engine(model_key)
            progress(0.20, desc="設定 LoRA 權重...")
            engine.set_lora(effective_lora, weight=float(lora_weight))
            progress(0.28, desc=f"正在生成 {int(num_images)} 張圖片（{width}×{height}）...")
            results = engine.generate(
                prompt=prompt.strip(),
                width=width,
                height=height,
                num_images=int(num_images),
                steps=int(steps),
                guidance_scale=effective_cfg,
                seed=int(seed),
                output_dir=target_dir,
                prefix="krea2_studio",
            )

        gallery_items = []
        seeds_used = []
        total_sec = 0.0
        for item in results:
            seeds_used.append(str(item["seed"]))
            total_sec += float(item["elapsed_sec"])
            cap = f"Seed: {item['seed']}  |  {item['elapsed_sec']}s"
            gallery_items.append((item["image"], cap))

        if results:
            runtime_state["last_seed"] = results[0]["seed"]

        lora_note = os.path.basename(effective_lora) if effective_lora else "無（純底模）"
        status_md = (
            f"✅ **生成完成！** 共 {len(results)} 張（總耗時 `{total_sec:.1f}s`）｜"
            f"模型：`{engine.repo_id}`（`{engine.memory_mode}`）｜LoRA：`{lora_note}`｜Seeds：`{', '.join(seeds_used)}`\n\n"
            f"💾 已自動存檔至：`{target_dir}`"
        )
        progress(1.0, desc="完成！")
        return gallery_items, status_md, list_history_images(target_dir)

    def on_use_last_seed():
        return runtime_state["last_seed"]

    def on_refresh_history(save_dir: str):
        target_dir = (save_dir or resolved_out_dir).strip()
        items = list_history_images(target_dir)
        return items, f"📁 目錄 `{target_dir}` 共找到 {len(items)} 張近期作品。"

    canonical_default_model = normalize_ui_model_key(default_model)
    default_model_label = next(
        (lbl for lbl, k in MODEL_LABELS.items() if k == canonical_default_model),
        list(MODEL_LABELS.keys())[0],
    )
    init_steps, init_cfg, init_model_hint = get_model_ui_defaults(canonical_default_model)
    initial_lora_choices = list(runtime_state["lora_map"].keys())

    # Gradio 5 vs Gradio 6 compatibility for theme/css kwargs
    blocks_kwargs: Dict[str, Any] = {"title": "Krea 2 Studio — 雙軌生圖工坊（手動 WebUI ＋ AI 代操）"}
    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    if "css" in blocks_params:
        blocks_kwargs["css"] = STUDIO_CSS
    if "theme" in blocks_params:
        try:
            blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="amber", neutral_hue="slate")
        except Exception:
            pass

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div class="studio-header">
              <div class="studio-brand">
                <div class="studio-mark">K2</div>
                <div>
                  <h1 class="studio-title">Krea 2 Studio</h1>
                  <p class="studio-sub">雙軌模式：手動圖形生圖工坊 · AI 遠端代操通道（Google Drive）· 內建標準 MCP Server</p>
                </div>
              </div>
              <div style="font-size:12px;color:#bcebd3;background:rgba(69,196,134,0.14);border:1px solid rgba(69,196,134,0.35);padding:6px 12px;border-radius:999px;white-space:nowrap;">
                🤖 雙軌待命中（手動 ＋ AI 代操）
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("🎨 互動生圖工作台"):
                with gr.Row(equal_height=False):
                    # Left Control Panel
                    with gr.Column(scale=5):
                        with gr.Group(elem_classes=["studio-card"]):
                            gr.Markdown("### 1. 選擇人物 LoRA（自動掃描 Google Drive）")
                            with gr.Row():
                                lora_dropdown = gr.Dropdown(
                                    label="人物 LoRA 權重檔",
                                    choices=initial_lora_choices,
                                    value=initial_lora_choices[0],
                                    scale=4,
                                )
                                refresh_lora_btn = gr.Button("🔄 重新掃描", size="sm", scale=1)

                            with gr.Row():
                                trigger_box = gr.Textbox(
                                    label="觸發詞（點場景會自動帶入）",
                                    placeholder="例如：k2char（純底模可留空）",
                                    value="",
                                    scale=2,
                                )
                                subject_radio = gr.Dropdown(
                                    label="主體",
                                    choices=["woman", "man", "person"],
                                    value="woman",
                                    scale=1,
                                )
                                lora_weight_slider = gr.Slider(
                                    label="LoRA 強度",
                                    minimum=0.0,
                                    maximum=1.5,
                                    step=0.05,
                                    value=0.95,
                                    scale=2,
                                )
                            lora_info = gr.Markdown("目前模式：純 Krea 2 底模（未掛載 LoRA）")

                        with gr.Group(elem_classes=["studio-card"]):
                            gr.Markdown("### 2. 生圖提示詞 & 一鍵風格模板")
                            prompt_box = gr.Textbox(
                                label="Prompt（建議英文，視覺細節越具體越逼真）",
                                lines=4,
                                value=compose_preset_prompt(SCENE_PRESETS[0][1], "", "woman"),
                                placeholder="輸入想要的場景、服裝、光線與鏡頭風格...",
                            )
                            gr.Markdown("**點一下套用場景模板：**")
                            with gr.Row():
                                for label, scene_text in SCENE_PRESETS[:3]:
                                    btn = gr.Button(label, size="sm", elem_classes=["preset-btn"])
                                    btn.click(
                                        fn=lambda trig, subj, s=scene_text: compose_preset_prompt(s, trig, subj),
                                        inputs=[trigger_box, subject_radio],
                                        outputs=[prompt_box],
                                    )
                            with gr.Row():
                                for label, scene_text in SCENE_PRESETS[3:]:
                                    btn = gr.Button(label, size="sm", elem_classes=["preset-btn"])
                                    btn.click(
                                        fn=lambda trig, subj, s=scene_text: compose_preset_prompt(s, trig, subj),
                                        inputs=[trigger_box, subject_radio],
                                        outputs=[prompt_box],
                                    )

                        with gr.Group(elem_classes=["studio-card"]):
                            gr.Markdown("### 3. 畫質與構圖設定")
                            model_radio = gr.Radio(
                                label="生圖模型引擎",
                                choices=list(MODEL_LABELS.keys()),
                                value=default_model_label,
                            )
                            model_hint = gr.Markdown(init_model_hint)
                            aspect_dropdown = gr.Dropdown(
                                label="構圖比例",
                                choices=list(ASPECT_PRESETS.keys()),
                                value="1:1 正方 (1024×1024)",
                            )
                            with gr.Row():
                                num_images_slider = gr.Slider(
                                    label="一次生成張數",
                                    minimum=1,
                                    maximum=4,
                                    step=1,
                                    value=2,
                                    scale=2,
                                )
                                seed_number = gr.Number(
                                    label="Seed（-1 為每次隨機）",
                                    value=-1,
                                    precision=0,
                                    scale=2,
                                )
                                lock_seed_btn = gr.Button("🎯 套用上次 Seed", size="sm", scale=1)

                            with gr.Accordion("⚙️ 進階設定（步數 / CFG / 自訂路徑）", open=False):
                                with gr.Row():
                                    steps_slider = gr.Slider(
                                        label="推論步數 (Steps)",
                                        minimum=4,
                                        maximum=40,
                                        step=1,
                                        value=init_steps,
                                    )
                                    cfg_slider = gr.Slider(
                                        label="CFG 引導強度（-1=模型內建｜Turbo=0.0｜FLUX.2-klein=1.0）",
                                        minimum=-1.0,
                                        maximum=8.0,
                                        step=0.5,
                                        value=init_cfg,
                                    )
                                custom_lora_box = gr.Textbox(
                                    label="自訂 LoRA 檔案路徑（選填，若留空則以上方下拉選單為準）",
                                    value="",
                                    placeholder="/content/drive/MyDrive/.../my_BEST.safetensors",
                                )
                                save_dir_box = gr.Textbox(
                                    label="作品自動存檔目錄",
                                    value=resolved_out_dir,
                                )

                            generate_btn = gr.Button(
                                "🚀 立即生成圖片",
                                variant="primary",
                                elem_classes=["generate-btn"],
                            )

                    # Right Gallery Stage
                    with gr.Column(scale=7):
                        with gr.Group(elem_classes=["studio-card"]):
                            gr.Markdown("### ✨ 生成結果預覽（點擊圖片可全螢幕放大與下載）")
                            gallery = gr.Gallery(
                                label="生成作品",
                                columns=2,
                                height=620,
                                object_fit="contain",
                                show_label=False,
                            )
                            status_output = gr.Markdown("💡 準備就緒！你可以直接在這裡手動生圖，或在 Antigravity 對話中直接下指令讓 AI 遠端代操。")

            with gr.Tab("📁 歷史作品藝廊（Google Drive）"):
                with gr.Row():
                    history_status = gr.Markdown(f"📁 目錄：`{resolved_out_dir}`")
                    refresh_history_btn = gr.Button("🔄 重新整理歷史作品", size="sm")
                history_gallery = gr.Gallery(
                    label="已儲存作品",
                    value=list_history_images(resolved_out_dir),
                    columns=4,
                    height=640,
                    object_fit="contain",
                    show_label=False,
                )

        # Wire Events
        refresh_lora_btn.click(fn=on_refresh_loras, outputs=[lora_dropdown, lora_info])
        lora_dropdown.change(
            fn=on_select_lora,
            inputs=[lora_dropdown, trigger_box, subject_radio],
            outputs=[custom_lora_box, trigger_box, subject_radio, lora_info],
        )
        model_radio.change(
            fn=on_model_change,
            inputs=[model_radio],
            outputs=[steps_slider, cfg_slider, model_hint],
        )
        lock_seed_btn.click(fn=on_use_last_seed, outputs=[seed_number])
        generate_btn.click(
            fn=on_generate,
            inputs=[
                prompt_box,
                model_radio,
                aspect_dropdown,
                num_images_slider,
                lora_dropdown,
                custom_lora_box,
                lora_weight_slider,
                seed_number,
                steps_slider,
                cfg_slider,
                save_dir_box,
            ],
            outputs=[gallery, status_output, history_gallery],
            api_name="generate_image",
        )
        refresh_history_btn.click(
            fn=on_refresh_history,
            inputs=[save_dir_box],
            outputs=[history_gallery, history_status],
        )

    return demo, _get_or_load_engine, shared_lock, _unload_engine


def launch_gradio_studio(
    default_model: str = "turbo",
    preload_model: bool = True,
    share: bool = True,
    server_port: int = 7860,
    output_dir: Optional[str] = None,
    enable_drive_agent: bool = True,
    enable_mcp: bool = True,
) -> None:
    """Pre-warm optional model, start Drive AI agent worker, and launch Gradio Studio + MCP cleanly."""
    import gradio as gr

    canonical_default = normalize_ui_model_key(default_model)
    resolved_out_dir = output_dir or (
        os.path.join(DEFAULT_DRIVE_ROOT, "generated")
        if os.path.exists("/content/drive/MyDrive")
        else "/content/generated"
    )
    demo, loader, shared_lock, unloader = create_gradio_app(
        default_model=canonical_default,
        output_dir=resolved_out_dir,
    )

    if preload_model:
        with shared_lock:
            loader(canonical_default)

    # Path B: Start background Google Drive command queue worker sharing the exact same GPU model
    if enable_drive_agent and os.path.exists("/content/drive/MyDrive"):
        from .agent_worker import DriveAgentWorker

        worker = DriveAgentWorker(
            get_engine_fn=loader,
            unload_engine_fn=unloader,
            gpu_lock=shared_lock,
            scan_loras_fn=scan_lora_catalog,
            queue_root=os.path.join(DEFAULT_DRIVE_ROOT, "agent_queue"),
            output_dir=resolved_out_dir,
            default_model=canonical_default,
        )
        worker.start()

    launch_kwargs: Dict[str, Any] = {
        "share": share,
        "server_name": "0.0.0.0",
        "server_port": server_port,
        "inline": True,
        "debug": False,
        "show_error": True,
    }
    launch_params = inspect.signature(demo.launch).parameters
    if enable_mcp and "mcp_server" in launch_params:
        import importlib.util

        if importlib.util.find_spec("mcp") is not None:
            launch_kwargs["mcp_server"] = True
        else:
            print("ℹ️ 尚未安裝 `gradio[mcp]`，已自動略過 MCP Server（手動網頁與 Drive AI 代操通道完全正常）。", flush=True)
    if "css" in launch_params and "css" not in inspect.signature(gr.Blocks.__init__).parameters:
        launch_kwargs["css"] = STUDIO_CSS
    if "theme" in launch_params and "theme" not in inspect.signature(gr.Blocks.__init__).parameters:
        try:
            launch_kwargs["theme"] = gr.themes.Soft(primary_hue="amber", neutral_hue="slate")
        except Exception:
            pass

    demo.queue().launch(**launch_kwargs)
