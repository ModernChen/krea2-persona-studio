"""GPU VRAM auto-tiering for L4 (24GB), A100 (40GB/80GB), and H100 (80GB).

Automatically selects optimal ComfyUI launch flags (--highvram on 80GB cards),
recommended MiniMax H3 resolution (480p / 720p / 1080p), SelfLift fast/normal
mode, and whether to unload VRAM between cross-modal stages.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

QUALITY_PRESET_MP: Dict[str, float] = {
    "480p (0.4MP)": 0.4,
    "720p (0.9MP)": 0.9,
    "1080p (1.5MP)": 1.5,
}


def detect_gpu_tier(vram_gb: float, gpu_name: str = "") -> Dict[str, Any]:
    """Classify a CUDA GPU by VRAM into standard_24g / mid_40g / high_80g."""
    vram = max(0.0, float(vram_gb))
    if vram >= 70.0:
        return {
            "tier": "high_80g",
            "label": f"高階 80GB+ ({gpu_name or 'A100 80G / H100'})",
            "vram_gb": round(vram, 1),
            "comfy_vram_flags": ["--highvram"],
            "default_h3_profile": "toybox_selflift",
            "default_video_mp": 1.5,
            "default_fast_mode": False,
            "free_between_stages": False,
            "note": "80GB 顯存充足：自動啟用 --highvram 常駐模型，預設 1080p (1.5MP) + 12 步精細採樣。",
        }
    if vram >= 36.0:
        return {
            "tier": "mid_40g",
            "label": f"中高階 40GB+ ({gpu_name or 'A100 40G / L40S'})",
            "vram_gb": round(vram, 1),
            "comfy_vram_flags": [],
            "default_h3_profile": "toybox_selflift",
            "default_video_mp": 0.9,
            "default_fast_mode": True,
            "free_between_stages": True,
            "note": "40GB 顯存：預設 720p (0.9MP) + toybox_selflift 8 步，跨模型自動 /free 切換。",
        }
    return {
        "tier": "standard_24g",
        "label": f"標準 24GB ({gpu_name or 'L4'})",
        "vram_gb": round(vram, 1),
        "comfy_vram_flags": [],
        "default_h3_profile": "prism_lite",
        "default_video_mp": 0.4,
        "default_fast_mode": True,
        "free_between_stages": True,
        "note": "24GB 顯存：預設 480p (0.4MP) + prism_lite 省點數模式，跨模型自動 /free 釋放顯存。",
    }


def resolve_video_quality(
    vram_gb: float,
    *,
    video_quality: str = "auto",
    custom_mp: float = 0.4,
    fast_mode_setting: str = "auto",
) -> Tuple[float, bool]:
    """Resolve (megapixels, fast_mode) from user form selections and GPU VRAM tier."""
    tier = detect_gpu_tier(vram_gb)

    q = str(video_quality or "auto").strip()
    if q == "auto":
        mp = float(tier["default_video_mp"])
    elif q in QUALITY_PRESET_MP:
        mp = QUALITY_PRESET_MP[q]
    elif q == "custom":
        mp = max(0.2, min(2.5, float(custom_mp)))
    else:
        try:
            mp = max(0.2, min(2.5, float(q)))
        except ValueError:
            mp = float(tier["default_video_mp"])

    fm = str(fast_mode_setting or "auto").strip().lower()
    if fm == "fast":
        fast_mode = True
    elif fm == "normal":
        fast_mode = False
    else:
        fast_mode = bool(tier["default_fast_mode"])

    return mp, fast_mode
