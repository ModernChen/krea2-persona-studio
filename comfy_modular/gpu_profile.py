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


# ---------------------------------------------------------------------------
# Tela (sfumato-ai/tela) CUDA Capability Gate & Backend Router
# ---------------------------------------------------------------------------

DEFAULT_TELA_VERSION = "0.6.3"

# Prebuilt sfumato-ai/tela release fatbins target sm_86 (Ampere consumer),
# sm_89 (Ada Lovelace / Colab L4), and sm_120/sm_121 (Blackwell / Colab G4).
# sm_80 (A100) is explicitly unsupported; sm_90 (H100) is unmapped; sm_75 (T4)
# is excluded from release fatbins and has known Turing attention issues (#71).
TELA_SUPPORTED_ARCHES = frozenset({(8, 6), (8, 9), (12, 0), (12, 1)})
TELA_SUPPORTED_COLAB_GPUS = ("L4", "G4")


def resolve_h3_backend(
    compute_capability: Tuple[int, int],
    requested_backend: str = "auto",
) -> Dict[str, Any]:
    """Select 'tela' or 'comfyui' for MiniMax H3 based on CUDA compute capability.

    - 'auto': selects 'tela' on sm_86/sm_89/sm_120/sm_121 (e.g. Colab L4 / G4),
      and transparently falls back to 'comfyui' on A100 (sm_80), H100 (sm_90), etc.
    - 'comfyui': always uses ComfyUI.
    - 'tela': requires compute_capability in TELA_SUPPORTED_ARCHES, else raises ValueError.
    """
    cap = (int(compute_capability[0]), int(compute_capability[1]))
    req = str(requested_backend or "auto").strip().lower()
    if req not in ("auto", "comfyui", "tela"):
        raise ValueError(f"不支援的 H3_BACKEND='{requested_backend}'，請選 auto | comfyui | tela。")

    supported = cap in TELA_SUPPORTED_ARCHES
    sm_tag = f"sm_{cap[0]}{cap[1]}"

    if req == "comfyui":
        return {
            "backend": "comfyui",
            "requested": req,
            "compute_capability": cap,
            "sm": sm_tag,
            "tela_supported": supported,
            "reason": "使用者手動指定 ComfyUI 後端。",
        }

    if req == "tela":
        if not supported:
            raise ValueError(
                f"目前 GPU 算力 {sm_tag} 不在 sfumato-ai/tela 預編譯支援清單（僅支援 sm_86 / sm_89(L4) / sm_120(G4)）；"
                f"A100 (sm_80)、H100 (sm_90) 與 T4 (sm_75) 請改用 H3_BACKEND='auto' 或 'comfyui'。"
            )
        return {
            "backend": "tela",
            "requested": req,
            "compute_capability": cap,
            "sm": sm_tag,
            "tela_supported": True,
            "reason": f"使用者指定 Tela 裸機引擎（{sm_tag} 原生支援）。",
        }

    # auto
    if supported:
        return {
            "backend": "tela",
            "requested": req,
            "compute_capability": cap,
            "sm": sm_tag,
            "tela_supported": True,
            "reason": f"自動偵測 {sm_tag}（L4/G4 等級）原生支援 Tela，啟用 C++20/CUDA 加速後端。",
        }
    return {
        "backend": "comfyui",
        "requested": req,
        "compute_capability": cap,
        "sm": sm_tag,
        "tela_supported": False,
        "reason": f"自動偵測 {sm_tag}（如 A100/H100）不在 Tela 預編譯支援清單，安全回退至 ComfyUI 後端。",
    }


def resolve_tela_quant(
    compute_capability: Tuple[int, int],
    requested_quant: str = "auto",
) -> str:
    """Resolve effective Tela DiT quantization preset ('int8' | 'int4' | 'nvfp4')."""
    cap = (int(compute_capability[0]), int(compute_capability[1]))
    req = str(requested_quant or "auto").strip().lower()
    if req not in ("auto", "int8", "int4", "nvfp4"):
        raise ValueError(f"不支援的 TELA_QUANT='{requested_quant}'，請選 auto | int8 | int4 | nvfp4。")
    if req == "auto":
        return "nvfp4" if cap >= (12, 0) else "int4"
    if req == "nvfp4" and cap < (12, 0):
        raise ValueError(
            f"NVFP4 僅支援 Blackwell (sm_120/sm_121，如 Colab G4)；目前為 sm_{cap[0]}{cap[1]}，請改用 int4 或 int8。"
        )
    return req

