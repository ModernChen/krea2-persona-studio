"""Standalone Krea 2 (Turbo / Raw) image generation module with optional LoRA hot-swapping."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from .config import detect_gpu

MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "turbo": {
        "repo_id": "krea/Krea-2-Turbo",
        "default_steps": 8,
        "default_guidance": 0.0,
    },
    "raw": {
        "repo_id": "krea/Krea-2-Raw",
        "default_steps": 28,
        "default_guidance": 4.0,
    },
}


def resolve_model_preset(model: str) -> Dict[str, Any]:
    key = (model or "turbo").strip().lower()
    if key in MODEL_PRESETS:
        return dict(MODEL_PRESETS[key])
    if "/" in model:
        is_turbo = "turbo" in key
        return {
            "repo_id": model.strip(),
            "default_steps": 8 if is_turbo else 28,
            "default_guidance": 0.0 if is_turbo else 4.0,
        }
    raise ValueError(f"不支援的模型選項：{model}，請使用 'turbo'、'raw' 或完整 Hugging Face Repo ID。")


def parse_resolution(res: str) -> Tuple[int, int]:
    """Parse '1024x1024' into (width, height), ensuring multiples of 16."""
    cleaned = str(res or "1024x1024").lower().replace("×", "x").strip()
    if "x" not in cleaned:
        raise ValueError(f"解析度格式錯誤：{res}（範例：1024x1024、896x1152）")
    w_str, h_str = cleaned.split("x", 1)
    w, h = int(w_str.strip()), int(h_str.strip())
    w = max(256, min(2048, (w // 16) * 16))
    h = max(256, min(2048, (h // 16) * 16))
    return w, h


def optimize_krea2_memory(pipe: Any, *, vram_gb: float, dtype: Any) -> str:
    """Configure Krea2Pipeline VRAM strategy for A100 (>=38GB), L4 (22-24GB), and <=16GB GPUs."""
    import torch

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    if vram_gb >= 38.0:
        pipe.to("cuda")
        return "full_gpu_bf16"

    # L4 (22GB) / 24GB GPUs: Krea 2 is 12.9B (~25.8GB bf16).
    # FP8 layerwise weight casting cuts transformer VRAM to ~13GB while computing in bf16.
    if vram_gb >= 18.0 and hasattr(pipe, "transformer") and hasattr(pipe.transformer, "enable_layerwise_casting"):
        try:
            pipe.transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=dtype,
            )
            pipe.enable_model_cpu_offload()
            return "fp8_layerwise_casting+model_offload"
        except Exception as exc:
            print(f"⚠️ FP8 layerwise casting 不可用（{exc}），改用 group offload...", flush=True)

    # <=16GB GPUs or fallback: block-level group offloading -> sequential offload
    if hasattr(pipe, "enable_group_offload"):
        try:
            pipe.enable_group_offload(
                onload_device=torch.device("cuda"),
                offload_device=torch.device("cpu"),
                offload_type="block_level",
                num_blocks_per_group=1,
                use_stream=True,
                low_cpu_mem_usage=True,
            )
            return "block_group_offload"
        except Exception as exc:
            print(f"⚠️ group offload 不可用（{exc}），改用 sequential_cpu_offload...", flush=True)

    pipe.enable_sequential_cpu_offload()
    return "sequential_cpu_offload"


class Krea2Generator:
    """Reusable Krea 2 inference engine designed for fast iterative generation in Colab or local GPU."""

    def __init__(self, model: str = "turbo") -> None:
        import torch
        from diffusers import Krea2Pipeline

        preset = resolve_model_preset(model)
        self.repo_id: str = preset["repo_id"]
        self.default_steps: int = preset["default_steps"]
        self.default_guidance: float = preset["default_guidance"]

        gpu_name, vram_gb, is_high_vram = detect_gpu()
        self.is_high_vram = is_high_vram
        self.gen_device = "cuda" if is_high_vram else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        print(f"⬇️ 載入 {self.repo_id}（GPU: {gpu_name}, {vram_gb:.1f} GB, dtype={dtype}）...")
        self.pipe = Krea2Pipeline.from_pretrained(self.repo_id, torch_dtype=dtype)
        self.memory_mode = optimize_krea2_memory(self.pipe, vram_gb=vram_gb, dtype=dtype)

        self._loaded_lora_path: Optional[str] = None
        self._loaded_lora_weight: float = 0.0
        print(f"✅ 模型就緒：{self.repo_id}（記憶體模式：{self.memory_mode}）")

    def set_lora(self, lora_path: Optional[str] = None, weight: float = 0.95) -> None:
        """Hot-swap, adjust weight, or unload LoRA without reloading the base model."""
        cleaned = (lora_path or "").strip()
        if not cleaned:
            if self._loaded_lora_path is not None:
                self.pipe.unload_lora_weights()
                self._loaded_lora_path = None
                self._loaded_lora_weight = 0.0
                print("ℹ️ 已卸載 LoRA，目前使用純底模生成。")
            return

        if not os.path.exists(cleaned):
            raise FileNotFoundError(f"❌ 找不到 LoRA 檔案：{cleaned}")

        if cleaned != self._loaded_lora_path:
            if self._loaded_lora_path is not None:
                self.pipe.unload_lora_weights()
            print(f"🔌 載入 LoRA：{os.path.basename(cleaned)} (weight={weight})")
            self.pipe.load_lora_weights(cleaned, adapter_name="portrait")
            self._loaded_lora_path = cleaned

        self.pipe.set_adapters(["portrait"], adapter_weights=[float(weight)])
        self._loaded_lora_weight = float(weight)

    def generate(
        self,
        prompt: str,
        *,
        width: int = 1024,
        height: int = 1024,
        num_images: int = 1,
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: int = -1,
        output_dir: Optional[str] = None,
        prefix: str = "krea2",
    ) -> List[Dict[str, Any]]:
        """Generate one or more images, optionally saving PNGs + metadata JSON to output_dir."""
        import torch

        if not prompt or not prompt.strip():
            raise ValueError("❌ 請輸入生圖提示詞 (prompt)。")

        use_steps = int(steps) if steps is not None and int(steps) > 0 else self.default_steps
        use_cfg = float(guidance_scale) if guidance_scale is not None and float(guidance_scale) >= 0 else self.default_guidance
        count = max(1, min(16, int(num_images)))

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        base_seed = int(seed) if int(seed) >= 0 else random.randint(1, 2_147_483_640)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results: List[Dict[str, Any]] = []

        for idx in range(count):
            cur_seed = base_seed + idx
            gen = torch.Generator(device=self.gen_device).manual_seed(cur_seed)
            t0 = time.time()
            img = self.pipe(
                prompt=prompt.strip(),
                width=int(width),
                height=int(height),
                num_inference_steps=use_steps,
                guidance_scale=use_cfg,
                generator=gen,
            ).images[0]
            elapsed = round(time.time() - t0, 2)

            saved_path = None
            if output_dir:
                fname = f"{prefix}_{timestamp}_{idx + 1:02d}_seed{cur_seed}.png"
                saved_path = os.path.join(output_dir, fname)
                img.save(saved_path)
                meta_path = os.path.splitext(saved_path)[0] + ".json"
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "prompt": prompt.strip(),
                            "model": self.repo_id,
                            "width": int(width),
                            "height": int(height),
                            "steps": use_steps,
                            "guidance_scale": use_cfg,
                            "seed": cur_seed,
                            "lora_path": self._loaded_lora_path,
                            "lora_weight": self._loaded_lora_weight if self._loaded_lora_path else None,
                            "elapsed_sec": elapsed,
                        },
                        f,
                        ensure_ascii=False,
                        indent=2,
                    )

            print(
                f"  🎨 [{idx + 1}/{count}] 完成 ({width}x{height}, {use_steps} steps, seed={cur_seed}, {elapsed}s)"
                + (f" -> {saved_path}" if saved_path else "")
            )
            results.append({"image": img, "path": saved_path, "seed": cur_seed, "elapsed_sec": elapsed})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return results


def run_infer_cli(
    *,
    prompt: str,
    model: str = "turbo",
    resolution: str = "1024x1024",
    num_images: int = 1,
    steps: Optional[int] = None,
    guidance_scale: Optional[float] = None,
    seed: int = -1,
    lora_path: str = "",
    lora_weight: float = 0.95,
    output_dir: str = "./generated",
    prefix: str = "krea2",
) -> List[Dict[str, Any]]:
    width, height = parse_resolution(resolution)
    engine = Krea2Generator(model=model)
    if lora_path:
        engine.set_lora(lora_path, weight=lora_weight)
    return engine.generate(
        prompt=prompt,
        width=width,
        height=height,
        num_images=num_images,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        output_dir=output_dir,
        prefix=prefix,
    )
