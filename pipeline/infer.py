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
        "pipeline_class": "Krea2Pipeline",
        "default_steps": 8,
        "default_guidance": 0.0,
        "vram_full_gb": 38.0,
        "vram_offload_gb": 30.0,
        "vram_fp8_offload_gb": 18.0,
        "gated": True,
    },
    "raw": {
        "repo_id": "krea/Krea-2-Raw",
        "pipeline_class": "Krea2Pipeline",
        "default_steps": 28,
        "default_guidance": 4.0,
        "vram_full_gb": 38.0,
        "vram_offload_gb": 30.0,
        "vram_fp8_offload_gb": 18.0,
        "gated": True,
    },
    "z-image-turbo": {
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "pipeline_class": "ZImagePipeline",
        "default_steps": 9,  # 9 steps == 8 DiT forwards per official model card
        "default_guidance": 0.0,
        "vram_full_gb": 18.0,
        "vram_offload_gb": 18.0,
        "vram_fp8_offload_gb": 12.0,  # Fallback when bitsandbytes is absent (High-RAM T4)
        "vram_nf4_full_gb": 12.0,  # Verified on Standard T4 (12.7GB RAM / 14.6GB VRAM): 5.59GB alloc, 10.74GB peak
        "bnb_nf4_components": ("transformer", "text_encoder"),
        "gated": False,
    },
    "qwen-image-turbo": {
        "repo_id": "Qwen/Qwen-Image-2.1-Turbo",
        "pipeline_class": "QwenImage21Pipeline",
        "default_steps": 8,
        "default_guidance": None,  # Uses checkpoint's built-in schedule
        "vram_full_gb": 38.0,
        "vram_offload_gb": 30.0,
        "vram_fp8_offload_gb": 18.0,
        "gated": False,
    },
    "flux2-klein": {
        "repo_id": "black-forest-labs/FLUX.2-klein-4B",
        "pipeline_class": "Flux2KleinPipeline",
        "default_steps": 4,
        "default_guidance": 1.0,
        "vram_full_gb": 18.0,
        "vram_offload_gb": 12.0,
        "vram_fp8_offload_gb": 8.0,
        "gated": False,
    },
}

MODEL_ALIASES: Dict[str, str] = {
    "zimage": "z-image-turbo",
    "zit": "z-image-turbo",
    "z-image": "z-image-turbo",
    "qwen": "qwen-image-turbo",
    "qwen-image": "qwen-image-turbo",
    "qwen21": "qwen-image-turbo",
    "flux2": "flux2-klein",
    "klein": "flux2-klein",
    "krea2": "turbo",
    "krea2-turbo": "turbo",
    "krea2-raw": "raw",
}


def resolve_model_preset(model: str) -> Dict[str, Any]:
    key = (model or "turbo").strip().lower()
    key = MODEL_ALIASES.get(key, key)
    if key in MODEL_PRESETS:
        return dict(MODEL_PRESETS[key])
    if "/" in model:
        is_turbo = "turbo" in key
        is_klein = "klein" in key
        return {
            "repo_id": model.strip(),
            "pipeline_class": "AutoPipelineForText2Image",
            "default_steps": 4 if is_klein else (8 if is_turbo else 28),
            "default_guidance": 1.0 if is_klein else (0.0 if is_turbo else 4.0),
            "vram_full_gb": 38.0,
            "vram_offload_gb": 12.0 if is_klein else 30.0,
            "vram_fp8_offload_gb": 8.0 if is_klein else 18.0,
            "gated": False,
        }
    supported = ", ".join(MODEL_PRESETS.keys())
    raise ValueError(f"不支援的模型選項：{model}，可用預設：{supported}，或完整 Hugging Face Repo ID。")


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


def optimize_krea2_memory(
    pipe: Any,
    *,
    vram_gb: float,
    dtype: Any,
    vram_full_gb: float = 38.0,
    vram_offload_gb: float = 30.0,
    vram_fp8_offload_gb: float = 18.0,
) -> str:
    """Configure Diffusers VRAM strategy for A100 (>=38GB), L4 (22-24GB), and <=16GB GPUs."""
    import torch

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    if vram_gb >= vram_full_gb:
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        pipe.to("cuda")
        return "full_gpu_bf16"

    # Use unquantized model_cpu_offload when the largest single component fits in VRAM (e.g. 4B FLUX.2-klein on 14.6GB T4)
    if vram_gb >= vram_offload_gb and hasattr(pipe, "enable_model_cpu_offload"):
        try:
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            pipe.enable_model_cpu_offload()
            return "model_cpu_offload"
        except Exception as exc:
            print(f"⚠️ model_cpu_offload 不可用（{exc}），嘗試 FP8 layerwise casting...", flush=True)

    # FP8 layerwise weight casting cuts transformer VRAM ~50% while keeping BF16 compute:
    # enables 12.9B Krea 2 on L4 (22GB) and 6B Z-Image-Turbo on T4 (14.6GB) without block-level CPU thrashing.
    if (
        vram_gb >= vram_fp8_offload_gb
        and hasattr(pipe, "transformer")
        and hasattr(pipe.transformer, "enable_layerwise_casting")
    ):
        try:
            pipe.transformer.enable_layerwise_casting(
                storage_dtype=torch.float8_e4m3fn,
                compute_dtype=dtype,
            )
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            pipe.enable_model_cpu_offload()
            return "fp8_layerwise_casting+model_offload"
        except Exception as exc:
            print(f"⚠️ FP8 layerwise casting 不可用（{exc}），改用 group offload...", flush=True)

    # Note: do NOT combine vae.enable_tiling() + use_stream=True with group offload (causes CPU/CUDA device mismatch in tiled_decode)
    if hasattr(pipe, "enable_group_offload"):
        try:
            pipe.enable_group_offload(
                onload_device=torch.device("cuda"),
                offload_device=torch.device("cpu"),
                offload_type="block_level",
                num_blocks_per_group=1,
                use_stream=False,
                low_cpu_mem_usage=True,
            )
            return "block_group_offload"
        except Exception as exc:
            print(f"⚠️ group offload 不可用（{exc}），改用 sequential_cpu_offload...", flush=True)

    pipe.enable_sequential_cpu_offload()
    return "sequential_cpu_offload"


def _build_bnb_nf4_quant_config(components: Tuple[str, ...], compute_dtype: Any) -> Any:
    """Build a Diffusers PipelineQuantizationConfig using bitsandbytes 4-bit NF4 double quantization."""
    from diffusers import BitsAndBytesConfig as DiffusersBnbConfig
    from diffusers import PipelineQuantizationConfig
    from transformers import BitsAndBytesConfig as TransformersBnbConfig

    quant_mapping: Dict[str, Any] = {}
    for comp in components:
        cfg_cls = TransformersBnbConfig if "text_encoder" in comp else DiffusersBnbConfig
        quant_mapping[comp] = cfg_cls(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
    return PipelineQuantizationConfig(quant_mapping=quant_mapping)


def _load_diffusers_pipeline(
    repo_id: str,
    pipeline_class_name: str,
    dtype: Any,
    *,
    quantization_config: Any = None,
) -> Any:
    """Resolve and load the requested Diffusers pipeline class, falling back to AutoPipelineForText2Image."""
    import diffusers

    pipe_cls = getattr(diffusers, pipeline_class_name, None)
    if pipe_cls is None:
        pipe_cls = diffusers.AutoPipelineForText2Image
    extra: Dict[str, Any] = {}
    if quantization_config is not None:
        extra["quantization_config"] = quantization_config
    try:
        return pipe_cls.from_pretrained(repo_id, dtype=dtype, **extra)
    except TypeError:
        return pipe_cls.from_pretrained(repo_id, torch_dtype=dtype, **extra)


class Krea2Generator:
    """Reusable multi-model photorealistic inference engine (Krea 2, Z-Image-Turbo, Qwen-Image, FLUX.2)."""

    def __init__(self, model: str = "turbo") -> None:
        import torch

        preset = resolve_model_preset(model)
        self.repo_id: str = preset["repo_id"]
        self.pipeline_class: str = str(preset.get("pipeline_class") or "AutoPipelineForText2Image")
        self.default_steps: int = preset["default_steps"]
        self.default_guidance: Optional[float] = preset.get("default_guidance")
        self.vram_full_gb: float = float(preset.get("vram_full_gb") or 38.0)
        self.vram_offload_gb: float = float(preset.get("vram_offload_gb") or 30.0)
        self.vram_fp8_offload_gb: float = float(preset.get("vram_fp8_offload_gb") or 18.0)
        self.vram_nf4_full_gb: float = float(preset.get("vram_nf4_full_gb") or 12.0)
        self.bnb_nf4_components: Tuple[str, ...] = tuple(preset.get("bnb_nf4_components") or ())

        gpu_name, vram_gb, is_high_vram = detect_gpu()
        self.is_high_vram = is_high_vram
        # Modern DiT + LLM text-encoder pipelines (Krea 2, Z-Image, Qwen-Image, FLUX.2)
        # overflow to NaN (all-black images) in float16; always prefer bfloat16 when supported.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

        print(f"⬇️ 載入 {self.repo_id}（{self.pipeline_class} | GPU: {gpu_name}, {vram_gb:.1f} GB, dtype={dtype}）...")
        self.pipe = None
        self.memory_mode = ""

        # On <=16GB GPUs (e.g. Standard Tesla T4 12.7GB RAM / 14.6GB VRAM), load eligible 6B models
        # with on-the-fly 4-bit NF4 quantization so both transformer + text_encoder fit in VRAM (~5.6GB)
        # without requiring High-RAM or CPU offloading.
        if (
            self.bnb_nf4_components
            and vram_gb < self.vram_offload_gb
            and vram_gb >= self.vram_nf4_full_gb
        ):
            try:
                os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
                qcfg = _build_bnb_nf4_quant_config(self.bnb_nf4_components, dtype)
                self.pipe = _load_diffusers_pipeline(
                    self.repo_id,
                    self.pipeline_class,
                    dtype,
                    quantization_config=qcfg,
                )
                if hasattr(self.pipe, "vae"):
                    self.pipe.vae.to("cuda")
                    if hasattr(self.pipe.vae, "enable_tiling"):
                        self.pipe.vae.enable_tiling()
                self.memory_mode = "bnb_nf4_4bit_full_gpu"
            except Exception as exc:
                print(f"⚠️ 4-bit NF4 量化載入不可用（{exc}），改用標準載入流程...", flush=True)
                self.pipe = None

        if self.pipe is None:
            self.pipe = _load_diffusers_pipeline(self.repo_id, self.pipeline_class, dtype)
            self.memory_mode = optimize_krea2_memory(
                self.pipe,
                vram_gb=vram_gb,
                dtype=dtype,
                vram_full_gb=self.vram_full_gb,
                vram_offload_gb=self.vram_offload_gb,
                vram_fp8_offload_gb=self.vram_fp8_offload_gb,
            )
        self.gen_device = (
            "cuda" if self.memory_mode in ("full_gpu_bf16", "bnb_nf4_4bit_full_gpu") else "cpu"
        )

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
        import inspect
        import torch

        if not prompt or not prompt.strip():
            raise ValueError("❌ 請輸入生圖提示詞 (prompt)。")

        use_steps = int(steps) if steps is not None and int(steps) > 0 else self.default_steps
        use_cfg: Optional[float] = (
            float(guidance_scale)
            if guidance_scale is not None and float(guidance_scale) >= 0
            else self.default_guidance
        )
        count = max(1, min(16, int(num_images)))

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        base_seed = int(seed) if int(seed) >= 0 else random.randint(1, 2_147_483_640)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        results: List[Dict[str, Any]] = []
        call_params = set(inspect.signature(self.pipe.__call__).parameters.keys())

        for idx in range(count):
            cur_seed = base_seed + idx
            gen = torch.Generator(device=self.gen_device).manual_seed(cur_seed)
            t0 = time.time()
            pipe_kwargs: Dict[str, Any] = {
                "prompt": prompt.strip(),
                "width": int(width),
                "height": int(height),
                "generator": gen,
            }
            if "num_inference_steps" in call_params:
                pipe_kwargs["num_inference_steps"] = use_steps
            if use_cfg is not None and "guidance_scale" in call_params:
                pipe_kwargs["guidance_scale"] = use_cfg
            if "use_kv_cache" in call_params:
                pipe_kwargs["use_kv_cache"] = True

            img = self.pipe(**pipe_kwargs).images[0]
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
