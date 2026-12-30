"""Pre-stage prompt rewriter (local ComfyUI TextGenerate + /free, Gemini, or OpenAI).

Follows minimax-h3-colab's clean separation pattern:
  - Local mode executes a tiny standalone ComfyUI graph (`CLIPLoader -> TextGenerate -> PreviewAny`)
    and immediately calls `POST /free` to unload the LLM before the main diffusion graph runs.
  - Remote modes (`gemini`, `openai`) use Python stdlib `urllib` with keys read from arguments
    or environment variables (`GEMINI_API_KEY` / `OPENAI_API_KEY`), never saved into workflow JSON.
"""

from __future__ import annotations

import json
import os
import random
import re
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Any, Dict, Optional

from ..graph import ComfyGraph

if TYPE_CHECKING:
    from ..client import ComfyClient

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert prompt writer for Krea 2 photorealistic portrait photography. "
    "Preserve every trigger word (such as k2char), subject identity, clothing, and explicit user constraint. "
    "Expand sparse notes into a vivid, natural single-paragraph English photography prompt describing "
    "lighting, lens, framing, skin texture, and atmosphere. Return ONLY the rewritten prompt with no markdown."
)


def build_local_rewrite_graph(
    prompt: str,
    *,
    model_name: str = "qwen3vl_4b_fp8_scaled.safetensors",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    seed: Optional[int] = None,
    max_length: int = 512,
    temperature: float = 0.7,
    top_p: float = 0.85,
    top_k: int = 20,
    thinking: bool = False,
) -> ComfyGraph:
    """Build a standalone micro ComfyUI workflow for local LLM prompt rewriting."""
    chat_text = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    chat_text += "<think>\n" if thinking else "<think>\n\n</think>\n\n"

    actual_seed = int(seed) if seed is not None and seed >= 0 else random.randint(0, 2**31 - 1)
    g = ComfyGraph()
    g.add(
        "rw_clip",
        "CLIPLoader",
        title="Load Local Prompt Rewriter",
        clip_name=model_name,
        type="stable_diffusion",
        device="default",
    )
    gen_inputs: Dict[str, Any] = {
        "clip": ["rw_clip", 0],
        "prompt": chat_text,
        "max_length": int(max_length),
        "sampling_mode": "on",
        "sampling_mode.temperature": float(temperature),
        "sampling_mode.top_k": int(top_k),
        "sampling_mode.top_p": float(top_p),
        "sampling_mode.min_p": 0.0,
        "sampling_mode.repetition_penalty": 1.0,
        "sampling_mode.seed": actual_seed,
        "sampling_mode.presence_penalty": 0.0,
        "thinking": bool(thinking),
        "use_default_template": True,
        "mtp": "auto",
    }
    g.add("rw_gen", "TextGenerate", title="Rewrite Prompt (Local)", **gen_inputs)
    g.add("rw_out", "PreviewAny", title="Rewritten Prompt Output", source=["rw_gen", 0])
    return g


def _clean_rewritten_text(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    cleaned = re.sub(r"^```\w*\n|\n```$", "", cleaned).strip()
    return cleaned


def _http_post_json(url: str, payload: Dict[str, Any], headers: Dict[str, str], timeout: int = 120) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:1000]
        raise RuntimeError(f"Rewriter HTTP {exc.code}: {body}") from exc


def rewrite_with_local_comfy(
    client: "ComfyClient",
    prompt: str,
    cfg: Dict[str, Any],
    *,
    timeout_sec: float = 300.0,
    poll_interval: float = 0.5,
) -> str:
    """Run local TextGenerate workflow on ComfyUI and unload VRAM via /free afterwards."""
    from ..client import ComfyAPIError

    graph = build_local_rewrite_graph(
        prompt,
        model_name=str(cfg.get("model") or "qwen3vl_4b_fp8_scaled.safetensors"),
        system_prompt=str(cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT),
        seed=cfg.get("seed"),
        max_length=int(cfg.get("max_length", 512)),
        temperature=float(cfg.get("temperature", 0.7)),
        top_p=float(cfg.get("top_p", 0.85)),
        top_k=int(cfg.get("top_k", 20)),
        thinking=bool(cfg.get("thinking", False)),
    )
    pid = client.queue_prompt(graph.to_api_dict())

    import time
    t0 = time.time()
    entry: Optional[Dict[str, Any]] = None
    while True:
        hist = client.history(pid)
        if pid in hist:
            entry = hist[pid]
            break
        if time.time() - t0 > timeout_sec:
            raise ComfyAPIError(f"Local prompt rewrite timed out ({pid})")
        time.sleep(poll_interval)

    err = client._extract_error(entry)
    if err:
        raise ComfyAPIError(f"Local prompt rewrite failed: {err}")

    if cfg.get("free_after", True):
        try:
            client.free_vram(unload_models=True, free_memory=True)
        except Exception:
            pass

    raw_chunks = ((entry.get("outputs") or {}).get("rw_out") or {}).get("text") or []
    rewritten = _clean_rewritten_text("".join(str(c) for c in raw_chunks))
    return rewritten or prompt


def rewrite_with_gemini(prompt: str, cfg: Dict[str, Any], *, api_key: Optional[str] = None) -> str:
    key = (api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        raise ValueError("Gemini rewriter requires api_key or GEMINI_API_KEY environment variable.")
    model = str(cfg.get("model") or "gemini-2.5-flash")
    system = str(cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": float(cfg.get("temperature", 0.7))},
    }
    resp = _http_post_json(url, payload, headers={})
    parts = (((resp.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [])
    text = "".join(str(p.get("text") or "") for p in parts)
    return _clean_rewritten_text(text) or prompt


def rewrite_with_openai(prompt: str, cfg: Dict[str, Any], *, api_key: Optional[str] = None) -> str:
    base_url = str(cfg.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    key = (api_key or os.environ.get("OPENAI_API_KEY") or "").strip()
    model = str(cfg.get("model") or "gpt-4o-mini")
    system = str(cfg.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    payload = {
        "model": model,
        "temperature": float(cfg.get("temperature", 0.7)),
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    resp = _http_post_json(f"{base_url}/chat/completions", payload, headers=headers)
    text = str((((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""))
    return _clean_rewritten_text(text) or prompt


def maybe_rewrite_prompt(
    spec: Dict[str, Any],
    *,
    client: Optional[ComfyClient] = None,
    api_key: Optional[str] = None,
) -> str:
    """Rewrite spec['prompt'] if modules.rewriter.enabled is True; otherwise return original."""
    prompt = str(spec.get("prompt") or "").strip()
    rw_cfg = ((spec.get("modules") or {}).get("rewriter") or {})
    if not rw_cfg.get("enabled", False):
        return prompt

    provider = str(rw_cfg.get("provider") or "local").lower()
    if provider == "local":
        if client is None:
            raise ValueError("Local prompt rewriter requires a ComfyClient instance.")
        return rewrite_with_local_comfy(client, prompt, rw_cfg)
    if provider == "gemini":
        return rewrite_with_gemini(prompt, rw_cfg, api_key=api_key)
    if provider == "openai":
        return rewrite_with_openai(prompt, rw_cfg, api_key=api_key)
    raise ValueError(f"Unknown rewriter provider '{provider}'. Expected 'local', 'gemini', or 'openai'.")
