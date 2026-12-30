"""Semantic bus (PipeContext), contracted node IDs, and dimension utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

# Contracted node IDs shared across every ModelAdapter so monitoring,
# wiring verification, and artifact retrieval remain model-agnostic.
N_ENC = "ienc"    # Primary conditioning / reference encoder node
N_SAMP = "isamp"  # Primary sampler node (tracked by WebSocket progress)
N_SAVE = "isave"  # Final output node (SaveImage / SaveVideo)

CONTRACT_NODE_IDS: Tuple[str, ...] = (N_ENC, N_SAMP, N_SAVE)

NodeRef = Tuple[str, int]

ASPECT_RATIOS: Dict[str, Tuple[int, int]] = {
    "1:1": (1, 1),
    "3:4": (3, 4),
    "4:3": (4, 3),
    "2:3": (2, 3),
    "3:2": (3, 2),
    "16:9": (16, 9),
    "9:16": (9, 16),
    "21:9": (21, 9),
}


def ref(node_id: str, slot: int = 0) -> NodeRef:
    """Create a typed reference to a node's output slot."""
    return (node_id, slot)


def is_node_link(value: Any) -> bool:
    """Return True if value looks like a ComfyUI [node_id, slot_index] link."""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    )


def round_multiple(value: float, multiple: int = 32) -> int:
    """Round a positive dimension to the nearest valid multiple."""
    if multiple <= 1:
        return max(1, int(round(value)))
    return max(multiple, int(round(value / multiple)) * multiple)


def resolve_dimensions(
    size_cfg: Optional[Dict[str, Any]],
    *,
    default_long_side: int = 1024,
    multiple: int = 32,
) -> Tuple[int, int]:
    """Resolve (width, height) from explicit dimensions, aspect+long_side, or megapixels."""
    cfg = size_cfg or {}

    explicit_w = cfg.get("width")
    explicit_h = cfg.get("height")
    if explicit_w and explicit_h:
        return (
            round_multiple(float(explicit_w), multiple),
            round_multiple(float(explicit_h), multiple),
        )

    aspect_key = str(cfg.get("aspect") or "1:1").strip()
    if aspect_key in ASPECT_RATIOS:
        a, b = ASPECT_RATIOS[aspect_key]
    elif ":" in aspect_key:
        parts = aspect_key.split(":", 1)
        try:
            a, b = float(parts[0]), float(parts[1])
            if a <= 0 or b <= 0:
                a, b = 1.0, 1.0
        except ValueError:
            a, b = 1.0, 1.0
    else:
        a, b = 1.0, 1.0

    megapixels = cfg.get("megapixels")
    if megapixels is not None:
        total_px = max(0.05, float(megapixels)) * 1_000_000.0
        ratio = a / b
        w = math.sqrt(total_px * ratio)
        h = w / ratio
        return round_multiple(w, multiple), round_multiple(h, multiple)

    long_side = float(cfg.get("long_side") or default_long_side)
    if a >= b:
        w, h = long_side, long_side * (b / a)
    else:
        w, h = long_side * (a / b), long_side
    return round_multiple(w, multiple), round_multiple(h, multiple)


@dataclass
class PipeContext:
    """Semantic signal bus passed through adapters and workflow blocks.

    Each field holds the current upstream (node_id, output_slot) for that
    data type, eliminating hardcoded numeric node IDs between modules.
    """

    model: Optional[NodeRef] = None
    clip: Optional[NodeRef] = None
    vae: Optional[NodeRef] = None
    audio_vae: Optional[NodeRef] = None
    positive: Optional[NodeRef] = None
    negative: Optional[NodeRef] = None
    latent: Optional[NodeRef] = None
    image: Optional[NodeRef] = None
    audio: Optional[NodeRef] = None
    video: Optional[NodeRef] = None
    meta: Dict[str, Any] = field(default_factory=dict)
