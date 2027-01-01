"""Export a ComfyGraph (API graph) into a ComfyUI Canvas UI Workflow JSON (v0.4).

Computes a clean left-to-right DAG column layout, maps semantic node IDs to
integer LiteGraph IDs, builds typed link tables, orders widget values to match
ComfyUI's frontend expectations, and draws LiteGraph group boxes automatically.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from .context import is_node_link
from .graph import ComfyGraph, GraphNode


@dataclass(frozen=True)
class NodeUISpec:
    """ComfyUI LiteGraph visual metadata for a known node class_type."""

    size: Tuple[int, int]
    input_slots: Tuple[Tuple[str, str], ...]   # ((input_name, comfy_type), ...)
    output_slots: Tuple[Tuple[str, str], ...]  # ((output_name, comfy_type), ...)
    widget_keys: Tuple[str, ...]               # Ordered keys from node.inputs
    widget_builder: Optional[Callable[[Dict[str, Any]], List[Any]]] = None


def _ksampler_widgets(inputs: Dict[str, Any]) -> List[Any]:
    # ComfyUI frontend inserts a "control_after_generate" widget right after seed.
    return [
        inputs.get("seed", 0),
        "randomize",
        inputs.get("steps", 8),
        inputs.get("cfg", 1.0),
        inputs.get("sampler_name", "euler"),
        inputs.get("scheduler", "simple"),
        inputs.get("denoise", 1.0),
    ]


def _load_image_widgets(inputs: Dict[str, Any]) -> List[Any]:
    return [inputs.get("image", ""), "image"]


NODE_UI_SPECS: Dict[str, NodeUISpec] = {
    "UNETLoader": NodeUISpec(
        size=(360, 82),
        input_slots=(),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("unet_name", "weight_dtype"),
    ),
    "LoraLoaderModelOnly": NodeUISpec(
        size=(360, 82),
        input_slots=(("model", "MODEL"),),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("lora_name", "strength_model"),
    ),
    "LoraLoaderBypassModelOnly": NodeUISpec(
        size=(360, 82),
        input_slots=(("model", "MODEL"),),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("lora_name", "strength_model"),
    ),
    "CLIPLoader": NodeUISpec(
        size=(360, 106),
        input_slots=(),
        output_slots=(("CLIP", "CLIP"),),
        widget_keys=("clip_name", "type", "device"),
    ),
    "VAELoader": NodeUISpec(
        size=(360, 58),
        input_slots=(),
        output_slots=(("VAE", "VAE"),),
        widget_keys=("vae_name",),
    ),
    "CLIPTextEncode": NodeUISpec(
        size=(360, 160),
        input_slots=(("clip", "CLIP"),),
        output_slots=(("CONDITIONING", "CONDITIONING"),),
        widget_keys=("text",),
    ),
    "ConditioningZeroOut": NodeUISpec(
        size=(220, 42),
        input_slots=(("conditioning", "CONDITIONING"),),
        output_slots=(("CONDITIONING", "CONDITIONING"),),
        widget_keys=(),
    ),
    "EmptyLatentImage": NodeUISpec(
        size=(315, 106),
        input_slots=(),
        output_slots=(("LATENT", "LATENT"),),
        widget_keys=("width", "height", "batch_size"),
    ),
    "LoadImage": NodeUISpec(
        size=(320, 314),
        input_slots=(),
        output_slots=(("IMAGE", "IMAGE"), ("MASK", "MASK")),
        widget_keys=("image",),
        widget_builder=_load_image_widgets,
    ),
    "ImageScale": NodeUISpec(
        size=(315, 130),
        input_slots=(("image", "IMAGE"),),
        output_slots=(("IMAGE", "IMAGE"),),
        widget_keys=("upscale_method", "width", "height", "crop"),
    ),
    "VAEEncode": NodeUISpec(
        size=(210, 46),
        input_slots=(("pixels", "IMAGE"), ("vae", "VAE")),
        output_slots=(("LATENT", "LATENT"),),
        widget_keys=(),
    ),
    "KSampler": NodeUISpec(
        size=(315, 262),
        input_slots=(
            ("model", "MODEL"),
            ("positive", "CONDITIONING"),
            ("negative", "CONDITIONING"),
            ("latent_image", "LATENT"),
        ),
        output_slots=(("LATENT", "LATENT"),),
        widget_keys=("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"),
        widget_builder=_ksampler_widgets,
    ),
    "VAEDecode": NodeUISpec(
        size=(210, 46),
        input_slots=(("samples", "LATENT"), ("vae", "VAE")),
        output_slots=(("IMAGE", "IMAGE"),),
        widget_keys=(),
    ),
    "SaveImage": NodeUISpec(
        size=(340, 360),
        input_slots=(("images", "IMAGE"),),
        output_slots=(),
        widget_keys=("filename_prefix",),
    ),
    "UpscaleModelLoader": NodeUISpec(
        size=(320, 58),
        input_slots=(),
        output_slots=(("UPSCALE_MODEL", "UPSCALE_MODEL"),),
        widget_keys=("model_name",),
    ),
    "ImageUpscaleWithModel": NodeUISpec(
        size=(260, 46),
        input_slots=(("upscale_model", "UPSCALE_MODEL"), ("image", "IMAGE")),
        output_slots=(("IMAGE", "IMAGE"),),
        widget_keys=(),
    ),
    "ImageScaleBy": NodeUISpec(
        size=(300, 82),
        input_slots=(("image", "IMAGE"),),
        output_slots=(("IMAGE", "IMAGE"),),
        widget_keys=("upscale_method", "scale_by"),
    ),
    "Krea2NormalizedAttentionGuidance": NodeUISpec(
        size=(340, 178),
        input_slots=(("model", "MODEL"), ("nag_negative", "CONDITIONING")),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("phi", "tau", "alpha", "sigma_start", "sigma_end"),
    ),
    "Krea2ControlLoRALoader": NodeUISpec(
        size=(350, 82),
        input_slots=(("model", "MODEL"),),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("lora_name", "strength"),
    ),
    "Krea2ControlImageEncode": NodeUISpec(
        size=(340, 226),
        input_slots=(("control_image", "IMAGE"), ("vae", "VAE"), ("latent", "LATENT")),
        output_slots=(("LATENT", "LATENT"), ("IMAGE", "IMAGE")),
        widget_keys=("resize", "upscale_method", "crop", "channel_mode", "normalize", "invert", "batch_mode"),
    ),
    "Krea2ControlApply": NodeUISpec(
        size=(280, 62),
        input_slots=(("model", "MODEL"), ("control_latent", "LATENT")),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=(),
    ),
    "Krea2StyleReference": NodeUISpec(
        size=(320, 106),
        input_slots=(("vae", "VAE"), ("target_latent", "LATENT"), ("reference_image", "IMAGE")),
        output_slots=(("LATENT", "LATENT"), ("IMAGE", "IMAGE"), ("STRING", "STRING")),
        widget_keys=("fit", "upscale_method"),
    ),
    "Krea2StyleTransfer": NodeUISpec(
        size=(360, 340),
        input_slots=(
            ("model", "MODEL"),
            ("reference_latent", "LATENT"),
            ("ref_conditioning", "CONDITIONING"),
        ),
        output_slots=(("MODEL", "MODEL"), ("LATENT", "LATENT"), ("STRING", "STRING")),
        widget_keys=(
            "mode",
            "style_strength",
            "value_adain_strength",
            "ref_value_mix",
            "ref_k_strength",
            "rf_mode",
            "gamma",
            "beta",
            "high_scale_start",
            "high_scale_end",
            "low_scale_start",
            "low_scale_end",
            "adain_strength",
            "blocks",
        ),
    ),
    "Krea2EditGroundedEncode": NodeUISpec(
        size=(360, 220),
        input_slots=(("clip", "CLIP"), ("image", "IMAGE"), ("image_b", "IMAGE")),
        output_slots=(("CONDITIONING", "CONDITIONING"),),
        widget_keys=("prompt", "grounding_px", "system_prompt"),
    ),
    "Krea2EditModelPatch": NodeUISpec(
        size=(360, 210),
        input_slots=(
            ("model", "MODEL"),
            ("source_latent", "LATENT"),
            ("source_latent_b", "LATENT"),
            ("vae", "VAE"),
            ("source_image", "IMAGE"),
            ("source_image_b", "IMAGE"),
            ("target_latent", "LATENT"),
        ),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("ref_boost", "ref_boost_a", "fit_mode"),
    ),
    "TextEncodeKrea2OstrisEdit": NodeUISpec(
        size=(360, 200),
        input_slots=(
            ("clip", "CLIP"),
            ("vae", "VAE"),
            ("image1", "IMAGE"),
            ("image2", "IMAGE"),
            ("image3", "IMAGE"),
        ),
        output_slots=(("CONDITIONING", "CONDITIONING"),),
        widget_keys=("prompt",),
    ),
    "Krea2OstrisEditModelPatch": NodeUISpec(
        size=(320, 62),
        input_slots=(("model", "MODEL"),),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("kv_cache",),
    ),
    # Phase 4: P-H3-Image & MiniMax H3 video nodes
    "MiniMaxH3SigmaShift": NodeUISpec(
        size=(300, 82),
        input_slots=(("model", "MODEL"),),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("shift_video", "shift_audio"),
    ),
    "PH3ImageConditioning": NodeUISpec(
        size=(360, 220),
        input_slots=(("clip", "CLIP"), ("vae", "VAE")),
        output_slots=(("CONDITIONING", "CONDITIONING"), ("LATENT", "LATENT")),
        widget_keys=("prompt", "width", "height"),
    ),
    "BasicGuider": NodeUISpec(
        size=(240, 46),
        input_slots=(("model", "MODEL"), ("conditioning", "CONDITIONING")),
        output_slots=(("GUIDER", "GUIDER"),),
        widget_keys=(),
    ),
    "RandomNoise": NodeUISpec(
        size=(260, 82),
        input_slots=(),
        output_slots=(("NOISE", "NOISE"),),
        widget_keys=("noise_seed",),
    ),
    "KSamplerSelect": NodeUISpec(
        size=(260, 58),
        input_slots=(),
        output_slots=(("SAMPLER", "SAMPLER"),),
        widget_keys=("sampler_name",),
    ),
    "ManualSigmas": NodeUISpec(
        size=(340, 82),
        input_slots=(),
        output_slots=(("SIGMAS", "SIGMAS"),),
        widget_keys=("sigmas",),
    ),
    "SamplerCustomAdvanced": NodeUISpec(
        size=(315, 160),
        input_slots=(
            ("noise", "NOISE"),
            ("guider", "GUIDER"),
            ("sampler", "SAMPLER"),
            ("sigmas", "SIGMAS"),
            ("latent_image", "LATENT"),
        ),
        output_slots=(("LATENT", "LATENT"), ("LATENT", "LATENT")),
        widget_keys=(),
    ),
    "ModelAttentionBackend": NodeUISpec(
        size=(320, 58),
        input_slots=(("model", "MODEL"),),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("attention",),
    ),
    "BlockSparseAttention": NodeUISpec(
        size=(340, 210),
        input_slots=(("model", "MODEL"),),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=(
            "selection",
            "selection.tau",
            "start_percent",
            "end_percent",
            "dense_blocks",
            "min_tokens",
            "extra_tokens",
            "sink_conditioning",
            "verbose",
        ),
    ),
    "PrimitiveFloat": NodeUISpec(
        size=(220, 58),
        input_slots=(),
        output_slots=(("FLOAT", "FLOAT"),),
        widget_keys=("value",),
    ),
    "ComfyMathExpression": NodeUISpec(
        size=(320, 100),
        input_slots=(("values.a", "FLOAT"),),
        output_slots=(("FLOAT", "FLOAT"), ("INT", "INT")),
        widget_keys=("expression",),
    ),
    "MiniMaxH3ReferenceToVideo": NodeUISpec(
        size=(380, 260),
        input_slots=(
            ("clip", "CLIP"),
            ("vae", "VAE"),
            ("audio_vae", "VAE"),
            ("length", "INT"),
        ),
        output_slots=(("CONDITIONING", "CONDITIONING"), ("LATENT", "LATENT")),
        widget_keys=("prompt", "width", "height", "ref_image_size"),
    ),
    "MiniMaxH3ImageToVideo": NodeUISpec(
        size=(380, 220),
        input_slots=(
            ("clip", "CLIP"),
            ("vae", "VAE"),
            ("length", "INT"),
            ("first_frame", "IMAGE"),
            ("last_frame", "IMAGE"),
        ),
        output_slots=(("CONDITIONING", "CONDITIONING"), ("LATENT", "LATENT")),
        widget_keys=("prompt", "width", "height"),
    ),
    "MiniMaxH3SemanticBridgeConfigT8": NodeUISpec(
        size=(340, 190),
        input_slots=(),
        output_slots=(("SEMANTIC_BRIDGE", "SEMANTIC_BRIDGE"),),
        widget_keys=("model_name", "enabled", "alpha", "magnitude_match", "token_scope", "device", "chunk_tokens"),
    ),
    "MiniMaxH3SemanticBridgeApplyT8": NodeUISpec(
        size=(300, 62),
        input_slots=(("conditioning", "CONDITIONING"), ("semantic_bridge", "SEMANTIC_BRIDGE")),
        output_slots=(("CONDITIONING", "CONDITIONING"),),
        widget_keys=(),
    ),
    "BasicScheduler": NodeUISpec(
        size=(280, 106),
        input_slots=(("model", "MODEL"),),
        output_slots=(("SIGMAS", "SIGMAS"),),
        widget_keys=("scheduler", "steps", "denoise"),
    ),
    "SelfLiftH3Sampler": NodeUISpec(
        size=(340, 280),
        input_slots=(
            ("model", "MODEL"),
            ("positive", "CONDITIONING"),
            ("negative", "CONDITIONING"),
            ("vae", "VAE"),
            ("latent_image", "LATENT"),
            ("sampler", "SAMPLER"),
            ("sigmas", "SIGMAS"),
        ),
        output_slots=(("LATENT", "LATENT"),),
        widget_keys=(
            "seed",
            "cfg",
            "transition_step",
            "lowres_scale",
            "rho",
            "w_min",
            "w_max",
            "upscaler_model",
            "highres_tiling",
            "upscaler_unload",
        ),
    ),
    "VAEDecodeAudio": NodeUISpec(
        size=(220, 46),
        input_slots=(("samples", "LATENT"), ("vae", "VAE")),
        output_slots=(("AUDIO", "AUDIO"),),
        widget_keys=(),
    ),
    "CreateVideo": NodeUISpec(
        size=(240, 82),
        input_slots=(("images", "IMAGE"), ("audio", "AUDIO")),
        output_slots=(("VIDEO", "VIDEO"),),
        widget_keys=("fps",),
    ),
    "SaveVideo": NodeUISpec(
        size=(340, 320),
        input_slots=(("video", "VIDEO"),),
        output_slots=(),
        widget_keys=("filename_prefix", "format", "format.codec"),
    ),
    "LoadVideo": NodeUISpec(
        size=(300, 82),
        input_slots=(),
        output_slots=(("VIDEO", "VIDEO"),),
        widget_keys=("file",),
    ),
    "GetVideoComponents": NodeUISpec(
        size=(260, 62),
        input_slots=(("video", "VIDEO"),),
        output_slots=(("IMAGE", "IMAGE"), ("AUDIO", "AUDIO"), ("FLOAT", "FLOAT")),
        widget_keys=(),
    ),
    "LoadAudio": NodeUISpec(
        size=(300, 82),
        input_slots=(),
        output_slots=(("AUDIO", "AUDIO"),),
        widget_keys=("audio",),
    ),
    "MiniMaxH3MotionContext": NodeUISpec(
        size=(340, 170),
        input_slots=(
            ("conditioning", "CONDITIONING"),
            ("vae", "VAE"),
            ("latent", "LATENT"),
            ("context_frames", "IMAGE"),
            ("audio_vae", "VAE"),
            ("context_audio", "AUDIO"),
        ),
        output_slots=(("CONDITIONING", "CONDITIONING"), ("INT", "INT")),
        widget_keys=("context_length", "audio_context_length"),
    ),
    "MiniMaxH3MotionContextTrim": NodeUISpec(
        size=(300, 120),
        input_slots=(("images", "IMAGE"), ("trim_frames", "INT"), ("audio", "AUDIO")),
        output_slots=(("IMAGE", "IMAGE"), ("AUDIO", "AUDIO")),
        widget_keys=("fps", "match_tail"),
    ),
    "ModelPatchLoader": NodeUISpec(
        size=(360, 62),
        input_slots=(),
        output_slots=(("MODEL_PATCH", "MODEL_PATCH"),),
        widget_keys=("name",),
    ),
    "MiniMaxH3FunControlNetApply": NodeUISpec(
        size=(340, 210),
        input_slots=(
            ("model", "MODEL"),
            ("model_patch", "MODEL_PATCH"),
            ("vae", "VAE"),
            ("control_video", "IMAGE"),
            ("mask", "MASK"),
            ("source_video", "IMAGE"),
        ),
        output_slots=(("MODEL", "MODEL"),),
        widget_keys=("strength", "start_percent", "end_percent"),
    ),
    "Canny": NodeUISpec(
        size=(260, 96),
        input_slots=(("image", "IMAGE"),),
        output_slots=(("IMAGE", "IMAGE"),),
        widget_keys=("low_threshold", "high_threshold"),
    ),
}

GROUP_COLORS: Dict[str, str] = {
    "Model & LoRA": "#3f789e",
    "Control & Reference": "#2f6f7e",
    "Prompt & Conditioning": "#2a5d4d",
    "Sampling": "#6b4c9a",
    "Post-Processing": "#8a5a2b",
    "Output": "#3b6e3b",
}


def register_node_ui_spec(class_type: str, spec: NodeUISpec) -> None:
    """Register or override LiteGraph UI metadata for a ComfyUI node class_type."""
    NODE_UI_SPECS[class_type] = spec


def _compute_depths(graph: ComfyGraph, topo_order: List[str]) -> Dict[str, int]:
    """Compute column depth for each node (0 for sources, max(parent)+1 otherwise)."""
    depths: Dict[str, int] = {}
    for nid in topo_order:
        deps = graph.dependencies(nid)
        if not deps:
            depths[nid] = 0
        else:
            depths[nid] = max(depths[src] for _, src, _ in deps) + 1
    return depths


def _layout_positions(
    graph: ComfyGraph,
    topo_order: List[str],
    *,
    start_x: int = 60,
    start_y: int = 80,
    col_gap: int = 80,
    row_gap: int = 60,
) -> Dict[str, Tuple[int, int]]:
    """Arrange nodes cleanly left-to-right by DAG depth with non-overlapping columns."""
    depths = _compute_depths(graph, topo_order)
    columns: Dict[int, List[str]] = {}
    for nid in topo_order:
        columns.setdefault(depths[nid], []).append(nid)

    positions: Dict[str, Tuple[int, int]] = {}
    cur_x = start_x

    for col_idx in sorted(columns):
        col_nodes = columns[col_idx]
        col_width = 0
        cur_y = start_y

        for nid in col_nodes:
            node = graph.get(nid)
            spec = NODE_UI_SPECS.get(node.class_type)
            w, h = spec.size if spec else (320, 120)
            positions[nid] = (cur_x, cur_y)
            cur_y += h + row_gap
            col_width = max(col_width, w)

        cur_x += col_width + col_gap

    return positions


def _build_groups(
    graph: ComfyGraph,
    positions: Dict[str, Tuple[int, int]],
) -> List[Dict[str, Any]]:
    """Compute LiteGraph group bounding boxes for nodes sharing a group label."""
    grouped: Dict[str, List[str]] = {}
    for nid, node in graph.nodes.items():
        if node.group:
            grouped.setdefault(node.group, []).append(nid)

    groups: List[Dict[str, Any]] = []
    pad_x, pad_top, pad_bottom = 24, 52, 24

    for group_name, nids in grouped.items():
        min_x = min(positions[nid][0] for nid in nids)
        min_y = min(positions[nid][1] for nid in nids)
        max_x = max(
            positions[nid][0]
            + (NODE_UI_SPECS[graph.get(nid).class_type].size[0]
               if graph.get(nid).class_type in NODE_UI_SPECS else 320)
            for nid in nids
        )
        max_y = max(
            positions[nid][1]
            + (NODE_UI_SPECS[graph.get(nid).class_type].size[1]
               if graph.get(nid).class_type in NODE_UI_SPECS else 120)
            for nid in nids
        )
        groups.append(
            {
                "title": group_name,
                "bounding": [
                    min_x - pad_x,
                    min_y - pad_top,
                    (max_x - min_x) + pad_x * 2,
                    (max_y - min_y) + pad_top + pad_bottom,
                ],
                "color": GROUP_COLORS.get(group_name, "#4a6572"),
                "font_size": 24,
                "flags": {},
            }
        )
    return groups


def export_ui_workflow(graph: ComfyGraph) -> Dict[str, Any]:
    """Convert a validated ComfyGraph into a ComfyUI Canvas UI workflow (version 0.4)."""
    topo_order = graph.topological_order()
    positions = _layout_positions(graph, topo_order)

    # Assign deterministic 1-based integer IDs in topological order
    str_to_int: Dict[str, int] = {nid: idx + 1 for idx, nid in enumerate(topo_order)}

    # Pre-scan output slots needed per node (for both known and fallback nodes)
    output_links_map: Dict[Tuple[str, int], List[int]] = {}
    links: List[List[Any]] = []
    node_input_links: Dict[Tuple[str, str], Tuple[int, str]] = {}

    next_link_id = 1
    for dst_nid in topo_order:
        dst_node: GraphNode = graph.get(dst_nid)
        dst_spec = NODE_UI_SPECS.get(dst_node.class_type)

        # Build ordered input slot index map for destination node
        if dst_spec:
            slot_names = [name for name, _ in dst_spec.input_slots]
            slot_types = {name: typ for name, typ in dst_spec.input_slots}
        else:
            slot_names = [k for k, v in dst_node.inputs.items() if is_node_link(v)]
            slot_types = {name: "*" for name in slot_names}

        for input_name, val in dst_node.inputs.items():
            if not is_node_link(val):
                continue
            src_nid, src_slot = val[0], val[1]
            src_node = graph.get(src_nid)
            src_spec = NODE_UI_SPECS.get(src_node.class_type)

            if input_name not in slot_names:
                slot_names.append(input_name)
                slot_types[input_name] = "*"
            dst_slot_idx = slot_names.index(input_name)

            # Determine link data type
            data_type = slot_types.get(input_name, "*")
            if data_type == "*" and src_spec and src_slot < len(src_spec.output_slots):
                data_type = src_spec.output_slots[src_slot][1]

            link_id = next_link_id
            next_link_id += 1
            links.append(
                [
                    link_id,
                    str_to_int[src_nid],
                    src_slot,
                    str_to_int[dst_nid],
                    dst_slot_idx,
                    data_type,
                ]
            )
            output_links_map.setdefault((src_nid, src_slot), []).append(link_id)
            node_input_links[(dst_nid, input_name)] = (link_id, data_type)

    ui_nodes: List[Dict[str, Any]] = []
    for order_idx, nid in enumerate(topo_order):
        node = graph.get(nid)
        spec = NODE_UI_SPECS.get(node.class_type)
        size = list(spec.size) if spec else [320, 120]
        pos = list(positions[nid])

        # Build UI inputs array
        ui_inputs: List[Dict[str, Any]] = []
        if spec:
            seen_names = set()
            for slot_name, slot_type in spec.input_slots:
                link_info = node_input_links.get((nid, slot_name))
                ui_inputs.append(
                    {
                        "name": slot_name,
                        "type": slot_type,
                        "link": link_info[0] if link_info else None,
                    }
                )
                seen_names.add(slot_name)
            # Append any extra dynamic linked inputs not in static spec
            for input_name, val in node.inputs.items():
                if is_node_link(val) and input_name not in seen_names:
                    link_id, data_type = node_input_links[(nid, input_name)]
                    ui_inputs.append(
                        {"name": input_name, "type": data_type, "link": link_id}
                    )
        else:
            for input_name, val in node.inputs.items():
                if is_node_link(val):
                    link_id, data_type = node_input_links[(nid, input_name)]
                    ui_inputs.append(
                        {"name": input_name, "type": data_type, "link": link_id}
                    )

        # Build UI outputs array
        ui_outputs: List[Dict[str, Any]] = []
        if spec:
            for slot_idx, (out_name, out_type) in enumerate(spec.output_slots):
                ui_outputs.append(
                    {
                        "name": out_name,
                        "type": out_type,
                        "links": output_links_map.get((nid, slot_idx), []),
                        "slot_index": slot_idx,
                    }
                )
        else:
            used_slots = sorted(
                slot for (src_id, slot) in output_links_map if src_id == nid
            )
            for slot_idx in used_slots:
                ui_outputs.append(
                    {
                        "name": f"OUT_{slot_idx}",
                        "type": "*",
                        "links": output_links_map.get((nid, slot_idx), []),
                        "slot_index": slot_idx,
                    }
                )

        # Build widget values
        if spec and spec.widget_builder is not None:
            widgets = spec.widget_builder(node.inputs)
        elif spec:
            widgets = [node.inputs[k] for k in spec.widget_keys if k in node.inputs]
        else:
            widgets = [v for v in node.inputs.values() if not is_node_link(v)]

        ui_node: Dict[str, Any] = {
            "id": str_to_int[nid],
            "type": node.class_type,
            "pos": pos,
            "size": size,
            "flags": {},
            "order": order_idx,
            "mode": 0,
            "inputs": ui_inputs,
            "outputs": ui_outputs,
            "properties": {
                "Node name for S&R": node.class_type,
                "comfy_modular_id": nid,
            },
            "widgets_values": widgets,
        }
        if node.title:
            ui_node["title"] = node.title
        ui_nodes.append(ui_node)

    return {
        "last_node_id": len(topo_order),
        "last_link_id": next_link_id - 1,
        "nodes": ui_nodes,
        "links": links,
        "groups": _build_groups(graph, positions),
        "config": {},
        "extra": {
            "comfy_modular": {
                "contract_map": {
                    nid: str_to_int[nid]
                    for nid in ("ienc", "isamp", "isave")
                    if nid in str_to_int
                }
            }
        },
        "version": 0.4,
    }
