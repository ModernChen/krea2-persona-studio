"""CLI for compiling, validating, and executing modular ComfyUI workflows.

Usage:
    python3 -m comfy_modular.cli list
    python3 -m comfy_modular.cli compile spec.json --out-api out_api.json --out-ui out_ui.json
    python3 -m comfy_modular.cli validate workflow_api.json
    python3 -m comfy_modular.cli status --url http://127.0.0.1:8188
    python3 -m comfy_modular.cli run spec.json --url http://127.0.0.1:8188 --out-dir ./outputs
    python3 -m comfy_modular.cli free --url http://127.0.0.1:8188
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .blocks.rewriter import maybe_rewrite_prompt
from .client import ComfyClient
from .compiler import create_default_compiler
from .graph import ComfyGraph


def _cmd_list() -> int:
    compiler = create_default_compiler()
    payload = {
        "adapters": compiler.list_adapters(),
        "blocks": compiler.list_blocks(),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec)
    if not spec_path.is_file():
        print(f"Error: spec file not found: {spec_path}", file=sys.stderr)
        return 2

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if args.out_ui:
        spec.setdefault("output", {})["export_ui_json"] = True

    compiler = create_default_compiler()
    result = compiler.compile(spec)

    if args.out_api:
        out_api = Path(args.out_api)
        out_api.parent.mkdir(parents=True, exist_ok=True)
        out_api.write_text(
            json.dumps(result.api_prompt, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[OK] Wrote API workflow ({len(result.api_prompt)} nodes) -> {out_api}")

    if args.out_ui and result.ui_workflow is not None:
        out_ui = Path(args.out_ui)
        out_ui.parent.mkdir(parents=True, exist_ok=True)
        out_ui.write_text(
            json.dumps(result.ui_workflow, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[OK] Wrote UI workflow ({len(result.ui_workflow['nodes'])} nodes, "
            f"{len(result.ui_workflow['groups'])} groups) -> {out_ui}"
        )

    if not args.out_api and not args.out_ui:
        print(json.dumps(result.api_prompt, ensure_ascii=False, indent=2))
    elif args.print_summary:
        print(json.dumps(result.meta, ensure_ascii=False, indent=2))

    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    wf_path = Path(args.workflow)
    if not wf_path.is_file():
        print(f"Error: workflow file not found: {wf_path}", file=sys.stderr)
        return 2

    raw = json.loads(wf_path.read_text(encoding="utf-8"))
    graph = ComfyGraph.from_api_dict(raw)
    required = () if args.no_contract else ("ienc", "isamp", "isave")
    errors = graph.validate(required_ids=required)
    if errors:
        print("[FAIL] Workflow validation failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[OK] Valid ComfyUI API workflow ({len(graph)} nodes, topological order OK).")
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    client = ComfyClient(args.url, enable_ws=False)
    ok, msg = client.health_check()
    if not ok:
        print(f"[FAIL] Cannot reach {args.url}: {msg}", file=sys.stderr)
        return 2
    print(f"[OK] Connected to {args.url}: {msg}")
    return 0


def _cmd_free(args: argparse.Namespace) -> int:
    client = ComfyClient(args.url, enable_ws=False)
    client.free_vram(unload_models=True, free_memory=True)
    print(f"[OK] Requested VRAM unload & memory free on {args.url}")
    return 0


def _maybe_upload_path(
    client: ComfyClient,
    raw_ref: Any,
    base_dir: Path,
    *,
    kind: str = "image",
) -> Optional[str]:
    if not raw_ref or not isinstance(raw_ref, str):
        return None
    candidate = Path(raw_ref)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    if candidate.is_file():
        if kind == "video":
            uploaded_name = client.upload_video(candidate)
        else:
            uploaded_name = client.upload_image(candidate)
        print(f"[UPLOAD] {candidate.name} -> {uploaded_name}")
        return uploaded_name
    return None


def _upload_local_inputs(client: ComfyClient, spec: Dict[str, Any], base_dir: Path) -> None:
    """If inputs or module configs point to local image/video files, upload them to ComfyUI first."""
    inputs = spec.get("inputs") or {}
    for item in inputs.get("images") or []:
        if not isinstance(item, dict):
            continue
        uploaded = _maybe_upload_path(client, item.get("local_path") or item.get("comfy_name"), base_dir)
        if uploaded:
            item["comfy_name"] = uploaded

    for item in inputs.get("videos") or []:
        if not isinstance(item, dict):
            continue
        uploaded = _maybe_upload_path(
            client,
            item.get("local_path") or item.get("comfy_name"),
            base_dir,
            kind="video",
        )
        if uploaded:
            item["comfy_name"] = uploaded

    modules = spec.get("modules") or {}
    for mod_key in ("krea2_controlnet", "krea2_style", "krea2_edit"):
        mod_cfg = modules.get(mod_key)
        if not isinstance(mod_cfg, dict) or not mod_cfg.get("enabled", False):
            continue
        if isinstance(mod_cfg.get("image"), str):
            uploaded = _maybe_upload_path(client, mod_cfg["image"], base_dir)
            if uploaded:
                mod_cfg["image"] = uploaded
        if isinstance(mod_cfg.get("images"), list):
            updated_imgs = []
            for entry in mod_cfg["images"]:
                if isinstance(entry, str):
                    uploaded = _maybe_upload_path(client, entry, base_dir)
                    updated_imgs.append(uploaded or entry)
                elif isinstance(entry, dict):
                    uploaded = _maybe_upload_path(client, entry.get("local_path") or entry.get("comfy_name"), base_dir)
                    if uploaded:
                        entry["comfy_name"] = uploaded
                    updated_imgs.append(entry)
                else:
                    updated_imgs.append(entry)
            mod_cfg["images"] = updated_imgs

    h3_cn_cfg = modules.get("h3_fun_controlnet")
    if isinstance(h3_cn_cfg, dict) and h3_cn_cfg.get("enabled", False):
        for vid_key in ("control_video", "source_video"):
            if isinstance(h3_cn_cfg.get(vid_key), str):
                uploaded = _maybe_upload_path(client, h3_cn_cfg[vid_key], base_dir, kind="video")
                if uploaded:
                    h3_cn_cfg[vid_key] = uploaded
        if isinstance(h3_cn_cfg.get("mask_image"), str):
            uploaded = _maybe_upload_path(client, h3_cn_cfg["mask_image"], base_dir, kind="image")
            if uploaded:
                h3_cn_cfg["mask_image"] = uploaded


def _cmd_run(args: argparse.Namespace) -> int:
    spec_path = Path(args.spec)
    if not spec_path.is_file():
        print(f"Error: spec file not found: {spec_path}", file=sys.stderr)
        return 2

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if args.out_ui:
        spec.setdefault("output", {})["export_ui_json"] = True

    client = ComfyClient(
        args.url,
        stats_path=Path(args.stats_file) if args.stats_file else None,
        enable_ws=not args.no_ws,
    )
    try:
        ok, msg = client.health_check()
        if not ok:
            print(f"[FAIL] Cannot reach {args.url}: {msg}", file=sys.stderr)
            return 2
        print(f"[OK] ComfyUI ready: {msg}")

        _upload_local_inputs(client, spec, spec_path.parent)

        if ((spec.get("modules") or {}).get("rewriter") or {}).get("enabled", False):
            rewritten = maybe_rewrite_prompt(spec, client=client)
            spec["prompt"] = rewritten
            print(f"[REWRITE] Prompt updated ({len(rewritten)} chars)")

        compiler = create_default_compiler()
        compiled = compiler.compile(spec)

        if args.out_ui and compiled.ui_workflow is not None:
            out_ui = Path(args.out_ui)
            out_ui.parent.mkdir(parents=True, exist_ok=True)
            out_ui.write_text(
                json.dumps(compiled.ui_workflow, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[OK] Saved UI workflow -> {out_ui}")

        def _on_progress(info: Dict[str, Any]) -> None:
            print(
                f"  [{info['stage']}] step {info['step']}/{info['max_steps']} "
                f"({info['progress_pct']}%) | elapsed {info['elapsed_sec']}s | ETA ~{info['eta_sec']}s",
                flush=True,
            )

        res = client.run_compiled(
            compiled,
            out_dir=args.out_dir,
            timeout_sec=float(args.timeout),
            poll_interval=float(args.poll_interval),
            on_progress=_on_progress,
            free_after=bool(args.free_after),
        )

        if res.wiring_warnings:
            print("[WARN] Wiring verification issues:", file=sys.stderr)
            for w in res.wiring_warnings:
                print(f"  - {w}", file=sys.stderr)

        print(
            f"[DONE] prompt={res.prompt_id} seed={res.meta.get('seed')} "
            f"elapsed={res.elapsed_sec}s outputs={len(res.outputs)}"
        )
        for p in res.downloaded_paths:
            print(f"  -> {p}")
        return 0
    finally:
        client.close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="comfy_modular",
        description="Compile, validate, and execute modular ComfyUI workflows (API + UI JSON).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List registered adapters and blocks")

    p_compile = sub.add_parser("compile", help="Compile a TaskSpec JSON file")
    p_compile.add_argument("spec", help="Path to TaskSpec JSON")
    p_compile.add_argument("--out-api", help="Write compiled ComfyUI API JSON to this path")
    p_compile.add_argument("--out-ui", help="Write compiled ComfyUI Canvas UI JSON to this path")
    p_compile.add_argument("--print-summary", action="store_true", help="Print compilation metadata")

    p_val = sub.add_parser("validate", help="Validate an existing ComfyUI API JSON file")
    p_val.add_argument("workflow", help="Path to ComfyUI API JSON")
    p_val.add_argument(
        "--no-contract",
        action="store_true",
        help="Skip checking contracted IDs (ienc/isamp/isave)",
    )

    p_status = sub.add_parser("status", help="Check ComfyUI server status and GPU VRAM")
    p_status.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI server base URL")

    p_free = sub.add_parser("free", help="Unload models and free VRAM on ComfyUI server")
    p_free.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI server base URL")

    p_run = sub.add_parser("run", help="Compile and execute a TaskSpec JSON on a ComfyUI server")
    p_run.add_argument("spec", help="Path to TaskSpec JSON")
    p_run.add_argument("--url", default="http://127.0.0.1:8188", help="ComfyUI server base URL")
    p_run.add_argument("--out-dir", help="Optional local directory to download generated outputs")
    p_run.add_argument("--out-ui", help="Optional path to also export ComfyUI Canvas UI JSON")
    p_run.add_argument("--stats-file", help="Optional stats.json path for ETA learning")
    p_run.add_argument("--timeout", type=float, default=1800.0, help="Execution timeout in seconds")
    p_run.add_argument("--poll-interval", type=float, default=2.0, help="Status poll interval in seconds")
    p_run.add_argument("--no-ws", action="store_true", help="Disable WebSocket monitor (HTTP polling only)")
    p_run.add_argument("--free-after", action="store_true", help="Call POST /free after run finishes")

    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list()
    if args.command == "compile":
        return _cmd_compile(args)
    if args.command == "validate":
        return _cmd_validate(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "free":
        return _cmd_free(args)
    if args.command == "run":
        return _cmd_run(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
