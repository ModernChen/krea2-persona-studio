"""Offline CLI for compiling and validating modular ComfyUI workflows.

Usage:
    python3 -m comfy_modular.cli list
    python3 -m comfy_modular.cli compile spec.json --out-api out_api.json --out-ui out_ui.json
    python3 -m comfy_modular.cli validate workflow_api.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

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


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="comfy_modular",
        description="Compile and validate modular ComfyUI workflows (API + UI JSON).",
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

    args = parser.parse_args(argv)
    if args.command == "list":
        return _cmd_list()
    if args.command == "compile":
        return _cmd_compile(args)
    if args.command == "validate":
        return _cmd_validate(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
