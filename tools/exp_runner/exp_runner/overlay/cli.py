"""CLI parser and entrypoint for Thin Overlay Venv management (stdlib-only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .builder import ensure_role_overlay, publish_overlay_snapshot
from .gc import _read_runtime_local_cfg_minimal, clean_overlays
from .verify import verify_overlay_against_source


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="overlay", description="Manage Thin Overlay Venvs")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pub = sub.add_parser("publish", help="Publish a new immutable overlay snapshot from built wheels")
    p_pub.add_argument("--root", type=Path, required=True)
    p_pub.add_argument("--overlay-root", type=Path, default=None)
    p_pub.add_argument("--planner-base-python", type=Path, default=None)
    p_pub.add_argument("--allow-legacy-base", action="store_true")
    p_pub.add_argument("--wheel", action="append", type=Path, required=True)

    p_bind = sub.add_parser("bind", help="Lazily bind a role Thin Overlay Venv inside an overlay snapshot")
    p_bind.add_argument("--overlay-dir", type=Path, required=True)
    p_bind.add_argument("--role", choices=("planner", "native"), required=True)
    p_bind.add_argument("--base-python", type=Path, required=True)
    p_bind.add_argument("--label", default=None)
    p_bind.add_argument("--allow-legacy-base", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify an overlay snapshot against workspace source")
    p_ver.add_argument("--root", type=Path, required=True)
    p_ver.add_argument("--overlay-dir", type=Path, required=True)

    p_clean = sub.add_parser("clean", help="Clean old unreferenced overlays safely")
    p_clean.add_argument("--root", type=Path, required=True)
    p_clean.add_argument("--overlay-root", type=Path, default=None)
    p_clean.add_argument("--work-dirs", type=Path, default=None)
    p_clean.add_argument("--lock-dir", type=Path, default=None)
    p_clean.add_argument("--keep", type=int, default=5)
    p_clean.add_argument("--dry-run", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "publish":
        rt_cfg = _read_runtime_local_cfg_minimal(args.root)
        res = publish_overlay_snapshot(
            args.root,
            wheels=args.wheel,
            overlay_root=args.overlay_root,
            runtime_cfg=rt_cfg,
            planner_base_python=args.planner_base_python,
            allow_base_residuals=args.allow_legacy_base,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "bind":
        py = ensure_role_overlay(
            args.overlay_dir,
            role=args.role,
            base_python=args.base_python,
            label=args.label,
            allow_base_residuals=args.allow_legacy_base,
        )
        print(json.dumps({"python": str(py)}, indent=2))
        return 0
    if args.cmd == "verify":
        ev = verify_overlay_against_source(args.root, args.overlay_dir)
        print(json.dumps(ev, indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "clean":
        rt_cfg = _read_runtime_local_cfg_minimal(args.root)
        report = clean_overlays(
            args.root,
            overlay_root=args.overlay_root,
            runtime_cfg=rt_cfg,
            keep=args.keep,
            dry_run=args.dry_run,
            work_dirs=args.work_dirs,
            lock_dir=args.lock_dir,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    return 1
