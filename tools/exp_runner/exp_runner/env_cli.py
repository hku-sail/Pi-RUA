"""Thin CLI shell (<80 lines) delegating `./exp env` commands to `services/deployment` and `overlay`."""
from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from . import overlay as _ov
from .config import read_yaml, resolve_runtime_config_path
from .overlay import resolve_latest_overlay


def register_env_subparser(sub: argparse._SubParsersAction) -> None:
    esub = sub.add_parser("env", help="Manage isolated benchmark runtimes and Thin Overlays").add_subparsers(dest="env_cmd", required=True)
    esub.add_parser("list", help="List discovered environment recipes and install status").add_argument("--json", action="store_true")
    p_in = esub.add_parser("install", help="Install an isolated benchmark base runtime")
    for flg, kw in (("env_name", {}), ("--backend", {"choices": ("local_venv", "docker")}), ("--python", {}), ("--asset-cache", {"type": Path}), ("--force", {"action": "store_true"})):
        p_in.add_argument(flg, **kw)
    p_doc = esub.add_parser("doctor", help="Run 6-step pure-local environment health check")
    for flg, kw in (("env_name", {}), ("--gpu", {"type": int, "default": 0}), ("--backend", {"choices": ("local_venv", "docker")}),
                    ("--image-size", {"type": int}), ("--keep-artifacts", {"action": "store_true"}),
                    ("--report-path", {"type": Path}), ("--runtime-python", {"type": Path}), ("--task", {})):
        p_doc.add_argument(flg, **kw)
    p_cl = esub.add_parser("clean", help="Safely prune unreferenced overlays and stale runtimes")
    for flg, kw in (("--overlays", {"action": "store_true"}), ("--keep", {"type": int, "default": 5}),
                    ("--unused-runtimes", {"action": "store_true"}), ("--dry-run", {"action": "store_true"})):
        p_cl.add_argument(flg, **kw)

def _ws_path(ws: Path, raw: str | Path | None) -> Path | None:
    if not raw:
        return None
    p = Path(str(raw)).expanduser()
    return (p if p.is_absolute() else ws / p).resolve()

def dispatch_env_command(ws: Path, args: argparse.Namespace) -> int:
    from pi_rua.envs.deployment import clean_unused_runtimes, install_env, list_env_statuses, run_doctor
    rt = read_yaml(resolve_runtime_config_path(ws))
    cdir = _ws_path(ws, rt.get("cache_dir") or ".runtime-cache/envs")
    backend = getattr(args, "backend", None) or rt.get("env_backend") or "local_venv"
    if args.env_cmd == "list":
        rows = list_env_statuses(cdir)
        if args.json:
            print(json.dumps({"cache_dir": str(cdir), "envs": rows, "overlays": _ov.list_overlays(ws, runtime_cfg=rt)}, indent=2))
        else:
            print(f"{'ALIAS':16s} {'INTEGRATION':14s} {'DIGEST':16s} {'INSTALLED':10s} RUNTIME ROOT")
            for r in rows:
                print(f"{r['alias']:16s} {r['integration']:14s} {r['recipe_digest_short']:16s} {str(r['installed']):10s} {r['runtime_root']}")
        return 0
    if args.env_cmd == "install":
        ac = args.asset_cache.expanduser().resolve() if args.asset_cache else _ws_path(ws, rt.get("local_asset_cache"))
        res = install_env(args.env_name, cache_dir=cdir, backend=backend, python=args.python,
                          local_asset_cache=ac, asset_mirrors=rt.get("asset_mirrors") or {}, force=args.force,
                          dockerfile_dir=ws / "docker")
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.env_cmd == "doctor":
        use_ov, ov_root = bool(rt.get("use_overlays", True)), _ov.resolve_overlay_root(ws, rt)
        with (_ov.hold_overlay_read_lock(ov_root) if use_ov and ov_root.is_dir() else nullcontext()):
            latest = resolve_latest_overlay(ov_root) if use_ov else None
            binder = (lambda py, lbl: _ov.ensure_role_overlay(latest, role="native", base_python=py, label=lbl,
                      allow_base_residuals=bool(rt.get("overlay_allow_legacy_base", False)))) if latest else None
            rep = run_doctor(args.env_name, cache_dir=cdir, gpu=args.gpu, backend=backend, image_size=args.image_size,
                             keep_artifacts=args.keep_artifacts, report_path=args.report_path,
                             runtime_python=args.runtime_python, overlay_binder=binder, overlay_dir=latest, task=args.task)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep.get("passed") else 1
    out: dict[str, Any] = {}
    if args.overlays or not args.unused_runtimes:
        out["overlays"] = _ov.clean_overlays(ws, runtime_cfg=rt, keep=args.keep, dry_run=args.dry_run)
    if args.unused_runtimes:
        ov_root = _ov.resolve_overlay_root(ws, rt)
        with (_ov.hold_overlay_read_lock(ov_root) if ov_root.is_dir() else nullcontext()):
            out["runtimes"] = clean_unused_runtimes(cdir, protected_roots=_ov.collect_referenced_base_prefixes(ws, overlay_root=ov_root), dry_run=args.dry_run)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0
