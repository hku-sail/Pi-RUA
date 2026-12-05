"""Tooling & diagnostic CLI commands: env, preflight, check-models, viewer, trace-viewer."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..config import read_yaml, resolve_model_credentials, resolve_runtime_config_path
from ..env_cli import dispatch_env_command, register_env_subparser
from ..orchestrator import allocate_free_ports
from ..registry import render_experiments_markdown
from .run_cmds import _resolve_run_path


def cmd_check_models(
    ws: Path,
    *,
    models: list[str],
    mode: str,
    timeout: float,
    concurrency: int,
    quota: bool,
    watch: float,
    as_json: bool,
) -> int:
    from ..model_check import run_check_models

    return run_check_models(
        ws,
        models=models,
        mode=mode,
        timeout=timeout,
        concurrency=concurrency,
        quota=quota,
        watch=watch,
        as_json=as_json,
    )


def cmd_preflight(
    ws: Path,
    model_name: str,
    output: Path | None,
    *,
    preflight_fn: Callable[..., dict[str, Any]] | None = None,
) -> int:
    from ..model_check import run_model_preflight

    runtime = read_yaml(resolve_runtime_config_path(ws))
    model_cfg = read_yaml(ws / "configs" / "models" / f"{model_name}.yaml")
    url, key = resolve_model_credentials(model_cfg, offline=False)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = output or (ws / runtime.get("work_dirs", "work_dirs") / "preflights" / f"{model_name}_preflight_{ts}")
    proxy = runtime.get("default_proxy") if model_cfg.get("use_proxy") else None

    pf_opts = model_cfg.get("preflight") or {}
    raw_provider_env = model_cfg.get("provider_env")
    extra_env = {str(k): str(v) for k, v in raw_provider_env.items()} if isinstance(raw_provider_env, dict) else None
    summary = run_model_preflight(
        output=out_dir.resolve(),
        profile=model_cfg["provider_profile"],
        base_url=url,
        model=model_cfg["model"],
        api_key=key,
        proxy=proxy,
        timeout_s=float(model_cfg.get("provider_timeout_s", 300)),
        max_retries=int(model_cfg.get("provider_retries", 4)),
        retry_backoff_s=float(model_cfg.get("provider_retry_backoff_s", 6.0)),
        reasoning_effort=model_cfg.get("reasoning_effort"),
        first_tool_choice=pf_opts.get("first_tool_choice", "auto"),
        second_tool_choice=pf_opts.get("second_tool_choice", "auto"),
        extra_env=extra_env,
        preflight_fn=preflight_fn,
    )

    render_experiments_markdown(root=ws)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary.get("passed") else 1


def _viewer_pythonpath(ws: Path, existing: str = "") -> str:
    parts = [str(p) for p in (ws / "tools" / "viewer", ws / "tools" / "traj_store") if p.is_dir()]
    if existing:
        parts.append(existing)
    return ":".join(parts)


def cmd_viewer(ws: Path, args: argparse.Namespace) -> int:
    paths = [_resolve_run_path(ws, r) for r in args.runs]
    chosen_port = allocate_free_ports(args.port, 1, host=args.host)[0]
    if chosen_port != args.port:
        print(f"[exp] Port {args.port} is occupied; automatically switched Viewer to free port {chosen_port}", flush=True)
    cmd = [sys.executable, "-m", "viewer"]
    for p in paths:
        cmd += ["--run-dir", str(p)]
    if not args.no_watch or not paths:
        cmd += ["--workspace", str(ws)]
    for wr in args.watch_root:
        cmd += ["--watch-root", str(Path(wr).expanduser().resolve())]
    if args.no_trace:
        cmd.append("--no-trace")
    if args.readonly:
        cmd.append("--readonly")
    if args.auth:
        cmd.append("--auth")
    if args.auth_dir is not None:
        cmd += ["--auth-dir", str(args.auth_dir.expanduser().resolve())]
    cmd += ["--host", args.host, "--port", str(chosen_port)]
    env = os.environ.copy()
    pp = _viewer_pythonpath(ws, env.get("PYTHONPATH", ""))
    if pp:
        env["PYTHONPATH"] = pp
    os.execve(sys.executable, cmd, env)


def cmd_trace_viewer(ws: Path, args: argparse.Namespace) -> int:
    chosen_port = allocate_free_ports(args.port, 1, host=args.host)[0]
    if chosen_port != args.port:
        print(f"[exp] Port {args.port} is occupied; automatically switched Trace Viewer to free port {chosen_port}", flush=True)
    cmd = [sys.executable, "-m", "viewer", "--trace-only", "--host", args.host, "--port", str(chosen_port)]
    has_explicit = False
    if args.runs:
        first = args.runs[0]
        yaml_cand = Path(first).expanduser()
        if not yaml_cand.is_file() and (ws / first).is_file():
            yaml_cand = (ws / first).resolve()
        if len(args.runs) == 1 and yaml_cand.is_file() and yaml_cand.suffix.lower() in (".yaml", ".yml"):
            from ..compare import load_comparison_spec

            datasets, _ = load_comparison_spec(yaml_cand, ws=ws)
            for ds in datasets:
                cmd += ["--trace-root", str(ds.run_dir), "--label", ds.label]
                has_explicit = True
        else:
            for item in args.runs:
                lbl = None
                ident = item
                if "=" in item and not Path(item).expanduser().exists() and not (ws / item).exists():
                    lbl, ident = item.split("=", 1)
                rpath = _resolve_run_path(ws, ident)
                cmd += ["--trace-root", str(rpath)]
                has_explicit = True
                if lbl:
                    cmd += ["--label", lbl]
                elif len(args.runs) > 1:
                    from ..compare import load_run_dataset

                    cmd += ["--label", load_run_dataset(rpath).label]
    elif args.trace_root:
        for tr in args.trace_root:
            cmd += ["--trace-root", str(Path(tr).expanduser().resolve())]
            has_explicit = True
    if not has_explicit:
        cmd += ["--workspace", str(ws)]
    env = os.environ.copy()
    pp = _viewer_pythonpath(ws, env.get("PYTHONPATH", ""))
    if pp:
        env["PYTHONPATH"] = pp
    os.execve(sys.executable, cmd, env)


def register_tool_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    register_env_subparser(sub)

    p_pf = sub.add_parser("preflight", help="Run two-image + mock-tool API preflight gate for a model YAML")
    p_pf.add_argument("--model", required=True, help="Model name in configs/models/<name>.yaml")
    p_pf.add_argument("-o", "--output", type=Path, default=None)

    p_cm = sub.add_parser("check-models", help="Parallel health, speed (TTFB/Total), and quota check across configs/models/*.yaml")
    p_cm.add_argument("models", nargs="*", help="Optional model name(s) or substring filters")
    p_cm.add_argument("-m", "--mode", choices=("ping", "full"), default="ping", help="'ping' (fast text probe) or 'full' (2-turn vision+tool gate)")
    p_cm.add_argument("-t", "--timeout", type=float, default=45.0)
    p_cm.add_argument("-c", "--concurrency", type=int, default=10)
    p_cm.add_argument("--quota", action=argparse.BooleanOptionalAction, default=True)
    p_cm.add_argument("-w", "--watch", type=float, default=0.0, help="Refresh interval in seconds (0 = run once)")
    p_cm.add_argument("--json", action="store_true")

    p_dash = sub.add_parser(
        "viewer",
        aliases=["dashboard"],
        help="Start the unified Web viewer (Experiments Hub + Live Dashboard + embedded Trace Viewer)",
    )
    p_dash.add_argument("runs", nargs="*", help="Optional run ID(s) or path(s); omit to watch work_dirs live")
    p_dash.add_argument("--watch-root", action="append", default=[], help="Extra directory to watch for live runs (repeatable)")
    p_dash.add_argument("--no-watch", action="store_true", help="Disable live work_dirs auto-discovery when explicit runs are given")
    p_dash.add_argument("--no-trace", action="store_true", help="Disable embedded Trace Viewer backend")
    p_dash.add_argument("--readonly", action="store_true", help="Disable metadata edits (tags/notes/pins)")
    p_dash.add_argument("--auth", action="store_true", help="Require entry-key + cookie auth (required for non-loopback --host)")
    p_dash.add_argument("--auth-dir", type=Path, default=None, help="Directory storing entry & cookie_token secret files")
    p_dash.add_argument("--host", default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8765)

    p_tv = sub.add_parser("trace-viewer", help="Start standalone Python Trace Viewer (supports work_dirs, ATIF dirs, and Parquet stores)")
    p_tv.add_argument(
        "runs",
        nargs="*",
        help="Optional run ID(s)/path(s) (supports 'Label=run_id' for merging multiple runs), Parquet/ATIF store path, OR a comparison YAML path",
    )
    p_tv.add_argument("--trace-root", action="append", default=[], help="Direct path to a work_dirs run, ATIF dir, or Parquet store (repeatable)")
    p_tv.add_argument("--host", default="127.0.0.1")
    p_tv.add_argument("--port", type=int, default=4173)


__all__ = [
    "cmd_check_models",
    "cmd_preflight",
    "cmd_trace_viewer",
    "cmd_viewer",
    "dispatch_env_command",
    "register_tool_commands",
]
