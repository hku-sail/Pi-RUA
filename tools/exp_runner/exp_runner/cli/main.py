"""Unified CLI (`./exp`) parser assembly and command dispatch (stdlib argparse)."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

from ..config import find_workspace_root
from ..env_cli import dispatch_env_command
from .pool_cmds import (
    RunPoolFn,
    cmd_pool,
    cmd_run_pool,
    register_pool_commands,
)
from .report_cmds import (
    cmd_compare,
    cmd_logs,
    cmd_ls,
    cmd_recipes,
    cmd_report,
    cmd_sync,
    cmd_tag,
    register_report_commands,
)
from .run_cmds import (
    RunPreparedFn,
    _overrides_from_args,
    cmd_launch,
    cmd_plan,
    cmd_prepare,
    cmd_resume,
    cmd_run_prepared,
    cmd_run_worker,
    register_run_commands,
)
from .tool_cmds import (
    cmd_check_models,
    cmd_preflight,
    cmd_trace_viewer,
    cmd_viewer,
    register_tool_commands,
)

CLI_DESCRIPTION = (
    "Unified CLI (`./exp`) for listing, planning, preflighting, launching, resuming, and inspecting experiments. "
    "Note: `./exp rebuild` is handled directly by the root `./exp` shell entrypoint (delegates to scripts/rebuild_wheels.sh)."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="exp", description=CLI_DESCRIPTION)
    sub = parser.add_subparsers(dest="command", required=True)
    register_report_commands(sub)
    register_tool_commands(sub)
    register_run_commands(sub)
    register_pool_commands(sub)
    return parser


def _dispatch_command(
    ws: Path,
    args: argparse.Namespace,
    *,
    argv: list[str] | None,
    run_prepared_fn: RunPreparedFn | None = None,
    run_pool_fn: RunPoolFn | None = None,
) -> int:
    handlers: dict[str, Callable[[], int]] = {
        "recipes": lambda: cmd_recipes(ws),
        "ls": lambda: cmd_ls(ws, show_all=args.all),
        "sync": lambda: cmd_sync(ws),
        "env": lambda: dispatch_env_command(ws, args),
        "plan": lambda: cmd_plan(
            ws,
            args.recipe,
            output=args.output,
            output_root=args.output_root,
            overrides=_overrides_from_args(args),
        ),
        "preflight": lambda: cmd_preflight(ws, args.model, args.output),
        "check-models": lambda: cmd_check_models(
            ws,
            models=args.models,
            mode=args.mode,
            timeout=args.timeout,
            concurrency=args.concurrency,
            quota=args.quota,
            watch=args.watch,
            as_json=args.json,
        ),
        "prepare": lambda: cmd_prepare(ws, args),
        "launch": lambda: cmd_launch(ws, args, argv=argv, run_prepared_fn=run_prepared_fn),
        "run-prepared": lambda: cmd_run_prepared(ws, args, argv=argv, run_prepared_fn=run_prepared_fn),
        "pool": lambda: cmd_pool(ws, args, argv=argv, run_pool_fn=run_pool_fn),
        "run-pool": lambda: cmd_run_pool(ws, args, argv=argv, run_pool_fn=run_pool_fn),
        "resume": lambda: cmd_resume(ws, args, argv=argv),
        "run-worker": lambda: cmd_run_worker(ws, args),
        "report": lambda: cmd_report(ws, args),
        "compare": lambda: cmd_compare(ws, args),
        "tag": lambda: cmd_tag(ws, args),
        "logs": lambda: cmd_logs(ws, args),
        "viewer": lambda: cmd_viewer(ws, args),
        "dashboard": lambda: cmd_viewer(ws, args),
        "trace-viewer": lambda: cmd_trace_viewer(ws, args),
    }
    handler = handlers.get(args.command)
    return handler() if handler is not None else 0


def main(
    argv: list[str] | None = None,
    *,
    run_prepared_fn: RunPreparedFn | None = None,
    run_pool_fn: RunPoolFn | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ws = find_workspace_root()
    return _dispatch_command(ws, args, argv=argv, run_prepared_fn=run_prepared_fn, run_pool_fn=run_pool_fn)
