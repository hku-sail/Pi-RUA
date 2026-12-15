"""Cross-recipe dynamic slot-pool CLI commands: `pool` and `run-pool`."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import parse_gpus_arg, resolve_interpreter_path
from ..overlay import OverlayError
from ..pool_runner import (
    launch_pool_in_tmux,
    prepare_pool,
    resolve_pool_plan,
    resolve_pool_planner_python,
    run_prepared_pool,
)
from ..registry import render_experiments_markdown
from ..slot_pool import VALID_POOL_POLICIES
from .run_cmds import _same_interpreter_path

RunPoolFn = Callable[..., dict[str, Any]]


def _parse_optional_gpus(raw_gpus: str | None) -> tuple[int, ...] | None:
    if raw_gpus is None:
        return None
    return parse_gpus_arg(raw_gpus)


def _maybe_reexec_frozen_pool_overlay(pool_dir: Path, ws: Path, *, allow_reexec: bool) -> None:
    """Re-exec foreground `run-pool` into the pool's frozen Thin Overlay Python when invoked from CLI."""
    already_reexec = os.environ.pop("ROBOT_EXP_FROZEN_REEXEC", None) == "1"
    frozen_py = resolve_interpreter_path(ws, resolve_pool_planner_python(pool_dir, ws))
    if not allow_reexec or already_reexec:
        return
    current_py = resolve_interpreter_path(ws, sys.executable)
    if _same_interpreter_path(frozen_py, current_py):
        return
    env = dict(os.environ)
    env["ROBOT_EXP_FROZEN_REEXEC"] = "1"
    os.execve(str(frozen_py), [str(frozen_py), "-m", "exp_runner", *sys.argv[1:]], env)


def _build_run_pool_extra_args(args: argparse.Namespace) -> list[str]:
    extra: list[str] = []
    if getattr(args, "resume", False):
        extra.append("--resume")
    if getattr(args, "max_slots", None) is not None:
        extra += ["--max-slots", str(args.max_slots)]
    if getattr(args, "policy", None) is not None:
        extra += ["--policy", str(args.policy)]
    if getattr(args, "gpus", None) is not None:
        extra += ["--gpus", str(args.gpus)]
    if getattr(args, "base_port", None) is not None:
        extra += ["--base-port", str(args.base_port)]
    return extra


def cmd_pool(
    ws: Path,
    args: argparse.Namespace,
    *,
    argv: list[str] | None,
    run_pool_fn: RunPoolFn | None = None,
) -> int:
    if args.dry_run and args.bg:
        print("Error: --plan/--dry-run cannot be combined with --bg", file=sys.stderr)
        return 2
    try:
        gpus_ov = _parse_optional_gpus(args.gpus)
        plan = resolve_pool_plan(
            ws,
            args.targets,
            max_slots=args.max_slots,
            policy=args.policy,
            max_per_recipe=args.max_per_recipe,
            gpus_override=gpus_ov,
            base_port_override=args.base_port,
            model_override=args.model,
            repeats_override=args.repeats,
            extra_tags=tuple(str(t) for t in (args.tags or ())),
            pool_name=args.name,
            pool_dir=args.pool_dir,
            output_root=args.output_root,
            offline=bool(args.dry_run),
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(plan.to_plan_dict(), indent=2, ensure_ascii=False))
        return 0

    try:
        pool_dir = prepare_pool(plan)
    except (OverlayError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.bg:
        try:
            info = launch_pool_in_tmux(pool_dir, root=ws)
        except (RuntimeError, OSError, OverlayError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        render_experiments_markdown(root=ws)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if argv is None and run_pool_fn is None:
        try:
            frozen_py = resolve_interpreter_path(ws, resolve_pool_planner_python(pool_dir, ws))
        except OverlayError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        current_py = resolve_interpreter_path(ws, sys.executable)
        if not _same_interpreter_path(frozen_py, current_py):
            env = dict(os.environ)
            env["ROBOT_EXP_FROZEN_REEXEC"] = "1"
            return subprocess.call(
                [str(frozen_py), "-m", "exp_runner", "run-pool", "--pool-dir", str(pool_dir)],
                cwd=ws,
                env=env,
            )

    eff_run_pool = run_pool_fn or run_prepared_pool
    summary = eff_run_pool(pool_dir, root=ws)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary.get("all_completed") else 1


def cmd_run_pool(
    ws: Path,
    args: argparse.Namespace,
    *,
    argv: list[str] | None,
    run_pool_fn: RunPoolFn | None = None,
) -> int:
    pdir = Path(args.pool_dir).expanduser().resolve()
    try:
        gpus_ov = _parse_optional_gpus(args.gpus)
        if args.max_slots is not None and args.max_slots < 1:
            raise ValueError(f"--max-slots must be >= 1, got {args.max_slots}")
        if args.base_port is not None and not (1024 <= args.base_port <= 65500):
            raise ValueError(f"--base-port must be in [1024, 65500], got {args.base_port}")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.bg:
        try:
            info = launch_pool_in_tmux(pdir, root=ws, extra_args=_build_run_pool_extra_args(args))
        except (RuntimeError, OSError, OverlayError, FileNotFoundError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    try:
        _maybe_reexec_frozen_pool_overlay(pdir, ws, allow_reexec=(argv is None and run_pool_fn is None))
    except (OverlayError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    eff_run_pool = run_pool_fn or run_prepared_pool
    try:
        summary = eff_run_pool(
            pdir,
            root=ws,
            resume_all=bool(args.resume),
            max_slots_override=args.max_slots,
            policy_override=args.policy,
            gpus_override=gpus_ov,
            base_port_override=args.base_port,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except OverlayError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary.get("all_completed") else 1


def register_pool_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_pool = sub.add_parser(
        "pool",
        help="Run multiple dynamic_worklist recipes or runs in one shared episode-level dynamic slot pool",
    )
    p_pool.add_argument(
        "targets",
        nargs="+",
        help="Experiment YAML recipes, existing dynamic_worklist run directories, or @path/to/list.txt in priority order",
    )
    p_pool.add_argument(
        "--max-slots",
        "--workers",
        "--concurrency",
        dest="max_slots",
        type=int,
        default=None,
        help="Global concurrent episode slot budget shared across all recipes (default: max per-recipe concurrency)",
    )
    p_pool.add_argument(
        "--policy",
        choices=VALID_POOL_POLICIES,
        default="priority",
        help="Slot allocation policy: 'priority' (fill earlier recipes first, backfill freed episodes immediately) or 'fair' (balance active slots)",
    )
    p_pool.add_argument(
        "--max-per-recipe",
        type=int,
        default=None,
        help="Optional per-recipe concurrency cap overriding each recipe YAML's execution.concurrency",
    )
    p_pool.add_argument(
        "--gpus",
        default=None,
        help="Override execution.gpus across all recipes/runs in the pool (comma-separated nonnegative indices, e.g. 0 or 0,1)",
    )
    p_pool.add_argument(
        "--base-port",
        type=int,
        default=None,
        help="Starting port for the shared PortLeasePool across all runs ([1024, 65500])",
    )
    p_pool.add_argument("--model", default=None, help="Override experiment.model for all recipe targets")
    p_pool.add_argument("--repeats", type=int, default=None, help="Override execution.repeats for all recipe targets")
    p_pool.add_argument("--tag", action="append", default=[], dest="tags", help="Append tag to all recipe targets (repeatable)")
    p_pool.add_argument("--name", default=None, help="Optional name for the pool directory and tmux session")
    p_pool.add_argument("--output-root", type=Path, default=None, help="Override parent output root directory for prepared runs")
    p_pool.add_argument("--pool-dir", type=Path, default=None, help="Explicit directory for pool metadata and background logs")
    p_pool.add_argument(
        "--plan",
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Validate all targets offline and print the pool schedule plan without starting simulators",
    )
    p_pool.add_argument("--bg", action="store_true", help="Prepare all runs and host the shared pool coordinator in a background tmux session")

    p_run_pool = sub.add_parser(
        "run-pool",
        help="Execute or resume a prepared cross-recipe slot pool directory",
    )
    p_run_pool.add_argument("--pool-dir", required=True, type=Path, help="Prepared pool directory containing pool_manifest.json")
    p_run_pool.add_argument("--resume", action="store_true", help="Resume all incomplete member runs in the pool")
    p_run_pool.add_argument("--bg", action="store_true", help="Host pool execution/resume in a background tmux session")
    p_run_pool.add_argument(
        "--max-slots",
        "--workers",
        "--concurrency",
        dest="max_slots",
        type=int,
        default=None,
        help="Override global concurrent episode slot budget for this execution",
    )
    p_run_pool.add_argument(
        "--policy",
        choices=VALID_POOL_POLICIES,
        default=None,
        help="Override slot allocation policy ('priority' or 'fair') for this execution",
    )
    p_run_pool.add_argument("--gpus", default=None, help="Topology override: GPU indices (comma-separated)")
    p_run_pool.add_argument("--base-port", type=int, default=None, help="Override shared port pool starting port ([1024, 65500])")


__all__ = [
    "RunPoolFn",
    "cmd_pool",
    "cmd_run_pool",
    "register_pool_commands",
]
