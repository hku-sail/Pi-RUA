"""Unified CLI (`./exp`) package."""

from __future__ import annotations

from ..orchestrator import run_prepared_experiment
from .main import build_parser, main
from .pool_cmds import RunPoolFn, cmd_pool, cmd_run_pool
from .report_cmds import (
    cmd_compare,
    cmd_logs,
    cmd_ls,
    cmd_recipes,
    cmd_report,
    cmd_sync,
    cmd_tag,
)
from .run_cmds import (
    RunPreparedFn,
    _maybe_reexec_frozen_overlay,
    _resolve_run_path,
    _same_interpreter_path,
    cmd_launch,
    cmd_plan,
    cmd_prepare,
    cmd_resume,
    cmd_run_prepared,
    cmd_run_worker,
)
from .tool_cmds import (
    cmd_check_models,
    cmd_preflight,
    cmd_trace_viewer,
    cmd_viewer,
)

__all__ = [
    "RunPoolFn",
    "RunPreparedFn",
    "_maybe_reexec_frozen_overlay",
    "_resolve_run_path",
    "_same_interpreter_path",
    "build_parser",
    "cmd_check_models",
    "cmd_compare",
    "cmd_launch",
    "cmd_logs",
    "cmd_ls",
    "cmd_plan",
    "cmd_pool",
    "cmd_preflight",
    "cmd_prepare",
    "cmd_recipes",
    "cmd_report",
    "cmd_resume",
    "cmd_run_pool",
    "cmd_run_prepared",
    "cmd_run_worker",
    "cmd_sync",
    "cmd_tag",
    "cmd_trace_viewer",
    "cmd_viewer",
    "main",
    "run_prepared_experiment",
]
