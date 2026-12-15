"""Run lifecycle CLI commands: plan, prepare, launch, run-prepared, resume, run-worker."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import (
    CliExperimentOverrides,
    build_episode_spec,
    compute_output_dir,
    parse_filter_states_arg,
    parse_gpus_arg,
    parse_tasks_override_arg,
    resolve_experiment,
    resolve_interpreter_path,
    verify_packages,
)
from ..orchestrator import (
    launch_in_tmux,
    prepare_experiment,
    resume_in_tmux,
    run_prepared_experiment,
    start_dashboard_for_run,
)
from ..registry import _discover_run_dirs, _external_paths_store, render_experiments_markdown
from ..utils import read_json_optional
from ..worker import run_prepared_worker

RunPreparedFn = Callable[..., dict[str, Any]]


def _same_interpreter_path(a: Path, b: Path) -> bool:
    try:
        return (a.parent.resolve(), a.name) == (b.parent.resolve(), b.name)
    except OSError:
        return str(a) == str(b)


def _add_experiment_override_args(parser: argparse.ArgumentParser) -> None:
    """Attach shared CLI override flags to `plan`, `prepare`, and `launch` parsers."""
    grp = parser.add_argument_group("experiment overrides")
    grp.add_argument("--gpus", default=None, help="Override execution.gpus (comma-separated nonnegative indices, e.g. 0,1,2,3)")
    grp.add_argument(
        "--workers",
        "--concurrency",
        dest="workers",
        type=int,
        default=None,
        help="Override execution.concurrency (number of concurrent workers/slots)",
    )
    grp.add_argument("--base-port", type=int, default=None, help="Override execution.base_port ([1024, 65500])")
    grp.add_argument("--repeats", type=int, default=None, help="Override execution.repeats (>= 1)")
    grp.add_argument("--model", default=None, help="Override experiment.model (configs/models/<name>.yaml)")
    grp.add_argument("--taskset", default=None, help="Override experiment.taskset (configs/tasksets/<name>.yaml)")
    grp.add_argument(
        "--tasks-override",
        default=None,
        help="Restrict expanded units to comma-separated unit_key/task IDs or @path/to/tasks.txt",
    )
    grp.add_argument(
        "--filter-remaining-from",
        default=None,
        help="Filter units to jobs not COMPLETED_VALID in a prior run dir or run name",
    )
    grp.add_argument(
        "--filter-states",
        default=None,
        help="Comma-separated JobState list used with --filter-remaining-from (e.g. INTERRUPTED,BLOCKED)",
    )
    grp.add_argument("--name", default=None, help="Override experiment name")
    grp.add_argument("--tag", action="append", default=[], dest="tags", help="Append experiment tag (repeatable)")


def _overrides_from_args(args: argparse.Namespace) -> CliExperimentOverrides | None:
    """Build and validate CliExperimentOverrides from parsed CLI args (returns None when no overrides given)."""
    raw_gpus = getattr(args, "gpus", None)
    raw_tasks = getattr(args, "tasks_override", None)
    raw_states = getattr(args, "filter_states", None)
    ov = CliExperimentOverrides(
        name=getattr(args, "name", None),
        extra_tags=tuple(str(t) for t in (getattr(args, "tags", None) or ())),
        gpus=parse_gpus_arg(raw_gpus) if raw_gpus is not None else None,
        workers=getattr(args, "workers", None),
        base_port=getattr(args, "base_port", None),
        repeats=getattr(args, "repeats", None),
        model=getattr(args, "model", None),
        taskset=getattr(args, "taskset", None),
        tasks_override=parse_tasks_override_arg(raw_tasks) if raw_tasks is not None else None,
        filter_remaining_from=getattr(args, "filter_remaining_from", None),
        filter_remaining_states=parse_filter_states_arg(raw_states) if raw_states is not None else None,
    )
    if ov.is_empty():
        return None
    ov.validate()
    return ov


def _maybe_reexec_frozen_overlay(run_dir: Path, ws: Path, *, allow_reexec: bool) -> None:
    """Re-exec foreground run-prepared/resume into the batch's frozen Thin Overlay Python when invoked from CLI."""
    already_reexec = os.environ.pop("ROBOT_EXP_FROZEN_REEXEC", None) == "1"
    from ..overlay import OverlayIntegrityError, verify_frozen_overlay

    man = read_json_optional(run_dir / "manifest.json")
    exp = read_json_optional(run_dir / "experiment.json")
    raw_rt = man.get("runtime")
    rt: dict[str, Any] = raw_rt if isinstance(raw_rt, dict) else {}
    overlay_dir = rt.get("overlay_dir") or exp.get("overlay_dir")
    overlay_id = rt.get("overlay_id") or exp.get("overlay_id")
    raw = rt.get("planner_python") or exp.get("planner_python")
    if not overlay_dir and not overlay_id:
        return
    if not overlay_dir or not isinstance(raw, str) or not raw:
        raise OverlayIntegrityError(
            f"Run {run_dir} records frozen overlay_id={overlay_id!r} "
            "but is missing overlay_dir or planner_python; refusing to fall back to LATEST."
        )
    frozen_py = resolve_interpreter_path(ws, raw)
    verify_frozen_overlay(
        overlay_dir,
        expected_overlay_id=overlay_id,
        role_pythons={"planner": frozen_py},
    )
    if not allow_reexec or already_reexec:
        return
    current_py = resolve_interpreter_path(ws, sys.executable)
    if _same_interpreter_path(frozen_py, current_py):
        return
    env = dict(os.environ)
    env["ROBOT_EXP_FROZEN_REEXEC"] = "1"
    os.execve(str(frozen_py), [str(frozen_py), "-m", "exp_runner", *sys.argv[1:]], env)


def _resolve_run_path(ws: Path, identifier: str) -> Path:
    direct = Path(identifier).expanduser()
    if direct.is_dir():
        return direct.resolve()
    if (ws / identifier).is_dir():
        return (ws / identifier).resolve()
    pool = _discover_run_dirs(ws / "work_dirs")
    ext_file = _external_paths_store(ws)
    if ext_file.is_file():
        for raw_p in json.loads(ext_file.read_text()).get("paths", []):
            cp = Path(raw_p)
            if cp.is_dir():
                pool.append(cp.resolve())
    unique_pool = list(dict.fromkeys(p.resolve() for p in pool))
    exact = [p for p in unique_pool if p.name == identifier]
    if len(exact) == 1:
        return exact[0].resolve()
    candidates = [p for p in unique_pool if identifier in p.name or identifier in str(p)]
    if len(candidates) == 1:
        return candidates[0].resolve()
    if len(candidates) > 1:
        names = ", ".join(str(c) for c in candidates)
        raise ValueError(f"Ambiguous run identifier {identifier!r}; matches: {names}")
    raise FileNotFoundError(f"No tracked run directory matching {identifier!r}")


def cmd_plan(
    ws: Path,
    spec: str,
    *,
    output: Path | None = None,
    output_root: Path | None = None,
    overrides: CliExperimentOverrides | None = None,
) -> int:
    resolved = resolve_experiment(spec, offline=True, root=ws, overrides=overrides)
    evidence = None
    pkg_warning = None
    try:
        evidence = verify_packages(ws, resolved.runtime, resolved.benchmark)
    except Exception as exc:
        pkg_warning = str(exc)

    target_dir = compute_output_dir(
        resolved,
        cli_output=output,
        cli_output_root=output_root,
        timestamp="<UTC_TIMESTAMP>",
    )

    from ..harness import preview_harness_plan, resolve_experiment_harness

    resolved_harness = resolve_experiment_harness(
        benchmark_cfg=resolved.benchmark,
        protocol_cfg=resolved.protocol,
        model_cfg=resolved.model,
        harness_overrides=resolved.harness_overrides,
    )
    harness_plan = preview_harness_plan(resolved_harness, workspace_root=ws)
    sample_spec = build_episode_spec(
        root=ws,
        runtime_cfg=resolved.runtime,
        benchmark_cfg=resolved.benchmark,
        protocol_cfg=resolved.protocol,
        model_cfg=resolved.model,
        unit=resolved.units[0],
        gpu=resolved.gpus[0],
        port=resolved.base_port,
        output_runs_dir=target_dir / "runs",
        harness_bundle_path=target_dir / "resolved_harness.json",
        resolved_harness=resolved_harness,
    )
    planner_py = str(resolve_interpreter_path(ws, resolved.runtime["planner_python"]))
    example_cmd = [
        planner_py,
        "-m",
        "pi_rua.run",
        "--episode-spec",
        str(target_dir / "episode_spec.json"),
    ]
    plan: dict[str, Any] = {
        "recipe": (
            str(resolved.spec_path.relative_to(ws))
            if resolved.spec_path.is_relative_to(ws)
            else str(resolved.spec_path)
        ),
        "name": resolved.experiment["name"],
        "output_dir_preview": str(target_dir),
        "benchmark": resolved.benchmark["name"],
        "taskset": resolved.taskset["name"],
        "protocol": resolved.protocol["name"],
        "model": resolved.model["model"],
        "provider_profile": resolved.model["provider_profile"],
        "provider_url": resolved.model["provider_url"],
        "units_count": len(resolved.units),
        "repeats": resolved.repeats,
        "total_planned_episodes": len(resolved.units) * resolved.repeats,
        "scheduler": resolved.scheduler,
        "concurrency": resolved.concurrency,
        "requested_concurrency": resolved.requested_concurrency,
        "gpus": resolved.gpus,
        "port_range": (
            f"{resolved.base_port}..{min(65535, resolved.base_port + int(resolved.runtime.get('port_scan_span', 256)) - 1)}"
            if resolved.scheduler == "dynamic_worklist"
            else f"{resolved.base_port}..{resolved.base_port + resolved.concurrency - 1}"
        ),
        "packages_verified": evidence is not None,
        "overlay_id": evidence.get("overlay_id") if isinstance(evidence, dict) else None,
        "package_warning": pkg_warning,
        "sample_command": example_cmd,
        "sample_episode_spec": sample_spec.model_dump(mode="json"),
    }
    if resolved.inheritance_audit and resolved.inheritance_audit.extends_parent_path:
        plan["extends_parent"] = resolved.inheritance_audit.to_extends_parent_dict()
    if resolved.cli_overrides is not None:
        plan["cli_overrides"] = resolved.cli_overrides.to_manifest_dict()
    if resolved.filter_remaining_audit is not None:
        plan["filter_remaining_audit"] = resolved.filter_remaining_audit
    if resolved.scheduler == "dynamic_worklist":
        plan["worklist"] = {
            "schedule_order": resolved.schedule_order,
            "max_retries_per_job": resolved.max_retries_per_job,
            "retry_backoff_s": list(resolved.retry_backoff_s),
            "max_consecutive_invalid": resolved.max_consecutive_invalid,
            "max_slot_failures": resolved.max_slot_failures,
            "stop_on_invalid": resolved.stop_on_invalid,
        }
    if resolved.trajectory_store.get("enabled"):
        plan["trajectory_store"] = resolved.trajectory_store
    if harness_plan is not None:
        plan["harness"] = harness_plan
    print(json.dumps(plan, indent=2, ensure_ascii=False))
    return 0


def cmd_prepare(ws: Path, args: argparse.Namespace) -> int:
    overrides = _overrides_from_args(args)
    resolved = resolve_experiment(args.recipe, offline=False, root=ws, overrides=overrides)
    run_dir = prepare_experiment(resolved, output_dir=args.output, output_root=args.output_root)
    print(json.dumps({"prepared": str(run_dir)}, indent=2))
    return 0


def cmd_launch(
    ws: Path,
    args: argparse.Namespace,
    *,
    argv: list[str] | None,
    run_prepared_fn: RunPreparedFn | None = None,
) -> int:
    overrides = _overrides_from_args(args)
    resolved = resolve_experiment(args.recipe, offline=False, root=ws, overrides=overrides)
    run_dir = prepare_experiment(resolved, output_dir=args.output, output_root=args.output_root)

    exec_cfg = resolved.experiment.get("execution") or {}
    raw_dash = resolved.experiment.get("dashboard")
    dash_cfg: dict[str, Any] = raw_dash if isinstance(raw_dash, dict) else {}
    want_dash = args.dashboard
    if want_dash is None:
        if "enabled" in dash_cfg:
            want_dash = bool(dash_cfg["enabled"])
        elif "dashboard" in exec_cfg:
            want_dash = bool(exec_cfg["dashboard"])
        else:
            want_dash = bool(resolved.runtime.get("auto_start_dashboard", True))

    dash_info = None
    if want_dash:
        d_host = args.dashboard_host or dash_cfg.get("host")
        d_port = (
            args.dashboard_port
            if args.dashboard_port is not None
            else (dash_cfg.get("port") or exec_cfg.get("dashboard_port"))
        )
        dash_info = start_dashboard_for_run(
            run_dir,
            host=d_host,
            port=int(d_port) if d_port is not None else None,
            use_tmux=True,
            root=ws,
        )

    if args.bg:
        info: dict[str, Any] = dict(launch_in_tmux(run_dir, root=ws))
        if dash_info:
            info["dashboard"] = dash_info
        render_experiments_markdown(root=ws)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    if dash_info:
        print(f"Live Dashboard started at {dash_info['url']} (stop: {dash_info['stop_cmd']})", flush=True)
    if argv is None:
        from ..orchestrator import _resolve_run_planner_python

        frozen_py = resolve_interpreter_path(ws, _resolve_run_planner_python(run_dir, ws))
        current_py = resolve_interpreter_path(ws, sys.executable)
        if not _same_interpreter_path(frozen_py, current_py):
            env = dict(os.environ)
            env["ROBOT_EXP_FROZEN_REEXEC"] = "1"
            return subprocess.call(
                [str(frozen_py), "-m", "exp_runner", "run-prepared", "--run-dir", str(run_dir)],
                cwd=ws,
                env=env,
            )
    eff_run_prepared = run_prepared_fn or run_prepared_experiment
    summary = eff_run_prepared(run_dir, root=ws)
    if dash_info:
        summary["dashboard_url"] = dash_info["url"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_run_prepared(
    ws: Path,
    args: argparse.Namespace,
    *,
    argv: list[str] | None,
    run_prepared_fn: RunPreparedFn | None = None,
) -> int:
    from ..overlay import OverlayError

    rdir = Path(args.run_dir).resolve()
    try:
        _maybe_reexec_frozen_overlay(rdir, ws, allow_reexec=(argv is None))
    except OverlayError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    eff_run_prepared = run_prepared_fn or run_prepared_experiment
    summary = eff_run_prepared(rdir, root=ws)
    dash_meta = read_json_optional(rdir / "dashboard.json")
    if isinstance(summary, dict) and dash_meta.get("url") and "dashboard_url" not in summary:
        summary["dashboard_url"] = dash_meta["url"]
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _validate_resume_topology_args(
    args: argparse.Namespace,
) -> tuple[int | None, tuple[int, ...] | None, int | None, str | None]:
    workers_ov: int | None = getattr(args, "workers", None)
    if workers_ov is not None and workers_ov < 1:
        return None, None, None, f"--workers must be >= 1, got {workers_ov}"

    gpus_ov: tuple[int, ...] | None = None
    raw_gpus = getattr(args, "gpus", None)
    if raw_gpus is not None:
        try:
            gpus_ov = parse_gpus_arg(raw_gpus)
        except ValueError as exc:
            return None, None, None, str(exc)

    base_port_ov: int | None = getattr(args, "base_port", None)
    if base_port_ov is not None and not (1024 <= base_port_ov <= 65500):
        return None, None, None, f"--base-port must be in [1024, 65500], got {base_port_ov}"

    return workers_ov, gpus_ov, base_port_ov, None


def _validate_resume_args(
    args: argparse.Namespace,
    rpath: Path,
    man_doc: dict[str, Any],
) -> tuple[int, tuple[str, ...] | None, str | None]:
    """Validate resume CLI flags upfront before spawning tmux or acquiring lock. Returns (add_attempts, target_jobs, err)."""
    add_attempts = int(args.add_attempts)
    if add_attempts < 0:
        return 0, None, f"--add-attempts must be >= 0, got {add_attempts}"
    target_jobs: tuple[str, ...] | None = None
    if args.jobs is not None:
        parsed_jobs = tuple(j.strip() for j in args.jobs.split(",") if j.strip())
        if not parsed_jobs:
            return 0, None, "--jobs must specify at least one job_id"
        target_jobs = parsed_jobs
    if args.archive_only and (add_attempts > 0 or args.retry_blocked or target_jobs is not None):
        return 0, None, "--archive-only cannot be combined with --add-attempts, --retry-blocked, or --jobs"
    if (add_attempts > 0 or args.retry_blocked) and target_jobs is None:
        return 0, None, "--add-attempts and --retry-blocked require explicit --jobs <job_id,...>"
    if target_jobs is not None and add_attempts == 0 and not args.retry_blocked:
        return 0, None, "--jobs requires --add-attempts N or --retry-blocked"
    if target_jobs is not None:
        known_ids = {j["id"] for j in (man_doc.get("jobs") or []) if isinstance(j, dict) and "id" in j}
        unknown = [jid for jid in target_jobs if jid not in known_ids]
        if unknown:
            return 0, None, f"unknown job_id(s) for {rpath.name}: {', '.join(unknown)}"
    return add_attempts, target_jobs, None


def cmd_resume(ws: Path, args: argparse.Namespace, *, argv: list[str] | None) -> int:
    from ..batch import is_dynamic_worklist_run
    from ..overlay import OverlayError
    from ..run_store import RunStoreError
    from ..slot_runner import run_dynamic_experiment

    try:
        rpath = _resolve_run_path(ws, args.run)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    exp_doc = read_json_optional(rpath / "experiment.json")
    man_doc = read_json_optional(rpath / "manifest.json")
    if not is_dynamic_worklist_run(exp_doc, man_doc):
        print(
            f"Error: {rpath} is not a dynamic_worklist (layout_version=2) run directory; './exp resume' only supports dynamic_worklist runs.",
            file=sys.stderr,
        )
        return 2

    add_attempts, target_jobs, err = _validate_resume_args(args, rpath, man_doc)
    if err is not None:
        print(f"Error: {err}", file=sys.stderr)
        return 2

    workers_ov, gpus_ov, base_port_ov, topo_err = _validate_resume_topology_args(args)
    if topo_err is not None:
        print(f"Error: {topo_err}", file=sys.stderr)
        return 2

    if args.bg:
        extra_args: list[str] = []
        if target_jobs:
            extra_args += ["--jobs", ",".join(target_jobs)]
        if add_attempts > 0:
            extra_args += ["--add-attempts", str(add_attempts)]
        if args.retry_blocked:
            extra_args.append("--retry-blocked")
        if args.reason:
            extra_args += ["--reason", args.reason]
        if args.op_id:
            extra_args += ["--op-id", args.op_id]
        if args.archive_only:
            extra_args.append("--archive-only")
        if gpus_ov is not None:
            extra_args += ["--gpus", ",".join(str(g) for g in gpus_ov)]
        if workers_ov is not None:
            extra_args += ["--workers", str(workers_ov)]
        if base_port_ov is not None:
            extra_args += ["--base-port", str(base_port_ov)]
        try:
            info = resume_in_tmux(rpath, root=ws, extra_args=extra_args)
        except (RuntimeError, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    try:
        _maybe_reexec_frozen_overlay(rpath, ws, allow_reexec=(argv is None))
    except OverlayError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        snap = run_dynamic_experiment(
            rpath,
            root=ws,
            resume_mode=True,
            archive_only=bool(args.archive_only),
            target_jobs=target_jobs,
            add_attempts=add_attempts,
            retry_blocked=bool(args.retry_blocked),
            reason=str(args.reason or ""),
            op_id=args.op_id,
            concurrency_override=workers_ov,
            gpus_override=gpus_ov,
            base_port_override=base_port_ov,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except RunStoreError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(snap, indent=2, ensure_ascii=False))
    ok_exit = snap.get("run_state") == "completed" or (
        args.archive_only and (snap.get("counts") or {}).get("archive_pending", 0) == 0
    )
    return 0 if ok_exit else 1


def cmd_run_worker(ws: Path, args: argparse.Namespace) -> int:
    res = run_prepared_worker(args.worker_dir, root=ws)
    print(json.dumps(res, indent=2))
    return 0


def register_run_commands(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p_plan = sub.add_parser("plan", help="Dry-run validate a YAML experiment recipe without starting simulators")
    p_plan.add_argument("recipe", help="Path to experiment YAML (or relative name under configs/local/ or configs/experiments/)")
    p_plan.add_argument("-o", "--output", type=Path, default=None, help="Override exact run output directory (supports {name}, {benchmark}, {model}, {timestamp})")
    p_plan.add_argument("--output-root", type=Path, default=None, help="Override parent root directory (default: work_dirs)")
    _add_experiment_override_args(p_plan)

    p_prep = sub.add_parser("prepare", help="Freeze manifest and worker directories without starting workers")
    p_prep.add_argument("recipe", help="Path to experiment YAML (or relative name under configs/local/ or configs/experiments/)")
    p_prep.add_argument("-o", "--output", type=Path, default=None, help="Exact run output directory (supports {name}, {benchmark}, {model}, {timestamp})")
    p_prep.add_argument("--output-root", type=Path, default=None, help="Parent output root directory (creates <output_root>/<benchmark>/<name>_<timestamp>)")
    _add_experiment_override_args(p_prep)

    p_launch = sub.add_parser("launch", help="Prepare and start an experiment (auto-starts a live Web dashboard by default)")
    p_launch.add_argument("recipe", help="Path to experiment YAML (or relative name under configs/local/ or configs/experiments/)")
    p_launch.add_argument("-o", "--output", type=Path, default=None, help="Exact run output directory (supports {name}, {benchmark}, {model}, {timestamp})")
    p_launch.add_argument("--output-root", type=Path, default=None, help="Parent output root directory (creates <output_root>/<benchmark>/<name>_<timestamp>)")
    p_launch.add_argument("--bg", action="store_true", help="Host inside an independent background tmux session")
    p_launch.add_argument(
        "--dashboard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Auto-start read-only live Web dashboard alongside the run (default: enabled via runtime.local.yaml; pass --no-dashboard to disable)",
    )
    p_launch.add_argument("--dashboard-host", default=None, help="Bind host for auto-started dashboard (default: 127.0.0.1)")
    p_launch.add_argument("--dashboard-port", type=int, default=None, help="Starting port to probe for auto-started dashboard (default: 8765)")
    _add_experiment_override_args(p_launch)

    p_run_prep = sub.add_parser("run-prepared", help="Execute a prepared multi-worker or dynamic_worklist run directory")
    p_run_prep.add_argument("--run-dir", required=True, type=Path)

    p_resume = sub.add_parser("resume", help="Resume a dynamic_worklist run, add retry budget, unblock pre-start errors, or compensate archives")
    p_resume.add_argument("run", help="Run ID or path to a dynamic_worklist run directory")
    p_resume.add_argument("--bg", action="store_true", help="Host resumed coordinator inside a background tmux session")
    p_resume.add_argument("--jobs", default=None, help="Comma-separated job_id list for --add-attempts or --retry-blocked")
    p_resume.add_argument("--add-attempts", type=int, default=0, help="Add N extra attempt budget to selected --jobs (idempotent)")
    p_resume.add_argument("--retry-blocked", action="store_true", help="Re-evaluate recoverable pre-start/auth/config blocks or cleared breakers for selected --jobs")
    p_resume.add_argument("--reason", default="", help="Human audit reason recorded in run_control.json")
    p_resume.add_argument("--op-id", default=None, help="Optional explicit operation ID for idempotent resume scripting")
    p_resume.add_argument("--archive-only", action="store_true", help="Compensate pending archives and clean scratch without dispatching new executions")
    p_resume.add_argument("--gpus", default=None, help="Topology override: GPU indices for this resumed generation (comma-separated)")
    p_resume.add_argument(
        "--workers",
        "--concurrency",
        dest="workers",
        type=int,
        default=None,
        help="Topology override: active slot count for this resumed generation",
    )
    p_resume.add_argument("--base-port", type=int, default=None, help="Topology override: starting port scan base for this resumed generation")

    p_worker = sub.add_parser("run-worker", help="Internal: execute one prepared worker directory")
    p_worker.add_argument("--worker-dir", required=True, type=Path)
