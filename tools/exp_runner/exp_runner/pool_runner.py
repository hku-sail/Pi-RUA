"""Cross-recipe dynamic slot-pool orchestrator for fine-grained episode-level backfill.

Coordinates multiple independent `dynamic_worklist` experiment runs in a single event loop
sharing one `SharedSlotPool` (episode-level permit allocation) and one `PortLeasePool`,
while preserving standard independent `work_dirs/<benchmark>/<run>/` layouts per recipe.
"""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import shutil
import signal
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from .batch import is_dynamic_worklist_run
from .config import (
    CliExperimentOverrides,
    ResolvedExperiment,
    compute_output_dir,
    find_workspace_root,
    read_json_strict,
    read_yaml,
    resolve_experiment,
    resolve_interpreter_path,
    resolve_runtime_config_path,
    verify_packages,
    write_json_atomic,
)
from .log_utils import log_line
from .orchestrator import (
    _resolve_latest_or_runtime_planner,
    _resolve_run_planner_python,
    prepare_experiment,
    sanitize_tmux_session_name,
)
from .overlay import OverlayIntegrityError, verify_frozen_overlay
from .port_pool import PortLeasePool
from .registry import render_experiments_markdown
from .run_store import resolve_lock_dir
from .slot_pool import VALID_POOL_POLICIES, PoolPolicy, SharedSlotPool
from .slot_runner import DynamicBatchRunner, RunnerLogFn, _runner_log, build_dynamic_experiment_runner
from .utils import read_json_optional

logger = logging.getLogger(__name__)

POOL_MANIFEST_SCHEMA_VERSION = 1
POOL_MANIFEST_FILENAME = "pool_manifest.json"
POOL_STATE_FILENAME = "pool_state.json"

RunnerFactoryFn = Callable[..., tuple[DynamicBatchRunner, Callable[[], None]]]


def _pool_log(msg: str) -> None:
    log_line("slot_pool", msg)


@dataclass(frozen=True)
class ResolvedPoolTarget:
    """One recipe or existing `dynamic_worklist` run directory queued inside a shared pool."""

    index: int
    priority: int
    kind: Literal["recipe", "run_dir"]
    source: str
    label: str
    benchmark: str
    concurrency_cap: int
    planned_jobs: int
    resume_mode: bool
    resolved: ResolvedExperiment | None = None
    run_dir: Path | None = None
    gpus_override: tuple[int, ...] | None = None
    package_verified: bool | None = None
    package_warning: str | None = None


@dataclass(frozen=True)
class ResolvedPoolPlan:
    """Validated multi-recipe pool plan prior to preparing run directories on disk."""

    root: Path
    pool_name: str
    pool_dir: Path
    output_root: Path | None
    runtime: dict[str, Any]
    targets: tuple[ResolvedPoolTarget, ...]
    max_slots: int
    policy: PoolPolicy
    base_port: int
    port_scan_span: int

    def to_plan_dict(self) -> dict[str, Any]:
        return {
            "pool_name": self.pool_name,
            "pool_dir_preview": str(self.pool_dir),
            "max_slots": self.max_slots,
            "policy": self.policy,
            "base_port": self.base_port,
            "port_range": f"{self.base_port}..{min(65535, self.base_port + self.port_scan_span - 1)}",
            "total_targets": len(self.targets),
            "total_planned_episodes": sum(t.planned_jobs for t in self.targets),
            "targets": [
                {
                    "index": t.index,
                    "priority": t.priority,
                    "kind": t.kind,
                    "source": t.source,
                    "label": t.label,
                    "benchmark": t.benchmark,
                    "concurrency_cap": min(t.concurrency_cap, self.max_slots),
                    "requested_concurrency": t.concurrency_cap,
                    "planned_episodes": t.planned_jobs,
                    "resume_mode": t.resume_mode,
                    "run_dir": str(t.run_dir) if t.run_dir is not None else None,
                    "packages_verified": t.package_verified,
                    "package_warning": t.package_warning,
                }
                for t in self.targets
            ],
        }


def expand_pool_target_specs(raw_targets: Sequence[str], *, root: Path) -> list[str]:
    """Expand CLI target list, reading newline-separated entries from `@path/to/list.txt` files."""
    expanded: list[str] = []
    for item in raw_targets:
        token = str(item).strip()
        if not token:
            continue
        if token.startswith("@"):
            list_path = Path(token[1:]).expanduser()
            if not list_path.is_absolute():
                list_path = (root / list_path).resolve()
            if not list_path.is_file():
                raise FileNotFoundError(f"Pool target list file not found: {list_path}")
            for raw_line in list_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                expanded.append(line)
        else:
            expanded.append(token)
    if not expanded:
        raise ValueError("At least one recipe or dynamic_worklist run directory is required for './exp pool'")
    return expanded


def _detect_existing_run_dir(ws: Path, spec: str) -> Path | None:
    """Return resolved directory if `spec` points directly to an existing run directory."""
    cand = Path(spec).expanduser()
    if not cand.is_dir():
        cand = ws / spec
    if not cand.is_dir():
        return None
    resolved = cand.resolve()
    exp_doc = read_json_optional(resolved / "experiment.json")
    man_doc = read_json_optional(resolved / "manifest.json")
    if is_dynamic_worklist_run(exp_doc, man_doc):
        return resolved
    if exp_doc or man_doc:
        raise ValueError(
            f"Run directory {resolved} is not a dynamic_worklist (layout_version=2) run; "
            "'./exp pool' only supports dynamic_worklist runs."
        )
    raise ValueError(f"Directory {resolved} does not contain a dynamic_worklist experiment manifest")


def _build_recipe_overrides(
    *,
    gpus: tuple[int, ...] | None,
    max_per_recipe: int | None,
    model: str | None,
    repeats: int | None,
    extra_tags: tuple[str, ...],
) -> CliExperimentOverrides | None:
    ov = CliExperimentOverrides(
        gpus=gpus,
        workers=max_per_recipe,
        model=model,
        repeats=repeats,
        extra_tags=extra_tags,
    )
    if ov.is_empty():
        return None
    ov.validate()
    return ov


def _resolve_single_pool_target(
    *,
    ws: Path,
    index: int,
    spec: str,
    offline: bool,
    recipe_overrides: CliExperimentOverrides | None,
    gpus_override: tuple[int, ...] | None,
    max_per_recipe: int | None,
    model_override: str | None,
    repeats_override: int | None,
    extra_tags: tuple[str, ...],
) -> ResolvedPoolTarget:
    existing_dir = _detect_existing_run_dir(ws, spec)
    if existing_dir is not None:
        if model_override is not None or repeats_override is not None or extra_tags:
            raise ValueError(
                f"Cannot apply --model/--repeats/--tag overrides to existing run directory {existing_dir}"
            )
        man_doc = read_json_strict(existing_dir / "manifest.json")
        exp_doc = read_json_optional(existing_dir / "experiment.json")
        wc = man_doc.get("worklist_config") or {}
        planned = len(man_doc.get("jobs") or [])
        base_conc = int(exp_doc.get("concurrency") or wc.get("concurrency") or 1)
        conc = min(base_conc, max_per_recipe) if max_per_recipe is not None else base_conc
        conc = max(1, min(conc, max(1, planned)))
        bench = str((man_doc.get("benchmark") or {}).get("name") or exp_doc.get("benchmark") or "unknown")
        label = str(exp_doc.get("name") or existing_dir.name)
        return ResolvedPoolTarget(
            index=index,
            priority=index,
            kind="run_dir",
            source=spec,
            label=label,
            benchmark=bench,
            concurrency_cap=conc,
            planned_jobs=planned,
            resume_mode=True,
            run_dir=existing_dir,
            gpus_override=gpus_override,
        )

    resolved = resolve_experiment(spec, offline=offline, root=ws, overrides=recipe_overrides)
    if resolved.scheduler != "dynamic_worklist":
        raise ValueError(
            f"Recipe {spec!r} uses scheduler={resolved.scheduler!r}; "
            "'./exp pool' requires execution.scheduler: dynamic_worklist."
        )
    pkg_ok: bool | None = None
    pkg_warn: str | None = None
    if offline:
        try:
            verify_packages(ws, resolved.runtime, resolved.benchmark)
            pkg_ok = True
        except Exception as exc:
            pkg_ok = False
            pkg_warn = str(exc)
    planned = len(resolved.units) * resolved.repeats
    conc = max(1, min(resolved.concurrency, max(1, planned)))
    return ResolvedPoolTarget(
        index=index,
        priority=index,
        kind="recipe",
        source=spec,
        label=str(resolved.experiment["name"]),
        benchmark=str(resolved.benchmark["name"]),
        concurrency_cap=conc,
        planned_jobs=planned,
        resume_mode=False,
        resolved=resolved,
        gpus_override=gpus_override,
        package_verified=pkg_ok,
        package_warning=pkg_warn,
    )


def _dedupe_target_labels(targets: list[ResolvedPoolTarget]) -> tuple[ResolvedPoolTarget, ...]:
    counts: dict[str, int] = {}
    for target in targets:
        counts[target.label] = counts.get(target.label, 0) + 1
    seen: dict[str, int] = {}
    out: list[ResolvedPoolTarget] = []
    for target in targets:
        if counts[target.label] <= 1:
            out.append(target)
            continue
        seq = seen.get(target.label, 0) + 1
        seen[target.label] = seq
        out.append(
            ResolvedPoolTarget(
                index=target.index,
                priority=target.priority,
                kind=target.kind,
                source=target.source,
                label=f"{target.label}#{seq}",
                benchmark=target.benchmark,
                concurrency_cap=target.concurrency_cap,
                planned_jobs=target.planned_jobs,
                resume_mode=target.resume_mode,
                resolved=target.resolved,
                run_dir=target.run_dir,
                gpus_override=target.gpus_override,
                package_verified=target.package_verified,
                package_warning=target.package_warning,
            )
        )
    return tuple(out)


def _compute_port_span(runtime_cfg: dict[str, Any], *, base_port: int, max_slots: int) -> int:
    default_span = int(runtime_cfg.get("port_scan_span", 256))
    desired = max(default_span, max_slots * 4, 256)
    return max(1, min(desired, 65535 - base_port + 1))


def resolve_pool_plan(
    ws: Path,
    raw_targets: Sequence[str],
    *,
    max_slots: int | None = None,
    policy: PoolPolicy = "priority",
    max_per_recipe: int | None = None,
    gpus_override: tuple[int, ...] | None = None,
    base_port_override: int | None = None,
    model_override: str | None = None,
    repeats_override: int | None = None,
    extra_tags: tuple[str, ...] = (),
    pool_name: str | None = None,
    pool_dir: Path | None = None,
    output_root: Path | None = None,
    offline: bool = False,
) -> ResolvedPoolPlan:
    """Resolve and validate all pool targets before touching disk."""
    if policy not in VALID_POOL_POLICIES:
        raise ValueError(f"--policy must be one of {VALID_POOL_POLICIES}, got {policy!r}")
    if max_slots is not None and max_slots < 1:
        raise ValueError(f"--max-slots must be >= 1, got {max_slots}")
    if max_per_recipe is not None and max_per_recipe < 1:
        raise ValueError(f"--max-per-recipe must be >= 1, got {max_per_recipe}")
    if base_port_override is not None and not (1024 <= base_port_override <= 65500):
        raise ValueError(f"--base-port must be in [1024, 65500], got {base_port_override}")

    specs = expand_pool_target_specs(raw_targets, root=ws)
    runtime_cfg = read_yaml(resolve_runtime_config_path(ws))
    recipe_overrides = _build_recipe_overrides(
        gpus=gpus_override,
        max_per_recipe=max_per_recipe,
        model=model_override,
        repeats=repeats_override,
        extra_tags=extra_tags,
    )

    resolved_targets: list[ResolvedPoolTarget] = []
    for idx, spec in enumerate(specs):
        resolved_targets.append(
            _resolve_single_pool_target(
                ws=ws,
                index=idx,
                spec=spec,
                offline=offline,
                recipe_overrides=recipe_overrides,
                gpus_override=gpus_override,
                max_per_recipe=max_per_recipe,
                model_override=model_override,
                repeats_override=repeats_override,
                extra_tags=extra_tags,
            )
        )

    deduped = _dedupe_target_labels(resolved_targets)
    eff_max_slots = max_slots if max_slots is not None else max(t.concurrency_cap for t in deduped)
    base_port = int(base_port_override if base_port_override is not None else runtime_cfg.get("default_base_port", 19500))
    scan_span = _compute_port_span(runtime_cfg, base_port=base_port, max_slots=eff_max_slots)

    default_name = "_".join(t.benchmark for t in deduped[:3])
    if len(deduped) > 3:
        default_name += f"_plus{len(deduped) - 3}"
    eff_name = sanitize_tmux_session_name(pool_name or f"pool_{default_name}", max_len=64)

    if pool_dir is not None:
        eff_pool_dir = pool_dir.expanduser().resolve()
    else:
        work_root = (
            output_root.expanduser().resolve()
            if output_root is not None
            else (ws / str(runtime_cfg.get("work_dirs", "work_dirs"))).resolve()
        )
        ts = "<UTC_TIMESTAMP>" if offline else datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        eff_pool_dir = work_root / "_pools" / f"{eff_name}_{ts}"

    return ResolvedPoolPlan(
        root=ws,
        pool_name=eff_name,
        pool_dir=eff_pool_dir,
        output_root=output_root.expanduser().resolve() if output_root is not None else None,
        runtime=runtime_cfg,
        targets=deduped,
        max_slots=eff_max_slots,
        policy=policy,
        base_port=base_port,
        port_scan_span=scan_span,
    )


def _extract_run_overlay_info(run_dir: Path, ws: Path) -> tuple[str | None, str | None, str | None]:
    man = read_json_optional(run_dir / "manifest.json")
    exp = read_json_optional(run_dir / "experiment.json")
    raw_rt = man.get("runtime")
    rt: dict[str, Any] = raw_rt if isinstance(raw_rt, dict) else {}
    ov_id = rt.get("overlay_id") or exp.get("overlay_id")
    ov_dir = rt.get("overlay_dir") or exp.get("overlay_dir")
    planner_py = rt.get("planner_python") or exp.get("planner_python")
    if ov_id or ov_dir:
        resolved_py = _resolve_run_planner_python(run_dir, ws)
        return str(ov_id) if ov_id else None, str(ov_dir) if ov_dir else None, resolved_py
    if isinstance(planner_py, str) and planner_py:
        return None, None, str(resolve_interpreter_path(ws, planner_py))
    return None, None, None


def _check_pool_overlay_consistency(
    run_dirs: Sequence[Path],
    ws: Path,
    runtime_cfg: dict[str, Any],
) -> tuple[str | None, str | None, str]:
    """Verify all overlay-bound runs in one pool share the exact same frozen Thin Overlay."""
    overlay_ids: set[str] = set()
    overlay_dirs: set[str] = set()
    planners: set[str] = set()
    for rdir in run_dirs:
        ov_id, ov_dir, planner_py = _extract_run_overlay_info(rdir, ws)
        if ov_id:
            overlay_ids.add(ov_id)
        if ov_dir:
            overlay_dirs.add(ov_dir)
        if planner_py:
            planners.add(planner_py)

    if len(overlay_ids) > 1 or len(overlay_dirs) > 1:
        raise OverlayIntegrityError(
            f"Pool member runs are pinned to conflicting Thin Overlays: {sorted(overlay_ids or overlay_dirs)}. "
            "All runs sharing a single './exp pool' coordinator must use the same frozen overlay."
        )
    ov_id_out = next(iter(overlay_ids), None)
    ov_dir_out = next(iter(overlay_dirs), None)
    planner_out = next(iter(planners), None) or _resolve_latest_or_runtime_planner(ws, runtime_cfg)
    return ov_id_out, ov_dir_out, planner_out


def prepare_pool(plan: ResolvedPoolPlan) -> Path:
    """Prepare all recipe targets and persist `pool_manifest.json` + initial `pool_state.json`."""
    ws = plan.root
    used_dirs: set[Path] = set()
    prepared_members: list[dict[str, Any]] = []
    member_run_dirs: list[Path] = []

    for target in plan.targets:
        if target.kind == "run_dir":
            assert target.run_dir is not None
            run_dir = target.run_dir
        else:
            assert target.resolved is not None
            preview = compute_output_dir(target.resolved, cli_output_root=plan.output_root)
            explicit_out: Path | None = None
            if preview in used_dirs or preview.exists():
                explicit_out = preview.parent / f"{preview.name}_{target.index:02d}"
            run_dir = prepare_experiment(
                target.resolved,
                output_dir=explicit_out,
                output_root=plan.output_root,
            )
            used_dirs.add(run_dir)
        member_run_dirs.append(run_dir)
        prepared_members.append(
            {
                "index": target.index,
                "priority": target.priority,
                "label": target.label,
                "owner_key": f"{target.index:02d}:{target.label}",
                "kind": target.kind,
                "source": target.source,
                "benchmark": target.benchmark,
                "run_dir": str(run_dir),
                "requested_concurrency": target.concurrency_cap,
                "concurrency_cap": min(target.concurrency_cap, plan.max_slots),
                "planned_jobs": target.planned_jobs,
                "resume_mode": target.resume_mode,
                "gpus_override": list(target.gpus_override) if target.gpus_override is not None else None,
            }
        )

    ov_id, ov_dir, planner_py = _check_pool_overlay_consistency(member_run_dirs, ws, plan.runtime)

    pool_dir = plan.pool_dir
    if pool_dir.exists():
        pool_dir = pool_dir.parent / f"{pool_dir.name}_{os.getpid()}"
    pool_dir.mkdir(parents=True, exist_ok=False)

    manifest_doc: dict[str, Any] = {
        "schema_version": POOL_MANIFEST_SCHEMA_VERSION,
        "pool_name": plan.pool_name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "workspace_root": str(ws),
        "max_slots": plan.max_slots,
        "policy": plan.policy,
        "base_port": plan.base_port,
        "port_scan_span": plan.port_scan_span,
        "overlay_id": ov_id,
        "overlay_dir": ov_dir,
        "planner_python": planner_py,
        "members": prepared_members,
    }
    write_json_atomic(pool_dir / POOL_MANIFEST_FILENAME, manifest_doc)
    write_json_atomic(
        pool_dir / POOL_STATE_FILENAME,
        {
            "state": "prepared",
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "max_slots": plan.max_slots,
            "policy": plan.policy,
            "members": [
                {
                    "label": m["label"],
                    "run_dir": m["run_dir"],
                    "benchmark": m["benchmark"],
                    "state": "prepared",
                    "planned": m["planned_jobs"],
                    "valid": 0,
                    "success": 0,
                    "running": 0,
                }
                for m in prepared_members
            ],
        },
    )
    _pool_log(
        f"Prepared pool '{plan.pool_name}' with {len(prepared_members)} run(s), "
        f"max_slots={plan.max_slots}, policy={plan.policy} -> {pool_dir}"
    )
    return pool_dir


def resolve_pool_planner_python(pool_dir: Path, ws: Path) -> str:
    """Resolve and verify the frozen planner Python recorded in `pool_manifest.json`."""
    manifest = read_json_strict(pool_dir / POOL_MANIFEST_FILENAME)
    ov_id = manifest.get("overlay_id")
    ov_dir = manifest.get("overlay_dir")
    planner_raw = manifest.get("planner_python")
    if ov_id or ov_dir:
        if not ov_dir or not isinstance(planner_raw, str) or not planner_raw:
            raise OverlayIntegrityError(
                f"Pool {pool_dir} records overlay_id={ov_id!r} but is missing overlay_dir or planner_python."
            )
        frozen_py = resolve_interpreter_path(ws, planner_raw)
        verify_frozen_overlay(
            ov_dir,
            expected_overlay_id=ov_id,
            role_pythons={"planner": frozen_py},
        )
        return str(frozen_py)
    if isinstance(planner_raw, str) and planner_raw:
        py = resolve_interpreter_path(ws, planner_raw)
        if py.exists():
            return str(py)
    runtime_cfg = read_yaml(resolve_runtime_config_path(ws))
    return _resolve_latest_or_runtime_planner(ws, runtime_cfg)


def _prefixed_log_fn(label: str) -> RunnerLogFn:
    def _log(tag: str, msg: str, *, log_path: Path | None = None) -> None:
        _runner_log(f"{label}:{tag}", msg, log_path=log_path)

    return _log


def _member_progress_row(
    member: dict[str, Any],
    runner: DynamicBatchRunner,
    final_snap: dict[str, Any] | None,
    error_msg: str | None,
    active_permits: int,
) -> dict[str, Any]:
    snap = final_snap if final_snap is not None else runner.live_snapshot()
    counts = (snap or {}).get("counts") or {}
    state = "failed" if error_msg else str((snap or {}).get("run_state") or "starting")
    return {
        "index": member["index"],
        "priority": member["priority"],
        "label": member["label"],
        "benchmark": member["benchmark"],
        "run_dir": member["run_dir"],
        "state": state,
        "planned": int(counts.get("planned_jobs", member.get("planned_jobs", 0))),
        "valid": int(counts.get("valid_jobs", 0)),
        "success": int(counts.get("success_jobs", 0)),
        "task_failures": int(counts.get("task_failure_jobs", 0)),
        "invalid": int(counts.get("terminal_invalid_jobs", 0)),
        "running": int(counts.get("running_jobs", 0)),
        "pending": int(counts.get("pending_jobs", 0)),
        "active_permits": active_permits,
        "completed_with_invalid": bool((snap or {}).get("completed_with_invalid", False)),
        "error": error_msg,
    }


def _format_pool_heartbeat(
    slot_pool: SharedSlotPool,
    rows: Sequence[dict[str, Any]],
    elapsed_s: float,
) -> str:
    bits = [
        f"{r['label']}(state={r['state']} valid={r['valid']}/{r['planned']} "
        f"succ={r['success']} run={r['running']} permits={r['active_permits']})"
        for r in rows
    ]
    return (
        f"active={slot_pool.active_count}/{slot_pool.max_slots} (waiting={slot_pool.waiting_count}) | "
        + " | ".join(bits)
        + f" | elapsed={elapsed_s:.0f}s"
    )


async def _wait_for_initial_dispatch(
    runner: DynamicBatchRunner,
    task: asyncio.Task[dict[str, Any]],
) -> None:
    """Await `runner.initial_dispatch_ready` without hanging if `task` terminates early."""
    init_task = asyncio.create_task(runner.initial_dispatch_ready.wait())
    try:
        await asyncio.wait({init_task, task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        if not init_task.done():
            init_task.cancel()
            try:
                await init_task
            except asyncio.CancelledError:
                pass


def _install_pool_signals(
    loop: asyncio.AbstractEventLoop,
    runners: Sequence[DynamicBatchRunner],
) -> list[int]:
    installed: list[int] = []

    def _on_signal() -> None:
        _pool_log("Received stop signal; propagating cancellation to all pool runs ...")
        for runner in runners:
            runner.request_cancel(reason="pool_signal")

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_signal)
            installed.append(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            logger.debug("Unable to install signal handler for %s on current loop", sig)
    return installed


def _remove_pool_signals(loop: asyncio.AbstractEventLoop, installed: Sequence[int]) -> None:
    for sig in installed:
        try:
            loop.remove_signal_handler(sig)
        except (NotImplementedError, RuntimeError, ValueError):
            logger.debug("Unable to remove signal handler for %s", sig)


async def _run_pool_async(
    *,
    pool_dir: Path,
    manifest: dict[str, Any],
    runners: Sequence[tuple[dict[str, Any], DynamicBatchRunner, bool, tuple[int, ...] | None, int | None]],
    slot_pool: SharedSlotPool,
    heartbeat_interval_s: float,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    started_mono = time.monotonic()
    policy = slot_pool.policy
    installed_signals = _install_pool_signals(loop, [r for _, r, _, _, _ in runners])

    final_snaps: dict[int, dict[str, Any] | None] = {}
    errors: dict[int, str | None] = {}
    tasks: dict[int, asyncio.Task[dict[str, Any]]] = {}
    hb_stop = asyncio.Event()

    def _write_state(pool_state: str) -> list[dict[str, Any]]:
        active_map = slot_pool.active_by_owner()
        rows = [
            _member_progress_row(
                m,
                runner,
                final_snaps.get(m["index"]),
                errors.get(m["index"]),
                active_map.get(m["owner_key"], 0),
            )
            for m, runner, _, _, _ in runners
        ]
        doc = {
            "pool_name": manifest["pool_name"],
            "pool_dir": str(pool_dir),
            "state": pool_state,
            "pid": os.getpid(),
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "elapsed_s": round(time.monotonic() - started_mono, 2),
            "pool": slot_pool.snapshot(),
            "members": rows,
        }
        write_json_atomic(pool_dir / POOL_STATE_FILENAME, doc)
        return rows

    async def _heartbeat_loop() -> None:
        interval = max(0.5, float(heartbeat_interval_s))
        while not hb_stop.is_set():
            try:
                await asyncio.wait_for(hb_stop.wait(), timeout=interval)
                break
            except TimeoutError:
                pass
            rows = _write_state("running")
            _pool_log(_format_pool_heartbeat(slot_pool, rows, time.monotonic() - started_mono))

    async def _run_member(
        member: dict[str, Any],
        runner: DynamicBatchRunner,
        resume_mode: bool,
        gpus_ov: tuple[int, ...] | None,
        conc_ov: int | None,
    ) -> dict[str, Any]:
        try:
            snap = await runner.run(
                resume_mode=resume_mode,
                concurrency_override=conc_ov,
                gpus_override=gpus_ov,
            )
            final_snaps[member["index"]] = snap
            return snap
        except BaseException as exc:
            if isinstance(exc, asyncio.CancelledError):
                errors[member["index"]] = "cancelled"
                raise
            errors[member["index"]] = f"{type(exc).__name__}: {exc}"
            logger.exception("Pool member %s (%s) failed", member["label"], member["run_dir"])
            raise

    hb_task = asyncio.create_task(_heartbeat_loop())
    try:
        _write_state("running")
        if policy == "fair":
            slot_pool.pause()
            try:
                for member, runner, resume_mode, gpus_ov, conc_ov in runners:
                    tasks[member["index"]] = asyncio.create_task(
                        _run_member(member, runner, resume_mode, gpus_ov, conc_ov)
                    )
                await asyncio.gather(
                    *(_wait_for_initial_dispatch(runner, tasks[member["index"]]) for member, runner, _, _, _ in runners)
                )
            finally:
                slot_pool.resume()
        else:
            for member, runner, resume_mode, gpus_ov, conc_ov in runners:
                t = asyncio.create_task(_run_member(member, runner, resume_mode, gpus_ov, conc_ov))
                tasks[member["index"]] = t
                await _wait_for_initial_dispatch(runner, t)

        await asyncio.gather(*tasks.values(), return_exceptions=True)
    finally:
        hb_stop.set()
        if not hb_task.done():
            hb_task.cancel()
        try:
            await hb_task
        except asyncio.CancelledError:
            pass
        _remove_pool_signals(loop, installed_signals)

    all_completed = all(
        errors.get(m["index"]) is None and (final_snaps.get(m["index"]) or {}).get("run_state") == "completed"
        for m, _, _, _, _ in runners
    )
    any_interrupted = any(
        (final_snaps.get(m["index"]) or {}).get("run_state") == "interrupted" for m, _, _, _, _ in runners
    )
    final_pool_state = "completed" if all_completed else ("interrupted" if any_interrupted else "incomplete")
    final_rows = _write_state(final_pool_state)
    elapsed = round(time.monotonic() - started_mono, 2)
    _pool_log(
        f"Pool FINISHED '{manifest['pool_name']}' state={final_pool_state} in {elapsed:.1f}s | "
        + " | ".join(f"{r['label']}({r['state']} {r['valid']}/{r['planned']} succ={r['success']})" for r in final_rows)
    )
    return {
        "pool_name": manifest["pool_name"],
        "pool_dir": str(pool_dir),
        "state": final_pool_state,
        "all_completed": all_completed,
        "max_slots": slot_pool.max_slots,
        "policy": slot_pool.policy,
        "elapsed_s": elapsed,
        "runs": final_rows,
    }


def run_prepared_pool(
    pool_dir: Path | str,
    *,
    root: Path | None = None,
    resume_all: bool = False,
    max_slots_override: int | None = None,
    policy_override: PoolPolicy | None = None,
    gpus_override: tuple[int, ...] | None = None,
    base_port_override: int | None = None,
    heartbeat_interval_s: float = 20.0,
    lock_dir: Path | str | None = None,
    runner_factory: RunnerFactoryFn | None = None,
) -> dict[str, Any]:
    """Execute or resume a prepared pool directory using one shared slot pool and port pool."""
    pdir = Path(pool_dir).expanduser().resolve()
    manifest = read_json_strict(pdir / POOL_MANIFEST_FILENAME)
    ws = root or Path(manifest.get("workspace_root") or find_workspace_root(pdir)).resolve()
    runtime_cfg = read_yaml(resolve_runtime_config_path(ws))

    eff_max_slots = int(max_slots_override if max_slots_override is not None else manifest["max_slots"])
    eff_policy: PoolPolicy = policy_override or manifest.get("policy") or "priority"
    if eff_policy not in VALID_POOL_POLICIES:
        raise ValueError(f"Invalid pool policy: {eff_policy!r}")
    eff_base_port = int(base_port_override if base_port_override is not None else manifest.get("base_port", 19500))
    eff_scan_span = max(
        int(manifest.get("port_scan_span", 256)),
        _compute_port_span(runtime_cfg, base_port=eff_base_port, max_slots=eff_max_slots),
    )

    slot_pool = SharedSlotPool(max_slots=eff_max_slots, policy=eff_policy)
    port_lease_dir = resolve_lock_dir(runtime_cfg, lock_dir=lock_dir) / "port_leases"
    shared_port_pool = PortLeasePool(
        base_port=eff_base_port,
        scan_span=eff_scan_span,
        normal_cooldown_s=float(runtime_cfg.get("port_normal_cooldown_s", 15.0)),
        tainted_cooldown_s=float(runtime_cfg.get("port_tainted_cooldown_s", 120.0)),
        lease_dir=port_lease_dir,
    )

    factory = runner_factory or build_dynamic_experiment_runner
    built: list[tuple[dict[str, Any], DynamicBatchRunner, bool, tuple[int, ...] | None, int | None]] = []
    cleanups: list[Callable[[], None]] = []

    try:
        for member in manifest.get("members") or []:
            rdir = Path(member["run_dir"]).resolve()
            raw_member_gpus = member.get("gpus_override")
            eff_gpus: tuple[int, ...] | None = (
                gpus_override
                if gpus_override is not None
                else (tuple(int(g) for g in raw_member_gpus) if raw_member_gpus is not None else None)
            )
            raw_cap = member.get("requested_concurrency", member.get("concurrency_cap", eff_max_slots))
            eff_conc = max(1, min(int(raw_cap), eff_max_slots))
            run_manifest = read_json_optional(rdir / "manifest.json")
            manifest_slots = len(run_manifest.get("slots") or []) if run_manifest else 0
            conc_ov: int | None = eff_conc if (manifest_slots == 0 or eff_conc != manifest_slots) else None
            runner, cleanup = factory(
                rdir,
                root=ws,
                lock_dir=lock_dir,
                concurrency_override=conc_ov,
                gpus_override=eff_gpus,
                log_fn=_prefixed_log_fn(str(member["label"])),
                install_signal_handlers=False,
                slot_pool=slot_pool,
                slot_priority=int(member["priority"]),
                slot_owner_key=str(member["owner_key"]),
                port_pool=shared_port_pool,
            )
            cleanups.append(cleanup)
            built.append((member, runner, bool(resume_all or member.get("resume_mode")), eff_gpus, conc_ov))

        _pool_log(
            f"Starting pool '{manifest['pool_name']}' | runs={len(built)} | "
            f"max_slots={eff_max_slots} | policy={eff_policy} | "
            f"ports={eff_base_port}..{shared_port_pool.max_port}"
        )
        result = asyncio.run(
            _run_pool_async(
                pool_dir=pdir,
                manifest=manifest,
                runners=built,
                slot_pool=slot_pool,
                heartbeat_interval_s=heartbeat_interval_s,
            )
        )
    finally:
        for cleanup in cleanups:
            try:
                cleanup()
            except Exception as exc:
                logger.debug("Pool member cleanup failed: %s", exc)
        shared_port_pool.close()

    try:
        render_experiments_markdown(root=ws)
    except Exception as exc:
        logger.debug("Post-pool EXPERIMENTS.md refresh skipped: %s", exc)
    return result


def launch_pool_in_tmux(
    pool_dir: Path,
    *,
    root: Path | None = None,
    extra_args: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Host `exp_runner run-pool --pool-dir <pool_dir>` inside a detached background tmux session."""
    pdir = Path(pool_dir).expanduser().resolve()
    manifest = read_json_strict(pdir / POOL_MANIFEST_FILENAME)
    ws = root or Path(manifest.get("workspace_root") or find_workspace_root(pdir)).resolve()
    tmux_bin = shutil.which("tmux")
    if not tmux_bin:
        raise RuntimeError("tmux is not installed; run without --bg")
    runtime = read_yaml(resolve_runtime_config_path(ws))
    socket_name = str(runtime.get("tmux_socket", "robot-exp"))
    planner_py = resolve_pool_planner_python(pdir, ws)
    session_name = sanitize_tmux_session_name(pdir.name, max_len=48)
    log_path = pdir / "background.log"
    extra_str = " ".join(shlex.quote(a) for a in (extra_args or ()))
    cmd = (
        f"cd {shlex.quote(str(ws))} && exec {shlex.quote(planner_py)} -m exp_runner run-pool "
        f"--pool-dir {shlex.quote(str(pdir))}"
        + (f" {extra_str}" if extra_str else "")
        + f" >> {shlex.quote(str(log_path))} 2>&1"
    )
    subprocess.run(
        [tmux_bin, "-L", socket_name, "new-session", "-d", "-s", session_name, "bash", "-lc", cmd],
        check=True,
    )
    info: dict[str, Any] = {
        "tmux_socket": socket_name,
        "tmux_session": session_name,
        "pool_dir": str(pdir),
        "pool_name": manifest["pool_name"],
        "max_slots": manifest["max_slots"],
        "policy": manifest["policy"],
        "log": str(log_path),
        "runs": [m["run_dir"] for m in (manifest.get("members") or [])],
        "tail_cmd": f"tail -f {shlex.quote(str(log_path))}",
        "inspect_cmd": f"tmux -L {socket_name} ls",
    }
    write_json_atomic(pdir / "tmux_host.json", info)
    return info


__all__ = [
    "POOL_MANIFEST_FILENAME",
    "POOL_MANIFEST_SCHEMA_VERSION",
    "POOL_STATE_FILENAME",
    "ResolvedPoolPlan",
    "ResolvedPoolTarget",
    "RunnerFactoryFn",
    "expand_pool_target_specs",
    "launch_pool_in_tmux",
    "prepare_pool",
    "resolve_pool_plan",
    "resolve_pool_planner_python",
    "run_prepared_pool",
]
