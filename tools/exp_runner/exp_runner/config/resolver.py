"""Experiment resolution, CLI overrides, `--filter-remaining-from`, package verification, and output paths."""

from __future__ import annotations

import json
import math
import subprocess
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..utils import clean_env, read_json_optional
from ..worklist import VALID_SCHEDULE_ORDERS, VALID_SCHEDULERS, WorklistConfig
from .episode_spec import resolve_benchmark_env
from .inheritance import ExperimentInheritanceAudit, load_experiment_yaml_with_inheritance
from .io import (
    _deep_merge_dicts,
    _strict_int,
    digest,
    file_hash,
    find_workspace_root,
    read_yaml,
    resolve_interpreter_path,
    resolve_model_credentials,
    resolve_runtime_config_path,
)
from .tasksets import expand_units
from .trajectory_store import default_trajectory_store_config, parse_trajectory_store_config

DEFAULT_FILTER_REMAINING_STATES: tuple[str, ...] = (
    "PENDING",
    "RUNNING",
    "RETRY_WAIT",
    "EXHAUSTED_INVALID",
    "BLOCKED",
    "INTERRUPTED",
    "NEEDS_REVIEW",
)
VALID_FILTER_STATES: frozenset[str] = frozenset({*DEFAULT_FILTER_REMAINING_STATES, "COMPLETED_VALID"})


def parse_gpus_arg(raw: str) -> tuple[int, ...]:
    """Parse comma-separated nonnegative GPU indices (e.g. '0,1,2,3')."""
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if not parts:
        raise ValueError(f"--gpus must specify at least one nonnegative GPU index, got {raw!r}")
    parsed: list[int] = []
    for item in parts:
        try:
            val = int(item)
        except ValueError as exc:
            raise ValueError(f"--gpus contains invalid integer {item!r}") from exc
        if val < 0:
            raise ValueError(f"--gpus indices must be >= 0, got {val}")
        parsed.append(val)
    return tuple(parsed)


def parse_tasks_override_arg(raw: str) -> tuple[str, ...]:
    """Parse `--tasks-override` from comma-separated IDs or `@path/to/tasks.txt`."""
    text = str(raw).strip()
    if not text:
        raise ValueError("--tasks-override must not be empty")
    items: list[str] = []
    if text.startswith("@"):
        file_path = Path(text[1:]).expanduser()
        if not file_path.is_file():
            raise FileNotFoundError(f"--tasks-override file not found: {file_path}")
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            for token in stripped.split(","):
                tok = token.strip()
                if tok:
                    items.append(tok)
    else:
        for token in text.split(","):
            tok = token.strip()
            if tok:
                items.append(tok)
    if not items:
        raise ValueError(f"--tasks-override resolved to an empty task list from {raw!r}")
    return tuple(dict.fromkeys(items))


def parse_filter_states_arg(raw: str) -> tuple[str, ...]:
    """Parse comma-separated JobState values for `--filter-states`."""
    tokens = [t.strip().upper() for t in str(raw).split(",") if t.strip()]
    if not tokens:
        raise ValueError("--filter-states must specify at least one JobState")
    invalid = [t for t in tokens if t not in VALID_FILTER_STATES]
    if invalid:
        raise ValueError(
            f"--filter-states contains unsupported state(s) {invalid}; allowed: {sorted(VALID_FILTER_STATES)}"
        )
    return tuple(dict.fromkeys(tokens))


@dataclass(frozen=True)
class CliExperimentOverrides:
    """Validated CLI overrides applied on top of YAML (after single-level `extends:` merge)."""

    name: str | None = None
    extra_tags: tuple[str, ...] = ()
    gpus: tuple[int, ...] | None = None
    workers: int | None = None
    base_port: int | None = None
    repeats: int | None = None
    scheduler: Literal["dynamic_worklist", "legacy_static"] | None = None
    model: str | None = None
    taskset: str | None = None
    tasks_override: tuple[str, ...] | None = None
    filter_remaining_from: Path | str | None = None
    filter_remaining_states: tuple[str, ...] | None = None

    def validate(self) -> None:
        if self.tasks_override is not None and self.filter_remaining_from is not None:
            raise ValueError("--tasks-override and --filter-remaining-from are mutually exclusive")
        if self.filter_remaining_states is not None and self.filter_remaining_from is None:
            raise ValueError("--filter-states requires --filter-remaining-from")
        if self.name is not None and not str(self.name).strip():
            raise ValueError("--name must be a non-empty string")
        if self.gpus is not None:
            if not self.gpus:
                raise ValueError("--gpus must contain at least one nonnegative GPU index")
            for g in self.gpus:
                _strict_int(g, "--gpus[]", minimum=0)
        if self.workers is not None:
            _strict_int(self.workers, "--workers", minimum=1)
        if self.base_port is not None:
            _strict_int(self.base_port, "--base-port", minimum=1024, maximum=65500)
        if self.repeats is not None:
            _strict_int(self.repeats, "--repeats", minimum=1)
        if self.scheduler is not None and self.scheduler not in VALID_SCHEDULERS:
            raise ValueError(f"--scheduler must be one of {sorted(VALID_SCHEDULERS)}, got {self.scheduler!r}")
        if self.tasks_override is not None and not self.tasks_override:
            raise ValueError("--tasks-override must not be empty")
        if self.filter_remaining_states is not None:
            if not self.filter_remaining_states:
                raise ValueError("--filter-states must not be empty")
            invalid = [s for s in self.filter_remaining_states if s not in VALID_FILTER_STATES]
            if invalid:
                raise ValueError(f"--filter-states contains unsupported state(s): {invalid}")

    def is_empty(self) -> bool:
        return (
            self.name is None
            and not self.extra_tags
            and self.gpus is None
            and self.workers is None
            and self.base_port is None
            and self.repeats is None
            and self.scheduler is None
            and self.model is None
            and self.taskset is None
            and self.tasks_override is None
            and self.filter_remaining_from is None
            and self.filter_remaining_states is None
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.name is not None:
            out["name"] = self.name
        if self.extra_tags:
            out["extra_tags"] = list(self.extra_tags)
        if self.gpus is not None:
            out["gpus"] = list(self.gpus)
        if self.workers is not None:
            out["workers"] = self.workers
        if self.base_port is not None:
            out["base_port"] = self.base_port
        if self.repeats is not None:
            out["repeats"] = self.repeats
        if self.scheduler is not None:
            out["scheduler"] = self.scheduler
        if self.model is not None:
            out["model"] = self.model
        if self.taskset is not None:
            out["taskset"] = self.taskset
        if self.tasks_override is not None:
            out["tasks_override"] = list(self.tasks_override)
        if self.filter_remaining_from is not None:
            out["filter_remaining_from"] = str(self.filter_remaining_from)
        if self.filter_remaining_states is not None:
            out["filter_remaining_states"] = list(self.filter_remaining_states)
        return out


def verify_packages(root: Path, runtime_cfg: dict[str, Any], benchmark_cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify simulation-critical workspace packages (pi_rua / exp_runner).

    Dashboard and traj_store are intentionally decoupled from the simulation gate.
    When an immutable Thin Overlay snapshot is present (default), verifies via O(1)
    ``overlay_manifest.json`` comparison against ``src/``; otherwise falls back to
    legacy in-place wheel inspection.
    """
    if runtime_cfg.get("use_overlays", True):
        from ..overlay import (
            OVERLAY_MANIFEST_FILENAME,
            OverlayIntegrityError,
            overlay_dir_for_python,
            resolve_latest_overlay,
            resolve_overlay_root,
            verify_overlay_against_source,
        )

        overlay_dir: Path | None = None
        if runtime_cfg.get("overlay_dir"):
            overlay_dir = Path(str(runtime_cfg["overlay_dir"])).expanduser().resolve()
            if not (overlay_dir / OVERLAY_MANIFEST_FILENAME).is_file():
                raise OverlayIntegrityError(
                    f"Explicit runtime.overlay_dir is missing {OVERLAY_MANIFEST_FILENAME}: {overlay_dir}"
                )
        elif runtime_cfg.get("planner_python"):
            overlay_dir = overlay_dir_for_python(resolve_interpreter_path(root, runtime_cfg["planner_python"]))
        if overlay_dir is None:
            overlay_dir = resolve_latest_overlay(resolve_overlay_root(root, runtime_cfg))
        if overlay_dir is not None and (overlay_dir / OVERLAY_MANIFEST_FILENAME).is_file():
            return verify_overlay_against_source(root, overlay_dir)

    pi_rua_dir = root / "src" / "pi_rua"
    expected_harness = {
        str(p.relative_to(pi_rua_dir)): file_hash(p)
        for p in sorted(pi_rua_dir.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
    }
    expected_version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    probe = (
        "import hashlib,importlib.metadata as m,json\n"
        "from pathlib import Path\n"
        "import pi_rua as u\n"
        "root=Path(u.__file__).parent\n"
        "files={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() "
        "for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.pyo')}\n"
        "print(json.dumps({'package_root':str(root),'version':u.__version__,'files':files}))\n"
    )

    roles = [("planner", resolve_interpreter_path(root, runtime_cfg["planner_python"]))]
    if benchmark_cfg.get("backend") != "docker" and benchmark_cfg.get("verify_native_harness", True):
        roles.append(("native", resolve_interpreter_path(root, benchmark_cfg["native_python"])))

    evidence: dict[str, Any] = {
        "mode": "inplace",
        "harness_version": expected_version,
        "harness_source_hash": digest(expected_harness),
    }
    for role, py in roles:
        if not py.is_file():
            raise FileNotFoundError(f"Missing {role} Python interpreter: {py}")
        res = subprocess.run([str(py), "-c", probe], cwd="/", env=clean_env(), text=True, capture_output=True, check=True)
        info = json.loads(res.stdout)
        if info.pop("files") != expected_harness or info["version"] != expected_version:
            raise ValueError(f"{role} pi_rua wheel differs from src/pi_rua; rebuild and reinstall")
        evidence[role] = info

    planner_py = str(resolve_interpreter_path(root, runtime_cfg["planner_python"]))
    exp_runner_src = root / "tools" / "exp_runner" / "exp_runner"
    if not exp_runner_src.is_dir():
        exp_runner_src = root / "src" / "exp_runner"
    if exp_runner_src.is_dir():
        expected = {
            str(p.relative_to(exp_runner_src)): file_hash(p)
            for p in sorted(exp_runner_src.rglob("*"))
            if p.is_file() and p.suffix not in (".pyc", ".pyo") and "__pycache__" not in p.parts
        }
        script = (
            "import importlib,json,hashlib; from pathlib import Path; "
            "r=Path(importlib.import_module('exp_runner').__file__).parent; "
            "print(json.dumps({str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() "
            "for p in sorted(r.rglob('*')) if p.is_file() and p.suffix not in ('.pyc','.pyo') "
            "and '__pycache__' not in p.parts}))"
        )
        res = subprocess.run([planner_py, "-c", script], cwd="/", env=clean_env(), text=True, capture_output=True, check=True)
        if json.loads(res.stdout) != expected:
            raise ValueError(f"exp_runner installed package differs from {exp_runner_src.relative_to(root)}; reinstall wheel")
        evidence["exp_runner_source_hash"] = digest(expected)
    return evidence


verify_installed_packages = verify_packages


@dataclass
class ResolvedExperiment:
    root: Path
    spec_path: Path
    experiment: dict[str, Any]
    runtime: dict[str, Any]
    benchmark: dict[str, Any]
    taskset: dict[str, Any]
    protocol: dict[str, Any]
    model: dict[str, Any]
    units: list[dict[str, Any]]
    repeats: int
    concurrency: int
    gpus: list[int]
    base_port: int
    stop_on_invalid: bool
    output_dir_template: str | None = None
    output_root: str | None = None
    harness_overrides: dict[str, Any] | None = None
    scheduler: str = "dynamic_worklist"
    requested_concurrency: int = 1
    schedule_order: str = "repeat_longest_first"
    max_retries_per_job: int = 2
    retry_backoff_s: tuple[float, ...] = (10.0, 30.0)
    max_consecutive_invalid: int = 6
    max_slot_failures: int = 3
    trajectory_store: dict[str, Any] = field(default_factory=default_trajectory_store_config)
    inheritance_audit: ExperimentInheritanceAudit | None = None
    cli_overrides: CliExperimentOverrides | None = None
    filter_remaining_audit: dict[str, Any] | None = None
    task_filter: tuple[str, ...] | None = None

    @property
    def total_jobs(self) -> int:
        return len(self.units) * self.repeats

    def to_worklist_config(
        self,
        *,
        required_archive_outputs: tuple[str, ...] | None = None,
    ) -> WorklistConfig:
        if required_archive_outputs is None:
            if self.trajectory_store.get("enabled"):
                req_outputs = tuple(self.trajectory_store.get("required_outputs") or ("raw",))
            else:
                req_outputs = ("raw",)
        else:
            req_outputs = tuple(required_archive_outputs)
        return WorklistConfig(
            scheduler="dynamic_worklist" if self.scheduler == "dynamic_worklist" else "legacy_static",
            concurrency=self.concurrency,
            schedule_order=self.schedule_order,  # type: ignore[arg-type]
            max_retries_per_job=self.max_retries_per_job,
            retry_backoff_s=self.retry_backoff_s,
            max_consecutive_invalid=self.max_consecutive_invalid,
            stop_on_invalid=self.stop_on_invalid,
            max_slot_failures=self.max_slot_failures,
            required_archive_outputs=req_outputs,
        )


def compute_output_dir(
    resolved: ResolvedExperiment,
    *,
    cli_output: Path | None = None,
    cli_output_root: Path | None = None,
    timestamp: str | None = None,
) -> Path:
    """Resolve target run output directory from CLI override > YAML output_dir > YAML output_root > runtime work_dirs."""
    ws = resolved.root
    ts = timestamp or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    fmt_vars = {
        "name": resolved.experiment["name"],
        "benchmark": resolved.benchmark["name"],
        "model": resolved.experiment["model"],
        "protocol": resolved.protocol["name"],
        "timestamp": ts,
    }
    if cli_output is not None:
        raw = str(cli_output).format(**fmt_vars)
        p = Path(raw).expanduser()
        return (p if p.is_absolute() else ws / p).resolve()

    if resolved.output_dir_template:
        raw = str(resolved.output_dir_template).format(**fmt_vars)
        p = Path(raw).expanduser()
        return (p if p.is_absolute() else ws / p).resolve()

    base_root_raw = (
        str(cli_output_root)
        if cli_output_root is not None
        else (resolved.output_root or resolved.runtime.get("work_dirs", "work_dirs"))
    )
    base_p = Path(base_root_raw).expanduser()
    base_resolved = (base_p if base_p.is_absolute() else ws / base_p).resolve()
    return base_resolved / resolved.benchmark["name"] / f"{resolved.experiment['name']}_{ts}"


def _locate_experiment_spec(ws: Path, spec_path: str | Path) -> Path:
    spath = Path(spec_path).expanduser()
    if spath.is_file():
        return spath.resolve()
    spec_str = str(spec_path)
    for candidate in (
        ws / "configs" / "local" / spec_str,
        ws / "configs" / "experiments" / spec_str,
        ws / "experiments" / spec_str,
    ):
        if candidate.is_file():
            return candidate.resolve()
    return spath.resolve()


def _resolve_prior_run_dir(ws: Path, identifier: Path | str) -> Path:
    ident_str = str(identifier)
    direct = Path(ident_str).expanduser()
    if direct.is_dir():
        return direct.resolve()
    if (ws / ident_str).is_dir():
        return (ws / ident_str).resolve()

    from ..registry import _discover_run_dirs, _external_paths_store

    pool = _discover_run_dirs(ws / "work_dirs")
    ext_file = _external_paths_store(ws)
    if ext_file.is_file():
        for raw_p in json.loads(ext_file.read_text()).get("paths", []):
            cp = Path(raw_p)
            if cp.is_dir():
                pool.append(cp.resolve())
    unique_pool = list(dict.fromkeys(p.resolve() for p in pool))
    exact = [p for p in unique_pool if p.name == ident_str]
    if len(exact) == 1:
        return exact[0].resolve()
    candidates = [p for p in unique_pool if ident_str in p.name or ident_str in str(p)]
    if len(candidates) == 1:
        return candidates[0].resolve()
    if len(candidates) > 1:
        names = ", ".join(str(c) for c in candidates)
        raise ValueError(f"Ambiguous --filter-remaining-from run identifier {ident_str!r}; matches: {names}")
    raise FileNotFoundError(f"No tracked run directory matching --filter-remaining-from={ident_str!r}")


def _filter_units_by_allowlist(
    units: list[dict[str, Any]],
    requested: tuple[str, ...],
    *,
    source_label: str,
) -> list[dict[str, Any]]:
    matched_keys: set[str] = set()
    unknown: list[str] = []
    for token in requested:
        hits = [u["unit_key"] for u in units if u["unit_key"] == token or str(u.get("id")) == token]
        if not hits:
            unknown.append(token)
        else:
            matched_keys.update(hits)
    if unknown:
        raise ValueError(f"Unknown task identifier(s) in {source_label}: {', '.join(unknown)}")
    filtered = [u for u in units if u["unit_key"] in matched_keys]
    if not filtered:
        raise ValueError(f"{source_label} resulted in zero evaluation units")
    return filtered


def _legacy_episode_state(row: dict[str, Any]) -> str:
    if row.get("accepted") is True:
        return "COMPLETED_VALID"
    raw = str(row.get("state") or "").lower()
    mapping = {
        "running": "RUNNING",
        "interrupted": "INTERRUPTED",
        "invalid": "EXHAUSTED_INVALID",
        "blocked": "BLOCKED",
        "needs_review": "NEEDS_REVIEW",
    }
    return mapping.get(raw, "PENDING")


def _filter_units_remaining_from(
    ws: Path,
    units: list[dict[str, Any]],
    *,
    benchmark_name: str,
    repeats: int,
    source_ref: Path | str,
    filter_states: tuple[str, ...] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from ..batch import BatchReader, is_dynamic_worklist_run
    from ..run_store.projector import project_dynamic_run

    prior_dir = _resolve_prior_run_dir(ws, source_ref)
    exp_doc = read_json_optional(prior_dir / "experiment.json")
    man_doc = read_json_optional(prior_dir / "manifest.json")

    prior_bench: str | None = None
    if isinstance(man_doc.get("benchmark"), dict) and man_doc["benchmark"].get("name"):
        prior_bench = str(man_doc["benchmark"]["name"])
    elif exp_doc.get("benchmark"):
        prior_bench = str(exp_doc["benchmark"])
    if prior_bench is not None and prior_bench != benchmark_name:
        raise ValueError(
            f"--filter-remaining-from benchmark mismatch: prior run {prior_dir.name!r} uses "
            f"benchmark={prior_bench!r}, current recipe uses {benchmark_name!r}"
        )

    allowed_states = filter_states or DEFAULT_FILTER_REMAINING_STATES
    allowed_set = set(allowed_states)

    if is_dynamic_worklist_run(exp_doc, man_doc):
        snap = project_dynamic_run(prior_dir, manifest=man_doc, liveness="none", trust_consistent_views=True)
        source_run_id = snap.run_id
        source_total_jobs = len(snap.jobs)
        excluded_completed_valid = sum(1 for j in snap.jobs if j.state == "COMPLETED_VALID")
        retained_unit_keys = {j.unit_key for j in snap.jobs if j.state in allowed_set}
    else:
        reader = BatchReader(prior_dir)
        view = reader.refresh()
        episodes = view.get("episodes") or []
        source_run_id = str(exp_doc.get("run_id") or prior_dir.name)
        source_total_jobs = len(episodes)
        excluded_completed_valid = 0
        retained_unit_keys = set()
        for row in episodes:
            st = _legacy_episode_state(row)
            if st == "COMPLETED_VALID":
                excluded_completed_valid += 1
            if st in allowed_set and row.get("task"):
                retained_unit_keys.add(str(row["task"]))

    filtered = [u for u in units if u["unit_key"] in retained_unit_keys]
    if not filtered:
        raise ValueError(
            f"--filter-remaining-from={prior_dir.name!r} matched 0 remaining units for states {list(allowed_states)}"
        )

    audit = {
        "source_run_id": source_run_id,
        "source_run_dir": str(prior_dir),
        "source_total_jobs": source_total_jobs,
        "excluded_completed_valid": excluded_completed_valid,
        "filter_states": list(allowed_states),
        "retained_jobs": len(filtered) * repeats,
        "retained_unit_keys": [u["unit_key"] for u in filtered],
    }
    return filtered, audit


def _apply_cli_overrides_to_experiment(
    exp: dict[str, Any],
    overrides: CliExperimentOverrides | None,
) -> dict[str, Any]:
    if overrides is None or overrides.is_empty():
        return exp
    updated = dict(exp)
    if overrides.name is not None:
        updated["name"] = overrides.name.strip()
    if overrides.model is not None:
        updated["model"] = overrides.model
    if overrides.taskset is not None:
        updated["taskset"] = overrides.taskset
    if overrides.extra_tags:
        existing = [str(t) for t in (updated.get("tags") or [])]
        seen = set(existing)
        for tag in overrides.extra_tags:
            if tag not in seen:
                existing.append(tag)
                seen.add(tag)
        updated["tags"] = existing

    raw_exec = updated.get("execution") or {}
    if not isinstance(raw_exec, dict):
        raise ValueError("experiment.execution must be a YAML mapping")
    exec_cfg = dict(raw_exec)
    if overrides.gpus is not None:
        exec_cfg["gpus"] = list(overrides.gpus)
    if overrides.workers is not None:
        exec_cfg["concurrency"] = overrides.workers
    if overrides.base_port is not None:
        exec_cfg["base_port"] = overrides.base_port
    if overrides.repeats is not None:
        exec_cfg["repeats"] = overrides.repeats
    if overrides.scheduler is not None:
        exec_cfg["scheduler"] = overrides.scheduler
    updated["execution"] = exec_cfg
    return updated


def _parse_execution_settings(
    exec_cfg: dict[str, Any],
    runtime: dict[str, Any],
    *,
    num_units: int,
) -> dict[str, Any]:
    scheduler = str(exec_cfg.get("scheduler", runtime.get("default_scheduler", "dynamic_worklist")))
    if scheduler not in VALID_SCHEDULERS:
        raise ValueError(f"execution.scheduler must be one of {sorted(VALID_SCHEDULERS)}, got {scheduler!r}")

    repeats = _strict_int(exec_cfg.get("repeats", 1), "execution.repeats", minimum=1)
    requested_concurrency = _strict_int(exec_cfg.get("concurrency", 1), "execution.concurrency", minimum=1)
    total_jobs = num_units * repeats
    concurrency = min(requested_concurrency, total_jobs if scheduler == "dynamic_worklist" else num_units)

    raw_gpus = exec_cfg.get("gpus", runtime.get("default_gpus", [0]))
    if not isinstance(raw_gpus, list) or not raw_gpus:
        raise ValueError("execution.gpus must be a non-empty list of nonnegative GPU indices")
    gpus = [_strict_int(g, "execution.gpus[]", minimum=0) for g in raw_gpus]

    base_port = _strict_int(
        exec_cfg.get("base_port", runtime.get("default_base_port", 19500)),
        "execution.base_port",
        minimum=1024,
        maximum=65500,
    )
    if base_port + concurrency - 1 > 65535:
        raise ValueError(f"execution.base_port ({base_port}) + concurrency ({concurrency}) exceeds port 65535")

    raw_stop_on_invalid = exec_cfg.get("stop_on_invalid", False)
    if not isinstance(raw_stop_on_invalid, bool):
        raise ValueError(f"execution.stop_on_invalid must be a boolean, got {raw_stop_on_invalid!r}")

    schedule_order = str(exec_cfg.get("schedule_order", "repeat_longest_first"))
    if schedule_order not in VALID_SCHEDULE_ORDERS:
        raise ValueError(
            f"execution.schedule_order must be one of {sorted(VALID_SCHEDULE_ORDERS)}, got {schedule_order!r}"
        )

    max_retries_per_job = _strict_int(exec_cfg.get("max_retries_per_job", 2), "execution.max_retries_per_job", minimum=0)

    raw_backoff = exec_cfg.get("retry_backoff_s", [10.0, 30.0])
    if not isinstance(raw_backoff, list) or not raw_backoff:
        raise ValueError("execution.retry_backoff_s must be a non-empty list of nonnegative numbers")
    retry_backoff_list: list[float] = []
    for item in raw_backoff:
        if isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0:
            raise ValueError(f"execution.retry_backoff_s entries must be finite numbers >= 0, got {item!r}")
        retry_backoff_list.append(float(item))

    max_consecutive_invalid = _strict_int(
        exec_cfg.get("max_consecutive_invalid", 6),
        "execution.max_consecutive_invalid",
        minimum=1,
    )
    max_slot_failures = _strict_int(
        exec_cfg.get("max_slot_failures", 3),
        "execution.max_slot_failures",
        minimum=1,
    )

    return {
        "scheduler": scheduler,
        "repeats": repeats,
        "requested_concurrency": requested_concurrency,
        "concurrency": concurrency,
        "gpus": gpus,
        "base_port": base_port,
        "stop_on_invalid": raw_stop_on_invalid,
        "schedule_order": schedule_order,
        "max_retries_per_job": max_retries_per_job,
        "retry_backoff_s": tuple(retry_backoff_list),
        "max_consecutive_invalid": max_consecutive_invalid,
        "max_slot_failures": max_slot_failures,
    }


def _resolve_trajectory_store(
    runtime: dict[str, Any],
    exp: dict[str, Any],
    *,
    scheduler: str,
) -> dict[str, Any]:
    runtime_traj = runtime.get("trajectory_store")
    exp_traj = exp.get("trajectory_store")
    if runtime_traj is not None and not isinstance(runtime_traj, dict):
        raise ValueError(f"runtime.trajectory_store must be a YAML mapping, got {type(runtime_traj).__name__}")
    if exp_traj is not None and not isinstance(exp_traj, dict):
        raise ValueError(f"experiment.trajectory_store must be a YAML mapping, got {type(exp_traj).__name__}")
    if runtime_traj is not None and exp_traj is not None:
        raw_traj_store: Any = _deep_merge_dicts(runtime_traj, exp_traj)
    elif exp_traj is not None:
        raw_traj_store = exp_traj
    else:
        raw_traj_store = runtime_traj
    trajectory_store = parse_trajectory_store_config(raw_traj_store)
    if trajectory_store.get("enabled") and "atif" in (trajectory_store.get("outputs") or []) and scheduler != "dynamic_worklist":
        raise ValueError("trajectory_store online ATIF archiving requires execution.scheduler: dynamic_worklist")
    return trajectory_store


def resolve_experiment(
    spec_path: str | Path,
    *,
    offline: bool = False,
    root: Path | None = None,
    overrides: CliExperimentOverrides | None = None,
) -> ResolvedExperiment:
    ws = root or find_workspace_root()
    if overrides is not None:
        overrides.validate()

    spath = _locate_experiment_spec(ws, spec_path)
    exp, inheritance_audit = load_experiment_yaml_with_inheritance(spath, workspace_root=ws)
    exp = _apply_cli_overrides_to_experiment(exp, overrides)

    runtime = read_yaml(resolve_runtime_config_path(ws))
    benchmark = resolve_benchmark_env(
        ws,
        runtime,
        read_yaml(ws / "configs" / "benchmarks" / f"{exp['benchmark']}.yaml"),
        offline=offline,
    )
    taskset = read_yaml(ws / "configs" / "tasksets" / f"{exp['taskset']}.yaml")
    protocol = read_yaml(ws / "configs" / "protocols" / f"{exp['protocol']}.yaml")
    model = read_yaml(ws / "configs" / "models" / f"{exp['model']}.yaml")

    if taskset.get("benchmark") != benchmark["name"]:
        raise ValueError(
            f"Taskset {taskset.get('name')} belongs to benchmark {taskset.get('benchmark')!r}, "
            f"not {benchmark['name']!r}"
        )

    url, _ = resolve_model_credentials(model, offline=offline)
    model = {**model, "provider_url": url}
    if model.get("use_proxy") and runtime.get("default_proxy"):
        runtime = {**runtime, "provider_proxy": runtime["default_proxy"]}

    exec_cfg = exp.get("execution") or {}
    if not isinstance(exec_cfg, dict):
        raise ValueError("experiment.execution must be a YAML mapping")

    repeats = _strict_int(exec_cfg.get("repeats", 1), "execution.repeats", minimum=1)
    units = expand_units(ws, taskset, repeats)

    filter_remaining_audit: dict[str, Any] | None = None
    task_filter: tuple[str, ...] | None = None

    # Honor frozen task_filter from resolved_config.yaml when CLI overrides do not replace it
    yaml_task_filter = exp.get("task_filter")
    if yaml_task_filter is not None and (overrides is None or (overrides.tasks_override is None and overrides.filter_remaining_from is None)):
        if not isinstance(yaml_task_filter, list) or not all(isinstance(x, str) for x in yaml_task_filter):
            raise ValueError("experiment.task_filter must be a list of task/unit identifiers")
        req_tuple = tuple(yaml_task_filter)
        units = _filter_units_by_allowlist(units, req_tuple, source_label="experiment.task_filter")
        task_filter = tuple(u["unit_key"] for u in units)

    if overrides is not None and overrides.tasks_override is not None:
        units = _filter_units_by_allowlist(units, overrides.tasks_override, source_label="--tasks-override")
        task_filter = tuple(u["unit_key"] for u in units)
    elif overrides is not None and overrides.filter_remaining_from is not None:
        units, filter_remaining_audit = _filter_units_remaining_from(
            ws,
            units,
            benchmark_name=str(benchmark["name"]),
            repeats=repeats,
            source_ref=overrides.filter_remaining_from,
            filter_states=overrides.filter_remaining_states,
        )
        task_filter = tuple(u["unit_key"] for u in units)

    exec_parsed = _parse_execution_settings(exec_cfg, runtime, num_units=len(units))

    raw_out = exp.get("output")
    out_cfg: dict[str, Any] = raw_out if isinstance(raw_out, dict) else {}
    output_dir_template = exp.get("output_dir") or out_cfg.get("dir")
    output_root = exp.get("output_root") or out_cfg.get("root")
    if protocol.get("schema_version") != 2:
        raise ValueError(
            f"Architecture v2.1 requires a schema_version: 2 protocol "
            f"(protocol {protocol.get('name')!r} has schema_version={protocol.get('schema_version')!r})"
        )
    harness_overrides = exp.get("harness_overrides")
    if harness_overrides is not None and not isinstance(harness_overrides, dict):
        raise ValueError("experiment.harness_overrides must be a YAML mapping")

    trajectory_store = _resolve_trajectory_store(runtime, exp, scheduler=exec_parsed["scheduler"])

    return ResolvedExperiment(
        root=ws,
        spec_path=spath,
        experiment=exp,
        runtime=runtime,
        benchmark=benchmark,
        taskset=taskset,
        protocol=protocol,
        model=model,
        units=units,
        repeats=exec_parsed["repeats"],
        concurrency=exec_parsed["concurrency"],
        gpus=exec_parsed["gpus"],
        base_port=exec_parsed["base_port"],
        stop_on_invalid=exec_parsed["stop_on_invalid"],
        output_dir_template=output_dir_template,
        output_root=output_root,
        harness_overrides=harness_overrides,
        scheduler=exec_parsed["scheduler"],
        requested_concurrency=exec_parsed["requested_concurrency"],
        schedule_order=exec_parsed["schedule_order"],
        max_retries_per_job=exec_parsed["max_retries_per_job"],
        retry_backoff_s=exec_parsed["retry_backoff_s"],
        max_consecutive_invalid=exec_parsed["max_consecutive_invalid"],
        max_slot_failures=exec_parsed["max_slot_failures"],
        trajectory_store=trajectory_store,
        inheritance_audit=inheritance_audit,
        cli_overrides=overrides if (overrides is not None and not overrides.is_empty()) else None,
        filter_remaining_audit=filter_remaining_audit,
        task_filter=task_filter,
    )
