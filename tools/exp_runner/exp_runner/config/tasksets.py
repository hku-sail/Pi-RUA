"""Strategy-dispatched taskset expansion (`pinned_task_dirs`, `seed_grid`, `libero_suite`, `calvin_chain`)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from .io import _strict_int, file_hash, validate_unit_key

TasksetExpander = Callable[[Path, dict[str, Any]], list[dict[str, Any]]]


def _resolve_task_asset_path(root: Path, raw_path: str) -> Path:
    """Resolve a task asset path (e.g. pinned ``task_dir`` or CALVIN ``chain_file``).

    Checks ``root / raw_path`` first (allowing workspace overrides), then falls back to the
    installed ``pi_rua`` package when ``raw_path`` points under ``src/pi_rua/`` or ``pi_rua/``
    so isolated workspaces and wheel installs resolve packaged environment assets seamlessly.
    """
    p = Path(str(raw_path))
    if p.is_absolute():
        return p.resolve()
    candidate = (root / p).resolve()
    if candidate.exists():
        return candidate
    rel_posix = p.as_posix()
    for prefix in ("src/pi_rua/", "pi_rua/"):
        if rel_posix.startswith(prefix):
            import pi_rua

            pkg_candidate = (Path(pi_rua.__file__).resolve().parent / rel_posix[len(prefix) :]).resolve()
            if pkg_candidate.exists():
                return pkg_candidate
    return candidate


def _resolve_default_seeds(taskset_cfg: dict[str, Any], defaults: dict[str, Any]) -> Any:
    if "seeds" in defaults:
        return defaults["seeds"]
    if "seeds" in taskset_cfg:
        return taskset_cfg["seeds"]
    return [defaults.get("seed", 0)]


def _resolve_int_list(
    task: dict[str, Any],
    *,
    plural_key: str,
    singular_key: str,
    default_values: Any,
    label: str,
    item_label: str,
) -> list[int]:
    if plural_key in task:
        raw = task[plural_key]
    elif singular_key in task:
        raw = [task[singular_key]]
    else:
        raw = default_values
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{label} {plural_key} must be a non-empty list")
    return [_strict_int(x, item_label, minimum=0) for x in raw]


def _expand_pinned_task_dirs(root: Path, taskset_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    for t in taskset_cfg["tasks"]:
        tdir = _resolve_task_asset_path(root, t["task_dir"])
        task_md = tdir / "task.md"
        if not task_md.is_file():
            raise FileNotFoundError(f"Missing pinned task.md: {task_md}")
        actual_sha = file_hash(task_md)
        if t.get("task_sha256") and actual_sha != t["task_sha256"]:
            raise ValueError(f"Task SHA256 drift for {t['id']}: expected {t['task_sha256']}, got {actual_sha}")
        if t.get("init_state_sha256"):
            spec = yaml.safe_load(task_md.read_text().split("---", 2)[1])["robouse"]
            init_sha = hashlib.sha256(json.dumps(spec["init_state"], separators=(",", ":")).encode()).hexdigest()
            if init_sha != t["init_state_sha256"]:
                raise ValueError(f"Initial state SHA256 drift for {t['id']}")
        seed_val = _strict_int(t.get("seed", 0), f"task[{t['id']}].seed", minimum=0)
        max_steps_val = (
            _strict_int(t["max_steps"], f"task[{t['id']}].max_steps", minimum=1)
            if t.get("max_steps") is not None
            else None
        )
        settle_steps_val = (
            _strict_int(t["settle_steps"], f"task[{t['id']}].settle_steps", minimum=0)
            if t.get("settle_steps") is not None
            else None
        )
        units.append(
            {
                "unit_key": t["id"],
                "id": t["id"],
                "suite": t.get("suite", "default"),
                "name": t.get("name", t["id"]),
                "task_dir": str(tdir),
                "task_sha256": actual_sha,
                "init_state_sha256": t.get("init_state_sha256"),
                "seed": seed_val,
                "max_steps": max_steps_val,
                "settle_steps": settle_steps_val,
            }
        )
    return units


def _expand_seed_grid(root: Path, taskset_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    default_seeds = taskset_cfg.get("seeds", [0])
    if not isinstance(default_seeds, list) or not default_seeds:
        raise ValueError(f"Taskset {taskset_cfg.get('name')} seeds must be a non-empty list")

    units: list[dict[str, Any]] = []
    for t in taskset_cfg["tasks"]:
        seeds = t.get("seeds", default_seeds)
        if not isinstance(seeds, list) or not seeds:
            raise ValueError(f"Task {t.get('id')} seeds must be a non-empty list")
        max_steps_val = (
            _strict_int(t["max_steps"], f"task[{t['id']}].max_steps", minimum=1)
            if t.get("max_steps") is not None
            else None
        )
        tdir = _resolve_task_asset_path(root, t["task_dir"]) if t.get("task_dir") else None
        task_sha = file_hash(tdir / "task.md") if (tdir is not None and (tdir / "task.md").is_file()) else None
        for seed in seeds:
            seed_val = _strict_int(seed, f"task[{t['id']}].seeds[]", minimum=0)
            unit_key = f"{t['id']}_s{seed_val:02d}" if len(seeds) > 1 else t["id"]
            entry: dict[str, Any] = {
                "unit_key": unit_key,
                "id": t["id"],
                "suite": t.get("suite", "default"),
                "name": t.get("name", t["id"]),
                "seed": seed_val,
                "max_steps": max_steps_val,
            }
            for extra_key, extra_val in t.items():
                if extra_key in entry or extra_key in ("seeds", "task_dir", "task_sha256"):
                    continue
                if extra_val is not None and isinstance(extra_val, (str, int, float, bool)):
                    entry[extra_key] = extra_val
            if tdir is not None:
                entry["task_dir"] = str(tdir)
                if task_sha is not None:
                    entry["task_sha256"] = task_sha
            units.append(entry)
    return units


def _expand_libero_task(
    idx_t: int,
    t: dict[str, Any],
    *,
    default_suite: Any,
    default_inits: Any,
    default_seeds: Any,
    default_settle: Any,
    default_max_steps: Any,
) -> list[dict[str, Any]]:
    suite_val = t.get("suite") or default_suite
    if not isinstance(suite_val, str) or not suite_val.strip():
        raise ValueError(f"libero_suite task[{idx_t}] requires a non-empty 'suite'")
    suite_val = suite_val.strip()

    raw_task = t.get("task") if "task" in t else t.get("id")
    if raw_task is None or isinstance(raw_task, bool) or not str(raw_task).strip():
        raise ValueError(f"libero_suite task[{idx_t}] requires 'task' (index or official task name)")
    task_str = str(raw_task).strip()

    init_list = _resolve_int_list(
        t,
        plural_key="init_state_indices",
        singular_key="init_state_index",
        default_values=default_inits,
        label=f"libero_suite task[{task_str}]",
        item_label=f"task[{task_str}].init_state_index",
    )
    seed_list = _resolve_int_list(
        t,
        plural_key="seeds",
        singular_key="seed",
        default_values=default_seeds,
        label=f"libero_suite task[{task_str}]",
        item_label=f"task[{task_str}].seed",
    )

    raw_settle = t.get("settle_steps", default_settle)
    settle_val = _strict_int(raw_settle, f"task[{task_str}].settle_steps", minimum=1) if raw_settle is not None else None
    raw_max = t.get("max_steps", default_max_steps)
    max_steps_val = _strict_int(raw_max, f"task[{task_str}].max_steps", minimum=1) if raw_max is not None else None

    explicit_key = t.get("unit_key") or (t.get("id") if "task" in t and t.get("id") else None)
    base_key = str(explicit_key) if explicit_key else f"{suite_val}_t{task_str}"

    units: list[dict[str, Any]] = []
    for init_idx in init_list:
        for seed_val in seed_list:
            uk = base_key
            if len(init_list) > 1 or not explicit_key:
                uk = f"{uk}_i{init_idx:02d}"
            if len(seed_list) > 1:
                uk = f"{uk}_s{seed_val:02d}"
            entry: dict[str, Any] = {
                "unit_key": uk,
                "id": task_str,
                "suite": suite_val,
                "name": str(t.get("name") or f"{suite_val}:{task_str}"),
                "init_state_index": init_idx,
                "seed": seed_val,
                "settle_steps": settle_val,
                "max_steps": max_steps_val,
            }
            if t.get("perturbation_axis"):
                entry["perturbation_axis"] = str(t["perturbation_axis"])
            units.append(entry)
    return units


def _expand_libero_suite(root: Path, taskset_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    del root
    defaults = taskset_cfg.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError(f"Taskset {taskset_cfg.get('name')} defaults must be a mapping")
    default_suite = defaults.get("suite") or taskset_cfg.get("suite")
    default_inits = defaults.get("init_state_indices")
    if default_inits is None:
        default_inits = [defaults.get("init_state_index", 0)]
    default_seeds = _resolve_default_seeds(taskset_cfg, defaults)
    default_settle = defaults.get("settle_steps")
    default_max_steps = defaults.get("max_steps")

    units: list[dict[str, Any]] = []
    for idx_t, t in enumerate(taskset_cfg["tasks"]):
        units.extend(
            _expand_libero_task(
                idx_t,
                t,
                default_suite=default_suite,
                default_inits=default_inits,
                default_seeds=default_seeds,
                default_settle=default_settle,
                default_max_steps=default_max_steps,
            )
        )
    return units


def _expand_calvin_chain(root: Path, taskset_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = taskset_cfg.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError(f"Taskset {taskset_cfg.get('name')} defaults must be a mapping")
    default_chain_file = defaults.get("chain_file") or taskset_cfg.get("chain_file")
    default_advance_mode = str(defaults.get("advance_mode", "agent_finish"))
    default_subtask_max = _strict_int(defaults.get("subtask_max_steps", 360), "defaults.subtask_max_steps", minimum=1)
    default_seeds = _resolve_default_seeds(taskset_cfg, defaults)

    units: list[dict[str, Any]] = []
    for idx_t, t in enumerate(taskset_cfg["tasks"]):
        raw_cf = t.get("chain_file") or default_chain_file
        if not raw_cf:
            raise ValueError(f"calvin_chain task[{idx_t}] requires 'chain_file'")
        cf_path = _resolve_task_asset_path(root, str(raw_cf))
        if not cf_path.is_file():
            raise FileNotFoundError(f"Missing CALVIN chain_file: {cf_path}")

        chain_index = _strict_int(t.get("chain_index", idx_t), f"task[{idx_t}].chain_index", minimum=0)
        advance_mode = str(t.get("advance_mode", default_advance_mode))
        if advance_mode not in {"agent_finish", "step_oracle"}:
            raise ValueError(f"Unsupported CALVIN advance_mode {advance_mode!r}")
        subtask_max = _strict_int(
            t.get("subtask_max_steps", default_subtask_max), f"task[{idx_t}].subtask_max_steps", minimum=1
        )
        seed_list = _resolve_int_list(
            t,
            plural_key="seeds",
            singular_key="seed",
            default_values=default_seeds,
            label=f"calvin_chain task[{idx_t}]",
            item_label=f"task[{idx_t}].seed",
        )
        base_id = str(t.get("id") or f"calvin_chain_{chain_index:03d}")
        for seed_val in seed_list:
            uk = f"{base_id}_s{seed_val:02d}" if len(seed_list) > 1 else base_id
            units.append(
                {
                    "unit_key": uk,
                    "id": base_id,
                    "suite": str(t.get("suite") or "calvin_lh_mtlc"),
                    "name": str(t.get("name") or base_id),
                    "chain_file": str(cf_path),
                    "chain_index": chain_index,
                    "advance_mode": advance_mode,
                    "subtask_max_steps": subtask_max,
                    "seed": seed_val,
                    "max_steps": subtask_max * 5,
                }
            )
    return units


_TASKSET_EXPANDERS: dict[str, TasksetExpander] = {
    "pinned_task_dirs": _expand_pinned_task_dirs,
    "seed_grid": _expand_seed_grid,
    "libero_suite": _expand_libero_suite,
    "calvin_chain": _expand_calvin_chain,
}


def expand_units(root: Path, taskset_cfg: dict[str, Any], repeats: int) -> list[dict[str, Any]]:
    """Expand taskset (pinned_task_dirs, seed_grid, libero_suite, or calvin_chain) into validated ordered units."""
    _strict_int(repeats, "repeats", minimum=1)
    mode = taskset_cfg.get("mode", "seed_grid")
    tasks = taskset_cfg.get("tasks", [])
    if not tasks:
        raise ValueError(f"Taskset {taskset_cfg.get('name')} has no tasks")

    expander = _TASKSET_EXPANDERS.get(str(mode))
    if expander is None:
        raise ValueError(f"Unsupported taskset mode: {mode!r}")

    base_units = expander(root, taskset_cfg)

    seen_keys: set[str] = set()
    for unit in base_units:
        uk = validate_unit_key(str(unit["unit_key"]))
        if uk in seen_keys:
            raise ValueError(f"Duplicate unit_key in taskset {taskset_cfg.get('name')!r}: {uk!r}")
        seen_keys.add(uk)
        unit["unit_key"] = uk

    return base_units
