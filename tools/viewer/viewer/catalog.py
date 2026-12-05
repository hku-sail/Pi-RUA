"""Unified RunCatalogService, metadata persistence, config/log/recipe inspection, and comparison engine."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from exp_runner.archive import locate_attempt_artifact_root
from exp_runner.batch import is_dynamic_worklist_run
from exp_runner.compare import EpisodeRecord, RunDataset, build_comparison, load_run_dataset
from exp_runner.fs_lock import ByteFsAdvisoryLock
from exp_runner.metrics import infer_context_window, normalize_pricing, summarize
from exp_runner.run_store.projector import RunSnapshot, project_dynamic_run
from exp_runner.utils import batch_id, read_json, redact
from exp_runner.worklist import parse_attempt_number
from fastapi import HTTPException

from pi_rua.runtime.artifacts.atomic import write_json_atomic

from .media import MediaReaderPool, safe_json_dumps
from .state import (
    BoundedLRUCache,
    PathContainmentGuard,
    compute_allowed_registered_roots,
    load_contained_registered_paths,
    safe_contained_file,
)
from .study_builder import (
    discover_workdir_episodes,
    is_dynamic_worklist,
    is_traj_store_source,
    is_work_dir,
    read_json_safe,
    sanitize_id,
    sort_attempt_names_numeric,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

RunSourceKind = Literal["work_dir", "parquet_store", "atif_store", "atif_dir", "raw_session"]

ACTIVE_STATES = ("running", "deploying", "archiving", "retry_wait", "draining")
_RUNNING_STATES = frozenset({"running", "draining", "starting", "queued"})
_ACTIVE_EPISODE_STATES = frozenset(
    {"running", "starting", "deploying", "archiving", "retry_wait", "draining", "reserved"}
)
_SKIP_SUBDIRS = frozenset({"comparisons", "context_memory", "preflights", "node_modules"})
_RUN_MARKERS = ("experiment.json", "manifest.json", "summary.json", "worklist_state.json")
_TS_NAME_RE = re.compile(r"(?:^|_)(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})Z$", re.IGNORECASE)
_STALE_RUNNING_S = 6 * 3600

SECRET_KEY_RE = re.compile(
    r"(?i)(api[_-]?key|access[_-]?key|private[_-]?key|(?:api|access|refresh|auth|bearer|hf|github|session)[_-]?token|password|secret|authorization|cookie)"
)
SECRET_TEXT_RE = re.compile(
    r"""(?ix)(\b(?:api[_-]?key|access[_-]?key|private[_-]?key|(?:api|access|refresh|auth|bearer|hf|github|session)[_-]?token|password|secret|authorization|cookie)["']?\s*[:=]\s*)(?:"[^"]*"|'[^']*'|[^\s,;}]+)"""
)

_META_LOCK = threading.RLock()
_SUMMARY_CACHE: BoundedLRUCache[tuple[str, float, bool], dict[str, Any]] = BoundedLRUCache(maxsize=256)


# ---------------------------------------------------------------------------
# Sanitization helpers
# ---------------------------------------------------------------------------
def sanitize_text(text: str) -> str:
    clean = redact(text)
    if not isinstance(clean, str):
        clean = str(clean)
    return SECRET_TEXT_RE.sub(r"\1[redacted]", clean)


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: "[redacted]" if SECRET_KEY_RE.search(str(k)) else sanitize_obj(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    if isinstance(obj, str):
        return sanitize_text(obj)
    return obj


def _public_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = sanitize_text(value)
    return text.strip()[:3000] or None


# ---------------------------------------------------------------------------
# Workspace runtime config & authoritative metadata store
# ---------------------------------------------------------------------------
def _resolve_workspace_runtime_config(ws: Path, *, reject_symlink: bool = False) -> Path | None:
    """Resolve configs/runtime.local.yaml falling back to configs/runtime.example.yaml."""
    for name in ("runtime.local.yaml", "runtime.example.yaml"):
        cand = ws / "configs" / name
        if cand.exists() or cand.is_symlink():
            if reject_symlink and cand.is_symlink():
                return None
            if cand.is_file():
                return cand
    return None


def _resolve_workspace_work_dirs(workspace: Path) -> Path:
    """Resolve the authoritative work_dirs directory for a workspace (honoring runtime.local.yaml)."""
    ws = workspace.resolve()
    rt_file = _resolve_workspace_runtime_config(ws)
    if rt_file is not None:
        try:
            rt = yaml.safe_load(rt_file.read_text(encoding="utf-8")) or {}
            wd = rt.get("work_dirs") if isinstance(rt, dict) else None
            if isinstance(wd, str) and wd.strip():
                cand = Path(wd).expanduser()
                if not cand.is_absolute():
                    cand = ws / cand
                return cand.resolve()
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", rt_file, exc)
    return (ws / "work_dirs").resolve()


def _resolve_workspace_watch_roots(workspace: Path) -> list[Path]:
    """Resolve work_dirs roots for a workspace (configured work_dirs + default workspace/work_dirs)."""
    ws = workspace.resolve()
    roots: list[Path] = []
    primary_wd = _resolve_workspace_work_dirs(ws)
    roots.append(primary_wd)
    default_wd = (ws / "work_dirs").resolve()
    if default_wd not in roots:
        roots.append(default_wd)
    return roots


def _resolve_workspace_allowed_roots(workspace: Path) -> list[Path]:
    """Read optional viewer.allowed_roots whitelist from configs/runtime.local.yaml or runtime.example.yaml."""
    ws = workspace.resolve()
    rt_file = _resolve_workspace_runtime_config(ws, reject_symlink=True)
    if rt_file is None:
        return []
    out: list[Path] = []
    try:
        rt = yaml.safe_load(rt_file.read_text(encoding="utf-8")) or {}
        viewer_cfg = rt.get("viewer") if isinstance(rt, dict) else None
        raw_allowed = viewer_cfg.get("allowed_roots") if isinstance(viewer_cfg, dict) else None
        if isinstance(raw_allowed, list):
            for entry in raw_allowed:
                if isinstance(entry, str) and entry.strip():
                    cand = Path(entry.strip()).expanduser()
                    if not cand.is_absolute():
                        cand = ws / cand
                    out.append(cand.resolve())
    except Exception as exc:
        logger.warning("Failed to parse viewer.allowed_roots from %s: %s", rt_file, exc)
    return out


def resolve_metadata_store_path(
    workspace: Path | None,
    watch_roots: Sequence[Path],
    batches: dict[str, Path],
) -> Path | None:
    """Resolve the single authoritative registry_tags.json path (honoring runtime.local.yaml)."""
    if workspace is not None:
        return (_resolve_workspace_work_dirs(workspace) / "registry_tags.json").resolve()
    if watch_roots:
        return (Path(watch_roots[0]).resolve() / "registry_tags.json").resolve()
    if batches:
        first = next(iter(batches.values()))
        return (first.parent / ".rua_dashboard_meta.json").resolve()
    return None


def load_hub_metadata(store_path: Path | None) -> dict[str, dict[str, Any]]:
    if not store_path or not store_path.is_file():
        return {}
    with _META_LOCK:
        raw = read_json(store_path)
        return raw if isinstance(raw, dict) else {}


def _validate_meta_inputs(
    tag: Any,
    note: Any,
    pinned: Any,
    archived_ui: Any,
) -> None:
    if tag is not None and not isinstance(tag, str):
        raise ValueError("tag must be a string")
    if note is not None and not isinstance(note, str):
        raise ValueError("note must be a string")
    if pinned is not None and not isinstance(pinned, bool):
        raise ValueError("pinned must be a boolean")
    if archived_ui is not None and not isinstance(archived_ui, bool):
        raise ValueError("archived_ui must be a boolean")


def update_hub_metadata(
    store_path: Path | None,
    run_name: str,
    *,
    tag: str | None = None,
    note: str | None = None,
    pinned: bool | None = None,
    archived_ui: bool | None = None,
    run_path: Path | None = None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Concurrently update registry_tags.json under ByteFsAdvisoryLock + fsynced atomic write."""
    if not store_path:
        raise ValueError("Metadata store path is unavailable")
    _validate_meta_inputs(tag, note, pinned, archived_ui)

    lock_file = store_path.with_name(f"{store_path.name}.lock")
    with _META_LOCK:
        store_path.parent.mkdir(parents=True, exist_ok=True)
        with ByteFsAdvisoryLock(lock_file, mode="exclusive", timeout_s=30.0):
            raw = read_json(store_path) if store_path.is_file() else {}
            store: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
            entry = dict(store.get(run_name) or {})
            if tag is not None:
                cleaned_tag = tag.strip()[:48]
                if cleaned_tag:
                    entry["tag"] = cleaned_tag
                else:
                    entry.pop("tag", None)
            if note is not None:
                cleaned_note = note.strip()[:1000]
                if cleaned_note:
                    entry["note"] = cleaned_note
                else:
                    entry.pop("note", None)
            if pinned is not None:
                entry["pinned"] = bool(pinned)
            if archived_ui is not None:
                entry["archived_ui"] = bool(archived_ui)
            if run_path is not None and workspace is not None:
                wd = _resolve_workspace_work_dirs(workspace)
                try:
                    if not run_path.resolve().is_relative_to(wd):
                        entry["path"] = str(run_path.resolve())
                except OSError:
                    pass
            entry["updated_at"] = datetime.now(UTC).isoformat()
            store[run_name] = entry
            write_json_atomic(
                store_path,
                store,
                indent=2,
                ensure_ascii=False,
                trailing_newline=True,
                fsync=True,
            )
            return entry


# ---------------------------------------------------------------------------
# Discovery & lightweight status/stats probes (delegating dynamic state to project_dynamic_run)
# ---------------------------------------------------------------------------
def _is_batch_dir(path: Path) -> bool:
    return path.is_dir() and ((path / "experiment.json").is_file() or (path / "manifest.json").is_file())


def _is_run_or_store_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if any((path / m).is_file() for m in _RUN_MARKERS):
        return True
    return is_traj_store_source(path)


def _discover_watched_run_dirs(
    watch_roots: Sequence[Path],
    *,
    allowed_roots: Sequence[Path] | None = None,
) -> list[Path]:
    """Discover experiment/run directories under watch roots plus contained registered_paths.json."""
    seen: set[Path] = set()
    found: list[Path] = []
    effective_allowed = (
        tuple(allowed_roots)
        if allowed_roots is not None
        else compute_allowed_registered_roots(watch_roots)
    )

    def add(cand: Path) -> None:
        try:
            resolved = cand.resolve()
        except OSError:
            return
        if resolved in seen or not _is_batch_dir(resolved):
            return
        seen.add(resolved)
        found.append(resolved)

    for root in watch_roots:
        if not root.is_dir():
            continue
        if _is_batch_dir(root):
            add(root)
            continue
        for cand in load_contained_registered_paths(root / "registered_paths.json", effective_allowed):
            add(cand)
        _scan_dir_two_levels(root, add, predicate=_is_batch_dir)
    return found


def _scan_dir_two_levels(
    root: Path,
    add_fn: Callable[[Path], None],
    *,
    predicate: Callable[[Path], bool],
    skip_subdirs: frozenset[str] = frozenset(),
) -> None:
    try:
        children = sorted(root.iterdir())
    except OSError:
        return
    for child in children:
        if not child.is_dir() or child.is_symlink() or child.name.startswith(".") or child.name in skip_subdirs:
            continue
        if predicate(child):
            add_fn(child)
            continue
        try:
            subs = sorted(child.iterdir())
        except OSError:
            continue
        for sub in subs:
            if sub.is_dir() and not sub.is_symlink() and not sub.name.startswith(".") and predicate(sub):
                add_fn(sub)


def _project_dynamic_snapshot(path: Path, manifest: dict[str, Any]) -> RunSnapshot | None:
    if not manifest or not isinstance(manifest.get("jobs"), list):
        return None
    return project_dynamic_run(
        path,
        manifest=manifest,
        liveness="local_host",
        trust_consistent_views=True,
    )


def _latest_mtime_for_files(path: Path, rel_names: Sequence[str], initial: float) -> float:
    mtime = initial
    for rel_name in rel_names:
        try:
            f = path / rel_name
            if f.is_file():
                mtime = max(mtime, f.stat().st_mtime)
        except OSError:
            pass
    return mtime


def _latest_dynamic_episode_mtime(path: Path, initial: float) -> float:
    mtime = initial
    episodes_dir = path / "episodes"
    if not episodes_dir.is_dir():
        return mtime
    for meta_file in episodes_dir.glob("*/attempt_*/*.json"):
        if meta_file.name in ("status.json", "outcome.json", "archive_commit.json"):
            try:
                mtime = max(mtime, meta_file.stat().st_mtime)
            except OSError:
                pass
    return mtime


def _probe_worker_status(worker_dirs: Sequence[Path], mtime: float) -> tuple[str | None, float, bool]:
    any_done = False
    for wdir in worker_dirs:
        if not wdir.is_dir():
            continue
        w_idx = read_json(wdir / "live_index.json")
        if w_idx.get("state") in ACTIVE_STATES:
            try:
                mtime = max(mtime, wdir.stat().st_mtime)
            except OSError:
                pass
            return str(w_idx["state"]), mtime, any_done
        episodes_dir = wdir / "episodes"
        if not episodes_dir.is_dir():
            continue
        for status_file in episodes_dir.glob("*/attempt_*/status.json"):
            st = read_json(status_file)
            s = st.get("state")
            try:
                mtime = max(mtime, status_file.stat().st_mtime)
            except OSError:
                pass
            if s in ACTIVE_STATES:
                return str(s), mtime, any_done
            if s == "completed":
                any_done = True
    return None, mtime, any_done


def _resolve_worker_dirs(path: Path, exp: dict[str, Any]) -> list[Path]:
    workers = exp.get("workers") if isinstance(exp, dict) else None
    if not isinstance(workers, list) or not workers:
        return []
    out: list[Path] = []
    for worker in workers:
        if not isinstance(worker, dict):
            continue
        raw_dir = str(worker.get("directory") or "")
        if not raw_dir:
            continue
        wdir = Path(raw_dir)
        if not wdir.is_dir():
            wdir = path / wdir.name
        if wdir.is_dir():
            out.append(wdir)
    return out


def _quick_batch_status(path: Path) -> tuple[str, float]:
    """Fast non-invasive state & freshness probe for /api/batches (dynamic_worklist-safe)."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0

    mtime = _latest_mtime_for_files(
        path,
        (
            "worklist_state.json",
            "live_index.json",
            "run_control.json",
            "exit_codes.json",
            "summary.json",
            "reports/summary.json",
            "verified_results.json",
            "infrastructure_retries.jsonl",
        ),
        mtime,
    )

    manifest = read_json(path / "manifest.json")
    exp = read_json(path / "experiment.json")
    index = read_json(path / "live_index.json")

    if is_dynamic_worklist_run(exp, manifest):
        mtime = _latest_dynamic_episode_mtime(path, mtime)
        try:
            snap = _project_dynamic_snapshot(path, manifest)
            return (str(snap.run_state) if snap is not None else "unknown"), mtime
        except Exception:
            return "stale", mtime

    if (path / "exit_codes.json").is_file():
        return "finished", mtime
    if index.get("state"):
        return str(index["state"]), mtime

    worker_dirs = _resolve_worker_dirs(path, exp)
    if worker_dirs:
        active_state, mtime, any_done = _probe_worker_status(worker_dirs, mtime)
        if active_state is not None:
            return active_state, mtime
        if any_done:
            return "running", mtime
        return "prepared", mtime

    active_state, mtime, _ = _probe_worker_status([path], mtime)
    if active_state is not None:
        return active_state, mtime
    return "prepared", mtime


def _empty_quick_stats() -> dict[str, Any]:
    return {
        "planned": 0,
        "valid": 0,
        "success": 0,
        "failure": 0,
        "invalid": 0,
        "running_tasks": 0,
        "total_tokens": None,
        "input_tokens": None,
        "output_tokens": None,
        "cached_tokens": None,
        "cache_write_tokens": None,
        "cache_hit_ratio": None,
        "context_peak": None,
    }


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _apply_usage_stats(stats: dict[str, Any], summary: dict[str, Any]) -> None:
    usage = _as_dict(summary.get("usage"))
    stats["total_tokens"] = usage.get("total_tokens")
    stats["input_tokens"] = usage.get("input_tokens")
    stats["output_tokens"] = usage.get("output_tokens")
    stats["cached_tokens"] = usage.get("cached_tokens")
    stats["cache_write_tokens"] = usage.get("cache_write_tokens")
    stats["context_peak"] = usage.get("context_peak")
    if stats["input_tokens"] and stats["cached_tokens"] is not None:
        stats["cache_hit_ratio"] = stats["cached_tokens"] / stats["input_tokens"]


def _dynamic_quick_stats(
    path: Path,
    man: dict[str, Any],
    summary: dict[str, Any],
    state: str,
    cache_key: tuple[str, float, bool],
) -> dict[str, Any]:
    stats = _empty_quick_stats()
    snap = _project_dynamic_snapshot(path, man)
    if snap is not None:
        c = snap.counts
        stats["planned"] = c.planned_jobs
        stats["valid"] = c.valid_jobs
        stats["success"] = c.success_jobs
        stats["failure"] = c.task_failure_jobs
        stats["invalid"] = c.terminal_invalid_jobs
        stats["running_tasks"] = c.running_jobs + c.retry_wait_jobs
        stats["archive_pending"] = c.archive_pending
        summary_matches = (
            isinstance(summary, dict)
            and bool(summary)
            and (
                snap.revision is None
                or summary.get("revision") is None
                or (
                    summary.get("revision") == snap.revision
                    and (
                        summary.get("run_generation") is None
                        or summary.get("run_generation") == snap.run_generation
                    )
                )
            )
        )
        if summary_matches:
            _apply_usage_stats(stats, summary)
    elif isinstance(man.get("jobs"), list):
        stats["planned"] = len(man["jobs"])
    stats["pass_rate"] = (stats["success"] / stats["valid"]) if stats["valid"] > 0 else None
    if state == "completed" and int(stats.get("archive_pending", 0)) == 0:
        _SUMMARY_CACHE.put(cache_key, dict(stats))
    return stats


def _accumulate_worker_disk_stats(path: Path, exp: dict[str, Any], stats: dict[str, Any]) -> None:
    worker_dirs = _resolve_worker_dirs(path, exp) or [path]
    for wd in worker_dirs:
        wman = read_json(wd / "manifest.json")
        jobs = wman.get("jobs") if isinstance(wman, dict) else None
        if not isinstance(jobs, list):
            continue
        stats["planned"] += len(jobs)
        for job in jobs:
            if not isinstance(job, dict) or not job.get("id"):
                continue
            attempts = sorted(
                (wd / "episodes" / str(job["id"])).glob("attempt_*"),
                key=lambda p: (parse_attempt_number(p.name), p.name),
            )
            if not attempts:
                continue
            st = read_json(attempts[-1] / "status.json")
            s = st.get("state")
            cls = st.get("classification")
            native = st.get("native_result") or {}
            if s in ACTIVE_STATES:
                stats["running_tasks"] += 1
            elif s == "completed":
                if cls == "invalid" or native.get("accepted") is False:
                    stats["invalid"] += 1
                elif cls == "success" or native.get("task_success") is True:
                    stats["valid"] += 1
                    stats["success"] += 1
                elif cls == "task_failure" or native.get("task_success") is False:
                    stats["valid"] += 1
                    stats["failure"] += 1


def _quick_stats_from_disk(
    path: Path,
    state: str,
    mtime: float,
    *,
    include_verified: bool = True,
) -> dict[str, Any]:
    """Read summary stats quickly from projected dynamic state, summary.json, or status files."""
    cache_key = (str(path), mtime, include_verified)
    if state in ("finished", "completed"):
        cached = _SUMMARY_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    exp = read_json(path / "experiment.json")
    man = read_json(path / "manifest.json")
    summary = read_json(path / "summary.json") or read_json(path / "reports" / "summary.json")

    if is_dynamic_worklist_run(exp, man):
        return _dynamic_quick_stats(path, man, summary, state, cache_key)

    stats = _empty_quick_stats()
    if summary and isinstance(summary, dict) and "planned" in summary:
        stats["planned"] = int(summary.get("planned") or 0)
        stats["valid"] = int(summary.get("valid") or 0)
        stats["success"] = int(summary.get("success") or 0)
        stats["invalid"] = int(summary.get("invalid") or 0)
        stats["failure"] = max(0, stats["valid"] - stats["success"])
        stats["running_tasks"] = int(summary.get("running") or 0)
        _apply_usage_stats(stats, summary)
    else:
        _accumulate_worker_disk_stats(path, exp, stats)

    verified = read_json(path / "verified_results.json") if include_verified else None
    if include_verified and isinstance(verified, dict) and isinstance(verified.get("episodes"), list) and verified["episodes"]:
        eps = verified["episodes"]
        v_succ = sum(1 for e in eps if e.get("verdict") == "success")
        v_fail = sum(1 for e in eps if e.get("verdict") == "task_failure")
        v_inv = sum(1 for e in eps if e.get("verdict") not in ("success", "task_failure"))
        if v_succ + v_fail > 0:
            stats["planned"] = max(stats["planned"], len(eps))
            stats["success"] = v_succ
            stats["failure"] = v_fail
            stats["valid"] = v_succ + v_fail
            stats["invalid"] = v_inv

    stats["pass_rate"] = (stats["success"] / stats["valid"]) if stats["valid"] > 0 else None
    if state == "finished":
        _SUMMARY_CACHE.put(cache_key, dict(stats))
    return stats


def _extract_benchmark_and_protocol(
    path: Path,
    manifest: dict[str, Any],
    experiment: dict[str, Any],
) -> tuple[str, str | None]:
    raw_bench = experiment.get("benchmark") or manifest.get("benchmark")
    if isinstance(raw_bench, dict):
        bench = str(raw_bench.get("name") or "")
    elif isinstance(raw_bench, str):
        bench = raw_bench
    else:
        bench = ""
    if not bench:
        parent_name = path.parent.name
        known = ("libero", "maniskill", "robotwin", "calvin", "robocasa")
        if parent_name in known:
            bench = parent_name
        else:
            lowered = path.name.lower()
            bench = next((k for k in known if k in lowered), "eval")

    baseline = experiment.get("baseline") or manifest.get("baseline") or experiment.get("protocol")
    if isinstance(baseline, dict):
        proto = baseline.get("name")
    elif isinstance(baseline, str):
        proto = baseline
    else:
        proto = None
    return bench, proto


def _extract_taskset(manifest: dict[str, Any], experiment: dict[str, Any]) -> str | None:
    for raw in (experiment.get("taskset"), manifest.get("taskset")):
        if isinstance(raw, dict):
            raw = raw.get("name") or raw.get("id")
        if raw is not None:
            text = str(raw).strip()
            if text:
                return text
    return None


def has_batch_logs(path: Path) -> bool:
    """Cheap O(1) stat check indicating whether logs are likely available for lazy loading."""
    return any((path / name).exists() for name in ("background.log", "runner.log", "logs", "slots", "episodes"))


def enrich_batch_card(
    base_item: dict[str, Any],
    path: Path,
    manifest: dict[str, Any],
    experiment: dict[str, Any],
    meta_map: dict[str, dict[str, Any]],
    *,
    cached_payload: dict[str, Any] | None = None,
    include_verified: bool = True,
) -> dict[str, Any]:
    bench, proto = _extract_benchmark_and_protocol(path, manifest, experiment)
    taskset = _extract_taskset(manifest, experiment)
    raw_model = manifest.get("model") or experiment.get("model")
    model_dict = raw_model if isinstance(raw_model, dict) else {"model": raw_model}
    model_name = model_dict.get("model")
    ctx_window = infer_context_window(model_name, model_dict.get("context_window"))
    pricing = normalize_pricing(model_dict.get("pricing"))

    concurrency = experiment.get("concurrency")
    if concurrency is None:
        wc = _as_dict(manifest.get("worklist_config"))
        concurrency = wc.get("concurrency")
    if concurrency is None:
        workers = experiment.get("workers")
        concurrency = len(workers) if isinstance(workers, list) and workers else 1

    scheduler = experiment.get("scheduler") or manifest.get("scheduler")

    if cached_payload:
        stats = _stats_from_cached_payload(cached_payload)
    else:
        stats = _quick_stats_from_disk(
            path,
            base_item["state"],
            float(base_item.get("updated_at") or 0.0),
            include_verified=include_verified,
        )

    meta = meta_map.get(path.name) or {}
    default_tag = "pilot" if "pilot" in path.name.lower() else ("official" if stats["valid"] > 0 else base_item["state"])
    has_config = any((path / f).is_file() for f in ("resolved_config.yaml", "experiment.json", "manifest.json"))

    return {
        **base_item,
        "benchmark": bench,
        "protocol": proto,
        "taskset": taskset,
        "scheduler": scheduler,
        "concurrency": concurrency,
        "context_window": ctx_window,
        "pricing": pricing,
        **stats,
        "tag": meta.get("tag") or default_tag,
        "note": meta.get("note") or experiment.get("description") or "",
        "pinned": bool(meta.get("pinned", False)),
        "archived_ui": bool(meta.get("archived_ui", False)),
        "path": str(path),
        "has_config": has_config,
        "has_logs": has_batch_logs(path),
    }


def _stats_from_cached_payload(cached_payload: dict[str, Any]) -> dict[str, Any]:
    runs = cached_payload.get("runs") or []
    m = cached_payload.get("metrics") or {}
    succ = sum(
        1 for r in runs if r.get("state") == "completed" and r.get("accepted") is not False and r.get("success") is True
    )
    fail = sum(
        1 for r in runs if r.get("state") == "completed" and r.get("accepted") is not False and r.get("success") is False
    )
    inv = sum(1 for r in runs if r.get("accepted") is False or r.get("classification") == "invalid")
    running_t = sum(1 for r in runs if r.get("state") in ACTIVE_STATES)
    stats: dict[str, Any] = {
        "planned": len(runs),
        "valid": succ + fail,
        "success": succ,
        "failure": fail,
        "invalid": inv,
        "running_tasks": running_t,
        "pass_rate": (succ / (succ + fail)) if (succ + fail) > 0 else None,
        "total_tokens": m.get("total_tokens"),
        "input_tokens": m.get("input_tokens"),
        "output_tokens": m.get("output_tokens"),
        "cached_tokens": m.get("cached_tokens"),
        "cache_write_tokens": m.get("cache_write_tokens"),
        "cache_hit_ratio": m.get("cache_hit_ratio"),
        "context_peak": m.get("context_peak"),
    }
    if isinstance(cached_payload.get("counts"), dict):
        stats["archive_pending"] = int(cached_payload["counts"].get("archive_pending") or 0)
    return stats


# ---------------------------------------------------------------------------
# State signature, run description, and verified projection
# ---------------------------------------------------------------------------
def _state_signature(payload: dict[str, Any]) -> str:
    """Hash structural batch state while ignoring wall-clock ticks when idle."""
    runs = [
        (
            r.get("task"),
            r.get("job_state"),
            r.get("state"),
            r.get("classification"),
            r.get("archive_pending"),
            r.get("steps"),
            r.get("tool_calls"),
            r.get("error"),
            r.get("metrics"),
            len(r.get("frames", [])),
            len(r.get("telemetry", [])),
            len(r.get("requests", [])),
            r.get("run_id"),
            r.get("agent_message"),
            r.get("native_success"),
            r.get("native_outcome"),
            r.get("native_reason"),
            r.get("attempt_history"),
        )
        for r in payload.get("runs", [])
    ]
    core = {
        "state": payload.get("state"),
        "counts": payload.get("counts"),
        "block_reason": payload.get("block_reason"),
        "reconstructed_from_facts": payload.get("reconstructed_from_facts"),
        "verified_projection": payload.get("verified_projection"),
        "metrics": payload.get("metrics"),
        "tag": payload.get("tag"),
        "note": payload.get("note"),
        "pinned": payload.get("pinned"),
        "archived_ui": payload.get("archived_ui"),
        "runs": runs,
    }
    return hashlib.sha256(safe_json_dumps(core, sort_keys=True).encode()).hexdigest()


def _format_trace_orig_episode(base_id: str, row: dict[str, Any], *, is_dynamic: bool) -> str:
    trace_id = base_id
    if not is_dynamic and len(row.get("attempts", [])) > 1:
        attempt_id = row.get("selected_attempt") or next(
            (a.get("id") for a in reversed(row.get("attempts", [])) if a.get("selected") and a.get("id")),
            None,
        )
        if attempt_id:
            trace_id += "_" + str(attempt_id)
    return re.sub(r"[^A-Za-z0-9_-]", "_", trace_id)


def _describe_run(
    row: dict[str, Any],
    batch: Path,
    collection: MediaReaderPool,
    *,
    is_dynamic: bool = False,
) -> dict[str, Any]:
    """Expose terminal fields and trace identity of the selected replay."""
    run: dict[str, Any] = dict(
        row,
        source_batch_name=batch.name,
        native_success=None,
        native_outcome=None,
        native_reason=None,
        agent_message=None,
        trace_orig_episode=None,
    )
    reader = collection.readers.get(row.get("run_id") or "")
    if reader:
        root = reader.root
        result = read_json(root / "result.json")
        outcome = read_json(root / "native_outcome.json")
        job = next((part for part in root.parents if part.parent.name == "episodes"), None)
        if job:
            run["trace_orig_episode"] = _format_trace_orig_episode(job.name, row, is_dynamic=is_dynamic)
        run.update(
            native_success=outcome.get("task_success") if type(outcome.get("task_success")) is bool else None,
            native_outcome=_public_text(outcome.get("native_outcome")),
            native_reason=_public_text(outcome.get("reason")),
            agent_message=_public_text(result.get("agent_message"))
            or _public_text(read_json(root / "finish_request.json").get("summary")),
        )
    elif row.get("job_id"):
        run["trace_orig_episode"] = _format_trace_orig_episode(str(row["job_id"]), row, is_dynamic=is_dynamic)

    attempts = row.get("attempts", [])
    has_selected = any(a.get("selected") for a in attempts)
    history: list[dict[str, Any]] = []
    for idx, attempt in enumerate(attempts):
        selected = bool(attempt.get("selected"))
        attach_active = selected or (not has_selected and idx == len(attempts) - 1)
        attempt_id = attempt.get("id") or attempt.get("attempt_id")
        failure_reason = _public_text(attempt.get("failure_code"))
        history.append(
            {
                "batch_name": batch.name,
                "attempt_id": attempt_id,
                "classification": attempt.get("classification"),
                "reason": (
                    (_public_text(row.get("error")) or run["native_reason"] or failure_reason)
                    if attach_active
                    else failure_reason
                ),
                "run_id": row.get("run_id") if attach_active else None,
                "trace_orig_episode": run["trace_orig_episode"] if attach_active else None,
            }
        )
    run["attempt_history"] = history
    return run


def _verified_plan(main: Path, registered: dict[Path, str]) -> dict[Path, tuple[Path, Path, Path, dict[str, Any]]]:
    """Join audit files; only registered batch roots can be selected."""
    if is_dynamic_worklist_run(read_json(main / "experiment.json"), read_json(main / "manifest.json")):
        return {}
    episodes = read_json(main / "verified_results.json").get("episodes")
    if not isinstance(episodes, list) or not episodes:
        return {}
    try:
        allowed = _load_allowed_retry_pairs(main)
        if allowed is None:
            return {}
        plan: dict[Path, tuple[Path, Path, Path, dict[str, Any]]] = {}
        for item in episodes:
            entry = _validate_verified_episode_item(main, item, registered, allowed, plan)
            if entry is None:
                return {}
            original, value = entry
            plan[original] = value
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return plan if any(original != entry[1] for original, entry in plan.items()) else {}


def _load_allowed_retry_pairs(main: Path) -> set[tuple[Path, str]] | None:
    allowed: set[tuple[Path, str]] = set()
    for line in (main / "infrastructure_retries.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record["run"], str) or not isinstance(record["tasks"], list):
            return None
        source = (main / record["run"]).resolve()
        allowed.update((source, task) for task in record["tasks"])
    return allowed


def _validate_verified_episode_item(
    main: Path,
    item: dict[str, Any],
    registered: dict[Path, str],
    allowed: set[tuple[Path, str]],
    plan: dict[Path, Any],
) -> tuple[Path, tuple[Path, Path, Path, dict[str, Any]]] | None:
    task = item["task"]
    original = (main / item["original_status_file"]).resolve()
    selected = (main / item["selected_status_file"]).resolve()
    trajectory = (main / item["trajectory"]).resolve()
    if original.name != "status.json" or selected.name != "status.json":
        return None
    source = next((p for p in registered if selected.is_relative_to(p)), None)
    if not original.is_relative_to(main) or source is None or original in plan:
        return None
    retry = original != selected
    if retry is not item["used_infrastructure_retry"] or (
        retry and (source == main or (source, task) not in allowed or item["original_verdict"] != "invalid")
    ):
        return None
    if trajectory.name != "trajectory.jsonl" or trajectory.parent.parent != selected.parent / "artifacts/runs":
        return None
    return original, (source, selected, trajectory, item)


def _index_verified_sources(
    payload: dict[str, Any],
    main: Path,
    plan: dict[Path, tuple[Path, Path, Path, dict[str, Any]]],
    registered: dict[Path, str],
    refresh: Callable[[str], dict[str, Any]],
    collection: MediaReaderPool,
) -> dict[Path, dict[str, Any]] | None:
    by_status: dict[Path, dict[str, Any]] = {}
    for source in {main} | {entry[0] for entry in plan.values()}:
        try:
            source_payload = payload if source == main else refresh(registered[source])
        except ValueError:
            return None
        for row in source_payload["runs"]:
            reader = collection.readers.get(row.get("run_id") or "")
            if reader and reader.root.parent.name == "runs" and reader.root.parent.parent.name == "artifacts":
                status = reader.root.parents[2] / "status.json"
                if status in by_status:
                    return None
                by_status[status] = row
    return by_status


def _match_missing_before_row(payload: dict[str, Any], main: Path, original: Path) -> dict[str, Any] | None:
    job_dir = original.parent.parent
    worker = job_dir.parent.parent
    manifest = read_json(worker / "manifest.json") if job_dir.parent.name == "episodes" else {}
    job = next((j for j in manifest.get("jobs", []) if j.get("id") == job_dir.name), {})
    candidates = [
        row
        for row in payload["runs"]
        if row.get("worker_dir", "") == ("" if worker == main else worker.name)
        and row.get("task") == job.get("task")
        and row.get("repeat") == job.get("repeat", 0)
        and row.get("selected_attempt") == original.parent.name
        and not row.get("run_id")
    ]
    if len(candidates) == 1 and read_json(original).get("classification") == "invalid":
        return candidates[0]
    return None


def _validate_verified_pair(
    before: dict[str, Any],
    after: dict[str, Any],
    main: Path,
    source: Path,
    trajectory: Path,
    evidence: dict[str, Any],
    collection: MediaReaderPool,
) -> bool:
    if any(before.get(k) != after.get(k) for k in ("task", "seed", "repeat", "suite")):
        return False
    if (before["state"], before["source_batch_name"], before["task"], before["classification"]) != (
        "completed",
        main.name,
        evidence["task"],
        evidence.get("original_verdict"),
    ):
        return False
    verdict = evidence.get("verdict")
    if verdict not in ("success", "task_failure") or after.get("accepted") is not True:
        return False
    if (after["state"], after["source_batch_name"], after["classification"], after["native_success"]) != (
        "completed",
        source.name,
        verdict,
        verdict == "success",
    ):
        return False
    if (
        not after["native_outcome"]
        or after["native_outcome"] != evidence.get("outcome")
        or after["steps"] != evidence.get("steps")
    ):
        return False
    after_reader = collection.readers.get(after.get("run_id") or "")
    return after_reader is not None and after_reader.root == trajectory.parent and trajectory.is_file()


def _project_verified(
    payload: dict[str, Any],
    main: Path,
    plan: dict[Path, tuple[Path, Path, Path, dict[str, Any]]],
    registered: dict[Path, str],
    refresh: Callable[[str], dict[str, Any]],
    collection: MediaReaderPool,
) -> dict[str, Any]:
    """Match exact archived attempts to BatchReader rows; reject incomplete or stale audits."""
    if payload.get("scheduler") == "dynamic_worklist":
        return payload
    by_status = _index_verified_sources(payload, main, plan, registered, refresh, collection)
    if by_status is None:
        return payload

    projected: dict[int, dict[str, Any]] = {}
    for original, (source, selected, trajectory, evidence) in plan.items():
        before = by_status.get(original)
        after = by_status.get(selected)
        if before is None and original != selected:
            before = _match_missing_before_row(payload, main, original)
        if before is None or after is None:
            return payload
        if not _validate_verified_pair(before, after, main, source, trajectory, evidence, collection):
            return payload
        history = after["attempt_history"] if selected == original else before["attempt_history"] + after["attempt_history"]
        projected[before["index"]] = dict(
            after,
            index=before["index"],
            success=after["native_success"],
            attempt_history=history,
        )
    if projected.keys() != set(range(len(payload["runs"]))):
        return payload

    runs = [projected[i] for i in range(len(projected))]
    metrics = summarize(
        [request for row in runs for request in row["requests"]],
        context_window=payload.get("context_window"),
        pricing=payload.get("pricing"),
    )
    for key in (
        "http_attempts",
        "completed_requests",
        "model_rounds",
        "failed_exchanges",
        "in_progress_exchanges",
        "unknown_attempts",
        "retries",
    ):
        metrics[key] = sum(row["metrics"][key] for row in runs)
    metrics["sdk_turns"] = None
    return dict(payload, runs=runs, metrics=metrics, verified_projection=True)


# ---------------------------------------------------------------------------
# Config Snapshot, Diff, Logs, and Recipes
# ---------------------------------------------------------------------------
def load_batch_config(path: Path) -> dict[str, Any]:
    resolved_yaml = safe_contained_file(path / "resolved_config.yaml", path)
    if resolved_yaml is not None:
        try:
            raw_text = resolved_yaml.read_text(encoding="utf-8", errors="replace")
            parsed = yaml.safe_load(raw_text)
            clean_parsed = sanitize_obj(parsed)
            clean_yaml = yaml.safe_dump(clean_parsed, sort_keys=False, allow_unicode=True)
            cfg_dir = path / "configs"
            source_files = (
                sorted(f.name for f in cfg_dir.glob("*.yaml") if safe_contained_file(f, path) is not None)
                if cfg_dir.is_dir() and not cfg_dir.is_symlink()
                else []
            )
            return {
                "source": "resolved_config.yaml",
                "parsed": clean_parsed,
                "yaml_text": clean_yaml,
                "config_files": source_files,
            }
        except Exception as exc:
            logger.warning("Failed to load resolved_config.yaml at %s: %s", resolved_yaml, exc)

    for fname in ("experiment.json", "manifest.json"):
        cand = safe_contained_file(path / fname, path)
        if cand is not None:
            data = read_json(cand)
            if isinstance(data, dict):
                compact = dict(data)
                if isinstance(compact.get("tasks"), list) and len(compact["tasks"]) > 20:
                    compact["tasks"] = f"<{len(compact['tasks'])} tasks>"
                if isinstance(compact.get("jobs"), list) and len(compact["jobs"]) > 20:
                    compact["jobs"] = f"<{len(compact['jobs'])} jobs>"
                clean_parsed = sanitize_obj(compact)
                clean_yaml = yaml.safe_dump(clean_parsed, sort_keys=False, allow_unicode=True)
                return {
                    "source": fname,
                    "parsed": clean_parsed,
                    "yaml_text": clean_yaml,
                    "config_files": [],
                }

    return {"source": None, "parsed": {}, "yaml_text": "# No config snapshot found in run directory\n", "config_files": []}


def _flatten_config(obj: Any, prefix: str = "", out: dict[str, Any] | None = None, depth: int = 0) -> dict[str, Any]:
    if out is None:
        out = OrderedDict()
    if depth > 5:
        out[prefix] = obj
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if prefix == "" and k in ("generated_at_utc", "output_dir", "workers", "jobs", "tasks"):
                continue
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                _flatten_config(v, key, out, depth + 1)
            else:
                out[key] = v
    elif prefix:
        out[prefix] = obj
    return out


def diff_batch_configs(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flattened = [_flatten_config(c.get("parsed") or {}) for c in configs]
    all_keys: list[str] = []
    seen: set[str] = set()
    for fm in flattened:
        for k in fm:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    rows: list[dict[str, Any]] = []
    for key in all_keys:
        vals = [fm.get(key) for fm in flattened]
        norm = [json.dumps(v, sort_keys=True, ensure_ascii=False) for v in vals]
        rows.append({"key": key, "values": vals, "changed": len(set(norm)) > 1})
    return rows


def _collect_episode_launcher_log(
    path: Path,
    resolved_batch: Path,
    st_file: Path,
    add_file: Callable[..., None],
) -> None:
    if safe_contained_file(st_file, path) is None:
        return
    attempt_dir = st_file.parent
    job_name = attempt_dir.parent.name
    st = read_json(st_file)
    ac = read_json(attempt_dir / "archive_commit.json")
    rel_id = f"ep::{job_name}/{attempt_dir.name}"
    live_tag = " [LIVE]" if st.get("state") in ACTIVE_STATES else ""
    label = f"Episode · {job_name} ({attempt_dir.name}){live_tag}"

    if safe_contained_file(attempt_dir / "artifacts" / "launcher.log", path) is not None:
        add_file(rel_id, label, attempt_dir / "artifacts" / "launcher.log", "episode", allowed_root=path)
        return

    ext_roots: list[Path] = []
    art_root = locate_attempt_artifact_root(attempt_dir, status=st, archive_commit=ac)
    if art_root is not None:
        ext_roots.append(art_root)
    if not st.get("archived") and isinstance(st.get("scratch"), str) and st["scratch"].strip():
        ext_roots.append(Path(st["scratch"]))

    for root_cand in ext_roots:
        try:
            if root_cand.is_symlink() or not root_cand.is_dir():
                continue
            rc_resolved = root_cand.resolve()
            if rc_resolved.is_relative_to(resolved_batch):
                if safe_contained_file(root_cand / "launcher.log", path) is not None:
                    add_file(rel_id, label, root_cand / "launcher.log", "episode", allowed_root=path)
                    return
                continue
            runs_dir = rc_resolved / "runs"
            if not runs_dir.is_dir() or runs_dir.is_symlink():
                continue
            if safe_contained_file(rc_resolved / "launcher.log", rc_resolved) is not None:
                add_file(rel_id, label, rc_resolved / "launcher.log", "episode", allowed_root=rc_resolved)
                return
        except OSError:
            continue


def list_batch_logs(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen: set[Path] = set()
    try:
        resolved_batch = path.resolve()
    except OSError:
        return entries

    def add_file(log_id: str, label: str, fp: Path, category: str, *, allowed_root: Path | None = None) -> None:
        try:
            root = path if allowed_root is None else allowed_root
            rp = safe_contained_file(fp, root)
            if rp is None or rp in seen:
                return
            st = rp.stat()
        except OSError:
            return
        seen.add(rp)
        entries.append(
            {
                "id": log_id,
                "label": label,
                "category": category,
                "size_bytes": st.st_size,
                "mtime": st.st_mtime,
                "_path": rp,
            }
        )

    for top_name, label in (("background.log", "Orchestrator (background.log)"), ("runner.log", "Runner (runner.log)")):
        add_file(top_name, label, path / top_name, "orchestrator")
    for slog in sorted(path.glob("slots/slot_*.log")):
        add_file(str(slog.relative_to(path)), f"{slog.stem} · slot log", slog, "worker")
    for wlog in sorted(path.glob("worker_*/runner.log")):
        add_file(str(wlog.relative_to(path)), f"{wlog.parent.name} · runner.log", wlog, "worker")

    ep_globs = list(sorted(path.glob("episodes/*/attempt_*/status.json"))) + list(
        sorted(path.glob("worker_*/episodes/*/attempt_*/status.json"))
    )
    ep_globs.sort(key=lambda p: (str(p.parent.parent), parse_attempt_number(p.parent.name), p.parent.name))
    for st_file in ep_globs:
        _collect_episode_launcher_log(path, resolved_batch, st_file, add_file)
    return entries


def read_batch_log(path: Path, log_id: str, *, tail: int = 300, query: str = "") -> dict[str, Any] | None:
    tail = max(20, min(2000, int(tail)))
    catalog = list_batch_logs(path)
    match = next((e for e in catalog if e["id"] == log_id), None)
    if not match:
        return None
    fp: Path = match["_path"]
    try:
        st = fp.stat()
        max_bytes = 1_500_000
        with fp.open("rb") as f:
            if st.st_size > max_bytes:
                f.seek(st.st_size - max_bytes)
                raw = f.read().decode("utf-8", errors="replace")
                nl = raw.find("\n")
                if nl >= 0:
                    raw = raw[nl + 1 :]
                byte_truncated = True
            else:
                raw = f.read().decode("utf-8", errors="replace")
                byte_truncated = False
    except OSError:
        return None

    lines = raw.splitlines()
    total_lines = len(lines)
    q = query.strip().lower()
    if q:
        lines = [ln for ln in lines if q in ln.lower()]
    truncated = byte_truncated or len(lines) > tail
    shown = lines[-tail:]
    return {
        "id": match["id"],
        "label": match["label"],
        "category": match["category"],
        "size_bytes": st.st_size,
        "mtime": st.st_mtime,
        "total_lines": total_lines,
        "returned_lines": len(shown),
        "truncated": truncated,
        "content": sanitize_text("\n".join(shown)),
    }


def _safe_int(val: Any, default: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        v = int(val)
        return v if v >= 0 else default
    except (TypeError, ValueError):
        return default


def _safe_gpus(val: Any) -> list[int | str]:
    if not isinstance(val, list):
        return []
    out: list[int | str] = []
    for item in val[:32]:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            out.append(item)
        elif isinstance(item, str) and re.fullmatch(r"[A-Za-z0-9_:-]{1,32}", item.strip()):
            out.append(item.strip())
    return out


def list_workspace_recipes(workspace: Path | None) -> dict[str, Any]:
    if not workspace:
        return {"available": False, "workspace": None, "control_mode": "metadata_only", "recipes": []}
    if (workspace / "configs" / "experiments").is_dir():
        exp_root = (workspace / "configs" / "experiments").resolve()
        rel_prefix = Path("configs") / "experiments"
    elif (workspace / "experiments").is_dir():
        exp_root = (workspace / "experiments").resolve()
        rel_prefix = Path("experiments")
    else:
        return {"available": False, "workspace": str(workspace), "control_mode": "metadata_only", "recipes": []}

    recipes: list[dict[str, Any]] = []
    for sp in sorted(exp_root.rglob("*.yaml")):
        safe_sp = safe_contained_file(sp, exp_root)
        if safe_sp is None:
            continue
        try:
            raw_text = safe_sp.read_text(encoding="utf-8", errors="replace")
            data = yaml.safe_load(raw_text) or {}
            if not isinstance(data, dict):
                continue
        except Exception:
            continue
        rel = str(rel_prefix / safe_sp.relative_to(exp_root))
        ex = _as_dict(data.get("execution"))
        model_name = str(data.get("model") or "")
        q_rel = shlex.quote(rel)
        q_model = shlex.quote(model_name) if model_name else ""
        recipes.append(
            {
                "id": rel,
                "rel_path": rel,
                "name": str(data.get("name") or safe_sp.stem),
                "benchmark": str(data.get("benchmark") or safe_sp.parent.name),
                "taskset": str(data.get("taskset") or ""),
                "protocol": str(data.get("protocol") or ""),
                "model": model_name,
                "concurrency": _safe_int(ex.get("concurrency"), 1),
                "repeats": _safe_int(ex.get("repeats"), 1),
                "gpus": _safe_gpus(ex.get("gpus")),
                "description": str(data.get("description") or ""),
                "tags": [str(t) for t in data["tags"] if isinstance(t, (str, int, float))]
                if isinstance(data.get("tags"), list)
                else [],
                "yaml_text": sanitize_text(raw_text),
                "commands": {
                    "preflight": f"./exp preflight --model {q_model}" if q_model else "./exp preflight",
                    "plan": f"./exp plan {q_rel}",
                    "launch_bg": f"./exp launch {q_rel} --bg --no-dashboard",
                    "launch_fg": f"./exp launch {q_rel} --no-dashboard",
                },
            }
        )
    return {
        "available": True,
        "workspace": str(workspace),
        "control_mode": "metadata_only",
        "recipes": recipes,
    }


# ---------------------------------------------------------------------------
# Trace run inspection, fingerprint, & unified comparison helpers
# ---------------------------------------------------------------------------
def _normalize_iso(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        ts = float(value) / 1000.0 if float(value) > 1e12 else float(value)
        try:
            return datetime.fromtimestamp(ts, tz=UTC).isoformat().replace("+00:00", "Z")
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")
        except ValueError:
            return None
    return None


def _parse_ts_from_name(name: str) -> str | None:
    m = _TS_NAME_RE.search(name or "")
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}T{m.group(4)}:{m.group(5)}:{m.group(6)}Z"


def _is_pid_alive(pid: Any) -> bool | None:
    try:
        n = int(pid)
    except (TypeError, ValueError):
        return None
    if n <= 1:
        return None
    try:
        os.kill(n, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _short_model(model: Any) -> str:
    return str(model).strip().split("/")[-1] if model else ""


def _num_pick(*vals: Any) -> int:
    for v in vals:
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                continue
    return 0


def _norm_named_str(val: Any) -> str | None:
    if isinstance(val, dict):
        val = val.get("name") or val.get("id")
    if val is None or isinstance(val, bool):
        return None
    text = str(val).strip()
    return text or None


def _iso_to_ts(val: str | None) -> float:
    if not isinstance(val, str) or not val:
        return 0.0
    try:
        return datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _optional_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str) and val.strip():
        try:
            return int(float(val.strip()))
        except ValueError:
            return None
    return None


def _workdir_stamp(root: Path) -> str:
    parts: list[str] = []
    for name in (
        "worklist_state.json",
        "live_index.json",
        "summary.json",
        "episodes",
        "data/CURRENT",
        "atif",
        "trajectory.json",
    ):
        p = root / name
        try:
            st = p.stat()
            parts.append(f"{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            parts.append("-")
    return "|".join(parts)


def _compare_stamp(root: Path) -> str:
    extra: list[str] = []
    for rel in (
        "reports/tasks.csv",
        "resolved_harness.json",
        "experiment.json",
        "manifest.json",
        "exit_codes.json",
        "run_control.json",
    ):
        p = root / rel
        try:
            st = p.stat()
            extra.append(f"{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            extra.append("-")
    return f"{_workdir_stamp(root)}||{'|'.join(extra)}"


def _format_sdk_tools_mode(raw_mode: Any, allow_capabilities: Any) -> str | None:
    if raw_mode is None:
        return None
    mode = str(raw_mode).strip()
    if not mode:
        return None
    if mode == "allowlist" and isinstance(allow_capabilities, list):
        caps = [str(c).strip() for c in allow_capabilities if str(c).strip()]
        if caps:
            return f"allowlist:{','.join(caps)}"
    return mode


def _pick_sensor_field(res_sensors: dict[str, Any], fb_sensors: dict[str, Any], fallback: dict[str, Any], key: str) -> Any:
    if key in res_sensors:
        return res_sensors[key]
    if key in fb_sensors:
        return fb_sensors[key]
    return fallback.get(key)


def _extract_method_fingerprint(
    dir_path: Path,
    exp: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, Any]:
    resolved_harness = _as_dict(read_json_safe(dir_path / "resolved_harness.json"))
    resolved = _as_dict(resolved_harness.get("resolved"))

    proto_dict = _as_dict(exp.get("protocol")) or _as_dict(manifest.get("protocol"))
    base_exp = _as_dict(exp.get("baseline"))
    base_man = _as_dict(manifest.get("baseline"))
    fallback_src: dict[str, Any] = {**proto_dict, **base_man, **base_exp}

    bp = _as_dict(resolved.get("backend_policy"))
    res_agent = _as_dict(resolved.get("agent"))
    res_sdk = _as_dict(res_agent.get("sdk_tools"))
    fb_sdk = _as_dict(fallback_src.get("sdk_tools"))

    sdk_tools_mode = _format_sdk_tools_mode(
        bp.get("sdk_tools_mode") or res_sdk.get("mode"),
        res_sdk.get("allow_capabilities"),
    ) or _format_sdk_tools_mode(
        fallback_src.get("sdk_tools_mode") or fb_sdk.get("mode"),
        fb_sdk.get("allow_capabilities"),
    )
    if sdk_tools_mode is None and "codex_shell_tools" in fallback_src:
        sdk_tools_mode = "unrestricted" if fallback_src.get("codex_shell_tools") else "noshell_legacy"

    res_exe = _as_dict(resolved.get("execution"))
    proto_exe = _as_dict(proto_dict.get("execution"))
    raw_cp = res_exe.get("context_policy") or proto_exe.get("context_policy") or fallback_src.get("context_policy")

    res_mcp = _as_dict(resolved.get("mcp_tools"))
    raw_cz = res_mcp.get("crop_zoom") if "crop_zoom" in res_mcp else fallback_src.get("crop_zoom")
    if isinstance(raw_cz, dict):
        raw_cz = raw_cz.get("enabled")

    res_sensors = _as_dict(resolved.get("sensors"))
    fb_sensors = _as_dict(fallback_src.get("sensors"))
    raw_depth = _pick_sensor_field(res_sensors, fb_sensors, fallback_src, "depth")
    raw_sha = resolved_harness.get("harness_sha256") or exp.get("harness_sha256") or manifest.get("harness_sha256")
    res_guard = _as_dict(resolved.get("guardrails"))

    return {
        "sdk_tools_mode": sdk_tools_mode,
        "context_policy": str(raw_cp).strip() if raw_cp else None,
        "crop_zoom": raw_cz if isinstance(raw_cz, bool) else None,
        "image_size": _optional_int(_pick_sensor_field(res_sensors, fb_sensors, fallback_src, "image_size")),
        "depth": raw_depth if isinstance(raw_depth, bool) else None,
        "harness_sha256": (str(raw_sha).strip()[:12] or None) if raw_sha else None,
        "oracle_assisted": bool(
            res_guard.get("oracle_require_native_ended")
            or summary.get("oracle_assisted")
            or exp.get("oracle_assisted")
        ),
    }


def _collect_legacy_run_counts(dir_path: Path, exp: dict[str, Any], manifest: dict[str, Any]) -> tuple[int, int, int, int, int]:
    leg_jobs: list[tuple[Path, dict[str, Any]]] = []
    if isinstance(exp.get("workers"), list) and exp["workers"]:
        for wdir in _resolve_worker_dirs(dir_path, exp):
            wman = read_json_safe(wdir / "manifest.json")
            if isinstance(wman, dict) and isinstance(wman.get("jobs"), list):
                leg_jobs.extend((wdir, j) for j in wman["jobs"] if isinstance(j, dict) and j.get("id"))
    elif isinstance(manifest.get("jobs"), list):
        leg_jobs.extend((dir_path, j) for j in manifest["jobs"] if isinstance(j, dict) and j.get("id"))

    planned = len(leg_jobs)
    valid = success = invalid = running = 0
    for wdir, job in leg_jobs:
        st_obj = _read_latest_attempt_status(wdir / "episodes" / str(job["id"]))
        if st_obj is None:
            continue
        cls_val = str(st_obj.get("classification") or "").lower()
        st_val = str(st_obj.get("state") or "").lower()
        if cls_val in ("success", "passed") or st_obj.get("success") is True:
            valid += 1
            success += 1
        elif cls_val in ("fail", "failed", "failure", "task_failure") or st_obj.get("success") is False:
            valid += 1
        elif cls_val or st_val in ("invalid", "failed", "error"):
            invalid += 1
        elif st_val in _ACTIVE_EPISODE_STATES:
            running += 1
    return planned, valid, success, invalid, running


def _read_latest_attempt_status(job_root: Path) -> dict[str, Any] | None:
    if job_root.is_dir():
        attempts = sort_attempt_names_numeric([p.name for p in job_root.iterdir() if p.is_dir()])
        for att in reversed(attempts):
            obj = read_json_safe(job_root / att / "status.json")
            if isinstance(obj, dict):
                return obj
    fallback = read_json_safe(job_root / "status.json")
    return fallback if isinstance(fallback, dict) else None


def _resolve_inspected_status(
    worklist: dict[str, Any],
    summary: dict[str, Any],
    orch: dict[str, Any],
    *,
    running: int,
    deploying: int,
    planned: int,
    completed: int,
    updated_at: str | None,
) -> str:
    wl_state = str(worklist.get("run_state") or "").lower()
    sum_state = str(summary.get("batch_state") or "").lower()
    if wl_state in _RUNNING_STATES or running > 0 or deploying > 0 or sum_state == "running":
        status = "running"
    elif sum_state:
        status = sum_state
    elif wl_state:
        status = wl_state
    elif planned > 0 and completed < planned:
        status = "incomplete"
    else:
        status = "completed"

    if status == "running":
        pid_alive = _is_pid_alive(orch.get("pid"))
        hb = _normalize_iso(orch.get("heartbeat")) or updated_at
        age_s = (datetime.now(UTC).timestamp() - _iso_to_ts(hb)) if hb else 0.0
        if pid_alive is False or age_s > _STALE_RUNNING_S:
            return "stalled"
    return status


def _inspect_run_counts(
    dir_path: Path,
    exp: dict[str, Any],
    manifest: dict[str, Any],
    summary: dict[str, Any],
    worklist: dict[str, Any],
    live_idx: dict[str, Any],
) -> tuple[int, int, int, int, int, int, int, int]:
    wc = _as_dict(worklist.get("counts"))
    sc = _as_dict(summary.get("counts"))
    planned = _num_pick(
        summary.get("planned"), sc.get("planned_jobs"), wc.get("planned_jobs"), wc.get("planned"),
        worklist.get("planned_total"), live_idx.get("planned"),
    )
    valid = _num_pick(summary.get("valid"), sc.get("valid_jobs"), wc.get("valid_jobs"), wc.get("completed_valid"))
    success = _num_pick(summary.get("success"), sc.get("success_jobs"), wc.get("success_jobs"), wc.get("succeeded"))
    invalid = _num_pick(
        summary.get("invalid"), sc.get("terminal_invalid_jobs"), wc.get("terminal_invalid_jobs"), wc.get("failed_invalid"),
    )
    running = _num_pick(
        wc.get("running_jobs"), wc.get("running"), sc.get("running_jobs"), summary.get("running"), live_idx.get("running"),
    )
    deploying = _num_pick(wc.get("deploying"), sc.get("deploying"))
    pending = _num_pick(wc.get("pending_jobs"), wc.get("pending"), sc.get("pending_jobs"), summary.get("pending"))
    completed = _num_pick(summary.get("completed"), valid + invalid)
    if not summary and not worklist and not live_idx and planned == 0 and valid == 0:
        planned, valid, success, invalid, running = _collect_legacy_run_counts(dir_path, exp, manifest)
        completed = valid + invalid
    return planned, completed, valid, success, invalid, running, deploying, pending


def _inspect_run_dir(run_id: str, dir_path: Path, parent_hint: str) -> dict[str, Any]:
    exp_raw = read_json_safe(dir_path / "experiment.json")
    exp: dict[str, Any] = exp_raw if isinstance(exp_raw, dict) else {}
    man_raw = read_json_safe(dir_path / "manifest.json")
    manifest: dict[str, Any] = man_raw if isinstance(man_raw, dict) else {}
    sum_raw = read_json_safe(dir_path / "summary.json")
    summary: dict[str, Any] = sum_raw if isinstance(sum_raw, dict) else {}
    wl_raw = read_json_safe(dir_path / "worklist_state.json")
    worklist: dict[str, Any] = wl_raw if isinstance(wl_raw, dict) else {}
    li_raw = read_json_safe(dir_path / "live_index.json")
    live_idx: dict[str, Any] = li_raw if isinstance(li_raw, dict) else {}
    orch_raw = read_json_safe(dir_path / "orchestrator.json")
    orch: dict[str, Any] = orch_raw if isinstance(orch_raw, dict) else {}

    if is_dynamic_worklist_run(exp, manifest) and not worklist and isinstance(manifest.get("jobs"), list):
        try:
            snap = _project_dynamic_snapshot(dir_path, manifest)
            if snap is not None:
                worklist = snap.to_worklist_state_dict()
        except Exception as exc:
            logger.debug("Dynamic snapshot projection failed for %s: %s", dir_path, exc)

    try:
        dir_mtime: float | None = dir_path.stat().st_mtime
    except OSError:
        dir_mtime = None

    name = dir_path.name
    benchmark = (
        _norm_named_str(exp.get("benchmark"))
        or _norm_named_str(manifest.get("benchmark"))
        or _norm_named_str(summary.get("benchmark"))
        or (parent_hint if parent_hint and parent_hint not in _SKIP_SUBDIRS else "unknown")
    )
    taskset = _norm_named_str(exp.get("taskset")) or _norm_named_str(manifest.get("taskset"))
    protocol = _norm_named_str(exp.get("protocol")) or _norm_named_str(manifest.get("protocol"))
    env_key = taskset if taskset else f"{benchmark}/(untagged)"

    started_at = (
        _normalize_iso(manifest.get("created_at_utc"))
        or _normalize_iso(exp.get("created_at_utc") or exp.get("started_at_utc") or exp.get("created_at"))
        or _normalize_iso(orch.get("started_at"))
        or _parse_ts_from_name(name)
        or _normalize_iso(dir_mtime)
    )
    updated_at = (
        _normalize_iso(worklist.get("updated_at"))
        or _normalize_iso(summary.get("updated_at"))
        or _normalize_iso(orch.get("heartbeat"))
        or _normalize_iso(live_idx.get("updated_at"))
        or _normalize_iso(dir_mtime)
        or started_at
    )

    exp_model = _as_dict(exp.get("model"))
    man_model = _as_dict(manifest.get("model"))
    raw_model = (
        exp_model.get("model")
        or summary.get("model")
        or exp_model.get("name")
        or (manifest.get("model") if isinstance(manifest.get("model"), str) else man_model.get("model"))
        or ""
    )
    model_short = _short_model(raw_model)
    base_exp = _as_dict(exp.get("baseline"))
    baseline = (
        _norm_named_str(summary.get("baseline"))
        or _norm_named_str(exp.get("baseline"))
        or _norm_named_str(manifest.get("baseline"))
        or None
    )
    fingerprint = _extract_method_fingerprint(dir_path, exp, manifest, summary)
    settings: dict[str, Any] = {
        "model": model_short,
        "model_alias": exp_model.get("name") if exp_model.get("name") and exp_model.get("name") != model_short else None,
        "reasoning_effort": exp_model.get("reasoning_effort"),
        "protocol": protocol,
        "baseline": baseline,
        "taskset": taskset,
        "concurrency": exp.get("concurrency") or summary.get("concurrency"),
        "repeats": exp.get("repeats") or base_exp.get("repeats"),
        **fingerprint,
    }
    summary_parts = [p for p in (model_short, protocol, taskset) if isinstance(p, str) and p]

    planned, completed, valid, success, invalid, running, deploying, pending = _inspect_run_counts(
        dir_path, exp, manifest, summary, worklist, live_idx
    )
    failed = max(0, valid - success)
    pass_rate = (success / valid) if valid > 0 else None
    is_complete_valid = bool(planned > 0 and valid == planned)

    usage = _as_dict(summary.get("usage"))
    total_tokens = _optional_int(usage.get("total_tokens"))
    input_tokens = _optional_int(usage.get("input_tokens"))
    cached_tokens = _optional_int(usage.get("cached_tokens"))
    cache_hit_ratio = (
        (float(cached_tokens) / float(input_tokens))
        if (input_tokens is not None and input_tokens > 0 and cached_tokens is not None)
        else None
    )
    status = _resolve_inspected_status(
        worklist,
        summary,
        orch,
        running=running,
        deploying=deploying,
        planned=planned,
        completed=completed,
        updated_at=updated_at,
    )

    return {
        "id": run_id,
        "name": name,
        "label": manifest.get("display_name") or name,
        "root": str(dir_path),
        "benchmark": str(benchmark),
        "taskset": taskset,
        "env_key": env_key,
        "started_at": started_at,
        "updated_at": updated_at,
        "status": status,
        "is_running": status == "running",
        "description": str(exp.get("description") or manifest.get("description") or "").strip(),
        "settings": settings,
        "settings_summary": " · ".join(summary_parts),
        "stats": {
            "planned": planned,
            "completed": completed,
            "valid": valid,
            "success": success,
            "failed": failed,
            "invalid": invalid,
            "running": (running + deploying) if status == "running" else 0,
            "pending": pending,
            "pass_rate": pass_rate,
            "is_complete_valid": is_complete_valid,
            "total_tokens": total_tokens,
            "cache_hit_ratio": cache_hit_ratio,
        },
        "stamp": _workdir_stamp(dir_path),
    }


def _delta_val(
    val: float | None,
    base_val: float | None,
    *,
    is_baseline: bool,
    scale: float = 1.0,
    ndigits: int = 2,
) -> float | None:
    if is_baseline:
        return 0.0 if val is not None else None
    if val is None or base_val is None:
        return None
    return round((val - base_val) * scale, ndigits)


def _episode_outcome(classification: str | None, state: str | None) -> str:
    if classification == "success":
        return "pass"
    if classification == "task_failure":
        return "fail"
    if classification == "invalid":
        return "invalid"
    if str(state or "").lower() in _ACTIVE_EPISODE_STATES:
        return "running"
    return "pending"


def _build_lightweight_episode_lookup(
    root: Path,
    id_prefix: str,
) -> tuple[dict[tuple[str, int, int], list[tuple[str, bool]]], dict[tuple[str, int], list[tuple[str, bool]]]]:
    """Map (task, repeat, seed) and (task, repeat) -> [(public_episode_id, has_trace), ...] without reading .gz wires."""
    by_seed: dict[tuple[str, int, int], list[tuple[str, bool]]] = {}
    by_rep: dict[tuple[str, int], list[tuple[str, bool]]] = {}
    if not is_work_dir(root):
        return by_seed, by_rep

    disc = discover_workdir_episodes(root)
    mapped_jobs: set[tuple[str, int, str]] = set()
    for entry in disc.get("entries") or []:
        job = entry.get("job") if isinstance(entry.get("job"), dict) else {}
        task = str(job.get("task") or "")
        repeat = _num_pick(job.get("repeat"))
        seed = _num_pick(job.get("seed"))
        jid = str(job.get("id") or "")
        if jid:
            mapped_jobs.add((task, repeat, jid))
        ep_id = f"{id_prefix}{entry['episodeId']}"
        by_seed.setdefault((task, repeat, seed), []).append((ep_id, True))
        by_rep.setdefault((task, repeat), []).append((ep_id, True))

    exp = read_json_safe(root / "experiment.json")
    manifest = read_json_safe(root / "manifest.json") or {}
    is_dyn = is_dynamic_worklist(exp, manifest)
    _add_unmapped_lookup_jobs(root, exp, manifest, is_dyn, id_prefix, mapped_jobs, by_seed, by_rep)
    return by_seed, by_rep


def _add_unmapped_lookup_jobs(
    root: Path,
    exp: Any,
    manifest: Any,
    is_dyn: bool,
    id_prefix: str,
    mapped_jobs: set[tuple[str, int, str]],
    by_seed: dict[tuple[str, int, int], list[tuple[str, bool]]],
    by_rep: dict[tuple[str, int], list[tuple[str, bool]]],
) -> None:
    def _ingest_manifest(wdir: Path, wman: dict[str, Any]) -> None:
        jobs = wman.get("jobs")
        if not isinstance(jobs, list):
            return
        for job in jobs:
            if not isinstance(job, dict) or not job.get("id"):
                continue
            jid = str(job["id"])
            task = str(job.get("task") or "")
            repeat = _num_pick(job.get("repeat"))
            seed = _num_pick(job.get("seed"))
            if (task, repeat, jid) in mapped_jobs:
                continue
            mapped_jobs.add((task, repeat, jid))
            if is_dyn:
                orig_id = sanitize_id(jid)
            else:
                job_root = wdir / "episodes" / jid
                attempts = sort_attempt_names_numeric([p.name for p in job_root.iterdir()]) if job_root.is_dir() else []
                orig_id = sanitize_id(f"{jid}_{attempts[-1]}" if len(attempts) > 1 else jid)
            ep_id = f"{id_prefix}{orig_id}"
            by_seed.setdefault((task, repeat, seed), []).append((ep_id, False))
            by_rep.setdefault((task, repeat), []).append((ep_id, False))

    if is_dyn:
        if isinstance(manifest, dict):
            _ingest_manifest(root, manifest)
    elif isinstance(exp, dict) and isinstance(exp.get("workers"), list):
        for wdir in _resolve_worker_dirs(root, exp):
            wman = read_json_safe(wdir / "manifest.json")
            if isinstance(wman, dict):
                _ingest_manifest(wdir, wman)
    elif isinstance(manifest, dict):
        _ingest_manifest(root, manifest)


# ---------------------------------------------------------------------------
# Unified RunCatalogEntry & RunCatalogService
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RunCatalogEntry:
    """Single canonical run representation shared by Dashboard Hub and Trace Viewer."""

    run_id: str
    batch_id: str
    name: str
    label: str
    root: Path
    source_kind: RunSourceKind
    benchmark: str
    taskset: str | None
    env_key: str
    model: str
    protocol: str | None
    status: str
    is_running: bool
    started_at: str | None
    updated_at: str | None
    stamp: str
    stats: dict[str, Any]
    settings: dict[str, Any]
    settings_summary: str = ""
    description: str = ""
    tag: str = ""
    note: str = ""
    pinned: bool = False
    archived_ui: bool = False
    meta_updated_at: str | None = None
    is_original: bool = False

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "id": self.run_id,
            "name": self.name,
            "label": self.label,
            "root": str(self.root),
            "benchmark": self.benchmark,
            "taskset": self.taskset,
            "env_key": self.env_key,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "is_running": self.is_running,
            "description": self.description,
            "settings": self.settings,
            "settings_summary": self.settings_summary,
            "stats": self.stats,
            "stamp": self.stamp,
            "tag": self.tag,
            "note": self.note,
            "pinned": self.pinned,
            "archived_ui": self.archived_ui,
            "meta_updated_at": self.meta_updated_at,
        }


def _detect_catalog_source_kind(path: Path) -> RunSourceKind:
    if is_work_dir(path):
        return "work_dir"
    from traj_store.reader import detect_source_kind

    kind = detect_source_kind(path)
    if kind in ("parquet_store", "atif_store", "atif_dir", "raw_session"):
        return kind
    return "work_dir"


def _compute_compare_warnings(runs_out: list[dict[str, Any]]) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    distinct_envs = list(dict.fromkeys(r["env_key"] for r in runs_out if r.get("env_key")))
    if len(distinct_envs) > 1:
        warnings.append(
            {
                "code": "mixed_taskset",
                "severity": "warning",
                "message": f"Compared runs span multiple tasksets/environments: {', '.join(distinct_envs)}.",
            }
        )
    distinct_repeats = sorted({r["repeats"] for r in runs_out})
    if len(distinct_repeats) > 1:
        warnings.append(
            {
                "code": "mixed_repeats",
                "severity": "info",
                "message": (
                    f"Compared runs use different repeat counts ({', '.join(f'r{x}' for x in distinct_repeats)}); "
                    "use Shared Macro Acc for unweighted comparison."
                ),
            }
        )
    incomplete_labels = [
        r["label"]
        for r in runs_out
        if (r["valid"] < r["planned"]) or (r["invalid"] > 0) or r["is_running"]
    ]
    if incomplete_labels:
        warnings.append(
            {
                "code": "incomplete_runs",
                "severity": "warning",
                "message": (
                    f"Incomplete, running, or invalid episodes present in {len(incomplete_labels)} run(s): "
                    f"{', '.join(incomplete_labels)}."
                ),
            }
        )
    if any(r["oracle_assisted"] for r in runs_out) and any(not r["oracle_assisted"] for r in runs_out):
        warnings.append(
            {
                "code": "mixed_oracle",
                "severity": "warning",
                "message": "Compared runs mix Oracle-Assisted and standard non-Oracle runs; scores are not directly comparable.",
            }
        )
    return warnings


def _compute_baseline_tallies(
    comp_tasks: list[dict[str, Any]],
    n_runs: int,
    baseline_idx: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    improved = [0] * n_runs
    regressed = [0] * n_runs
    tied = [0] * n_runs
    comparable = [0] * n_runs
    for trow in comp_tasks:
        t_runs = trow["runs"]
        base_cell = t_runs[baseline_idx]
        if base_cell["valid"] <= 0 or base_cell["success_rate"] is None:
            continue
        b_rate = float(base_cell["success_rate"])
        for idx, cell in enumerate(t_runs):
            if cell["valid"] <= 0 or cell["success_rate"] is None:
                continue
            comparable[idx] += 1
            if idx == baseline_idx:
                tied[idx] += 1
            else:
                c_rate = float(cell["success_rate"])
                if c_rate > b_rate + 1e-9:
                    improved[idx] += 1
                elif c_rate < b_rate - 1e-9:
                    regressed[idx] += 1
                else:
                    tied[idx] += 1
    return improved, regressed, tied, comparable


def _classify_compare_cell(
    planned: int,
    valid: int,
    success: int,
    invalid: int,
    task_recs: list[EpisodeRecord],
) -> str:
    if planned == 0:
        return "missing"
    if valid > 0:
        if success == valid:
            return "pass"
        return "partial" if success > 0 else "fail"
    if invalid > 0:
        return "invalid"
    if any(str(r.state or "").lower() in _ACTIVE_EPISODE_STATES for r in task_recs):
        return "running"
    return "pending"


def _compute_delta_vs_base(idx: int, baseline_idx: int, base_rate: float | None, valid: int, pass_rate: Any) -> str:
    if idx == baseline_idx:
        return "baseline"
    if base_rate is None or valid <= 0 or pass_rate is None:
        return "na"
    c_rate = float(pass_rate)
    if c_rate > base_rate + 1e-9:
        return "improved"
    if c_rate < base_rate - 1e-9:
        return "regressed"
    return "same"


def _map_cell_episodes(
    task_id: str,
    task_recs: list[EpisodeRecord],
    ep_lookup: tuple[dict[tuple[str, int, int], list[tuple[str, bool]]], dict[tuple[str, int], list[tuple[str, bool]]]],
) -> list[dict[str, Any]]:
    by_seed_lkp, by_rep_lkp = ep_lookup
    used_seed: dict[tuple[str, int, int], int] = {}
    used_rep: dict[tuple[str, int], int] = {}
    ep_items: list[dict[str, Any]] = []
    for rec in task_recs:
        s_key = (task_id, int(rec.repeat), int(rec.seed))
        s_bucket = by_seed_lkp.get(s_key) or []
        s_pos = used_seed.get(s_key, 0)
        if s_pos < len(s_bucket):
            used_seed[s_key] = s_pos + 1
            ep_id_val, has_trace = s_bucket[s_pos]
        else:
            r_key = (task_id, int(rec.repeat))
            r_bucket = by_rep_lkp.get(r_key) or []
            r_pos = used_rep.get(r_key, 0)
            used_rep[r_key] = r_pos + 1
            ep_id_val, has_trace = r_bucket[r_pos] if r_pos < len(r_bucket) else (None, False)
        ep_items.append(
            {
                "episode_id": ep_id_val,
                "repeat": int(rec.repeat),
                "classification": rec.classification,
                "outcome": _episode_outcome(rec.classification, rec.state),
                "steps": rec.steps,
                "has_trace": has_trace,
            }
        )
    return ep_items


def _build_compare_task_rows(
    comp_tasks: list[dict[str, Any]],
    runs_out: list[dict[str, Any]],
    datasets: list[RunDataset],
    ep_lookups: list[Any],
    baseline_idx: int,
) -> list[dict[str, Any]]:
    recs_by_run_task: list[dict[str, list[EpisodeRecord]]] = []
    for ds in datasets:
        by_task: dict[str, list[EpisodeRecord]] = {}
        for ep in ds.episodes:
            by_task.setdefault(ep.task, []).append(ep)
        recs_by_run_task.append(by_task)

    tasks_out: list[dict[str, Any]] = []
    for trow in comp_tasks:
        task_id = str(trow["task"])
        t_runs = trow["runs"]
        base_t = t_runs[baseline_idx]
        base_rate = float(base_t["success_rate"]) if (int(base_t["valid"]) > 0 and base_t["success_rate"] is not None) else None
        t_cells: list[dict[str, Any]] = []
        for idx, cell in enumerate(t_runs):
            planned = int(cell["planned"])
            valid = int(cell["valid"])
            success = int(cell["success"])
            invalid = int(cell["invalid"])
            pass_rate = cell["success_rate"]
            task_recs = sorted(recs_by_run_task[idx].get(task_id, []), key=lambda r: (r.repeat, r.seed))
            t_cells.append(
                {
                    "run_id": runs_out[idx]["id"],
                    "planned": planned,
                    "valid": valid,
                    "success": success,
                    "failed": max(0, valid - success),
                    "invalid": invalid,
                    "pass_rate": pass_rate,
                    "outcome": _classify_compare_cell(planned, valid, success, invalid, task_recs),
                    "avg_steps": cell["avg_steps"],
                    "avg_rounds": cell["avg_rounds"],
                    "avg_tokens": cell["avg_tokens"],
                    "avg_elapsed_s": cell["avg_elapsed_s"],
                    "delta_vs_baseline": _compute_delta_vs_base(idx, baseline_idx, base_rate, valid, pass_rate),
                    "episodes": _map_cell_episodes(task_id, task_recs, ep_lookups[idx]),
                }
            )
        valid_rates = [float(c["pass_rate"]) for c in t_cells if c["valid"] > 0 and c["pass_rate"] is not None]
        rates_differ = len(valid_rates) >= 2 and (max(valid_rates) - min(valid_rates)) > 1e-9
        succ_vs_fail = any(c["outcome"] in ("pass", "partial") for c in t_cells) and any(
            c["outcome"] in ("fail", "invalid") for c in t_cells
        )
        tasks_out.append(
            {
                "task": task_id,
                "suite": str(trow["suite"]),
                "max_steps": trow["max_steps"],
                "shared_valid": bool(trow["shared_valid"]),
                "disagreement": bool(rates_differ or succ_vs_fail),
                "has_improved": any(c["delta_vs_baseline"] == "improved" for c in t_cells),
                "has_regressed": any(c["delta_vs_baseline"] == "regressed" for c in t_cells),
                "cells": t_cells,
            }
        )
    return tasks_out


def _build_compare_suite_rows(
    comp_suites: list[dict[str, Any]],
    runs_out: list[dict[str, Any]],
    baseline_idx: int,
) -> list[dict[str, Any]]:
    suites_out: list[dict[str, Any]] = []
    for srow in comp_suites:
        s_runs = srow["runs"]
        base_s = s_runs[baseline_idx]
        s_cells = [
            {
                "run_id": runs_out[idx]["id"],
                "planned": int(scell["planned"]),
                "valid": int(scell["valid"]),
                "success": int(scell["success"]),
                "invalid": int(scell["invalid"]),
                "pass_rate": scell["success_rate"],
                "delta_pass_rate_pp": _delta_val(
                    scell["success_rate"],
                    base_s["success_rate"],
                    is_baseline=(idx == baseline_idx),
                    scale=100.0,
                ),
                "avg_tokens": scell["avg_tokens"],
                "avg_rounds": scell["avg_rounds"],
            }
            for idx, scell in enumerate(s_runs)
        ]
        suites_out.append({"suite": str(srow["suite"]), "cells": s_cells})
    return suites_out


def _dataset_from_hub_payload(bid: str, payload: dict[str, Any], path: Path) -> RunDataset:
    episodes: list[EpisodeRecord] = []
    for r in payload.get("runs") or []:
        rm = r.get("metrics") or {}
        r_state = str(r.get("state") or "pending")
        if r.get("accepted") is False or r.get("classification") == "invalid":
            cls: str | None = "invalid"
        elif r_state == "completed" and r.get("success") is True:
            cls = "success"
        elif r_state == "completed" and r.get("success") is False:
            cls = "task_failure"
        else:
            cls = r.get("classification")
        episodes.append(
            EpisodeRecord(
                task=str(r.get("task") or f"task_{r.get('index')}"),
                suite=str(r.get("suite") or "default"),
                seed=int(r.get("seed") or 0),
                repeat=int(r.get("repeat") or 0),
                state=r_state,
                classification=cls,
                steps=int(r["steps"]) if isinstance(r.get("steps"), (int, float)) else None,
                max_steps=int(r["max_steps"]) if isinstance(r.get("max_steps"), (int, float)) else None,
                http_attempts=_optional_int(rm.get("http_attempts")),
                model_rounds=_optional_int(rm.get("model_rounds")),
                tool_calls=_optional_int(r.get("tool_calls")),
                total_tokens=_optional_int(rm.get("total_tokens")),
                input_tokens=_optional_int(rm.get("input_tokens")),
                cached_tokens=_optional_int(rm.get("cached_tokens")),
                output_tokens=_optional_int(rm.get("output_tokens")),
                reasoning_tokens=_optional_int(rm.get("reasoning_tokens")),
                elapsed_s=float(r["elapsed_s"]) if isinstance(r.get("elapsed_s"), (int, float)) else None,
            )
        )
    return RunDataset(
        label=str(payload.get("batch_name") or path.name),
        run_id=bid,
        run_dir=path,
        model=str(payload.get("model") or "unknown"),
        provider=str(payload.get("provider") or "—"),
        harness=str(payload.get("baseline") or "default"),
        benchmark=str(payload.get("benchmark") or "eval"),
        taskset=str(payload.get("taskset") or "—"),
        repeats=1,
        concurrency=int(payload.get("client_concurrency") or 1),
        state=str(payload.get("state") or "unknown"),
        episodes=episodes,
    )


def _classify_hub_run_outcome(r: dict[str, Any]) -> str:
    r_state = r.get("state")
    if r.get("accepted") is False or r.get("classification") == "invalid":
        return "invalid"
    if r_state == "completed" and r.get("success") is True:
        return "success"
    if r_state == "completed" and r.get("success") is False:
        return "failure"
    if r_state in ("blocked", "interrupted", "needs_review"):
        return str(r_state)
    if r_state in ACTIVE_STATES:
        return "running"
    return "pending"


def build_web_comparison(
    selected_ids: list[str],
    payloads: list[dict[str, Any]],
    paths: list[Path],
    meta_map: dict[str, dict[str, Any]],
    *,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """Unified Hub comparison delegating core run comparison to `exp_runner.compare.build_comparison`."""
    datasets = [_dataset_from_hub_payload(bid, payload, path) for bid, payload, path in zip(selected_ids, payloads, paths, strict=True)]
    ws = workspace if workspace is not None else (paths[0].parent if paths else Path.cwd())
    comp = build_comparison(datasets, ws=ws)
    overall_list: list[dict[str, Any]] = comp["overall"]
    shared_list: list[dict[str, Any]] = comp["shared"]

    batch_summaries: list[dict[str, Any]] = []
    suite_map: OrderedDict[str, dict[str, dict[str, int]]] = OrderedDict()
    task_map: OrderedDict[str, dict[str, Any]] = OrderedDict()
    configs: list[dict[str, Any]] = []

    for bid, payload, path, overall, shared in zip(selected_ids, payloads, paths, overall_list, shared_list, strict=True):
        runs = payload.get("runs") or []
        m = payload.get("metrics") or {}
        valid = int(overall["valid"])
        succ = int(overall["success"])
        inv = int(overall["invalid"])
        running_cnt = sum(1 for r in runs if r.get("state") in ACTIVE_STATES)
        dur_vals = [float(r["elapsed_s"]) for r in runs if isinstance(r.get("elapsed_s"), (int, float))]
        meta = meta_map.get(path.name) or {}

        batch_summaries.append(
            {
                "id": bid,
                "name": payload.get("batch_name") or path.name,
                "model": payload.get("model"),
                "baseline": payload.get("baseline"),
                "state": payload.get("state"),
                "tag": meta.get("tag") or "",
                "note": meta.get("note") or "",
                "planned": int(overall["planned"]),
                "valid": valid,
                "success": succ,
                "failure": max(0, valid - succ),
                "invalid": inv,
                "running": running_cnt,
                "pass_rate": overall["success_rate"],
                "shared_tasks": int(shared["shared_tasks"]),
                "shared_macro_acc": shared["macro_success_rate"],
                "avg_steps": overall["avg_steps"],
                "avg_elapsed_s": overall["avg_elapsed_s"],
                "total_elapsed_s": sum(dur_vals) if dur_vals else None,
                "context_window": payload.get("context_window"),
                "pricing": payload.get("pricing"),
                "metrics": m,
            }
        )
        configs.append(load_batch_config(path))

        for r in runs:
            task = str(r.get("task") or f"task_{r.get('index')}")
            suite = str(r.get("suite") or "default")
            repeat = int(r.get("repeat") or 0)
            key = f"{task}::r{repeat}" if repeat > 0 else task

            sb = suite_map.setdefault(suite, {}).setdefault(bid, {"success": 0, "valid": 0, "invalid": 0, "total": 0})
            sb["total"] += 1
            outcome = _classify_hub_run_outcome(r)
            if outcome == "invalid":
                sb["invalid"] += 1
            elif outcome == "success":
                sb["valid"] += 1
                sb["success"] += 1
            elif outcome == "failure":
                sb["valid"] += 1

            t_entry = task_map.setdefault(key, {"key": key, "task": task, "suite": suite, "repeat": repeat, "cells": {}})
            rm = r.get("metrics") or {}
            t_entry["cells"][bid] = {
                "index": r.get("index"),
                "state": r.get("state"),
                "outcome": outcome,
                "steps": r.get("steps"),
                "max_steps": r.get("max_steps"),
                "elapsed_s": r.get("elapsed_s"),
                "total_tokens": rm.get("total_tokens"),
                "input_tokens": rm.get("input_tokens"),
                "cached_tokens": rm.get("cached_tokens"),
                "cache_write_tokens": rm.get("cache_write_tokens"),
                "output_tokens": rm.get("output_tokens"),
                "cache_hit_ratio": rm.get("cache_hit_ratio"),
                "context_peak": rm.get("context_peak"),
                "model_rounds": rm.get("model_rounds"),
                "run_id": r.get("run_id"),
                "source_batch_name": r.get("source_batch_name"),
                "trace_orig_episode": r.get("trace_orig_episode"),
                "error": r.get("error"),
            }

    tasks = []
    for entry in task_map.values():
        outcomes = {c["outcome"] for c in entry["cells"].values() if c["outcome"] in ("success", "failure", "invalid")}
        entry["disagreement"] = len(outcomes) > 1
        tasks.append(entry)

    return {
        "batches": batch_summaries,
        "suites": [{"suite": s, "by_batch": by_b} for s, by_b in suite_map.items()],
        "tasks": tasks,
        "config_diff": diff_batch_configs(configs),
        "harness_diff": comp["harness_diff"],
    }


def summarize_environments(runs: Sequence[RunCatalogEntry | dict[str, Any]]) -> list[dict[str, Any]]:
    raw_runs = [r.to_trace_dict() if isinstance(r, RunCatalogEntry) else r for r in runs]
    active = [r for r in raw_runs if not r.get("archived_ui")]
    pool = active if active else list(raw_runs)
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in pool:
        benchmark = str(r.get("benchmark") or "unknown")
        taskset = _norm_named_str(r.get("taskset"))
        env_key = str(r.get("env_key") or (taskset if taskset else f"{benchmark}/(untagged)"))
        groups.setdefault(env_key, []).append(r)

    environments: list[dict[str, Any]] = []
    for env_key, grp in groups.items():
        environments.append(_summarize_single_environment(env_key, grp))

    environments.sort(
        key=lambda e: (
            0 if e["valid_run_count"] > 0 else 1,
            -e["valid_run_count"],
            -e["run_count"],
            e["env_key"],
        )
    )
    return environments


def _summarize_single_environment(env_key: str, grp: list[dict[str, Any]]) -> dict[str, Any]:
    benchmark = str(grp[0].get("benchmark") or "unknown")
    taskset = _norm_named_str(grp[0].get("taskset"))
    valid_runs = [r for r in grp if ((r.get("stats") or {}).get("valid") or 0) > 0]
    complete_runs = [r for r in grp if bool((r.get("stats") or {}).get("is_complete_valid"))]
    running_count = sum(1 for r in grp if r.get("is_running"))

    best_pass_rate: float | None = None
    best_run_id: str | None = None
    rated = [r for r in valid_runs if isinstance((r.get("stats") or {}).get("pass_rate"), (int, float))]
    if rated:
        best_run = max(
            rated,
            key=lambda r: (
                float((r.get("stats") or {}).get("pass_rate") or 0.0),
                1 if (r.get("stats") or {}).get("is_complete_valid") else 0,
                int((r.get("stats") or {}).get("valid") or 0),
                _iso_to_ts(r.get("started_at")),
            ),
        )
        best_pass_rate = float((best_run.get("stats") or {})["pass_rate"])
        best_run_id = str(best_run["id"])

    models = sorted({str((r.get("settings") or {}).get("model") or "").strip() for r in grp if str((r.get("settings") or {}).get("model") or "").strip()})
    protocols = sorted({str((r.get("settings") or {}).get("protocol") or "").strip() for r in grp if str((r.get("settings") or {}).get("protocol") or "").strip()})
    dated = [r["started_at"] for r in grp if isinstance(r.get("started_at"), str) and r["started_at"]]
    return {
        "env_key": env_key,
        "benchmark": benchmark,
        "taskset": taskset,
        "run_count": len(grp),
        "valid_run_count": len(valid_runs),
        "complete_run_count": len(complete_runs),
        "running_count": running_count,
        "best_pass_rate": best_pass_rate,
        "best_run_id": best_run_id,
        "models": models,
        "protocols": protocols,
        "latest_started_at": max(dated, key=_iso_to_ts) if dated else None,
    }


class RunCatalogService:
    """Single source of truth for run discovery, metadata persistence, and cross-run comparison."""

    def __init__(
        self,
        *,
        workspace: Path | None = None,
        watch_roots: Sequence[Path] = (),
        explicit_entries: Sequence[tuple[Path, str]] = (),
        allowed_external_roots: Sequence[Path] = (),
        readonly: bool = False,
        scan_ttl_s: float = 2.0,
        meta_file_fn: Callable[[], Path | None] | None = None,
        compare_cache: BoundedLRUCache[str, tuple[str, RunDataset, Any]] | None = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve() if workspace is not None else None
        self.watch_roots = [Path(p).expanduser().resolve() for p in watch_roots]
        self.explicit_entries = [(Path(p).expanduser().resolve(), lbl or Path(p).name) for p, lbl in explicit_entries]
        self.readonly = readonly
        self.scan_ttl_s = max(0.0, float(scan_ttl_s))
        self._meta_file_fn = meta_file_fn
        self.path_guard = PathContainmentGuard.from_roots(
            self.watch_roots,
            workspace=self.workspace,
            explicit_paths=[p for p, _ in self.explicit_entries],
            allowed_roots=allowed_external_roots,
        )
        self.compare_cache = compare_cache if compare_cache is not None else BoundedLRUCache(maxsize=32)
        self._lock = threading.RLock()
        self._last_scan = 0.0
        self._cached_runs: tuple[RunCatalogEntry, ...] = ()
        self._by_id: dict[str, RunCatalogEntry] = {}
        self._by_batch_id: dict[str, RunCatalogEntry] = {}
        self._by_name: dict[str, RunCatalogEntry] = {}

    @property
    def watch_mode(self) -> bool:
        return bool(self.watch_roots)

    def resolve_metadata_store_path(self) -> Path | None:
        if self._meta_file_fn is not None:
            return self._meta_file_fn()
        batches = {batch_id(p): p for p, _ in self.explicit_entries}
        return resolve_metadata_store_path(self.workspace, self.watch_roots, batches)

    def load_metadata(self) -> dict[str, dict[str, Any]]:
        return load_hub_metadata(self.resolve_metadata_store_path())

    def invalidate_scan_cache(self) -> None:
        with self._lock:
            self._last_scan = 0.0

    def _scan_watch_roots(self) -> list[tuple[Path, str]]:
        candidates: list[tuple[Path, str]] = []
        seen: set[Path] = set()

        def add(p: Path, hint: str) -> None:
            try:
                rp = p.resolve()
            except OSError:
                return
            if rp not in seen and _is_run_or_store_dir(rp):
                seen.add(rp)
                candidates.append((rp, hint))

        for root in self.watch_roots:
            if not root.is_dir():
                continue
            if _is_run_or_store_dir(root):
                add(root, root.parent.name)
                continue
            _scan_dir_two_levels(
                root,
                lambda p, r=root: add(p, r.name if p.parent == r else p.parent.name),
                predicate=_is_run_or_store_dir,
                skip_subdirs=_SKIP_SUBDIRS,
            )
            for cand in self.path_guard.load_contained_registered_paths(root / "registered_paths.json"):
                add(cand, cand.parent.name)

        for ep, _lbl in self.explicit_entries:
            add(ep, ep.parent.name)
        return candidates

    def enumerate_watch_run_entries(self) -> list[tuple[str, Path, str]]:
        candidates = self._scan_watch_roots()
        used_ids: set[str] = set()
        entries: list[tuple[str, Path, str]] = []
        for rp, hint in candidates:
            rid = _allocate_unique_run_id(rp.name, hint, used_ids)
            entries.append((rid, rp, hint))
        return entries

    def _build_entry(
        self,
        rid: str,
        rp: Path,
        hint: str,
        meta_map: dict[str, dict[str, Any]],
        *,
        label_override: str | None = None,
    ) -> RunCatalogEntry:
        rec = _inspect_run_dir(rid, rp, hint)
        m = meta_map.get(rec["name"]) or meta_map.get(rec["id"]) or {}
        settings = rec["settings"]
        return RunCatalogEntry(
            run_id=str(rec["id"]),
            batch_id=batch_id(rp),
            name=str(rec["name"]),
            label=label_override or str(rec["label"]),
            root=rp,
            source_kind=_detect_catalog_source_kind(rp),
            benchmark=str(rec["benchmark"]),
            taskset=rec.get("taskset"),
            env_key=str(rec["env_key"]),
            model=str(settings.get("model") or ""),
            protocol=settings.get("protocol"),
            status=str(rec["status"]),
            is_running=bool(rec["is_running"]),
            started_at=rec.get("started_at"),
            updated_at=rec.get("updated_at"),
            stamp=str(rec["stamp"]),
            stats=rec["stats"],
            settings=settings,
            settings_summary=str(rec.get("settings_summary") or ""),
            description=str(rec.get("description") or ""),
            tag=raw_tag if isinstance((raw_tag := m.get("tag")), str) else "",
            note=raw_note if isinstance((raw_note := m.get("note")), str) else "",
            pinned=bool(m.get("pinned", False)),
            archived_ui=bool(m.get("archived_ui", False)),
            meta_updated_at=raw_upd if isinstance((raw_upd := m.get("updated_at")), str) else None,
        )

    def list_runs(self, *, force_refresh: bool = False) -> tuple[RunCatalogEntry, ...]:
        """Single TTL-cached directory scan returning sorted canonical RunCatalogEntry items."""
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._last_scan > 0.0 and (now - self._last_scan) < self.scan_ttl_s:
                return self._cached_runs

        meta_map = self.load_metadata()
        entries = self.enumerate_watch_run_entries()
        runs = [self._build_entry(rid, rp, hint, meta_map) for rid, rp, hint in entries]
        runs.sort(
            key=lambda r: (
                1 if r.archived_ui else 0,
                0 if r.is_running else 1,
                0 if r.pinned else 1,
                -_iso_to_ts(r.started_at),
            )
        )
        frozen = tuple(runs)
        with self._lock:
            self._cached_runs = frozen
            self._by_id = {r.run_id: r for r in frozen}
            self._by_batch_id = {r.batch_id: r for r in frozen}
            self._by_name = {}
            for r in frozen:
                self._by_name.setdefault(r.name, r)
            self._last_scan = time.monotonic()
        return frozen

    def get_run(self, run_id_or_name: str, *, allow_refresh: bool = True) -> RunCatalogEntry | None:
        """O(1) cached lookup by run_id, batch_id, or directory name."""
        with self._lock:
            if self._last_scan > 0.0:
                hit = (
                    self._by_id.get(run_id_or_name)
                    or self._by_batch_id.get(run_id_or_name)
                    or self._by_name.get(run_id_or_name)
                )
                if hit is not None:
                    return hit
        if not allow_refresh:
            return None
        self.list_runs(force_refresh=True)
        with self._lock:
            return (
                self._by_id.get(run_id_or_name)
                or self._by_batch_id.get(run_id_or_name)
                or self._by_name.get(run_id_or_name)
            )

    def update_metadata(
        self,
        run_id_or_name: str,
        *,
        tag: str | None = None,
        note: str | None = None,
        pinned: bool | None = None,
        archived_ui: bool | None = None,
        target_path: Path | None = None,
    ) -> dict[str, Any]:
        if self.readonly:
            raise PermissionError("Viewer is running in strict read-only mode")
        path = target_path
        if path is None:
            entry = self.get_run(run_id_or_name)
            if entry is None:
                raise KeyError(f"Unknown run: {run_id_or_name}")
            path = entry.root
        result = update_hub_metadata(
            self.resolve_metadata_store_path(),
            path.name,
            tag=tag,
            note=note,
            pinned=pinned,
            archived_ui=archived_ui,
            run_path=path,
            workspace=self.workspace,
        )
        self.invalidate_scan_cache()
        return result

    def summarize_environments(self, runs: Sequence[RunCatalogEntry | dict[str, Any]]) -> list[dict[str, Any]]:
        return summarize_environments(runs)

    def _resolve_compare_workspace(self) -> Path:
        if self.workspace is not None:
            return self.workspace
        for wr in self.watch_roots:
            if (wr.parent / "configs" / "tasksets").is_dir():
                return wr.parent
            if (wr / "configs" / "tasksets").is_dir():
                return wr
        if self.watch_roots:
            return self.watch_roots[0].parent
        if self.explicit_entries:
            return self.explicit_entries[0][0].parent
        return Path.cwd()

    def _resolve_compare_runs(self, requested_run_ids: Sequence[str]) -> list[tuple[dict[str, Any], str]]:
        distinct_ids: list[str] = []
        for raw in requested_run_ids:
            rid = str(raw or "").strip()
            if rid and rid not in distinct_ids:
                distinct_ids.append(rid)
        if not distinct_ids:
            raise HTTPException(400, "Provide between 1 and 8 run ids in 'runs'")
        if len(distinct_ids) > 8:
            raise HTTPException(400, "At most 8 distinct runs can be compared at once")

        if self.watch_mode:
            return self._resolve_watch_compare_runs(distinct_ids)
        return self._resolve_explicit_compare_runs(distinct_ids)

    def _resolve_watch_compare_runs(self, distinct_ids: list[str]) -> list[tuple[dict[str, Any], str]]:
        runs = self.list_runs()
        by_id = {r.run_id: r for r in runs}
        by_name: dict[str, RunCatalogEntry] = {}
        for r in runs:
            by_name.setdefault(r.name, r)

        if any((req not in by_id and req not in by_name) for req in distinct_ids):
            runs = self.list_runs(force_refresh=True)
            by_id = {r.run_id: r for r in runs}
            by_name = {}
            for r in runs:
                by_name.setdefault(r.name, r)

        resolved: list[tuple[dict[str, Any], str]] = []
        seen_canonical: set[str] = set()
        for req_id in distinct_ids:
            matched = by_id.get(req_id) or by_name.get(req_id)
            if matched is None:
                raise HTTPException(404, f"Run not found: {req_id}")
            if matched.run_id not in seen_canonical:
                seen_canonical.add(matched.run_id)
                resolved.append((matched.to_trace_dict(), f"{matched.run_id}__"))
        return resolved

    def _resolve_explicit_compare_runs(self, distinct_ids: list[str]) -> list[tuple[dict[str, Any], str]]:
        meta_map = self.load_metadata()
        explicit_rows: list[tuple[dict[str, Any], str]] = []
        used_explicit_ids: set[str] = set()
        for idx, (rp, lbl) in enumerate(self.explicit_entries):
            rid = rp.name if rp.name not in used_explicit_ids else f"r{idx}_{rp.name}"
            used_explicit_ids.add(rid)
            entry = self._build_entry(rid, rp, rp.parent.name, meta_map, label_override=lbl)
            prefix = "" if len(self.explicit_entries) == 1 else f"r{idx}__"
            explicit_rows.append((entry.to_trace_dict(), prefix))

        resolved: list[tuple[dict[str, Any], str]] = []
        seen_roots: set[str] = set()
        for req_id in distinct_ids:
            match = next(
                (
                    (row, prefix)
                    for row, prefix in explicit_rows
                    if req_id in (row["id"], row["name"], row["label"])
                ),
                None,
            )
            if match is None:
                raise HTTPException(404, f"Run not found: {req_id}")
            if match[0]["root"] not in seen_roots:
                seen_roots.add(match[0]["root"])
                resolved.append(match)
        return resolved

    def _load_compare_run_cached(
        self,
        run_root: Path,
        id_prefix: str,
    ) -> tuple[RunDataset, Any]:
        stamp = _compare_stamp(run_root)
        cache_key = f"{run_root}|{id_prefix}"
        cached = self.compare_cache.get(cache_key)
        if cached and cached[0] == stamp:
            return cached[1], cached[2]

        dataset = load_run_dataset(run_root)
        ep_lookup = _build_lightweight_episode_lookup(run_root, id_prefix)
        if str(dataset.state or "").lower() in ("completed", "finished"):
            self.compare_cache.put(cache_key, (stamp, dataset, ep_lookup))
        return dataset, ep_lookup

    def compare_runs(
        self,
        requested_run_ids: Sequence[str],
        *,
        baseline: str | None = None,
    ) -> dict[str, Any]:
        """Authoritative cross-run comparison backed by `exp_runner.compare.{load_run_dataset,build_comparison}`."""
        resolved = self._resolve_compare_runs(requested_run_ids)
        ws = self._resolve_compare_workspace()

        def _load_item(item: tuple[dict[str, Any], str]) -> tuple[RunDataset, Any]:
            run_info, id_prefix = item
            try:
                return self._load_compare_run_cached(Path(run_info["root"]), id_prefix)
            except (ValueError, FileNotFoundError, OSError) as exc:
                raise HTTPException(400, f"Cannot compare run {run_info['id']}: {exc}") from exc

        if len(resolved) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(resolved))) as pool:
                loaded = list(pool.map(_load_item, resolved))
        else:
            loaded = [_load_item(resolved[0])]

        datasets = [
            dc_replace(ds, label=run_info["label"])
            for (run_info, _), (ds, _) in zip(resolved, loaded, strict=True)
        ]
        ep_lookups = [ep_lkp for _, ep_lkp in loaded]
        comp = build_comparison(datasets, ws=ws)

        baseline_idx = 0
        if baseline:
            for idx, (run_info, _) in enumerate(resolved):
                if baseline in (run_info["id"], run_info["name"], run_info["label"]):
                    baseline_idx = idx
                    break
        baseline_id = str(resolved[baseline_idx][0]["id"])

        improved, regressed, tied, comparable = _compute_baseline_tallies(comp["tasks"], len(resolved), baseline_idx)
        runs_out = _assemble_compare_runs(
            resolved,
            datasets,
            comp["overall"],
            comp["shared"],
            baseline_idx,
            improved,
            regressed,
            tied,
            comparable,
        )
        return {
            "generated_at": utc_now_iso(),
            "baseline_id": baseline_id,
            "warnings": _compute_compare_warnings(runs_out),
            "runs": runs_out,
            "harness_diff": comp["harness_diff"],
            "suites": _build_compare_suite_rows(comp["suites"], runs_out, baseline_idx),
            "tasks": _build_compare_task_rows(comp["tasks"], runs_out, datasets, ep_lookups, baseline_idx),
        }


def _allocate_unique_run_id(base: str, hint: str, used_ids: set[str]) -> str:
    rid = base
    if rid in used_ids:
        s_parent = re.sub(r"[^a-zA-Z0-9_-]", "_", hint or "run")
        rid = f"{s_parent}-{base}"
    if not re.match(r"^[a-zA-Z0-9_-]+$", rid) or "__" in rid:
        rid = re.sub(r"[^a-zA-Z0-9_-]", "_", rid.replace("__", "_"))
    while rid in used_ids:
        rid = f"{rid}_1"
    used_ids.add(rid)
    return rid


def _assemble_compare_runs(
    resolved: list[tuple[dict[str, Any], str]],
    datasets: list[RunDataset],
    overall_list: list[dict[str, Any]],
    shared_list: list[dict[str, Any]],
    baseline_idx: int,
    improved: list[int],
    regressed: list[int],
    tied: list[int],
    comparable: list[int],
) -> list[dict[str, Any]]:
    base_overall = overall_list[baseline_idx]
    base_shared = shared_list[baseline_idx]
    runs_out: list[dict[str, Any]] = []
    for idx, ((run_info, _), ds, overall, shared) in enumerate(
        zip(resolved, datasets, overall_list, shared_list, strict=True)
    ):
        is_base = idx == baseline_idx
        valid = int(overall["valid"])
        success = int(overall["success"])
        pass_rate = overall["success_rate"]
        shared_macro_acc = shared["macro_success_rate"]
        oracle_assisted = bool(ds.oracle_assisted or (run_info.get("settings") or {}).get("oracle_assisted"))
        settings_copy = dict(run_info.get("settings") or {})
        settings_copy["oracle_assisted"] = oracle_assisted
        is_running = bool(run_info.get("is_running")) or str(ds.state or "").lower() in _RUNNING_STATES

        runs_out.append(
            {
                "id": str(run_info["id"]),
                "name": str(run_info["name"]),
                "label": str(run_info["label"]),
                "benchmark": str(run_info["benchmark"]),
                "taskset": run_info.get("taskset"),
                "env_key": str(run_info["env_key"]),
                "model": str(settings_copy.get("model") or _short_model(ds.model) or ds.model),
                "protocol": settings_copy.get("protocol"),
                "harness": str(ds.harness),
                "status": str(run_info.get("status") or ds.state),
                "is_running": is_running,
                "started_at": run_info.get("started_at"),
                "repeats": int(ds.repeats),
                "concurrency": int(ds.concurrency),
                "tag": str(run_info.get("tag") or ""),
                "note": str(run_info.get("note") or ""),
                "pinned": bool(run_info.get("pinned", False)),
                "oracle_assisted": oracle_assisted,
                "is_baseline": is_base,
                "settings": settings_copy,
                "planned": int(overall["planned"]),
                "valid": valid,
                "success": success,
                "failed": max(0, valid - success),
                "invalid": int(overall["invalid"]),
                "pass_rate": pass_rate,
                "shared_tasks": int(shared["shared_tasks"]),
                "shared_macro_acc": shared_macro_acc,
                "avg_steps": overall["avg_steps"],
                "avg_rounds": overall["avg_rounds"],
                "avg_tokens": overall["avg_tokens"],
                "avg_output_tokens": overall["avg_output_tokens"],
                "cache_hit_ratio": overall["cache_hit_ratio"],
                "avg_elapsed_s": overall["avg_elapsed_s"],
                "delta_pass_rate_pp": _delta_val(pass_rate, base_overall["success_rate"], is_baseline=is_base, scale=100.0),
                "delta_shared_pp": _delta_val(shared_macro_acc, base_shared["macro_success_rate"], is_baseline=is_base, scale=100.0),
                "delta_avg_steps": _delta_val(overall["avg_steps"], base_overall["avg_steps"], is_baseline=is_base),
                "delta_avg_rounds": _delta_val(overall["avg_rounds"], base_overall["avg_rounds"], is_baseline=is_base),
                "delta_avg_tokens": _delta_val(overall["avg_tokens"], base_overall["avg_tokens"], is_baseline=is_base),
                "delta_avg_elapsed_s": _delta_val(overall["avg_elapsed_s"], base_overall["avg_elapsed_s"], is_baseline=is_base),
                "improved_tasks": improved[idx],
                "regressed_tasks": regressed[idx],
                "tied_tasks": tied[idx],
                "comparable_tasks": comparable[idx],
            }
        )
    return runs_out


__all__ = [
    "ACTIVE_STATES",
    "RunCatalogEntry",
    "RunCatalogService",
    "RunSourceKind",
    "SECRET_KEY_RE",
    "SECRET_TEXT_RE",
    "_describe_run",
    "_discover_watched_run_dirs",
    "_inspect_run_dir",
    "_is_batch_dir",
    "_is_run_or_store_dir",
    "_project_verified",
    "_quick_batch_status",
    "_quick_stats_from_disk",
    "_resolve_workspace_allowed_roots",
    "_resolve_workspace_watch_roots",
    "_resolve_workspace_work_dirs",
    "_state_signature",
    "_verified_plan",
    "_workdir_stamp",
    "build_web_comparison",
    "diff_batch_configs",
    "enrich_batch_card",
    "has_batch_logs",
    "list_batch_logs",
    "list_workspace_recipes",
    "load_batch_config",
    "load_hub_metadata",
    "read_batch_log",
    "resolve_metadata_store_path",
    "sanitize_obj",
    "sanitize_text",
    "summarize_environments",
    "update_hub_metadata",
]
