"""Overlay garbage collection, protection discovery, listing, and base-venv reference tracking (stdlib-only)."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from ..fs_lock import ByteFsAdvisoryLock, bytefs_lock
from .base_venv import (
    _SAFE_LABEL_RE,
    OVERLAY_BINDING_FILENAME,
    OVERLAY_MANIFEST_FILENAME,
    _read_json_quiet,
    _rmtree_readonly,
    overlay_dir_for_python,
    resolve_latest_overlay,
    resolve_overlay_root,
)

logger = logging.getLogger(__name__)

_PRUNED_WALK_SUBDIRS = frozenset({"episodes", "artifacts", "frozen_tasks", "reports", "slots", "configs", "runs"})


def _extract_overlay_ids_from_doc(doc: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for candidate in (
        doc.get("overlay_id"),
        (doc.get("runtime") or {}).get("overlay_id") if isinstance(doc.get("runtime"), dict) else None,
        (doc.get("runtime_evidence") or {}).get("overlay_id") if isinstance(doc.get("runtime_evidence"), dict) else None,
    ):
        if isinstance(candidate, str) and candidate:
            ids.add(candidate)
    return ids


def _safe_run_lock_filename(run_id: str) -> str:
    try:
        from ..run_store.ownership import safe_lock_filename

        return safe_lock_filename(run_id)
    except Exception:
        cleaned = _SAFE_LABEL_RE.sub("_", str(run_id)).strip("._")
        return f"{cleaned}.lock" if cleaned else ""


def _resolve_dynamic_lock_dirs(man_doc: dict[str, Any], lock_dir: Path | None) -> list[Path]:
    candidate_lock_dirs: list[Path] = []
    raw_rt = man_doc.get("runtime")
    rt_cfg: dict[str, Any] = raw_rt if isinstance(raw_rt, dict) else {}
    raw_ld = rt_cfg.get("lock_dir")
    if raw_ld:
        candidate_lock_dirs.append(Path(str(raw_ld)).expanduser())
    if lock_dir is not None:
        candidate_lock_dirs.append(lock_dir)
    if os.environ.get("ROBOT_EXP_LOCK_DIR"):
        candidate_lock_dirs.append(Path(os.environ["ROBOT_EXP_LOCK_DIR"]).expanduser())
    if not candidate_lock_dirs:
        try:
            from ..run_store.ownership import resolve_lock_dir

            candidate_lock_dirs.append(resolve_lock_dir(rt_cfg, lock_dir=lock_dir))
        except Exception:
            xdg = os.environ.get("XDG_STATE_HOME")
            base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "state")
            candidate_lock_dirs.append(base / "robot_gpt" / "run_locks")
    return candidate_lock_dirs


def _is_dynamic_run_unfinished(run_dir: Path, man_doc: dict[str, Any]) -> tuple[bool, str]:
    """Return `(has_unfinished_work, state_label)` using the canonical projector when full manifest exists."""
    rc = _read_json_quiet(run_dir / "run_control.json")
    ctrl_state = rc.get("control_state")
    if isinstance(man_doc.get("jobs"), list):
        try:
            from ..run_store.projector import project_dynamic_run

            snap = project_dynamic_run(run_dir, manifest=man_doc, liveness="none", trust_consistent_views=True)
            c = snap.counts
            has_unfinished = snap.run_state != "completed" or any(
                v > 0
                for v in (
                    c.pending_jobs,
                    c.running_jobs,
                    c.retry_wait_jobs,
                    c.blocked_jobs,
                    c.interrupted_jobs,
                    c.needs_review_jobs,
                    c.archive_pending,
                )
            )
            return has_unfinished, str(snap.run_state)
        except Exception as exc:
            logger.debug("Projector inspection fallback for %s: %s", run_dir, exc)

    ws_doc = _read_json_quiet(run_dir / "worklist_state.json")
    raw_counts = ws_doc.get("counts")
    counts: dict[str, Any] = raw_counts if isinstance(raw_counts, dict) else {}
    has_unfinished_fallback = ctrl_state != "completed" or any(
        int(counts.get(k, 0) or 0) > 0
        for k in (
            "pending_jobs",
            "running_jobs",
            "retry_wait_jobs",
            "blocked_jobs",
            "interrupted_jobs",
            "needs_review_jobs",
            "archive_pending",
        )
    )
    return has_unfinished_fallback, str(ctrl_state or "unknown")


def _discover_run_dirs_for_cleanup(root: Path, work_dirs: Path) -> list[Path]:
    """Bounded discovery of run directories across work_dirs and registered external paths."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen and rp.is_dir():
            seen.add(rp)
            found.append(rp)

    scan_roots: list[Path] = []
    for cand in (work_dirs, root / "work_dirs"):
        rc = cand.resolve()
        if rc.is_dir() and rc not in scan_roots:
            scan_roots.append(rc)

    for sroot in scan_roots:
        for dirpath, dirnames, filenames in os.walk(sroot, topdown=True, followlinks=False):
            dp = Path(dirpath)
            if dp != sroot and ("experiment.json" in filenames or "manifest.json" in filenames):
                _add(dp)
                dirnames[:] = []
                continue
            dirnames[:] = [
                d
                for d in dirnames
                if d not in _PRUNED_WALK_SUBDIRS and not d.startswith(("worker_", "."))
            ]

    reg_candidates = [root / "work_dirs" / "registered_paths.json", work_dirs / "registered_paths.json"]
    seen_reg: set[Path] = set()
    for reg_file in reg_candidates:
        rp = reg_file.resolve()
        if rp in seen_reg or not rp.is_file():
            continue
        seen_reg.add(rp)
        ext_doc = _read_json_quiet(rp)
        for raw_p in ext_doc.get("paths") or []:
            p = Path(str(raw_p)).expanduser()
            if p.is_dir():
                _add(p)

    return found


def find_protected_overlay_ids(
    root: Path,
    *,
    overlay_root: Path,
    work_dirs: Path | None = None,
    lock_dir: Path | None = None,
) -> dict[str, list[str]]:
    """Return mapping ``overlay_id -> [reasons]`` for all overlays that MUST NOT be deleted."""
    reasons: dict[str, list[str]] = {}

    def _protect(ov_id: str, reason: str) -> None:
        reasons.setdefault(ov_id, []).append(reason)

    latest = resolve_latest_overlay(overlay_root)
    if latest is not None:
        _protect(latest.name, "LATEST")

    self_ov = overlay_dir_for_python(sys.executable)
    if self_ov is not None and self_ov.parent == overlay_root.resolve():
        _protect(self_ov.name, "current_process")

    wd = work_dirs if work_dirs is not None else (root / "work_dirs")
    for run_dir in _discover_run_dirs_for_cleanup(root, wd):
        exp_doc = _read_json_quiet(run_dir / "experiment.json")
        man_doc = _read_json_quiet(run_dir / "manifest.json")
        ov_ids = _extract_overlay_ids_from_doc(exp_doc) | _extract_overlay_ids_from_doc(man_doc)

        worker_dirs = sorted(p for p in run_dir.glob("worker_*") if p.is_dir())
        for wdir in worker_dirs:
            ov_ids |= _extract_overlay_ids_from_doc(_read_json_quiet(wdir / "manifest.json"))

        if not ov_ids:
            continue

        is_dynamic = (
            (exp_doc.get("scheduler") == "dynamic_worklist" and exp_doc.get("layout_version") == 2)
            or (man_doc.get("scheduler") == "dynamic_worklist" and man_doc.get("layout_version") == 2)
        )
        if is_dynamic:
            run_id = str(man_doc.get("run_id") or exp_doc.get("run_id") or "")
            candidate_lock_dirs = _resolve_dynamic_lock_dirs(man_doc, lock_dir)

            active_lock = False
            if run_id:
                lfn = _safe_run_lock_filename(run_id)
                if lfn:
                    active_lock = any(ByteFsAdvisoryLock.is_held(ld / lfn) for ld in candidate_lock_dirs)

            has_unfinished_work, state_label = _is_dynamic_run_unfinished(run_dir, man_doc)
            if active_lock:
                for ov_id in ov_ids:
                    _protect(ov_id, f"active_lock:{run_dir.name}")
            elif has_unfinished_work:
                for ov_id in ov_ids:
                    _protect(ov_id, f"resumable_run:{run_dir.name}({state_label})")
        else:
            active_worker = any(ByteFsAdvisoryLock.is_held(wdir / ".lock") for wdir in worker_dirs)
            finished = (run_dir / "exit_codes.json").is_file() and all(
                _read_json_quiet(wdir / "live_index.json").get("state") == "finished"
                for wdir in worker_dirs
            )
            if active_worker:
                for ov_id in ov_ids:
                    _protect(ov_id, f"active_worker:{run_dir.name}")
            elif not finished:
                for ov_id in ov_ids:
                    _protect(ov_id, f"resumable_legacy:{run_dir.name}")

    return reasons


def clean_overlays(
    root: Path,
    *,
    overlay_root: Path | None = None,
    runtime_cfg: dict[str, Any] | None = None,
    keep: int = 5,
    dry_run: bool = False,
    work_dirs: Path | None = None,
    lock_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely prune old immutable overlays under an exclusive lock while protecting active/resumable runs."""
    if isinstance(keep, bool) or not isinstance(keep, int) or keep < 0:
        raise ValueError(f"keep must be a nonnegative integer, got {keep!r}")
    root = Path(root).resolve()
    ov_root = (
        Path(overlay_root).expanduser().resolve()
        if overlay_root is not None
        else resolve_overlay_root(root, runtime_cfg)
    )
    if not ov_root.is_dir():
        return {"overlay_root": str(ov_root), "kept": [], "protected": {}, "deleted": [], "dry_run": dry_run}

    wd = work_dirs
    if wd is None:
        raw_wd = (runtime_cfg or {}).get("work_dirs", "work_dirs")
        p = Path(str(raw_wd)).expanduser()
        wd = (p if p.is_absolute() else root / p).resolve()

    ld = lock_dir
    if ld is None and (runtime_cfg or {}).get("lock_dir"):
        ld = Path(str((runtime_cfg or {})["lock_dir"])).expanduser().resolve()

    with bytefs_lock(ov_root / ".overlays.lock", mode="exclusive", timeout_s=None):
        protected = find_protected_overlay_ids(root, overlay_root=ov_root, work_dirs=wd, lock_dir=ld)
        snapshots = [
            p
            for p in ov_root.iterdir()
            if p.is_dir() and not p.is_symlink() and p.name.startswith("build_")
        ]

        def _sort_key(p: Path) -> tuple[str, float, str]:
            man = _read_json_quiet(p / OVERLAY_MANIFEST_FILENAME)
            built = str(man.get("built_at_utc") or "")
            try:
                mtime = p.stat().st_mtime
            except OSError:
                mtime = 0.0
            return (built, mtime, p.name)

        snapshots.sort(key=_sort_key, reverse=True)

        kept: list[str] = []
        deleted: list[str] = []
        for idx, snap in enumerate(snapshots):
            ov_id = snap.name
            if idx < keep or ov_id in protected:
                kept.append(ov_id)
                continue
            if not dry_run:
                _rmtree_readonly(snap)
            deleted.append(ov_id)

    return {
        "overlay_root": str(ov_root),
        "keep": keep,
        "kept": kept,
        "protected": protected,
        "deleted": deleted,
        "dry_run": dry_run,
    }


def collect_referenced_base_prefixes(
    root: Path,
    *,
    overlay_root: Path | None = None,
    runtime_cfg: dict[str, Any] | None = None,
) -> set[Path]:
    """Return resolved base-venv prefixes referenced by any existing Thin Overlay binding."""
    ov_root = (
        Path(overlay_root).expanduser().resolve()
        if overlay_root is not None
        else resolve_overlay_root(root, runtime_cfg)
    )
    refs: set[Path] = set()
    if not ov_root.is_dir():
        return refs
    for snap in ov_root.iterdir():
        if not snap.is_dir() or snap.is_symlink() or not snap.name.startswith("build_"):
            continue
        for bind_file in snap.rglob(OVERLAY_BINDING_FILENAME):
            doc = _read_json_quiet(bind_file)
            bp = doc.get("base_prefix")
            if isinstance(bp, str) and bp:
                refs.add(Path(bp).expanduser().resolve())
            for sp in doc.get("base_site_packages") or []:
                if isinstance(sp, str) and sp:
                    refs.add(Path(sp).expanduser().resolve())
    return refs


def list_overlays(
    root: Path,
    *,
    overlay_root: Path | None = None,
    runtime_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """List published overlay snapshots with metadata and LATEST marker."""
    root = Path(root).resolve()
    ov_root = (
        Path(overlay_root).expanduser().resolve()
        if overlay_root is not None
        else resolve_overlay_root(root, runtime_cfg)
    )
    if not ov_root.is_dir():
        return []
    latest = resolve_latest_overlay(ov_root)
    latest_name = latest.name if latest is not None else None
    rows: list[dict[str, Any]] = []
    for p in sorted(ov_root.iterdir()):
        if not p.is_dir() or p.is_symlink() or not p.name.startswith("build_"):
            continue
        man = _read_json_quiet(p / OVERLAY_MANIFEST_FILENAME)
        native_bindings = (
            sorted(q.name for q in (p / "native").iterdir() if q.is_dir()) if (p / "native").is_dir() else []
        )
        rows.append(
            {
                "overlay_id": p.name,
                "path": str(p),
                "is_latest": p.name == latest_name,
                "built_at_utc": man.get("built_at_utc"),
                "git_head": man.get("git_head"),
                "harness_version": man.get("harness_version"),
                "has_planner": (p / "planner" / "bin" / "python").exists(),
                "native_bindings": native_bindings,
            }
        )
    return rows


def _read_runtime_local_cfg_minimal(root: Path) -> dict[str, Any]:
    """Read configs/runtime.local.yaml (or runtime.example.yaml fallback) using PyYAML or minimal stdlib fallback."""
    cfg_path = root / "configs" / "runtime.local.yaml"
    if not cfg_path.is_file():
        cfg_path = root / "configs" / "runtime.example.yaml"
    if not cfg_path.is_file():
        return {}
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        parsed: dict[str, Any] = {}
        for line in cfg_path.read_text(encoding="utf-8").splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped or ":" not in stripped or line[0].isspace():
                continue
            k, v = stripped.split(":", 1)
            val = v.strip().strip("'\"")
            if val:
                parsed[k.strip()] = val
        return parsed
