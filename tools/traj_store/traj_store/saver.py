"""Top-level orchestration for independent raw / ATIF / video packing and save_report.json."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from traj_store.config import (
    SAVE_REPORT_FILENAME,
    StorageConfig,
    atomic_write_json,
    file_lock,
    fsync_directory,
    make_episode_file_key,
    make_episode_key,
    reconcile_store_config,
    store_meta_lock,
    utc_now_iso,
)
from traj_store.raw_writer import write_raw_session

OutputState = Literal["pending", "complete", "partial", "failed"]
_VIDEO_CHUNK_BYTES = 1024 * 1024
_EXCLUDED_DISCOVERY_DIRS = {
    "raw",
    "atif",
    "data",
    "viz",
    "frozen_assets",
    "reports",
    "configs",
    "logs",
}


@dataclass(frozen=True)
class OutputStatus:
    status: OutputState
    path: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None
    error: str | None = None
    skipped: bool = False
    updated_at_utc: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "error": self.error,
            "skipped": self.skipped,
            "updated_at_utc": self.updated_at_utc,
        }


@dataclass(frozen=True)
class PackResult:
    episode_key: str
    episode_file_key: str
    session_dir: Path
    outputs: dict[str, OutputStatus]

    @property
    def ok(self) -> bool:
        return all(item.status in {"complete", "partial"} for item in self.outputs.values())


@dataclass(frozen=True)
class RunPackReport:
    run_id: str
    run_dir: Path
    store_root: Path
    episodes: list[PackResult]
    compact_report: Any | None = None

    @property
    def failed_count(self) -> int:
        return sum(1 for ep in self.episodes if not ep.ok)

    @property
    def succeeded_count(self) -> int:
        return sum(1 for ep in self.episodes if ep.ok)

    @property
    def ok(self) -> bool:
        return self.failed_count == 0


@dataclass(frozen=True)
class DiscoveredSession:
    session_dir: Path
    run_meta: dict[str, Any]


@dataclass
class _BatchEpisodeWork:
    episode_key: str
    episode_file_key: str
    session_dir: Path
    enriched_meta: dict[str, Any]
    existing_outputs: dict[str, dict[str, Any]]
    outputs: dict[str, OutputStatus] = field(default_factory=dict)
    report_outputs: dict[str, OutputStatus] = field(default_factory=dict)
    pending_record: Any | None = None


AtifHandler = Callable[
    [Path, Path, dict[str, Any], StorageConfig, bool],
    OutputStatus,
]


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _default_atif_handler(
    session_dir: Path,
    store_root: Path,
    run_meta: dict[str, Any],
    config: StorageConfig,
    overwrite: bool,
) -> OutputStatus:
    from traj_store.ingest import ingest_session

    record = ingest_session(session_dir, run_meta=run_meta)
    if config.atif.container == "parquet":
        from traj_store.storage.parquet_store import ParquetStore

        store = ParquetStore(store_root)
        wres = store.write_episode(record, overwrite=overwrite)
        return OutputStatus(
            status="partial" if record.completeness in {"partial", "events_only"} else "complete",
            path=f"data/{wres.data_relpath}",
            size_bytes=wres.file_size_bytes,
            sha256=wres.content_sha256,
            error=None,
            skipped=wres.skipped,
        )
    if config.atif.container == "directory":
        from traj_store.atif_io import write_atif_directory

        dres = write_atif_directory(record, store_root, overwrite=overwrite)
        return OutputStatus(
            status="partial" if record.completeness in {"partial", "events_only"} else "complete",
            path=f"atif/{dres.episode_file_key}",
            size_bytes=dres.total_bytes,
            sha256=dres.content_sha256,
            error=None,
            skipped=dres.skipped,
        )
    raise ValueError(f"Unsupported atif.container: {config.atif.container!r}")


def _find_source_video(session_dir: Path) -> Path | None:
    resolved_root = session_dir.resolve()
    candidates = [
        session_dir / "environment" / "native" / "recording.mp4",
        session_dir / "recording.mp4",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            continue
        if resolved.is_file() and resolved.is_relative_to(resolved_root):
            return resolved
    return None


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_VIDEO_CHUNK_BYTES):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _copy_video_atomic(
    src: Path,
    dst: Path,
    *,
    overwrite: bool,
) -> tuple[str, int, bool]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    lock_path = dst.parent.parent / ".video.lock"
    with file_lock(lock_path):
        if dst.is_file():
            src_sha, src_size = _hash_file(src)
            dst_sha, dst_size = _hash_file(dst)
            if dst_sha == src_sha and dst_size == src_size:
                return dst_sha, dst_size, True
            if not overwrite:
                raise FileExistsError(
                    f"Video already exists at {dst} with different sha256; pass overwrite=True"
                )

        tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            digest = hashlib.sha256()
            total = 0
            with src.open("rb") as reader, tmp.open("wb") as writer:
                while chunk := reader.read(_VIDEO_CHUNK_BYTES):
                    writer.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
                writer.flush()
                os.fsync(writer.fileno())
            os.replace(tmp, dst)
            fsync_directory(dst.parent)
            return digest.hexdigest(), total, False
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise


def _looks_like_run_root(directory: Path) -> bool:
    return any(
        (directory / marker).is_file()
        for marker in ("experiment.json", "resolved_config.yaml", "orchestrator.json")
    )


def _resolve_identity(
    session_dir: Path,
    run_meta: dict[str, Any] | None,
) -> tuple[str, str, str]:
    meta = run_meta or {}
    run_id = str(meta.get("run_id") or "")
    episode_id = str(meta.get("episode_id") or "")
    attempt_id = str(meta.get("attempt_id") or "")

    # Infer from standard work_dir path:
    # .../<run_id>/<worker_or_state>/episodes/<episode_id>/<attempt_id>/artifacts/runs/<session_dir>
    resolved = session_dir.resolve()
    parts = resolved.parts
    if (not episode_id or not attempt_id or not run_id) and "episodes" in parts:
        idx = len(parts) - 1 - parts[::-1].index("episodes")
        if idx + 2 < len(parts):
            episode_id = episode_id or parts[idx + 1]
            attempt_id = attempt_id or parts[idx + 2]
        if not run_id and idx >= 1:
            episodes_parent = Path(*parts[:idx])
            grandparent = episodes_parent.parent
            if grandparent != episodes_parent and (
                _looks_like_run_root(grandparent)
                or episodes_parent.name.startswith(("worker_", "state_"))
            ):
                run_id = grandparent.name
            else:
                run_id = episodes_parent.name

    if not run_id:
        run_id = "standalone"
    if not episode_id:
        episode_id = session_dir.name
    if not attempt_id:
        attempt_id = "attempt_001"
    return run_id, episode_id, attempt_id


def _update_save_report(
    store_root: Path,
    *,
    episode_key: str,
    episode_file_key: str,
    session_dir: Path,
    outputs: dict[str, OutputStatus],
) -> None:
    _update_save_report_batch(
        store_root,
        [(episode_key, episode_file_key, session_dir, outputs)],
    )


def _update_save_report_batch(
    store_root: Path,
    updates: list[tuple[str, str, Path, dict[str, OutputStatus]]],
    *,
    compacted_episode_paths: dict[str, tuple[str, int]] | None = None,
) -> None:
    """Persist multiple episode output updates (and optional compaction path refreshes) in 1 atomic write."""
    if not updates and not compacted_episode_paths:
        return
    report_path = store_root / SAVE_REPORT_FILENAME
    with store_meta_lock(store_root):
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
        else:
            data = {"report_version": 1, "episodes": {}}
        episodes = data.setdefault("episodes", {})
        now = utc_now_iso()
        changed = False

        for episode_key, episode_file_key, session_dir, outputs in updates:
            if not outputs:
                continue
            ep_record = episodes.get(episode_key) or {
                "episode_key": episode_key,
                "episode_file_key": episode_file_key,
                "source_session_name": session_dir.name,
                "outputs": {},
            }
            ep_outputs = ep_record.setdefault("outputs", {})
            for kind, status in outputs.items():
                ep_outputs[kind] = status.to_dict()
            ep_record["updated_at_utc"] = now
            episodes[episode_key] = ep_record
            changed = True

        if compacted_episode_paths:
            for ep_key, (new_path, payload_bytes) in compacted_episode_paths.items():
                ep_rec = episodes.get(ep_key)
                if not isinstance(ep_rec, dict):
                    continue
                atif_out = _as_dict(ep_rec.get("outputs")).get("atif")
                if isinstance(atif_out, dict) and atif_out.get("status") in {"complete", "partial"}:
                    atif_out["path"] = new_path
                    atif_out["size_bytes"] = payload_bytes
                    atif_out["updated_at_utc"] = now
                    ep_rec["updated_at_utc"] = now
                    changed = True

        if changed:
            data["updated_at_utc"] = now
            atomic_write_json(report_path, data)


def read_save_report(store_root: Path) -> dict[str, Any] | None:
    report_path = store_root / SAVE_REPORT_FILENAME
    if not report_path.exists():
        return None
    return json.loads(report_path.read_text(encoding="utf-8"))


def _get_existing_episode_outputs(store_root: Path, episode_key: str) -> dict[str, dict[str, Any]]:
    report = read_save_report(store_root)
    if not isinstance(report, dict):
        return {}
    ep = _as_dict(report.get("episodes")).get(episode_key)
    if not isinstance(ep, dict):
        return {}
    outs = ep.get("outputs")
    return outs if isinstance(outs, dict) else {}


def _get_all_existing_outputs(store_root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    report = read_save_report(store_root)
    if not isinstance(report, dict):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for ep_key, ep in _as_dict(report.get("episodes")).items():
        if isinstance(ep, dict) and isinstance(ep.get("outputs"), dict):
            out[str(ep_key)] = ep["outputs"]
    return out


def _had_intact_complete(existing_outputs: dict[str, dict[str, Any]], kind: str) -> bool:
    prev = existing_outputs.get(kind)
    return isinstance(prev, dict) and prev.get("status") in {"complete", "partial"}


def _is_conflict_exception(exc: Exception) -> bool:
    return type(exc).__name__ in {
        "RawConflictError",
        "EpisodeConflictError",
        "AtifDirectoryConflictError",
        "FileExistsError",
    }


def _is_lock_conflict_exception(exc: Exception) -> bool:
    return isinstance(exc, (BlockingIOError, TimeoutError))


def _should_preserve_existing_complete(exc: Exception, *, overwrite: bool, had_complete: bool) -> bool:
    if not had_complete:
        return False
    if _is_lock_conflict_exception(exc):
        return True
    return (not overwrite) and _is_conflict_exception(exc)


def _resolve_canonical_run_id(
    root: Path,
    exp_json: dict[str, Any] | None = None,
    manifest_root: dict[str, Any] | None = None,
) -> str:
    exp = exp_json if exp_json is not None else _read_json_optional(root / "experiment.json")
    man = manifest_root if manifest_root is not None else _read_json_optional(root / "manifest.json")
    return str(exp.get("run_id") or man.get("run_id") or root.name)


def _refresh_save_report_after_compact(
    store_root: Path,
    compacted_episode_paths: dict[str, tuple[str, int]],
) -> None:
    if not compacted_episode_paths:
        return
    report_path = store_root / SAVE_REPORT_FILENAME
    if not report_path.exists():
        return
    _update_save_report_batch(store_root, [], compacted_episode_paths=compacted_episode_paths)


def _pack_raw_output(
    session_path: Path,
    root: Path,
    *,
    run_id: str,
    episode_id: str,
    attempt_id: str,
    episode_file_key: str,
    cfg: StorageConfig,
    overwrite: bool,
    existing_outputs: dict[str, dict[str, Any]],
) -> tuple[OutputStatus, bool]:
    try:
        raw_res = write_raw_session(
            session_path,
            root,
            run_id=run_id,
            episode_id=episode_id,
            attempt_id=attempt_id,
            link_mode=cfg.raw.link_mode,
            overwrite=overwrite,
        )
        return (
            OutputStatus(
                status="complete",
                path=f"raw/{raw_res.episode_file_key}",
                size_bytes=raw_res.total_bytes,
                sha256=raw_res.content_sha256,
                error=None,
                skipped=raw_res.skipped,
            ),
            False,
        )
    except Exception as exc:
        conflict_hit = _should_preserve_existing_complete(
            exc, overwrite=overwrite, had_complete=_had_intact_complete(existing_outputs, "raw")
        )
        return (
            OutputStatus(
                status="failed",
                path=f"raw/{episode_file_key}",
                error=f"{type(exc).__name__}: {exc}",
            ),
            conflict_hit,
        )


def _pack_video_output(
    session_path: Path,
    root: Path,
    *,
    episode_file_key: str,
    overwrite: bool,
    existing_outputs: dict[str, dict[str, Any]],
) -> tuple[OutputStatus, bool]:
    video_rel = f"viz/videos/{episode_file_key}.mp4"
    video_dst = root / video_rel
    src_video = _find_source_video(session_path)
    if src_video is None:
        return (
            OutputStatus(
                status="partial",
                path=None,
                size_bytes=0,
                sha256=None,
                error="source_video_missing",
            ),
            False,
        )
    try:
        sha, size, skipped = _copy_video_atomic(src_video, video_dst, overwrite=overwrite)
        return (
            OutputStatus(
                status="complete",
                path=video_rel,
                size_bytes=size,
                sha256=sha,
                error=None,
                skipped=skipped,
            ),
            False,
        )
    except Exception as exc:
        conflict_hit = _should_preserve_existing_complete(
            exc, overwrite=overwrite, had_complete=_had_intact_complete(existing_outputs, "video")
        )
        return (
            OutputStatus(
                status="failed",
                path=video_rel,
                error=f"{type(exc).__name__}: {exc}",
            ),
            conflict_hit,
        )


def pack_session(
    session_dir: Path | str,
    store_root: Path | str,
    *,
    run_meta: dict[str, Any] | None = None,
    config: StorageConfig | None = None,
    overwrite: bool = False,
    _atif_handler: AtifHandler | None = None,
    _reconcile_config: bool = True,
) -> PackResult:
    """Pack one episode session into store_root according to config.

    Each output (raw, atif, video) runs independently and persists its state incrementally:
    an ATIF failure never blocks or rolls back an already-succeeded raw archive, and a
    no-overwrite conflict never clobbers an intact committed output in save_report.json.
    """
    session_path = Path(session_dir)
    root = Path(store_root)
    cfg = config or StorageConfig.default_offline()

    if _reconcile_config:
        reconcile_store_config(root, cfg)

    run_id, episode_id, attempt_id = _resolve_identity(session_path, run_meta)
    episode_key = make_episode_key(run_id, episode_id, attempt_id)
    episode_file_key = make_episode_file_key(run_id, episode_id, attempt_id)
    enriched_meta = {
        **(run_meta or {}),
        "run_id": run_id,
        "episode_id": episode_id,
        "attempt_id": attempt_id,
    }

    existing_outputs = _get_existing_episode_outputs(root, episode_key)
    default_atif_rel = (
        f"atif/{episode_file_key}"
        if cfg.atif.container == "directory"
        else f"data/_staging/{episode_file_key}"
    )

    # Pre-declare pending outputs in save_report.json (without clobbering already-complete outputs).
    pending_outputs: dict[str, OutputStatus] = {}
    if "raw" in cfg.outputs and not _had_intact_complete(existing_outputs, "raw"):
        pending_outputs["raw"] = OutputStatus(status="pending", path=f"raw/{episode_file_key}")
    if "atif" in cfg.outputs and not _had_intact_complete(existing_outputs, "atif"):
        pending_outputs["atif"] = OutputStatus(status="pending", path=default_atif_rel)
    if cfg.video and not _had_intact_complete(existing_outputs, "video"):
        pending_outputs["video"] = OutputStatus(
            status="pending", path=f"viz/videos/{episode_file_key}.mp4"
        )
    if pending_outputs:
        _update_save_report(
            root,
            episode_key=episode_key,
            episode_file_key=episode_file_key,
            session_dir=session_path,
            outputs=pending_outputs,
        )

    output_results: dict[str, OutputStatus] = {}

    if "raw" in cfg.outputs:
        raw_status, conflict_hit = _pack_raw_output(
            session_path,
            root,
            run_id=run_id,
            episode_id=episode_id,
            attempt_id=attempt_id,
            episode_file_key=episode_file_key,
            cfg=cfg,
            overwrite=overwrite,
            existing_outputs=existing_outputs,
        )
        output_results["raw"] = raw_status
        if not conflict_hit:
            _update_save_report(
                root,
                episode_key=episode_key,
                episode_file_key=episode_file_key,
                session_dir=session_path,
                outputs={"raw": raw_status},
            )

    if "atif" in cfg.outputs:
        handler = _atif_handler or _default_atif_handler
        conflict_hit = False
        try:
            atif_status = handler(session_path, root, enriched_meta, cfg, overwrite)
        except Exception as exc:
            conflict_hit = _should_preserve_existing_complete(
                exc, overwrite=overwrite, had_complete=_had_intact_complete(existing_outputs, "atif")
            )
            atif_status = OutputStatus(
                status="failed",
                path=default_atif_rel,
                error=f"{type(exc).__name__}: {exc}",
            )
        output_results["atif"] = atif_status
        if not conflict_hit:
            _update_save_report(
                root,
                episode_key=episode_key,
                episode_file_key=episode_file_key,
                session_dir=session_path,
                outputs={"atif": atif_status},
            )

    if cfg.video:
        video_status, conflict_hit = _pack_video_output(
            session_path,
            root,
            episode_file_key=episode_file_key,
            overwrite=overwrite,
            existing_outputs=existing_outputs,
        )
        output_results["video"] = video_status
        if not conflict_hit:
            _update_save_report(
                root,
                episode_key=episode_key,
                episode_file_key=episode_file_key,
                session_dir=session_path,
                outputs={"video": video_status},
            )

    return PackResult(
        episode_key=episode_key,
        episode_file_key=episode_file_key,
        session_dir=session_path,
        outputs=output_results,
    )


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _parse_repeat_from_episode_id(episode_id: str) -> int:
    match = re.search(r"_repeat(\d+)$", episode_id)
    return int(match.group(1)) if match else 0


def _safe_int(value: Any, default: int) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _try_project_dynamic_outcomes(
    run_root: Path,
    manifest_root: dict[str, Any],
) -> dict[tuple[str, str], str]:
    """Delegate dynamic_worklist outcome resolution to exp_runner.run_store.projector when available."""
    if manifest_root.get("scheduler") != "dynamic_worklist":
        return {}
    try:
        from exp_runner.run_store.projector import project_dynamic_run  # type: ignore[import-not-found]
    except Exception:
        return {}
    try:
        snapshot = project_dynamic_run(run_root, manifest=manifest_root, liveness="none")
    except Exception:
        return {}
    projected: dict[tuple[str, str], str] = {}
    for job in snapshot.jobs:
        for att in job.attempts:
            decision = getattr(att, "decision", None)
            cls = getattr(decision, "classification", None)
            if isinstance(cls, str) and cls:
                projected[(str(job.job_id), str(att.attempt_id))] = cls
    return projected


def _discover_worker_containers(
    run_root: Path,
    exp_json: dict[str, Any],
) -> list[tuple[Path, dict[str, Any]]]:
    """Find all worker/state episode containers under run_root (supporting worker_*, state_*, flat)."""
    seen: set[Path] = set()
    containers: list[tuple[Path, dict[str, Any]]] = []

    def add_container(candidate: Path) -> None:
        if not candidate.is_dir():
            return
        resolved = candidate.resolve()
        if resolved in seen:
            return
        if (candidate / "episodes").is_dir():
            seen.add(resolved)
            containers.append((candidate, _read_json_optional(candidate / "manifest.json")))

    # 1. Explicit worker directories from experiment.json["workers"] (supports worker_* and state_*)
    resolved_run_root = run_root.resolve()
    for worker_entry in exp_json.get("workers") or []:
        if not isinstance(worker_entry, dict):
            continue
        raw_dir = worker_entry.get("directory")
        if not isinstance(raw_dir, str) or not raw_dir:
            continue
        raw_path = Path(raw_dir)
        local_candidate = run_root / raw_path.name
        if local_candidate.is_dir():
            add_container(local_candidate)
        elif raw_path.is_dir() and raw_path.resolve().is_relative_to(resolved_run_root):
            add_container(raw_path)

    # 2. Scan direct child directories containing episodes/ (excluding store/meta dirs)
    for child in sorted(p for p in run_root.iterdir() if p.is_dir()):
        if child.name.startswith(".") or child.name in _EXCLUDED_DISCOVERY_DIRS:
            continue
        add_container(child)

    # 3. Single-worker flat layout (<run_root>/episodes/...)
    if (run_root / "episodes").is_dir():
        add_container(run_root)

    return containers


def _resolve_attempt_runs_dir(att_dir: Path, resolved_run_root: Path) -> Path | None:
    """Locate the archived `runs/` directory for an attempt (supporting archive_commit.json, artifacts/, and raw/)."""
    def _confined_runs_dir(base_dir: Path) -> Path | None:
        candidate = base_dir / "runs"
        try:
            if candidate.is_dir() and candidate.resolve().is_relative_to(resolved_run_root):
                return candidate
        except (OSError, RuntimeError):
            return None
        return None

    archive_commit = _read_json_optional(att_dir / "archive_commit.json")
    outputs = _as_dict(archive_commit.get("outputs"))
    raw_out = _as_dict(outputs.get("raw"))
    if raw_out.get("state") == "committed":
        art_dir_raw = raw_out.get("artifact_dir")
        if isinstance(art_dir_raw, str) and art_dir_raw:
            art_path = Path(art_dir_raw)
            if not art_path.is_absolute():
                art_path = att_dir / art_path
            found = _confined_runs_dir(art_path)
            if found is not None:
                return found
    for rel in ("artifacts", "raw"):
        found = _confined_runs_dir(att_dir / rel)
        if found is not None:
            return found
    return None


def _extract_container_defaults(
    exp_json: dict[str, Any],
    manifest: dict[str, Any],
    exp_harness_sha: str,
) -> dict[str, Any]:
    exp_benchmark = exp_json.get("benchmark")
    exp_protocol = exp_json.get("protocol")
    exp_model_info = _as_dict(exp_json.get("model"))
    exp_baseline_info = _as_dict(exp_json.get("baseline"))

    m_bench_raw = manifest.get("benchmark")
    m_bench_name = (
        m_bench_raw.get("name")
        if isinstance(m_bench_raw, dict)
        else (m_bench_raw if isinstance(m_bench_raw, str) else None)
    )
    m_proto_raw = manifest.get("protocol")
    m_proto_name = (
        m_proto_raw.get("name")
        if isinstance(m_proto_raw, dict)
        else (m_proto_raw if isinstance(m_proto_raw, str) else None)
    )
    m_model = _as_dict(manifest.get("model"))
    m_base = _as_dict(manifest.get("baseline"))

    baseline_schema_version = exp_baseline_info.get("schema_version")
    if baseline_schema_version is None:
        baseline_schema_version = m_base.get("schema_version")

    return {
        "benchmark": str(
            exp_benchmark
            or m_bench_name
            or exp_baseline_info.get("runtime_profile")
            or m_base.get("runtime_profile")
            or "unknown"
        ),
        "protocol": str(exp_protocol or m_proto_name or m_base.get("name") or "unknown"),
        "model_name": str(exp_model_info.get("model") or m_model.get("model") or ""),
        "provider_profile": str(
            exp_model_info.get("provider_profile") or m_model.get("provider_profile") or ""
        ),
        "run_harness_sha": str(exp_harness_sha or manifest.get("harness_sha256") or ""),
        "baseline_schema_version": baseline_schema_version,
    }


def _discover_container_sessions(
    root: Path,
    resolved_run_root: Path,
    container_dir: Path,
    manifest: dict[str, Any],
    *,
    run_id: str,
    defaults: dict[str, Any],
    projected_outcomes: dict[tuple[str, str], str],
    coord_convention: str | None = None,
) -> list[DiscoveredSession]:
    jobs_by_id = {
        str(job["id"]): job
        for job in (manifest.get("jobs") or [])
        if isinstance(job, dict) and job.get("id")
    }
    tasks_by_id = {
        str(task["id"]): task
        for task in (manifest.get("tasks") or [])
        if isinstance(task, dict) and task.get("id")
    }
    episodes_dir = container_dir / "episodes"
    if not episodes_dir.is_dir():
        return []

    out: list[DiscoveredSession] = []
    baseline_sv = defaults["baseline_schema_version"]
    for ep_dir in sorted(p for p in episodes_dir.iterdir() if p.is_dir()):
        episode_id = ep_dir.name
        job_meta = jobs_by_id.get(episode_id, {})
        task_id = str(job_meta.get("task") or re.sub(r"_repeat\d+$", "", episode_id))
        task_meta = tasks_by_id.get(task_id, {})

        for att_dir in sorted(p for p in ep_dir.iterdir() if p.is_dir()):
            base_attempt_id = att_dir.name
            runs_dir = _resolve_attempt_runs_dir(att_dir, resolved_run_root)
            if runs_dir is None:
                continue
            status_json = _read_json_optional(att_dir / "status.json")
            outcome_json = _read_json_optional(att_dir / "outcome.json")
            outcome_decision = _as_dict(outcome_json.get("decision"))
            session_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())

            status_classification = (
                projected_outcomes.get((episode_id, base_attempt_id))
                or outcome_decision.get("classification")
                or outcome_json.get("classification")
                or status_json.get("classification")
            )
            status_elapsed_s = (
                outcome_json["elapsed_s"]
                if outcome_json.get("elapsed_s") is not None
                else status_json.get("elapsed_s")
            )
            status_exit_code = (
                outcome_json["exit_code"]
                if outcome_json.get("exit_code") is not None
                else status_json.get("exit_code")
            )
            default_seed = _safe_int(task_meta.get("seed"), 0)
            seed = _safe_int(job_meta.get("seed"), default_seed)
            repeat = _safe_int(
                job_meta.get("repeat"), _parse_repeat_from_episode_id(episode_id)
            )
            for sess_dir in session_dirs:
                attempt_id = (
                    base_attempt_id
                    if len(session_dirs) == 1
                    else f"{base_attempt_id}__{sess_dir.name}"
                )
                has_effective_harness = (sess_dir / "effective_harness.json").is_file()
                harness_schema_version = (
                    int(baseline_sv)
                    if isinstance(baseline_sv, int) and not isinstance(baseline_sv, bool)
                    else (2 if has_effective_harness else 1)
                )
                meta: dict[str, Any] = {
                    "run_id": run_id,
                    "episode_id": episode_id,
                    "attempt_id": attempt_id,
                    "benchmark": defaults["benchmark"],
                    "suite": str(job_meta.get("suite") or task_meta.get("suite") or "unknown"),
                    "task": task_id,
                    "task_sha256": str(task_meta.get("task_sha256") or ""),
                    "seed": seed,
                    "repeat": repeat,
                    "max_steps": task_meta.get("max_steps"),
                    "model": defaults["model_name"],
                    "protocol": defaults["protocol"],
                    "provider_profile": defaults["provider_profile"],
                    "harness_schema_version": harness_schema_version,
                    "resolved_harness_sha256": defaults["run_harness_sha"],
                    "status_classification": status_classification,
                    "status_elapsed_s": status_elapsed_s,
                    "status_exit_code": status_exit_code,
                    "run_dir": str(root),
                    "worker_dir": str(container_dir),
                    "attempt_dir": str(att_dir),
                }
                if coord_convention is not None:
                    meta["coord_convention"] = coord_convention
                out.append(DiscoveredSession(session_dir=sess_dir, run_meta=meta))
    return out


def discover_run_sessions(run_dir: Path | str) -> list[DiscoveredSession]:
    """Discover all episode sessions and their metadata under an experiment work_dir."""
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {root}")

    exp_json = _read_json_optional(root / "experiment.json")
    manifest_root = _read_json_optional(root / "manifest.json")
    resolved_harness = _read_json_optional(root / "resolved_harness.json")
    run_id = _resolve_canonical_run_id(root, exp_json, manifest_root)
    resolved_run_root = root.resolve()
    exp_harness_sha = str(
        exp_json.get("harness_sha256") or resolved_harness.get("harness_sha256") or ""
    )
    raw_coord = _as_dict(resolved_harness.get("resolved")).get("coord_convention")
    if not (isinstance(raw_coord, str) and raw_coord.strip()):
        raw_coord = resolved_harness.get("coord_convention")
    run_coord_convention: str | None = (
        raw_coord.strip()
        if isinstance(raw_coord, str) and raw_coord.strip()
        else None
    )
    projected_outcomes = _try_project_dynamic_outcomes(root, manifest_root)

    discovered: list[DiscoveredSession] = []
    for container_dir, manifest in _discover_worker_containers(root, exp_json):
        defaults = _extract_container_defaults(exp_json, manifest, exp_harness_sha)
        discovered.extend(
            _discover_container_sessions(
                root,
                resolved_run_root,
                container_dir,
                manifest,
                run_id=run_id,
                defaults=defaults,
                projected_outcomes=projected_outcomes,
                coord_convention=run_coord_convention,
            )
        )
    return discovered


def _prepare_batch_work_items(
    discovered: list[DiscoveredSession],
    root: Path,
    cfg: StorageConfig,
    *,
    overwrite: bool,
    existing_by_key: dict[str, dict[str, dict[str, Any]]],
    use_parquet_batch: bool,
) -> list[_BatchEpisodeWork]:
    """Process per-episode raw/video/ingest (or directory ATIF) and queue Parquet records."""
    items: list[_BatchEpisodeWork] = []
    for item in discovered:
        run_id, episode_id, attempt_id = _resolve_identity(item.session_dir, item.run_meta)
        episode_key = make_episode_key(run_id, episode_id, attempt_id)
        episode_file_key = make_episode_file_key(run_id, episode_id, attempt_id)
        enriched_meta = {
            **item.run_meta,
            "run_id": run_id,
            "episode_id": episode_id,
            "attempt_id": attempt_id,
        }
        existing_outs = existing_by_key.get(episode_key, {})
        work = _BatchEpisodeWork(
            episode_key=episode_key,
            episode_file_key=episode_file_key,
            session_dir=item.session_dir,
            enriched_meta=enriched_meta,
            existing_outputs=existing_outs,
        )

        if "raw" in cfg.outputs:
            raw_st, conflict_hit = _pack_raw_output(
                item.session_dir,
                root,
                run_id=run_id,
                episode_id=episode_id,
                attempt_id=attempt_id,
                episode_file_key=episode_file_key,
                cfg=cfg,
                overwrite=overwrite,
                existing_outputs=existing_outs,
            )
            work.outputs["raw"] = raw_st
            if not conflict_hit:
                if raw_st.status == "failed":
                    _update_save_report(
                        root,
                        episode_key=episode_key,
                        episode_file_key=episode_file_key,
                        session_dir=item.session_dir,
                        outputs={"raw": raw_st},
                    )
                else:
                    work.report_outputs["raw"] = raw_st

        if "atif" in cfg.outputs:
            default_atif_rel = (
                f"atif/{episode_file_key}"
                if cfg.atif.container == "directory"
                else f"data/_staging/{episode_file_key}"
            )
            if use_parquet_batch:
                try:
                    from traj_store.ingest import ingest_session

                    work.pending_record = ingest_session(item.session_dir, run_meta=enriched_meta)
                except Exception as exc:
                    conflict_hit = _should_preserve_existing_complete(
                        exc,
                        overwrite=overwrite,
                        had_complete=_had_intact_complete(existing_outs, "atif"),
                    )
                    atif_st = OutputStatus(
                        status="failed",
                        path=default_atif_rel,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    work.outputs["atif"] = atif_st
                    if not conflict_hit:
                        _update_save_report(
                            root,
                            episode_key=episode_key,
                            episode_file_key=episode_file_key,
                            session_dir=item.session_dir,
                            outputs={"atif": atif_st},
                        )
            else:
                conflict_hit = False
                try:
                    atif_st = _default_atif_handler(
                        item.session_dir, root, enriched_meta, cfg, overwrite
                    )
                except Exception as exc:
                    conflict_hit = _should_preserve_existing_complete(
                        exc,
                        overwrite=overwrite,
                        had_complete=_had_intact_complete(existing_outs, "atif"),
                    )
                    atif_st = OutputStatus(
                        status="failed",
                        path=default_atif_rel,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                work.outputs["atif"] = atif_st
                if not conflict_hit:
                    if atif_st.status == "failed":
                        _update_save_report(
                            root,
                            episode_key=episode_key,
                            episode_file_key=episode_file_key,
                            session_dir=item.session_dir,
                            outputs={"atif": atif_st},
                        )
                    else:
                        work.report_outputs["atif"] = atif_st

        if cfg.video:
            vid_st, conflict_hit = _pack_video_output(
                item.session_dir,
                root,
                episode_file_key=episode_file_key,
                overwrite=overwrite,
                existing_outputs=existing_outs,
            )
            work.outputs["video"] = vid_st
            if not conflict_hit:
                if vid_st.status == "failed":
                    _update_save_report(
                        root,
                        episode_key=episode_key,
                        episode_file_key=episode_file_key,
                        session_dir=item.session_dir,
                        outputs={"video": vid_st},
                    )
                else:
                    work.report_outputs["video"] = vid_st

        items.append(work)
    return items


def _commit_parquet_batch(
    root: Path,
    items: list[_BatchEpisodeWork],
    *,
    overwrite: bool,
) -> None:
    """Commit all ingested Parquet EpisodeRecords in a single write_episodes() transaction."""
    pending: list[tuple[_BatchEpisodeWork, Any]] = [
        (w, w.pending_record) for w in items if w.pending_record is not None
    ]
    if not pending:
        return
    from traj_store.storage.parquet_store import ParquetStore

    store = ParquetStore(root)
    records = [rec for _w, rec in pending]
    try:
        batch_res = store.write_episodes(records, overwrite=overwrite, on_conflict="skip")
    except Exception as exc:
        failed_updates: list[tuple[str, str, Path, dict[str, OutputStatus]]] = []
        for w, _rec in pending:
            conflict_hit = _should_preserve_existing_complete(
                exc,
                overwrite=overwrite,
                had_complete=_had_intact_complete(w.existing_outputs, "atif"),
            )
            st = OutputStatus(
                status="failed",
                path=f"data/_staging/{w.episode_file_key}",
                error=f"{type(exc).__name__}: {exc}",
            )
            w.outputs["atif"] = st
            if not conflict_hit:
                failed_updates.append((w.episode_key, w.episode_file_key, w.session_dir, {"atif": st}))
        if failed_updates:
            _update_save_report_batch(root, failed_updates)
        return

    res_by_key = {r.episode_key: r for r in (*batch_res.skipped, *batch_res.written)}
    conflict_by_key = dict(batch_res.conflicts)
    failed_updates = []
    for w, rec in pending:
        if w.episode_key in res_by_key:
            wres = res_by_key[w.episode_key]
            st = OutputStatus(
                status="partial" if rec.completeness in {"partial", "events_only"} else "complete",
                path=f"data/{wres.data_relpath}",
                size_bytes=wres.file_size_bytes,
                sha256=wres.content_sha256,
                error=None,
                skipped=wres.skipped,
            )
            w.outputs["atif"] = st
            w.report_outputs["atif"] = st
        elif w.episode_key in conflict_by_key:
            st = OutputStatus(
                status="failed",
                path=f"data/_staging/{w.episode_file_key}",
                error=f"EpisodeConflictError: {conflict_by_key[w.episode_key]}",
            )
            w.outputs["atif"] = st
            if overwrite or not _had_intact_complete(w.existing_outputs, "atif"):
                failed_updates.append((w.episode_key, w.episode_file_key, w.session_dir, {"atif": st}))
    if failed_updates:
        _update_save_report_batch(root, failed_updates)


def _apply_compact_paths_to_work(
    items: list[_BatchEpisodeWork],
    compacted_episode_paths: dict[str, tuple[str, int]],
) -> None:
    for w in items:
        loc = compacted_episode_paths.get(w.episode_key)
        atif_st = w.outputs.get("atif")
        if loc is not None and atif_st is not None and atif_st.status in {"complete", "partial"}:
            updated = OutputStatus(
                status=atif_st.status,
                path=loc[0],
                size_bytes=loc[1],
                sha256=atif_st.sha256,
                error=atif_st.error,
                skipped=atif_st.skipped,
            )
            w.outputs["atif"] = updated
            if "atif" in w.report_outputs:
                w.report_outputs["atif"] = updated


def pack_run(
    run_dir: Path | str,
    store_root: Path | str | None = None,
    *,
    compact_after: bool = True,
    config: StorageConfig | None = None,
    overwrite: bool = False,
    _atif_handler: AtifHandler | None = None,
) -> RunPackReport:
    """Pack every discovered episode session in a run work_dir into store_root.

    Uses a single batched ParquetStore.write_episodes() commit and a single batched
    save_report.json write per run (flushing immediately only on per-episode errors).
    """
    run_path = Path(run_dir)
    discovered = discover_run_sessions(run_path)

    root = Path(store_root) if store_root is not None else run_path
    cfg = config or StorageConfig.default_offline()
    reconcile_store_config(root, cfg)

    if _atif_handler is not None:
        results = [
            pack_session(
                item.session_dir,
                root,
                run_meta=item.run_meta,
                config=cfg,
                overwrite=overwrite,
                _atif_handler=_atif_handler,
                _reconcile_config=False,
            )
            for item in discovered
        ]
        canonical_run_id = (
            str(discovered[0].run_meta.get("run_id"))
            if discovered and discovered[0].run_meta.get("run_id")
            else _resolve_canonical_run_id(run_path)
        )
        return RunPackReport(
            run_id=canonical_run_id,
            run_dir=run_path,
            store_root=root,
            episodes=results,
            compact_report=None,
        )

    use_parquet_batch = (
        "atif" in cfg.outputs
        and cfg.atif.container == "parquet"
        and importlib.util.find_spec("traj_store.storage") is not None
        and importlib.util.find_spec("traj_store.storage.parquet_store") is not None
    )
    existing_by_key = _get_all_existing_outputs(root)
    work_items = _prepare_batch_work_items(
        discovered,
        root,
        cfg,
        overwrite=overwrite,
        existing_by_key=existing_by_key,
        use_parquet_batch=use_parquet_batch,
    )

    if use_parquet_batch:
        _commit_parquet_batch(root, work_items, overwrite=overwrite)

    compact_report: Any | None = None
    compacted_paths: dict[str, tuple[str, int]] | None = None
    if (
        compact_after
        and use_parquet_batch
        and any(
            w.outputs.get("atif") and w.outputs["atif"].status in {"complete", "partial"}
            for w in work_items
        )
    ):
        from traj_store.storage.parquet_store import compact_store

        try:
            compact_report = compact_store(
                root,
                shard_size=cfg.atif.parquet.shard_size,
                row_group_rows=cfg.atif.parquet.row_group_rows,
                max_row_group_mb=cfg.atif.parquet.max_row_group_mb,
            )
        except BaseException:
            _update_save_report_batch(
                root,
                [
                    (w.episode_key, w.episode_file_key, w.session_dir, w.report_outputs)
                    for w in work_items
                    if w.report_outputs
                ],
            )
            raise
        if compact_report.compacted_episode_paths:
            compacted_paths = dict(compact_report.compacted_episode_paths)
            _apply_compact_paths_to_work(work_items, compacted_paths)

    _update_save_report_batch(
        root,
        [
            (w.episode_key, w.episode_file_key, w.session_dir, w.report_outputs)
            for w in work_items
            if w.report_outputs
        ],
        compacted_episode_paths=compacted_paths,
    )

    results = [
        PackResult(
            episode_key=w.episode_key,
            episode_file_key=w.episode_file_key,
            session_dir=w.session_dir,
            outputs=w.outputs,
        )
        for w in work_items
    ]
    canonical_run_id = (
        str(discovered[0].run_meta.get("run_id"))
        if discovered and discovered[0].run_meta.get("run_id")
        else _resolve_canonical_run_id(run_path)
    )
    return RunPackReport(
        run_id=canonical_run_id,
        run_dir=run_path,
        store_root=root,
        episodes=results,
        compact_report=compact_report,
    )
