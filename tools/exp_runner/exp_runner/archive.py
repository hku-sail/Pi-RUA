"""Idempotent attempt artifact archiving and scratch lifecycle management (Milestone 2a §3.1, §3.3, §6.2, §8.2).

Key guarantees:
1. File copying and SHA256 hashing run on a bounded worker thread pool (`ThreadPoolExecutor`) so
   the coordinator's asyncio loop is never blocked by filesystem I/O.
2. Raw archive copies into `<attempt_dir>/artifacts.partial.<uuid>/`, verifies file integrity and
   `result.json` digest, and atomically renames to `<attempt_dir>/artifacts/` before `archive_commit.json`
   is written by `AttemptStore`.
3. Preserves the complete raw directory tree including `.codex/` (§8.2).
4. If `<attempt_dir>/artifacts/` was already published before a crash (missing `archive_commit.json`),
   recovery verifies the existing directory and compensates `archive_commit.json` instead of overwriting
   or deleting source data (§3.3).
5. If a coroutine is cancelled while the worker thread is still copying, `_active_copy_keys` prevents
   premature scratch deletion (§6.2).
6. Scratch is only deleted after all required archive outputs are durably committed (`archive_commit.json`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import selectors
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pi_rua.runtime.artifacts.atomic import fsync_directory, write_json_atomic

from .worklist import ArchiveState

logger = logging.getLogger(__name__)

RAW_MANIFEST_FILENAME = "raw_manifest.json"
RAW_MANIFEST_SCHEMA_VERSION = 2
_SHA256_CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming chunk size


def _remove_path_best_effort(path: Path) -> None:
    try:
        if path.is_symlink() or not path.is_dir():
            path.unlink(missing_ok=True)
        else:
            shutil.rmtree(path, ignore_errors=True)
    except OSError as exc:
        logger.warning("Failed to remove temporary path %s: %s", path, exc)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _fsync_dir_best_effort(directory: Path) -> None:
    fsync_directory(directory)


def _sha256_file(path: Path, *, chunk_size: int = _SHA256_CHUNK_SIZE) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class FinishedAttempt:
    """Descriptor passed to AttemptArchiver after an attempt has finished execution."""

    run_id: str
    job_id: str
    attempt_id: str
    slot_id: str
    attempt_dir: Path
    scratch_dir: Path | None
    expected_result_sha256: str | None = None


@dataclass(frozen=True)
class OutputArchiveReceipt:
    """Verification receipt for a single archive output (e.g. 'raw' or 'atif')."""

    output_type: str
    state: ArchiveState
    artifact_dir: str | None = None
    file_count: int = 0
    total_bytes: int = 0
    result_relpath: str | None = None
    result_sha256: str | None = None
    manifest_sha256: str | None = None
    error: str | None = None
    episode_key: str | None = None
    verification_level: str = "sha256_v2"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "output_type": self.output_type,
            "state": self.state,
            "artifact_dir": self.artifact_dir,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "result_relpath": self.result_relpath,
            "result_sha256": self.result_sha256,
            "manifest_sha256": self.manifest_sha256,
            "error": self.error,
            "verification_level": self.verification_level,
        }
        if self.episode_key is not None:
            out["episode_key"] = self.episode_key
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutputArchiveReceipt:
        return cls(
            output_type=str(data.get("output_type", "raw")),
            state=data["state"],
            artifact_dir=data.get("artifact_dir"),
            file_count=int(data.get("file_count", 0)),
            total_bytes=int(data.get("total_bytes", 0)),
            result_relpath=data.get("result_relpath"),
            result_sha256=data.get("result_sha256"),
            manifest_sha256=data.get("manifest_sha256"),
            error=data.get("error"),
            episode_key=data.get("episode_key"),
            verification_level=str(data.get("verification_level") or "sha256_v2"),
        )


@dataclass(frozen=True)
class ArchiveReceipt:
    """Combined archive receipt across requested outputs for one attempt."""

    job_id: str
    attempt_id: str
    slot_id: str
    outputs: dict[str, OutputArchiveReceipt] = field(default_factory=dict)

    @property
    def output_states(self) -> dict[str, ArchiveState]:
        return {k: v.state for k, v in self.outputs.items()}

    def all_required_committed(self, required_outputs: tuple[str, ...] = ("raw",)) -> bool:
        return all(
            out in self.outputs and self.outputs[out].state == "committed"
            for out in required_outputs
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "attempt_id": self.attempt_id,
            "slot_id": self.slot_id,
            "outputs": {k: v.to_dict() for k, v in self.outputs.items()},
        }


def _verify_existing_raw_manifest(
    manifest_path: Path,
    actual_entries: list[dict[str, Any]],
    actual_manifest_sha256: str,
) -> tuple[bool, str, str | None]:
    """Validate an existing `raw_manifest.json` (v2 SHA-256 or v1 legacy size-only).

    Returns `(ok, verification_level, error_detail)`.
    """
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return False, "sha256_v2", f"Failed parsing {RAW_MANIFEST_FILENAME}: {exc}"
    if not isinstance(doc, dict):
        return False, "sha256_v2", f"Invalid {RAW_MANIFEST_FILENAME}: expected JSON object"

    schema_ver = doc.get("schema_version")
    raw_files = doc.get("files")
    if not isinstance(raw_files, list):
        return False, "sha256_v2", f"Invalid {RAW_MANIFEST_FILENAME}: missing files list"

    actual_by_path = {str(e["path"]): e for e in actual_entries}

    if schema_ver == 1:
        expected_v1: dict[str, int] = {}
        for item in raw_files:
            if (
                not isinstance(item, dict)
                or not item.get("path")
                or item.get("size") is None
                or isinstance(item.get("size"), bool)
            ):
                return False, "size_only_legacy", f"Malformed v1 entry in {RAW_MANIFEST_FILENAME}"
            try:
                expected_v1[str(item["path"])] = int(item["size"])
            except (TypeError, ValueError) as exc:
                return False, "size_only_legacy", f"Invalid v1 size in {RAW_MANIFEST_FILENAME}: {exc}"
        if set(expected_v1.keys()) != set(actual_by_path.keys()):
            return False, "size_only_legacy", f"{RAW_MANIFEST_FILENAME} v1 file set mismatch"
        for rel, exp_size in expected_v1.items():
            if int(actual_by_path[rel]["size"]) != exp_size:
                return False, "size_only_legacy", f"{RAW_MANIFEST_FILENAME} v1 size mismatch for {rel}"
        return True, "size_only_legacy", None

    if schema_ver == RAW_MANIFEST_SCHEMA_VERSION:
        expected_v2: dict[str, tuple[int, str]] = {}
        for item in raw_files:
            if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
                return False, "sha256_v2", f"Malformed v2 entry in {RAW_MANIFEST_FILENAME}"
            raw_size = item.get("size", -1)
            if isinstance(raw_size, bool):
                return False, "sha256_v2", f"Invalid v2 size in {RAW_MANIFEST_FILENAME}: bool"
            try:
                parsed_size = int(raw_size)
            except (TypeError, ValueError) as exc:
                return False, "sha256_v2", f"Invalid v2 size in {RAW_MANIFEST_FILENAME}: {exc}"
            expected_v2[str(item["path"])] = (parsed_size, str(item["sha256"]))
        if set(expected_v2.keys()) != set(actual_by_path.keys()):
            return False, "sha256_v2", f"{RAW_MANIFEST_FILENAME} v2 file set mismatch"
        for rel, (exp_size, exp_sha) in expected_v2.items():
            act = actual_by_path[rel]
            if int(act["size"]) != exp_size or str(act["sha256"]) != exp_sha:
                return (
                    False,
                    "sha256_v2",
                    f"{RAW_MANIFEST_FILENAME} v2 content integrity mismatch for {rel}",
                )
        recorded_digest = doc.get("manifest_sha256")
        if recorded_digest and str(recorded_digest) != actual_manifest_sha256:
            return False, "sha256_v2", f"{RAW_MANIFEST_FILENAME} v2 manifest_sha256 mismatch"
        return True, "sha256_v2", None

    return False, "sha256_v2", f"Unsupported {RAW_MANIFEST_FILENAME} schema_version={schema_ver!r}"


def inspect_and_verify_raw_tree(
    tree_root: Path,
    *,
    expected_result_sha256: str | None = None,
    write_manifest: bool = False,
) -> OutputArchiveReceipt:
    """Scan a raw artifact directory, compute streaming 1 MiB content SHA-256 manifest, and verify integrity."""
    if not tree_root.is_dir():
        return OutputArchiveReceipt(
            output_type="raw",
            state="failed",
            error=f"Archive directory does not exist: {tree_root}",
        )

    file_count = 0
    total_bytes = 0
    manifest_hasher = hashlib.sha256()
    file_entries: list[dict[str, Any]] = []
    result_files: list[tuple[str, str]] = []

    try:
        all_paths = sorted(tree_root.rglob("*"), key=lambda p: p.relative_to(tree_root).as_posix())
        for p in all_paths:
            if p.is_symlink() or not p.is_file():
                continue
            rel_path = p.relative_to(tree_root)
            rel = rel_path.as_posix()
            if rel == RAW_MANIFEST_FILENAME:
                continue
            st = p.stat()
            file_sha = _sha256_file(p)
            file_count += 1
            total_bytes += st.st_size
            file_entries.append({"path": rel, "size": int(st.st_size), "sha256": file_sha})
            manifest_hasher.update(f"{rel}:{st.st_size}:{file_sha}\n".encode())
            if len(rel_path.parts) == 3 and rel_path.parts[0] == "runs" and rel_path.parts[2] == "result.json":
                result_files.append((rel, file_sha))
    except OSError as exc:
        return OutputArchiveReceipt(
            output_type="raw",
            state="failed",
            artifact_dir=str(tree_root),
            error=f"Error scanning archive tree: {type(exc).__name__}: {exc}",
        )

    manifest_sha256 = manifest_hasher.hexdigest()
    result_relpath: str | None = None
    result_sha256: str | None = None
    if len(result_files) == 1:
        result_relpath, result_sha256 = result_files[0]

    if expected_result_sha256 is not None and result_sha256 != expected_result_sha256:
        return OutputArchiveReceipt(
            output_type="raw",
            state="failed",
            artifact_dir=str(tree_root),
            file_count=file_count,
            total_bytes=total_bytes,
            result_relpath=result_relpath,
            result_sha256=result_sha256,
            error=(
                f"Archived result.json sha256 mismatch: expected {expected_result_sha256}, "
                f"got {result_sha256}"
            ),
        )

    verification_level = "sha256_v2"
    manifest_path = tree_root / RAW_MANIFEST_FILENAME
    if manifest_path.is_file() and not write_manifest:
        ok_man, verification_level, man_err = _verify_existing_raw_manifest(
            manifest_path, file_entries, manifest_sha256
        )
        if not ok_man:
            return OutputArchiveReceipt(
                output_type="raw",
                state="failed",
                artifact_dir=str(tree_root),
                file_count=file_count,
                total_bytes=total_bytes,
                result_relpath=result_relpath,
                result_sha256=result_sha256,
                manifest_sha256=manifest_sha256,
                verification_level=verification_level,
                error=man_err,
            )
    elif write_manifest:
        manifest_doc = {
            "schema_version": RAW_MANIFEST_SCHEMA_VERSION,
            "manifest_sha256": manifest_sha256,
            "file_count": file_count,
            "total_bytes": total_bytes,
            "files": file_entries,
        }
        try:
            write_json_atomic(manifest_path, manifest_doc, fsync=True)
        except OSError as exc:
            return OutputArchiveReceipt(
                output_type="raw",
                state="failed",
                artifact_dir=str(tree_root),
                error=f"Failed writing {RAW_MANIFEST_FILENAME}: {exc}",
            )

    return OutputArchiveReceipt(
        output_type="raw",
        state="committed",
        artifact_dir=str(tree_root),
        file_count=file_count,
        total_bytes=total_bytes,
        result_relpath=result_relpath,
        result_sha256=result_sha256,
        manifest_sha256=manifest_sha256,
        verification_level=verification_level,
    )


def cleanup_partial_archive_dirs(attempt_dir: Path) -> None:
    """Remove any leftover `artifacts.partial.*` directories in `attempt_dir`."""
    if not attempt_dir.is_dir():
        return
    for item in attempt_dir.glob("artifacts.partial.*"):
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)


def _safe_copy_tree(src: Path, dst: Path) -> None:
    """Copy a raw scratch tree including `.codex/`, skipping special files and escaping symlinks."""
    src_resolved = src.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    for root, dirs, files in os.walk(src_resolved, followlinks=False):
        root_p = Path(root)
        rel_root = root_p.relative_to(src_resolved)
        target_root = dst / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        # Skip symlinked subdirectories that escape src_resolved
        safe_dirs: list[str] = []
        for d in dirs:
            dp = root_p / d
            if dp.is_symlink():
                try:
                    resolved_target = dp.resolve(strict=True)
                    if not resolved_target.is_relative_to(src_resolved):
                        continue
                except OSError:
                    continue
            else:
                (target_root / d).mkdir(parents=True, exist_ok=True)
                safe_dirs.append(d)
        dirs[:] = safe_dirs

        for fname in files:
            fp = root_p / fname
            if fp.is_symlink():
                try:
                    resolved_target = fp.resolve(strict=True)
                    if not resolved_target.is_relative_to(src_resolved) or not resolved_target.is_file():
                        continue
                except OSError:
                    continue
                shutil.copy2(resolved_target, target_root / fname)
            elif fp.is_file():
                shutil.copy2(fp, target_root / fname)


def _dir_has_regular_files(root: Path) -> bool:
    try:
        for p in root.rglob("*"):
            if not p.is_symlink() and p.is_file():
                return True
    except OSError:
        return True
    return False


class LocalRawArchiver:
    """Default M2a AttemptArchiver with bounded worker threads and atomic directory publish."""

    def __init__(self, *, max_workers: int = 4) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max(1, int(max_workers)), thread_name_prefix="exp-archiver")
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._active_copies: set[tuple[str, str]] = set()
        self._closed = False

    def is_copy_in_flight(self, job_id: str, attempt_id: str) -> bool:
        with self._lock:
            return (job_id, attempt_id) in self._active_copies

    def wait_for_copy_idle(self, job_id: str, attempt_id: str, *, timeout_s: float | None = None) -> bool:
        """Block until any in-flight background worker thread copy for `(job_id, attempt_id)` finishes."""
        key = (job_id, attempt_id)
        with self._cond:
            return self._cond.wait_for(lambda: key not in self._active_copies, timeout=timeout_s)

    def wait_for_all_idle(self, *, timeout_s: float | None = None) -> bool:
        """Block until all in-flight background copy threads finish (called before releasing RunOwner)."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._active_copies, timeout=timeout_s)

    def _archive_raw_sync(self, attempt: FinishedAttempt, *, already_reserved_key: bool = False) -> OutputArchiveReceipt:
        key = (attempt.job_id, attempt.attempt_id)
        if not already_reserved_key:
            with self._lock:
                if key in self._active_copies:
                    return OutputArchiveReceipt(
                        output_type="raw",
                        state="failed",
                        error=f"Concurrent archive copy already in flight for {attempt.job_id}/{attempt.attempt_id}",
                    )
                self._active_copies.add(key)

        try:
            attempt_dir = attempt.attempt_dir.resolve()
            attempt_dir.mkdir(parents=True, exist_ok=True)
            final_dir = attempt_dir / "artifacts"

            # Reject symlinked final_dir explicitly
            if final_dir.is_symlink():
                return OutputArchiveReceipt(
                    output_type="raw",
                    state="failed",
                    artifact_dir=str(final_dir),
                    error=f"Refusing to use symlinked artifacts directory: {final_dir}",
                )

            # 1. If final `artifacts/` already exists (e.g. crash after rename before archive_commit.json),
            # verify it first without overwriting or deleting source data (§3.3).
            existing_corrupt_final = False
            if final_dir.is_dir():
                verified_existing = inspect_and_verify_raw_tree(
                    final_dir,
                    expected_result_sha256=attempt.expected_result_sha256,
                )
                scratch_has_files = bool(
                    attempt.scratch_dir is not None
                    and attempt.scratch_dir.is_dir()
                    and _dir_has_regular_files(attempt.scratch_dir)
                )
                # Never treat an empty existing `artifacts/` as committed when scratch still holds unarchived files!
                existing_is_complete = verified_existing.state == "committed" and (
                    verified_existing.file_count > 0
                    or (attempt.expected_result_sha256 is None and not scratch_has_files)
                )
                if existing_is_complete:
                    cleanup_partial_archive_dirs(attempt_dir)
                    return verified_existing
                # If existing `artifacts/` is empty or corrupt AND scratch source still exists,
                # defer replacing `final_dir` until the new staged copy is complete and verified
                # so a crash mid-copy or mid-swap never destroys both old and new data.
                if attempt.scratch_dir is not None and attempt.scratch_dir.is_dir():
                    existing_corrupt_final = True
                else:
                    return OutputArchiveReceipt(
                        output_type="raw",
                        state="source_lost",
                        artifact_dir=str(final_dir),
                        error="Existing artifacts failed verification and scratch_dir is missing",
                    )

            # 2. Check scratch source
            scratch = attempt.scratch_dir
            if scratch is None or not scratch.is_dir():
                cleanup_partial_archive_dirs(attempt_dir)
                return OutputArchiveReceipt(
                    output_type="raw",
                    state="source_lost",
                    error=f"Scratch directory missing before archive: {scratch}",
                )

            # 3. Clean stale partial dirs and copy scratch -> artifacts.partial.<uuid>
            cleanup_partial_archive_dirs(attempt_dir)
            partial_dir = attempt_dir / f"artifacts.partial.{uuid.uuid4().hex[:12]}"
            try:
                # Copy full raw tree including `.codex/` (§8.2); skip special files and escaping symlinks
                _safe_copy_tree(scratch, partial_dir)
                receipt = inspect_and_verify_raw_tree(
                    partial_dir,
                    expected_result_sha256=attempt.expected_result_sha256,
                    write_manifest=True,
                )
                if receipt.state != "committed":
                    shutil.rmtree(partial_dir, ignore_errors=True)
                    return receipt

                # 4. Atomically publish partial_dir -> artifacts BEFORE deleting any corrupt backup.
                corrupt_backup: Path | None = None
                if existing_corrupt_final or final_dir.exists() or final_dir.is_symlink():
                    corrupt_backup = attempt_dir / f"artifacts.corrupt.{uuid.uuid4().hex[:8]}"
                    try:
                        os.replace(final_dir, corrupt_backup)
                    except OSError as exc:
                        shutil.rmtree(partial_dir, ignore_errors=True)
                        return OutputArchiveReceipt(
                            output_type="raw",
                            state="failed",
                            artifact_dir=str(final_dir),
                            error=f"Existing artifacts corrupt and could not be replaced: {exc}",
                        )
                try:
                    os.replace(partial_dir, final_dir)
                except BaseException:
                    if (
                        corrupt_backup is not None
                        and (corrupt_backup.exists() or corrupt_backup.is_symlink())
                        and not final_dir.exists()
                        and not final_dir.is_symlink()
                    ):
                        try:
                            os.replace(corrupt_backup, final_dir)
                        except OSError as rb_exc:
                            logger.error(
                                "Failed to restore corrupt backup %s back to %s during rollback: %s",
                                corrupt_backup,
                                final_dir,
                                rb_exc,
                            )
                    raise
                _fsync_dir_best_effort(attempt_dir)
                if corrupt_backup is not None:
                    _remove_path_best_effort(corrupt_backup)
                return OutputArchiveReceipt(
                    output_type="raw",
                    state="committed",
                    artifact_dir=str(final_dir),
                    file_count=receipt.file_count,
                    total_bytes=receipt.total_bytes,
                    result_relpath=receipt.result_relpath,
                    result_sha256=receipt.result_sha256,
                    manifest_sha256=receipt.manifest_sha256,
                )
            except Exception as exc:
                shutil.rmtree(partial_dir, ignore_errors=True)
                return OutputArchiveReceipt(
                    output_type="raw",
                    state="failed",
                    error=f"{type(exc).__name__}: {exc}",
                )
        except Exception as exc:
            return OutputArchiveReceipt(
                output_type="raw",
                state="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            with self._cond:
                self._active_copies.discard(key)
                self._cond.notify_all()

    async def archive(
        self,
        attempt: FinishedAttempt,
        required_outputs: tuple[str, ...] = ("raw",),
    ) -> ArchiveReceipt:
        """Execute archive outputs on worker thread pool and return an ArchiveReceipt."""
        loop = asyncio.get_running_loop()
        outputs: dict[str, OutputArchiveReceipt] = {}
        key = (attempt.job_id, attempt.attempt_id)

        def _release_key(_fut: Any = None) -> None:
            with self._cond:
                self._active_copies.discard(key)
                self._cond.notify_all()

        for out_type in required_outputs:
            if out_type == "raw":
                # Reserve `_active_copies` BEFORE submitting to threadpool (eliminates TOCTOU)
                # and release via `cf_fut.add_done_callback` so cancelling a queued future also releases `key`!
                with self._lock:
                    if key in self._active_copies:
                        outputs["raw"] = OutputArchiveReceipt(
                            output_type="raw",
                            state="failed",
                            error=f"Concurrent archive copy already in flight for {attempt.job_id}/{attempt.attempt_id}",
                        )
                        continue
                    self._active_copies.add(key)
                try:
                    cf_fut = self._executor.submit(self._archive_raw_sync, attempt, already_reserved_key=True)
                except BaseException:
                    _release_key()
                    raise
                cf_fut.add_done_callback(_release_key)
                res = await asyncio.wrap_future(cf_fut, loop=loop)
                outputs["raw"] = res
            else:
                outputs[out_type] = OutputArchiveReceipt(
                    output_type=out_type,
                    state="failed",
                    error=f"Unsupported archive output type in M2a LocalRawArchiver: {out_type!r}",
                )
        return ArchiveReceipt(
            job_id=attempt.job_id,
            attempt_id=attempt.attempt_id,
            slot_id=attempt.slot_id,
            outputs=outputs,
        )

    async def clean_scratch(
        self,
        attempt: FinishedAttempt,
        *,
        archive_commit_verified: bool,
    ) -> bool:
        """Delete `attempt.scratch_dir` only after `archive_commit.json` is verified and no copy thread is active."""
        if not archive_commit_verified:
            return False
        if self.is_copy_in_flight(attempt.job_id, attempt.attempt_id):
            return False
        scratch = attempt.scratch_dir
        if scratch is None:
            return True
        if not scratch.exists():
            return True

        loop = asyncio.get_running_loop()

        def _rm() -> bool:
            if self.is_copy_in_flight(attempt.job_id, attempt.attempt_id):
                return False
            shutil.rmtree(scratch, ignore_errors=True)
            return not scratch.exists()

        return await loop.run_in_executor(self._executor, _rm)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=True)


def locate_attempt_artifact_root(
    attempt_dir: Path,
    *,
    status: dict[str, Any] | None = None,
    archive_commit: dict[str, Any] | None = None,
) -> Path | None:
    """Explicit artifact locator supporting `archive_commit.json` (`raw/` or `artifacts/`), local `artifacts/`, and `scratch` (§8.2)."""
    attempt_dir = Path(attempt_dir)
    # 1. Authoritative archive_commit.json raw output location (supports custom raw/ or traj_store raw layouts)
    if isinstance(archive_commit, dict):
        raw_out = (archive_commit.get("outputs") or {}).get("raw")
        if isinstance(raw_out, dict) and raw_out.get("state") == "committed":
            art_raw = raw_out.get("artifact_dir")
            if art_raw:
                p = Path(art_raw)
                if p.is_dir():
                    return p
            # Relocated run_dir fallback
            relocated = attempt_dir / "artifacts"
            if relocated.is_dir():
                return relocated
            relocated_raw = attempt_dir / "raw"
            if relocated_raw.is_dir():
                return relocated_raw

    # 2. Local artifacts directory
    local_art = attempt_dir / "artifacts"
    if local_art.is_dir() and ((status or {}).get("archived") or (local_art / "runs").is_dir()):
        return local_art

    # 3. Live or uncleaned scratch directory fallback
    scratch_raw = (status or {}).get("scratch")
    if scratch_raw:
        sp = Path(scratch_raw)
        if sp.is_dir():
            return sp

    if local_art.is_dir():
        return local_art
    return None


def _lookup_episode_key_from_save_report(
    run_root: Path,
    *,
    rel_path: str | None = None,
    run_id: str | None = None,
    job_id: str | None = None,
    attempt_id: str | None = None,
) -> str | None:
    report = _read_json_dict_optional(run_root / "save_report.json")
    episodes = report.get("episodes") if isinstance(report.get("episodes"), dict) else {}
    if not episodes:
        return None
    if rel_path:
        norm_rel = rel_path.replace("\\", "/")
        for ep_key, rec in episodes.items():
            if not isinstance(rec, dict):
                continue
            atif_out = (rec.get("outputs") or {}).get("atif")
            if isinstance(atif_out, dict) and str(atif_out.get("path") or "").replace("\\", "/") == norm_rel:
                return str(ep_key)
    if job_id and attempt_id:
        suffix = f"/{job_id}/{attempt_id}"
        for ep_key in episodes:
            if str(ep_key).endswith(suffix) and (not run_id or str(ep_key).startswith(f"{run_id}/")):
                return str(ep_key)
    return None


def locate_attempt_atif_source(
    run_root: Path,
    attempt_dir: Path,
    archive_commit: dict[str, Any] | None = None,
    *,
    run_id: str | None = None,
    job_id: str | None = None,
    attempt_id: str | None = None,
) -> tuple[Path, str | None] | None:
    """Locate a committed ATIF directory or Parquet store `(source_path, episode_key)` for an attempt."""
    run_root = Path(run_root)
    attempt_dir = Path(attempt_dir)
    atif_out = (
        (archive_commit.get("outputs") or {}).get("atif")
        if isinstance(archive_commit, dict) and isinstance(archive_commit.get("outputs"), dict)
        else None
    )
    if isinstance(atif_out, dict) and atif_out.get("state") == "committed":
        ep_key = atif_out.get("episode_key")
        ep_key_str = str(ep_key) if isinstance(ep_key, str) and ep_key else None
        raw_path = atif_out.get("artifact_dir") or atif_out.get("path") or atif_out.get("episode_dir")
        if isinstance(raw_path, str) and raw_path:
            p = Path(raw_path)
            candidates = (
                [p, run_root / "atif" / p.name]
                if p.is_absolute()
                else [run_root / p, attempt_dir / p]
            )
            for cand in candidates:
                if cand.is_file() and cand.name == "trajectory.json":
                    return cand.parent, ep_key_str
                if (cand / "trajectory.json").is_file():
                    return cand, ep_key_str

            # Determine Parquet store root (either run_root or an absolute store path)
            parquet_roots: list[Path] = []
            if (run_root / "data" / "CURRENT").is_file() or (run_root / "data" / "manifests").is_dir():
                parquet_roots.append(run_root)
            if p.is_absolute():
                abs_store = p
                if abs_store.is_file() and abs_store.suffix.lower() == ".parquet":
                    for anc in abs_store.parents:
                        if anc.name == "data":
                            abs_store = anc.parent
                            break
                elif abs_store.name == "data":
                    abs_store = abs_store.parent
                if (abs_store / "data" / "CURRENT").is_file() or (abs_store / "data" / "manifests").is_dir():
                    if abs_store not in parquet_roots:
                        parquet_roots.append(abs_store)

            for pq_root in parquet_roots:
                resolved_key = (
                    ep_key_str
                    or _lookup_episode_key_from_save_report(
                        pq_root,
                        rel_path=raw_path,
                        run_id=run_id,
                        job_id=job_id,
                        attempt_id=attempt_id,
                    )
                    or (f"{run_id}/{job_id}/{attempt_id}" if (run_id and job_id and attempt_id) else None)
                )
                if resolved_key:
                    return pq_root, resolved_key

    # Fallback: attempt-local ATIF directory
    for cand in (attempt_dir / "atif", attempt_dir / "artifacts" / "atif"):
        if (cand / "trajectory.json").is_file():
            return cand, None
        if cand.is_dir():
            for child in sorted(cand.iterdir()):
                if (child / "trajectory.json").is_file():
                    return child, None
    return None


class CompositeAttemptArchiver:
    """Independent multi-output archiver (e.g. `raw` + optional `atif` via M1b `traj_store`) (§8.2).

    Guarantees:
    - Each output commits independently; an optional/ATIF failure NEVER rolls back `raw`
      and NEVER triggers episode re-execution.
    - Store lock conflicts (`BlockingIOError` / `TimeoutError`) from external compact/gc/pack writers
      convert cleanly to `state="failed"` with `store_lock_conflict` error detail.
    - Scratch cleanup runs ONLY after all `required_outputs` are durably committed.
    """

    def __init__(
        self,
        raw_archiver: LocalRawArchiver | None = None,
        *,
        extra_handlers: dict[str, Any] | None = None,
        max_workers: int = 2,
    ) -> None:
        self._owns_raw = raw_archiver is None
        self.raw_archiver = raw_archiver or LocalRawArchiver(max_workers=max(1, int(max_workers)))
        self.extra_handlers: dict[str, Any] = dict(extra_handlers or {})
        self._extra_executor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="exp-extra-archiver",
        )
        self._extra_lock = threading.Lock()
        self._extra_cond = threading.Condition(self._extra_lock)
        self._active_extra: dict[tuple[str, str], int] = {}
        self._closed = False

    def is_copy_in_flight(self, job_id: str, attempt_id: str) -> bool:
        if self.raw_archiver.is_copy_in_flight(job_id, attempt_id):
            return True
        with self._extra_lock:
            return self._active_extra.get((job_id, attempt_id), 0) > 0

    def wait_for_copy_idle(self, job_id: str, attempt_id: str, *, timeout_s: float | None = None) -> bool:
        raw_ok = self.raw_archiver.wait_for_copy_idle(job_id, attempt_id, timeout_s=timeout_s)
        key = (job_id, attempt_id)
        with self._extra_cond:
            extra_ok = self._extra_cond.wait_for(lambda: self._active_extra.get(key, 0) == 0, timeout=timeout_s)
        return raw_ok and extra_ok

    def wait_for_all_idle(self, *, timeout_s: float | None = None) -> bool:
        raw_ok = self.raw_archiver.wait_for_all_idle(timeout_s=timeout_s)
        with self._extra_cond:
            extra_ok = self._extra_cond.wait_for(lambda: not self._active_extra, timeout=timeout_s)
        return raw_ok and extra_ok

    def _run_extra_sync(self, out_type: str, handler: Any, attempt: FinishedAttempt) -> OutputArchiveReceipt:
        try:
            res = handler(attempt)
            if isinstance(res, OutputArchiveReceipt):
                return res
            return OutputArchiveReceipt(
                output_type=out_type,
                state="failed",
                error=f"Invalid receipt type from {out_type} handler: {type(res).__name__}",
            )
        except (BlockingIOError, TimeoutError) as exc:
            return OutputArchiveReceipt(
                output_type=out_type,
                state="failed",
                error=f"store_lock_conflict: {type(exc).__name__}: {exc}",
            )
        except Exception as exc:
            return OutputArchiveReceipt(
                output_type=out_type,
                state="failed",
                error=f"{type(exc).__name__}: {exc}",
            )

    async def archive(
        self,
        attempt: FinishedAttempt,
        required_outputs: tuple[str, ...] = ("raw",),
    ) -> ArchiveReceipt:
        loop = asyncio.get_running_loop()
        # Run all requested outputs plus any registered optional extra outputs independently
        requested = list(dict.fromkeys([*required_outputs, *self.extra_handlers.keys()]))
        outputs: dict[str, OutputArchiveReceipt] = {}
        key = (attempt.job_id, attempt.attempt_id)

        def _release_extra(_fut: Any = None) -> None:
            with self._extra_cond:
                rem = self._active_extra.get(key, 0) - 1
                if rem <= 0:
                    self._active_extra.pop(key, None)
                else:
                    self._active_extra[key] = rem
                self._extra_cond.notify_all()

        for out_type in requested:
            if out_type == "raw":
                raw_receipt = await self.raw_archiver.archive(attempt, ("raw",))
                outputs["raw"] = raw_receipt.outputs["raw"]
            elif out_type in self.extra_handlers:
                handler = self.extra_handlers[out_type]
                with self._extra_lock:
                    self._active_extra[key] = self._active_extra.get(key, 0) + 1
                try:
                    cf_fut = self._extra_executor.submit(self._run_extra_sync, out_type, handler, attempt)
                except BaseException:
                    _release_extra()
                    raise
                cf_fut.add_done_callback(_release_extra)
                outputs[out_type] = await asyncio.wrap_future(cf_fut, loop=loop)
            else:
                outputs[out_type] = OutputArchiveReceipt(
                    output_type=out_type,
                    state="failed",
                    error=f"No archive handler configured for output type {out_type!r}",
                )
        return ArchiveReceipt(
            job_id=attempt.job_id,
            attempt_id=attempt.attempt_id,
            slot_id=attempt.slot_id,
            outputs=outputs,
        )

    async def clean_scratch(
        self,
        attempt: FinishedAttempt,
        *,
        archive_commit_verified: bool,
    ) -> bool:
        if not archive_commit_verified or self.is_copy_in_flight(attempt.job_id, attempt.attempt_id):
            return False
        return await self.raw_archiver.clean_scratch(
            attempt,
            archive_commit_verified=archive_commit_verified,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._extra_executor.shutdown(wait=True)
            for handler in self.extra_handlers.values():
                close_fn = getattr(handler, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception as exc:
                        logger.debug("Failed closing archive handler %r: %s", handler, exc)
            if self._owns_raw:
                self.raw_archiver.close()


TRAJ_STORE_LOCK_CONFLICT_EXIT_CODE = 75


def _read_json_dict_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _build_traj_store_run_meta(
    manifest: dict[str, Any],
    attempt: FinishedAttempt,
) -> dict[str, Any]:
    """Construct canonical traj_store `run_meta` from frozen dynamic_worklist manifest and attempt files."""
    jobs_by_id = {
        str(j["id"]): j
        for j in (manifest.get("jobs") or [])
        if isinstance(j, dict) and j.get("id")
    }
    tasks_by_id = {
        str(t["id"]): t
        for t in (manifest.get("tasks") or [])
        if isinstance(t, dict) and t.get("id")
    }
    job_meta = jobs_by_id.get(attempt.job_id) or {}
    task_id = str(job_meta.get("task") or job_meta.get("raw_task_id") or attempt.job_id)
    task_meta = tasks_by_id.get(task_id) or {}

    bench = _as_dict(manifest.get("benchmark"))
    proto = _as_dict(manifest.get("protocol"))
    model = _as_dict(manifest.get("model"))
    base = _as_dict(manifest.get("baseline"))

    outcome = _read_json_dict_optional(attempt.attempt_dir / "outcome.json")
    status = _read_json_dict_optional(attempt.attempt_dir / "status.json")
    decision = _as_dict(outcome.get("decision"))

    classification = (
        decision.get("classification")
        or outcome.get("classification")
        or status.get("classification")
    )
    elapsed_s = outcome["elapsed_s"] if outcome.get("elapsed_s") is not None else status.get("elapsed_s")
    exit_code = outcome["exit_code"] if outcome.get("exit_code") is not None else status.get("exit_code")

    schema_ver = proto.get("schema_version")
    if schema_ver is None:
        schema_ver = base.get("schema_version")

    meta: dict[str, Any] = {
        "run_id": str(manifest.get("run_id") or attempt.run_id),
        "episode_id": attempt.job_id,
        "attempt_id": attempt.attempt_id,
        "benchmark": str(bench.get("name") or base.get("runtime_profile") or "unknown"),
        "suite": str(job_meta.get("suite") or task_meta.get("suite") or "unknown"),
        "task": task_id,
        "task_sha256": str(task_meta.get("task_sha256") or ""),
        "seed": int(job_meta.get("seed", task_meta.get("seed", 0))),
        "repeat": int(job_meta.get("repeat", 0)),
        "max_steps": task_meta.get("max_steps"),
        "model": str(model.get("model") or ""),
        "protocol": str(proto.get("name") or base.get("name") or "unknown"),
        "provider_profile": str(model.get("provider_profile") or ""),
        "resolved_harness_sha256": str(manifest.get("harness_sha256") or ""),
        "status_classification": classification,
        "status_elapsed_s": elapsed_s,
        "status_exit_code": exit_code,
        "attempt_dir": str(attempt.attempt_dir),
    }
    if isinstance(schema_ver, int) and not isinstance(schema_ver, bool):
        meta["harness_schema_version"] = int(schema_ver)
    return meta


def _locate_attempt_session_dir(attempt: FinishedAttempt) -> tuple[Path | None, str | None, bool]:
    """Find the single episode session dir inside scratch or archived raw tree.

    Returns `(session_dir, error_msg, is_multi_session_conflict)`.
    """
    roots: list[Path] = []
    if attempt.scratch_dir is not None and attempt.scratch_dir.is_dir():
        roots.append(attempt.scratch_dir)
    status = _read_json_dict_optional(attempt.attempt_dir / "status.json")
    archive_commit = _read_json_dict_optional(attempt.attempt_dir / "archive_commit.json")
    art_root = locate_attempt_artifact_root(attempt.attempt_dir, status=status, archive_commit=archive_commit)
    if art_root is not None and art_root not in roots:
        roots.append(art_root)

    for base in roots:
        runs_dir = base / "runs"
        if not runs_dir.is_dir():
            continue
        sess_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir() and not p.is_symlink())
        if len(sess_dirs) == 1:
            return sess_dirs[0], None, False
        if len(sess_dirs) > 1:
            return None, f"Expected 1 session dir under {runs_dir}, found {len(sess_dirs)}", True
    return None, f"No episode session dir found in scratch or archived artifacts for {attempt.job_id}/{attempt.attempt_id}", False


def _is_no_session_prestart_attempt(attempt: FinishedAttempt) -> bool:
    """Return True when an attempt never produced a result/session (e.g. pre-start failure)."""
    if attempt.expected_result_sha256 is not None:
        return False
    outcome = _read_json_dict_optional(attempt.attempt_dir / "outcome.json")
    decision = _as_dict(outcome.get("decision"))
    classification = str(decision.get("classification") or outcome.get("classification") or "")
    if classification in {"success", "task_failure"}:
        return False
    return True


def _extract_pack_error_detail(payload: dict[str, Any], stderr: str, returncode: int) -> str:
    parts: list[str] = []
    if payload.get("error"):
        parts.append(str(payload["error"]))
    outs = payload.get("outputs")
    if isinstance(outs, dict):
        for name, item in outs.items():
            if isinstance(item, dict) and item.get("status") == "failed" and item.get("error"):
                parts.append(f"{name}: {item['error']}")
    if stderr.strip():
        parts.append(stderr.strip())
    if parts:
        return "; ".join(parts)[:1000]
    return f"traj_store pack-episode failed with exit code {returncode}"


class PackWorkerUnsupportedError(RuntimeError):
    """Raised when the installed `traj_store` CLI does not expose the `pack-worker` subcommand."""


@dataclass(frozen=True)
class PackEpisodeRequest:
    """Line-delimited JSON request payload sent to persistent `traj_store pack-worker`."""

    request_id: str
    raw_source_dir: str
    store_root: str
    run_id: str
    job_id: str
    attempt_id: str
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "raw_source_dir": self.raw_source_dir,
            "store_root": self.store_root,
            "run_id": self.run_id,
            "job_id": self.job_id,
            "attempt_id": self.attempt_id,
            "options": dict(self.options),
        }


@dataclass(frozen=True)
class PackEpisodeResponse:
    """Line-delimited JSON response returned by persistent `traj_store pack-worker`."""

    request_id: str
    ok: bool
    atif_dir: str | None = None
    episode_key: str | None = None
    manifest_sha256: str | None = None
    total_bytes: int = 0
    error: str | None = None
    error_type: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, default_request_id: str = "") -> PackEpisodeResponse:
        raw_total = data.get("total_bytes")
        if raw_total is None:
            raw_total = data.get("size_bytes")
        if raw_total is None:
            outputs = data.get("outputs")
            if isinstance(outputs, dict):
                atif_entry = outputs.get("atif")
                if isinstance(atif_entry, dict) and atif_entry.get("size_bytes") is not None:
                    raw_total = atif_entry.get("size_bytes")
        total_bytes = 0
        if raw_total is not None and not isinstance(raw_total, bool):
            try:
                total_bytes = int(raw_total)
            except (TypeError, ValueError):
                total_bytes = 0
        return cls(
            request_id=str(data.get("request_id") or default_request_id),
            ok=bool(data.get("ok", False)),
            atif_dir=str(data["atif_dir"]) if data.get("atif_dir") is not None else None,
            episode_key=str(data["episode_key"]) if data.get("episode_key") is not None else None,
            manifest_sha256=str(data["manifest_sha256"]) if data.get("manifest_sha256") is not None else None,
            total_bytes=total_bytes,
            error=str(data["error"]) if data.get("error") is not None else None,
            error_type=str(data["error_type"]) if data.get("error_type") is not None else None,
        )


def _looks_like_unsupported_subcommand(stderr_text: str) -> bool:
    low = stderr_text.lower()
    return (
        "pack-worker" in low
        and (
            "invalid choice" in low
            or "unrecognized arguments" in low
            or "no such command" in low
            or "unknown command" in low
        )
    )


class TrajStorePackWorker:
    """Persistent child process running `traj_tools_python -m traj_store pack-worker`.

    - Speaks line-delimited JSON (NDJSON) over stdin/stdout (logs isolated to stderr).
    - Amortizes pyarrow/duckdb import to once per run (eliminates per-episode cold start).
    - Automatically restarts on unexpected exit or per-request timeout; supports graceful drain (`{"op": "shutdown"}`).
    - Raises `PackWorkerUnsupportedError` if legacy `traj_store` does not expose `pack-worker`.
    """

    def __init__(
        self,
        *,
        traj_tools_python: Path | str,
        lock_timeout_s: float = 30.0,
        worker_cmd: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.traj_tools_python = Path(traj_tools_python)
        self.lock_timeout_s = float(lock_timeout_s)
        self._worker_cmd = (
            list(worker_cmd)
            if worker_cmd is not None
            else [str(self.traj_tools_python), "-m", "traj_store", "pack-worker"]
        )
        self._extra_env = dict(extra_env or {})
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_buf = bytearray()
        self._ready_received = False
        self._stderr_lines: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self._spawn_count = 0
        self._completed_requests = 0
        self._unsupported = False
        self._closed = False

    @property
    def spawn_count(self) -> int:
        return self._spawn_count

    @property
    def restart_count(self) -> int:
        return max(0, self._spawn_count - 1)

    @property
    def is_unsupported(self) -> bool:
        return self._unsupported

    def _drain_stderr(self, stream: Any, buf: list[str]) -> None:
        try:
            for line in stream:
                buf.append(line.rstrip("\n"))
                if len(buf) > 200:
                    del buf[:-200]
        except (OSError, ValueError):
            pass

    def _kill_proc_locked(self) -> None:
        proc = self._proc
        self._proc = None
        stderr_thread = self._stderr_thread
        self._stderr_thread = None
        self._stdout_buf.clear()
        self._ready_received = False
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        if stderr_thread is not None:
            stderr_thread.join(timeout=0.5)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def _collect_exit_and_kill_locked(self, proc: subprocess.Popen[str]) -> tuple[int | None, str]:
        rc: int | None = proc.poll()
        if rc is None:
            try:
                rc = proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._kill_proc_locked()
                rc = proc.poll()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=0.5)
        stderr_tail = "\n".join(self._stderr_lines[-20:])
        self._kill_proc_locked()
        return rc, stderr_tail

    def _maybe_raise_unsupported_locked(self, rc: int | None, stderr_tail: str) -> None:
        if self._completed_requests == 0 and rc != 0 and _looks_like_unsupported_subcommand(stderr_tail):
            self._unsupported = True
            raise PackWorkerUnsupportedError(f"traj_store does not support pack-worker: {stderr_tail[:300]}")

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._kill_proc_locked()
        env = dict(os.environ)
        env["TRAJ_STORE_LOCK_TIMEOUT_S"] = str(self.lock_timeout_s)
        env.update(self._extra_env)
        proc = subprocess.Popen(
            self._worker_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
            start_new_session=True,
        )
        self._proc = proc
        self._stdout_buf.clear()
        self._ready_received = False
        self._spawn_count += 1
        self._stderr_lines = []
        if proc.stderr is not None:
            t = threading.Thread(
                target=self._drain_stderr,
                args=(proc.stderr, self._stderr_lines),
                name="traj-pack-worker-stderr",
                daemon=True,
            )
            t.start()
            self._stderr_thread = t
        return proc

    def _read_response_line_locked(self, proc: subprocess.Popen[str], *, deadline: float) -> tuple[str | None, bool]:
        """Read one NDJSON line from proc.stdout with bounded deadline, preserving buffered tail bytes."""
        assert proc.stdout is not None
        nl = self._stdout_buf.find(b"\n")
        if nl != -1:
            line = bytes(self._stdout_buf[:nl]).decode("utf-8", errors="replace")
            del self._stdout_buf[: nl + 1]
            return line, False

        fd = proc.stdout.fileno()
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None, True
                events = sel.select(timeout=min(0.25, rem))
                if not events:
                    if proc.poll() is not None and not self._stdout_buf:
                        return None, False
                    continue
                chunk = os.read(fd, 4096)
                if not chunk:
                    if self._stdout_buf:
                        line = bytes(self._stdout_buf).decode("utf-8", errors="replace")
                        self._stdout_buf.clear()
                        return line, False
                    return None, False
                self._stdout_buf.extend(chunk)
                nl = self._stdout_buf.find(b"\n")
                if nl != -1:
                    line = bytes(self._stdout_buf[:nl]).decode("utf-8", errors="replace")
                    del self._stdout_buf[: nl + 1]
                    return line, False

    def _send_and_read_locked(
        self,
        request: PackEpisodeRequest,
        *,
        timeout_s: float,
    ) -> PackEpisodeResponse:
        proc = self._ensure_started_locked()
        assert proc.stdin is not None
        wire = json.dumps({"op": "pack", **request.to_dict()}, ensure_ascii=False) + "\n"
        proc.stdin.write(wire)
        proc.stdin.flush()

        deadline = time.monotonic() + max(0.05, float(timeout_s))
        while True:
            line, timed_out = self._read_response_line_locked(proc, deadline=deadline)
            if timed_out:
                self._kill_proc_locked()
                return PackEpisodeResponse(
                    request_id=request.request_id,
                    ok=False,
                    error=f"pack_episode_timeout: persistent pack-worker exceeded {timeout_s:.1f}s",
                )

            if line is None:
                rc, stderr_tail = self._collect_exit_and_kill_locked(proc)
                self._maybe_raise_unsupported_locked(rc, stderr_tail)
                return PackEpisodeResponse(
                    request_id=request.request_id,
                    ok=False,
                    error=f"pack-worker exited unexpectedly (rc={rc}): {stderr_tail[:500]}",
                )

            if not line.strip():
                continue

            try:
                payload = json.loads(line)
            except ValueError as exc:
                self._kill_proc_locked()
                return PackEpisodeResponse(
                    request_id=request.request_id,
                    ok=False,
                    error=f"Malformed JSON from pack-worker: {exc}",
                )
            if not isinstance(payload, dict):
                self._kill_proc_locked()
                return PackEpisodeResponse(
                    request_id=request.request_id,
                    ok=False,
                    error="Malformed non-object JSON response from pack-worker",
                )
            if payload.get("op") == "ready" and not self._ready_received and "request_id" not in payload:
                self._ready_received = True
                continue
            resp_req_id = payload.get("request_id")
            if resp_req_id != request.request_id:
                self._kill_proc_locked()
                return PackEpisodeResponse(
                    request_id=request.request_id,
                    ok=False,
                    error=(
                        f"pack-worker protocol desync: expected request_id={request.request_id!r}, "
                        f"got {resp_req_id!r}"
                    ),
                )
            self._completed_requests += 1
            return PackEpisodeResponse.from_dict(payload, default_request_id=request.request_id)

    def pack(self, request: PackEpisodeRequest, *, timeout_s: float = 300.0) -> PackEpisodeResponse:
        """Send one episode pack request to the persistent worker, restarting transparently if dead before send."""
        with self._lock:
            if self._closed:
                return PackEpisodeResponse(request_id=request.request_id, ok=False, error="pack-worker is closed")
            if self._unsupported:
                raise PackWorkerUnsupportedError("traj_store does not support pack-worker")
            try:
                return self._send_and_read_locked(request, timeout_s=timeout_s)
            except (BrokenPipeError, OSError):
                proc = self._proc
                if proc is not None:
                    rc, stderr_tail = self._collect_exit_and_kill_locked(proc)
                    self._maybe_raise_unsupported_locked(rc, stderr_tail)
                else:
                    self._kill_proc_locked()
                # Worker died between requests; restart once and retry send.
                try:
                    return self._send_and_read_locked(request, timeout_s=timeout_s)
                except PackWorkerUnsupportedError:
                    raise
                except OSError as exc:
                    proc2 = self._proc
                    if proc2 is not None:
                        rc2, stderr_tail2 = self._collect_exit_and_kill_locked(proc2)
                        self._maybe_raise_unsupported_locked(rc2, stderr_tail2)
                    else:
                        self._kill_proc_locked()
                    return PackEpisodeResponse(
                        request_id=request.request_id,
                        ok=False,
                        error=f"pack-worker restart failed: {type(exc).__name__}: {exc}",
                    )

    def close(self) -> None:
        """Send graceful `{"op": "shutdown"}` and wait briefly before forcing process termination."""
        with self._lock:
            self._closed = True
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=3.0)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            self._kill_proc_locked()


class TrajStoreAtifHandler:
    """Out-of-process ATIF archiver using persistent `TrajStorePackWorker` with one-shot `pack-episode` fallback.

    Designed to plug into `CompositeAttemptArchiver.extra_handlers['atif']` without adding
    `pyarrow`/`duckdb`/`atif` dependencies into `.venvs/libero-local/planner`.
    """

    def __init__(
        self,
        *,
        traj_tools_python: Path | str,
        store_root: Path | str,
        manifest: dict[str, Any],
        traj_store_cfg: dict[str, Any],
        use_persistent_worker: bool = True,
        pack_worker: TrajStorePackWorker | None = None,
    ) -> None:
        self.traj_tools_python = Path(traj_tools_python)
        self.store_root = Path(store_root)
        self.manifest = manifest
        self.traj_store_cfg = traj_store_cfg
        self._owns_worker = pack_worker is None
        self._use_persistent_worker = bool(use_persistent_worker and traj_store_cfg.get("use_pack_worker", True))
        self._pack_worker: TrajStorePackWorker | None = pack_worker
        self._worker_lock = threading.Lock()

    def _get_or_create_worker(self, lock_timeout_s: float) -> TrajStorePackWorker | None:
        if not self._use_persistent_worker and self._pack_worker is None:
            return None
        with self._worker_lock:
            if self._pack_worker is None and self._use_persistent_worker:
                self._pack_worker = TrajStorePackWorker(
                    traj_tools_python=self.traj_tools_python,
                    lock_timeout_s=lock_timeout_s,
                )
            if self._pack_worker is not None and self._pack_worker.is_unsupported:
                return None
            return self._pack_worker

    def close(self) -> None:
        with self._worker_lock:
            worker = self._pack_worker
            self._pack_worker = None
        if worker is not None and self._owns_worker:
            worker.close()

    def _pack_via_worker(
        self,
        worker: TrajStorePackWorker,
        attempt: FinishedAttempt,
        session_dir: Path,
        run_meta: dict[str, Any],
        *,
        container: str,
        shard_size: int,
        row_group_rows: int,
        max_row_group_mb: int,
        video_enabled: bool,
        pack_timeout_s: float,
    ) -> OutputArchiveReceipt | None:
        req = PackEpisodeRequest(
            request_id=f"{attempt.job_id}:{attempt.attempt_id}:{uuid.uuid4().hex[:8]}",
            raw_source_dir=str(session_dir),
            store_root=str(self.store_root),
            run_id=attempt.run_id,
            job_id=attempt.job_id,
            attempt_id=attempt.attempt_id,
            options={
                "outputs": ["atif"],
                "container": container,
                "shard_size": shard_size,
                "row_group_rows": row_group_rows,
                "max_row_group_mb": max_row_group_mb,
                "video": video_enabled,
                "run_meta": run_meta,
            },
        )
        try:
            resp = worker.pack(req, timeout_s=pack_timeout_s)
        except PackWorkerUnsupportedError:
            self._use_persistent_worker = False
            return None

        if resp.error_type == "store_lock_conflict":
            return OutputArchiveReceipt(
                output_type="atif",
                state="failed",
                error=f"store_lock_conflict: {resp.error or 'lock conflict'}",
            )
        if resp.ok:
            return OutputArchiveReceipt(
                output_type="atif",
                state="committed",
                artifact_dir=resp.atif_dir,
                file_count=1,
                total_bytes=resp.total_bytes,
                manifest_sha256=resp.manifest_sha256,
                episode_key=resp.episode_key,
            )
        return OutputArchiveReceipt(
            output_type="atif",
            state="failed",
            artifact_dir=resp.atif_dir,
            error=resp.error or "pack-worker failed",
        )

    def _pack_one_shot(
        self,
        attempt: FinishedAttempt,
        session_dir: Path,
        run_meta: dict[str, Any],
        *,
        container: str,
        shard_size: int,
        row_group_rows: int,
        max_row_group_mb: int,
        video_enabled: bool,
        pack_timeout_s: float,
        lock_timeout_s: float,
    ) -> OutputArchiveReceipt:
        meta_tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                prefix=f"traj_meta_{attempt.job_id}_{attempt.attempt_id}_",
                suffix=".json",
                delete=False,
            ) as tmp_f:
                meta_tmp_path = Path(tmp_f.name)
                json.dump(run_meta, tmp_f, ensure_ascii=False)

            cmd = [
                str(self.traj_tools_python),
                "-m",
                "traj_store",
                "pack-episode",
                str(session_dir),
                "--out",
                str(self.store_root),
                "--outputs",
                "atif",
                "--container",
                container,
                "--shard-size",
                str(shard_size),
                "--row-group-rows",
                str(row_group_rows),
                "--max-row-group-mb",
                str(max_row_group_mb),
                "--video" if video_enabled else "--no-video",
                "--meta-json",
                str(meta_tmp_path),
            ]
            env = dict(os.environ)
            env["TRAJ_STORE_LOCK_TIMEOUT_S"] = str(lock_timeout_s)
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=pack_timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            return OutputArchiveReceipt(
                output_type="atif",
                state="failed",
                error=f"pack_episode_timeout: exceeded {pack_timeout_s:.1f}s ({exc})",
            )
        except OSError as exc:
            return OutputArchiveReceipt(
                output_type="atif",
                state="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if meta_tmp_path is not None:
                try:
                    meta_tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

        payload: dict[str, Any] = {}
        if proc.stdout.strip():
            try:
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                payload = {}

        if proc.returncode == TRAJ_STORE_LOCK_CONFLICT_EXIT_CODE or payload.get("error_type") == "store_lock_conflict":
            detail = _extract_pack_error_detail(payload, proc.stderr, proc.returncode)
            return OutputArchiveReceipt(
                output_type="atif",
                state="failed",
                error=f"store_lock_conflict: {detail}",
            )

        atif_out = (payload.get("outputs") or {}).get("atif")
        if isinstance(atif_out, dict):
            st = atif_out.get("status")
            if proc.returncode == 0 and st in {"complete", "partial"}:
                ep_key = payload.get("episode_key")
                return OutputArchiveReceipt(
                    output_type="atif",
                    state="committed",
                    artifact_dir=atif_out.get("path"),
                    file_count=1,
                    total_bytes=int(atif_out.get("size_bytes") or 0),
                    manifest_sha256=atif_out.get("sha256"),
                    episode_key=str(ep_key) if isinstance(ep_key, str) and ep_key else None,
                )
            err_msg = _extract_pack_error_detail(payload, proc.stderr, proc.returncode)
            return OutputArchiveReceipt(
                output_type="atif",
                state="failed",
                artifact_dir=atif_out.get("path"),
                error=err_msg,
            )

        err_text = _extract_pack_error_detail(payload, proc.stderr, proc.returncode)
        return OutputArchiveReceipt(
            output_type="atif",
            state="failed",
            error=err_text,
        )

    def __call__(self, attempt: FinishedAttempt) -> OutputArchiveReceipt:
        # Idempotency shortcut: if ATIF is already durably committed for this attempt, preserve it.
        existing_commit = _read_json_dict_optional(attempt.attempt_dir / "archive_commit.json")
        prev_atif = (existing_commit.get("outputs") or {}).get("atif")
        if isinstance(prev_atif, dict) and prev_atif.get("state") == "committed":
            return OutputArchiveReceipt.from_dict(prev_atif)

        session_dir, loc_err, is_multi_conflict = _locate_attempt_session_dir(attempt)
        if session_dir is None:
            if not is_multi_conflict and _is_no_session_prestart_attempt(attempt):
                # Pre-start/no-session attempt has nothing for ATIF to pack; commit no-op so slots are not bricked.
                return OutputArchiveReceipt(
                    output_type="atif",
                    state="committed",
                    artifact_dir=None,
                    file_count=0,
                    total_bytes=0,
                )
            return OutputArchiveReceipt(output_type="atif", state="failed", error=loc_err)

        atif_cfg = _as_dict(self.traj_store_cfg.get("atif"))
        pq_cfg = _as_dict(atif_cfg.get("parquet"))
        container = str(atif_cfg.get("container", "parquet"))
        shard_size = int(pq_cfg.get("shard_size", 100))
        row_group_rows = int(pq_cfg.get("row_group_rows", 1))
        max_row_group_mb = int(pq_cfg.get("max_row_group_mb", 64))
        video_enabled = bool(self.traj_store_cfg.get("video", True))
        pack_timeout_s = float(self.traj_store_cfg.get("pack_timeout_s", 300.0))
        lock_timeout_s = float(self.traj_store_cfg.get("lock_timeout_s", 30.0))

        run_meta = _build_traj_store_run_meta(self.manifest, attempt)
        worker = self._get_or_create_worker(lock_timeout_s)
        if worker is not None:
            worker_receipt = self._pack_via_worker(
                worker,
                attempt,
                session_dir,
                run_meta,
                container=container,
                shard_size=shard_size,
                row_group_rows=row_group_rows,
                max_row_group_mb=max_row_group_mb,
                video_enabled=video_enabled,
                pack_timeout_s=pack_timeout_s,
            )
            if worker_receipt is not None:
                return worker_receipt

        return self._pack_one_shot(
            attempt,
            session_dir,
            run_meta,
            container=container,
            shard_size=shard_size,
            row_group_rows=row_group_rows,
            max_row_group_mb=max_row_group_mb,
            video_enabled=video_enabled,
            pack_timeout_s=pack_timeout_s,
            lock_timeout_s=lock_timeout_s,
        )


def run_traj_store_compact(
    *,
    traj_tools_python: Path | str,
    store_root: Path | str,
    traj_store_cfg: dict[str, Any],
    timeout_s: float | None = None,
) -> tuple[bool, str]:
    """Run non-fatal `traj_store compact` on store_root after a batch finishes."""
    root = Path(store_root)
    if not (root / "data" / "CURRENT").is_file():
        return True, "skipped (no Parquet data/CURRENT)"

    atif_cfg = _as_dict(traj_store_cfg.get("atif"))
    pq_cfg = _as_dict(atif_cfg.get("parquet"))
    shard_size = int(pq_cfg.get("shard_size", 100))
    row_group_rows = int(pq_cfg.get("row_group_rows", 1))
    max_row_group_mb = int(pq_cfg.get("max_row_group_mb", 64))
    lock_timeout_s = float(traj_store_cfg.get("lock_timeout_s", 30.0))
    effective_timeout = float(timeout_s if timeout_s is not None else traj_store_cfg.get("pack_timeout_s", 300.0))

    cmd = [
        str(traj_tools_python),
        "-m",
        "traj_store",
        "compact",
        str(root),
        "--shard-size",
        str(shard_size),
        "--row-group-rows",
        str(row_group_rows),
        "--max-row-group-mb",
        str(max_row_group_mb),
    ]
    env = dict(os.environ)
    env["TRAJ_STORE_LOCK_TIMEOUT_S"] = str(lock_timeout_s)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=effective_timeout, env=env)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, f"{type(exc).__name__}: {exc}"

    if proc.returncode == 0:
        try:
            data = json.loads(proc.stdout)
            return True, (
                f"compacted={data.get('episodes_compacted', 0)} "
                f"shards={len(data.get('shards_written') or [])} "
                f"manifest_v={data.get('new_manifest_version')}"
            )
        except ValueError:
            return True, "compacted"
    if proc.returncode == TRAJ_STORE_LOCK_CONFLICT_EXIT_CODE:
        return False, f"store_lock_conflict: {proc.stderr.strip() or proc.stdout.strip()}"
    return False, (proc.stderr.strip() or proc.stdout.strip() or f"exit_code={proc.returncode}")[:500]
