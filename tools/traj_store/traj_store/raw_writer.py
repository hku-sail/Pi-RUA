"""Independent raw session archiver with zero ATIF dependencies."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from traj_store.config import (
    LinkMode,
    atomic_write_json,
    file_lock,
    fsync_directory,
    make_episode_file_key,
    make_episode_key,
    utc_now_iso,
)

RAW_MANIFEST_VERSION = 1
RAW_MANIFEST_FILENAME = "raw_manifest.json"
_COPY_CHUNK_BYTES = 1024 * 1024
SyncPolicy = Literal["commit_only", "per_file"]


class RawArchiveError(RuntimeError):
    """Base error raised when raw session archiving fails."""


class RawConflictError(RawArchiveError):
    """Raised when an episode raw archive already exists with different content."""


@dataclass(frozen=True)
class RawFileEntry:
    relpath: str
    size_bytes: int
    sha256: str
    view_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "relpath": self.relpath,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "view_type": self.view_type,
        }


@dataclass(frozen=True)
class RawWriteResult:
    episode_key: str
    episode_file_key: str
    raw_dir: Path
    manifest_path: Path
    file_count: int
    total_bytes: int
    content_sha256: str
    link_mode: LinkMode
    skipped: bool
    missing_expected: list[str]
    dangling_symlinks: list[str]


def classify_view_type(relpath: str) -> str:
    """Classify a session-relative POSIX file path into a diagnostic view type."""
    posix = PurePosixPath(relpath)
    parts = posix.parts
    if not parts:
        return "other"
    top = parts[0]
    if top == "codex_responses":
        return "wire_codex"
    if top == "claude_messages":
        return "wire_claude"
    if top == "pi_agent_responses":
        return "wire_pi_agent"
    if top in {".codex", ".claude", ".pi_agent"}:
        return "agent_state"
    if top == "images":
        return "image"
    if relpath == "environment/native/physics.jsonl":
        return "physics"
    if posix.suffix.lower() == ".mp4":
        return "video"
    if top == "environment":
        return "environment"
    if relpath == "trajectory.jsonl":
        return "trajectory_events"
    if relpath in {"train.jsonl", "train.invalid.jsonl"}:
        return "train_export"
    if relpath == "model_metrics.jsonl":
        return "metrics"
    if top in {
        "effective_harness.json",
        "effective_tools.json",
        "effective_skills.json",
        "effective_prompt.md",
        "snapshot_aliases.json",
        "result.json",
        "native_outcome.json",
        "tools.json",
        "deployment.json",
        "supervisor.json",
        "finish_request.json",
    }:
        return "harness_metadata"
    return "other"


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_COPY_CHUNK_BYTES):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _copy_and_hash(
    src: Path,
    dst: Path,
    *,
    sync_policy: SyncPolicy = "commit_only",
) -> tuple[str, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total = 0
    with src.open("rb") as reader, dst.open("wb") as writer:
        while chunk := reader.read(_COPY_CHUNK_BYTES):
            writer.write(chunk)
            digest.update(chunk)
            total += len(chunk)
        writer.flush()
        if sync_policy == "per_file":
            os.fsync(writer.fileno())
    return digest.hexdigest(), total


def _compute_content_sha256(
    entries: list[RawFileEntry],
    dangling_symlinks: list[str],
    empty_dirs: list[str],
    skipped_special_files: list[str] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "files": [[e.relpath, e.size_bytes, e.sha256] for e in entries],
        "dangling_symlinks": dangling_symlinks,
        "empty_dirs": empty_dirs,
    }
    if skipped_special_files:
        payload["skipped_special_files"] = skipped_special_files
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _detect_missing_expected(relpaths: set[str]) -> list[str]:
    missing: list[str] = []
    required_files = [
        "trajectory.jsonl",
        "result.json",
        "native_outcome.json",
        "environment/native/physics.jsonl",
        "environment/native/recording.mp4",
    ]
    for name in required_files:
        if name not in relpaths:
            missing.append(name)
    if not any(p.startswith("images/") for p in relpaths):
        missing.append("images/")
    if not any(
        p.startswith(("codex_responses/", "claude_messages/", "pi_agent_responses/"))
        for p in relpaths
    ):
        missing.append("wire_traces(codex_responses|claude_messages|pi_agent_responses)/")
    return missing


def _is_safe_relpath(relpath: str) -> bool:
    if not relpath or relpath.startswith("/") or "\\" in relpath:
        return False
    posix = PurePosixPath(relpath)
    if posix.is_absolute():
        return False
    return all(part not in {"", ".", ".."} for part in posix.parts) and posix.as_posix() == relpath


def _scan_session_tree(
    session_dir: Path,
) -> tuple[list[tuple[str, Path]], list[str], list[str], list[str]]:
    """Collect regular files (plus in-tree file symlinks), empty dirs, skipped symlinks, special files.

    Never dereferences symlinks escaping session_dir.resolve().
    """
    resolved_root = session_dir.resolve()
    files: list[tuple[str, Path]] = []
    dangling_symlinks: list[str] = []
    skipped_special_files: list[str] = []
    all_real_dirs: list[str] = []
    dirs_with_children: set[str] = set()

    for root_str, dirnames, filenames in os.walk(session_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        root = Path(root_str)
        rel_root = root.relative_to(session_dir)
        rel_root_posix = "" if rel_root == Path(".") else rel_root.as_posix()
        if rel_root_posix:
            all_real_dirs.append(rel_root_posix)

        kept_dirs: list[str] = []
        for dname in dirnames:
            dpath = root / dname
            rel_posix = (rel_root / dname).as_posix()
            if dpath.is_symlink():
                if not dpath.exists():
                    dangling_symlinks.append(rel_posix)
                else:
                    try:
                        resolved = dpath.resolve(strict=True)
                    except OSError:
                        dangling_symlinks.append(rel_posix)
                        continue
                    if not resolved.is_relative_to(resolved_root):
                        dangling_symlinks.append(f"{rel_posix} (external_symlink_skipped)")
                    elif resolved.is_file():
                        files.append((rel_posix, resolved))
                        if rel_root_posix:
                            dirs_with_children.add(rel_root_posix)
                    else:
                        dangling_symlinks.append(f"{rel_posix} (directory_symlink_skipped)")
                continue
            kept_dirs.append(dname)
            if rel_root_posix:
                dirs_with_children.add(rel_root_posix)
        dirnames[:] = kept_dirs

        for fname in filenames:
            fpath = root / fname
            rel_posix = (rel_root / fname).as_posix()
            if fpath.is_symlink():
                if not fpath.exists():
                    dangling_symlinks.append(rel_posix)
                    continue
                try:
                    resolved = fpath.resolve(strict=True)
                except OSError:
                    dangling_symlinks.append(rel_posix)
                    continue
                if not resolved.is_relative_to(resolved_root):
                    dangling_symlinks.append(f"{rel_posix} (external_symlink_skipped)")
                    continue
                if resolved.is_file():
                    files.append((rel_posix, resolved))
                    if rel_root_posix:
                        dirs_with_children.add(rel_root_posix)
                else:
                    dangling_symlinks.append(f"{rel_posix} (non_file_symlink_skipped)")
                continue

            try:
                mode = os.lstat(fpath).st_mode
            except OSError:
                skipped_special_files.append(f"{rel_posix} (unreadable)")
                continue
            if stat.S_ISREG(mode):
                files.append((rel_posix, fpath))
                if rel_root_posix:
                    dirs_with_children.add(rel_root_posix)
            else:
                skipped_special_files.append(rel_posix)

    # Leaf directories that ended up containing zero archived files and zero real subdirectories
    empty_dirs = sorted(d for d in all_real_dirs if d not in dirs_with_children)
    files.sort(key=lambda item: item[0])
    dangling_symlinks.sort()
    skipped_special_files.sort()
    return files, empty_dirs, dangling_symlinks, skipped_special_files


def write_raw_session(
    session_dir: Path | str,
    store_root: Path | str,
    *,
    run_id: str,
    episode_id: str,
    attempt_id: str = "attempt_001",
    link_mode: LinkMode = "copy",
    overwrite: bool = False,
    sync_policy: SyncPolicy = "commit_only",
) -> RawWriteResult:
    """Archive a complete raw session directory into <store_root>/raw/<episode_file_key>/.

    Preserves every file and hidden directory (e.g. .codex/, .claude/, videos, wire traces),
    emits raw_manifest.json with per-file SHA256/view_type/missing_expected, and commits
    atomically under a per-episode lock without modifying source files.
    """
    src_root = Path(session_dir)
    if not src_root.is_dir():
        raise RawArchiveError(f"Source session directory does not exist: {src_root}")

    root = Path(store_root)
    if root.resolve().is_relative_to(src_root.resolve()):
        raise RawArchiveError(
            f"store_root ({root}) cannot be placed inside session_dir ({src_root})"
        )

    raw_base = root / "raw"
    raw_base.mkdir(parents=True, exist_ok=True)

    episode_key = make_episode_key(run_id, episode_id, attempt_id)
    episode_file_key = make_episode_file_key(run_id, episode_id, attempt_id)
    target_dir = raw_base / episode_file_key
    manifest_path = target_dir / RAW_MANIFEST_FILENAME
    lock_path = raw_base / f".{episode_file_key}.lock"

    with file_lock(lock_path):
        source_files, empty_dirs, dangling_symlinks, skipped_special = _scan_session_tree(
            src_root
        )

        # Pre-check idempotency / conflict when target already exists.
        if target_dir.exists():
            existing: dict[str, Any] | None = None
            if manifest_path.is_file():
                try:
                    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, ValueError):
                    existing = None

            if existing is None:
                if not overwrite:
                    raise RawArchiveError(
                        f"Existing raw archive at {target_dir} has missing or corrupted "
                        f"{RAW_MANIFEST_FILENAME}; pass overwrite=True to replace"
                    )
            else:
                source_entries: list[RawFileEntry] = []
                for relpath, src_path in source_files:
                    sha, size = _hash_file(src_path)
                    source_entries.append(
                        RawFileEntry(
                            relpath=relpath,
                            size_bytes=size,
                            sha256=sha,
                            view_type=classify_view_type(relpath),
                        )
                    )
                source_content_sha = _compute_content_sha256(
                    source_entries, dangling_symlinks, empty_dirs, skipped_special
                )
                if existing.get("content_sha256") == source_content_sha:
                    ok, _errors = verify_raw_dir(target_dir)
                    if ok:
                        return RawWriteResult(
                            episode_key=episode_key,
                            episode_file_key=episode_file_key,
                            raw_dir=target_dir,
                            manifest_path=manifest_path,
                            file_count=int(existing.get("file_count", len(source_entries))),
                            total_bytes=int(existing.get("total_bytes", 0)),
                            content_sha256=source_content_sha,
                            link_mode=existing.get("link_mode", link_mode),
                            skipped=True,
                            missing_expected=list(existing.get("missing_expected") or []),
                            dangling_symlinks=list(existing.get("dangling_symlinks") or []),
                        )
                elif not overwrite:
                    raise RawConflictError(
                        f"Raw archive already exists for {episode_key} ({episode_file_key}) "
                        f"with different content_sha256; pass overwrite=True to replace"
                    )

        stage_dir = raw_base / f".{episode_file_key}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        stage_session = stage_dir / "session"
        stage_session.mkdir(parents=True, exist_ok=True)

        try:
            for rel_empty in empty_dirs:
                (stage_session / rel_empty).mkdir(parents=True, exist_ok=True)

            entries: list[RawFileEntry] = []
            total_bytes = 0
            for relpath, src_path in source_files:
                dst_path = stage_session / relpath
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                if link_mode == "copy":
                    sha, size = _copy_and_hash(src_path, dst_path, sync_policy=sync_policy)
                elif link_mode == "hardlink":
                    try:
                        os.link(src_path, dst_path)
                    except OSError as exc:
                        if exc.errno == errno.EXDEV:
                            raise RawArchiveError(
                                f"Cannot hardlink across filesystems (EXDEV): "
                                f"{src_path} -> {dst_path}; use link_mode='copy'"
                            ) from exc
                        raise RawArchiveError(
                            f"Failed to hardlink {src_path} -> {dst_path}: {exc}"
                        ) from exc
                    sha, size = _hash_file(dst_path)
                else:
                    raise RawArchiveError(f"Unsupported link_mode: {link_mode!r}")

                entries.append(
                    RawFileEntry(
                        relpath=relpath,
                        size_bytes=size,
                        sha256=sha,
                        view_type=classify_view_type(relpath),
                    )
                )
                total_bytes += size

            relpath_set = {e.relpath for e in entries}
            missing_expected = _detect_missing_expected(relpath_set)
            content_sha256 = _compute_content_sha256(
                entries, dangling_symlinks, empty_dirs, skipped_special
            )

            manifest_payload: dict[str, Any] = {
                "manifest_version": RAW_MANIFEST_VERSION,
                "episode_key": episode_key,
                "episode_file_key": episode_file_key,
                "run_id": run_id,
                "episode_id": episode_id,
                "attempt_id": attempt_id,
                "source_session_name": src_root.name,
                "link_mode": link_mode,
                "created_at_utc": utc_now_iso(),
                "file_count": len(entries),
                "total_bytes": total_bytes,
                "content_sha256": content_sha256,
                "empty_dirs": empty_dirs,
                "dangling_symlinks": dangling_symlinks,
                "skipped_special_files": skipped_special,
                "missing_expected": missing_expected,
                "files": [e.to_dict() for e in entries],
            }
            atomic_write_json(stage_dir / RAW_MANIFEST_FILENAME, manifest_payload)

            # Atomic swap (never modify an existing hardlinked directory in place).
            if not target_dir.exists():
                os.replace(stage_dir, target_dir)
                fsync_directory(raw_base)
            else:
                backup_dir = (
                    raw_base / f".{episode_file_key}.bak.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                )
                os.replace(target_dir, backup_dir)
                try:
                    os.replace(stage_dir, target_dir)
                except BaseException:
                    os.replace(backup_dir, target_dir)
                    raise
                fsync_directory(raw_base)
                shutil.rmtree(backup_dir, ignore_errors=True)
        except BaseException:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise

    return RawWriteResult(
        episode_key=episode_key,
        episode_file_key=episode_file_key,
        raw_dir=target_dir,
        manifest_path=manifest_path,
        file_count=len(entries),
        total_bytes=total_bytes,
        content_sha256=content_sha256,
        link_mode=link_mode,
        skipped=False,
        missing_expected=missing_expected,
        dangling_symlinks=dangling_symlinks,
    )


def _verify_raw_manifest_schema(
    target: Path,
    manifest_path: Path,
    session_root: Path,
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any]], list[str]]:
    """Load raw_manifest.json and validate top-level container and file relpaths."""
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return None, {}, [f"Missing or invalid {RAW_MANIFEST_FILENAME} in {target}"]
    if not session_root.is_dir() or session_root.is_symlink():
        return None, {}, [f"Missing or invalid session/ directory in {target}"]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, {}, [f"Failed to read {manifest_path}: {exc}"]

    if not isinstance(manifest, dict):
        return None, {}, [f"Manifest {manifest_path} must be a JSON object"]

    raw_files = manifest.get("files")
    if not isinstance(raw_files, list):
        return None, {}, ["Manifest 'files' must be a list"]

    errors: list[str] = []
    expected_files: dict[str, dict[str, Any]] = {}
    for idx, entry in enumerate(raw_files):
        if not isinstance(entry, dict):
            errors.append(f"Manifest files[{idx}] is not a JSON object")
            continue
        rel = entry.get("relpath")
        if not isinstance(rel, str) or not _is_safe_relpath(rel):
            errors.append(f"Manifest files[{idx}] has unsafe or invalid relpath: {rel!r}")
            continue
        if rel in expected_files:
            errors.append(f"Manifest contains duplicate relpath: {rel}")
            continue
        expected_files[rel] = entry

    return manifest, expected_files, errors


def _verify_raw_file_hashes(
    session_root: Path,
    expected_files: dict[str, dict[str, Any]],
) -> tuple[list[RawFileEntry], int, list[str]]:
    """Verify every manifested file exists, is not a symlink, and matches size + SHA256."""
    errors: list[str] = []
    rebuilt_entries: list[RawFileEntry] = []
    verified_total_bytes = 0

    for rel in sorted(expected_files):
        entry = expected_files[rel]
        fpath = session_root / rel
        if fpath.is_symlink():
            errors.append(f"Archived entry is a symlink (forbidden): {rel}")
            continue
        if not fpath.is_file():
            errors.append(f"Missing archived file: {rel}")
            continue
        try:
            sha, size = _hash_file(fpath)
        except OSError as exc:
            errors.append(f"Failed to read archived file {rel}: {exc}")
            continue
        if size != entry.get("size_bytes"):
            errors.append(
                f"Size mismatch for {rel}: expected {entry.get('size_bytes')}, got {size}"
            )
        if sha != entry.get("sha256"):
            errors.append(
                f"SHA256 mismatch for {rel}: expected {entry.get('sha256')}, got {sha}"
            )
        verified_total_bytes += size
        rebuilt_entries.append(
            RawFileEntry(
                relpath=rel,
                size_bytes=size,
                sha256=sha,
                view_type=str(entry.get("view_type") or ""),
            )
        )
    return rebuilt_entries, verified_total_bytes, errors


def _verify_no_unexpected_files(
    session_root: Path,
    expected_files: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Walk session/ to ensure no symlinks, no unmanifested files, and declared empty_dirs exist."""
    errors: list[str] = []
    actual_files: set[str] = set()
    for root_str, dirnames, filenames in os.walk(session_root, followlinks=False):
        root = Path(root_str)
        rel_root = root.relative_to(session_root)
        for dname in list(dirnames):
            if (root / dname).is_symlink():
                errors.append(
                    f"Unexpected directory symlink inside raw session: {(rel_root / dname).as_posix()}"
                )
                dirnames.remove(dname)
        for fname in filenames:
            rel_posix = (rel_root / fname).as_posix()
            if (root / fname).is_symlink():
                errors.append(f"Unexpected file symlink inside raw session: {rel_posix}")
            else:
                actual_files.add(rel_posix)

    for rel in sorted(actual_files - set(expected_files.keys())):
        errors.append(f"Unexpected unmanifested file in raw session: {rel}")

    raw_empty = manifest.get("empty_dirs") or []
    if not isinstance(raw_empty, list) or not all(isinstance(d, str) for d in raw_empty):
        errors.append("Manifest 'empty_dirs' must be a list of strings")
        return [], errors

    for rel_dir in raw_empty:
        if not _is_safe_relpath(rel_dir):
            errors.append(f"Unsafe empty_dir relpath in manifest: {rel_dir!r}")
            continue
        dpath = session_root / rel_dir
        if dpath.is_symlink() or not dpath.is_dir():
            errors.append(f"Missing declared empty directory: {rel_dir}")
    return raw_empty, errors


def verify_raw_dir(raw_dir: Path | str) -> tuple[bool, list[str]]:
    """Verify every archived file and manifest invariant in raw/<episode_file_key>/."""
    target = Path(raw_dir)
    manifest_path = target / RAW_MANIFEST_FILENAME
    session_root = target / "session"

    manifest, expected_files, errors = _verify_raw_manifest_schema(
        target, manifest_path, session_root
    )
    if manifest is None:
        return False, errors

    empty_dirs, tree_errors = _verify_no_unexpected_files(session_root, expected_files, manifest)
    errors.extend(tree_errors)

    rebuilt_entries, verified_total_bytes, hash_errors = _verify_raw_file_hashes(
        session_root, expected_files
    )
    errors.extend(hash_errors)

    if manifest.get("file_count") != len(expected_files):
        errors.append(
            f"Manifest file_count mismatch: declared {manifest.get('file_count')}, "
            f"entries {len(expected_files)}"
        )
    if manifest.get("total_bytes") != verified_total_bytes:
        errors.append(
            f"Manifest total_bytes mismatch: declared {manifest.get('total_bytes')}, "
            f"verified {verified_total_bytes}"
        )

    dangling = manifest.get("dangling_symlinks") or []
    skipped_special = manifest.get("skipped_special_files") or []
    if not isinstance(dangling, list) or not isinstance(skipped_special, list):
        errors.append("Manifest symlink/special lists must be lists")
    elif not errors:
        expected_content_sha = _compute_content_sha256(
            rebuilt_entries,
            dangling,
            empty_dirs,
            skipped_special if skipped_special else None,
        )
        if manifest.get("content_sha256") != expected_content_sha:
            errors.append(
                f"Manifest content_sha256 mismatch: declared {manifest.get('content_sha256')}, "
                f"recomputed {expected_content_sha}"
            )

    return (len(errors) == 0), errors
