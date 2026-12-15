"""Single-writer immutable Parquet store with versioned manifests, CURRENT pointer, GC, and lock-free reader (P0-3)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Literal, Protocol, cast, overload

import duckdb
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from traj_store.config import (
    atomic_write_json,
    file_lock,
    fsync_directory,
    utc_now_iso,
)
from traj_store.models import (
    DepthObservation,
    EpisodeBundle,
    EpisodeRecord,
    ExchangeRecord,
    ImageObservation,
    MediaBlob,
)
from traj_store.storage.schema import (
    EPISODE_ARROW_SCHEMA,
    EPISODE_NO_MEDIA_COLUMNS,
    EPISODE_SCALAR_COLUMNS,
    MANIFEST_ARROW_SCHEMA,
    build_episode_compression_config,
    episode_records_to_arrow_table,
    manifest_row_from_episode,
    manifest_rows_to_arrow_table,
    normalize_manifest_table,
)

STORE_LOCK_FILENAME = ".store.lock"
CURRENT_FILENAME = "CURRENT"
_MANIFEST_NAME_RE = re.compile(r"^v(\d{6,})\.parquet$")
_SHARD_NAME_RE = re.compile(r"^shard_(\d{4,})_[0-9a-f]+\.parquet$")
_SAFE_KEY_RE = re.compile(r"^[0-9A-Za-z._-]+$")
_DUCKDB_MEM_LIMIT_RE = re.compile(r"^\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|TB|KIB|MIB|GIB|TIB)$", re.IGNORECASE)
_META_VERSION_KEY = b"traj_store_manifest_version"
_META_PARENT_KEY = b"traj_store_parent_version"


class ParquetStoreError(RuntimeError):
    """Base error for Parquet storage engine failures."""


class EpisodeConflictError(ParquetStoreError):
    """Raised when writing an episode_key with different content_sha256 without overwrite=True."""


class CorruptedParquetError(ParquetStoreError):
    """Raised when read-back verification detects corrupted or invalid Parquet data."""


@dataclass(frozen=True, slots=True)
class BlobCachePolicy:
    """Bounded LRU caching and ParquetFile handle pool limits for TrajectoryReader."""

    max_row_groups: int = 16
    max_bytes: int = 128 * 1024 * 1024
    max_open_files: int = 16


class BlobStoreReader(Protocol):
    """Minimal read-only blob/video protocol satisfied by TrajectoryReader."""

    manifest_version: int

    def get_blob_bytes(self, episode_key: str, blob_id: str) -> tuple[bytes, str]: ...

    def get_video_relpath(self, episode_key: str) -> str | None: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class DuckDbQueryLimits:
    """Sandboxed resource limits enforced on TrajectoryReader.query_sql."""

    memory_limit: str = "2GB"
    threads: int = 4
    max_rows: int = 50_000


@dataclass(frozen=True, slots=True)
class ParquetWriteResult:
    episode_key: str
    episode_file_key: str
    revision: int
    data_relpath: str
    manifest_version: int
    episode_payload_bytes: int
    shard_file_size_bytes: int
    file_size_bytes: int
    content_sha256: str
    file_sha256: str | None
    sha256: str
    skipped: bool


@dataclass(frozen=True, slots=True)
class BatchParquetWriteResult:
    manifest_version: int
    written: tuple[ParquetWriteResult, ...]
    skipped: tuple[ParquetWriteResult, ...]
    conflicts: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class CompactReport:
    store_root: Path
    previous_manifest_version: int
    new_manifest_version: int
    episodes_compacted: int
    shards_written: list[str]
    compacted_episode_paths: dict[str, tuple[str, int]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GcReport:
    store_root: Path
    current_manifest_version: int | None
    kept_manifests: list[str]
    deleted_files: list[str]
    skipped_recent_files: list[str]
    reclaimed_bytes: int
    dry_run: bool


def _fsync_file(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _parse_manifest_version(name: str) -> int | None:
    match = _MANIFEST_NAME_RE.match(name)
    return int(match.group(1)) if match else None


def _is_safe_manifest_relpath(relpath: str) -> bool:
    if not relpath or relpath.startswith("/") or "\\" in relpath:
        return False
    posix = PurePosixPath(relpath)
    return (
        not posix.is_absolute()
        and posix.as_posix() == relpath
        and len(posix.parts) == 2
        and posix.parts[0] == "manifests"
        and _parse_manifest_version(posix.parts[1]) is not None
    )


def _is_safe_episode_data_relpath(relpath: str) -> bool:
    if not relpath or relpath.startswith("/") or "\\" in relpath:
        return False
    posix = PurePosixPath(relpath)
    return (
        not posix.is_absolute()
        and posix.as_posix() == relpath
        and len(posix.parts) == 2
        and posix.parts[0] in {"_staging", "shards"}
        and posix.parts[1].endswith(".parquet")
        and bool(_SAFE_KEY_RE.match(posix.parts[1]))
    )


def resolve_safe_data_relpath(data_dir: Path, relpath: str) -> Path:
    """Resolve an episode data_relpath safely inside `data_dir`, rejecting traversal and symlinks."""
    if not isinstance(relpath, str) or not _is_safe_episode_data_relpath(relpath):
        raise CorruptedParquetError(f"Unsafe or invalid data_relpath: {relpath!r}")
    if data_dir.is_symlink():
        raise CorruptedParquetError(f"data_dir must not be a symlink: {data_dir}")
    resolved_data_dir = data_dir.resolve()
    cur = data_dir
    for part in PurePosixPath(relpath).parts:
        cur = cur / part
        if cur.is_symlink():
            raise CorruptedParquetError(f"Symlink forbidden in data_relpath {relpath!r}: {cur}")
    try:
        resolved = cur.resolve()
    except OSError as exc:
        raise CorruptedParquetError(f"Failed to resolve data_relpath {relpath!r}: {exc}") from exc
    if not resolved.is_relative_to(resolved_data_dir):
        raise CorruptedParquetError(
            f"data_relpath {relpath!r} escapes data_dir {resolved_data_dir}"
        )
    return resolved


def _read_current_pointer(data_dir: Path) -> dict[str, Any] | None:
    cur_path = data_dir / CURRENT_FILENAME
    if not cur_path.exists() and not cur_path.is_symlink():
        return None
    if cur_path.is_symlink() or not cur_path.is_file():
        raise CorruptedParquetError(f"CURRENT pointer is not a regular file: {cur_path}")
    try:
        data = json.loads(cur_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CorruptedParquetError(f"Failed to parse {cur_path}: {exc}") from exc
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("version"), int)
        or isinstance(data.get("version"), bool)
        or data["version"] < 1
        or not isinstance(data.get("manifest"), str)
    ):
        raise CorruptedParquetError(f"Invalid CURRENT pointer payload in {cur_path}: {data!r}")
    if not _is_safe_manifest_relpath(data["manifest"]):
        raise CorruptedParquetError(f"Unsafe manifest path in CURRENT: {data['manifest']!r}")
    parsed_ver = _parse_manifest_version(PurePosixPath(data["manifest"]).name)
    if parsed_ver != data["version"]:
        raise CorruptedParquetError(
            f"CURRENT version ({data['version']}) does not match manifest filename ({data['manifest']!r})"
        )
    return data


def _read_manifest_table_and_meta(manifest_path: Path) -> tuple[pa.Table, int | None]:
    """Read and validate a manifest Parquet file, returning (normalized_table, parent_version)."""
    if manifest_path.parent.is_symlink() or manifest_path.is_symlink() or not manifest_path.is_file():
        raise CorruptedParquetError(f"Manifest does not exist or is not a regular file: {manifest_path}")
    try:
        raw_table = pq.read_table(manifest_path)
    except Exception as exc:
        raise CorruptedParquetError(f"Failed to read manifest {manifest_path}: {exc}") from exc

    meta = raw_table.schema.metadata or {}
    try:
        table = normalize_manifest_table(raw_table)
    except ValueError as exc:
        raise CorruptedParquetError(f"Manifest schema mismatch in {manifest_path}: {exc}") from exc

    # Validate every data_relpath entry to block path traversal
    for rel in table.column("data_relpath").to_pylist():
        if not isinstance(rel, str) or not _is_safe_episode_data_relpath(rel):
            raise CorruptedParquetError(
                f"Unsafe or invalid data_relpath in manifest {manifest_path}: {rel!r}"
            )

    parent_ver: int | None = None
    raw_parent = meta.get(_META_PARENT_KEY)
    if raw_parent is not None:
        try:
            parent_ver = int(raw_parent.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            parent_ver = None

    return table, parent_ver


def _read_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    table, _parent_ver = _read_manifest_table_and_meta(manifest_path)
    return table.to_pylist()


def _next_manifest_version(data_dir: Path, current_version: int) -> int:
    max_ver = current_version
    manifests_dir = data_dir / "manifests"
    if manifests_dir.is_dir():
        for entry in manifests_dir.iterdir():
            ver = _parse_manifest_version(entry.name)
            if ver is not None and ver > max_ver:
                max_ver = ver
    return max_ver + 1


def _next_shard_index(data_dir: Path) -> int:
    max_idx = -1
    shards_dir = data_dir / "shards"
    if shards_dir.is_dir():
        for entry in shards_dir.iterdir():
            m = _SHARD_NAME_RE.match(entry.name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    return max_idx + 1


def _verify_episode_parquet(
    path: Path,
    *,
    expected_rows: int,
    expected_row_groups: int | None = None,
    expected_keys_and_hashes: list[tuple[str, str]] | None = None,
) -> int:
    """Read-back verify schema, row count, row groups, and key/content_sha256 integrity."""
    try:
        pf = pq.ParquetFile(path)
        if pf.metadata.num_rows != expected_rows:
            raise CorruptedParquetError(
                f"Parquet row count mismatch in {path}: expected {expected_rows}, got {pf.metadata.num_rows}"
            )
        if expected_row_groups is not None and pf.num_row_groups != expected_row_groups:
            raise CorruptedParquetError(
                f"Parquet row-group mismatch in {path}: expected {expected_row_groups}, got {pf.num_row_groups}"
            )
        if not pf.schema_arrow.remove_metadata().equals(EPISODE_ARROW_SCHEMA):
            raise CorruptedParquetError(f"Parquet schema mismatch in {path}")
        if expected_keys_and_hashes is not None:
            tbl = pf.read(columns=["episode_key", "episode_content_sha256"])
            actual = list(
                zip(
                    tbl.column("episode_key").to_pylist(),
                    tbl.column("episode_content_sha256").to_pylist(),
                    strict=True,
                )
            )
            if actual != expected_keys_and_hashes:
                raise CorruptedParquetError(f"Parquet content hash read-back mismatch in {path}")
        return path.stat().st_size
    except CorruptedParquetError:
        raise
    except Exception as exc:
        raise CorruptedParquetError(
            f"Parquet read-back verification failed for {path}: {exc}"
        ) from exc


def _write_episode_table_atomic(
    table: pa.Table,
    target_path: Path,
    *,
    expected_keys_and_hashes: list[tuple[str, str]] | None = None,
) -> int:
    """Write an immutable episode Parquet file with dynamic leaf codecs, fsync, atomic rename, and read-back check."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f".{target_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    compression, compression_level = build_episode_compression_config()

    try:
        with pq.ParquetWriter(
            tmp_path,
            EPISODE_ARROW_SCHEMA,
            # PyArrow accepts per-leaf dict[str, str] / dict[str, int] at runtime; stubs type str/int.
            compression=cast(Any, compression),
            compression_level=cast(Any, compression_level),
            use_dictionary=True,
        ) as writer:
            writer.write_table(table, row_group_size=max(1, table.num_rows))
        _fsync_file(tmp_path)
        os.replace(tmp_path, target_path)
        fsync_directory(target_path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return _verify_episode_parquet(
        target_path,
        expected_rows=table.num_rows,
        expected_row_groups=1 if table.num_rows > 0 else 0,
        expected_keys_and_hashes=expected_keys_and_hashes,
    )


def _write_manifest_atomic(
    data_dir: Path,
    version: int,
    parent_version: int,
    rows: list[dict[str, Any]],
) -> tuple[str, Path]:
    """Write an immutable versioned manifest with committed parent_version lineage metadata."""
    relpath = f"manifests/v{version:06d}.parquet"
    target_path = data_dir / relpath
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f".{target_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )
    table = manifest_rows_to_arrow_table(rows)
    table = table.replace_schema_metadata(
        {
            _META_VERSION_KEY: str(version).encode("utf-8"),
            _META_PARENT_KEY: str(parent_version).encode("utf-8"),
        }
    )
    try:
        pq.write_table(table, tmp_path, compression="ZSTD", compression_level=3)
        _fsync_file(tmp_path)
        os.replace(tmp_path, target_path)
        fsync_directory(target_path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    verified_tbl, verified_parent = _read_manifest_table_and_meta(target_path)
    if verified_tbl.num_rows != len(rows) or verified_parent != parent_version:
        raise CorruptedParquetError(
            f"Manifest read-back verification mismatch in {target_path}"
        )
    return relpath, target_path


def _commit_current_pointer(data_dir: Path, version: int, manifest_relpath: str) -> None:
    atomic_write_json(
        data_dir / CURRENT_FILENAME,
        {
            "version": version,
            "manifest": manifest_relpath,
            "updated_at_utc": utc_now_iso(),
        },
    )


def _measure_array_slice_bytes(arr: pa.Array) -> int:
    """Zero-copy exact logical payload byte count for a (possibly sliced) Arrow Array.

    Unlike ``arr.nbytes``, which reports the entire shared parent buffer on zero-copy slices,
    this inspects offset buffer deltas so sliced 1-row tables measure only their own payload.
    """
    n = len(arr)
    if n == 0:
        return 0
    t = arr.type
    validity_bytes = (n + 7) // 8 if arr.null_count > 0 else 0

    if pa.types.is_binary(t) or pa.types.is_string(t):
        offsets = arr.buffers()[1]
        if offsets is None:
            return validity_bytes
        view = memoryview(offsets).cast("i")
        return validity_bytes + (n + 1) * 4 + int(view[arr.offset + n] - view[arr.offset])
    if pa.types.is_large_binary(t) or pa.types.is_large_string(t):
        offsets = arr.buffers()[1]
        if offsets is None:
            return validity_bytes
        view = memoryview(offsets).cast("q")
        return validity_bytes + (n + 1) * 8 + int(view[arr.offset + n] - view[arr.offset])
    if isinstance(arr, (pa.ListArray, pa.LargeListArray)):
        is_large = isinstance(arr, pa.LargeListArray)
        fmt = "q" if is_large else "i"
        off_w = 8 if is_large else 4
        offsets = arr.buffers()[1]
        if offsets is None:
            return validity_bytes
        view = memoryview(offsets).cast(fmt)
        start, end = int(view[arr.offset]), int(view[arr.offset + n])
        child = arr.values.slice(start, end - start)
        return validity_bytes + (n + 1) * off_w + _measure_array_slice_bytes(child)
    if isinstance(arr, pa.StructArray):
        return validity_bytes + sum(
            _measure_array_slice_bytes(arr.field(i)) for i in range(t.num_fields)
        )
    if pa.types.is_boolean(t):
        return validity_bytes + (n + 7) // 8
    bit_width = getattr(t, "bit_width", None)
    if isinstance(bit_width, int) and bit_width > 0:
        return validity_bytes + (n * bit_width + 7) // 8
    return validity_bytes + int(arr.nbytes)


def _measure_sliced_row_bytes(row_table: pa.Table) -> int:
    """Measure exact logical byte size of a (possibly sliced) single-row Arrow Table."""
    return sum(
        _measure_array_slice_bytes(chunk)
        for col in row_table.columns
        for chunk in col.chunks
    )


def _estimate_single_row_bytes(row_table: pa.Table) -> int:
    """Backward-compatible alias for exact single-row logical byte measurement."""
    return _measure_sliced_row_bytes(row_table)


def compute_store_disk_bytes(manifest_rows: Sequence[Mapping[str, Any]]) -> int:
    """Compute exact physical Parquet disk bytes by deduplicating shard sizes per data_relpath."""
    seen: dict[str, int] = {}
    for row in manifest_rows:
        rel = str(row.get("data_relpath") or "")
        if not rel or rel in seen:
            continue
        raw_size = row.get("shard_file_size_bytes")
        if raw_size is None:
            raw_size = row.get("file_size_bytes")
        if isinstance(raw_size, int) and not isinstance(raw_size, bool) and raw_size >= 0:
            seen[rel] = raw_size
    return sum(seen.values())


def _validate_episode_file_key(file_key: str) -> None:
    if not file_key or not _SAFE_KEY_RE.match(file_key) or file_key in {".", ".."}:
        raise ParquetStoreError(f"Invalid episode_file_key: {file_key!r}")


class ParquetStore:
    """Single-writer transactional interface for `<store_root>/data/`."""

    def __init__(self, store_root: Path | str) -> None:
        self.store_root = Path(store_root)
        self.data_dir = self.store_root / "data"

    @contextmanager
    def _writer_lock(self) -> Iterator[None]:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.data_dir / STORE_LOCK_FILENAME):
            yield

    def _load_committed_state_unlocked(self) -> tuple[int, list[dict[str, Any]]]:
        pointer = _read_current_pointer(self.data_dir)
        if pointer is None:
            return 0, []
        manifest_path = self.data_dir / pointer["manifest"]
        rows = _read_manifest_rows(manifest_path)
        return int(pointer["version"]), rows

    @staticmethod
    def _make_skipped_result(
        record: EpisodeRecord,
        *,
        revision: int,
        data_relpath: str,
        manifest_version: int,
        episode_payload_bytes: int,
        shard_file_size_bytes: int,
        file_size_bytes: int,
    ) -> ParquetWriteResult:
        return ParquetWriteResult(
            episode_key=record.episode_key,
            episode_file_key=record.episode_file_key,
            revision=revision,
            data_relpath=data_relpath,
            manifest_version=manifest_version,
            episode_payload_bytes=episode_payload_bytes,
            shard_file_size_bytes=shard_file_size_bytes,
            file_size_bytes=file_size_bytes,
            content_sha256=record.episode_content_sha256,
            file_sha256=None,
            sha256=record.episode_content_sha256,
            skipped=True,
        )

    def _skipped_from_manifest_row(
        self,
        record: EpisodeRecord,
        row: dict[str, Any],
        manifest_version: int,
    ) -> ParquetWriteResult:
        fsize = int(row["file_size_bytes"])
        shard_sz = row.get("shard_file_size_bytes")
        payload_sz = row.get("episode_payload_bytes")
        return self._make_skipped_result(
            record,
            revision=int(row["revision"]),
            data_relpath=str(row["data_relpath"]),
            manifest_version=manifest_version,
            episode_payload_bytes=int(payload_sz) if payload_sz is not None else fsize,
            shard_file_size_bytes=int(shard_sz) if shard_sz is not None else fsize,
            file_size_bytes=fsize,
        )

    def _committed_matches_record(self, row: dict[str, Any] | None, record: EpisodeRecord) -> bool:
        if row is None:
            return False
        if str(row["episode_content_sha256"]) != record.episode_content_sha256:
            return False
        rel = row.get("data_relpath")
        return isinstance(rel, str) and (self.data_dir / rel).is_file()

    def _resolve_deferred_skips(
        self,
        deferred_skips: Sequence[EpisodeRecord],
        *,
        written_by_key: Mapping[str, ParquetWriteResult],
        committed_by_key: Mapping[str, dict[str, Any]],
        cur_ver: int,
    ) -> list[ParquetWriteResult]:
        resolved: list[ParquetWriteResult] = []
        for rec in deferred_skips:
            wres = written_by_key.get(rec.episode_key)
            if wres is not None:
                resolved.append(
                    self._make_skipped_result(
                        rec,
                        revision=wres.revision,
                        data_relpath=wres.data_relpath,
                        manifest_version=wres.manifest_version,
                        episode_payload_bytes=wres.episode_payload_bytes,
                        shard_file_size_bytes=wres.shard_file_size_bytes,
                        file_size_bytes=wres.file_size_bytes,
                    )
                )
            else:
                row = committed_by_key[rec.episode_key]
                resolved.append(self._skipped_from_manifest_row(rec, row, cur_ver))
        return resolved

    def _plan_batch_unlocked(
        self,
        records: Sequence[EpisodeRecord],
        *,
        cur_ver: int,
        by_key: dict[str, dict[str, Any]],
        overwrite: bool,
        on_conflict: Literal["raise", "skip"],
    ) -> tuple[
        list[tuple[EpisodeRecord, int]],
        list[ParquetWriteResult],
        list[EpisodeRecord],
        list[tuple[str, str]],
    ]:
        """Classify batch records into coalesced to-write, skips, deferred in-batch skips, and conflicts."""
        queued: OrderedDict[str, tuple[EpisodeRecord, int]] = OrderedDict()
        skipped_results: list[ParquetWriteResult] = []
        deferred_skips: list[EpisodeRecord] = []
        conflicts: list[tuple[str, str]] = []

        for record in records:
            key = record.episode_key
            q_entry = queued.get(key)
            committed = by_key.get(key)

            if q_entry is None and committed is None:
                queued[key] = (record, max(1, record.revision))
                continue

            if q_entry is not None:
                ex_sha = q_entry[0].episode_content_sha256
                ex_rev = q_entry[1]
            else:
                assert committed is not None
                ex_sha = str(committed["episode_content_sha256"])
                ex_rev = int(committed["revision"])

            if ex_sha == record.episode_content_sha256:
                if q_entry is not None:
                    deferred_skips.append(record)
                elif self._committed_matches_record(committed, record):
                    assert committed is not None
                    skipped_results.append(self._skipped_from_manifest_row(record, committed, cur_ver))
                else:
                    queued[key] = (record, ex_rev + 1)
                continue

            if not overwrite:
                msg = (
                    f"Episode {key} already exists with different content_sha256 "
                    f"(existing={ex_sha[:12]}, new={record.episode_content_sha256[:12]}); "
                    f"pass overwrite=True to replace"
                )
                if on_conflict == "raise":
                    raise EpisodeConflictError(msg)
                conflicts.append((key, msg))
                continue

            if q_entry is not None:
                deferred_skips.append(q_entry[0])
            if self._committed_matches_record(committed, record):
                assert committed is not None
                queued.pop(key, None)
                skipped_results.append(self._skipped_from_manifest_row(record, committed, cur_ver))
            else:
                target_rev = int(committed["revision"]) + 1 if committed is not None else max(1, record.revision)
                queued[key] = (record, target_rev)

        return list(queued.values()), skipped_results, deferred_skips, conflicts

    def write_episodes(
        self,
        records: Sequence[EpisodeRecord],
        *,
        overwrite: bool = False,
        on_conflict: Literal["raise", "skip"] = "raise",
        _fail_after: str | None = None,
    ) -> BatchParquetWriteResult:
        """Atomically stage one or more episodes and commit with 1 manifest write + 1 CURRENT swap."""
        if on_conflict not in {"raise", "skip"}:
            raise ValueError(f"Unsupported on_conflict policy: {on_conflict!r}")
        for rec in records:
            _validate_episode_file_key(rec.episode_file_key)

        with self._writer_lock():
            cur_ver, existing_rows = self._load_committed_state_unlocked()
            if not records:
                return BatchParquetWriteResult(
                    manifest_version=cur_ver,
                    written=(),
                    skipped=(),
                    conflicts=(),
                )

            by_key = {row["episode_key"]: row for row in existing_rows}
            to_write, skipped_results, deferred_skips, conflicts = self._plan_batch_unlocked(
                records,
                cur_ver=cur_ver,
                by_key=by_key,
                overwrite=overwrite,
                on_conflict=on_conflict,
            )
            if not to_write:
                skipped_results.extend(
                    self._resolve_deferred_skips(
                        deferred_skips,
                        written_by_key={},
                        committed_by_key=by_key,
                        cur_ver=cur_ver,
                    )
                )
                return BatchParquetWriteResult(
                    manifest_version=cur_ver,
                    written=(),
                    skipped=tuple(skipped_results),
                    conflicts=tuple(conflicts),
                )

            staging_dir = self.data_dir / "_staging"
            staging_dir.mkdir(parents=True, exist_ok=True)
            used_staging_names: set[str] = set()
            pending_written: list[tuple[EpisodeRecord, int, str, int, int, str]] = []

            for record, base_rev in to_write:
                next_rev = base_rev
                while True:
                    fname = f"{record.episode_file_key}_r{next_rev}.parquet"
                    if fname not in used_staging_names and not (staging_dir / fname).exists():
                        used_staging_names.add(fname)
                        break
                    next_rev += 1

                staged_record = (
                    record
                    if record.revision == next_rev
                    else record.model_copy(update={"revision": next_rev})
                )
                data_relpath = f"_staging/{staged_record.episode_file_key}_r{next_rev}.parquet"
                data_path = self.data_dir / data_relpath

                table = episode_records_to_arrow_table([staged_record])
                payload_bytes = _measure_sliced_row_bytes(table)
                file_size = _write_episode_table_atomic(
                    table,
                    data_path,
                    expected_keys_and_hashes=[
                        (staged_record.episode_key, staged_record.episode_content_sha256)
                    ],
                )
                file_sha = _sha256_file(data_path)

                by_key[staged_record.episode_key] = manifest_row_from_episode(
                    staged_record,
                    data_relpath=data_relpath,
                    row_group_index=0,
                    row_in_group=0,
                    file_size_bytes=file_size,
                    shard_file_size_bytes=file_size,
                    episode_payload_bytes=payload_bytes,
                )
                pending_written.append(
                    (staged_record, next_rev, data_relpath, payload_bytes, file_size, file_sha)
                )

            if _fail_after == "data":
                raise RuntimeError("Injected crash after writing immutable data file")

            updated_rows = sorted(by_key.values(), key=lambda r: r["episode_key"])
            next_ver = _next_manifest_version(self.data_dir, cur_ver)
            manifest_relpath, _ = _write_manifest_atomic(
                self.data_dir, next_ver, cur_ver, updated_rows
            )

            if _fail_after == "manifest":
                raise RuntimeError("Injected crash after writing manifest before CURRENT swap")

            _commit_current_pointer(self.data_dir, next_ver, manifest_relpath)

            written_results = tuple(
                ParquetWriteResult(
                    episode_key=rec.episode_key,
                    episode_file_key=rec.episode_file_key,
                    revision=rev,
                    data_relpath=rel,
                    manifest_version=next_ver,
                    episode_payload_bytes=payload_bytes,
                    shard_file_size_bytes=file_size,
                    file_size_bytes=file_size,
                    content_sha256=rec.episode_content_sha256,
                    file_sha256=file_sha,
                    sha256=rec.episode_content_sha256,
                    skipped=False,
                )
                for rec, rev, rel, payload_bytes, file_size, file_sha in pending_written
            )
            written_by_key = {r.episode_key: r for r in written_results}
            skipped_results.extend(
                self._resolve_deferred_skips(
                    deferred_skips,
                    written_by_key=written_by_key,
                    committed_by_key=by_key,
                    cur_ver=cur_ver,
                )
            )
            return BatchParquetWriteResult(
                manifest_version=next_ver,
                written=written_results,
                skipped=tuple(skipped_results),
                conflicts=tuple(conflicts),
            )

    def write_episode(
        self,
        record: EpisodeRecord,
        *,
        overwrite: bool = False,
        _fail_after: str | None = None,
    ) -> ParquetWriteResult:
        """Atomically stage one episode into `_staging/<key>_r<rev>.parquet` and commit new manifest + CURRENT."""
        batch = self.write_episodes(
            [record],
            overwrite=overwrite,
            on_conflict="raise",
            _fail_after=_fail_after,
        )
        return batch.written[0] if batch.written else batch.skipped[0]


def _write_compacted_shard(
    *,
    data_dir: Path,
    shard_relpath: str,
    chunk: list[dict[str, Any]],
    row_group_rows: int,
    max_rg_bytes: int,
    max_row_group_mb: int,
    compression: dict[str, str],
    compression_level: dict[str, int],
    read_single_row_table: Any,
    warnings: list[str],
) -> tuple[int, list[tuple[dict[str, Any], int, int, int]]]:
    """Stream one shard of compacted episodes into an immutable Parquet file."""
    shard_path = data_dir / shard_relpath
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = shard_path.with_name(
        f".{shard_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    )

    shard_entries_with_loc: list[tuple[dict[str, Any], int, int, int]] = []
    expected_keys_and_hashes: list[tuple[str, str]] = []
    rg_buffer_tables: list[pa.Table] = []
    rg_buffer_entries: list[tuple[dict[str, Any], int]] = []
    rg_buffer_bytes = 0
    rg_index = 0

    def flush_rg(writer: pq.ParquetWriter) -> None:
        nonlocal rg_buffer_tables, rg_buffer_entries, rg_buffer_bytes, rg_index
        if not rg_buffer_tables:
            return
        rg_tbl = (
            rg_buffer_tables[0]
            if len(rg_buffer_tables) == 1
            else pa.concat_tables(rg_buffer_tables)
        )
        writer.write_table(rg_tbl, row_group_size=rg_tbl.num_rows)
        for row_in_rg, (ent, rbytes) in enumerate(rg_buffer_entries):
            shard_entries_with_loc.append((ent, rg_index, row_in_rg, rbytes))
            expected_keys_and_hashes.append(
                (str(ent["episode_key"]), str(ent["episode_content_sha256"]))
            )
        rg_index += 1
        rg_buffer_tables = []
        rg_buffer_entries = []
        rg_buffer_bytes = 0

    try:
        with pq.ParquetWriter(
            tmp_path,
            EPISODE_ARROW_SCHEMA,
            compression=cast(Any, compression),
            compression_level=cast(Any, compression_level),
            use_dictionary=True,
        ) as writer:
            for entry in chunk:
                row_tbl = read_single_row_table(entry)
                row_bytes = _measure_sliced_row_bytes(row_tbl)
                if row_bytes > max_rg_bytes:
                    warnings.append(
                        f"Episode {entry['episode_key']} exceeds max_row_group_mb "
                        f"({row_bytes / (1024 * 1024):.1f} MB > {max_row_group_mb} MB); "
                        f"writing as standalone 1-row group"
                    )
                    if rg_buffer_tables:
                        flush_rg(writer)
                    rg_buffer_tables.append(row_tbl)
                    rg_buffer_entries.append((entry, row_bytes))
                    rg_buffer_bytes = row_bytes
                    flush_rg(writer)
                    continue

                if rg_buffer_tables and (
                    len(rg_buffer_tables) >= row_group_rows
                    or rg_buffer_bytes + row_bytes > max_rg_bytes
                ):
                    flush_rg(writer)

                rg_buffer_tables.append(row_tbl)
                rg_buffer_entries.append((entry, row_bytes))
                rg_buffer_bytes += row_bytes

            flush_rg(writer)

        _fsync_file(tmp_path)
        os.replace(tmp_path, shard_path)
        fsync_directory(shard_path.parent)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    shard_size_bytes = _verify_episode_parquet(
        shard_path,
        expected_rows=len(chunk),
        expected_row_groups=rg_index,
        expected_keys_and_hashes=expected_keys_and_hashes,
    )
    return shard_size_bytes, shard_entries_with_loc


def compact_store(
    store_root: Path | str,
    *,
    shard_size: int = 100,
    row_group_rows: int = 10,
    max_row_group_mb: int = 64,
    recompact_all: bool = False,
    _fail_after: str | None = None,
) -> CompactReport:
    """Compact committed `_staging/` rows (or all rows if `recompact_all=True`) into immutable shards.

    Streams episodes with O(1) open file descriptors and NEVER deletes old `_staging/` or old
    `shards/` files so concurrent readers pinned to earlier manifest versions remain safe (P0-3).
    """
    if shard_size < 1 or row_group_rows < 1 or max_row_group_mb < 1:
        raise ValueError("shard_size, row_group_rows, and max_row_group_mb must all be >= 1")

    root = Path(store_root)
    store = ParquetStore(root)
    max_rg_bytes = max_row_group_mb * 1024 * 1024

    with store._writer_lock():
        cur_ver, existing_rows = store._load_committed_state_unlocked()
        if not existing_rows:
            return CompactReport(
                store_root=root,
                previous_manifest_version=cur_ver,
                new_manifest_version=cur_ver,
                episodes_compacted=0,
                shards_written=[],
            )

        if recompact_all:
            to_compact = list(existing_rows)
            keep_unchanged: list[dict[str, Any]] = []
        else:
            to_compact = [r for r in existing_rows if str(r["data_relpath"]).startswith("_staging/")]
            keep_unchanged = [
                r for r in existing_rows if not str(r["data_relpath"]).startswith("_staging/")
            ]

        if not to_compact:
            return CompactReport(
                store_root=root,
                previous_manifest_version=cur_ver,
                new_manifest_version=cur_ver,
                episodes_compacted=0,
                shards_written=[],
            )

        to_compact.sort(
            key=lambda r: (
                str(r["data_relpath"]),
                int(r["row_group_index"]),
                int(r["row_in_group"]),
                str(r["episode_key"]),
            )
        )

        shards_written: list[str] = []
        warnings: list[str] = []
        compacted_manifest_rows: list[dict[str, Any]] = []
        compacted_episode_paths: dict[str, tuple[str, int]] = {}
        next_shard_idx = _next_shard_index(store.data_dir)
        compression, compression_level = build_episode_compression_config()

        cached_rg_key: tuple[str, int] | None = None
        cached_rg_table: pa.Table | None = None

        def read_single_row_table(entry: dict[str, Any]) -> pa.Table:
            nonlocal cached_rg_key, cached_rg_table
            rel = str(entry["data_relpath"])
            rg_idx = int(entry["row_group_index"])
            row_idx = int(entry["row_in_group"])
            if cached_rg_key != (rel, rg_idx) or cached_rg_table is None:
                src_path = resolve_safe_data_relpath(store.data_dir, rel)
                if not src_path.is_file():
                    raise CorruptedParquetError(f"Source parquet missing during compaction: {src_path}")
                with pq.ParquetFile(src_path) as pf:
                    if rg_idx < 0 or rg_idx >= pf.num_row_groups:
                        raise CorruptedParquetError(
                            f"Invalid row_group_index={rg_idx} for {src_path}"
                        )
                    cached_rg_table = pf.read_row_group(rg_idx)
                    cached_rg_key = (rel, rg_idx)
            assert cached_rg_table is not None
            rg_tbl = cached_rg_table
            if row_idx < 0 or row_idx >= rg_tbl.num_rows:
                raise CorruptedParquetError(
                    f"Invalid row_in_group={row_idx} for {rel} rg {rg_idx}"
                )
            return rg_tbl.slice(row_idx, 1)

        for chunk_start in range(0, len(to_compact), shard_size):
            chunk = to_compact[chunk_start : chunk_start + shard_size]
            shard_name = f"shard_{next_shard_idx:04d}_{uuid.uuid4().hex[:8]}.parquet"
            next_shard_idx += 1
            shard_relpath = f"shards/{shard_name}"

            shard_size_bytes, shard_entries_with_loc = _write_compacted_shard(
                data_dir=store.data_dir,
                shard_relpath=shard_relpath,
                chunk=chunk,
                row_group_rows=row_group_rows,
                max_rg_bytes=max_rg_bytes,
                max_row_group_mb=max_row_group_mb,
                compression=compression,
                compression_level=compression_level,
                read_single_row_table=read_single_row_table,
                warnings=warnings,
            )
            shards_written.append(shard_relpath)

            for entry, rg_i, row_i, row_bytes in shard_entries_with_loc:
                updated = dict(entry)
                updated["data_relpath"] = shard_relpath
                updated["row_group_index"] = rg_i
                updated["row_in_group"] = row_i
                updated["shard_file_size_bytes"] = shard_size_bytes
                updated["episode_payload_bytes"] = row_bytes
                updated["file_size_bytes"] = row_bytes
                compacted_manifest_rows.append(updated)
                compacted_episode_paths[str(entry["episode_key"])] = (
                    f"data/{shard_relpath}",
                    row_bytes,
                )

        if _fail_after == "data":
            raise RuntimeError("Injected crash after writing compacted shard(s)")

        new_manifest_rows = keep_unchanged + compacted_manifest_rows
        new_manifest_rows.sort(key=lambda r: r["episode_key"])
        next_ver = _next_manifest_version(store.data_dir, cur_ver)
        manifest_relpath, _ = _write_manifest_atomic(
            store.data_dir, next_ver, cur_ver, new_manifest_rows
        )

        if _fail_after == "manifest":
            raise RuntimeError("Injected crash after writing compacted manifest before CURRENT swap")

        _commit_current_pointer(store.data_dir, next_ver, manifest_relpath)

        return CompactReport(
            store_root=root,
            previous_manifest_version=cur_ver,
            new_manifest_version=next_ver,
            episodes_compacted=len(to_compact),
            shards_written=shards_written,
            compacted_episode_paths=compacted_episode_paths,
            warnings=warnings,
        )


def _scan_manifest_files(data_dir: Path) -> dict[int, tuple[str, Path]]:
    all_manifest_files: dict[int, tuple[str, Path]] = {}
    manifests_dir = data_dir / "manifests"
    if not manifests_dir.is_dir():
        return all_manifest_files
    for path in sorted(manifests_dir.iterdir()):
        if not path.is_file():
            continue
        ver = _parse_manifest_version(path.name)
        if ver is not None:
            all_manifest_files[ver] = (f"manifests/{path.name}", path)
    return all_manifest_files


def _collect_referenced_paths(
    data_dir: Path,
    *,
    current_ver: int | None,
    current_manifest_rel: str | None,
    all_manifest_files: dict[int, tuple[str, Path]],
    keep_manifests: int,
    older_than_s: float,
    now: float,
) -> tuple[set[str], set[str], list[tuple[str, Path]], list[str]]:
    """Walk committed manifest lineage and partition kept vs expired/orphan manifests."""
    committed_chain: list[tuple[int, str, Path, list[dict[str, Any]]]] = []
    committed_versions: set[int] = set()
    if current_ver is not None and current_manifest_rel is not None:
        cur_path = data_dir / current_manifest_rel
        cur_tbl, parent_ver = _read_manifest_table_and_meta(cur_path)
        committed_chain.append((current_ver, current_manifest_rel, cur_path, cur_tbl.to_pylist()))
        committed_versions.add(current_ver)

        walk_ver = parent_ver
        while walk_ver is not None and walk_ver > 0 and walk_ver not in committed_versions:
            entry = all_manifest_files.get(walk_ver)
            if entry is None:
                break
            rel, mpath = entry
            tbl, next_parent = _read_manifest_table_and_meta(mpath)
            committed_chain.append((walk_ver, rel, mpath, tbl.to_pylist()))
            committed_versions.add(walk_ver)
            walk_ver = next_parent

    kept_manifest_rels: set[str] = set()
    referenced_data_rels: set[str] = set()
    expired_manifests: list[tuple[str, Path]] = []
    skipped_recent: list[str] = []

    for idx, (_ver, rel, path, rows) in enumerate(committed_chain):
        if idx < keep_manifests or (now - path.stat().st_mtime) < older_than_s:
            kept_manifest_rels.add(rel)
            if idx >= keep_manifests:
                skipped_recent.append(rel)
            for row in rows:
                referenced_data_rels.add(str(row["data_relpath"]))
        else:
            expired_manifests.append((rel, path))

    # True uncommitted crash orphans are never parsed
    for ver, (rel, path) in sorted(all_manifest_files.items()):
        if ver in committed_versions:
            continue
        if (now - path.stat().st_mtime) < older_than_s:
            skipped_recent.append(rel)
        else:
            expired_manifests.append((rel, path))

    return kept_manifest_rels, referenced_data_rels, expired_manifests, skipped_recent


def _classify_gc_candidates(
    data_dir: Path,
    referenced_data_rels: set[str],
    *,
    older_than_s: float,
    now: float,
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Classify unreferenced staging/shard parquet files and residual .tmp files into deletable vs recent."""
    deletable: list[tuple[str, Path]] = []
    skipped_recent: list[str] = []

    def classify_one(rel: str, path: Path) -> None:
        try:
            st = path.stat()
        except OSError:
            return
        if (now - st.st_mtime) < older_than_s:
            skipped_recent.append(rel)
        else:
            deletable.append((rel, path))

    for subdir_name in ("_staging", "shards", "manifests"):
        subdir = data_dir / subdir_name
        if not subdir.is_dir():
            continue
        for path in sorted(subdir.iterdir()):
            if not path.is_file():
                continue
            rel = f"{subdir_name}/{path.name}"
            if ".tmp." in path.name or path.name.endswith(".tmp"):
                classify_one(rel, path)
            elif subdir_name in {"_staging", "shards"} and path.suffix == ".parquet":
                if rel not in referenced_data_rels:
                    classify_one(rel, path)

    for path in sorted(data_dir.iterdir()):
        if path.is_file() and (".tmp." in path.name or path.name.endswith(".tmp")):
            classify_one(path.name, path)

    return deletable, skipped_recent


def _delete_expired_files(
    expired_manifests: list[tuple[str, Path]],
    deletable_files: list[tuple[str, Path]],
    *,
    dry_run: bool,
) -> tuple[list[str], int]:
    """Delete expired/orphan manifests first, then unreferenced data/tmp files."""
    deleted_files: list[str] = []
    reclaimed_bytes = 0
    for rel, path in [*expired_manifests, *deletable_files]:
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if not dry_run:
            path.unlink(missing_ok=True)
        deleted_files.append(rel)
        reclaimed_bytes += size
    return deleted_files, reclaimed_bytes


def gc_store(
    store_root: Path | str,
    *,
    older_than_s: float = 3600.0,
    keep_manifests: int = 3,
    dry_run: bool = False,
) -> GcReport:
    """Explicit delayed garbage collection for unreferenced `_staging/`, old `shards/`, expired/orphan manifests, and `.tmp` files."""
    if keep_manifests < 1:
        raise ValueError("keep_manifests must be >= 1")
    if isinstance(older_than_s, bool) or not math.isfinite(float(older_than_s)) or older_than_s < 0:
        raise ValueError(f"older_than_s must be a finite non-negative number, got {older_than_s!r}")

    root = Path(store_root)
    store = ParquetStore(root)
    if not store.data_dir.is_dir():
        return GcReport(
            store_root=root,
            current_manifest_version=None,
            kept_manifests=[],
            deleted_files=[],
            skipped_recent_files=[],
            reclaimed_bytes=0,
            dry_run=dry_run,
        )

    with store._writer_lock():
        pointer = _read_current_pointer(store.data_dir)
        current_ver = int(pointer["version"]) if pointer is not None else None
        current_manifest_rel = str(pointer["manifest"]) if pointer is not None else None
        now = time.time()

        all_manifest_files = _scan_manifest_files(store.data_dir)
        kept_manifest_rels, referenced_data_rels, expired_manifests, skipped_manifests = (
            _collect_referenced_paths(
                store.data_dir,
                current_ver=current_ver,
                current_manifest_rel=current_manifest_rel,
                all_manifest_files=all_manifest_files,
                keep_manifests=keep_manifests,
                older_than_s=older_than_s,
                now=now,
            )
        )
        deletable_files, skipped_data = _classify_gc_candidates(
            store.data_dir,
            referenced_data_rels,
            older_than_s=older_than_s,
            now=now,
        )
        deleted_files, reclaimed_bytes = _delete_expired_files(
            expired_manifests,
            deletable_files,
            dry_run=dry_run,
        )

        return GcReport(
            store_root=root,
            current_manifest_version=current_ver,
            kept_manifests=sorted(kept_manifest_rels),
            deleted_files=sorted(deleted_files),
            skipped_recent_files=sorted(set(skipped_manifests) | set(skipped_data)),
            reclaimed_bytes=reclaimed_bytes,
            dry_run=dry_run,
        )


def _strict_filter_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    return actual == expected


def _validate_duckdb_limits(limits: DuckDbQueryLimits) -> DuckDbQueryLimits:
    if not _DUCKDB_MEM_LIMIT_RE.match(limits.memory_limit.strip()):
        raise ValueError(f"Invalid DuckDB memory_limit: {limits.memory_limit!r}")
    if limits.threads < 1:
        raise ValueError(f"DuckDB threads must be >= 1, got {limits.threads}")
    if limits.max_rows < 1:
        raise ValueError(f"DuckDB max_rows must be >= 1, got {limits.max_rows}")
    return limits


_RgBlobMap = dict[tuple[str, int], dict[str, tuple[bytes, str]]]


class TrajectoryReader:
    """Lock-free snapshot-isolated reader pinned to `data/CURRENT` with bounded LRU blob & handle caches."""

    def __init__(
        self,
        store_root: Path | str,
        *,
        cache_policy: BlobCachePolicy | None = None,
    ) -> None:
        self.store_root = Path(store_root)
        self.data_dir = self.store_root / "data"
        self.cache_policy = cache_policy or BlobCachePolicy()
        self._lock = threading.RLock()
        self._pf_pool: OrderedDict[Path, pq.ParquetFile] = OrderedDict()
        self._rg_blob_cache: OrderedDict[tuple[int, str, int], tuple[int, _RgBlobMap]] = OrderedDict()
        self._rg_blob_cache_bytes = 0

        pointer = _read_current_pointer(self.data_dir)
        if pointer is None:
            self.manifest_version: int = 0
            self.manifest_relpath: str | None = None
            self._manifest_table = MANIFEST_ARROW_SCHEMA.empty_table()
            self._manifest_rows: list[dict[str, Any]] = []
        else:
            self.manifest_version = int(pointer["version"])
            self.manifest_relpath = str(pointer["manifest"])
            manifest_path = self.data_dir / self.manifest_relpath
            self._manifest_table, _parent = _read_manifest_table_and_meta(manifest_path)
            self._manifest_rows = self._manifest_table.to_pylist()

        self._index_by_key: dict[str, dict[str, Any]] = {
            row["episode_key"]: row for row in self._manifest_rows
        }

    def close(self) -> None:
        """Close all pooled ParquetFile handles and clear in-memory caches."""
        with self._lock:
            for pf in self._pf_pool.values():
                with suppress(Exception):  # pragma: no cover - defensive cleanup
                    pf.close()
            self._pf_pool.clear()
            self._rg_blob_cache.clear()
            self._rg_blob_cache_bytes = 0

    def __enter__(self) -> TrajectoryReader:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _resolve_data_relpath(self, relpath: str) -> Path:
        return resolve_safe_data_relpath(self.data_dir, relpath)

    def _get_parquet_file_unlocked(self, data_path: Path) -> tuple[pq.ParquetFile, bool]:
        """Return (ParquetFile, is_pooled). Caller must hold self._lock."""
        if not data_path.is_file():
            raise CorruptedParquetError(f"Referenced Parquet file missing: {data_path}")
        if self.cache_policy.max_open_files <= 0:
            return pq.ParquetFile(data_path), False

        pf = self._pf_pool.get(data_path)
        if pf is not None:
            self._pf_pool.move_to_end(data_path)
            return pf, True

        pf = pq.ParquetFile(data_path)
        while len(self._pf_pool) >= self.cache_policy.max_open_files:
            _old_path, old_pf = self._pf_pool.popitem(last=False)
            with suppress(Exception):  # pragma: no cover - defensive cleanup
                old_pf.close()
        self._pf_pool[data_path] = pf
        return pf, True

    def list_episodes(self, **filters: Any) -> list[dict[str, Any]]:
        """Filter pinned manifest index entries by exact equality on any scalar column."""
        if not filters:
            return [dict(row) for row in self._manifest_rows]
        valid_cols = set(MANIFEST_ARROW_SCHEMA.names)
        unknown = set(filters.keys()) - valid_cols
        if unknown:
            raise ValueError(f"Unknown filter columns: {sorted(unknown)}")
        return [
            dict(row)
            for row in self._manifest_rows
            if all(_strict_filter_equal(row.get(k), v) for k, v in filters.items())
        ]

    def query_sql(
        self,
        sql: str,
        *,
        include_media: bool = False,
        limits: DuckDbQueryLimits | None = None,
    ) -> list[dict[str, Any]]:
        """Execute sandboxed read-only DuckDB SQL against `episodes` (no media by default) & `episodes_with_media`."""
        eff_limits = _validate_duckdb_limits(limits or DuckDbQueryLimits())
        conn = duckdb.connect(":memory:")
        try:
            if not self._manifest_rows:
                empty_full = EPISODE_ARROW_SCHEMA.empty_table()
                no_media_schema = pa.schema(
                    [EPISODE_ARROW_SCHEMA.field(name) for name in EPISODE_NO_MEDIA_COLUMNS]
                )
                conn.register("episodes_with_media", empty_full)
                conn.register(
                    "episodes",
                    empty_full if include_media else no_media_schema.empty_table(),
                )
            else:
                unique_paths: list[Path] = []
                for rel in sorted({str(row["data_relpath"]) for row in self._manifest_rows}):
                    full_path = self._resolve_data_relpath(rel)
                    if not full_path.is_file():
                        raise CorruptedParquetError(f"Referenced Parquet file missing: {full_path}")
                    unique_paths.append(full_path)

                try:
                    arrow_ds = ds.dataset(unique_paths, format="parquet", schema=EPISODE_ARROW_SCHEMA)
                except Exception as exc:
                    raise CorruptedParquetError(
                        f"Failed to open Parquet dataset for query: {exc}"
                    ) from exc

                active_keys_table = pa.Table.from_pydict(
                    {
                        "episode_key": [row["episode_key"] for row in self._manifest_rows],
                        "revision": [int(row["revision"]) for row in self._manifest_rows],
                    },
                    schema=pa.schema(
                        [
                            pa.field("episode_key", pa.string(), nullable=False),
                            pa.field("revision", pa.int32(), nullable=False),
                        ]
                    ),
                )
                conn.register("_raw_episodes_ds", arrow_ds)
                conn.register("_active_manifest_keys", active_keys_table)
                conn.execute(
                    "CREATE VIEW episodes_with_media AS "
                    "SELECT e.* FROM _raw_episodes_ds AS e "
                    "SEMI JOIN _active_manifest_keys AS m "
                    "ON e.episode_key = m.episode_key AND e.revision = m.revision"
                )
                if include_media:
                    conn.execute("CREATE VIEW episodes AS SELECT * FROM episodes_with_media")
                else:
                    cols_sql = ", ".join(f'"{c}"' for c in EPISODE_NO_MEDIA_COLUMNS)
                    conn.execute(f"CREATE VIEW episodes AS SELECT {cols_sql} FROM episodes_with_media")

            # Enforce sandbox limits BEFORE locking external access
            conn.execute(f"SET memory_limit = '{eff_limits.memory_limit.strip()}'")
            conn.execute(f"SET threads = {int(eff_limits.threads)}")
            conn.execute("SET allow_community_extensions = false")
            conn.execute("SET enable_external_access = false")

            cursor = conn.execute(sql)
            if cursor.description is None:
                return []
            col_names = [desc[0] for desc in cursor.description]
            rows = cursor.fetchmany(eff_limits.max_rows)
            return [dict(zip(col_names, row, strict=True)) for row in rows]
        finally:
            conn.close()

    def _read_indexed_row(
        self,
        entry: dict[str, Any],
        columns: list[str] | None,
    ) -> dict[str, Any]:
        rel = str(entry["data_relpath"])
        rg_idx = int(entry["row_group_index"])
        row_idx = int(entry["row_in_group"])
        data_path = self._resolve_data_relpath(rel)
        with self._lock:
            pf, is_pooled = self._get_parquet_file_unlocked(data_path)
            try:
                if rg_idx < 0 or rg_idx >= pf.num_row_groups:
                    raise CorruptedParquetError(
                        f"Out-of-bounds row_group_index={rg_idx} in {data_path} "
                        f"(num_row_groups={pf.num_row_groups})"
                    )
                rg_table = pf.read_row_group(rg_idx, columns=columns)
                if row_idx < 0 or row_idx >= rg_table.num_rows:
                    raise CorruptedParquetError(
                        f"Out-of-bounds row_in_group={row_idx} in {data_path} rg {rg_idx} "
                        f"(num_rows={rg_table.num_rows})"
                    )
                row = rg_table.slice(row_idx, 1).to_pylist()[0]
            except CorruptedParquetError:
                raise
            except Exception as exc:
                raise CorruptedParquetError(
                    f"Failed to read episode row from {data_path}: {exc}"
                ) from exc
            finally:
                if not is_pooled:
                    pf.close()

        expected_key = str(entry["episode_key"])
        expected_rev = int(entry["revision"])
        if row.get("episode_key") != expected_key or int(row.get("revision", -1)) != expected_rev:
            raise CorruptedParquetError(
                f"Manifest offset mismatch in {data_path} rg={rg_idx} row={row_idx}: "
                f"expected ({expected_key!r}, rev={expected_rev}), "
                f"got ({row.get('episode_key')!r}, rev={row.get('revision')!r})"
            )
        return row

    def get_episode(
        self,
        episode_key: str,
        *,
        include_media: bool = True,
    ) -> EpisodeBundle:
        """O(1) single-episode lookup using pinned manifest row-group offset and optional media pruning."""
        entry = self._index_by_key.get(episode_key)
        if entry is None:
            raise KeyError(
                f"Episode not found in manifest v{self.manifest_version}: {episode_key!r}"
            )

        cols = None if include_media else list(EPISODE_NO_MEDIA_COLUMNS)
        row = self._read_indexed_row(entry, columns=cols)

        scalars = {col: row[col] for col in EPISODE_SCALAR_COLUMNS}
        trajectory = json.loads(row["trajectory_json"])
        exchanges = [
            ExchangeRecord.model_validate(item) for item in json.loads(row["exchanges_json"])
        ]
        observations = [ImageObservation.model_validate(item) for item in row["image_observations"]]
        extra = json.loads(row["extra_json"])

        media_blobs: list[MediaBlob] | None = None
        depth_obs: list[DepthObservation] | None = None
        if include_media:
            media_blobs = [MediaBlob.model_validate(item) for item in row["media_blobs"]]
            depth_obs = [DepthObservation.model_validate(item) for item in row["depth_observations"]]

        return EpisodeBundle(
            episode_key=str(row["episode_key"]),
            episode_file_key=str(row["episode_file_key"]),
            revision=int(row["revision"]),
            scalars=scalars,
            trajectory=trajectory,
            exchanges=exchanges,
            media_blobs=media_blobs,
            image_observations=observations,
            depth_observations=depth_obs,
            extra=extra,
        )

    def _load_rg_blobs_unlocked(
        self,
        entry: dict[str, Any],
    ) -> _RgBlobMap:
        """Load and LRU-cache media_blobs for the Row Group containing `entry`. Caller holds self._lock."""
        rel = str(entry["data_relpath"])
        rg_idx = int(entry["row_group_index"])
        row_idx = int(entry["row_in_group"])
        expected_key = str(entry["episode_key"])
        expected_rev = int(entry["revision"])

        cache_key = (self.manifest_version, rel, rg_idx)
        cached = self._rg_blob_cache.get(cache_key)
        if cached is not None:
            self._rg_blob_cache.move_to_end(cache_key)
            return cached[1]

        data_path = self._resolve_data_relpath(rel)
        pf, is_pooled = self._get_parquet_file_unlocked(data_path)
        try:
            if rg_idx < 0 or rg_idx >= pf.num_row_groups:
                raise CorruptedParquetError(
                    f"Out-of-bounds row_group_index={rg_idx} in {data_path} "
                    f"(num_row_groups={pf.num_row_groups})"
                )
            rg_table = pf.read_row_group(rg_idx, columns=["episode_key", "revision", "media_blobs"])
            if row_idx < 0 or row_idx >= rg_table.num_rows:
                raise CorruptedParquetError(
                    f"Out-of-bounds row_in_group={row_idx} in {data_path} rg {rg_idx} "
                    f"(num_rows={rg_table.num_rows})"
                )
            py_rows = rg_table.to_pylist()
        except CorruptedParquetError:
            raise
        except Exception as exc:
            raise CorruptedParquetError(
                f"Failed to read media_blobs from {data_path}: {exc}"
            ) from exc
        finally:
            if not is_pooled:
                pf.close()

        target_row = py_rows[row_idx]
        if target_row.get("episode_key") != expected_key or int(target_row.get("revision", -1)) != expected_rev:
            raise CorruptedParquetError(
                f"Manifest offset mismatch in {data_path} rg={rg_idx} row={row_idx}: "
                f"expected ({expected_key!r}, rev={expected_rev}), "
                f"got ({target_row.get('episode_key')!r}, rev={target_row.get('revision')!r})"
            )

        rg_map: _RgBlobMap = {}
        entry_bytes = 0
        for row in py_rows:
            ek = str(row["episode_key"])
            rev = int(row["revision"])
            blob_map: dict[str, tuple[bytes, str]] = {}
            for item in row["media_blobs"]:
                bid = str(item["blob_id"])
                raw = bytes(item["data"])
                mime = str(item["media_type"])
                blob_map[bid] = (raw, mime)
                entry_bytes += len(raw) + len(bid) + len(mime)
            rg_map[(ek, rev)] = blob_map

        if (
            self.cache_policy.max_row_groups > 0
            and entry_bytes <= self.cache_policy.max_bytes
        ):
            while (
                len(self._rg_blob_cache) >= self.cache_policy.max_row_groups
                or (self._rg_blob_cache_bytes + entry_bytes > self.cache_policy.max_bytes and self._rg_blob_cache)
            ):
                _old_key, (old_bytes, _old_map) = self._rg_blob_cache.popitem(last=False)
                self._rg_blob_cache_bytes = max(0, self._rg_blob_cache_bytes - old_bytes)
            self._rg_blob_cache[cache_key] = (entry_bytes, rg_map)
            self._rg_blob_cache_bytes += entry_bytes

        return rg_map

    def get_blob_bytes(self, episode_key: str, blob_id: str) -> tuple[bytes, str]:
        """O(1) column-pruned + Row-Group-cached lookup returning (bytes, media_type) for one MediaBlob."""
        entry = self._index_by_key.get(episode_key)
        if entry is None:
            raise KeyError(
                f"Episode not found in manifest v{self.manifest_version}: {episode_key!r}"
            )
        expected_rev = int(entry["revision"])
        with self._lock:
            rg_map = self._load_rg_blobs_unlocked(entry)
            blob_map = rg_map.get((episode_key, expected_rev))
            if blob_map is not None and blob_id in blob_map:
                return blob_map[blob_id]
        raise KeyError(f"Blob {blob_id!r} not found in episode {episode_key!r}")

    def get_video_relpath(self, episode_key: str) -> str | None:
        """Column-pruned lookup reading ONLY ['episode_key', 'revision', 'extra_json'] for video_relpath."""
        entry = self._index_by_key.get(episode_key)
        if entry is None:
            raise KeyError(
                f"Episode not found in manifest v{self.manifest_version}: {episode_key!r}"
            )
        row = self._read_indexed_row(entry, columns=["episode_key", "revision", "extra_json"])
        extra = json.loads(row["extra_json"])
        if isinstance(extra, dict):
            vrel = extra.get("video_relpath")
            if isinstance(vrel, str) and vrel:
                return vrel
            viz = extra.get("viz")
            if isinstance(viz, dict):
                vrel2 = viz.get("video_relpath")
                if isinstance(vrel2, str) and vrel2:
                    return vrel2
        return None


class _AcquireFn(Protocol):
    def __call__(
        self,
        store_root: Path | str,
        *,
        cache_policy: BlobCachePolicy | None = None,
    ) -> TrajectoryReader: ...


class _DualAcquireDescriptor:
    """Allows `ReaderPool.acquire(store_root)` on the class and `pool.acquire(store_root)` on instances."""

    @overload
    def __get__(self, obj: None, objtype: type[ReaderPool]) -> _AcquireFn: ...

    @overload
    def __get__(self, obj: ReaderPool, objtype: type[ReaderPool]) -> _AcquireFn: ...

    def __get__(
        self,
        obj: ReaderPool | None,
        objtype: type[ReaderPool] | None = None,
    ) -> _AcquireFn:
        pool = obj if obj is not None else ReaderPool.default()
        return pool.get


class ReaderPool:
    """Thread-safe bounded LRU pool of TrajectoryReader instances keyed by (store_root, manifest_version)."""

    _default_lock: ClassVar[threading.Lock] = threading.Lock()
    _default_instance: ClassVar[ReaderPool | None] = None

    def __init__(
        self,
        *,
        max_readers: int = 32,
        cache_policy: BlobCachePolicy | None = None,
    ) -> None:
        if max_readers < 1:
            raise ValueError(f"max_readers must be >= 1, got {max_readers}")
        self._max_readers = max_readers
        self._cache_policy = cache_policy or BlobCachePolicy()
        self._lock = threading.RLock()
        self._readers: OrderedDict[tuple[Path, int], TrajectoryReader] = OrderedDict()

    @classmethod
    def default(cls) -> ReaderPool:
        if cls._default_instance is None:
            with cls._default_lock:
                if cls._default_instance is None:
                    cls._default_instance = cls()
        return cls._default_instance

    @classmethod
    def clear_default(cls) -> None:
        with cls._default_lock:
            inst = cls._default_instance
        if inst is not None:
            inst.close_all()

    def get(
        self,
        store_root: Path | str,
        *,
        cache_policy: BlobCachePolicy | None = None,
    ) -> TrajectoryReader:
        resolved = Path(store_root).resolve()
        pointer = _read_current_pointer(resolved / "data")
        version = int(pointer["version"]) if pointer is not None else 0
        key = (resolved, version)

        with self._lock:
            existing = self._readers.get(key)
            if existing is not None:
                self._readers.move_to_end(key)
                return existing

            reader = TrajectoryReader(resolved, cache_policy=cache_policy or self._cache_policy)
            actual_key = (resolved, reader.manifest_version)
            already = self._readers.get(actual_key)
            if already is not None:
                reader.close()
                self._readers.move_to_end(actual_key)
                return already

            superseded_keys = [
                k for k in self._readers if k[0] == resolved and k[1] < reader.manifest_version
            ]
            for old_key in superseded_keys:
                old_reader = self._readers.pop(old_key)
                old_reader.close()

            while len(self._readers) >= self._max_readers:
                _old_key, old_reader = self._readers.popitem(last=False)
                old_reader.close()
            self._readers[actual_key] = reader
            return reader

    acquire: _DualAcquireDescriptor = _DualAcquireDescriptor()

    def invalidate(self, store_root: Path | str) -> int:
        resolved = Path(store_root).resolve()
        removed = 0
        with self._lock:
            keys = [k for k in self._readers if k[0] == resolved]
            for k in keys:
                reader = self._readers.pop(k)
                reader.close()
                removed += 1
        return removed

    def close_all(self) -> None:
        with self._lock:
            for reader in self._readers.values():
                reader.close()
            self._readers.clear()
