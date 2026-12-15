"""Configuration models, episode identity helpers, and store_config.json compatibility."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import math
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

TRAJ_STORE_FORMAT_VERSION = 2
STORE_CONFIG_FILENAME = "store_config.json"
SAVE_REPORT_FILENAME = "save_report.json"
META_LOCK_FILENAME = ".traj_store.lock"

OutputKind = Literal["raw", "atif"]
LinkMode = Literal["copy", "hardlink"]
AtifContainer = Literal["parquet", "directory"]
ScenarioKind = Literal["offline", "online"]

_VALID_OUTPUTS = {"raw", "atif"}
_VALID_ATIF_CONTAINERS = {"parquet", "directory"}


class StoreConfigError(ValueError):
    """Base error for trajectory store configuration issues."""


class StoreConfigConflictError(StoreConfigError):
    """Raised when a store_root operation conflicts with locked store settings."""


class StoreLockTimeoutError(TimeoutError):
    """Raised when acquiring an exclusive traj_store file lock times out."""


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(UTC).isoformat()


def make_episode_key(run_id: str, episode_id: str, attempt_id: str) -> str:
    """Build canonical human-readable episode primary key."""
    return f"{run_id}/{episode_id}/{attempt_id}"


def make_episode_file_key(run_id: str, episode_id: str, attempt_id: str) -> str:
    """Build collision-free 24-hex filename key from (run_id, episode_id, attempt_id)."""
    payload = json.dumps(
        [run_id, episode_id, attempt_id],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def fsync_directory(directory: Path) -> None:
    """Best-effort fsync on a directory after atomic rename."""
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with tmp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        fsync_directory(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically serialize a JSON object with fsync durability."""
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n").encode(
        "utf-8"
    )
    atomic_write_bytes(path, raw)


def _resolve_lock_file_path(lock_path: Path) -> Path:
    """Resolve effective lock file path, optionally remapping to TRAJ_STORE_LOCK_DIR."""
    override_dir = os.environ.get("TRAJ_STORE_LOCK_DIR", "").strip()
    if not override_dir:
        return lock_path
    resolved = lock_path.expanduser().resolve(strict=False)
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
    return Path(override_dir).expanduser() / f"{digest}_{lock_path.name}"


def _resolve_lock_timeout_s(timeout_s: float | None) -> float | None:
    if timeout_s is not None:
        val = float(timeout_s)
        if not math.isfinite(val):
            raise ValueError(f"timeout_s must be finite, got {timeout_s!r}")
        return max(0.0, val)
    raw = os.environ.get("TRAJ_STORE_LOCK_TIMEOUT_S", "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return max(0.0, val)


@contextmanager
def file_lock(
    lock_path: Path,
    *,
    timeout_s: float | None = None,
    poll_interval_s: float = 0.01,
) -> Iterator[None]:
    """Exclusive POSIX file lock using non-blocking flock polling for FUSE/ByteFS compatibility.

    ByteFS FUSE returns ENOSYS (errno 38) on blocking `LOCK_EX` while enforcing real
    cross-process mutual exclusion on `LOCK_EX | LOCK_NB`. Polling non-blocking flock
    works identically on local ext4/nvme and ByteFS, and supports bounded lock timeouts.
    """
    effective_path = _resolve_lock_file_path(lock_path)
    effective_path.parent.mkdir(parents=True, exist_ok=True)
    effective_timeout = _resolve_lock_timeout_s(timeout_s)
    deadline = None if effective_timeout is None else (time.monotonic() + effective_timeout)
    sleep_s = max(0.002, min(float(poll_interval_s), 0.05))

    with effective_path.open("a+b") as lock_file:
        fd = lock_file.fileno()
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise StoreLockTimeoutError(
                                f"Timed out after {effective_timeout:.3f}s waiting for lock {effective_path}"
                            ) from exc
                        time.sleep(min(sleep_s, remaining))
                    else:
                        time.sleep(sleep_s)
                    sleep_s = min(sleep_s * 1.5, 0.05)
                    continue
                if exc.errno in (errno.ENOSYS, errno.EOPNOTSUPP):
                    raise OSError(
                        exc.errno,
                        f"Filesystem does not support LOCK_EX|LOCK_NB on {effective_path}; "
                        f"set TRAJ_STORE_LOCK_DIR to a local directory",
                    ) from exc
                raise
        try:
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass


@contextmanager
def store_meta_lock(store_root: Path) -> Iterator[None]:
    """Exclusive file lock guarding store_config.json and save_report.json updates."""
    with file_lock(store_root / META_LOCK_FILENAME):
        yield


class RawConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    link_mode: LinkMode = "copy"


class ParquetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shard_size: int = Field(default=100, ge=1)
    row_group_rows: int = Field(default=10, ge=1)
    max_row_group_mb: int = Field(default=64, ge=1)


class AtifConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    container: AtifContainer = "parquet"
    parquet: ParquetConfig = Field(default_factory=ParquetConfig)


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outputs: list[OutputKind] = Field(default_factory=lambda: ["atif"])
    raw: RawConfig = Field(default_factory=RawConfig)
    atif: AtifConfig = Field(default_factory=AtifConfig)
    video: bool = True

    @field_validator("outputs")
    @classmethod
    def _validate_outputs(cls, value: list[OutputKind]) -> list[OutputKind]:
        if not value:
            raise ValueError("outputs must be non-empty")
        if len(value) != len(set(value)):
            raise ValueError(f"outputs must not contain duplicates: {value!r}")
        return value

    @classmethod
    def default_offline(cls) -> StorageConfig:
        """Offline pack-run default: only ATIF to avoid 2x raw disk copy."""
        return cls(outputs=["atif"])

    @classmethod
    def default_online(cls) -> StorageConfig:
        """Online capture default: keep both raw evidence and ATIF."""
        return cls(outputs=["raw", "atif"])


def _deep_merge(
    base: dict[str, Any],
    override: dict[str, Any],
    *,
    skip_none: bool = False,
) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if skip_none and val is None:
            continue
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val, skip_none=skip_none)
        else:
            merged[key] = val
    return merged


def load_storage_config(
    config_path: Path | str | None = None,
    cli_overrides: dict[str, Any] | None = None,
    *,
    scenario: ScenarioKind = "offline",
) -> StorageConfig:
    """Load StorageConfig with priority: CLI explicit > YAML file > scenario default."""
    if scenario == "online":
        base_cfg = StorageConfig.default_online()
    elif scenario == "offline":
        base_cfg = StorageConfig.default_offline()
    else:
        raise StoreConfigError(f"Unsupported scenario: {scenario!r} (expected 'offline' or 'online')")

    merged: dict[str, Any] = base_cfg.model_dump()

    if config_path is not None:
        cfg_file = Path(config_path)
        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        if loaded is None:
            loaded_dict: dict[str, Any] = {}
        elif isinstance(loaded, dict):
            if "trajectory_store" in loaded:
                section = loaded["trajectory_store"]
                if section is None:
                    loaded_dict = {}
                elif isinstance(section, dict):
                    loaded_dict = section
                else:
                    raise StoreConfigError("trajectory_store section in YAML must be a mapping")
            else:
                loaded_dict = loaded
        else:
            raise StoreConfigError(f"Config YAML at {cfg_file} must be a mapping")
        # Preserve explicit None keys in YAML so extra="forbid" / field validation rejects them.
        merged = _deep_merge(merged, loaded_dict, skip_none=False)

    if cli_overrides:
        merged = _deep_merge(merged, cli_overrides, skip_none=True)

    return StorageConfig.model_validate(merged)


def read_store_config(store_root: Path) -> dict[str, Any] | None:
    """Read and minimally validate store_config.json if present."""
    cfg_path = store_root / STORE_CONFIG_FILENAME
    if not cfg_path.exists():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreConfigError(f"Failed to parse {cfg_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise StoreConfigError(f"{cfg_path} must contain a JSON object")

    outputs = data.get("outputs")
    if outputs is not None:
        if not isinstance(outputs, list) or not all(
            isinstance(item, str) and item in _VALID_OUTPUTS for item in outputs
        ):
            raise StoreConfigError(f"Invalid outputs field in {cfg_path}: {outputs!r}")

    atif_container = data.get("atif_container")
    if atif_container is not None and atif_container not in _VALID_ATIF_CONTAINERS:
        raise StoreConfigError(f"Invalid atif_container in {cfg_path}: {atif_container!r}")

    return data


def _dir_has_entries(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def _check_physical_container_conflict(store_root: Path, requested_container: AtifContainer) -> None:
    if requested_container == "parquet":
        atif_dir = store_root / "atif"
        if _dir_has_entries(atif_dir):
            raise StoreConfigConflictError(
                f"Cannot write atif.container='parquet' into {store_root}: "
                f"non-empty 'atif/' directory container already exists"
            )
    elif requested_container == "directory":
        data_dir = store_root / "data"
        has_parquet_artifacts = (
            (data_dir / "CURRENT").is_file()
            or _dir_has_entries(data_dir / "shards")
            or _dir_has_entries(data_dir / "_staging")
            or _dir_has_entries(data_dir / "manifests")
        )
        if has_parquet_artifacts:
            raise StoreConfigConflictError(
                f"Cannot write atif.container='directory' into {store_root}: "
                f"existing Parquet artifacts in 'data/' already exist"
            )


def reconcile_store_config(
    store_root: Path,
    requested: StorageConfig,
    *,
    _locked: bool = False,
) -> dict[str, Any]:
    """Validate monotonic expansion rules and persist updated store_config.json.

    Allows monotonically adding outputs (e.g. [raw] -> [raw, atif] or retrying [atif]),
    while strictly forbidding mixing atif.container='parquet' and 'directory' in one store.
    """
    if not _locked:
        with store_meta_lock(store_root):
            return reconcile_store_config(store_root, requested, _locked=True)

    store_root.mkdir(parents=True, exist_ok=True)
    existing = read_store_config(store_root)
    now = utc_now_iso()

    existing_outputs: set[str] = set()
    existing_atif_container: AtifContainer | None = None
    created_at = now
    existing_raw_cfg: dict[str, Any] | None = None
    existing_atif_cfg: dict[str, Any] | None = None

    if existing is not None:
        existing_outputs = set(existing.get("outputs") or [])
        existing_atif_container = existing.get("atif_container")
        if existing_atif_container is None and "atif" in existing_outputs:
            legacy_container = (existing.get("atif") or {}).get("container")
            if legacy_container in _VALID_ATIF_CONTAINERS:
                existing_atif_container = legacy_container
        created_at = str(existing.get("created_at_utc") or now)
        if isinstance(existing.get("raw"), dict):
            existing_raw_cfg = dict(existing["raw"])
        if isinstance(existing.get("atif"), dict):
            existing_atif_cfg = dict(existing["atif"])

    atif_container: AtifContainer | None = existing_atif_container
    if "atif" in requested.outputs:
        if (
            existing_atif_container is not None
            and existing_atif_container != requested.atif.container
        ):
            raise StoreConfigConflictError(
                f"Cannot mix atif.container in {store_root}: "
                f"store locked to {existing_atif_container!r}, requested {requested.atif.container!r}"
            )
        _check_physical_container_conflict(store_root, requested.atif.container)
        atif_container = requested.atif.container
        existing_atif_cfg = requested.atif.model_dump()

    if "raw" in requested.outputs:
        existing_raw_cfg = requested.raw.model_dump()

    merged_outputs = [
        kind for kind in ("raw", "atif") if kind in (existing_outputs | set(requested.outputs))
    ]
    video_enabled = bool((existing or {}).get("video", False) or requested.video)

    record: dict[str, Any] = {
        "format_version": TRAJ_STORE_FORMAT_VERSION,
        "outputs": merged_outputs,
        "atif_container": atif_container,
        "raw": existing_raw_cfg,
        "atif": existing_atif_cfg,
        "video": video_enabled,
        "created_at_utc": created_at,
        "updated_at_utc": now,
    }
    atomic_write_json(store_root / STORE_CONFIG_FILENAME, record)
    return record
