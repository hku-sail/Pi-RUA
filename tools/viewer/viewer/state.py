"""Explicit Viewer application state, bounded LRU caches, and path containment guards."""

from __future__ import annotations

import json
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar
from urllib.parse import unquote

if TYPE_CHECKING:
    from exp_runner.batch import BatchReader
    from exp_runner.compare import RunDataset

    from .catalog import RunCatalogService
    from .media import MediaReaderPool
    from .trace_api import TraceService

logger = logging.getLogger(__name__)

K = TypeVar("K")
V = TypeVar("V")

_BROAD_SYSTEM_ROOTS = frozenset(
    {
        Path("/").resolve(),
        Path("/tmp").resolve(),
        Path("/var/tmp").resolve(),
    }
)
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class BoundedLRUCache(Generic[K, V]):
    """Thread-safe bounded LRU cache with eviction callbacks and active-set pruning."""

    def __init__(
        self,
        maxsize: int = 64,
        *,
        on_evict: Callable[[K, V], None] | None = None,
    ) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self._maxsize = maxsize
        self._on_evict = on_evict
        self._lock = threading.RLock()
        self._data: OrderedDict[K, V] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    def get(self, key: K, default: V | None = None) -> V | None:
        with self._lock:
            if key not in self._data:
                self._misses += 1
                return default
            self._data.move_to_end(key)
            self._hits += 1
            return self._data[key]

    def put(self, key: K, value: V) -> None:
        evicted: list[tuple[K, V]] = []
        with self._lock:
            if key in self._data:
                old = self._data[key]
                self._data[key] = value
                self._data.move_to_end(key)
                if old is not value:
                    evicted.append((key, old))
            else:
                self._data[key] = value
                while len(self._data) > self._maxsize:
                    evicted.append(self._data.popitem(last=False))
        self._notify_evicted(evicted)

    def pop(self, key: K, default: V | None = None) -> V | None:
        evicted: tuple[K, V] | None = None
        with self._lock:
            if key not in self._data:
                return default
            val = self._data.pop(key)
            evicted = (key, val)
        if evicted is not None:
            self._notify_evicted([evicted])
            return evicted[1]
        return default

    def prune_except(self, valid_keys: Iterable[K]) -> int:
        keep = set(valid_keys)
        evicted: list[tuple[K, V]] = []
        with self._lock:
            stale = [k for k in self._data if k not in keep]
            for k in stale:
                evicted.append((k, self._data.pop(k)))
        self._notify_evicted(evicted)
        return len(evicted)

    def clear(self) -> None:
        with self._lock:
            evicted = list(self._data.items())
            self._data.clear()
        self._notify_evicted(evicted)

    def keys(self) -> list[K]:
        with self._lock:
            return list(self._data.keys())

    def values(self) -> list[V]:
        with self._lock:
            return list(self._data.values())

    def items(self) -> list[tuple[K, V]]:
        with self._lock:
            return list(self._data.items())

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def _notify_evicted(self, evicted: list[tuple[K, V]]) -> None:
        if self._on_evict is None:
            return
        for k, v in evicted:
            try:
                self._on_evict(k, v)
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.debug("Cache eviction callback failed for %r: %s", k, exc)


def compute_allowed_registered_roots(
    watch_roots: Sequence[Path],
    *,
    workspace: Path | None = None,
    explicit_paths: Sequence[Path] = (),
    allowed_roots: Sequence[Path] = (),
) -> tuple[Path, ...]:
    """Compute canonical root directories allowed as targets of registered_paths.json."""
    roots: list[Path] = []
    seen: set[Path] = set()
    home = Path.home().resolve()

    def _add(p: Path) -> None:
        try:
            rp = p.expanduser().resolve()
        except OSError:
            return
        if rp not in seen:
            seen.add(rp)
            roots.append(rp)

    if workspace is not None:
        _add(workspace)
    for wr in watch_roots:
        _add(wr)
        if workspace is None and wr.name == "work_dirs":
            try:
                parent = wr.parent.resolve()
            except OSError:
                parent = None
            if parent is not None and parent not in _BROAD_SYSTEM_ROOTS and parent != home:
                _add(parent)
    for ep in explicit_paths:
        _add(ep)
    for ar in allowed_roots:
        _add(ar)
    return tuple(roots)


def _is_within_any(target: Path, roots: Sequence[Path]) -> bool:
    return any(target == root or target.is_relative_to(root) for root in roots)


def validate_registered_path(
    raw_entry: str,
    allowed_roots: Sequence[Path],
    *,
    base_dir: Path | None = None,
) -> Path | None:
    """Resolve and validate a registered_paths.json entry against allowed roots."""
    text = raw_entry.strip()
    if not text or "\x00" in text:
        return None
    cand = Path(text).expanduser()
    if ".." in cand.parts:
        logger.warning("Rejecting registered path with traversal segment: %r", raw_entry)
        return None
    if not cand.is_absolute():
        if base_dir is None:
            logger.warning("Rejecting relative registered path without base dir: %r", raw_entry)
            return None
        cand = base_dir / cand
    try:
        resolved = cand.resolve(strict=True)
    except OSError:
        return None
    if not resolved.is_dir():
        return None
    if not _is_within_any(resolved, allowed_roots):
        logger.warning(
            "Rejecting registered path outside allowed roots: %s (resolved=%s)",
            raw_entry,
            resolved,
        )
        return None
    if cand.is_symlink():
        try:
            parent_resolved = cand.parent.resolve(strict=True)
        except OSError:
            return None
        if not _is_within_any(parent_resolved, allowed_roots):
            logger.warning("Rejecting symlinked registered path with untrusted link location: %s", raw_entry)
            return None
    return resolved


def load_contained_registered_paths(reg_file: Path, allowed_roots: Sequence[Path]) -> list[Path]:
    """Read registered_paths.json and return only paths contained within allowed_roots."""
    if not reg_file.is_file():
        return []
    if reg_file.is_symlink():
        try:
            resolved_reg = reg_file.resolve(strict=True)
        except OSError:
            return []
        if not _is_within_any(resolved_reg, allowed_roots):
            logger.warning("Rejecting symlinked registered_paths.json outside allowed roots: %s", reg_file)
            return []
    try:
        reg = json.loads(reg_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    extra_paths: Any = reg.get("paths") if isinstance(reg, dict) else (reg if isinstance(reg, list) else [])
    if not isinstance(extra_paths, list):
        return []
    out: list[Path] = []
    for raw_p in extra_paths:
        if isinstance(raw_p, str) and raw_p.strip():
            valid = validate_registered_path(raw_p, allowed_roots, base_dir=reg_file.parent)
            if valid is not None:
                out.append(valid)
    return out


def safe_contained_file(fp: Path, allowed_root: Path) -> Path | None:
    """Return resolved regular file inside `allowed_root` with no symlink traversal along relative segments."""
    try:
        root_resolved = allowed_root.resolve()
        if fp.is_symlink():
            return None
        rel = _relative_to_either(fp, allowed_root, root_resolved)
        if rel is None:
            return None
        cur = root_resolved
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                return None
        rp = cur.resolve()
        if not rp.is_file() or not rp.is_relative_to(root_resolved):
            return None
        return rp
    except OSError:
        return None


def _relative_to_either(fp: Path, root: Path, root_resolved: Path) -> Path | None:
    try:
        return fp.relative_to(root)
    except ValueError:
        try:
            return fp.relative_to(root_resolved)
        except ValueError:
            return None


def safe_rel_path_check(raw_rest: str) -> bool:
    """Reject traversal segments, backslashes, and NUL bytes across single and double URL-decoding."""
    for cand in (raw_rest, unquote(raw_rest), unquote(unquote(raw_rest))):
        if "\\" in cand or "\x00" in cand:
            return False
        if any(seg in (".", "..") for seg in cand.split("/")):
            return False
    return True


def safe_download_filename(name: str, *, fallback: str = "download") -> str:
    """Sanitize a filename for safe inclusion in a Content-Disposition header."""
    base = Path(str(name)).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return cleaned or fallback


@dataclass(frozen=True, slots=True)
class PathContainmentGuard:
    """Enforces allowed-root boundaries for registered_paths.json and file/media access."""

    allowed_roots: tuple[Path, ...]

    @classmethod
    def from_roots(
        cls,
        watch_roots: Sequence[Path],
        *,
        workspace: Path | None = None,
        explicit_paths: Sequence[Path] = (),
        allowed_roots: Sequence[Path] = (),
    ) -> PathContainmentGuard:
        return cls(
            allowed_roots=compute_allowed_registered_roots(
                watch_roots,
                workspace=workspace,
                explicit_paths=explicit_paths,
                allowed_roots=allowed_roots,
            )
        )

    def is_contained_dir(self, candidate: Path, *, extra_roots: Sequence[Path] = ()) -> bool:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            return False
        if not resolved.is_dir():
            return False
        roots = (*self.allowed_roots, *extra_roots) if extra_roots else self.allowed_roots
        return _is_within_any(resolved, roots)

    def validate_registered_path(self, raw_entry: str, *, base_dir: Path | None = None) -> Path | None:
        return validate_registered_path(raw_entry, self.allowed_roots, base_dir=base_dir)

    def load_contained_registered_paths(self, reg_file: Path) -> list[Path]:
        return load_contained_registered_paths(reg_file, self.allowed_roots)

    @staticmethod
    def safe_contained_file(fp: Path, allowed_root: Path) -> Path | None:
        return safe_contained_file(fp, allowed_root)

    @staticmethod
    def safe_rel_path_check(raw_rest: str) -> bool:
        return safe_rel_path_check(raw_rest)

    @staticmethod
    def safe_download_filename(name: str, *, fallback: str = "download") -> str:
        return safe_download_filename(name, fallback=fallback)


@dataclass(slots=True)
class ViewerAppState:
    """Single explicit application state container shared across all FastAPI routers."""

    catalog: RunCatalogService
    path_guard: PathContainmentGuard
    media_pool: MediaReaderPool
    eval_cache: BoundedLRUCache[str, tuple[tuple[Any, ...], dict[str, Any]]]
    study_cache: BoundedLRUCache[str, tuple[str, dict[str, Any], dict[str, Any]]]
    compare_cache: BoundedLRUCache[str, tuple[str, RunDataset, Any]]
    trace_service: TraceService | None
    workspace: Path | None
    watch_roots: list[Path]
    explicit_paths: list[Path]
    explicit_order: list[str]
    explicit_ids: set[str]
    batches: dict[str, Path]
    live: dict[str, BatchReader]
    registered: dict[Path, str]
    control_mode: Literal["metadata_only", "strict_readonly"] = "metadata_only"
    online_watch: bool = False
    readonly: bool = False
    trace_only: bool = False
    enable_trace: bool = False
    auth_enabled: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)
    closing: threading.Event = field(default_factory=threading.Event)
    last_watch_scan: float = 0.0

    def close(self) -> None:
        self.closing.set()
        self.media_pool.close()


__all__ = [
    "BoundedLRUCache",
    "PathContainmentGuard",
    "ViewerAppState",
    "compute_allowed_registered_roots",
    "load_contained_registered_paths",
    "safe_contained_file",
    "safe_download_filename",
    "safe_rel_path_check",
    "validate_registered_path",
]
