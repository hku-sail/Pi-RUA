"""Local read-only run media pool, JSON sanitization, SSE, and scoped image routes."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import numbers
import os
import threading
from collections.abc import AsyncIterator, Iterable, Iterator, MutableMapping, Sequence
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from pi_rua.runtime.artifacts.run_reader import RunReader

from .state import BoundedLRUCache

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"})
_PREVIEW_WIDTHS = frozenset({320, 960})
_DISCOVER_SKIP_DIRS = frozenset(
    {
        "images",
        "artifacts",
        "videos",
        "monitor_media",
        ".codex",
        "codex_responses",
        ".claude",
        "claude_messages",
        ".pi_agent",
        "pi_agent_responses",
        "telemetry",
        "scratch",
        "home",
        "tmp",
    }
)


def _ensure_embodied_telemetry_registered() -> None:
    """Register Layer-2 embodied telemetry extractors if `pi_rua.embodied` is installed."""
    try:
        from pi_rua.embodied.presentation import register_embodied_presentation_adapters
    except ImportError:
        return
    register_embodied_presentation_adapters()


def _unwrap_numpy_value(value: Any) -> tuple[bool, Any]:
    """Unwrap numpy scalars/arrays without importing numpy."""
    mod = getattr(type(value), "__module__", "")
    if mod != "numpy" and not mod.startswith("numpy."):
        return False, value
    if getattr(value, "ndim", None) == 0 and callable(getattr(value, "item", None)):
        return True, value.item()
    if callable(getattr(value, "tolist", None)):
        return True, value.tolist()
    return False, value


def sanitize_json_value(value: Any) -> Any:
    """Recursively sanitize values for strict RFC 8259 JSON (NaN/Inf, Real, Path, set, datetime, numpy)."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value) is int:
        return value
    if isinstance(value, float):
        as_float = float(value)
        return as_float if math.isfinite(as_float) else None
    is_np, unwrapped = _unwrap_numpy_value(value)
    if is_np:
        return sanitize_json_value(unwrapped)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, (numbers.Real, Decimal)):
        as_float = float(value)
        return as_float if math.isfinite(as_float) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {k: sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [sanitize_json_value(v) for v in value]
    return value


def safe_json_dumps(value: Any, *, sort_keys: bool = False) -> str:
    """Serialize to strict JSON (`allow_nan=False`) after replacing non-finite floats."""
    return json.dumps(
        sanitize_json_value(value),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=sort_keys,
    )


def _thumbnail_bytes(raw: bytes, width: int) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as original:
        image = original.convert("RGB")
        image.thumbnail((width, width))
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=82)
        return stream.getvalue()


@lru_cache(maxsize=128)
def preview_image(path: str, modified_ns: int, width: int) -> bytes:
    del modified_ns
    from PIL import Image

    with Image.open(path) as original:
        image = original.convert("RGB")
        image.thumbnail((width, width))
        stream = io.BytesIO()
        image.save(stream, format="JPEG", quality=82)
        return stream.getvalue()


def discover(paths: Iterable[str | Path]) -> list[Path]:
    """Discover individual run session directories under the given paths."""
    roots: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"Run directory does not exist: {path}")
        if any((path / f).is_file() for f in ("result.json", "trajectory.jsonl", "monitor.json", "deployment.json")):
            roots.append(path)
            continue
        found: set[Path] = set()
        for directory, children, files in os.walk(path, followlinks=False):
            children[:] = [n for n in children if n not in _DISCOVER_SKIP_DIRS]
            if set(files) & {"result.json", "trajectory.jsonl", "monitor.json"}:
                found.add(Path(directory))
                children[:] = []
        roots.extend(sorted(found))
    return list(dict.fromkeys(roots))


def _close_reader(reader: Any) -> None:
    close_fn = getattr(reader, "close", None)
    if callable(close_fn):
        close_fn()


class _BoundedReaderMapping(MutableMapping[str, RunReader]):
    """MutableMapping view over a MediaReaderPool's bounded LRU cache with transparent re-hydration."""

    def __init__(self, pool: MediaReaderPool) -> None:
        self._pool = pool

    def __getitem__(self, key: str) -> RunReader:
        return self._pool.get_reader_or_raise(key)

    def __setitem__(self, key: str, value: RunReader) -> None:
        self._pool.register_reader(key, value)

    def __delitem__(self, key: str) -> None:
        if not self._pool.remove_reader(key):
            raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._pool.active_reader_ids())

    def __len__(self) -> int:
        return self._pool.reader_count()

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return self._pool.has_reader(key)

    def get(self, key: str, default: Any = None) -> Any:
        found = self._pool.get_reader(key)
        return default if found is None else found


class MediaReaderPool:
    """Thread-safe bounded LRU pool of live `RunReader` instances and ATIF media sources."""

    def __init__(
        self,
        roots: Iterable[str | Path] = (),
        archive_scopes: Sequence[Any] = (),
        *,
        maxsize: int = 32,
    ) -> None:
        _ensure_embodied_telemetry_registered()
        self._lock = threading.RLock()
        self._archive_scopes = tuple(archive_scopes)
        self._cache: BoundedLRUCache[str, RunReader] = BoundedLRUCache(
            maxsize=maxsize,
            on_evict=lambda _k, r: _close_reader(r),
        )
        self._known_roots: dict[str, Path] = {}
        self._atif_sources: dict[str, tuple[Path, str | None, frozenset[str]]] = {}
        self.closing = threading.Event()
        self.readers: MutableMapping[str, RunReader] = _BoundedReaderMapping(self)
        for p in roots:
            resolved = Path(p).resolve()
            rid = hashlib.sha256(str(resolved).encode()).hexdigest()[:16]
            self.register_reader(rid, RunReader(resolved, self._archive_scopes))

    @property
    def maxsize(self) -> int:
        return self._cache.maxsize

    @property
    def atif_sources(self) -> dict[str, tuple[Path, str | None, frozenset[str]]]:
        return self._atif_sources

    def register_reader(self, run_id: str, reader: RunReader) -> None:
        with self._lock:
            root = getattr(reader, "root", None)
            if isinstance(root, Path):
                self._known_roots[run_id] = root
            self._cache.put(run_id, reader)

    def get_reader(self, run_id: str | None) -> RunReader | None:
        if not run_id:
            return None
        with self._lock:
            cached = self._cache.get(run_id)
            if cached is not None:
                return cached
            known_root = self._known_roots.get(run_id)
            if known_root is not None and known_root.is_dir():
                rehydrated = RunReader(known_root, self._archive_scopes)
                self._cache.put(run_id, rehydrated)
                return rehydrated
            return None

    def get_reader_or_raise(self, run_id: str) -> RunReader:
        found = self.get_reader(run_id)
        if found is None:
            raise KeyError(run_id)
        return found

    def has_reader(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._cache or run_id in self._known_roots

    def remove_reader(self, run_id: str) -> bool:
        with self._lock:
            existed = (run_id in self._cache) or (run_id in self._known_roots)
            self._known_roots.pop(run_id, None)
            self._cache.pop(run_id)
            return existed

    def active_reader_ids(self) -> list[str]:
        with self._lock:
            return self._cache.keys()

    def reader_count(self) -> int:
        return len(self._cache)

    def register_atif_source(
        self,
        run_id: str,
        source: Path | str,
        episode_key: str | None = None,
        *,
        allowed_media: Iterable[str] = (),
    ) -> None:
        """Register an archived ATIF/Parquet media source for read-only `/api/runs/{run_id}/media/...` serving."""
        with self._lock:
            self._atif_sources[run_id] = (Path(source).resolve(), episode_key, frozenset(allowed_media))

    def prune_except(self, active_ids: Iterable[str]) -> int:
        """Evict readers and ATIF sources not in `active_ids`, closing evicted readers."""
        keep = set(active_ids)
        with self._lock:
            evicted = self._cache.prune_except(keep)
            for stale_root_id in [k for k in self._known_roots if k not in keep]:
                self._known_roots.pop(stale_root_id, None)
            for stale_atif_id in [k for k in self._atif_sources if k not in keep]:
                self._atif_sources.pop(stale_atif_id, None)
            return evicted

    def close(self) -> None:
        self.closing.set()
        with self._lock:
            self._cache.clear()
            self._known_roots.clear()
            self._atif_sources.clear()

    def reader(self, run_id: str) -> RunReader:
        found = self.get_reader(run_id)
        if found is None:
            raise HTTPException(404, "Unknown run")
        return found

    @staticmethod
    def _format_state(run_id: str, reader: RunReader) -> dict[str, Any]:
        raw_state = dict(reader.refresh())
        raw_state["id"] = run_id
        raw_state["directory"] = str(reader.root)
        raw_state["frames"] = [
            dict(f, url=f"/api/runs/{run_id}/media/{quote(f['path'], safe='/')}") for f in (raw_state.get("frames") or ())
        ]
        return raw_state

    def state(self, run_id: str) -> dict[str, Any]:
        reader = self.reader(run_id)
        return self._format_state(run_id, reader)

    def known_run_roots(self) -> dict[str, Path]:
        with self._lock:
            return dict(self._known_roots)

    def overview(self) -> list[dict[str, Any]]:
        with self._lock:
            cached_map = dict(self._cache.items())
            snapshot: list[tuple[str, RunReader | None, Path | None]] = []
            seen: set[str] = set()
            for run_id, root in self._known_roots.items():
                seen.add(run_id)
                snapshot.append((run_id, cached_map.get(run_id), root))
            for run_id, reader in cached_map.items():
                if run_id not in seen:
                    snapshot.append((run_id, reader, getattr(reader, "root", None)))

        entries: list[dict[str, Any]] = []
        for run_id, cached_reader, known_root in snapshot:
            if cached_reader is not None:
                st = self._format_state(run_id, cached_reader)
            elif known_root is not None and known_root.is_dir():
                ephemeral = RunReader(known_root, self._archive_scopes)
                try:
                    st = self._format_state(run_id, ephemeral)
                finally:
                    _close_reader(ephemeral)
            else:
                continue
            entries.append(
                {
                    key: st[key]
                    for key in (
                        "id",
                        "name",
                        "task",
                        "integration",
                        "model",
                        "status",
                        "started_at",
                        "finished_at",
                        "elapsed_s",
                        "steps",
                        "max_steps",
                        "score",
                        "task_success",
                        "directory",
                    )
                }
                | {"frame": st["frames"][-1] if st["frames"] else None}
            )
        return entries


class Collection(MediaReaderPool):
    """Backward-compatible alias for `MediaReaderPool`."""


def _serve_atif_run_media(
    source: Path,
    episode_key: str | None,
    allowed_media: frozenset[str],
    relative: str,
    width: int | None,
) -> Response:
    if (
        ".." in relative
        or "/" in relative
        or "\\" in relative
        or Path(relative).suffix.lower() not in IMAGE_SUFFIXES
        or relative not in allowed_media
    ):
        raise HTTPException(404, "Image unavailable")
    from traj_store.reader import load_episode_media

    try:
        raw, mime = load_episode_media(source, relative, episode_key=episode_key)
    except FileNotFoundError as exc:
        raise HTTPException(404, "Image unavailable") from exc
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    if width is not None:
        if width not in _PREVIEW_WIDTHS:
            raise HTTPException(400, "Unsupported preview size")
        return Response(_thumbnail_bytes(raw, width), media_type="image/jpeg", headers=headers)
    return Response(raw, media_type=mime, headers=headers)


def _serve_reader_media(reader: RunReader, relative: str, width: int | None) -> Response:
    allowed = {f["path"] for f in (reader.refresh().get("frames") or ())}
    if relative not in allowed:
        raise HTTPException(404, "Image unavailable")
    path = reader.archive.path(relative)
    if path is None:
        path = (reader.root / relative).resolve()
        if not path.is_relative_to(reader.root):
            raise HTTPException(404, "Image unavailable")
    if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
        raise HTTPException(404, "Image unavailable")
    headers = {"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"}
    if width is not None:
        if width not in _PREVIEW_WIDTHS:
            raise HTTPException(400, "Unsupported preview size")
        return Response(
            preview_image(str(path), path.stat().st_mtime_ns, width),
            media_type="image/jpeg",
            headers=headers,
        )
    return FileResponse(path, headers=headers)


def serve_run_media(pool: MediaReaderPool, run_id: str, relative: str, width: int | None = None) -> Response:
    """Serve an allowlisted image frame from either an ATIF source or a live RunReader."""
    if not pool.has_reader(run_id) and run_id in pool.atif_sources:
        source, episode_key, allowed_media = pool.atif_sources[run_id]
        return _serve_atif_run_media(source, episode_key, allowed_media, relative, width)
    return _serve_reader_media(pool.reader(run_id), relative, width)


def register_run_routes(app: FastAPI, collection: MediaReaderPool) -> None:
    """Attach read-only run state, SSE, and scoped image media routes to `app`."""

    @app.get("/api/runs")
    def runs() -> Any:
        return sanitize_json_value(collection.overview())

    @app.get("/api/runs/{run_id}")
    def state(run_id: str) -> Any:
        return sanitize_json_value(collection.state(run_id))

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request) -> StreamingResponse:
        await run_in_threadpool(collection.reader, run_id)

        async def stream() -> AsyncIterator[str]:
            revision = None
            while not collection.closing.is_set():
                if await request.is_disconnected():
                    break
                try:
                    cur = await run_in_threadpool(collection.state, run_id)
                except HTTPException:
                    break
                if cur["revision"] != revision:
                    revision = cur["revision"]
                    yield f"id: {revision}\nevent: state\ndata: {safe_json_dumps(cur)}\n\n"
                else:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/runs/{run_id}/media/{relative:path}")
    def media(run_id: str, relative: str, width: int | None = None) -> Response:
        return serve_run_media(collection, run_id, relative, width=width)


__all__ = [
    "IMAGE_SUFFIXES",
    "Collection",
    "MediaReaderPool",
    "_ensure_embodied_telemetry_registered",
    "discover",
    "preview_image",
    "register_run_routes",
    "safe_json_dumps",
    "sanitize_json_value",
    "serve_run_media",
]
