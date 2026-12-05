"""FastAPI application factory assembling ViewerAppState, middleware, static mounts, and routers."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from exp_runner.batch import BatchReader
from exp_runner.utils import batch_id
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .auth import AuthConfig, SecurityHeadersMiddleware, ViewerAuthMiddleware
from .catalog import (
    RunCatalogService,
    _is_batch_dir,
    _resolve_workspace_allowed_roots,
    _resolve_workspace_watch_roots,
    resolve_metadata_store_path,
)
from .media import MediaReaderPool
from .routers import (
    DASHBOARD_STATIC,
    build_batches_router,
    build_evaluation_router,
    build_health_router,
    build_media_router,
    build_trace_router,
    sync_watched,
)
from .state import BoundedLRUCache, ViewerAppState
from .trace_service import TRACE_STATIC_DIR, TraceService


def _normalize_paths(value: Path | Sequence[Path] | None) -> list[Path]:
    if value is None:
        return []
    if isinstance(value, Path):
        return [value]
    return list(value)


def _resolve_root_lists(
    workspace: Path | None,
    watch_roots: Path | Sequence[Path] | None,
    allowed_roots: Path | Sequence[Path] | None,
) -> tuple[Path | None, list[Path], list[Path]]:
    ws = Path(workspace).expanduser().resolve() if workspace is not None else None
    resolved_watch: list[Path] = []
    extra_allowed: list[Path] = []
    if ws is not None:
        resolved_watch.extend(_resolve_workspace_watch_roots(ws))
        extra_allowed.extend(_resolve_workspace_allowed_roots(ws))
    for wr in _normalize_paths(watch_roots):
        rp = Path(wr).expanduser().resolve()
        if rp not in resolved_watch:
            resolved_watch.append(rp)
    for ar in _normalize_paths(allowed_roots):
        rp = Path(ar).expanduser().resolve()
        if rp not in extra_allowed:
            extra_allowed.append(rp)
    return ws, resolved_watch, extra_allowed


def _build_viewer_state(
    explicit_paths: list[Path],
    *,
    workspace_path: Path | None,
    resolved_watch_roots: list[Path],
    extra_allowed_roots: list[Path],
    readonly: bool,
    enable_trace: bool,
    trace_only: bool,
    trace_labels: Sequence[str] | None,
    auth_enabled: bool,
) -> ViewerAppState:
    online_watch = bool(resolved_watch_roots)
    if not explicit_paths and not online_watch:
        raise ValueError("Register at least one batch or watch root")

    explicit_order: list[str] = []
    batches: dict[str, Path] = {}
    for p in explicit_paths:
        rp = Path(p).resolve()
        if trace_only and not _is_batch_dir(rp):
            continue
        bid = batch_id(rp)
        if bid not in batches:
            batches[bid] = rp
            explicit_order.append(bid)

    labels = list(trace_labels or ())
    explicit_entries = [
        (Path(p).expanduser().resolve(), labels[idx] if idx < len(labels) and labels[idx] else Path(p).resolve().name)
        for idx, p in enumerate(explicit_paths)
    ]

    media_pool = MediaReaderPool([], maxsize=32)
    live = {bid: BatchReader(p, media_pool) for bid, p in batches.items()}
    registered = {path: bid for bid, path in batches.items()}
    eval_cache: BoundedLRUCache[str, tuple[tuple[object, ...], dict[str, object]]] = BoundedLRUCache(maxsize=64)
    study_cache: BoundedLRUCache[str, tuple[str, dict[str, object], dict[str, object]]] = BoundedLRUCache(maxsize=32)
    compare_cache: BoundedLRUCache[str, tuple[str, object, object]] = BoundedLRUCache(maxsize=32)

    catalog = RunCatalogService(
        workspace=workspace_path,
        watch_roots=resolved_watch_roots,
        explicit_entries=explicit_entries,
        allowed_external_roots=extra_allowed_roots,
        readonly=readonly,
        meta_file_fn=lambda: resolve_metadata_store_path(workspace_path, resolved_watch_roots, batches),
        compare_cache=compare_cache,  # type: ignore[arg-type]
    )
    trace_service = (
        TraceService(catalog=catalog, study_cache=study_cache)  # type: ignore[arg-type]
        if ((enable_trace or trace_only) and (resolved_watch_roots or explicit_paths))
        else None
    )
    control_mode: Literal["metadata_only", "strict_readonly"] = "strict_readonly" if readonly else "metadata_only"
    state = ViewerAppState(
        catalog=catalog,
        path_guard=catalog.path_guard,
        media_pool=media_pool,
        eval_cache=eval_cache,  # type: ignore[arg-type]
        study_cache=study_cache,  # type: ignore[arg-type]
        compare_cache=compare_cache,  # type: ignore[arg-type]
        trace_service=trace_service,
        workspace=workspace_path,
        watch_roots=resolved_watch_roots,
        explicit_paths=explicit_paths,
        explicit_order=explicit_order,
        explicit_ids=set(explicit_order),
        batches=batches,
        live=live,
        registered=registered,
        control_mode=control_mode,
        online_watch=online_watch,
        readonly=readonly,
        trace_only=trace_only,
        enable_trace=bool(enable_trace or trace_only),
        auth_enabled=auth_enabled,
    )
    sync_watched(state, force=True)
    return state


def _mount_static_assets(app: FastAPI, *, mount_trace: bool) -> None:
    app.mount("/static/shared", StaticFiles(directory=DASHBOARD_STATIC / "shared"), name="shared-modules")
    app.mount("/static/dashboard-fonts", StaticFiles(directory=DASHBOARD_STATIC / "fonts"), name="dashboard-fonts")
    app.mount("/static/dashboard", StaticFiles(directory=DASHBOARD_STATIC / "dashboard"), name="dashboard-modules")
    if mount_trace:
        app.mount("/static/trace", StaticFiles(directory=TRACE_STATIC_DIR), name="trace-static")


def create_app(
    batch: Path | list[Path] | None = None,
    *,
    watch_roots: Path | list[Path] | None = None,
    workspace: Path | None = None,
    allowed_roots: Path | Sequence[Path] | None = None,
    readonly: bool = False,
    enable_trace: bool = False,
    trace_only: bool = False,
    trace_labels: list[str] | None = None,
    trace_strict: bool = False,
    auth: AuthConfig | None = None,
    trusted_proxies: Iterable[str] | None = None,
    legacy_url_auth: bool = False,
) -> FastAPI:
    """Create the unified Dashboard, Experiments Hub, and embedded Trace Viewer FastAPI app."""
    del trace_strict
    explicit_paths = _normalize_paths(batch)
    workspace_path, resolved_watch_roots, extra_allowed_roots = _resolve_root_lists(
        workspace, watch_roots, allowed_roots
    )
    state = _build_viewer_state(
        explicit_paths,
        workspace_path=workspace_path,
        resolved_watch_roots=resolved_watch_roots,
        extra_allowed_roots=extra_allowed_roots,
        readonly=readonly,
        enable_trace=enable_trace,
        trace_only=trace_only,
        trace_labels=trace_labels,
        auth_enabled=auth is not None,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            state.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.viewer_state = state

    _mount_static_assets(app, mount_trace=state.trace_service is not None)
    app.router.routes.extend(build_media_router(state).routes)
    app.router.routes.extend(build_health_router(state).routes)
    app.router.routes.extend(build_batches_router(state).routes)
    app.router.routes.extend(build_evaluation_router(state).routes)
    if state.trace_service is not None:
        app.router.routes.extend(build_trace_router(state.trace_service, state).routes)

    if auth is not None:
        app.add_middleware(
            ViewerAuthMiddleware,
            auth=auth,
            trusted_proxies=trusted_proxies,
            legacy_url_auth=legacy_url_auth,
        )
    app.add_middleware(SecurityHeadersMiddleware)
    return app


__all__ = ["DASHBOARD_STATIC", "create_app"]
