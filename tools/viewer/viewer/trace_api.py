"""Backward-compatible re-export shim for Trace Viewer API (moved to `viewer.trace_service` & `viewer.routers.trace`)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .catalog import _inspect_run_dir
from .routers.trace import build_trace_router
from .state import (
    compute_allowed_registered_roots,
    load_contained_registered_paths,
    validate_registered_path,
)
from .state import (
    safe_download_filename as _safe_download_filename,
)
from .state import (
    safe_rel_path_check as _safe_rel_path_check,
)
from .trace_service import (
    TRACE_STATIC_DIR,
    TraceService,
    _serve_bytes_with_range,
    _serve_file_with_range,
    list_trace_static_files,
)


def register_trace_routes(app: FastAPI, service: TraceService) -> None:
    """Mount Trace Viewer API routes and `/static/trace` static files directly on `app`."""
    if not any(getattr(r, "path", None) == "/static/trace" for r in app.routes):
        app.mount("/static/trace", StaticFiles(directory=TRACE_STATIC_DIR), name="trace-static")
    app.include_router(build_trace_router(service))


__all__ = [
    "TRACE_STATIC_DIR",
    "TraceService",
    "_inspect_run_dir",
    "_safe_download_filename",
    "_safe_rel_path_check",
    "_serve_bytes_with_range",
    "_serve_file_with_range",
    "compute_allowed_registered_roots",
    "list_trace_static_files",
    "load_contained_registered_paths",
    "register_trace_routes",
    "validate_registered_path",
]
