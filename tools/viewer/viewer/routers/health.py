"""Health, watch-status, recipes, and Dashboard entry page routes (all sync `def`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter
from fastapi.responses import FileResponse, Response

from ..catalog import ACTIVE_STATES, _quick_batch_status, list_workspace_recipes
from ..state import ViewerAppState
from ..trace_service import TRACE_STATIC_DIR
from ._shared import sync_watched

DASHBOARD_STATIC = Path(__file__).resolve().parent.parent / "static"


def build_health_router(state: ViewerAppState) -> APIRouter:
    router = APIRouter()

    @router.get("/")
    def root_page() -> FileResponse:
        if state.trace_only:
            return FileResponse(TRACE_STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})
        return FileResponse(DASHBOARD_STATIC / "dashboard.html", headers={"Cache-Control": "no-cache"})

    @router.get("/dashboard")
    @router.get("/dashboard/")
    def dashboard() -> FileResponse:
        return FileResponse(DASHBOARD_STATIC / "dashboard.html", headers={"Cache-Control": "no-cache"})

    @router.get("/dashboard.css")
    def stylesheet() -> FileResponse:
        return FileResponse(DASHBOARD_STATIC / "dashboard.css", headers={"Cache-Control": "no-cache"})

    @router.get("/dashboard.js")
    def javascript() -> Response:
        return Response(
            content='import "/static/dashboard/main.js";\nexport * from "/static/dashboard/main.js";\n',
            media_type="application/javascript",
            headers={"Cache-Control": "no-cache"},
        )

    @router.get("/hub.js")
    def hub_javascript() -> Response:
        return Response(
            content='import "/static/dashboard/hub_views.js";\nexport * from "/static/dashboard/hub_views.js";\n',
            media_type="application/javascript",
            headers={"Cache-Control": "no-cache"},
        )

    @router.get("/api/health")
    def health() -> dict[str, Any]:
        sync_watched(state)
        with state.lock:
            batch_count = len(state.batches)
        trace_status = state.trace_service.health() if state.trace_service is not None else {"enabled": False, "ok": False}
        return {
            "ok": True,
            "online_watch": state.online_watch,
            "control_mode": state.control_mode,
            "batch_count": batch_count,
            "trace": trace_status,
        }

    @router.get("/api/watch-status")
    def watch_status() -> dict[str, Any]:
        sync_watched(state)
        with state.lock:
            live_count = sum(1 for p in state.batches.values() if _quick_batch_status(p)[0] in ACTIVE_STATES)
            return {
                "online_watch": state.online_watch,
                "watch_roots": [str(p) for p in state.watch_roots],
                "workspace": str(state.workspace) if state.workspace else None,
                "control_mode": state.control_mode,
                "batch_count": len(state.batches),
                "live_count": live_count,
            }

    @router.get("/api/recipes")
    def recipes_list() -> dict[str, Any]:
        return list_workspace_recipes(state.workspace)

    return router
