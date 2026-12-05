"""Read-only run overview, state, SSE, and scoped image media routes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from ..media import safe_json_dumps, sanitize_json_value, serve_run_media
from ..state import ViewerAppState


def build_media_router(state: ViewerAppState) -> APIRouter:
    router = APIRouter()
    pool = state.media_pool

    @router.get("/api/runs")
    def runs() -> Any:
        return sanitize_json_value(pool.overview())

    @router.get("/api/runs/{run_id}")
    def run_state(run_id: str) -> Any:
        return sanitize_json_value(pool.state(run_id))

    @router.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request) -> StreamingResponse:
        await run_in_threadpool(pool.reader, run_id)

        async def stream() -> AsyncIterator[str]:
            revision = None
            while not pool.closing.is_set() and not state.closing.is_set():
                if await request.is_disconnected():
                    break
                try:
                    cur = await run_in_threadpool(pool.state, run_id)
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

    @router.get("/api/runs/{run_id}/media/{relative:path}")
    def run_media(run_id: str, relative: str, width: int | None = None) -> Response:
        return serve_run_media(pool, run_id, relative, width=width)

    return router
