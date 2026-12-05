"""Live evaluation snapshot (sync `def` + active eval_cache) and SSE event stream routes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from ..catalog import ACTIVE_STATES, _state_signature
from ..media import safe_json_dumps, sanitize_json_value
from ..state import ViewerAppState
from ._shared import evaluate_batch


def build_evaluation_router(state: ViewerAppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/evaluation")
    def evaluation(batch_id: str | None = None) -> Any:
        return sanitize_json_value(evaluate_batch(state, batch_id))

    @router.get("/api/evaluation/events")
    async def evaluation_events(request: Request, batch_id: str | None = None) -> StreamingResponse:
        initial_payload = await run_in_threadpool(evaluate_batch, state, batch_id)

        async def stream() -> AsyncIterator[str]:
            payload: dict[str, Any] | None = initial_payload
            last_sig: str | None = None
            ticks_since_push = 0
            while not state.closing.is_set() and not await request.is_disconnected():
                if payload is None:
                    try:
                        payload = await run_in_threadpool(evaluate_batch, state, batch_id)
                    except HTTPException as exc:
                        if exc.status_code == 503:
                            yield ": transient-unavailable\n\n"
                            await asyncio.sleep(0.5)
                            continue
                        err_body = safe_json_dumps({"status": exc.status_code, "detail": exc.detail})
                        yield f"event: error\ndata: {err_body}\n\n"
                        break
                sig = _state_signature(payload)
                has_active = payload.get("state") in (*ACTIVE_STATES, "waiting") or any(
                    r.get("state") in ACTIVE_STATES for r in payload.get("runs", [])
                )
                if sig != last_sig or (has_active and ticks_since_push >= 4):
                    last_sig = sig
                    ticks_since_push = 0
                    yield "event: state\ndata: " + safe_json_dumps(payload) + "\n\n"
                else:
                    ticks_since_push += 1
                    yield ": heartbeat\n\n"
                payload = None
                await asyncio.sleep(0.5)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
