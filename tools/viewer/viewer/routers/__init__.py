"""FastAPI APIRouters for Viewer backend."""

from __future__ import annotations

from ._shared import (
    evaluate_batch,
    invalidate_batch_eval_cache,
    list_batches_data,
    refresh_batch,
    resolve_registered_bid,
    sync_watched,
)
from .batches import build_batches_router
from .evaluation import build_evaluation_router
from .health import DASHBOARD_STATIC, build_health_router
from .media import build_media_router
from .trace import build_trace_router

__all__ = [
    "DASHBOARD_STATIC",
    "build_batches_router",
    "build_evaluation_router",
    "build_health_router",
    "build_media_router",
    "build_trace_router",
    "evaluate_batch",
    "invalidate_batch_eval_cache",
    "list_batches_data",
    "refresh_batch",
    "resolve_registered_bid",
    "sync_watched",
]
