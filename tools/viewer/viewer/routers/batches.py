"""Experiments Hub batch catalog, metadata edits, configs, logs, and compare routes (all sync `def`)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException

from ..catalog import build_web_comparison, list_batch_logs, load_batch_config, read_batch_log
from ..media import sanitize_json_value
from ..state import ViewerAppState
from ._shared import (
    evaluate_batch,
    invalidate_batch_eval_cache,
    list_batches_data,
    resolve_registered_bid,
)


def build_batches_router(state: ViewerAppState) -> APIRouter:
    router = APIRouter()

    @router.get("/api/batches")
    def batch_list() -> Any:
        return sanitize_json_value(list_batches_data(state))

    @router.patch("/api/batches/{bid}/meta")
    def patch_batch_meta(bid: str, body: Annotated[dict[str, Any], Body(...)]) -> dict[str, Any]:
        if state.readonly:
            raise HTTPException(403, "Dashboard is running in strict read-only mode")
        if not isinstance(body, dict):
            raise HTTPException(400, "Request body must be a JSON object")
        with state.lock:
            base_bid, is_raw = resolve_registered_bid(state, bid)
            if is_raw:
                raise HTTPException(400, "Edit metadata on the main batch rather than the -raw original view")
            path = state.batches[base_bid]
            try:
                entry = state.catalog.update_metadata(
                    base_bid,
                    tag=body.get("tag") if "tag" in body else None,
                    note=body.get("note") if "note" in body else None,
                    pinned=body.get("pinned") if "pinned" in body else None,
                    archived_ui=body.get("archived_ui") if "archived_ui" in body else None,
                    target_path=path,
                )
            except ValueError as error:
                raise HTTPException(400, str(error)) from error
            except PermissionError as error:
                raise HTTPException(403, str(error)) from error
            invalidate_batch_eval_cache(state, path)
            return {"batch_id": base_bid, "name": path.name, **entry}

    @router.get("/api/batches/{bid}/config")
    def batch_config(bid: str) -> dict[str, Any]:
        with state.lock:
            base_bid, _ = resolve_registered_bid(state, bid)
            path = state.batches[base_bid]
            cfg = load_batch_config(path)
            return {"batch_id": bid, "name": path.name, **cfg}

    @router.get("/api/batches/{bid}/logs")
    def batch_logs(bid: str) -> dict[str, Any]:
        with state.lock:
            base_bid, _ = resolve_registered_bid(state, bid)
            path = state.batches[base_bid]
            files = [{k: v for k, v in item.items() if k != "_path"} for item in list_batch_logs(path)]
            return {"batch_id": bid, "name": path.name, "files": files}

    @router.get("/api/batches/{bid}/logs/content")
    def batch_log_content(bid: str, file: str, tail: int = 300, q: str = "") -> dict[str, Any]:
        with state.lock:
            base_bid, _ = resolve_registered_bid(state, bid)
            path = state.batches[base_bid]
            result = read_batch_log(path, file, tail=tail, query=q)
            if result is None:
                raise HTTPException(404, "Unknown log file")
            return {"batch_id": bid, **result}

    @router.get("/api/compare")
    def compare_batches(batch_ids: str) -> Any:
        raw_ids = [s.strip() for s in batch_ids.split(",") if s.strip()]
        seen_ids = list(dict.fromkeys(raw_ids))
        if len(seen_ids) < 2 or len(seen_ids) > 4:
            raise HTTPException(400, "Provide between 2 and 4 distinct batch_ids")
        with state.lock:
            meta_map = state.catalog.load_metadata()
            payloads = []
            paths = []
            for item in seen_ids:
                base_bid, _ = resolve_registered_bid(state, item)
                payloads.append(evaluate_batch(state, item))
                paths.append(state.batches[base_bid])
            return sanitize_json_value(
                build_web_comparison(seen_ids, payloads, paths, meta_map, workspace=state.workspace)
            )

    return router
