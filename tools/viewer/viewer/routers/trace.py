"""Embedded Trace Viewer API & page routes (all sync `def`, zero root wildcard `/{filename}`)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

from ..media import sanitize_json_value
from ..state import ViewerAppState, safe_download_filename, safe_rel_path_check
from ..trace_service import TRACE_STATIC_DIR, TraceService
from ._shared import invalidate_batch_eval_cache, sync_watched


def _extract_raw_rest(request: Request, prefix: str, fallback: str) -> str:
    raw_bytes = request.scope.get("raw_path")
    prefix_bytes = prefix.encode("ascii")
    if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes.startswith(prefix_bytes):
        return bytes(raw_bytes).decode("latin-1")[len(prefix) :]
    return fallback


def _parse_runs_param(request: Request) -> list[str]:
    raw = request.query_params.get("runs") or ""
    return [s.strip() for s in raw.split(",") if s.strip()]


def _lookup_batch_path(state: ViewerAppState, run_id: str) -> Path | None:
    with state.lock:
        if run_id in state.batches:
            return state.batches[run_id]
        for path in state.batches.values():
            if path.name == run_id:
                return path
            sanitized_name = re.sub(r"[^A-Za-z0-9_-]", "_", path.name.replace("__", "_"))
            if sanitized_name == run_id:
                return path
            sanitized_parent = re.sub(r"[^A-Za-z0-9_-]", "_", path.parent.name or "run")
            prefixed = re.sub(r"[^A-Za-z0-9_-]", "_", f"{sanitized_parent}-{path.name}".replace("__", "_"))
            if prefixed == run_id:
                return path
    return None


def _resolve_trace_meta_target(state: ViewerAppState, service: TraceService, run_id: str) -> Path | None:
    sync_watched(state)
    found = _lookup_batch_path(state, run_id)
    if found is None and state.online_watch:
        sync_watched(state, force=True)
        found = _lookup_batch_path(state, run_id)
    if found is not None:
        return found

    candidate = service.resolve_run_root(run_id)
    if candidate is None:
        return None
    extra: list[Path] = []
    with state.lock:
        extra.extend(state.batches.values())
    for wr in state.watch_roots:
        extra.extend(state.path_guard.load_contained_registered_paths(wr / "registered_paths.json"))
    if state.path_guard.is_contained_dir(candidate, extra_roots=extra):
        return candidate
    return None


def build_trace_router(service: TraceService, state: ViewerAppState | None = None) -> APIRouter:
    """Build Trace Viewer API routes (all sync `def`; static assets served under `/static/trace/`)."""
    router = APIRouter()

    @router.api_route("/trace/", methods=["GET", "HEAD"])
    def trace_redirect(request: Request) -> RedirectResponse:
        q = request.url.query
        return RedirectResponse(url=f"/trace?{q}" if q else "/trace", status_code=302)

    @router.api_route("/trace", methods=["GET", "HEAD"])
    def trace_index() -> FileResponse:
        return FileResponse(TRACE_STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @router.api_route("/api/trace-runs", methods=["GET", "HEAD"])
    def trace_runs() -> Any:
        runs = service.discover_runs() if service.watch_mode else []
        return sanitize_json_value(
            {
                "watch_mode": service.watch_mode,
                "watch_roots": [str(p) for p in service.watch_roots],
                "readonly": service.readonly,
                "runs": runs,
                "environments": service.summarize_environments(runs),
            }
        )

    @router.api_route("/api/trace-compare", methods=["GET", "HEAD"])
    def trace_compare(request: Request) -> Any:
        run_ids = _parse_runs_param(request)
        baseline = (request.query_params.get("baseline") or "").strip() or None
        return sanitize_json_value(service.compare_runs(run_ids, baseline=baseline))

    @router.api_route("/api/study", methods=["GET", "HEAD"])
    def trace_study(request: Request) -> Any:
        return sanitize_json_value(service.get_study(_parse_runs_param(request)))

    @router.api_route("/api/episodes/{rest:path}", methods=["GET", "HEAD"])
    def trace_episodes(request: Request, rest: str) -> Any:
        raw_rest = _extract_raw_rest(request, "/api/episodes/", rest)
        if not safe_rel_path_check(raw_rest):
            raise HTTPException(400, "Invalid path")

        parts = [p for p in rest.split("/") if p]
        if len(parts) == 1:
            return sanitize_json_value(service.get_episode_detail(parts[0]))
        if len(parts) == 2 and parts[1] == "requests":
            return sanitize_json_value(service.get_episode_requests(parts[0], None))
        if len(parts) == 3 and parts[1] == "requests":
            raw = request.query_params.get("download") == "1"
            payload = service.get_episode_requests(parts[0], parts[2], raw=raw)
            safe_name = safe_download_filename(parts[2], fallback="request.json")
            headers = {"Content-Disposition": f'attachment; filename="{safe_name}"'} if raw else {}
            return JSONResponse(sanitize_json_value(payload), headers=headers)
        if len(parts) == 3 and parts[1] == "records":
            return service.get_episode_record_response(request, parts[0], parts[2])
        raise HTTPException(404, "Not found")

    @router.api_route("/api/artifacts/{rest:path}", methods=["GET", "HEAD"])
    def trace_artifacts(request: Request, rest: str) -> Response:
        raw_rest = _extract_raw_rest(request, "/api/artifacts/", rest)
        if not safe_rel_path_check(raw_rest) or "/" in rest:
            raise HTTPException(400, "Invalid path")
        return service.get_artifact_response(request, rest, _parse_runs_param(request))

    @router.api_route("/media/{rest:path}", methods=["GET", "HEAD"])
    def trace_media(request: Request, rest: str) -> Response:
        raw_rest = _extract_raw_rest(request, "/media/", rest)
        if not safe_rel_path_check(raw_rest):
            raise HTTPException(400, "Invalid path")
        parts = [p for p in rest.split("/") if p]
        if len(parts) != 2:
            raise HTTPException(404, "Not found")
        return service.get_media_response(request, parts[0], parts[1])

    if state is not None:

        @router.api_route("/api/trace-runs/{run_id}/meta", methods=["PATCH", "POST"])
        def patch_trace_run_meta(run_id: str, body: Annotated[dict[str, Any], Body(...)]) -> Any:
            if state.readonly:
                return JSONResponse({"error": "Viewer is running in strict read-only mode"}, status_code=403)
            if not isinstance(body, dict):
                return JSONResponse({"error": "Request body must be a JSON object"}, status_code=400)
            target_path = _resolve_trace_meta_target(state, service, run_id)
            if target_path is None:
                return JSONResponse({"error": "Experiment run not found"}, status_code=404)
            raw_tag = "" if ("tag" in body and body["tag"] is None) else body.get("tag")
            raw_note = "" if ("note" in body and body["note"] is None) else body.get("note")
            try:
                entry = state.catalog.update_metadata(
                    run_id,
                    tag=raw_tag if "tag" in body else None,
                    note=raw_note if "note" in body else None,
                    pinned=body.get("pinned") if "pinned" in body else None,
                    archived_ui=body.get("archived_ui") if "archived_ui" in body else None,
                    target_path=target_path,
                )
            except ValueError as error:
                return JSONResponse({"error": str(error)}, status_code=400)
            except PermissionError as error:
                return JSONResponse({"error": str(error)}, status_code=403)
            invalidate_batch_eval_cache(state, target_path)
            return {"ok": True, "id": run_id, "name": target_path.name, "meta": entry}

    return router
