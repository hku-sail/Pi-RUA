"""Shared synchronization, batch resolution, and cached evaluation helpers for Viewer routers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from exp_runner.batch import BatchReader
from exp_runner.metrics import summarize
from exp_runner.utils import batch_id, read_json
from fastapi import HTTPException

from ..catalog import (
    ACTIVE_STATES,
    _describe_run,
    _discover_watched_run_dirs,
    _is_batch_dir,
    _project_verified,
    _quick_batch_status,
    _verified_plan,
    enrich_batch_card,
)
from ..state import ViewerAppState


def _prune_media_for_removed_paths(state: ViewerAppState, removed_paths: list[Path]) -> None:
    if not removed_paths:
        return
    keep: set[str] = set()
    for rid, root in state.media_pool.known_run_roots().items():
        if not any(root == rp or root.is_relative_to(rp) for rp in removed_paths):
            keep.add(rid)
    for rid in state.media_pool.active_reader_ids():
        if rid in keep:
            continue
        reader = state.media_pool.get_reader(rid)
        if reader is None:
            continue
        if not any(reader.root == rp or reader.root.is_relative_to(rp) for rp in removed_paths):
            keep.add(rid)
    for rid, (src, _, _) in list(state.media_pool.atif_sources.items()):
        if not any(src == rp or src.is_relative_to(rp) for rp in removed_paths):
            keep.add(rid)
    state.media_pool.prune_except(keep)


def sync_watched(state: ViewerAppState, *, force: bool = False) -> None:
    """Sync watched batch directories, pruning removed entries from readers & caches."""
    if not state.online_watch:
        return
    now = time.monotonic()
    if not force and (now - state.last_watch_scan) < 1.5:
        return
    with state.lock:
        now = time.monotonic()
        if not force and (now - state.last_watch_scan) < 1.5:
            return
        state.last_watch_scan = now
        discovered = _discover_watched_run_dirs(
            state.watch_roots,
            allowed_roots=state.path_guard.allowed_roots,
        )
        discovered_ids: set[str] = set()
        changed = False
        for path in discovered:
            bid = batch_id(path)
            discovered_ids.add(bid)
            if bid not in state.batches:
                state.batches[bid] = path
                state.live[bid] = BatchReader(path, state.media_pool)
                state.registered[path] = bid
                changed = True

        stale_bids = [
            bid
            for bid, p in list(state.batches.items())
            if bid not in state.explicit_ids and (bid not in discovered_ids or not _is_batch_dir(p))
        ]
        removed_paths: list[Path] = []
        for bid in stale_bids:
            old_path = state.batches.pop(bid, None)
            state.live.pop(bid, None)
            state.eval_cache.pop(bid)
            state.eval_cache.pop(bid + "-raw")
            if old_path is not None:
                state.registered.pop(old_path, None)
                removed_paths.append(old_path)
            changed = True

        if removed_paths:
            _prune_media_for_removed_paths(state, removed_paths)
        if changed:
            state.catalog.invalidate_scan_cache()
            # Re-evaluate any cached batch that might reference verified retry audits.
            for bid, p in list(state.batches.items()):
                if (p / "verified_results.json").is_file():
                    state.eval_cache.pop(bid)
                    state.eval_cache.pop(bid + "-raw")


def resolve_registered_bid(state: ViewerAppState, raw_bid: str) -> tuple[str, bool]:
    sync_watched(state)
    is_raw = raw_bid.endswith("-raw")
    base_bid = raw_bid.removesuffix("-raw") if is_raw else raw_bid
    if base_bid not in state.batches:
        raise HTTPException(404, "Unknown registered batch")
    if is_raw and not _verified_plan(state.batches[base_bid], state.registered):
        raise HTTPException(404, "Unknown registered batch")
    return base_bid, is_raw


def refresh_batch(state: ViewerAppState, bid: str) -> dict[str, Any]:
    payload = state.live[bid].refresh()
    is_dynamic = payload.get("scheduler") == "dynamic_worklist"
    meta_map = state.catalog.load_metadata()
    m_entry = meta_map.get(state.batches[bid].name) or {}
    return dict(
        payload,
        online_watch=state.online_watch,
        watch_roots=[str(p) for p in state.watch_roots],
        control_mode=state.control_mode,
        tag=m_entry.get("tag") or "",
        note=m_entry.get("note") or "",
        pinned=bool(m_entry.get("pinned", False)),
        archived_ui=bool(m_entry.get("archived_ui", False)),
        runs=[_describe_run(row, state.batches[bid], state.media_pool, is_dynamic=is_dynamic) for row in payload["runs"]],
    )


def _eval_cache_stamp(
    path: Path,
    plan: dict[Path, tuple[Path, Path, Path, dict[str, Any]]],
    *,
    include_plan: bool,
) -> tuple[bool, tuple[Any, ...], str, float]:
    """Compute (is_active, stamp, main_state, main_mtime) covering main + referenced retry batches."""
    q_state, q_mtime = _quick_batch_status(path)
    is_active = q_state in ACTIVE_STATES
    parts: list[Any] = [(str(path), q_state, q_mtime)]
    if include_plan and plan:
        retry_sources = sorted({entry[0] for entry in plan.values() if entry[0] != path})
        for src in retry_sources:
            r_state, r_mtime = _quick_batch_status(src)
            if r_state in ACTIVE_STATES:
                is_active = True
            parts.append((str(src), r_state, r_mtime))
        selected_mtimes: list[tuple[str, float]] = []
        for _orig, (src, selected, traj, _item) in sorted(plan.items(), key=lambda kv: str(kv[0])):
            if src == path:
                continue
            sel_mtime = 0.0
            for f in (
                selected,
                traj,
                traj.parent / "native_outcome.json",
                traj.parent / "model_metrics.jsonl",
                traj.parent / "result.json",
            ):
                try:
                    if f.is_file():
                        sel_mtime = max(sel_mtime, f.stat().st_mtime)
                except OSError:
                    pass
            selected_mtimes.append((str(selected), sel_mtime))
        if selected_mtimes:
            parts.append(tuple(selected_mtimes))
    return is_active, tuple(parts), q_state, q_mtime


def _cached_payload_for(
    state: ViewerAppState,
    cache_key: str,
    stamp: tuple[Any, ...],
    *,
    is_live: bool,
) -> dict[str, Any] | None:
    if is_live:
        return None
    cached = state.eval_cache.get(cache_key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    return None


def list_batches_data(state: ViewerAppState) -> list[dict[str, Any]]:
    """Return enriched Hub batch cards (0 log globbing, O(1) has_logs)."""
    sync_watched(state)
    with state.lock:
        meta_map = state.catalog.load_metadata()
        items: list[dict[str, Any]] = []
        originals: list[dict[str, Any]] = []
        for bid, p in state.batches.items():
            manifest = read_json(p / "manifest.json")
            experiment = read_json(p / "experiment.json")
            model = manifest.get("model") or experiment.get("model")
            model_name = model.get("model") if isinstance(model, dict) else model
            plan = _verified_plan(p, state.registered)
            is_live, stamp, q_state, mtime = _eval_cache_stamp(p, plan, include_plan=bool(plan))
            base_item = {
                "id": bid,
                "name": p.name,
                "model": model_name,
                "state": q_state,
                "live": is_live,
                "source": "explicit" if bid in state.explicit_ids else "watched",
                "updated_at": mtime,
            }
            cached_payload = _cached_payload_for(state, bid, stamp, is_live=is_live)
            items.append(
                enrich_batch_card(base_item, p, manifest, experiment, meta_map, cached_payload=cached_payload)
            )
            if plan:
                raw_is_live = q_state in ACTIVE_STATES
                raw_stamp: tuple[Any, ...] = ((str(p), q_state, mtime),)
                raw_base = dict(
                    base_item,
                    id=bid + "-raw",
                    name=p.name + " (Original)",
                    is_original=True,
                    live=raw_is_live,
                )
                raw_cached = _cached_payload_for(state, bid + "-raw", raw_stamp, is_live=raw_is_live)
                originals.append(
                    enrich_batch_card(
                        raw_base,
                        p,
                        manifest,
                        experiment,
                        meta_map,
                        cached_payload=raw_cached,
                        include_verified=False,
                    )
                )

        if state.online_watch:
            explicit_rank = {bid: idx for idx, bid in enumerate(state.explicit_order)}
            items.sort(
                key=lambda it: (
                    0 if it["live"] else (1 if it.get("pinned") else (2 if it["id"] in explicit_rank else 3)),
                    explicit_rank.get(it["id"], 0)
                    if (not it["live"] and not it.get("pinned") and it["id"] in explicit_rank)
                    else -it["updated_at"],
                )
            )
        return items + originals


def _waiting_watch_payload(state: ViewerAppState) -> dict[str, Any]:
    return {
        "batch_id": "",
        "batch_name": "Watching work_dirs",
        "updated_at": time.time(),
        "model": None,
        "provider": None,
        "endpoint_host": None,
        "baseline": None,
        "context_window": None,
        "pricing": None,
        "runs": [],
        "state": "waiting",
        "dispatcher_status": "unknown",
        "client_concurrency": 0,
        "online_watch": True,
        "control_mode": state.control_mode,
        "watch_roots": [str(p) for p in state.watch_roots],
        "metrics": summarize([]),
    }


def _overlay_fresh_meta(state: ViewerAppState, path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    m_entry = state.catalog.load_metadata().get(path.name) or {}
    tag = m_entry.get("tag") or ""
    note = m_entry.get("note") or ""
    pinned = bool(m_entry.get("pinned", False))
    archived_ui = bool(m_entry.get("archived_ui", False))
    if (
        payload.get("tag") == tag
        and payload.get("note") == note
        and payload.get("pinned") == pinned
        and payload.get("archived_ui") == archived_ui
    ):
        return payload
    return dict(payload, tag=tag, note=note, pinned=pinned, archived_ui=archived_ui)


def _select_batch_id(state: ViewerAppState, requested_batch_id: str | None) -> str:
    if requested_batch_id:
        return requested_batch_id
    if state.online_watch:
        listed = list_batches_data(state)
        return listed[0]["id"] if listed else next(iter(state.batches))
    return next(iter(state.batches))


def evaluate_batch(state: ViewerAppState, requested_batch_id: str | None = None) -> dict[str, Any]:
    """Return evaluation payload with active eval_cache read hits for non-active batches."""
    sync_watched(state)
    with state.lock:
        if not state.batches:
            if state.online_watch:
                return _waiting_watch_payload(state)
            raise HTTPException(404, "No registered batch")

        selected = _select_batch_id(state, requested_batch_id)
        raw = selected.endswith("-raw")
        base_bid = selected.removesuffix("-raw") if raw else selected
        if base_bid not in state.batches:
            raise HTTPException(404, "Unknown registered batch")

        path = state.batches[base_bid]
        plan = _verified_plan(path, state.registered)
        if raw and not plan:
            raise HTTPException(404, "Unknown registered batch")

        is_active, stamp, _q_state, _q_mtime = _eval_cache_stamp(
            path,
            plan,
            include_plan=(not raw and bool(plan)),
        )
        cache_key = base_bid + "-raw" if raw else base_bid
        if not is_active:
            cached = state.eval_cache.get(cache_key)
            if cached is not None and cached[0] == stamp:
                return _overlay_fresh_meta(state, path, cached[1])

        try:
            payload = refresh_batch(state, base_bid)
            if raw:
                result = dict(payload, batch_id=base_bid + "-raw")
            elif plan:
                result = _project_verified(
                    payload,
                    path,
                    plan,
                    state.registered,
                    lambda bid: refresh_batch(state, bid),
                    state.media_pool,
                )
            else:
                result = payload
            if not is_active:
                state.eval_cache.put(cache_key, (stamp, result))
            return result
        except ValueError as error:
            raise HTTPException(503, str(error)) from error


def invalidate_batch_eval_cache(state: ViewerAppState, target_path: Path) -> None:
    """Invalidate eval_cache entries corresponding to `target_path` after a metadata mutation."""
    with state.lock:
        bid = state.registered.get(target_path) or batch_id(target_path)
        state.eval_cache.pop(bid)
        state.eval_cache.pop(bid + "-raw")
