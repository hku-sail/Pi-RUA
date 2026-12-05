"""Manifest placeholders and stable attempt identities across single-worker, multi-worker, and dynamic_worklist batches."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

from pi_rua.runtime.artifacts.run_reader import RunReader

from .archive import locate_attempt_artifact_root, locate_attempt_atif_source
from .metrics import (
    attempt_requests,
    estimate_cost,
    infer_context_window,
    normalize_pricing,
    normalize_usage,
    summarize_attempts,
)
from .run_store.projector import project_dynamic_run
from .utils import JsonLines, batch_id, read_json, redact
from .worklist import parse_attempt_number, sort_attempt_ids

logger = logging.getLogger(__name__)


def _open_run_reader(session: Path) -> RunReader:
    """Create a RunReader after registering Layer-2 embodied telemetry extractors."""
    try:
        from pi_rua.embodied.presentation import register_embodied_presentation_adapters
    except ImportError:
        pass
    else:
        register_embodied_presentation_adapters()
    return RunReader(session)


def _model_meta(raw_model: Any) -> tuple[dict[str, Any], int | None, dict[str, Any] | None]:
    model = raw_model if isinstance(raw_model, dict) else {"model": raw_model}
    ctx_window = infer_context_window(model.get("model"), model.get("context_window"))
    pricing = normalize_pricing(model.get("pricing"))
    return model, ctx_window, pricing


def _collect_exchange_tools(view: dict[str, Any], key: str, exchange_tools: dict[str, list[str]]) -> None:
    calls_by_id = {c["id"]: c for c in view.get("calls", []) if c.get("id")}
    for batch_item in view.get("batches", []):
        bid = batch_item.get("id")
        if not bid:
            continue
        names = list(batch_item.get("names") or [])
        if not names:
            names = [
                calls_by_id[cid]["name"]
                for cid in batch_item.get("call_ids", [])
                if cid in calls_by_id and calls_by_id[cid].get("name")
            ]
        if names:
            exchange_tools[f"{key}/{bid}"] = names


def _enrich_requests(
    requests: list[dict[str, Any]],
    exchange_tools: dict[str, list[str]],
    pricing: dict[str, Any] | None,
) -> None:
    for request in requests:
        raw_usage = request.get("usage") or {}
        norm_u = normalize_usage(raw_usage)
        elapsed = request.get("elapsed_s")
        request["effective_output_tokens_per_s"] = (
            norm_u["output_tokens"] / elapsed
            if norm_u["output_tokens"] is not None and elapsed and request["complete"]
            else None
        )
        if not request["complete"] and request.get("started_at"):
            request["elapsed_s"] = time.time() - request["started_at"]
        if not request.get("tools"):
            matched_tools = exchange_tools.get(request.get("exchange_id") or "")
            if matched_tools:
                request["tools"] = list(matched_tools)
        inp = norm_u["input_tokens"]
        cached = norm_u["cached_tokens"]
        request["uncached_input_tokens"] = max(0, inp - (cached or 0)) if inp is not None else None
        request["cache_hit_ratio"] = cached / inp if inp and cached is not None else None
        est_cost, saved_cost = estimate_cost(raw_usage, pricing)
        request["estimated_cost_usd"] = est_cost
        request["cache_saved_usd"] = saved_cost

_ATTEMPT_DIR_RE = re.compile(r"^attempt_\d+$")

_JOB_STATE_TO_LOWER: dict[str, str] = {
    "PENDING": "pending",
    "RUNNING": "running",
    "COMPLETED_VALID": "completed",
    "RETRY_WAIT": "retry_wait",
    "EXHAUSTED_INVALID": "completed",
    "BLOCKED": "blocked",
    "INTERRUPTED": "interrupted",
    "NEEDS_REVIEW": "needs_review",
}


def is_dynamic_worklist_run(experiment: dict[str, Any] | None, manifest: dict[str, Any] | None = None) -> bool:
    """Explicit layout check per §8.1: require `scheduler == 'dynamic_worklist'` and `layout_version == 2`."""
    for doc in (experiment, manifest):
        if isinstance(doc, dict) and doc.get("scheduler") == "dynamic_worklist" and doc.get("layout_version") == 2:
            return True
    return False


def _discover_attempt_dirs_numeric(job_root: Path) -> list[Path]:
    if not job_root.is_dir():
        return []
    names = sort_attempt_ids(p.name for p in job_root.iterdir() if p.is_dir() and _ATTEMPT_DIR_RE.match(p.name))
    return [job_root / name for name in names]


def _load_atif_attempt_projection(
    source: Path,
    episode_key: str | None,
    *,
    key_prefix: str,
    run_id: str,
) -> dict[str, Any] | None:
    """Load dashboard metrics, calls, and frame descriptors for an ATIF/Parquet-only attempt."""
    try:
        from traj_store.reader import load_episode_bundle
    except ImportError:
        return None
    try:
        bundle = load_episode_bundle(source, episode_key=episode_key, include_media=False)
    except Exception as exc:
        logger.debug("ATIF attempt load failed for %s (%s): %s", source, episode_key, exc)
        return None

    traj: dict[str, Any] = bundle.trajectory if isinstance(bundle.trajectory, dict) else {}
    raw_extra = traj.get("extra")
    extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
    raw_outcome = extra.get("outcome")
    outcome: dict[str, Any] = raw_outcome if isinstance(raw_outcome, dict) else {}
    scalars: dict[str, Any] = bundle.scalars if isinstance(bundle.scalars, dict) else {}

    events: list[dict[str, Any]] = []
    step_to_exchange: dict[int, str] = {}
    for idx, ex in enumerate(bundle.exchanges):
        ex_id = f"{key_prefix}/{ex.exchange_id or f'exchange_{idx:04d}'}"
        if ex.output_step_id is not None:
            step_to_exchange[int(ex.output_step_id)] = ex_id
        n_http = max(1, int(ex.http_attempts or 1))
        for attempt_idx in range(1, n_http):
            events.append(
                {
                    "event_type": "request_finished",
                    "exchange_id": ex_id,
                    "provider_attempt_id": f"{ex_id}:{attempt_idx}",
                    "status": "error",
                    "error_category": "provider_retry",
                }
            )
        u = ex.usage
        raw_usage: dict[str, Any] = {}
        if u.input_tokens is not None:
            raw_usage["input_tokens"] = u.input_tokens
        if u.output_tokens is not None:
            raw_usage["output_tokens"] = u.output_tokens
        if u.total_tokens is not None:
            raw_usage["total_tokens"] = u.total_tokens
        in_details: dict[str, Any] = {}
        if u.cached_tokens is not None:
            in_details["cached_tokens"] = u.cached_tokens
        if u.cache_write_tokens is not None:
            in_details["cache_write_tokens"] = u.cache_write_tokens
        if in_details:
            raw_usage["input_tokens_details"] = in_details
        if u.reasoning_tokens is not None:
            raw_usage["output_tokens_details"] = {"reasoning_tokens": u.reasoning_tokens}

        raw_status = (ex.status or "completed").strip().lower()
        is_ok_status = raw_status in ("completed", "end_turn", "tool_use", "stop", "ok")
        req_ev: dict[str, Any] = {
            "event_type": "request_finished",
            "exchange_id": ex_id,
            "provider_attempt_id": f"{ex_id}:{n_http}",
            "status": "completed" if is_ok_status else "error",
            "provider_response_id": ex.provider_response_id,
            "raw_usage": raw_usage or None,
        }
        if not is_ok_status:
            req_ev["error_category"] = raw_status or "provider_error"
        if ex.latency_s is not None:
            req_ev["elapsed_s"] = ex.latency_s
        if ex.ttft_ms is not None:
            req_ev["timing"] = {
                "first_content_s": ex.ttft_ms / 1000.0,
                "ttft_ms": ex.ttft_ms,
            }
        events.append(req_ev)
        events.append(
            {
                "event_type": "exchange_finished",
                "exchange_id": ex_id,
                "complete": (not ex.partial) and is_ok_status,
                "error": None if is_ok_status else (raw_status or "provider_error"),
            }
        )

    calls: list[dict[str, Any]] = []
    exchange_tools: dict[str, list[str]] = {}
    for step in traj.get("steps") or []:
        if not isinstance(step, dict):
            continue
        sid = step.get("step_id")
        ex_key = step_to_exchange.get(int(sid)) if isinstance(sid, int) else None
        for tc in step.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("function_name") or "")
            calls.append(
                {
                    "id": str(tc.get("tool_call_id") or ""),
                    "name": name,
                    "arguments": tc.get("arguments") or {},
                    "step": sid,
                }
            )
            if ex_key and name:
                exchange_tools.setdefault(ex_key, []).append(name)

    raw_obs = (
        [o.model_dump(mode="json") for o in bundle.image_observations]
        if bundle.image_observations
        else [o for o in (extra.get("image_observations") or []) if isinstance(o, dict)]
    )
    frames: list[dict[str, Any]] = []
    allowed_media: set[str] = set()
    for obs in raw_obs:
        bid = obs.get("blob_id")
        if not isinstance(bid, str) or not bid:
            continue
        rel = f"{bid}.png"
        allowed_media.add(rel)
        cam = obs.get("camera") or obs.get("camera_name") or obs.get("source_role") or "camera"
        frames.append(
            {
                "path": rel,
                "url": f"/api/runs/{run_id}/media/{quote(rel, safe='/')}",
                "camera": str(cam),
                "label": str(cam),
                "step": obs.get("step_id"),
                "snapshot_id": obs.get("snapshot_id"),
            }
        )

    steps = scalars.get("num_steps")
    if steps is None:
        steps = outcome.get("native_steps")
    tool_count = int(scalars.get("num_tool_calls") or len(calls))
    return {
        "episode_key": bundle.episode_key,
        "events": events,
        "exchange_tools": exchange_tools,
        "calls": calls,
        "frames": frames,
        "allowed_media": sorted(allowed_media),
        "tool_count": tool_count,
        "steps": steps,
        "failure_category": scalars.get("failure_category") or outcome.get("failure_category"),
        "stop_reason": outcome.get("stop_reason"),
        "error": outcome.get("error"),
    }


class BatchReader:
    def __init__(self, root: str | Path, collection: Any = None):
        self.root = Path(root).resolve()
        self.collection = collection
        self.ledgers: dict[str, JsonLines] = {}
        self.sessions: dict[str, RunReader] = {}
        self.workers: dict[str, BatchReader] = {}
        self._atif_cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._atif_attempt_events: dict[tuple[str, str], list[dict[str, Any]]] = {}

    def _apply_atif_attempt_fallback(
        self,
        *,
        att_dir: Path,
        archive_commit: dict[str, Any],
        run_id: str | None,
        job_id: str,
        attempt_id: str,
        is_display: bool,
        row: dict[str, Any],
        att_events: list[dict[str, Any]],
        exchange_tools: dict[str, list[str]],
    ) -> int:
        """Populate events/calls/frames from committed ATIF/Parquet when raw sessions are absent."""
        atif_loc = locate_attempt_atif_source(
            self.root,
            att_dir,
            archive_commit,
            run_id=run_id,
            job_id=job_id,
            attempt_id=attempt_id,
        )
        if atif_loc is None:
            return 0
        atif_src, atif_ep_key = atif_loc
        key = f"{job_id}/{attempt_id}/atif"
        rid = batch_id(self.root / key)
        atif_out = (
            (archive_commit.get("outputs") or {}).get("atif")
            if isinstance(archive_commit.get("outputs"), dict)
            else {}
        )
        sig = f"{atif_src}|{atif_ep_key or ''}|{(atif_out or {}).get('manifest_sha256') or ''}"
        cache_key = (job_id, attempt_id, sig)
        proj = self._atif_cache.get(cache_key)
        if proj is None:
            proj = _load_atif_attempt_projection(
                atif_src,
                atif_ep_key,
                key_prefix=key,
                run_id=rid,
            )
            if proj is not None:
                for old_key in [
                    k for k in self._atif_cache if k[0] == job_id and k[1] == attempt_id and k != cache_key
                ]:
                    self._atif_cache.pop(old_key, None)
                self._atif_cache[cache_key] = proj
        if proj is None:
            return 0
        self._atif_attempt_events[(job_id, attempt_id)] = list(proj["events"])
        att_events.extend(proj["events"])
        for ex_k, ex_tools in proj["exchange_tools"].items():
            exchange_tools.setdefault(ex_k, []).extend(ex_tools)
        if self.collection is not None and hasattr(self.collection, "register_atif_source"):
            self.collection.register_atif_source(
                rid,
                atif_src,
                proj["episode_key"],
                allowed_media=proj["allowed_media"],
            )
        if is_display:
            row.update(
                calls=proj["calls"],
                frames=proj["frames"],
                steps=proj["steps"] if proj["steps"] is not None else row["steps"],
                run_id=rid,
            )
            for field_name in ("failure_category", "stop_reason", "error"):
                if proj.get(field_name) is not None:
                    row[field_name] = proj[field_name]
        return int(proj["tool_count"])

    def _refresh_dynamic_worklist(
        self,
        experiment: dict[str, Any],
        manifest: dict[str, Any],
    ) -> dict[str, Any]:
        """First-class reader for `scheduler == 'dynamic_worklist'` (layout_version == 2) runs (§8.1)."""
        snapshot = project_dynamic_run(
            self.root,
            manifest=manifest,
            liveness="local_host",
            trust_consistent_views=True,
        )
        state_doc = snapshot.to_worklist_state_dict()
        reconstructed = snapshot.source != "consistent_views"

        task_map = {t["id"]: t for t in manifest.get("tasks", [])}
        jobs_state_map = state_doc.get("jobs") or {}
        wc = manifest.get("worklist_config") or {}
        required_outputs = tuple(wc.get("required_archive_outputs") or ["raw"])
        raw_model = (experiment or {}).get("model") or manifest.get("model") or {}
        model, ctx_window, pricing = _model_meta(raw_model)

        rows: list[dict[str, Any]] = []
        all_events: list[dict[str, Any]] = []
        total_exec_s = 0.0
        total_backoff_s = 0.0
        total_archive_s = 0.0
        earliest_start: float | None = None
        latest_end: float | None = None

        for number, job in enumerate(manifest.get("jobs", [])):
            jid = job["id"]
            jview = jobs_state_map.get(jid) or {}
            job_state = str(jview.get("state") or "PENDING")
            selected_aid = jview.get("selected_attempt_id")
            att_dirs = _discover_attempt_dirs_numeric(self.root / "episodes" / jid)

            # Display attempt: selected_attempt_id if valid; otherwise latest numerically sorted attempt
            display_aid = selected_aid if selected_aid else (att_dirs[-1].name if att_dirs else None)
            row: dict[str, Any] = dict(
                index=number,
                job_id=jid,
                experiment_run_id=manifest.get("run_id"),
                task=job["task"],
                raw_task_id=job.get("raw_task_id", job["task"]),
                suite=job.get("suite"),
                repeat=job.get("repeat", 0),
                seed=job.get("seed", task_map.get(job["task"], {}).get("seed", 0)),
                job_state=job_state,
                state=_JOB_STATE_TO_LOWER.get(job_state, "pending"),
                selected_attempt=selected_aid,
                active_attempt=jview.get("active_attempt_id"),
                reserved_attempts=int(jview.get("reserved_attempts", len(att_dirs))),
                attempt_limit=jview.get("attempt_limit"),
                block_reason=jview.get("block_reason"),
                review_reason=jview.get("review_reason"),
                retry_until_utc=jview.get("retry_until_utc"),
                requests=[],
                calls=[],
                frames=[],
                telemetry=[],
                steps=None,
                max_steps=job.get("max_steps") or task_map.get(job["task"], {}).get("max_steps"),
                elapsed_s=None,
                success=None,
                accepted=None,
                classification=None,
                archive_pending=0,
                warnings=[],
                attempts=[],
            )
            if reconstructed:
                row["warnings"].append("Derived view stale or mismatched; reconstructed from authoritative disk facts")

            job_events: list[dict[str, Any]] = []
            exchange_tools: dict[str, list[str]] = {}
            tool_count = 0

            for att_dir in att_dirs:
                aid = att_dir.name
                status = read_json(att_dir / "status.json")
                outcome = read_json(att_dir / "outcome.json")
                archive_commit = read_json(att_dir / "archive_commit.json")
                raw_dec = outcome.get("decision")
                dec: dict[str, Any] = raw_dec if isinstance(raw_dec, dict) else {}

                att_elapsed = outcome.get("elapsed_s", status.get("elapsed_s"))
                if isinstance(att_elapsed, (int, float)):
                    total_exec_s += float(att_elapsed)
                att_backoff = outcome.get("sampled_backoff_s")
                if isinstance(att_backoff, (int, float)):
                    total_backoff_s += float(att_backoff)
                att_arch_s = status.get("archive_s")
                if isinstance(att_arch_s, (int, float)):
                    total_archive_s += float(att_arch_s)

                t_start = status.get("started_at") or status.get("reserved_at")
                if isinstance(t_start, (int, float)):
                    earliest_start = t_start if earliest_start is None else min(earliest_start, float(t_start))
                t_hb = status.get("heartbeat")
                if isinstance(t_hb, (int, float)):
                    latest_end = t_hb if latest_end is None else max(latest_end, float(t_hb))

                arch_states: dict[str, str] = {}
                for o in required_outputs:
                    ac_out = (archive_commit.get("outputs") or {}).get(o) if isinstance(archive_commit.get("outputs"), dict) else None
                    if isinstance(ac_out, dict) and ac_out.get("state"):
                        arch_states[o] = str(ac_out["state"])
                    else:
                        arch_states[o] = str((status.get("archive_states") or {}).get(o, "pending"))

                att_state = outcome.get("attempt_state") or status.get("state")
                att_cls = dec.get("classification") or status.get("classification")
                if (att_state in ("finished", "interrupted", "uncertain") or bool(dec)) and any(
                    arch_states.get(o, "pending") != "committed" for o in required_outputs
                ):
                    row["archive_pending"] += 1

                art_root = locate_attempt_artifact_root(att_dir, status=status, archive_commit=archive_commit)
                sessions = (
                    sorted(p for p in (art_root / "runs").glob("*") if p.is_dir())
                    if (art_root is not None and (art_root / "runs").is_dir())
                    else []
                )

                att_events: list[dict[str, Any]] = []
                for session in sessions:
                    key = f"{jid}/{aid}/{session.name}"
                    rid = batch_id(self.root / key)
                    if key not in self.sessions or self.sessions[key].root != session.resolve():
                        self.sessions[key] = _open_run_reader(session)
                        self.ledgers[key] = JsonLines(session / "model_metrics.jsonl")
                    reader = self.sessions[key]
                    ledger = self.ledgers[key]
                    ledger.refresh()
                    att_events.extend(
                        [
                            {
                                **e,
                                "exchange_id": f"{key}/{e.get('exchange_id', '')}",
                                "provider_attempt_id": f"{key}/{e.get('provider_attempt_id', '')}",
                            }
                            for e in ledger.records
                        ]
                    )
                    if ledger.errors:
                        row["warnings"].append(f"{aid}: {ledger.errors} damaged ledger lines skipped")
                    if self.collection:
                        self.collection.readers[rid] = reader
                        view = self.collection.state(rid)
                    else:
                        view = reader.refresh()
                    _collect_exchange_tools(view, key, exchange_tools)
                    calls_val = view.get("calls")
                    total_calls_val = view.get("total_calls")
                    tool_count += (
                        int(total_calls_val)
                        if isinstance(total_calls_val, int)
                        else (len(calls_val) if isinstance(calls_val, list) else 0)
                    )
                    if aid == display_aid:
                        row.update(
                            calls=view.get("calls", []),
                            frames=view.get("frames", []),
                            telemetry=view.get("telemetry", []),
                            steps=view.get("steps"),
                            started_at=view.get("started_at"),
                            run_id=rid,
                        )
                        result = read_json(session / "result.json")
                        native_out = read_json(session / "native_outcome.json")
                        row.update(steps=native_out.get("native_steps", row["steps"]))
                        row.update({k: result.get(k) for k in ("failure_category", "stop_reason", "error") if result.get(k) is not None})

                if not sessions:
                    tool_count += self._apply_atif_attempt_fallback(
                        att_dir=att_dir,
                        archive_commit=archive_commit,
                        run_id=manifest.get("run_id"),
                        job_id=jid,
                        attempt_id=aid,
                        is_display=(aid == display_aid),
                        row=row,
                        att_events=att_events,
                        exchange_tools=exchange_tools,
                    )

                item = {
                    "id": aid,
                    "attempt_number": parse_attempt_number(aid),
                    "slot_id": outcome.get("slot_id") or status.get("slot_id"),
                    "run_generation": outcome.get("run_generation") or status.get("run_generation"),
                    "selected": aid == selected_aid,
                    "state": att_state,
                    "classification": att_cls,
                    "retry_permission": dec.get("retry_permission") or status.get("retry_permission"),
                    "failure_code": dec.get("failure_code") or status.get("failure_code"),
                    "archive_states": arch_states,
                    "elapsed_s": att_elapsed,
                    "metrics": summarize_attempts(att_events, context_window=ctx_window, pricing=pricing),
                }
                row["attempts"].append(item)
                # Usage accumulates across ALL attempts (§1.2 Invariant 5, §8.1)
                job_events.extend(att_events)

                if aid == display_aid:
                    row.update(
                        exit_code=outcome.get("exit_code", status.get("exit_code")),
                        elapsed_s=att_elapsed,
                        heartbeat=status.get("heartbeat"),
                        deployment_s=outcome.get("deployment_s", status.get("deployment_s")),
                        archive_s=status.get("archive_s"),
                    )
                    if job_state == "RUNNING" and status.get("started_at"):
                        row["elapsed_s"] = time.time() - float(status["started_at"])
                    # Enforce §8.1 scoring semantics:
                    # - COMPLETED_VALID: use selected attempt's success/task_failure ONLY
                    # - EXHAUSTED_INVALID: terminal invalid
                    # - RETRY_WAIT / BLOCKED / INTERRUPTED / NEEDS_REVIEW / RUNNING / PENDING:
                    #   NEVER overwrite into terminal classification='invalid' or accepted=False!
                    if job_state == "COMPLETED_VALID":
                        row["classification"] = att_cls
                        row["accepted"] = True
                        row["success"] = att_cls == "success"
                    elif job_state == "EXHAUSTED_INVALID":
                        row["classification"] = "invalid"
                        row["accepted"] = False
                        row["success"] = None
                    else:
                        row["classification"] = None
                        row["accepted"] = None
                        row["success"] = None
                    row["error"] = (
                        row.get("error")
                        or dec.get("failure_code")
                        or row.get("block_reason")
                        or row.get("review_reason")
                        or status.get("error")
                    )

            requests, _ = attempt_requests(job_events)
            _enrich_requests(requests, exchange_tools, pricing)
            row.update(
                requests=requests,
                metrics=summarize_attempts(job_events, context_window=ctx_window, pricing=pricing),
                tool_calls=tool_count,
            )
            rows.append(row)
            all_events.extend(job_events)

        baseline = (experiment or {}).get("baseline") or manifest.get("baseline") or {}
        run_state = str(state_doc.get("run_state") or "prepared")
        now_ts = time.time()
        if run_state in ("running", "draining") and earliest_start is not None:
            wall_s: float | None = max(0.0, now_ts - earliest_start)
        elif earliest_start is not None and latest_end is not None and latest_end >= earliest_start:
            wall_s = latest_end - earliest_start
        else:
            wall_s = None

        return redact(
            dict(
                batch_id=batch_id(self.root),
                batch_name=self.root.name,
                run_id=manifest.get("run_id"),
                scheduler="dynamic_worklist",
                layout_version=2,
                run_generation=state_doc.get("run_generation"),
                revision=state_doc.get("revision"),
                reconstructed_from_facts=reconstructed,
                updated_at=now_ts,
                model=model.get("model"),
                provider=model.get("provider_profile"),
                endpoint_host=urlsplit(model.get("provider_url", "")).hostname,
                baseline=baseline.get("name") if isinstance(baseline, dict) else baseline,
                context_window=ctx_window,
                pricing=pricing,
                runs=rows,
                state=run_state,
                completed_with_invalid=bool(state_doc.get("completed_with_invalid", False)),
                dispatch_blocked=bool(state_doc.get("dispatch_blocked", False)),
                block_reason=state_doc.get("block_reason"),
                counts=state_doc.get("counts") or {},
                slots=state_doc.get("slots") or {},
                timing={
                    "execution_s": round(total_exec_s, 3),
                    "backoff_s": round(total_backoff_s, 3),
                    "archive_s": round(total_archive_s, 3),
                    "wall_s": round(wall_s, 3) if wall_s is not None else None,
                },
                dispatcher_status=run_state,
                client_concurrency=(experiment or manifest).get("concurrency") or (wc.get("concurrency") or 1),
                requested_concurrency=(experiment or manifest).get("requested_concurrency") or wc.get("requested_concurrency"),
                metrics=summarize_attempts(all_events, context_window=ctx_window, pricing=pricing),
            )
        )

    def _refresh_multi_worker(self, experiment: dict[str, Any]) -> dict[str, Any]:
        rows = []
        all_events = []
        worker_states = []
        for worker in experiment.get("workers", []):
            wdir = Path(worker["directory"])
            if not wdir.is_dir():
                wdir = self.root / Path(worker["directory"]).name
            key = str(wdir.resolve())
            if key not in self.workers:
                self.workers[key] = BatchReader(wdir, self.collection)
            sub = self.workers[key]
            sub_state = sub.refresh()
            worker_states.append(sub_state.get("state", "prepared"))
            for r in sub_state.get("runs", []):
                row = dict(r, index=len(rows), worker_dir=wdir.name)
                rows.append(row)
            for lkey, ledger in sub.ledgers.items():
                all_events.extend(
                    [
                        {
                            **e,
                            "exchange_id": f"{wdir.name}/{lkey}/{e.get('exchange_id', '')}",
                            "provider_attempt_id": f"{wdir.name}/{lkey}/{e.get('provider_attempt_id', '')}",
                        }
                        for e in ledger.records
                    ]
                )
            for (ajid, aaid), aevents in getattr(sub, "_atif_attempt_events", {}).items():
                all_events.extend(
                    [
                        {
                            **e,
                            "exchange_id": f"{wdir.name}/{ajid}/{aaid}/{e.get('exchange_id', '')}",
                            "provider_attempt_id": f"{wdir.name}/{ajid}/{aaid}/{e.get('provider_attempt_id', '')}",
                        }
                        for e in aevents
                    ]
                )
        finished = (self.root / "exit_codes.json").is_file()
        any_running = any(r.get("state") in ("running", "deploying", "archiving") for r in rows)
        any_done = any(r.get("state") == "completed" for r in rows)
        if finished:
            state = "finished"
        elif any_running or any_done or any(s == "running" for s in worker_states):
            state = "running"
        else:
            state = "prepared"

        model, ctx_window, pricing = _model_meta(experiment.get("model", {}))
        baseline = experiment.get("baseline", {})
        return redact(
            dict(
                batch_id=batch_id(self.root),
                batch_name=self.root.name,
                updated_at=time.time(),
                model=model.get("model"),
                provider=model.get("provider_profile"),
                endpoint_host=urlsplit(model.get("provider_url", "")).hostname,
                baseline=baseline.get("name") if isinstance(baseline, dict) else baseline,
                context_window=ctx_window,
                pricing=pricing,
                runs=rows,
                state=state,
                dispatcher_status="unknown",
                client_concurrency=experiment.get("concurrency", len(experiment.get("workers", []))),
                metrics=summarize_attempts(all_events, context_window=ctx_window, pricing=pricing),
            )
        )

    def refresh(self) -> dict[str, Any]:
        experiment = read_json(self.root / "experiment.json")
        manifest = read_json(self.root / "manifest.json")

        # 1. Explicit dynamic_worklist v2 layout (§8.1)
        if is_dynamic_worklist_run(experiment, manifest):
            if not manifest or "jobs" not in manifest:
                raise ValueError("Dynamic worklist manifest with jobs is missing or currently being written")
            return self._refresh_dynamic_worklist(experiment, manifest)

        # 2. Legacy multi-worker static layout (preserved untouched)
        if experiment and isinstance(experiment.get("workers"), list):
            return self._refresh_multi_worker(experiment)

        # 3. Legacy single-worker layout (preserved untouched)
        if not manifest or "jobs" not in manifest:
            raise ValueError("Batch manifest with jobs is missing or currently being written")
        model, ctx_window, pricing = _model_meta(manifest.get("model", {}))
        index = read_json(self.root / "live_index.json")
        task_map = {t["id"]: t for t in manifest.get("tasks", [])}
        rows, all_events = [], []
        for number, job in enumerate(manifest.get("jobs", [])):
            attempts = sorted((self.root / "episodes" / job["id"]).glob("attempt_*"))
            row: dict[str, Any] = dict(
                index=number,
                task=job["task"],
                suite=job.get("suite"),
                repeat=job.get("repeat", 0),
                seed=job.get("seed", task_map.get(job["task"], {}).get("seed", 0)),
                state="pending",
                requests=[],
                calls=[],
                frames=[],
                telemetry=[],
                steps=None,
                max_steps=task_map.get(job["task"], {}).get("max_steps"),
                elapsed_s=None,
                success=None,
                accepted=None,
                warnings=[],
                attempts=[],
            )
            job_events = []
            exchange_tools: dict[str, list[str]] = {}
            tool_count = 0
            for attempt in attempts:
                status = read_json(attempt / "status.json")
                archived = attempt / "artifacts"
                root = archived if status.get("archived") else Path(status.get("scratch") or archived)
                sessions = sorted((root / "runs").glob("*")) if (root / "runs").is_dir() else []
                sessions = [p for p in sessions if p.is_dir()]
                item: dict[str, Any] = {
                    "id": attempt.name,
                    "selected": attempt == attempts[-1],
                    "state": status.get("state"),
                    "classification": status.get("classification"),
                }
                events = []
                for session in sessions:
                    key = f'{job["id"]}/{attempt.name}/{session.name}'
                    rid = batch_id(self.root / key)
                    if key not in self.sessions or self.sessions[key].root != session.resolve():
                        self.sessions[key] = _open_run_reader(session)
                        self.ledgers[key] = JsonLines(session / "model_metrics.jsonl")
                    reader = self.sessions[key]
                    ledger = self.ledgers[key]
                    ledger.refresh()
                    events.extend(
                        [
                            {
                                **e,
                                "exchange_id": key + "/" + e.get("exchange_id", ""),
                                "provider_attempt_id": key + "/" + e.get("provider_attempt_id", ""),
                            }
                            for e in ledger.records
                        ]
                    )
                    if ledger.errors:
                        row["warnings"].append(f"{attempt.name}: {ledger.errors} damaged ledger lines skipped")
                    if self.collection:
                        self.collection.readers[rid] = reader
                        view = self.collection.state(rid)
                    else:
                        view = reader.refresh()
                    _collect_exchange_tools(view, key, exchange_tools)
                    calls_val = view.get("calls")
                    total_calls_val = view.get("total_calls")
                    tool_count += (
                        int(total_calls_val)
                        if isinstance(total_calls_val, int)
                        else (len(calls_val) if isinstance(calls_val, list) else 0)
                    )
                    if attempt == attempts[-1]:
                        row.update(
                            calls=view.get("calls", []),
                            frames=view.get("frames", []),
                            telemetry=view.get("telemetry", []),
                            steps=view.get("steps"),
                            started_at=view.get("started_at"),
                            run_id=rid,
                        )
                        result = read_json(session / "result.json")
                        outcome = read_json(session / "native_outcome.json")
                        row.update(steps=outcome.get("native_steps", row["steps"]))
                        row.update({k: result.get(k) for k in ("failure_category", "stop_reason", "error")})
                if not sessions:
                    tool_count += self._apply_atif_attempt_fallback(
                        att_dir=attempt,
                        archive_commit=read_json(attempt / "archive_commit.json"),
                        run_id=manifest.get("run_id"),
                        job_id=job["id"],
                        attempt_id=attempt.name,
                        is_display=(attempt == attempts[-1]),
                        row=row,
                        att_events=events,
                        exchange_tools=exchange_tools,
                    )
                item["metrics"] = summarize_attempts(events, context_window=ctx_window, pricing=pricing)
                row["attempts"].append(item)
                job_events.extend(events)
                if attempt == attempts[-1]:
                    native = status.get("native_result") or {}
                    row.update(
                        state=status.get("state", "pending"),
                        success=native.get("task_success"),
                        accepted=native.get("accepted"),
                        classification=status.get("classification"),
                        exit_code=status.get("exit_code"),
                        elapsed_s=status.get("elapsed_s"),
                        selected_attempt=attempt.name,
                        heartbeat=status.get("heartbeat"),
                        deployment_s=status.get("deployment_s"),
                        archive_s=status.get("archive_s"),
                    )
                    if row["state"] in ("running", "deploying", "archiving"):
                        row["elapsed_s"] = time.time() - status.get("started_at", time.time())
                    row["error"] = row.get("error") or status.get("error") or status.get("result_error")
                    if status.get("classification") == "invalid":
                        row["accepted"] = False
            requests, _ = attempt_requests(job_events)
            _enrich_requests(requests, exchange_tools, pricing)
            row.update(
                requests=requests,
                metrics=summarize_attempts(job_events, context_window=ctx_window, pricing=pricing),
                tool_calls=tool_count,
            )
            rows.append(row)
            all_events.extend(job_events)
        return redact(
            dict(
                batch_id=batch_id(self.root),
                batch_name=self.root.name,
                updated_at=time.time(),
                model=model.get("model"),
                provider=model.get("provider_profile"),
                endpoint_host=urlsplit(model.get("provider_url", "")).hostname,
                baseline=manifest.get("baseline", {}).get("name"),
                context_window=ctx_window,
                pricing=pricing,
                runs=rows,
                state=index.get("state", "prepared"),
                dispatcher_status="unknown",
                client_concurrency=1,
                metrics=summarize_attempts(all_events, context_window=ctx_window, pricing=pricing),
            )
        )
