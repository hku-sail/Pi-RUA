"""Stage 1: Session artifact discovery, canonical identity resolution, and 5-class outcome parity."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from traj_store.alignment import InternalToolResultSpec
from traj_store.config import (
    TRAJ_STORE_FORMAT_VERSION,
    make_episode_file_key,
    make_episode_key,
    utc_now_iso,
)
from traj_store.ingest.stages.contracts import (
    ExchangeTiming,
    IngestOptions,
    OutcomeClassification,
    SessionArtifacts,
    Stage1Artifacts,
    as_dict,
    extract_timing_from_dict,
    resolve_agent_name,
    safe_resolve_session_relpath,
)
from traj_store.models import EpisodeCalibrationPrecision

VALID_CLASSIFICATIONS: frozenset[str] = frozenset({"success", "task_failure"})
NON_ACCEPTED_CLASSIFICATIONS: frozenset[str] = frozenset(
    {"invalid", "interrupted", "needs_review"}
)
ALL_CLASSIFICATIONS: frozenset[str] = VALID_CLASSIFICATIONS | NON_ACCEPTED_CLASSIFICATIONS

_FALLBACK_CONFLICTING_ACCEPTED_CATEGORIES: frozenset[str] = frozenset(
    {
        # AUTH_FAILURE_CATEGORIES
        "auth_error",
        "authentication_error",
        "permission_error",
        "invalid_api_key",
        "unauthorized",
        "forbidden",
        "quota_exceeded",
        "provider_auth_or_config",
        # CONFIG_FAILURE_CATEGORIES
        "config_error",
        "invalid_config",
        "validation_error",
        "task_config_error",
        "harness_config_error",
        # TRUSTED_RETRYABLE_RESULT_CATEGORIES
        "provider_transport",
        "rate_limit",
        "provider_rate_limit",
        "provider_timeout",
        "env_transient",
        "service_transient",
        "connection_error",
        # Direct conflicting categories
        "agent_error",
        "user_interrupted",
        "interrupted",
        "cancelled",
        "execution_uncertain",
        "provider_error",
        "provider_client_error",
        "session_finalize_failed",
        "session_start_failed",
        "deployment_failed",
        "environment_error",
        "environment_failed",
        "robolab_result_unavailable",
    }
)


def _load_conflicting_accepted_categories() -> frozenset[str]:
    try:
        from exp_runner.outcome import CONFLICTING_ACCEPTED_CATEGORIES  # type: ignore[import-not-found]

        return frozenset(str(c) for c in CONFLICTING_ACCEPTED_CATEGORIES)
    except Exception:
        return _FALLBACK_CONFLICTING_ACCEPTED_CATEGORIES


CONFLICTING_ACCEPTED_CATEGORIES: frozenset[str] = _load_conflicting_accepted_categories()


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_jsonl_optional(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _extract_native_steps(output: Any) -> int | None:
    if not isinstance(output, dict):
        return None
    state = output.get("state")
    if (
        isinstance(state, dict)
        and isinstance(state.get("native_steps"), int)
        and not isinstance(state.get("native_steps"), bool)
    ):
        return int(state["native_steps"])
    if isinstance(output.get("native_steps"), int) and not isinstance(
        output.get("native_steps"), bool
    ):
        return int(output["native_steps"])
    return None


def _extract_executed_steps(output: Any) -> int | None:
    if not isinstance(output, dict):
        return None
    feedback = output.get("feedback")
    if isinstance(feedback, dict):
        for key in ("executed_native_steps", "steps_executed"):
            val = feedback.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return int(val)
    return None


def _extract_stop_reason(output: Any) -> str | None:
    if not isinstance(output, dict):
        return None
    feedback = output.get("feedback")
    if isinstance(feedback, dict) and isinstance(feedback.get("stop_reason"), str):
        return feedback["stop_reason"]
    if isinstance(output.get("stop_reason"), str):
        return output["stop_reason"]
    return None


def _extract_subtask_index(output: Any) -> int | None:
    if not isinstance(output, dict):
        return None
    val = output.get("subtask_index")
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    receipt = output.get("receipt")
    if isinstance(receipt, dict):
        rval = receipt.get("subtask_index")
        if isinstance(rval, int) and not isinstance(rval, bool):
            return int(rval)
    state = output.get("state")
    if isinstance(state, dict):
        sval = state.get("subtask_index")
        if isinstance(sval, int) and not isinstance(sval, bool):
            return int(sval)
        smeta = state.get("metadata")
        if isinstance(smeta, dict):
            mval = smeta.get("subtask_index")
            if isinstance(mval, int) and not isinstance(mval, bool):
                return int(mval)
    return None


def _extract_snapshot_id_from_output(
    output: Any,
    alias_to_snapshot: dict[str, str],
) -> str | None:
    if not isinstance(output, dict):
        return None
    raw = output.get("snapshot_id")
    if isinstance(raw, str) and raw:
        return alias_to_snapshot.get(raw, raw)
    return None


def _load_exchange_timings(metrics_rows: list[dict[str, Any]]) -> dict[str, ExchangeTiming]:
    timings: dict[str, ExchangeTiming] = {}
    last_attempt_id: dict[str, str | None] = {}
    for row in metrics_rows:
        ex_id = row.get("exchange_id")
        if not isinstance(ex_id, str) or not ex_id:
            continue
        attempt_id = row.get("provider_attempt_id")
        attempt_key = str(attempt_id) if isinstance(attempt_id, str) and attempt_id else None
        if attempt_key is not None and ex_id in last_attempt_id and last_attempt_id[ex_id] != attempt_key:
            timings[ex_id] = ExchangeTiming()
        if attempt_key is not None:
            last_attempt_id[ex_id] = attempt_key
        timing = row.get("timing")
        if not isinstance(timing, dict):
            continue
        ttft_ms, latency_s = extract_timing_from_dict(timing)
        cur = timings.setdefault(ex_id, ExchangeTiming())
        if ttft_ms is not None:
            cur.ttft_ms = ttft_ms
        if latency_s is not None:
            cur.latency_s = latency_s
    return timings


def _record_activity_bridge(ev: dict[str, Any], activity_bridge: dict[str, set[str]]) -> None:
    kind = ev.get("kind")
    transport_id = ev.get("transport_call_id")
    if kind not in {"tool_completed", "tool_failed"} or not isinstance(transport_id, str) or not transport_id:
        return
    item_id = ev.get("item_id")
    if isinstance(item_id, str) and item_id:
        activity_bridge.setdefault(item_id, set()).add(transport_id)
    tcalls = ev.get("tool_calls")
    if isinstance(tcalls, list) and len(tcalls) == 1 and isinstance(tcalls[0], dict):
        tc_id = tcalls[0].get("call_id")
        if isinstance(tc_id, str) and tc_id:
            activity_bridge.setdefault(tc_id, set()).add(transport_id)


def _parse_tool_result_event(
    ev: dict[str, Any],
    *,
    sdir: Path,
    alias_to_snapshot: dict[str, str],
    physics_by_step: dict[int, dict[str, Any]],
    call_start_ts: dict[str, float],
    image_hash_cache: dict[str, str],
    prev_native_steps: int,
) -> tuple[InternalToolResultSpec, int, bool]:
    cid = str(ev.get("call_id") or "")
    tool_name = str(ev.get("tool_name") or "")
    exec_id = str(ev["execution_id"]) if isinstance(ev.get("execution_id"), str) else None
    output = ev.get("output")
    found_cal = isinstance(output, dict) and isinstance(output.get("camera_calibration"), dict) and bool(
        output["camera_calibration"]
    )

    tr_images = [img for img in (ev.get("images") or []) if isinstance(img, dict)]
    sha_list: list[str | None] = []
    for img_meta in tr_images:
        rel = img_meta.get("path")
        if not isinstance(rel, str) or not rel:
            sha_list.append(None)
            continue
        if rel not in image_hash_cache:
            resolved = safe_resolve_session_relpath(sdir, rel)
            if resolved is not None:
                image_hash_cache[rel] = hashlib.sha256(resolved.read_bytes()).hexdigest()
        sha_list.append(image_hash_cache.get(rel))

    duration_s: float | None = None
    res_ts = ev.get("timestamp")
    if isinstance(res_ts, (int, float)) and not isinstance(res_ts, bool) and cid in call_start_ts:
        duration_s = max(0.0, float(res_ts) - call_start_ts[cid])

    curr_native = _extract_native_steps(output)
    exec_steps = _extract_executed_steps(output)
    phys_range: tuple[int, int] | None = None
    phys_slice: list[dict[str, Any]] = []
    next_prev_native = prev_native_steps
    if curr_native is not None:
        if exec_steps is not None and exec_steps > 0:
            phys_range = (max(1, curr_native - exec_steps + 1), curr_native)
        elif curr_native > prev_native_steps:
            phys_range = (prev_native_steps + 1, curr_native)
        if curr_native > prev_native_steps:
            next_prev_native = curr_native
    if phys_range is not None and physics_by_step:
        s0, s1 = phys_range
        phys_slice = [physics_by_step[k] for k in range(s0, s1 + 1) if k in physics_by_step]

    args = ev.get("arguments")
    raw_seq = ev.get("event_seq")
    spec = InternalToolResultSpec(
        internal_call_id=cid,
        tool_name=tool_name,
        arguments=args if isinstance(args, dict) else None,
        success=ev.get("success") if isinstance(ev.get("success"), bool) else None,
        output=output,
        images=tr_images,
        image_sha256s=tuple(sha_list),
        snapshot_id=_extract_snapshot_id_from_output(output, alias_to_snapshot),
        execution_id=exec_id,
        duration_s=duration_s,
        physics_step_range=phys_range,
        physics_steps=phys_slice,
        stop_reason=_extract_stop_reason(output),
        subtask_index=_extract_subtask_index(output),
        event_seq=raw_seq if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) else None,
    )
    return spec, next_prev_native, found_cal


def _scan_trajectory_events(
    events: list[dict[str, Any]],
    *,
    sdir: Path,
    alias_to_snapshot: dict[str, str],
    physics_by_step: dict[int, dict[str, Any]],
) -> tuple[
    dict[str, set[str]],
    list[InternalToolResultSpec],
    dict[str, list[InternalToolResultSpec]],
    bool,
    dict[str, dict[str, Any]],
]:
    activity_bridge: dict[str, set[str]] = {}
    call_start_ts: dict[str, float] = {}
    internal_results: list[InternalToolResultSpec] = []
    results_by_execution_id: dict[str, list[InternalToolResultSpec]] = {}
    image_hash_cache: dict[str, str] = {}
    has_any_calibration = False
    prev_native_steps = 0
    lifecycle: dict[str, dict[str, Any]] = {
        "SessionStart": {},
        "SessionOpened": {},
        "SessionEnd": {},
        "SessionClosed": {},
    }

    for ev in events:
        etype = ev.get("type")
        if etype in lifecycle:
            lifecycle[str(etype)] = ev
        elif etype == "AgentActivity":
            _record_activity_bridge(ev, activity_bridge)
        elif etype == "ToolCall":
            cid, ts = ev.get("call_id"), ev.get("timestamp")
            if isinstance(cid, str) and cid and isinstance(ts, (int, float)) and not isinstance(ts, bool):
                call_start_ts.setdefault(cid, float(ts))
        elif etype == "ToolExecution":
            cid, ts = ev.get("call_id"), ev.get("timestamp")
            if (
                ev.get("phase") == "started"
                and isinstance(cid, str)
                and cid
                and isinstance(ts, (int, float))
                and not isinstance(ts, bool)
            ):
                call_start_ts[cid] = float(ts)
        elif etype == "ToolResult":
            spec, prev_native_steps, found_cal = _parse_tool_result_event(
                ev,
                sdir=sdir,
                alias_to_snapshot=alias_to_snapshot,
                physics_by_step=physics_by_step,
                call_start_ts=call_start_ts,
                image_hash_cache=image_hash_cache,
                prev_native_steps=prev_native_steps,
            )
            if found_cal:
                has_any_calibration = True
            internal_results.append(spec)
            if spec.execution_id:
                results_by_execution_id.setdefault(spec.execution_id, []).append(spec)

    return activity_bridge, internal_results, results_by_execution_id, has_any_calibration, lifecycle


def load_session_artifacts(
    session_dir: Path | str,
    run_meta: dict[str, Any] | None = None,
) -> SessionArtifacts:
    """Load all non-wire artifacts for a session directory."""
    sdir = Path(session_dir)
    meta = dict(run_meta or {})

    events = _read_jsonl_optional(sdir / "trajectory.jsonl")
    aliases_json = _read_json_optional(sdir / "snapshot_aliases.json")
    raw_aliases = aliases_json.get("alias_to_snapshot")
    alias_to_snapshot: dict[str, str] = (
        {str(k): str(v) for k, v in raw_aliases.items() if isinstance(k, str) and isinstance(v, str)}
        if isinstance(raw_aliases, dict)
        else {}
    )
    snapshot_to_alias = {v: k for k, v in alias_to_snapshot.items()}

    effective_harness = _read_json_optional(sdir / "effective_harness.json")
    effective_tools = _read_json_optional(sdir / "effective_tools.json")
    effective_skills = _read_json_optional(sdir / "effective_skills.json")
    prompt_path = sdir / "effective_prompt.md"
    effective_prompt_text = (
        prompt_path.read_text(encoding="utf-8") if prompt_path.is_file() else None
    )
    result_json = _read_json_optional(sdir / "result.json")
    native_outcome = _read_json_optional(sdir / "native_outcome.json")
    native_result = _read_json_optional(sdir / "environment" / "native" / "result.json")

    physics_by_step: dict[int, dict[str, Any]] = {}
    for row in _read_jsonl_optional(sdir / "environment" / "native" / "physics.jsonl"):
        step_i = row.get("i")
        if isinstance(step_i, int) and not isinstance(step_i, bool):
            physics_by_step[step_i] = row

    exchange_timings = _load_exchange_timings(_read_jsonl_optional(sdir / "model_metrics.jsonl"))
    (
        activity_bridge,
        internal_results,
        results_by_execution_id,
        has_any_calibration,
        lifecycle,
    ) = _scan_trajectory_events(
        events,
        sdir=sdir,
        alias_to_snapshot=alias_to_snapshot,
        physics_by_step=physics_by_step,
    )

    return SessionArtifacts(
        session_dir=sdir,
        run_meta=meta,
        events=events,
        activity_bridge=activity_bridge,
        internal_tool_results=internal_results,
        results_by_execution_id=results_by_execution_id,
        alias_to_snapshot=alias_to_snapshot,
        snapshot_to_alias=snapshot_to_alias,
        effective_harness=effective_harness,
        effective_tools=effective_tools,
        effective_skills=effective_skills,
        effective_prompt_text=effective_prompt_text,
        result_json=result_json,
        native_outcome=native_outcome,
        native_result=native_result,
        physics_by_step=physics_by_step,
        exchange_timings=exchange_timings,
        has_any_calibration=has_any_calibration,
        session_start_event=lifecycle["SessionStart"],
        session_opened_event=lifecycle["SessionOpened"],
        session_end_event=lifecycle["SessionEnd"],
        session_closed_event=lifecycle["SessionClosed"],
    )


def determine_harness_schema_version(artifacts: SessionArtifacts) -> int:
    meta_ver = artifacts.run_meta.get("harness_schema_version")
    if isinstance(meta_ver, int) and not isinstance(meta_ver, bool):
        return meta_ver
    if artifacts.effective_harness:
        return 2
    cfg = artifacts.result_json.get("config")
    if isinstance(cfg, dict) and cfg.get("harness_spec"):
        return 2
    return 1


def determine_episode_calibration_precision(
    harness_schema_version: int,
    has_any_calibration: bool,
) -> EpisodeCalibrationPrecision:
    if not has_any_calibration:
        return "unavailable"
    if harness_schema_version < 2:
        return "v1_quantized"
    return "float64_raw"


def _resolve_classification_and_accepted(
    *,
    meta: dict[str, Any],
    sess_closed: dict[str, Any],
    res: dict[str, Any],
    task_success: bool | None,
    strict_outcome_parity: bool,
) -> tuple[OutcomeClassification | None, bool]:
    raw_cls = meta.get("status_classification")
    classification: OutcomeClassification | None = (
        cast(OutcomeClassification, raw_cls)
        if isinstance(raw_cls, str) and raw_cls in ALL_CLASSIFICATIONS
        else None
    )

    raw_fc = (
        sess_closed.get("failure_category")
        if sess_closed.get("failure_category") is not None
        else res.get("failure_category")
    )
    has_conflict = (
        isinstance(raw_fc, str) and raw_fc in CONFLICTING_ACCEPTED_CATEGORIES
    ) or (task_success is True and raw_fc is not None)

    if classification in NON_ACCEPTED_CLASSIFICATIONS:
        return classification, False

    if strict_outcome_parity and has_conflict:
        return classification, False

    if classification in VALID_CLASSIFICATIONS:
        if sess_closed.get("accepted") is False or res.get("accepted") is False:
            return classification, False
        return classification, True

    if isinstance(sess_closed.get("accepted"), bool):
        return classification, bool(sess_closed["accepted"])
    if isinstance(res.get("accepted"), bool):
        return classification, bool(res["accepted"])
    if task_success is not None:
        return classification, True
    return classification, False


def _first_valid_int(*candidates: Any) -> int | None:
    for cand in candidates:
        if isinstance(cand, int) and not isinstance(cand, bool):
            return cand
    return None


def _first_valid_float(*candidates: Any) -> float | None:
    for cand in candidates:
        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and math.isfinite(float(cand)):
            return float(cand)
    return None


def _extract_coord_convention(
    sdir: Path,
    meta: Mapping[str, Any],
    eff_h: Mapping[str, Any],
) -> str:
    """Resolve 2D coordinate convention from run metadata, effective_harness, or resolved_harness.json.

    Returns ``"unknown"`` when no explicit provenance is recorded (never guesses ``"xy_abs_wh"``).
    """
    for source in (meta, eff_h):
        raw = source.get("coord_convention")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        resolved_sub = source.get("resolved")
        if isinstance(resolved_sub, Mapping):
            sub_val = resolved_sub.get("coord_convention")
            if isinstance(sub_val, str) and sub_val.strip():
                return sub_val.strip()

    candidates: list[Path] = [
        sdir / "resolved_harness.json",
        sdir.parent / "resolved_harness.json",
        sdir.parent.parent / "resolved_harness.json",
    ]
    run_dir_raw = meta.get("run_dir")
    if isinstance(run_dir_raw, (str, Path)):
        run_dir_str = str(run_dir_raw).strip()
        if run_dir_str and "\x00" not in run_dir_str:
            try:
                candidates.append(Path(run_dir_str) / "resolved_harness.json")
            except (TypeError, ValueError, OSError):
                pass

    for candidate in candidates:
        try:
            rh = _read_json_optional(candidate)
        except (OSError, ValueError):
            continue
        if not rh:
            continue
        raw = rh.get("coord_convention")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
        resolved_sub = rh.get("resolved")
        if isinstance(resolved_sub, Mapping):
            sub_val = resolved_sub.get("coord_convention")
            if isinstance(sub_val, str) and sub_val.strip():
                return sub_val.strip()

    return "unknown"


def resolve_episode_identity_and_meta(
    artifacts: SessionArtifacts,
    *,
    default_backend: str,
    strict_outcome_parity: bool = True,
) -> dict[str, Any]:
    """Resolve unified identity, benchmark, model, and outcome metadata across v1/v2 artifacts."""
    meta = artifacts.run_meta
    res = artifacts.result_json
    res_cfg = as_dict(res.get("config"))
    nat_out = artifacts.native_outcome
    nat_res = artifacts.native_result
    sess_start = artifacts.session_start_event
    sess_end = artifacts.session_end_event
    sess_closed = artifacts.session_closed_event
    eff_h = artifacts.effective_harness

    run_id = str(meta.get("run_id") or "standalone")
    episode_id = str(meta.get("episode_id") or artifacts.session_dir.name)
    attempt_id = str(meta.get("attempt_id") or "attempt_001")
    episode_key = make_episode_key(run_id, episode_id, attempt_id)
    episode_file_key = make_episode_file_key(run_id, episode_id, attempt_id)

    task_success: bool | None = None
    for cand in (
        sess_closed.get("task_success"),
        nat_out.get("task_success"),
        nat_res.get("success"),
        res.get("task_success"),
        sess_end.get("task_success"),
    ):
        if isinstance(cand, bool):
            task_success = cand
            break

    classification, accepted = _resolve_classification_and_accepted(
        meta=meta,
        sess_closed=sess_closed,
        res=res,
        task_success=task_success,
        strict_outcome_parity=strict_outcome_parity,
    )

    metrics_dict = as_dict(nat_res.get("metrics"))
    reward = _first_valid_float(
        nat_out.get("reward"), nat_res.get("reward"), metrics_dict.get("progress")
    )
    if reward is None and task_success is not None:
        reward = 1.0 if task_success else 0.0

    failure_category = (
        sess_closed.get("failure_category")
        or res.get("failure_category")
        or (
            classification
            if classification in {"invalid", "task_failure", "interrupted", "needs_review"}
            else None
        )
    )
    if task_success is True and accepted:
        failure_category = None

    stop_reason = (
        nat_out.get("reason") or res.get("stop_reason") or nat_res.get("outcome") or None
    )
    native_steps = _first_valid_int(
        nat_out.get("native_steps"),
        nat_out.get("steps"),
        res.get("native_steps"),
        res.get("steps"),
        nat_res.get("native_steps"),
        nat_res.get("steps_used"),
        nat_res.get("steps"),
    )
    max_steps = _first_valid_int(
        meta.get("max_steps"), nat_out.get("max_steps"), nat_res.get("max_steps")
    )
    chain_completed_len = _first_valid_int(
        nat_out.get("chain_completed_len"),
        nat_res.get("chain_completed_len"),
        metrics_dict.get("chain_completed_len"),
    )
    elapsed_s = _first_valid_float(
        meta.get("status_elapsed_s"),
        sess_end.get("elapsed_s"),
        res.get("elapsed_s"),
        nat_res.get("wall_time_s"),
    )

    oracle_assisted = bool(
        eff_h.get("oracle_assisted", False)
        or nat_out.get("oracle_assisted", False)
        or nat_res.get("oracle_assisted", False)
    )
    raw_prov = eff_h.get("provenance")
    provenance: Mapping[str, Any] = raw_prov if isinstance(raw_prov, Mapping) else {}
    agent_name = resolve_agent_name(provenance)
    raw_pi_ver = provenance.get("pi_rua_version")
    raw_legacy_ver = provenance.get("uni_robot_agent_version")
    pi_ver = raw_pi_ver.strip() if isinstance(raw_pi_ver, str) else raw_pi_ver
    legacy_ver = raw_legacy_ver.strip() if isinstance(raw_legacy_ver, str) else raw_legacy_ver
    agent_version = str(pi_ver or legacy_ver or "unknown")
    harness_schema_version = determine_harness_schema_version(artifacts)
    resolved_harness_sha256 = str(
        eff_h.get("resolved_harness_sha256") or meta.get("resolved_harness_sha256") or ""
    )
    coord_convention = _extract_coord_convention(artifacts.session_dir, meta, eff_h)

    raw_seed = meta.get("seed")
    seed_val = int(raw_seed) if raw_seed is not None else int(nat_res.get("seed") or 0)
    raw_repeat = meta.get("repeat")
    repeat_val = int(raw_repeat) if raw_repeat is not None else 0

    return {
        "run_id": run_id,
        "episode_id": episode_id,
        "attempt_id": attempt_id,
        "episode_key": episode_key,
        "episode_file_key": episode_file_key,
        "benchmark": str(meta.get("benchmark") or res_cfg.get("integration") or "unknown"),
        "suite": str(meta.get("suite") or "unknown"),
        "task": str(meta.get("task") or nat_res.get("task") or episode_id),
        "task_sha256": str(meta.get("task_sha256") or ""),
        "seed": seed_val,
        "repeat": repeat_val,
        "model": str(
            meta.get("model") or res_cfg.get("model") or sess_start.get("model") or "unknown"
        ),
        "backend": str(
            res_cfg.get("agent_backend") or sess_start.get("agent_backend") or default_backend
        ),
        "protocol": str(meta.get("protocol") or "unknown"),
        "provider_profile": str(
            meta.get("provider_profile") or res_cfg.get("provider_profile") or ""
        ),
        "agent_name": agent_name,
        "agent_version": agent_version,
        "harness_schema_version": harness_schema_version,
        "resolved_harness_sha256": resolved_harness_sha256,
        "coord_convention": coord_convention,
        "oracle_assisted": oracle_assisted,
        "status_classification": classification,
        "task_success": task_success,
        "accepted": accepted,
        "reward": reward,
        "failure_category": str(failure_category) if failure_category is not None else None,
        "stop_reason": str(stop_reason) if stop_reason is not None else None,
        "native_steps": native_steps,
        "max_steps": max_steps,
        "chain_completed_len": chain_completed_len,
        "elapsed_s": elapsed_s,
        "interaction_mode": str(res_cfg.get("interaction_mode") or "tool_calling"),
        "context_policy_name": str(res_cfg.get("context_policy") or "identity"),
        "sdk_tools_mode": (
            "mcp_only"
            if (eff_h.get("allowed_native_tools") == [] and eff_h)
            else str(res_cfg.get("sdk_tools_mode") or "unknown")
        ),
        "created_at_utc": utc_now_iso(),
        "format_version": TRAJ_STORE_FORMAT_VERSION,
    }


def run_stage1_discovery(
    session_dir: Path | str,
    *,
    default_backend: str,
    wire_subdir: str | None = None,
    run_meta: dict[str, Any] | None = None,
    artifacts: SessionArtifacts | None = None,
    options: IngestOptions | None = None,
) -> Stage1Artifacts:
    """Execute Stage 1: load session artifacts, resolve identity and 5-class outcome parity."""
    sdir = Path(session_dir)
    opts = options or IngestOptions()
    art = artifacts or load_session_artifacts(sdir, run_meta)
    identity = resolve_episode_identity_and_meta(
        art,
        default_backend=default_backend,
        strict_outcome_parity=opts.strict_outcome_parity,
    )
    cal_prec = determine_episode_calibration_precision(
        int(identity["harness_schema_version"]),
        art.has_any_calibration,
    )
    raw_wire_dirs: tuple[Path, ...] = ()
    if wire_subdir:
        wd = sdir / wire_subdir
        if wd.is_dir():
            raw_wire_dirs = (wd,)
    video_relpath = (
        f"viz/videos/{identity['episode_file_key']}.mp4"
        if (sdir / "environment" / "native" / "recording.mp4").is_file()
        else None
    )
    return Stage1Artifacts(
        session_dir=sdir,
        episode_key=str(identity["episode_key"]),
        episode_file_key=str(identity["episode_file_key"]),
        identity=identity,
        classification=identity["status_classification"],
        accepted=bool(identity["accepted"]),
        task_success=identity["task_success"],
        events=tuple(art.events),
        internal_results=tuple(art.internal_tool_results),
        snapshot_aliases=dict(art.alias_to_snapshot),
        raw_wire_dirs=raw_wire_dirs,
        video_relpath=video_relpath,
        artifacts=art,
        episode_cal_precision=cal_prec,
    )
