"""Stage 2: Wire turn selection, billing ledger, O(N) signature indexing, and ATIF step replay."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from traj_store.alignment import WireToolCallSpec, resolve_snapshot_aliases
from traj_store.ingest.protocol import NormalizedInputItem, RawTurn, WireAdapter
from traj_store.ingest.stages.contracts import (
    BillingLedger,
    SessionArtifacts,
    Stage1Artifacts,
    Stage2Turns,
    VersionRegistry,
    WireCaptureMode,
    compute_canonical_sha256,
    content_plain_text_for_snaps,
    content_signature,
    extract_timing_from_dict,
    pick_monotonic_step,
    ts_to_iso,
)
from traj_store.media import MediaRegistry
from traj_store.models import (
    ContextPolicyDecision,
    ExchangeInputRef,
    ExchangeRecord,
    ExchangeUsage,
    make_content_version_key,
)


def count_unknown_attempts_for_exchange(
    meta: dict[str, Any],
    merged_usage: ExchangeUsage,
    ex_http_attempts: int,
    *,
    usage_parser: Callable[[Any], ExchangeUsage],
) -> int:
    final_known = merged_usage.input_tokens is not None and merged_usage.output_tokens is not None
    prov_attempts = meta.get("provider_attempts")
    if isinstance(prov_attempts, list) and prov_attempts:
        unknown = 0
        last_idx = len(prov_attempts) - 1
        for idx, att in enumerate(prov_attempts):
            if idx == last_idx and final_known:
                continue
            if not isinstance(att, dict):
                unknown += 1
                continue
            if isinstance(att.get("raw_usage"), dict):
                u = usage_parser(att["raw_usage"])
                if u.input_tokens is None or u.output_tokens is None:
                    unknown += 1
            elif "usage_available" in att:
                if not att["usage_available"]:
                    unknown += 1
            elif idx == last_idx:
                if not final_known:
                    unknown += 1
            else:
                unknown += 1
        return unknown
    if not final_known:
        return ex_http_attempts
    return max(0, ex_http_attempts - 1)


def is_immediate_retry_turn(current: RawTurn, following: RawTurn | None) -> bool:
    if following is None:
        return False
    d1 = current.meta.get("request_digest")
    d2 = following.meta.get("request_digest")
    if isinstance(d1, str) and d1 and isinstance(d2, str) and d2:
        return d1 == d2
    return (
        isinstance(current.request, dict)
        and isinstance(following.request, dict)
        and current.request == following.request
    )


def _select_main_thread_turns(wire_dir: Path, raw_turns: list[RawTurn]) -> list[RawTurn]:
    main_thread_id: str | None = None
    rep_p = wire_dir / "report.json"
    if rep_p.is_file():
        try:
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            if isinstance(rep, dict) and isinstance(rep.get("main_thread_id"), str):
                main_thread_id = rep["main_thread_id"]
        except (OSError, ValueError):
            pass
    if main_thread_id is None:
        for turn in raw_turns:
            tid = turn.meta.get("thread_id")
            if isinstance(tid, str) and tid and turn.meta.get("parent_thread_id") is None:
                main_thread_id = tid
                break
    return [
        t
        for t in raw_turns
        if main_thread_id is None or t.meta.get("thread_id") in {None, main_thread_id}
    ] or raw_turns


def _resolve_exchange_timing(
    ex_id: str,
    meta: dict[str, Any],
    art: SessionArtifacts,
) -> tuple[float | None, float | None]:
    timing = art.exchange_timings.get(ex_id)
    ttft_ms = timing.ttft_ms if timing is not None else None
    latency_s = timing.latency_s if timing is not None else None
    prov_attempts = meta.get("provider_attempts")
    if (ttft_ms is None or latency_s is None) and isinstance(prov_attempts, list) and prov_attempts:
        last_att = prov_attempts[-1]
        if isinstance(last_att, dict) and isinstance(last_att.get("timing"), dict):
            att_ttft, att_lat = extract_timing_from_dict(last_att["timing"])
            if ttft_ms is None:
                ttft_ms = att_ttft
            if latency_s is None:
                latency_s = att_lat
    if latency_s is None:
        st_at, fn_at = meta.get("started_at"), meta.get("finished_at")
        if (
            isinstance(st_at, (int, float))
            and not isinstance(st_at, bool)
            and isinstance(fn_at, (int, float))
            and not isinstance(fn_at, bool)
        ):
            latency_s = max(0.0, float(fn_at) - float(st_at))
    return ttft_ms, latency_s


@dataclass
class _BillingAccumulator:
    billing_http_attempts: int = 0
    billing_retries: int = 0
    usage_unknown_attempts: int = 0
    cum_input: int = 0
    cum_cached: int = 0
    cum_output: int = 0
    cum_reasoning: int = 0
    cum_total: int = 0
    saw_input: bool = False
    saw_cached: bool = False
    saw_output: bool = False
    saw_reasoning: bool = False
    saw_total: bool = False
    peak_prompt_tokens: int | None = None

    def add_usage(self, usage: ExchangeUsage) -> None:
        if usage.input_tokens is not None:
            self.saw_input = True
            self.cum_input += usage.input_tokens
            if self.peak_prompt_tokens is None or usage.input_tokens > self.peak_prompt_tokens:
                self.peak_prompt_tokens = usage.input_tokens
        if usage.cached_tokens is not None:
            self.saw_cached = True
            self.cum_cached += usage.cached_tokens
        if usage.output_tokens is not None:
            self.saw_output = True
            self.cum_output += usage.output_tokens
        if usage.reasoning_tokens is not None:
            self.saw_reasoning = True
            self.cum_reasoning += usage.reasoning_tokens
        if usage.total_tokens is not None:
            self.saw_total = True
            self.cum_total += usage.total_tokens

    def freeze(self) -> BillingLedger:
        return BillingLedger(
            billing_http_attempts=self.billing_http_attempts,
            billing_retries=self.billing_retries,
            usage_unknown_attempts=self.usage_unknown_attempts,
            cum_input=self.cum_input,
            cum_cached=self.cum_cached,
            cum_output=self.cum_output,
            cum_reasoning=self.cum_reasoning,
            cum_total=self.cum_total,
            saw_input=self.saw_input,
            saw_cached=self.saw_cached,
            saw_output=self.saw_output,
            saw_reasoning=self.saw_reasoning,
            saw_total=self.saw_total,
            peak_prompt_tokens=self.peak_prompt_tokens,
        )


@dataclass
class _TurnSelectionResult:
    effective_entries: list[tuple[RawTurn, int]]
    billing: BillingLedger
    completeness_notes: list[str]
    train_issues: list[str]
    stripped_tools: list[str]
    any_partial: bool
    any_missing_wire: bool
    all_failed_mode: bool
    provider_wire_complete: bool
    training_wire_complete: bool
    wire_capture_mode: WireCaptureMode


def _is_benign_episode_end_cut(
    turn: RawTurn,
    *,
    following: RawTurn | None,
    has_effective_entries: bool,
    stop_reason: Any,
    http_status: Any,
) -> bool:
    """Return True when a trailing exchange was cleanly aborted right after native episode end."""
    if following is not None or not has_effective_entries:
        return False
    if stop_reason not in {"episode_ended", "native_end", "budget_exhausted"}:
        return False
    if turn.meta.get("error"):
        return False
    if (
        turn.meta.get("started_at") is not None
        and turn.meta.get("finished_at") is None
        and http_status is None
    ):
        return True
    if (
        bool(turn.meta.get("client_disconnected"))
        and bool(turn.meta.get("provider_complete"))
        and http_status == 200
        and not turn.meta.get("response_error")
    ):
        return True
    return (
        bool(turn.meta.get("client_disconnected"))
        and http_status is None
        and turn.output is None
    )


def _select_effective_turns(
    thread_turns: list[RawTurn],
    adapter: WireAdapter,
    *,
    stop_reason: Any = None,
) -> _TurnSelectionResult:
    acc = _BillingAccumulator()
    effective_entries: list[tuple[RawTurn, int]] = []
    terminal_failed_entries: list[tuple[RawTurn, int]] = []
    completeness_notes: list[str] = []
    train_issues: list[str] = []
    stripped_tools: list[str] = []
    any_partial = False
    any_missing_request = False

    for idx, turn in enumerate(thread_turns):
        following = thread_turns[idx + 1] if idx + 1 < len(thread_turns) else None
        prov_attempts = turn.meta.get("provider_attempts")
        retry_cnt = int(turn.meta.get("provider_retry_count") or 0)
        ex_http_attempts = (
            max(1, len(prov_attempts))
            if isinstance(prov_attempts, list) and prov_attempts
            else (1 + retry_cnt)
        )
        acc.billing_http_attempts += ex_http_attempts
        acc.billing_retries += max(0, ex_http_attempts - 1)
        for st_tool in turn.meta.get("stripped_tools") or []:
            if isinstance(st_tool, str) and st_tool not in stripped_tools:
                stripped_tools.append(st_tool)
        acc.add_usage(turn.usage)
        acc.usage_unknown_attempts += count_unknown_attempts_for_exchange(
            turn.meta, turn.usage, ex_http_attempts, usage_parser=adapter.parse_usage_dict
        )

        if turn.request is None:
            any_missing_request = True
            completeness_notes.append(f"{turn.exchange_id}:missing_request_json")
            continue
        if turn.skip_reason:
            completeness_notes.append(f"{turn.exchange_id}:{turn.skip_reason}")
            continue

        http_status = (
            turn.meta.get("status")
            if turn.meta.get("status") is not None
            else turn.meta.get("http_status")
        )
        ex_failed = (
            (http_status is not None and http_status != 200)
            or (turn.meta.get("complete") is False)
            or (turn.status == "failed")
        )
        if ex_failed and is_immediate_retry_turn(turn, following):
            acc.billing_retries += 1
            completeness_notes.append(f"{turn.exchange_id}:skipped_immediate_retry")
            continue

        if _is_benign_episode_end_cut(
            turn,
            following=following,
            has_effective_entries=bool(effective_entries),
            stop_reason=stop_reason,
            http_status=http_status,
        ):
            completeness_notes.append(f"{turn.exchange_id}:aborted_after_episode_ended")
            continue

        if ex_failed or turn.partial:
            any_partial = True
            if turn.error:
                completeness_notes.append(f"{turn.exchange_id}:{turn.error}")
            if ex_failed and turn.output is None:
                train_issues.append(f"{turn.exchange_id}:provider_exchange_failed")
                terminal_failed_entries.append((turn, ex_http_attempts))
                continue

        effective_entries.append((turn, ex_http_attempts))

    all_failed_mode = False
    if not effective_entries and terminal_failed_entries:
        all_failed_mode = True
        effective_entries = terminal_failed_entries

    has_entries = bool(effective_entries)
    training_wire_complete = (
        has_entries
        and not any_missing_request
        and all(
            t.has_training_request and t.has_training_response and bool(t.meta)
            for t, _att in effective_entries
        )
    )
    provider_wire_complete = (
        has_entries
        and not any_missing_request
        and all(
            t.request is not None and t.has_response_bytes and bool(t.meta)
            for t, _att in effective_entries
        )
    )
    any_missing_wire = any_missing_request or not (provider_wire_complete or training_wire_complete)
    if training_wire_complete:
        wire_capture_mode: WireCaptureMode = "training_and_provider"
    elif provider_wire_complete:
        wire_capture_mode = "provider_only"
    else:
        wire_capture_mode = "partial"

    return _TurnSelectionResult(
        effective_entries=effective_entries,
        billing=acc.freeze(),
        completeness_notes=completeness_notes,
        train_issues=train_issues,
        stripped_tools=stripped_tools,
        any_partial=any_partial,
        any_missing_wire=any_missing_wire,
        all_failed_mode=all_failed_mode,
        provider_wire_complete=provider_wire_complete,
        training_wire_complete=training_wire_complete,
        wire_capture_mode=wire_capture_mode,
    )


def _check_tool_schema_constancy(
    effective_entries: list[tuple[RawTurn, int]],
) -> tuple[list[dict[str, Any]], str | None, list[str], bool]:
    baseline_tools: list[dict[str, Any]] = []
    baseline_tools_sha: str | None = None
    per_exchange_tools_sha: list[str] = []
    tool_schema_changed = False
    for turn, _att in effective_entries:
        tsha = compute_canonical_sha256(turn.tools)
        per_exchange_tools_sha.append(tsha)
        if baseline_tools_sha is None:
            baseline_tools = turn.tools
            baseline_tools_sha = tsha
        elif tsha != baseline_tools_sha:
            tool_schema_changed = True
    return baseline_tools, baseline_tools_sha, per_exchange_tools_sha, tool_schema_changed


@dataclass
class _ReplayContext:
    sdir: Path
    adapter: WireAdapter
    art: SessionArtifacts
    meta_resolved: dict[str, Any]
    media_registry: MediaRegistry = field(default_factory=MediaRegistry)
    versions: VersionRegistry = field(default_factory=VersionRegistry)
    steps: list[dict[str, Any]] = field(default_factory=list)
    exchange_records: list[ExchangeRecord] = field(default_factory=list)
    completeness_notes: list[str] = field(default_factory=list)
    prefix_step_by_role_idx: dict[tuple[str, int], int] = field(default_factory=dict)
    prefix_steps_by_role_sig: dict[tuple[str, str], list[int]] = field(default_factory=dict)
    user_step_original_sig: dict[int, str] = field(default_factory=dict)
    call_id_to_step_id: dict[str, int] = field(default_factory=dict)
    assistant_steps_by_sig: dict[str, list[int]] = field(default_factory=dict)
    reasoning_steps_by_sig: dict[str, list[int]] = field(default_factory=dict)
    recorded_obs_for_call: set[str] = field(default_factory=set)
    recorded_unmapped_obs_keys: set[str] = field(default_factory=set)
    obs_ids_by_call_id: dict[str, list[str]] = field(default_factory=dict)
    wire_output_img_shas_by_call: dict[str, list[str]] = field(default_factory=dict)
    wire_output_snaps_by_call: dict[str, list[str]] = field(default_factory=dict)
    wire_call_specs_in_order: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = field(
        default_factory=list
    )
    seen_wire_call_ids: set[str] = field(default_factory=set)
    prev_input_step_ids: list[int] = field(default_factory=list)
    chain_refs_by_response_id: dict[str, list[ExchangeInputRef]] = field(default_factory=dict)
    context_reset_indices: list[int] = field(default_factory=list)


@dataclass
class _TurnReplayScratch:
    eff_idx: int
    ex_input_refs: list[ExchangeInputRef] = field(default_factory=list)
    current_input_step_ids: list[int] = field(default_factory=list)
    input_dropped_blobs: bool = False
    role_counters: dict[str, int] = field(
        default_factory=lambda: {"system": 0, "developer": 0, "user": 0}
    )
    used_prefix_steps: set[int] = field(default_factory=set)
    used_assistant_msg_steps: set[int] = field(default_factory=set)
    used_reasoning_steps: set[int] = field(default_factory=set)
    last_agent_step_id: int = 0


def _precompute_turn_input_signatures(
    ctx: _ReplayContext,
    turn: RawTurn,
) -> tuple[
    tuple[str, ...],
    dict[int, tuple[str | list[dict[str, Any]], list[str], str]],
    dict[str, list[int]],
]:
    """Precompute O(N) user_msg conversions/signatures and inverted position index for bisect_right."""
    turn_sigs: list[str] = []
    converted_users: dict[int, tuple[str | list[dict[str, Any]], list[str], str]] = {}
    user_sig_positions: dict[str, list[int]] = {}
    placeholder_step_id = max(1, len(ctx.steps) + 1)

    for item_idx, item in enumerate(turn.input_items):
        if item.kind == "user_msg":
            c_val, c_notes = ctx.adapter.convert_content(
                item.content_raw,
                session_dir=ctx.sdir,
                media_registry=ctx.media_registry,
                source_role="user_initial",
                step_id=placeholder_step_id,
                tool_call_id=None,
                register_observations=False,
            )
            sig = content_signature(c_val)
            converted_users[item_idx] = (c_val, c_notes, sig)
            user_sig_positions.setdefault(sig, []).append(item_idx)
            turn_sigs.append(sig)
        elif item.kind in {"reasoning", "assistant_msg"}:
            turn_sigs.append(content_signature(item.text or item.thinking))
        elif item.kind in {"tool_call", "tool_result"}:
            turn_sigs.append(f"{item.kind}:{item.call_id}")
        else:
            turn_sigs.append(f"{item.kind}:{item.role}")

    return tuple(turn_sigs), converted_users, user_sig_positions


def _replay_top_system(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    turn: RawTurn,
    *,
    inherited_chain: bool,
) -> None:
    if not turn.top_system_text:
        return
    top_key = (ctx.adapter.top_system_key, 0)
    if top_key not in ctx.prefix_step_by_role_idx:
        sid = len(ctx.steps) + 1
        ctx.steps.append(
            {
                "step_id": sid,
                "source": "system",
                "message": turn.top_system_text,
                "extra": {
                    "source_role": "system",
                    "effective_prompt_sha256": (
                        ctx.art.effective_harness.get("effective_prompt_sha256")
                        or hashlib.sha256(turn.top_system_text.encode("utf-8")).hexdigest()
                    ),
                },
            }
        )
        ctx.prefix_step_by_role_idx[top_key] = sid
        ctx.prefix_steps_by_role_sig.setdefault(
            (ctx.adapter.top_system_key, content_signature(turn.top_system_text)), []
        ).append(sid)
    sid = ctx.prefix_step_by_role_idx[top_key]
    ver, omitted = ctx.versions.register(
        make_content_version_key("step_message", sid), turn.top_system_text
    )
    updated_inherited = False
    if inherited_chain:
        for ref_idx, ref in enumerate(scratch.ex_input_refs):
            if ref.kind == "step_message" and ref.step_id == sid:
                scratch.ex_input_refs[ref_idx] = ref.model_copy(
                    update={"content_version": ver, "omitted_blob_ids": omitted}
                )
                updated_inherited = True
                break
    if not updated_inherited:
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="step_message",
                step_id=sid,
                role="system",
                content_version=ver,
                omitted_blob_ids=omitted,
            )
        )
    scratch.current_input_step_ids.append(sid)


def _replay_system_msg(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    item: NormalizedInputItem,
) -> None:
    role = item.role or "system"
    slot_idx = scratch.role_counters.get(role, 0)
    scratch.role_counters[role] = slot_idx + 1
    c_val, c_notes = ctx.adapter.convert_content(
        item.content_raw,
        session_dir=ctx.sdir,
        media_registry=ctx.media_registry,
        source_role="user_initial",
        step_id=max(1, len(ctx.steps) + 1),
        tool_call_id=None,
        register_observations=False,
    )
    ctx.completeness_notes.extend(c_notes)
    sig = content_signature(c_val)
    slot_role = (
        f"msg_{role}" if role == "system" and ctx.adapter.top_system_key == "top_system" else role
    )
    lookup = (slot_role, slot_idx)
    sid = pick_monotonic_step(
        ctx.prefix_steps_by_role_sig.get((slot_role, sig), []), scratch.used_prefix_steps, 0
    )
    if sid is None and scratch.eff_idx > 0:
        cand = ctx.prefix_step_by_role_idx.get(lookup)
        if cand is not None and cand not in scratch.used_prefix_steps:
            sid = cand
    if sid is None:
        sid = len(ctx.steps) + 1
        ctx.steps.append(
            {
                "step_id": sid,
                "source": "system",
                "message": c_val,
                "extra": {"source_role": role},
            }
        )
        ctx.prefix_step_by_role_idx.setdefault(lookup, sid)
        ctx.prefix_steps_by_role_sig.setdefault((slot_role, sig), []).append(sid)
    scratch.used_prefix_steps.add(sid)
    ver, omitted = ctx.versions.register(make_content_version_key("step_message", sid), c_val)
    if omitted:
        scratch.input_dropped_blobs = True
    scratch.ex_input_refs.append(
        ExchangeInputRef(
            kind="step_message",
            step_id=sid,
            role=role,
            content_version=ver,
            omitted_blob_ids=omitted,
        )
    )
    scratch.current_input_step_ids.append(sid)


def _replay_user_msg(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    item_idx: int,
    item: NormalizedInputItem,
    converted_users: dict[int, tuple[str | list[dict[str, Any]], list[str], str]],
    user_sig_positions: dict[str, list[int]],
) -> None:
    slot_idx = scratch.role_counters["user"]
    scratch.role_counters["user"] += 1
    lookup = ("user", slot_idx)
    c_val, c_notes, sig = converted_users[item_idx]
    ctx.completeness_notes.extend(c_notes)

    sid = pick_monotonic_step(
        ctx.prefix_steps_by_role_sig.get(("user", sig), []), scratch.used_prefix_steps, 0
    )
    if sid is None and scratch.eff_idx > 0:
        cand = ctx.prefix_step_by_role_idx.get(lookup)
        if cand is not None and cand not in scratch.used_prefix_steps:
            cand_orig_sig = ctx.user_step_original_sig.get(cand)
            positions = user_sig_positions.get(cand_orig_sig) if cand_orig_sig is not None else None
            later_has_orig = bool(positions and bisect_right(positions, item_idx) < len(positions))
            if not later_has_orig:
                sid = cand
    if sid is None:
        sid = len(ctx.steps) + 1
        obs_u: list[str] = []
        c_val, _ = ctx.adapter.convert_content(
            item.content_raw,
            session_dir=ctx.sdir,
            media_registry=ctx.media_registry,
            source_role="user_initial",
            step_id=sid,
            tool_call_id=None,
            register_observations=True,
            obs_ids_out=obs_u,
        )
        u_step: dict[str, Any] = {"step_id": sid, "source": "user", "message": c_val}
        if obs_u:
            u_step["extra"] = {"obs_ids": obs_u}
        ctx.steps.append(u_step)
        ctx.prefix_step_by_role_idx[lookup] = sid
        ctx.prefix_steps_by_role_sig.setdefault(("user", sig), []).append(sid)
        ctx.user_step_original_sig[sid] = sig
    scratch.used_prefix_steps.add(sid)
    ver, omitted = ctx.versions.register(make_content_version_key("step_message", sid), c_val)
    if omitted:
        scratch.input_dropped_blobs = True
    scratch.ex_input_refs.append(
        ExchangeInputRef(
            kind="step_message",
            step_id=sid,
            role="user",
            content_version=ver,
            omitted_blob_ids=omitted,
        )
    )
    scratch.current_input_step_ids.append(sid)


def _match_step_by_sig_or_lookahead(
    exact_cands: list[int],
    used: set[int],
    last_agent_step_id: int,
    lookahead_sid: int | None,
) -> int | None:
    if lookahead_sid is not None and lookahead_sid in exact_cands and lookahead_sid not in used:
        return lookahead_sid
    sid = pick_monotonic_step(exact_cands, used, last_agent_step_id)
    if sid is None and lookahead_sid is not None and lookahead_sid not in used:
        return lookahead_sid
    return sid


def _replay_reasoning(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    item: NormalizedInputItem,
) -> None:
    r_txt = item.text
    exact_cands = ctx.reasoning_steps_by_sig.get(content_signature(r_txt), [])
    lookahead_sid = (
        ctx.call_id_to_step_id.get(item.lookahead_call_id) if item.lookahead_call_id else None
    )
    sid = _match_step_by_sig_or_lookahead(
        exact_cands, scratch.used_reasoning_steps, scratch.last_agent_step_id, lookahead_sid
    )
    if sid is not None:
        scratch.used_reasoning_steps.add(sid)
        scratch.last_agent_step_id = max(scratch.last_agent_step_id, sid)
        ver, _ = ctx.versions.register(make_content_version_key("step_reasoning", sid), r_txt)
        scratch.ex_input_refs.append(
            ExchangeInputRef(kind="step_reasoning", step_id=sid, content_version=ver)
        )
        scratch.current_input_step_ids.append(sid)
    elif r_txt:
        ext_key, ver, _ = ctx.versions.register_external("reasoning", r_txt)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="external_message",
                step_id=None,
                role="reasoning",
                content_version=ver,
                content_key=ext_key,
            )
        )


def _replay_bundled_assistant_msg(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    item: NormalizedInputItem,
) -> None:
    sid: int | None = None
    for tub in item.tool_use_blocks:
        tuid = str(tub.get("id") or "")
        if tuid in ctx.call_id_to_step_id:
            sid = ctx.call_id_to_step_id[tuid]
            break
    if sid is None and item.text:
        sid = pick_monotonic_step(
            ctx.assistant_steps_by_sig.get(content_signature(item.text), []),
            scratch.used_assistant_msg_steps,
            scratch.last_agent_step_id,
        )
    if sid is None and item.thinking:
        sid = pick_monotonic_step(
            ctx.reasoning_steps_by_sig.get(content_signature(item.thinking), []),
            scratch.used_assistant_msg_steps,
            scratch.last_agent_step_id,
        )

    if sid is not None:
        scratch.used_assistant_msg_steps.add(sid)
        scratch.last_agent_step_id = max(scratch.last_agent_step_id, sid)
        if item.thinking:
            ver, _ = ctx.versions.register(
                make_content_version_key("step_reasoning", sid), item.thinking
            )
            scratch.ex_input_refs.append(
                ExchangeInputRef(kind="step_reasoning", step_id=sid, content_version=ver)
            )
        if item.text:
            ver, omitted = ctx.versions.register(
                make_content_version_key("step_message", sid), item.text
            )
            scratch.ex_input_refs.append(
                ExchangeInputRef(
                    kind="step_message",
                    step_id=sid,
                    role="assistant",
                    content_version=ver,
                    omitted_blob_ids=omitted,
                )
            )
        for tub in item.tool_use_blocks:
            tuid = str(tub.get("id") or "")
            if ctx.call_id_to_step_id.get(tuid) == sid:
                scratch.ex_input_refs.append(
                    ExchangeInputRef(
                        kind="step_tool_call",
                        step_id=sid,
                        tool_call_id=tuid,
                        content_version=1,
                    )
                )
            else:
                ek, ver, _ = ctx.versions.register_external("tool_call", tub)
                scratch.ex_input_refs.append(
                    ExchangeInputRef(
                        kind="external_message",
                        step_id=None,
                        role="tool_call",
                        tool_call_id=tuid or None,
                        content_version=ver,
                        content_key=ek,
                    )
                )
        scratch.current_input_step_ids.append(sid)
        return

    if item.thinking:
        ek, ver, _ = ctx.versions.register_external("reasoning", item.thinking)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="external_message",
                step_id=None,
                role="reasoning",
                content_version=ver,
                content_key=ek,
            )
        )
    if item.text:
        ek, ver, _ = ctx.versions.register_external("assistant", item.text)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="external_message",
                step_id=None,
                role="assistant",
                content_version=ver,
                content_key=ek,
            )
        )
    for tub in item.tool_use_blocks:
        tuid = str(tub.get("id") or "")
        ek, ver, _ = ctx.versions.register_external("tool_call", tub)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="external_message",
                step_id=None,
                role="tool_call",
                tool_call_id=tuid or None,
                content_version=ver,
                content_key=ek,
            )
        )


def _replay_assistant_msg(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    item: NormalizedInputItem,
) -> None:
    if item.tool_use_blocks or item.thinking or ctx.adapter.protocol_name == "claude_messages":
        _replay_bundled_assistant_msg(ctx, scratch, item)
        return
    txt = item.text
    exact_cands = ctx.assistant_steps_by_sig.get(content_signature(txt), [])
    lookahead_sid = (
        ctx.call_id_to_step_id.get(item.lookahead_call_id) if item.lookahead_call_id else None
    )
    sid = _match_step_by_sig_or_lookahead(
        exact_cands, scratch.used_assistant_msg_steps, scratch.last_agent_step_id, lookahead_sid
    )
    if sid is not None:
        scratch.used_assistant_msg_steps.add(sid)
        scratch.last_agent_step_id = max(scratch.last_agent_step_id, sid)
        ver, omitted = ctx.versions.register(make_content_version_key("step_message", sid), txt)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="step_message",
                step_id=sid,
                role="assistant",
                content_version=ver,
                omitted_blob_ids=omitted,
            )
        )
        scratch.current_input_step_ids.append(sid)
    else:
        ext_key, ver, omitted = ctx.versions.register_external("assistant", txt)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="external_message",
                step_id=None,
                role="assistant",
                content_version=ver,
                omitted_blob_ids=omitted,
                content_key=ext_key,
            )
        )


def _replay_tool_call(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    item: NormalizedInputItem,
) -> None:
    call_id = item.call_id
    sid = ctx.call_id_to_step_id.get(call_id)
    if sid is not None:
        scratch.last_agent_step_id = max(scratch.last_agent_step_id, sid)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="step_tool_call",
                step_id=sid,
                tool_call_id=call_id,
                content_version=1,
            )
        )
        scratch.current_input_step_ids.append(sid)
    else:
        ext_key, ver, _ = ctx.versions.register_external("tool_call", item.raw_item)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="external_message",
                step_id=None,
                role="tool_call",
                tool_call_id=call_id or None,
                content_version=ver,
                content_key=ext_key,
            )
        )


def _replay_tool_result(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    item: NormalizedInputItem,
) -> None:
    from traj_store.ingest.stages.contracts import extract_snapshot_ids_from_text

    call_id = item.call_id
    sid = ctx.call_id_to_step_id.get(call_id)
    if sid is not None:
        is_first = call_id not in ctx.recorded_obs_for_call
        obs_ids_c: list[str] = []
        img_shas_c: list[str] = []
        c_val, c_notes = ctx.adapter.convert_content(
            item.content_raw,
            session_dir=ctx.sdir,
            media_registry=ctx.media_registry,
            source_role="tool_output",
            step_id=sid,
            tool_call_id=call_id,
            register_observations=is_first,
            obs_ids_out=obs_ids_c if is_first else None,
            image_sha256s_out=img_shas_c if is_first else None,
        )
        ctx.completeness_notes.extend(c_notes)
        ver, omitted = ctx.versions.register(
            make_content_version_key("step_tool_result", sid, call_id), c_val
        )
        if omitted:
            scratch.input_dropped_blobs = True
        if is_first:
            ctx.recorded_obs_for_call.add(call_id)
            ctx.obs_ids_by_call_id[call_id] = obs_ids_c
            ctx.wire_output_img_shas_by_call[call_id] = img_shas_c
            ctx.wire_output_snaps_by_call[call_id] = extract_snapshot_ids_from_text(
                content_plain_text_for_snaps(c_val), ctx.art.alias_to_snapshot
            )
            res_entry: dict[str, Any] = {"source_call_id": call_id, "content": c_val}
            if item.is_error:
                res_entry["extra"] = {"is_error": True}
            ctx.steps[sid - 1].setdefault("observation", {"results": []})["results"].append(res_entry)
        scratch.ex_input_refs.append(
            ExchangeInputRef(
                kind="step_tool_result",
                step_id=sid,
                tool_call_id=call_id,
                content_version=ver,
                omitted_blob_ids=omitted,
            )
        )
        scratch.current_input_step_ids.append(sid)
        return

    unmapped_key = call_id or content_signature(item.content_raw)
    first_unm = unmapped_key not in ctx.recorded_unmapped_obs_keys
    c_val, c_notes = ctx.adapter.convert_content(
        item.content_raw,
        session_dir=ctx.sdir,
        media_registry=ctx.media_registry,
        source_role="tool_output",
        step_id=max(1, len(ctx.steps)),
        tool_call_id=call_id or None,
        register_observations=first_unm,
    )
    if first_unm:
        ctx.recorded_unmapped_obs_keys.add(unmapped_key)
    ctx.completeness_notes.extend(c_notes)
    ext_key, ver, omitted = ctx.versions.register_external("tool_result", c_val)
    scratch.ex_input_refs.append(
        ExchangeInputRef(
            kind="external_message",
            step_id=None,
            role="tool_result",
            tool_call_id=call_id or None,
            content_version=ver,
            omitted_blob_ids=omitted,
            content_key=ext_key,
        )
    )


def _build_context_policy_decision(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    turn: RawTurn,
    *,
    is_chained: bool,
) -> ContextPolicyDecision:
    raw_ctx_policy = turn.meta.get("context_policy")
    ctx_name = (
        str(raw_ctx_policy.get("name"))
        if isinstance(raw_ctx_policy, dict) and raw_ctx_policy.get("name")
        else ctx.meta_resolved["context_policy_name"]
    )
    dropped_ids: list[str] = []
    if isinstance(raw_ctx_policy, dict) and isinstance(raw_ctx_policy.get("dropped_item_ids"), list):
        dropped_ids.extend(str(x) for x in raw_ctx_policy["dropped_item_ids"])
    if scratch.eff_idx > 0 and not is_chained and ctx.prev_input_step_ids:
        cur_set = set(scratch.current_input_step_ids)
        for prev_sid in ctx.prev_input_step_ids:
            if prev_sid not in cur_set:
                marker = f"step:{prev_sid}"
                if marker not in dropped_ids:
                    dropped_ids.append(marker)
    ctx_truncated = bool(
        (isinstance(raw_ctx_policy, dict) and raw_ctx_policy.get("truncated"))
        or dropped_ids
        or scratch.input_dropped_blobs
    )
    if ctx_truncated:
        ctx.context_reset_indices.append(scratch.eff_idx)
    return ContextPolicyDecision(name=ctx_name, truncated=ctx_truncated, dropped_item_ids=dropped_ids)


def _emit_turn_output_step(
    ctx: _ReplayContext,
    scratch: _TurnReplayScratch,
    turn: RawTurn,
    *,
    ex_http_attempts: int,
    tools_sha: str,
    ctx_decision: ContextPolicyDecision,
    ttft_ms: float | None,
    latency_s: float | None,
    all_failed_mode: bool,
) -> None:
    if all_failed_mode and turn.output is None:
        ctx.exchange_records.append(
            ExchangeRecord(
                exchange_index=turn.index,
                exchange_id=turn.exchange_id,
                http_attempts=ex_http_attempts,
                provider_response_id=turn.provider_response_id,
                previous_response_id=turn.previous_response_id,
                tool_definitions_sha256=tools_sha,
                context_policy=ctx_decision,
                input_refs=scratch.ex_input_refs,
                output_step_id=None,
                usage=turn.usage,
                status=turn.status,
                partial=True,
                ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
                latency_s=round(latency_s, 6) if latency_s is not None else None,
            )
        )
        return

    out_step_id = len(ctx.steps) + 1
    out_parts = list(turn.output.assistant_parts) if turn.output else []
    assistant_text = "\n\n".join(out_parts)
    reasoning_text = turn.output.reasoning_text if turn.output else None

    step_tool_calls: list[dict[str, Any]] = []
    output_chain_refs: list[ExchangeInputRef] = []
    if reasoning_text is not None:
        output_chain_refs.append(
            ExchangeInputRef(kind="step_reasoning", step_id=out_step_id, content_version=1)
        )
    if assistant_text:
        output_chain_refs.append(
            ExchangeInputRef(
                kind="step_message", step_id=out_step_id, role="assistant", content_version=1
            )
        )

    for tc in turn.output.tool_calls if turn.output else ():
        resolved_args = resolve_snapshot_aliases(tc.arguments, ctx.art.alias_to_snapshot)
        step_tool_calls.append(
            {
                "tool_call_id": tc.tool_call_id,
                "function_name": tc.function_name,
                "arguments": tc.arguments,
                "extra": {
                    "raw_arguments_text": tc.raw_arguments_text,
                    "resolved_arguments": resolved_args,
                },
            }
        )
        if tc.tool_call_id:
            ctx.call_id_to_step_id[tc.tool_call_id] = out_step_id
            output_chain_refs.append(
                ExchangeInputRef(
                    kind="step_tool_call",
                    step_id=out_step_id,
                    tool_call_id=tc.tool_call_id,
                    content_version=1,
                )
            )
            if tc.tool_call_id not in ctx.seen_wire_call_ids:
                ctx.seen_wire_call_ids.add(tc.tool_call_id)
                ctx.wire_call_specs_in_order.append(
                    (tc.tool_call_id, tc.function_name, tc.arguments, resolved_args)
                )

    step_metrics: dict[str, Any] | None = None
    if any(
        v is not None
        for v in (turn.usage.input_tokens, turn.usage.output_tokens, turn.usage.cached_tokens)
    ):
        step_metrics = {}
        if turn.usage.input_tokens is not None:
            step_metrics["prompt_tokens"] = turn.usage.input_tokens
        if turn.usage.output_tokens is not None:
            step_metrics["completion_tokens"] = turn.usage.output_tokens
        if turn.usage.cached_tokens is not None:
            step_metrics["cached_tokens"] = turn.usage.cached_tokens

    raw_ctx_policy = turn.meta.get("context_policy")
    explicit_copied = bool(
        turn.meta.get("is_copied_context") is True
        or (isinstance(raw_ctx_policy, dict) and raw_ctx_policy.get("is_copied_context") is True)
    )
    step_extra: dict[str, Any] = {
        "exchange_id": turn.exchange_id,
        "provider_response_id": turn.provider_response_id,
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "latency_s": round(latency_s, 6) if latency_s is not None else None,
        "reasoning_tokens": turn.usage.reasoning_tokens,
        "http_attempts": ex_http_attempts,
        "context_policy_truncated": ctx_decision.truncated,
    }
    if turn.output and turn.output.extra:
        step_extra.update(turn.output.extra)

    req = turn.request or {}
    agent_step: dict[str, Any] = {
        "step_id": out_step_id,
        "source": "agent",
        "model_name": str(req.get("model") or ctx.meta_resolved["model"]),
        "message": assistant_text,
        "extra": step_extra,
    }
    ts_iso = ts_to_iso(turn.meta.get("finished_at") or turn.meta.get("started_at"))
    if ts_iso is not None:
        agent_step["timestamp"] = ts_iso
    if reasoning_text is not None:
        agent_step["reasoning_content"] = reasoning_text
    if step_tool_calls:
        agent_step["tool_calls"] = step_tool_calls
    if step_metrics is not None:
        agent_step["metrics"] = step_metrics
    if explicit_copied:
        agent_step["is_copied_context"] = True
    ctx.steps.append(agent_step)

    if reasoning_text is not None:
        ctx.reasoning_steps_by_sig.setdefault(content_signature(reasoning_text), []).append(
            out_step_id
        )
        ctx.versions.register(make_content_version_key("step_reasoning", out_step_id), reasoning_text)
    if assistant_text:
        ctx.assistant_steps_by_sig.setdefault(content_signature(assistant_text), []).append(
            out_step_id
        )
        for part_txt in out_parts:
            psig = content_signature(part_txt)
            if out_step_id not in ctx.assistant_steps_by_sig.get(psig, []):
                ctx.assistant_steps_by_sig.setdefault(psig, []).append(out_step_id)
        ctx.versions.register(make_content_version_key("step_message", out_step_id), assistant_text)

    ctx.exchange_records.append(
        ExchangeRecord(
            exchange_index=turn.index,
            exchange_id=turn.exchange_id,
            http_attempts=ex_http_attempts,
            provider_response_id=turn.provider_response_id,
            previous_response_id=turn.previous_response_id,
            tool_definitions_sha256=tools_sha,
            context_policy=ctx_decision,
            input_refs=scratch.ex_input_refs,
            output_step_id=out_step_id,
            usage=turn.usage,
            status=turn.status,
            partial=turn.partial,
            ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
            latency_s=round(latency_s, 6) if latency_s is not None else None,
        )
    )
    if turn.provider_response_id:
        ctx.chain_refs_by_response_id[turn.provider_response_id] = (
            scratch.ex_input_refs + output_chain_refs
        )
    next_expected = list(scratch.current_input_step_ids)
    if reasoning_text is not None or assistant_text or step_tool_calls:
        next_expected.append(out_step_id)
    ctx.prev_input_step_ids = list(dict.fromkeys(next_expected))


def _replay_single_turn(
    ctx: _ReplayContext,
    eff_idx: int,
    turn: RawTurn,
    ex_http_attempts: int,
    tools_sha: str,
    *,
    all_failed_mode: bool,
) -> tuple[str, ...]:
    scratch = _TurnReplayScratch(eff_idx=eff_idx)
    prev_resp_id_str = turn.previous_response_id
    is_chained = prev_resp_id_str is not None
    inherited_chain = False
    if prev_resp_id_str and prev_resp_id_str in ctx.chain_refs_by_response_id:
        inherited = [
            ref.model_copy(deep=True) for ref in ctx.chain_refs_by_response_id[prev_resp_id_str]
        ]
        scratch.ex_input_refs.extend(inherited)
        for ref in inherited:
            if ref.step_id is not None:
                scratch.current_input_step_ids.append(ref.step_id)
        inherited_chain = True

    _replay_top_system(ctx, scratch, turn, inherited_chain=inherited_chain)
    turn_sigs, converted_users, user_sig_positions = _precompute_turn_input_signatures(ctx, turn)

    for item_idx, item in enumerate(turn.input_items):
        kind = item.kind
        if kind == "system_msg":
            _replay_system_msg(ctx, scratch, item)
        elif kind == "user_msg":
            _replay_user_msg(ctx, scratch, item_idx, item, converted_users, user_sig_positions)
        elif kind == "reasoning":
            _replay_reasoning(ctx, scratch, item)
        elif kind == "assistant_msg":
            _replay_assistant_msg(ctx, scratch, item)
        elif kind == "tool_call":
            _replay_tool_call(ctx, scratch, item)
        elif kind == "tool_result":
            _replay_tool_result(ctx, scratch, item)

    ctx_decision = _build_context_policy_decision(ctx, scratch, turn, is_chained=is_chained)
    ttft_ms, latency_s = _resolve_exchange_timing(turn.exchange_id, turn.meta, ctx.art)
    _emit_turn_output_step(
        ctx,
        scratch,
        turn,
        ex_http_attempts=ex_http_attempts,
        tools_sha=tools_sha,
        ctx_decision=ctx_decision,
        ttft_ms=ttft_ms,
        latency_s=latency_s,
        all_failed_mode=all_failed_mode,
    )
    return turn_sigs


def run_stage2_turns(
    stage1: Stage1Artifacts,
    adapter: WireAdapter,
) -> Stage2Turns:
    """Execute Stage 2: decode turns, accumulate billing, and replay ATIF steps with O(N) indexing."""
    sdir = stage1.session_dir
    wire_dir = sdir / adapter.wire_subdir
    if not wire_dir.is_dir():
        raise adapter.error_cls(f"Missing {adapter.wire_subdir}/ directory in {sdir}")

    raw_turns = adapter.decode_turns(sdir)
    if not raw_turns:
        raise adapter.error_cls(f"No exchange_* directories found in {wire_dir}")

    thread_turns = _select_main_thread_turns(wire_dir, raw_turns)
    sel = _select_effective_turns(
        thread_turns,
        adapter,
        stop_reason=stage1.identity.get("stop_reason"),
    )
    baseline_tools, baseline_tools_sha, per_ex_tools_sha, tool_schema_changed = (
        _check_tool_schema_constancy(sel.effective_entries)
    )
    if tool_schema_changed:
        sel.train_issues.append("tool_schema_changed")

    ctx = _ReplayContext(
        sdir=sdir,
        adapter=adapter,
        art=stage1.artifacts,
        meta_resolved=stage1.identity,
        completeness_notes=list(sel.completeness_notes),
    )
    all_turn_sigs: list[tuple[str, ...]] = []
    for eff_idx, (turn, ex_http_attempts) in enumerate(sel.effective_entries):
        sigs = _replay_single_turn(
            ctx,
            eff_idx,
            turn,
            ex_http_attempts,
            per_ex_tools_sha[eff_idx],
            all_failed_mode=sel.all_failed_mode,
        )
        all_turn_sigs.append(sigs)

    if not ctx.steps:
        ctx.steps.append(
            {
                "step_id": 1,
                "source": "system",
                "message": f"[partial {adapter.empty_fallback_label} session {sdir.name}: all exchanges failed]",
            }
        )

    wire_specs = tuple(
        WireToolCallSpec(
            wire_call_id=cid,
            function_name=fname,
            arguments=args,
            resolved_arguments=rargs,
            output_image_sha256s=tuple(ctx.wire_output_img_shas_by_call.get(cid, ())),
            output_snapshot_ids=tuple(ctx.wire_output_snaps_by_call.get(cid, ())),
            has_wire_output=(cid in ctx.recorded_obs_for_call),
        )
        for cid, fname, args, rargs in ctx.wire_call_specs_in_order
    )

    return Stage2Turns(
        turns=tuple(t for t, _att in sel.effective_entries),
        input_signatures=tuple(all_turn_sigs),
        provider_wire_complete=sel.provider_wire_complete,
        training_wire_complete=sel.training_wire_complete,
        wire_capture_mode=sel.wire_capture_mode,
        context_reset_indices=tuple(ctx.context_reset_indices),
        wire_tool_calls=wire_specs,
        billing=sel.billing,
        steps=ctx.steps,
        exchanges=tuple(ctx.exchange_records),
        content_versions=ctx.versions.pruned_versions(),
        media_registry=ctx.media_registry,
        obs_ids_by_call_id=ctx.obs_ids_by_call_id,
        recorded_obs_for_call=frozenset(ctx.recorded_obs_for_call),
        call_id_to_step_id=dict(ctx.call_id_to_step_id),
        baseline_tools=baseline_tools,
        baseline_tools_sha=baseline_tools_sha,
        tool_schema_changed=tool_schema_changed,
        stripped_tools=tuple(sel.stripped_tools),
        completeness_notes=ctx.completeness_notes,
        train_issues=sel.train_issues,
        any_partial=sel.any_partial,
        any_missing_wire=sel.any_missing_wire,
        all_failed_mode=sel.all_failed_mode,
    )
