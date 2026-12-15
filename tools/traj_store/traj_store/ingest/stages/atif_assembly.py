"""Stage 5: ATIF-v1.8 trajectory assembly, wire completeness/trainability grading, and EpisodeRecord build."""

from __future__ import annotations

import hashlib
from typing import Any

from traj_store.alignment import InternalToolResultSpec
from traj_store.ingest.stages.contracts import (
    IngestOptions,
    Stage1Artifacts,
    Stage2Turns,
    Stage3Aligned,
    Stage4Media,
)
from traj_store.models import (
    CompletenessLevel,
    EpisodeRecord,
    compute_episode_content_sha256,
    validate_atif_dict,
)


def _compute_effective_prompt_sha256(stage1: Stage1Artifacts, steps: list[dict[str, Any]]) -> str:
    art = stage1.artifacts
    harness_sha = art.effective_harness.get("effective_prompt_sha256")
    if harness_sha:
        return str(harness_sha)
    if art.effective_prompt_text is not None:
        return hashlib.sha256(art.effective_prompt_text.encode("utf-8")).hexdigest()
    if steps and steps[0].get("source") == "system":
        return hashlib.sha256(str(steps[0].get("message") or "").encode("utf-8")).hexdigest()
    return ""


def _resolve_effective_skills(stage1: Stage1Artifacts) -> list[str]:
    art = stage1.artifacts
    skills = list(art.effective_harness.get("effective_skills") or [])
    if not skills and isinstance(art.effective_skills.get("effective_skills"), list):
        skills = [
            str(s.get("name"))
            for s in art.effective_skills["effective_skills"]
            if isinstance(s, dict) and s.get("name")
        ]
    return skills


def _build_final_metrics(stage1: Stage1Artifacts, stage2: Stage2Turns, num_turns: int) -> dict[str, Any]:
    b = stage2.billing
    cache_hit_ratio: float | None = None
    if b.saw_input and b.cum_input > 0 and b.saw_cached:
        cache_hit_ratio = round(b.cum_cached / b.cum_input, 6)
    final_metrics: dict[str, Any] = {
        "total_steps": num_turns,
        "extra": {
            "total_tokens": b.cum_total if b.saw_total else None,
            "peak_prompt_tokens": b.peak_prompt_tokens,
            "total_reasoning_tokens": b.cum_reasoning if b.saw_reasoning else None,
            "usage_unknown_attempts": b.usage_unknown_attempts,
            "billing_attempts_total": b.billing_http_attempts,
            "billing_retries": b.billing_retries,
            "elapsed_s": stage1.identity["elapsed_s"],
            "cache_hit_ratio": cache_hit_ratio,
        },
    }
    if b.saw_input:
        final_metrics["total_prompt_tokens"] = b.cum_input
    if b.saw_output:
        final_metrics["total_completion_tokens"] = b.cum_output
    if b.saw_cached:
        final_metrics["total_cached_tokens"] = b.cum_cached
    return final_metrics


def _internal_result_reports_episode_ended(spec: InternalToolResultSpec) -> bool:
    """Return True when a matched internal tool result reports native episode termination."""
    if spec.success is False:
        return False
    if spec.stop_reason == "native_end":
        return True
    output = spec.output
    if not isinstance(output, dict):
        return False
    if output.get("call_ok", True) is not True:
        return False
    if output.get("ended") is True:
        return True
    state = output.get("state")
    if isinstance(state, dict) and state.get("ended") is True:
        return True
    rem = output.get("remaining_steps")
    if isinstance(rem, int) and not isinstance(rem, bool) and rem <= 0:
        return True
    feedback = output.get("feedback")
    if isinstance(feedback, dict) and feedback.get("stop_reason") == "native_end":
        return True
    return False


def _classify_orphan_tool_calls(
    orphan_calls: list[str],
    *,
    steps: list[dict[str, Any]],
    call_id_to_step_id: dict[str, int],
    matched_results_by_wire_id: dict[str, InternalToolResultSpec],
    stop_reason: Any,
    completeness_notes: list[str],
) -> bool:
    """Mark executed terminal episode-ending calls, or return True to flag partial."""
    last_agent_step = next((s for s in reversed(steps) if s.get("source") == "agent"), None)
    last_agent_sid = int(last_agent_step["step_id"]) if last_agent_step is not None else None
    all_on_last_step = (
        last_agent_sid is not None
        and all(call_id_to_step_id.get(cid) == last_agent_sid for cid in orphan_calls)
    )
    matched_orphans = {
        cid: matched_results_by_wire_id[cid]
        for cid in orphan_calls
        if cid in matched_results_by_wire_id
    }
    all_matched = len(matched_orphans) == len(orphan_calls)
    any_reported_ended = any(
        _internal_result_reports_episode_ended(spec) for spec in matched_orphans.values()
    )
    if (
        last_agent_step is not None
        and all_on_last_step
        and all_matched
        and (any_reported_ended or stop_reason == "episode_ended")
    ):
        for tc in last_agent_step.get("tool_calls") or []:
            cid = str(tc.get("tool_call_id") or "")
            if cid in matched_orphans:
                tc_extra = tc.setdefault("extra", {})
                tc_extra["executed_terminal_call"] = True
                if _internal_result_reports_episode_ended(matched_orphans[cid]):
                    tc_extra["terminal_episode_ended"] = True
        completeness_notes.append(f"terminal_episode_ended_calls:{len(orphan_calls)}")
        return False
    completeness_notes.append(f"orphan_tool_calls:{len(orphan_calls)}")
    return True


def run_stage5_atif_assembly(
    stage1: Stage1Artifacts,
    stage2: Stage2Turns,
    stage3: Stage3Aligned,
    stage4: Stage4Media,
    *,
    options: IngestOptions | None = None,
) -> EpisodeRecord:
    """Execute Stage 5: assemble validated ATIF-v1.8 trajectory and canonical EpisodeRecord."""
    opts = options or IngestOptions()
    meta_resolved = stage1.identity
    art = stage1.artifacts
    steps = list(stage3.enriched_steps)
    exchanges = list(stage3.exchanges)
    blobs = stage4.registry.blobs
    observations = stage4.registry.observations

    completeness_notes = list(stage2.completeness_notes)
    train_issues = list(stage2.train_issues)
    any_partial = stage2.any_partial

    orphan_calls = [
        spec.wire_call_id
        for spec in stage2.wire_tool_calls
        if spec.wire_call_id not in stage2.recorded_obs_for_call
    ]
    if orphan_calls and _classify_orphan_tool_calls(
        orphan_calls,
        steps=steps,
        call_id_to_step_id=stage2.call_id_to_step_id,
        matched_results_by_wire_id=stage3.alignment.matched_results_by_wire_id,
        stop_reason=meta_resolved.get("stop_reason"),
        completeness_notes=completeness_notes,
    ):
        any_partial = True

    has_wire = stage2.provider_wire_complete or stage2.training_wire_complete
    any_missing_wire = stage2.any_missing_wire or not has_wire
    completeness: CompletenessLevel = (
        "partial"
        if (any_partial or any_missing_wire or stage2.all_failed_mode)
        else "wire_complete"
    )
    if meta_resolved["oracle_assisted"]:
        train_issues.append("oracle_assisted")
    if any_missing_wire:
        train_issues.append("missing_wire_payloads")

    has_agent_turn = any(s.get("source") == "agent" for s in steps)
    trainable = (
        has_agent_turn
        and not stage2.all_failed_mode
        and not stage2.tool_schema_changed
        and not meta_resolved["oracle_assisted"]
        and not any_missing_wire
        and completeness in {"wire_complete", "partial"}
        and len(steps) >= 2
    )

    effective_tools_sha256 = str(
        art.effective_tools.get("effective_tools_sha256")
        or art.effective_harness.get("effective_tools_sha256")
        or stage2.baseline_tools_sha
        or ""
    )
    effective_prompt_sha256 = _compute_effective_prompt_sha256(stage1, steps)
    effective_skills_list = _resolve_effective_skills(stage1)
    num_turns = sum(1 for s in steps if s.get("source") == "agent")
    final_metrics = _build_final_metrics(stage1, stage2, num_turns)

    agent_extra: dict[str, Any] = {
        "backend": meta_resolved["backend"],
        "provider_profile": meta_resolved["provider_profile"],
        "interaction_mode": meta_resolved["interaction_mode"],
        "sdk_tools_mode": meta_resolved["sdk_tools_mode"],
        "context_policy": meta_resolved["context_policy_name"],
        "effective_tools_sha256": effective_tools_sha256,
        "wire_tool_definitions_sha256": stage2.baseline_tools_sha or "",
        "effective_skills": effective_skills_list,
        "stripped_tools": list(stage2.stripped_tools),
    }
    if opts.embed_legacy_atif_extra:
        agent_extra["tool_definitions"] = stage2.baseline_tools

    traj_extra: dict[str, Any] = {
        "traj_store_format_version": meta_resolved["format_version"],
        "run_id": meta_resolved["run_id"],
        "episode_id": meta_resolved["episode_id"],
        "attempt_id": meta_resolved["attempt_id"],
        "episode_file_key": meta_resolved["episode_file_key"],
        "source_session_dir": stage1.session_dir.name,
        "completeness": completeness,
        "wire_capture_mode": stage2.wire_capture_mode,
        "completeness_notes": completeness_notes,
        "alignment_summary": stage3.alignment.summary.model_dump(mode="json"),
        "benchmark": meta_resolved["benchmark"],
        "suite": meta_resolved["suite"],
        "task": meta_resolved["task"],
        "task_sha256": meta_resolved["task_sha256"],
        "seed": meta_resolved["seed"],
        "repeat": meta_resolved["repeat"],
        "harness_schema_version": meta_resolved["harness_schema_version"],
        "resolved_harness_sha256": meta_resolved["resolved_harness_sha256"],
        "coord_convention": meta_resolved["coord_convention"],
        "effective_prompt_sha256": effective_prompt_sha256,
        "effective_harness": art.effective_harness,
        "snapshot_aliases": art.alias_to_snapshot,
        "content_versions": stage3.content_versions,
        "outcome": {
            "task_success": meta_resolved["task_success"],
            "accepted": meta_resolved["accepted"],
            "reward": meta_resolved["reward"],
            "failure_category": meta_resolved["failure_category"],
            "stop_reason": meta_resolved["stop_reason"],
            "native_steps": meta_resolved["native_steps"],
            "max_steps": meta_resolved["max_steps"],
            "chain_completed_len": meta_resolved["chain_completed_len"],
            "oracle_assisted": meta_resolved["oracle_assisted"],
            "trainable": trainable,
            "train_issues": train_issues,
        },
        "viz": {"video_relpath": stage1.video_relpath},
    }
    if opts.embed_legacy_atif_extra:
        traj_extra["exchanges"] = [ex.model_dump(mode="json") for ex in exchanges]
        traj_extra["image_observations"] = [obs.model_dump(mode="json") for obs in observations]

    trajectory_dict: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": stage1.episode_key,
        "agent": {
            "name": meta_resolved["agent_name"],
            "version": meta_resolved["agent_version"],
            "model_name": meta_resolved["model"],
            "tool_definitions": stage2.baseline_tools,
            "extra": agent_extra,
        },
        "steps": steps,
        "final_metrics": final_metrics,
        "extra": traj_extra,
    }
    validate_atif_dict(trajectory_dict)

    extra_payload: dict[str, Any] = {
        "video_relpath": stage1.video_relpath,
        "source_session_dir": stage1.session_dir.name,
        "wire_capture_mode": stage2.wire_capture_mode,
        "completeness_notes": completeness_notes,
        "train_issues": train_issues,
    }
    content_sha = compute_episode_content_sha256(
        trajectory=trajectory_dict,
        exchanges=exchanges,
        media_blobs=blobs,
        image_observations=observations,
        depth_observations=[],
        extra=extra_payload,
    )

    b = stage2.billing
    return EpisodeRecord(
        episode_key=stage1.episode_key,
        episode_file_key=stage1.episode_file_key,
        episode_content_sha256=content_sha,
        revision=1,
        run_id=meta_resolved["run_id"],
        episode_id=meta_resolved["episode_id"],
        attempt_id=meta_resolved["attempt_id"],
        benchmark=meta_resolved["benchmark"],
        suite=meta_resolved["suite"],
        task=meta_resolved["task"],
        seed=meta_resolved["seed"],
        repeat=meta_resolved["repeat"],
        model=meta_resolved["model"],
        backend=meta_resolved["backend"],
        protocol=meta_resolved["protocol"],
        harness_schema_version=meta_resolved["harness_schema_version"],
        resolved_harness_sha256=meta_resolved["resolved_harness_sha256"],
        effective_tools_sha256=effective_tools_sha256,
        effective_prompt_sha256=effective_prompt_sha256,
        completeness=completeness,
        calibration_precision=stage1.episode_cal_precision,
        alignment_matched=stage3.alignment.summary.matched,
        alignment_ambiguous=stage3.alignment.summary.ambiguous,
        alignment_unmatched=stage3.alignment.summary.unmatched,
        task_success=meta_resolved["task_success"],
        accepted=meta_resolved["accepted"],
        trainable=trainable,
        oracle_assisted=meta_resolved["oracle_assisted"],
        reward=meta_resolved["reward"],
        chain_completed_len=meta_resolved["chain_completed_len"],
        failure_category=meta_resolved["failure_category"],
        num_turns=num_turns,
        num_tool_calls=len(stage2.wire_tool_calls),
        num_steps=meta_resolved["native_steps"],
        num_media_blobs=len(blobs),
        num_image_observations=len(observations),
        total_tokens=b.cum_total if b.saw_total else None,
        cumulative_input_tokens=b.cum_input if b.saw_input else None,
        peak_prompt_tokens=b.peak_prompt_tokens,
        cached_tokens=b.cum_cached if b.saw_cached else None,
        output_tokens=b.cum_output if b.saw_output else None,
        reasoning_tokens=b.cum_reasoning if b.saw_reasoning else None,
        billing_http_attempts=b.billing_http_attempts,
        usage_unknown_attempts=b.usage_unknown_attempts,
        elapsed_s=meta_resolved["elapsed_s"],
        created_at_utc=meta_resolved["created_at_utc"],
        trajectory=trajectory_dict,
        exchanges=exchanges,
        content_versions=stage3.content_versions,
        media_blobs=blobs,
        image_observations=observations,
        extra=extra_payload,
    )
