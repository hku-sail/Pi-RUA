"""Backend & completeness detection, WireAdapter registry, and unified session ingest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from traj_store.ingest.pipeline import (
    IngestOptions,
    SessionArtifacts,
    compute_canonical_sha256,
    determine_episode_calibration_precision,
    load_session_artifacts,
    resolve_episode_identity_and_meta,
    run_ingest_pipeline,
    safe_resolve_session_relpath,
)
from traj_store.ingest.protocol import WireAdapter
from traj_store.ingest.wire_claude import (
    CLAUDE_ADAPTER,
    ClaudeWireAdapter,
    ingest_claude_session,
    parse_claude_response_body,
)
from traj_store.ingest.wire_codex import (
    CODEX_ADAPTER,
    CodexWireAdapter,
    ingest_codex_session,
    parse_responses_body,
)
from traj_store.ingest.wire_pi_agent import (
    PI_AGENT_ADAPTER,
    PiAgentWireAdapter,
    ingest_pi_agent_session,
)
from traj_store.media import MediaRegistry
from traj_store.models import (
    EpisodeRecord,
    ExchangeUsage,
    compute_episode_content_sha256,
    validate_atif_dict,
)

WIRE_ADAPTERS: tuple[WireAdapter, ...] = (CODEX_ADAPTER, CLAUDE_ADAPTER, PI_AGENT_ADAPTER)


def _read_last_jsonl_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def _build_train_user_step(
    sdir: Path,
    step_id: int,
    content: str,
    image_paths: list[Any],
    img_cursor: int,
    media_registry: MediaRegistry,
) -> tuple[dict[str, Any], int]:
    if "<image>" not in content:
        return {"step_id": step_id, "source": "user", "message": content}, img_cursor

    segments = content.split("<image>")
    parts: list[dict[str, Any]] = []
    obs_ids_user: list[str] = []
    for idx_seg, seg in enumerate(segments):
        if seg:
            parts.append({"type": "text", "text": seg})
        if idx_seg < len(segments) - 1 and img_cursor < len(image_paths):
            rel = image_paths[img_cursor]
            img_cursor += 1
            resolved = safe_resolve_session_relpath(sdir, str(rel))
            if resolved is not None:
                blob = media_registry.register_file(resolved)
                obs = media_registry.add_observation(
                    blob_id=blob.blob_id,
                    source_role="user_initial",
                    step_id=step_id,
                )
                obs_ids_user.append(obs.obs_id)
                parts.append(
                    {
                        "type": "image",
                        "source": {
                            "media_type": blob.media_type,
                            "path": f"media://{blob.blob_id}",
                        },
                    }
                )
    u_step: dict[str, Any] = {
        "step_id": step_id,
        "source": "user",
        "message": parts if parts else content,
    }
    if obs_ids_user:
        u_step["extra"] = {"obs_ids": obs_ids_user}
    return u_step, img_cursor


def _append_train_tool_response(
    sdir: Path,
    pending_agent_step: dict[str, Any],
    content: str,
    image_paths: list[Any],
    img_cursor: int,
    media_registry: MediaRegistry,
) -> int:
    try:
        parsed_tr = json.loads(content)
    except ValueError:
        parsed_tr = {"content": content}
    tcs = pending_agent_step.get("tool_calls") or []
    existing_res = (pending_agent_step.get("observation") or {}).get("results") or []
    src_cid = tcs[len(existing_res)]["tool_call_id"] if len(existing_res) < len(tcs) else None

    parts: list[dict[str, Any]] = []
    text_part = str(parsed_tr.get("content") or "")
    if text_part:
        parts.append({"type": "text", "text": text_part})
    img_markers = str(parsed_tr.get("images") or "").count("<image>")
    for _ in range(img_markers):
        if img_cursor >= len(image_paths):
            break
        rel = image_paths[img_cursor]
        img_cursor += 1
        resolved = safe_resolve_session_relpath(sdir, str(rel))
        if resolved is not None:
            blob = media_registry.register_file(resolved)
            media_registry.add_observation(
                blob_id=blob.blob_id,
                source_role="tool_output",
                step_id=pending_agent_step["step_id"],
                tool_call_id=src_cid,
            )
            parts.append(
                {
                    "type": "image",
                    "source": {
                        "media_type": blob.media_type,
                        "path": f"media://{blob.blob_id}",
                    },
                }
            )
    obs_content: Any = parts if any(p["type"] == "image" for p in parts) else text_part
    pending_agent_step.setdefault("observation", {"results": []})["results"].append(
        {"source_call_id": src_cid, "content": obs_content}
    )
    return img_cursor


def _replay_train_messages(
    sdir: Path,
    messages: list[Any],
    image_paths: list[Any],
    model_name: str,
    media_registry: MediaRegistry,
) -> tuple[list[dict[str, Any]], int]:
    steps: list[dict[str, Any]] = []
    pending_agent_step: dict[str, Any] | None = None
    call_counter = 0
    img_cursor = 0

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role == "system":
            steps.append(
                {
                    "step_id": len(steps) + 1,
                    "source": "system",
                    "message": content,
                    "extra": {"source_role": "system"},
                }
            )
        elif role == "user":
            u_step, img_cursor = _build_train_user_step(
                sdir, len(steps) + 1, content, image_paths, img_cursor, media_registry
            )
            steps.append(u_step)
        elif role == "assistant":
            pending_agent_step = {
                "step_id": len(steps) + 1,
                "source": "agent",
                "model_name": model_name,
                "message": content,
            }
            steps.append(pending_agent_step)
        elif role == "tool_call":
            try:
                parsed_tc = json.loads(content)
            except ValueError:
                parsed_tc = {}
            call_counter += 1
            tc_obj = {
                "tool_call_id": f"train_call_{call_counter:04d}",
                "function_name": str(parsed_tc.get("name") or ""),
                "arguments": parsed_tc.get("arguments")
                if isinstance(parsed_tc.get("arguments"), dict)
                else {},
            }
            if pending_agent_step is None or pending_agent_step.get("observation") is not None:
                pending_agent_step = {
                    "step_id": len(steps) + 1,
                    "source": "agent",
                    "model_name": model_name,
                    "message": "",
                }
                steps.append(pending_agent_step)
            pending_agent_step.setdefault("tool_calls", []).append(tc_obj)
        elif role == "tool_response" and pending_agent_step is not None:
            img_cursor = _append_train_tool_response(
                sdir, pending_agent_step, content, image_paths, img_cursor, media_registry
            )

    if not steps:
        steps.append({"step_id": 1, "source": "system", "message": ""})
    return steps, call_counter


def _ingest_training_only_session(
    sdir: Path,
    art: SessionArtifacts,
    sample: dict[str, Any],
    *,
    embed_legacy_atif_extra: bool = False,
) -> EpisodeRecord:
    """Fallback ingest when wire payloads were released but train.jsonl exists (`training_only`)."""
    messages = sample.get("messages") or []
    raw_tools = sample.get("tools")
    tools = json.loads(raw_tools) if isinstance(raw_tools, str) else (raw_tools or [])
    image_paths = sample.get("images") or []

    media_registry = MediaRegistry()
    meta_resolved = resolve_episode_identity_and_meta(art, default_backend="codex")
    steps, call_counter = _replay_train_messages(
        sdir, messages, image_paths, meta_resolved["model"], media_registry
    )

    tools_sha = str(
        art.effective_tools.get("effective_tools_sha256")
        or art.effective_harness.get("effective_tools_sha256")
        or compute_canonical_sha256(tools)
    )
    prompt_sha = str(
        art.effective_harness.get("effective_prompt_sha256")
        or hashlib.sha256(str(steps[0].get("message") or "").encode("utf-8")).hexdigest()
    )
    cal_prec = determine_episode_calibration_precision(
        meta_resolved["harness_schema_version"], art.has_any_calibration
    )
    video_rel = (
        f"viz/videos/{meta_resolved['episode_file_key']}.mp4"
        if (sdir / "environment" / "native" / "recording.mp4").is_file()
        else None
    )

    agent_extra: dict[str, Any] = {
        "backend": meta_resolved["backend"],
        "provider_profile": meta_resolved["provider_profile"],
        "effective_tools_sha256": tools_sha,
    }
    if embed_legacy_atif_extra:
        agent_extra["tool_definitions"] = tools

    traj_extra: dict[str, Any] = {
        "traj_store_format_version": meta_resolved["format_version"],
        "run_id": meta_resolved["run_id"],
        "episode_id": meta_resolved["episode_id"],
        "attempt_id": meta_resolved["attempt_id"],
        "episode_file_key": meta_resolved["episode_file_key"],
        "source_session_dir": sdir.name,
        "completeness": "training_only",
        "completeness_notes": ["ingested_from_train_jsonl_without_wire_requests"],
        "alignment_summary": {"matched": 0, "ambiguous": 0, "unmatched": call_counter},
        "benchmark": meta_resolved["benchmark"],
        "suite": meta_resolved["suite"],
        "task": meta_resolved["task"],
        "task_sha256": meta_resolved["task_sha256"],
        "seed": meta_resolved["seed"],
        "repeat": meta_resolved["repeat"],
        "harness_schema_version": meta_resolved["harness_schema_version"],
        "resolved_harness_sha256": meta_resolved["resolved_harness_sha256"],
        "coord_convention": meta_resolved["coord_convention"],
        "effective_prompt_sha256": prompt_sha,
        "effective_harness": art.effective_harness,
        "snapshot_aliases": art.alias_to_snapshot,
        "content_versions": {},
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
            "trainable": not meta_resolved["oracle_assisted"],
            "train_issues": ["training_only_no_wire_verification"],
        },
        "viz": {"video_relpath": video_rel},
    }
    if embed_legacy_atif_extra:
        traj_extra["exchanges"] = []
        traj_extra["image_observations"] = [
            o.model_dump(mode="json") for o in media_registry.observations
        ]

    trajectory_dict: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": meta_resolved["episode_key"],
        "agent": {
            "name": meta_resolved["agent_name"],
            "version": meta_resolved["agent_version"],
            "model_name": meta_resolved["model"],
            "tool_definitions": tools,
            "extra": agent_extra,
        },
        "steps": steps,
        "extra": traj_extra,
    }
    validate_atif_dict(trajectory_dict)
    extra_payload = {"video_relpath": video_rel, "source_session_dir": sdir.name}
    content_sha = compute_episode_content_sha256(
        trajectory=trajectory_dict,
        exchanges=[],
        media_blobs=media_registry.blobs,
        image_observations=media_registry.observations,
        depth_observations=[],
        extra=extra_payload,
    )
    return EpisodeRecord(
        episode_key=meta_resolved["episode_key"],
        episode_file_key=meta_resolved["episode_file_key"],
        episode_content_sha256=content_sha,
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
        effective_tools_sha256=tools_sha,
        effective_prompt_sha256=prompt_sha,
        completeness="training_only",
        calibration_precision=cal_prec,
        alignment_matched=0,
        alignment_ambiguous=0,
        alignment_unmatched=call_counter,
        task_success=meta_resolved["task_success"],
        accepted=meta_resolved["accepted"],
        trainable=not meta_resolved["oracle_assisted"],
        oracle_assisted=meta_resolved["oracle_assisted"],
        reward=meta_resolved["reward"],
        chain_completed_len=meta_resolved["chain_completed_len"],
        failure_category=meta_resolved["failure_category"],
        num_turns=sum(1 for s in steps if s["source"] == "agent"),
        num_tool_calls=call_counter,
        num_steps=meta_resolved["native_steps"],
        num_media_blobs=len(media_registry.blobs),
        num_image_observations=len(media_registry.observations),
        billing_http_attempts=0,
        usage_unknown_attempts=0,
        elapsed_s=meta_resolved["elapsed_s"],
        created_at_utc=meta_resolved["created_at_utc"],
        trajectory=trajectory_dict,
        exchanges=[],
        content_versions={},
        media_blobs=media_registry.blobs,
        image_observations=media_registry.observations,
        depth_observations=[],
        extra=extra_payload,
    )


def _ingest_events_only_session(
    sdir: Path,
    art: SessionArtifacts,
    *,
    embed_legacy_atif_extra: bool = False,
) -> EpisodeRecord:
    """Archive a session lacking wire traces and train.jsonl as `events_only` (`trainable=False`)."""
    meta_resolved = resolve_episode_identity_and_meta(art, default_backend="unknown")
    steps: list[dict[str, Any]] = []
    if art.effective_prompt_text:
        steps.append({"step_id": 1, "source": "system", "message": art.effective_prompt_text})
    instruction = art.session_opened_event.get("instruction") or art.session_start_event.get("task")
    if isinstance(instruction, str) and instruction:
        steps.append({"step_id": len(steps) + 1, "source": "user", "message": instruction})
    if not steps:
        steps.append(
            {
                "step_id": 1,
                "source": "system",
                "message": f"[events_only session {sdir.name}: no model exchanges recorded]",
            }
        )

    video_rel = (
        f"viz/videos/{meta_resolved['episode_file_key']}.mp4"
        if (sdir / "environment" / "native" / "recording.mp4").is_file()
        else None
    )
    traj_extra: dict[str, Any] = {
        "traj_store_format_version": meta_resolved["format_version"],
        "run_id": meta_resolved["run_id"],
        "episode_id": meta_resolved["episode_id"],
        "attempt_id": meta_resolved["attempt_id"],
        "episode_file_key": meta_resolved["episode_file_key"],
        "source_session_dir": sdir.name,
        "completeness": "events_only",
        "completeness_notes": ["no_wire_traces_or_train_jsonl"],
        "alignment_summary": {"matched": 0, "ambiguous": 0, "unmatched": 0},
        "benchmark": meta_resolved["benchmark"],
        "suite": meta_resolved["suite"],
        "task": meta_resolved["task"],
        "task_sha256": meta_resolved["task_sha256"],
        "seed": meta_resolved["seed"],
        "repeat": meta_resolved["repeat"],
        "harness_schema_version": meta_resolved["harness_schema_version"],
        "resolved_harness_sha256": meta_resolved["resolved_harness_sha256"],
        "coord_convention": meta_resolved["coord_convention"],
        "effective_harness": art.effective_harness,
        "snapshot_aliases": art.alias_to_snapshot,
        "content_versions": {},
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
            "trainable": False,
            "train_issues": ["events_only_no_model_exchanges"],
        },
        "viz": {"video_relpath": video_rel},
    }
    if embed_legacy_atif_extra:
        traj_extra["exchanges"] = []
        traj_extra["image_observations"] = []

    trajectory_dict: dict[str, Any] = {
        "schema_version": "ATIF-v1.8",
        "session_id": meta_resolved["episode_key"],
        "agent": {
            "name": meta_resolved["agent_name"],
            "version": meta_resolved["agent_version"],
            "model_name": meta_resolved["model"],
            "extra": {
                "backend": meta_resolved["backend"],
                "provider_profile": meta_resolved["provider_profile"],
            },
        },
        "steps": steps,
        "extra": traj_extra,
    }
    validate_atif_dict(trajectory_dict)
    extra_payload = {"video_relpath": video_rel, "source_session_dir": sdir.name}
    content_sha = compute_episode_content_sha256(
        trajectory=trajectory_dict,
        exchanges=[],
        media_blobs=[],
        image_observations=[],
        depth_observations=[],
        extra=extra_payload,
    )
    return EpisodeRecord(
        episode_key=meta_resolved["episode_key"],
        episode_file_key=meta_resolved["episode_file_key"],
        episode_content_sha256=content_sha,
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
        effective_tools_sha256=str(art.effective_tools.get("effective_tools_sha256") or ""),
        effective_prompt_sha256=str(art.effective_harness.get("effective_prompt_sha256") or ""),
        completeness="events_only",
        calibration_precision=determine_episode_calibration_precision(
            meta_resolved["harness_schema_version"], art.has_any_calibration
        ),
        task_success=meta_resolved["task_success"],
        accepted=meta_resolved["accepted"],
        trainable=False,
        oracle_assisted=meta_resolved["oracle_assisted"],
        reward=meta_resolved["reward"],
        chain_completed_len=meta_resolved["chain_completed_len"],
        failure_category=meta_resolved["failure_category"],
        num_turns=0,
        num_tool_calls=0,
        num_steps=meta_resolved["native_steps"],
        billing_http_attempts=0,
        usage_unknown_attempts=0,
        elapsed_s=meta_resolved["elapsed_s"],
        created_at_utc=meta_resolved["created_at_utc"],
        trajectory=trajectory_dict,
        exchanges=[],
        content_versions={},
        media_blobs=[],
        image_observations=[],
        depth_observations=[],
        extra=extra_payload,
    )


def detect_wire_adapter(session_dir: Path | str) -> WireAdapter | None:
    """Return the first registered WireAdapter that can handle `session_dir`, or None."""
    sdir = Path(session_dir)
    for adapter in WIRE_ADAPTERS:
        if adapter.can_handle(sdir):
            return adapter
    return None


def parse_usage(session_dir: Path | str) -> list[ExchangeUsage]:
    """Decode per-turn token usage from a session's wire payloads without running full ingest."""
    sdir = Path(session_dir)
    adapter = detect_wire_adapter(sdir)
    if adapter is None:
        return []
    return adapter.decode_usage(sdir)


def parse_provider_response_usage(
    response_bytes: bytes,
    *,
    is_claude: bool = False,
) -> dict[str, Any]:
    """Parse raw provider SSE/JSON bytes and return `{status, usage, normalized_usage}`.

    Reused by `exp_runner/reconcile.py` to avoid duplicating SSE/JSON protocol parsing.
    """
    if is_claude:
        parsed_c = parse_claude_response_body(response_bytes)
        return {
            "status": parsed_c.stop_reason or parsed_c.status,
            "usage": parsed_c.raw_usage,
            "normalized_usage": parsed_c.usage.model_dump(mode="json"),
        }
    parsed_x = parse_responses_body(response_bytes)
    return {
        "status": parsed_x.status,
        "usage": parsed_x.raw_usage,
        "normalized_usage": parsed_x.usage.model_dump(mode="json"),
    }


def ingest_session(
    session_dir: Path | str,
    *,
    run_meta: dict[str, Any] | None = None,
    embed_legacy_atif_extra: bool = False,
) -> EpisodeRecord:
    """Auto-detect backend and completeness level, returning a validated ATIF-v1.8 EpisodeRecord."""
    sdir = Path(session_dir)
    if not sdir.is_dir():
        raise FileNotFoundError(f"Session directory does not exist: {sdir}")

    art = load_session_artifacts(sdir, run_meta)

    adapter = detect_wire_adapter(sdir)
    if adapter is not None:
        return run_ingest_pipeline(
            sdir,
            adapter,
            run_meta=run_meta,
            artifacts=art,
            options=IngestOptions(embed_legacy_atif_extra=embed_legacy_atif_extra),
        )

    train_sample = _read_last_jsonl_dict(sdir / "train.jsonl")
    if train_sample is not None:
        return _ingest_training_only_session(
            sdir, art, train_sample, embed_legacy_atif_extra=embed_legacy_atif_extra
        )

    return _ingest_events_only_session(
        sdir, art, embed_legacy_atif_extra=embed_legacy_atif_extra
    )


__all__ = [
    "CLAUDE_ADAPTER",
    "CODEX_ADAPTER",
    "PI_AGENT_ADAPTER",
    "WIRE_ADAPTERS",
    "ClaudeWireAdapter",
    "CodexWireAdapter",
    "IngestOptions",
    "PiAgentWireAdapter",
    "WireAdapter",
    "detect_wire_adapter",
    "ingest_claude_session",
    "ingest_codex_session",
    "ingest_pi_agent_session",
    "ingest_session",
    "parse_provider_response_usage",
    "parse_usage",
]
