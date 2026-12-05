"""Shared exporter protocol, options, error types, and canonical ATIF turn-sequence builder."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from traj_store.atif_io import _blob_filename
from traj_store.config import atomic_write_bytes
from traj_store.ingest.protocol import qualify_tool_name
from traj_store.models import EpisodeBundle, MediaBlob, reconstruct_exchange_context

ExportFormat = Literal["openai_messages", "ms_swift", "atif_dir", "qwen3_sft"]
ImageExportMode = Literal["files", "base64"]
ImagePathMode = Literal["relative", "absolute", "base64"]


class ExportError(ValueError):
    """Base error raised when dataset export fails validation."""


class ExportToolsConflictError(ExportError):
    """Raised when selected episodes have conflicting or missing `effective_tools_sha256`."""


@dataclass(frozen=True, slots=True)
class ExportOptions:
    """Configuration options for pluggable `EpisodeExporter` implementations."""

    fmt: ExportFormat = "openai_messages"
    only_success: bool = False
    only_trainable: bool = True
    require_same_tools_sha256: bool = True
    allow_oracle_assisted: bool = False
    image_mode: ImageExportMode = "files"
    image_path_mode: ImagePathMode = "relative"
    max_seq_tokens: int | None = None
    vision_patch_factor: int = 28
    image_max_pixels: int = 602112
    reasoning_effort: Literal["xhigh", "medium", "low", "none"] = "medium"
    thinking_mode: Literal["preserve", "strip"] = "preserve"
    require_reasoning: bool = False
    allow_partial: bool = True
    max_images: int | None = None
    max_chars: int | None = None
    tokenizer_json: Path | str | None = None


@dataclass(frozen=True)
class ExportReport:
    output_dir: Path
    fmt: ExportFormat
    exported_episodes: int
    exported_samples: int
    skipped_episodes: dict[str, str]
    effective_tools_sha256: str | None
    dataset_path: Path | None
    manifest_path: Path
    warnings: list[str] = field(default_factory=list)


class EpisodeExporter(Protocol):
    """Pluggable exporter converting one `EpisodeBundle` into zero or more JSONL records."""

    @property
    def fmt(self) -> ExportFormat: ...

    def convert_bundle(
        self,
        bundle: EpisodeBundle,
        *,
        output_dir: Path,
        options: ExportOptions,
        written_images: set[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]: ...


def effective_image_path_mode(
    *,
    image_mode: ImageExportMode = "files",
    image_path_mode: ImagePathMode = "relative",
) -> ImagePathMode:
    if image_mode == "base64" or image_path_mode == "base64":
        return "base64"
    return image_path_mode


def resolve_blob_url(
    blob: MediaBlob,
    *,
    episode_file_key: str,
    image_mode: ImageExportMode,
    images_out_dir: Path,
    written_images: set[tuple[str, str]],
    image_path_mode: ImagePathMode = "relative",
) -> str:
    mode = effective_image_path_mode(image_mode=image_mode, image_path_mode=image_path_mode)
    if mode == "base64":
        b64 = base64.b64encode(blob.data).decode("ascii")
        return f"data:{blob.media_type};base64,{b64}"
    fname = _blob_filename(blob)
    rel = f"images/{episode_file_key}/{fname}"
    target_path = images_out_dir / episode_file_key / fname
    key = (episode_file_key, fname)
    if key not in written_images:
        atomic_write_bytes(target_path, blob.data)
        written_images.add(key)
    if mode == "absolute":
        return str(target_path.resolve())
    return rel


def extract_media_uri_blob_id(path: str) -> str | None:
    if path.startswith("media://"):
        return path[len("media://") :]
    return None


def _parse_external_tool_call_args(raw: dict[str, Any]) -> tuple[dict[str, Any], str]:
    if raw.get("type") == "custom_tool_call":
        raw_text = str(raw.get("input") or "")
        return {"input": raw_text}, raw_text
    if "input" in raw and isinstance(raw["input"], dict):
        args_dict = dict(raw["input"])
        return args_dict, json.dumps(args_dict, ensure_ascii=False, separators=(",", ":"))
    raw_args = raw.get("arguments")
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            parsed = {"_raw": raw_args}
        args_dict = parsed if isinstance(parsed, dict) else {"_value": parsed}
        return args_dict, raw_args
    if isinstance(raw_args, dict):
        args_dict = dict(raw_args)
        return args_dict, json.dumps(args_dict, ensure_ascii=False, separators=(",", ":"))
    return {}, "{}"


def normalize_external_event(item: dict[str, Any]) -> dict[str, Any]:
    """Convert `external_message` entries carrying `tool_call` / `tool_result` into canonical events."""
    if item.get("kind") != "message":
        return item
    role = item.get("role")
    if role == "tool_call":
        raw = item.get("content")
        if isinstance(raw, dict):
            cid = str(item.get("tool_call_id") or raw.get("call_id") or raw.get("id") or "")
            fname = qualify_tool_name(str(raw.get("name") or ""), raw.get("namespace"))
            args_dict, raw_text = _parse_external_tool_call_args(raw)
            return {
                "kind": "tool_call",
                "step_id": item.get("step_id"),
                "tool_call_id": cid,
                "function_name": fname,
                "arguments": args_dict,
                "raw_arguments_text": raw_text,
            }
    elif role == "tool_result":
        return {
            "kind": "tool_result",
            "step_id": item.get("step_id"),
            "tool_call_id": item.get("tool_call_id") or "",
            "content": item.get("content"),
        }
    return item


def _append_agent_step_events(events: list[dict[str, Any]], step: dict[str, Any], sid: int) -> None:
    if step.get("reasoning_content"):
        events.append({"kind": "reasoning", "step_id": sid, "content": step["reasoning_content"]})
    if step.get("message"):
        events.append(
            {"kind": "message", "role": "assistant", "step_id": sid, "content": step["message"]}
        )
    for tc in step.get("tool_calls") or []:
        tc_extra = tc.get("extra") or {}
        events.append(
            {
                "kind": "tool_call",
                "step_id": sid,
                "tool_call_id": tc["tool_call_id"],
                "function_name": tc["function_name"],
                "arguments": tc.get("arguments", {}),
                "raw_arguments_text": tc_extra.get("raw_arguments_text"),
                "executed_terminal_call": bool(tc_extra.get("executed_terminal_call")),
            }
        )
    for obs_res in (step.get("observation") or {}).get("results") or []:
        events.append(
            {
                "kind": "tool_result",
                "step_id": sid,
                "tool_call_id": obs_res.get("source_call_id"),
                "content": obs_res.get("content"),
            }
        )


def _events_from_steps_fallback(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for step in steps:
        if step.get("is_copied_context") is True:
            continue
        sid = int(step["step_id"])
        src = step.get("source")
        if src == "system":
            role = (step.get("extra") or {}).get("source_role") or "system"
            events.append(
                {"kind": "message", "role": role, "step_id": sid, "content": step.get("message", "")}
            )
        elif src == "user":
            events.append(
                {"kind": "message", "role": "user", "step_id": sid, "content": step.get("message", "")}
            )
        elif src == "agent":
            _append_agent_step_events(events, step, sid)
    return events


def _detect_terminal_call_ids(
    events: list[dict[str, Any]],
    answered_call_ids: set[str],
) -> frozenset[str]:
    last_step_id = events[-1].get("step_id") if events else None
    if last_step_id is None:
        return frozenset()
    last_step_tool_calls = [
        ev
        for ev in events
        if ev.get("kind") == "tool_call"
        and ev.get("step_id") == last_step_id
        and ev.get("tool_call_id")
    ]
    if (
        last_step_tool_calls
        and all(
            ev.get("executed_terminal_call") is True
            and str(ev["tool_call_id"]) not in answered_call_ids
            for ev in last_step_tool_calls
        )
        and not any(
            ev.get("step_id") == last_step_id and ev.get("kind") == "tool_result"
            for ev in events
        )
    ):
        return frozenset(str(ev["tool_call_id"]) for ev in last_step_tool_calls)
    return frozenset()


def _prune_and_truncate_orphan_tool_events(
    events: list[dict[str, Any]],
    partial: bool,
) -> tuple[list[dict[str, Any]], bool, frozenset[str]]:
    present_call_ids = {
        str(ev["tool_call_id"])
        for ev in events
        if ev.get("kind") == "tool_call" and ev.get("tool_call_id")
    }
    filtered_events: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("kind") == "tool_result" and str(ev.get("tool_call_id") or "") not in present_call_ids:
            partial = True
            continue
        filtered_events.append(ev)

    answered_call_ids = {
        str(ev["tool_call_id"])
        for ev in filtered_events
        if ev.get("kind") == "tool_result" and ev.get("tool_call_id")
    }
    terminal_call_ids = _detect_terminal_call_ids(filtered_events, answered_call_ids)
    orphan_call_ids = {
        str(ev["tool_call_id"])
        for ev in filtered_events
        if ev.get("kind") == "tool_call"
        and ev.get("tool_call_id")
        and str(ev["tool_call_id"]) not in answered_call_ids
        and str(ev["tool_call_id"]) not in terminal_call_ids
    }
    if not orphan_call_ids:
        return filtered_events, partial, terminal_call_ids

    partial = True
    terminal_call_ids = frozenset()
    orphan_step_ids = {
        ev.get("step_id")
        for ev in filtered_events
        if ev.get("kind") == "tool_call" and str(ev.get("tool_call_id")) in orphan_call_ids
    }
    cut_idx = len(filtered_events)
    for idx, ev in enumerate(filtered_events):
        if ev.get("kind") in {"reasoning", "message", "tool_call"} and (
            (ev.get("step_id") is not None and ev.get("step_id") in orphan_step_ids)
            or (ev.get("kind") == "tool_call" and str(ev.get("tool_call_id")) in orphan_call_ids)
        ):
            cut_idx = idx
            break
    return filtered_events[:cut_idx], partial, terminal_call_ids


def build_canonical_turn_sequence(
    bundle: EpisodeBundle,
) -> tuple[list[dict[str, Any]], bool, frozenset[str]]:
    """Build canonical training event sequence from exchanges (or steps fallback for training_only)."""
    traj = bundle.trajectory
    steps = traj.get("steps") or []
    steps_by_id = {int(s["step_id"]): s for s in steps if "step_id" in s}
    cv = (traj.get("extra") or {}).get("content_versions") or {}
    copied_step_ids = {int(s["step_id"]) for s in steps if s.get("is_copied_context") is True}

    partial = bundle.scalars.get("completeness") == "partial"
    valid_exchanges = [ex for ex in bundle.exchanges if ex.output_step_id is not None]

    if valid_exchanges:
        last_ex = valid_exchanges[-1]
        if last_ex.partial or any(ex.context_policy.truncated for ex in valid_exchanges):
            partial = True
        events: list[dict[str, Any]] = []
        for item in reconstruct_exchange_context(traj, last_ex, cv):
            sid = item.get("step_id")
            if sid is not None and int(sid) in copied_step_ids:
                continue
            events.append(normalize_external_event(item))

        assert last_ex.output_step_id is not None
        out_sid = int(last_ex.output_step_id)
        if out_sid not in copied_step_ids and out_sid in steps_by_id:
            _append_agent_step_events(events, steps_by_id[out_sid], out_sid)
    else:
        events = _events_from_steps_fallback(steps)

    return _prune_and_truncate_orphan_tool_events(events, partial)
