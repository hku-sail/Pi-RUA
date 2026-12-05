"""OpenAI Multimodal Messages SFT exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from traj_store.exporters.base import (
    ExportError,
    ExportFormat,
    ExportOptions,
    ImageExportMode,
    ImagePathMode,
    build_canonical_turn_sequence,
    extract_media_uri_blob_id,
    resolve_blob_url,
)
from traj_store.models import EpisodeBundle, MediaBlob


def _content_to_openai(
    content: Any,
    blobs_by_id: dict[str, MediaBlob],
    *,
    episode_file_key: str,
    image_mode: ImageExportMode,
    image_path_mode: ImagePathMode,
    images_out_dir: Path,
    written_images: set[tuple[str, str]],
) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)

    out_parts: list[dict[str, Any]] = []
    has_image = False
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            out_parts.append({"type": "text", "text": str(part.get("text") or "")})
        elif ptype == "image":
            src = part.get("source")
            path = src.get("path") if isinstance(src, dict) else None
            bid = extract_media_uri_blob_id(path) if isinstance(path, str) else None
            if bid is None or bid not in blobs_by_id:
                raise ExportError(f"Episode {episode_file_key} references missing media blob: {path!r}")
            url = resolve_blob_url(
                blobs_by_id[bid],
                episode_file_key=episode_file_key,
                image_mode=image_mode,
                image_path_mode=image_path_mode,
                images_out_dir=images_out_dir,
                written_images=written_images,
            )
            has_image = True
            out_parts.append({"type": "image_url", "image_url": {"url": url}})

    if not out_parts:
        return ""
    if not has_image:
        return "\n".join(p["text"] for p in out_parts)
    return out_parts


def _validate_openai_turn_adjacency(
    messages: list[dict[str, Any]],
    episode_key: str,
    *,
    terminal_tool_call_ids: frozenset[str] = frozenset(),
) -> None:
    """Validate strict OpenAI Chat Completions turn-level tool_calls -> immediately following tool messages."""
    idx = 0
    n = len(messages)
    while idx < n:
        msg = messages[idx]
        if msg["role"] == "tool":
            raise ExportError(
                f"Unexpected orphan tool message at index {idx} in {episode_key} "
                f"(tool_call_id={msg.get('tool_call_id')!r})"
            )
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            expected_ids = [tc["id"] for tc in msg["tool_calls"]]
            found_ids: list[str] = []
            j = idx + 1
            while j < n and messages[j]["role"] == "tool":
                found_ids.append(str(messages[j].get("tool_call_id") or ""))
                j += 1
            if (
                j == n
                and not found_ids
                and expected_ids
                and set(expected_ids).issubset(terminal_tool_call_ids)
            ):
                idx = j
                continue
            if sorted(expected_ids) != sorted(found_ids):
                raise ExportError(
                    f"Adjacent tool_calls/tool mismatch at message {idx} in {episode_key}: "
                    f"expected={expected_ids}, found={found_ids}"
                )
            idx = j
            continue
        idx += 1


def _extract_assistant_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(p.get("text") or "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


def convert_bundle_to_openai_messages(
    bundle: EpisodeBundle,
    *,
    image_mode: ImageExportMode = "files",
    image_path_mode: ImagePathMode = "relative",
    images_out_dir: Path,
    written_images: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Convert an `EpisodeBundle` into canonical OpenAI Multimodal Chat Completions messages + tools."""
    events, partial, terminal_call_ids = build_canonical_turn_sequence(bundle)
    blobs_by_id = {b.blob_id: b for b in (bundle.media_blobs or [])}
    written = written_images if written_images is not None else set()
    messages: list[dict[str, Any]] = []
    call_name_by_id: dict[str, str] = {}

    pending_reasoning: list[str] = []
    pending_assistant_text: list[str] = []
    pending_tool_calls: list[dict[str, Any]] = []

    def flush_assistant() -> None:
        if not pending_reasoning and not pending_assistant_text and not pending_tool_calls:
            return
        non_empty_text = [t for t in pending_assistant_text if t]
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": (
                "\n\n".join(non_empty_text)
                if non_empty_text
                else (None if pending_tool_calls else "")
            ),
        }
        if pending_reasoning:
            msg["reasoning_content"] = "\n\n".join(pending_reasoning)
        if pending_tool_calls:
            msg["tool_calls"] = list(pending_tool_calls)
        messages.append(msg)
        pending_reasoning.clear()
        pending_assistant_text.clear()
        pending_tool_calls.clear()

    for ev in events:
        kind = ev.get("kind")
        if kind == "reasoning":
            txt = str(ev.get("content") or "").strip()
            if txt:
                pending_reasoning.append(txt)
        elif kind == "message":
            role = str(ev.get("role") or "user")
            if role == "assistant":
                joined = _extract_assistant_text(ev.get("content"))
                if joined:
                    pending_assistant_text.append(joined)
            else:
                flush_assistant()
                mapped_role = "system" if role in {"system", "developer"} else "user"
                oai_content = _content_to_openai(
                    ev.get("content"),
                    blobs_by_id,
                    episode_file_key=bundle.episode_file_key,
                    image_mode=image_mode,
                    image_path_mode=image_path_mode,
                    images_out_dir=images_out_dir,
                    written_images=written,
                )
                messages.append({"role": mapped_role, "content": oai_content})
        elif kind == "tool_call":
            cid = str(ev.get("tool_call_id") or "")
            fname = str(ev.get("function_name") or "")
            raw_args = ev.get("raw_arguments_text")
            args_str = (
                raw_args
                if isinstance(raw_args, str) and raw_args.strip()
                else json.dumps(ev.get("arguments") or {}, ensure_ascii=False, separators=(",", ":"))
            )
            call_name_by_id[cid] = fname
            pending_tool_calls.append(
                {
                    "id": cid,
                    "type": "function",
                    "function": {"name": fname, "arguments": args_str},
                }
            )
        elif kind == "tool_result":
            flush_assistant()
            cid = str(ev.get("tool_call_id") or "")
            oai_content = _content_to_openai(
                ev.get("content"),
                blobs_by_id,
                episode_file_key=bundle.episode_file_key,
                image_mode=image_mode,
                image_path_mode=image_path_mode,
                images_out_dir=images_out_dir,
                written_images=written,
            )
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": cid,
                "content": oai_content,
            }
            if cid in call_name_by_id:
                tool_msg["name"] = call_name_by_id[cid]
            messages.append(tool_msg)

    flush_assistant()
    _validate_openai_turn_adjacency(
        messages, bundle.episode_key, terminal_tool_call_ids=terminal_call_ids
    )
    if not any(m["role"] == "assistant" for m in messages):
        raise ExportError(f"No trainable assistant turns remain in {bundle.episode_key}")

    agent = bundle.trajectory.get("agent") or {}
    tools = agent.get("tool_definitions") or (agent.get("extra") or {}).get("tool_definitions") or []

    return {
        "messages": messages,
        "tools": tools,
        "metadata": {
            "episode_key": bundle.episode_key,
            "episode_file_key": bundle.episode_file_key,
            "run_id": bundle.scalars.get("run_id"),
            "episode_id": bundle.scalars.get("episode_id"),
            "task": bundle.scalars.get("task"),
            "task_success": bundle.scalars.get("task_success"),
            "partial": partial,
            "effective_tools_sha256": bundle.scalars.get("effective_tools_sha256"),
            "backend": bundle.scalars.get("backend"),
            "model": bundle.scalars.get("model"),
        },
    }


class OpenAIMessagesExporter:
    """`EpisodeExporter` producing OpenAI Multimodal Chat Completions JSONL samples."""

    @property
    def fmt(self) -> ExportFormat:
        return "openai_messages"

    def convert_bundle(
        self,
        bundle: EpisodeBundle,
        *,
        output_dir: Path,
        options: ExportOptions,
        written_images: set[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            convert_bundle_to_openai_messages(
                bundle,
                image_mode=options.image_mode,
                image_path_mode=options.image_path_mode,
                images_out_dir=output_dir / "images",
                written_images=written_images,
            )
        ]
