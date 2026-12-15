"""ms-swift multimodal SFT exporter."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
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


def _content_to_swift(
    content: Any,
    blobs_by_id: dict[str, MediaBlob],
    images_out: list[str],
    *,
    episode_file_key: str,
    image_mode: ImageExportMode,
    image_path_mode: ImagePathMode,
    images_out_dir: Path,
    written_images: set[tuple[str, str]],
    inline_image_placeholders: bool,
) -> tuple[str, int]:
    if isinstance(content, str):
        return content, 0
    if not isinstance(content, list):
        return ("" if content is None else str(content)), 0

    text_parts: list[str] = []
    img_count = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            txt = str(part.get("text") or "")
            if txt:
                text_parts.append(txt)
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
            images_out.append(url)
            img_count += 1
            if inline_image_placeholders:
                text_parts.append("<image>")
    return "\n".join(text_parts), img_count


def _validate_swift_messages(
    messages: list[dict[str, Any]],
    images: list[str],
    episode_key: str,
    *,
    msg_tool_call_ids: list[str | None] | None = None,
    terminal_call_ids: frozenset[str] = frozenset(),
) -> None:
    total_placeholders = sum(str(m.get("content") or "").count("<image>") for m in messages)
    if total_placeholders != len(images):
        raise ExportError(
            f"ms-swift <image> placeholder mismatch in {episode_key}: "
            f"placeholders={total_placeholders}, images={len(images)}"
        )

    idx = 0
    while idx < len(messages):
        if messages[idx]["role"] == "tool_response":
            raise ExportError(f"Unexpected orphan tool_response at index {idx} in {episode_key}")
        if messages[idx]["role"] == "tool_call":
            block_cids: list[str] = []
            c_cnt = 0
            while idx < len(messages) and messages[idx]["role"] == "tool_call":
                if msg_tool_call_ids is not None and idx < len(msg_tool_call_ids):
                    block_cids.append(str(msg_tool_call_ids[idx] or ""))
                c_cnt += 1
                idx += 1
            r_cnt = 0
            while idx < len(messages) and messages[idx]["role"] == "tool_response":
                r_cnt += 1
                idx += 1
            if (
                r_cnt == 0
                and idx == len(messages)
                and block_cids
                and set(block_cids).issubset(terminal_call_ids)
            ):
                continue
            if c_cnt != r_cnt:
                raise ExportError(
                    f"ms-swift adjacent tool_call/tool_response mismatch in {episode_key}: "
                    f"{c_cnt} vs {r_cnt}"
                )
            continue
        idx += 1

    if not any(m["role"] in {"assistant", "tool_call"} for m in messages):
        raise ExportError(f"No trainable output remains in {episode_key}")


@dataclass
class _SwiftBuilderState:
    messages: list[dict[str, Any]] = field(default_factory=list)
    msg_tool_call_ids: list[str | None] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    system_chunks: list[str] = field(default_factory=list)
    system_images: list[str] = field(default_factory=list)
    call_name_by_id: dict[str, str] = field(default_factory=dict)
    pending_reasoning: list[str] = field(default_factory=list)
    pending_assistant_text: list[str] = field(default_factory=list)
    pending_tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def flush_assistant(self) -> None:
        if not self.pending_reasoning and not self.pending_assistant_text and not self.pending_tool_calls:
            return
        text_body = "\n\n".join(t for t in self.pending_assistant_text if t)
        if self.pending_reasoning:
            think = "<think>\n" + "\n\n".join(self.pending_reasoning) + "\n</think>"
            combined = f"{think}\n\n{text_body}" if text_body else think
        else:
            combined = text_body
        if combined:
            self.messages.append({"role": "assistant", "content": combined})
            self.msg_tool_call_ids.append(None)
        for tc_id, tc_msg in self.pending_tool_calls:
            self.messages.append(tc_msg)
            self.msg_tool_call_ids.append(tc_id)
        self.pending_reasoning.clear()
        self.pending_assistant_text.clear()
        self.pending_tool_calls.clear()


def _apply_swift_event(
    state: _SwiftBuilderState,
    ev: dict[str, Any],
    *,
    blobs_by_id: dict[str, MediaBlob],
    episode_file_key: str,
    image_mode: ImageExportMode,
    image_path_mode: ImagePathMode,
    images_out_dir: Path,
    written_images: set[tuple[str, str]],
) -> None:
    kind = ev.get("kind")
    if kind == "reasoning":
        txt = str(ev.get("content") or "").strip()
        if txt:
            state.pending_reasoning.append(txt)
        return

    if kind == "message":
        role = str(ev.get("role") or "user")
        target_imgs = state.system_images if role in {"system", "developer"} else state.images
        if role in {"system", "developer", "user"}:
            state.flush_assistant()
        txt, _ = _content_to_swift(
            ev.get("content"),
            blobs_by_id,
            target_imgs,
            episode_file_key=episode_file_key,
            image_mode=image_mode,
            image_path_mode=image_path_mode,
            images_out_dir=images_out_dir,
            written_images=written_images,
            inline_image_placeholders=True,
        )
        if role in {"system", "developer"}:
            if txt:
                state.system_chunks.append(txt)
        elif role == "user":
            state.messages.append({"role": "user", "content": txt})
            state.msg_tool_call_ids.append(None)
        elif role == "assistant" and txt:
            state.pending_assistant_text.append(txt)
        return

    if kind == "tool_call":
        cid = str(ev.get("tool_call_id") or "")
        fname = str(ev.get("function_name") or "")
        state.call_name_by_id[cid] = fname
        state.pending_tool_calls.append(
            (
                cid,
                {
                    "role": "tool_call",
                    "content": json.dumps(
                        {"name": fname, "arguments": ev.get("arguments") or {}},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                },
            )
        )
        return

    if kind == "tool_result":
        state.flush_assistant()
        cid = str(ev.get("tool_call_id") or "")
        fname = state.call_name_by_id.get(cid, "")
        txt, img_cnt = _content_to_swift(
            ev.get("content"),
            blobs_by_id,
            state.images,
            episode_file_key=episode_file_key,
            image_mode=image_mode,
            image_path_mode=image_path_mode,
            images_out_dir=images_out_dir,
            written_images=written_images,
            inline_image_placeholders=False,
        )
        payload: dict[str, Any] = {"name": fname, "content": txt}
        if img_cnt > 0:
            payload["images"] = "<image>" * img_cnt
        state.messages.append(
            {
                "role": "tool_response",
                "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            }
        )
        state.msg_tool_call_ids.append(None)


def convert_bundle_to_ms_swift(
    bundle: EpisodeBundle,
    *,
    image_mode: ImageExportMode = "files",
    image_path_mode: ImagePathMode = "relative",
    images_out_dir: Path,
    written_images: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Convert episode to ms-swift format (messages, JSON-encoded tools string, ordered images list)."""
    events, partial, terminal_call_ids = build_canonical_turn_sequence(bundle)
    blobs_by_id = {b.blob_id: b for b in (bundle.media_blobs or [])}
    written = written_images if written_images is not None else set()
    state = _SwiftBuilderState()

    for ev in events:
        _apply_swift_event(
            state,
            ev,
            blobs_by_id=blobs_by_id,
            episode_file_key=bundle.episode_file_key,
            image_mode=image_mode,
            image_path_mode=image_path_mode,
            images_out_dir=images_out_dir,
            written_images=written,
        )

    state.flush_assistant()
    if state.system_chunks:
        state.messages.insert(0, {"role": "system", "content": "\n\n".join(state.system_chunks)})
        state.msg_tool_call_ids.insert(0, None)
        if state.system_images:
            state.images = state.system_images + state.images

    _validate_swift_messages(
        state.messages,
        state.images,
        bundle.episode_key,
        msg_tool_call_ids=state.msg_tool_call_ids,
        terminal_call_ids=terminal_call_ids,
    )

    agent = bundle.trajectory.get("agent") or {}
    tools = agent.get("tool_definitions") or (agent.get("extra") or {}).get("tool_definitions") or []

    return {
        "messages": state.messages,
        "tools": json.dumps(tools, ensure_ascii=False, separators=(",", ":")),
        "images": state.images,
        "metadata": {
            "episode_key": bundle.episode_key,
            "partial": partial,
            "effective_tools_sha256": bundle.scalars.get("effective_tools_sha256"),
        },
    }


class MsSwiftExporter:
    """`EpisodeExporter` producing ms-swift multimodal JSONL samples."""

    @property
    def fmt(self) -> ExportFormat:
        return "ms_swift"

    def convert_bundle(
        self,
        bundle: EpisodeBundle,
        *,
        output_dir: Path,
        options: ExportOptions,
        written_images: set[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            convert_bundle_to_ms_swift(
                bundle,
                image_mode=options.image_mode,
                image_path_mode=options.image_path_mode,
                images_out_dir=output_dir / "images",
                written_images=written_images,
            )
        ]
