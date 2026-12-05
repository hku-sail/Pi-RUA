"""Pluggable SFT exporter registry (`openai_messages` | `ms_swift` | `atif_dir` | `qwen3_sft`)."""

from __future__ import annotations

from traj_store.exporters.base import (
    EpisodeExporter,
    ExportError,
    ExportFormat,
    ExportOptions,
    ExportReport,
    ExportToolsConflictError,
    ImageExportMode,
    ImagePathMode,
    build_canonical_turn_sequence,
    effective_image_path_mode,
    extract_media_uri_blob_id,
    normalize_external_event,
    resolve_blob_url,
)
from traj_store.exporters.ms_swift import MsSwiftExporter, convert_bundle_to_ms_swift
from traj_store.exporters.openai_messages import (
    OpenAIMessagesExporter,
    convert_bundle_to_openai_messages,
)
from traj_store.exporters.qwen3_sft import (
    SOURCE_NAME as QWEN3_SFT_SOURCE_NAME,
)
from traj_store.exporters.qwen3_sft import (
    Qwen3SftExporter,
    convert_bundle_to_qwen3_sft,
    count_qwen3_tokens,
    render_qwen3_sft_sample,
    smart_resize_vision_tokens,
)

EXPORTER_REGISTRY: dict[str, EpisodeExporter] = {
    "openai_messages": OpenAIMessagesExporter(),
    "ms_swift": MsSwiftExporter(),
    "qwen3_sft": Qwen3SftExporter(),
}


def get_exporter(fmt: ExportFormat) -> EpisodeExporter:
    """Return the registered `EpisodeExporter` for a JSONL export format."""
    exporter = EXPORTER_REGISTRY.get(fmt)
    if exporter is None:
        raise ExportError(f"No JSONL EpisodeExporter registered for format: {fmt!r}")
    return exporter


__all__ = [
    "EXPORTER_REGISTRY",
    "EpisodeExporter",
    "ExportError",
    "ExportFormat",
    "ExportOptions",
    "ExportReport",
    "ExportToolsConflictError",
    "ImageExportMode",
    "ImagePathMode",
    "MsSwiftExporter",
    "OpenAIMessagesExporter",
    "QWEN3_SFT_SOURCE_NAME",
    "Qwen3SftExporter",
    "build_canonical_turn_sequence",
    "convert_bundle_to_ms_swift",
    "convert_bundle_to_openai_messages",
    "convert_bundle_to_qwen3_sft",
    "count_qwen3_tokens",
    "effective_image_path_mode",
    "extract_media_uri_blob_id",
    "get_exporter",
    "normalize_external_event",
    "render_qwen3_sft_sample",
    "resolve_blob_url",
    "smart_resize_vision_tokens",
]
