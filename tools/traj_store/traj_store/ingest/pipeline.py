"""Thin 5-stage ingest pipeline orchestrator.

Chains the unidirectional stages defined in `traj_store.ingest.stages`:
  Stage 1 (`discovery`)        -> `Stage1Artifacts`
  Stage 2 (`turns`)            -> `Stage2Turns`
  Stage 3 (`alignment`)        -> `Stage3Aligned`
  Stage 4 (`media_calibration`)-> `Stage4Media`
  Stage 5 (`atif_assembly`)    -> `EpisodeRecord`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from traj_store.ingest.protocol import (
    IMAGE_REF_KEY,
    IMAGE_REF_KEYS,
    WireAdapter,
    extract_image_ref,
    qualify_tool_name,
)
from traj_store.ingest.stages import (
    CONFLICTING_ACCEPTED_CATEGORIES,
    NON_ACCEPTED_CLASSIFICATIONS,
    VALID_CLASSIFICATIONS,
    BillingLedger,
    ExchangeTiming,
    IngestOptions,
    IngestStage,
    OutcomeClassification,
    SessionArtifacts,
    Stage1Artifacts,
    Stage2Turns,
    Stage3Aligned,
    Stage4Media,
    VersionRegistry,
    WireCaptureMode,
    convert_blocks_to_atif,
    count_unknown_attempts_for_exchange,
    determine_episode_calibration_precision,
    determine_harness_schema_version,
    enrich_aligned_steps_and_observations,
    is_immediate_retry_turn,
    load_session_artifacts,
    resolve_episode_identity_and_meta,
    run_stage1_discovery,
    run_stage2_turns,
    run_stage3_alignment,
    run_stage4_media_calibration,
    run_stage5_atif_assembly,
)
from traj_store.ingest.stages.contracts import (
    as_dict,
    compute_canonical_sha256,
    content_plain_text_for_snaps,
    content_signature,
    extract_snapshot_ids_from_text,
    extract_timing_from_dict,
    first_int,
    int_or_none,
    iter_wire_exchange_dirs,
    merge_usage,
    pick_monotonic_step,
    read_exchange_meta,
    read_maybe_gzip_bytes,
    read_wire_request_json,
    read_wire_response_bytes,
    resolve_agent_name,
    safe_resolve_session_relpath,
    ts_to_iso,
)
from traj_store.models import EpisodeRecord


def run_ingest_pipeline(
    session_dir: Path | str,
    adapter: WireAdapter,
    *,
    run_meta: dict[str, Any] | None = None,
    artifacts: SessionArtifacts | None = None,
    options: IngestOptions | None = None,
    embed_legacy_atif_extra: bool = False,
) -> EpisodeRecord:
    """Execute the 5-stage unidirectional ingest pipeline for a wire-captured session."""
    sdir = Path(session_dir)
    effective_options = (
        options if options is not None else IngestOptions(embed_legacy_atif_extra=embed_legacy_atif_extra)
    )
    stage1 = run_stage1_discovery(
        sdir,
        default_backend=adapter.backend_name,
        wire_subdir=adapter.wire_subdir,
        run_meta=run_meta,
        artifacts=artifacts,
        options=effective_options,
    )
    stage2 = run_stage2_turns(stage1, adapter)
    stage3 = run_stage3_alignment(stage1, stage2)
    stage4 = run_stage4_media_calibration(stage1, stage2, stage3)
    return run_stage5_atif_assembly(
        stage1,
        stage2,
        stage3,
        stage4,
        options=effective_options,
    )


__all__ = [
    "BillingLedger",
    "CONFLICTING_ACCEPTED_CATEGORIES",
    "ExchangeTiming",
    "IMAGE_REF_KEY",
    "IMAGE_REF_KEYS",
    "IngestOptions",
    "IngestStage",
    "NON_ACCEPTED_CLASSIFICATIONS",
    "OutcomeClassification",
    "SessionArtifacts",
    "Stage1Artifacts",
    "Stage2Turns",
    "Stage3Aligned",
    "Stage4Media",
    "VALID_CLASSIFICATIONS",
    "VersionRegistry",
    "WireCaptureMode",
    "as_dict",
    "compute_canonical_sha256",
    "content_plain_text_for_snaps",
    "content_signature",
    "convert_blocks_to_atif",
    "count_unknown_attempts_for_exchange",
    "determine_episode_calibration_precision",
    "determine_harness_schema_version",
    "enrich_aligned_steps_and_observations",
    "extract_image_ref",
    "extract_snapshot_ids_from_text",
    "extract_timing_from_dict",
    "first_int",
    "int_or_none",
    "is_immediate_retry_turn",
    "iter_wire_exchange_dirs",
    "load_session_artifacts",
    "merge_usage",
    "pick_monotonic_step",
    "qualify_tool_name",
    "read_exchange_meta",
    "read_maybe_gzip_bytes",
    "read_wire_request_json",
    "read_wire_response_bytes",
    "resolve_agent_name",
    "resolve_episode_identity_and_meta",
    "run_ingest_pipeline",
    "run_stage1_discovery",
    "run_stage2_turns",
    "run_stage3_alignment",
    "run_stage4_media_calibration",
    "run_stage5_atif_assembly",
    "safe_resolve_session_relpath",
    "ts_to_iso",
]
