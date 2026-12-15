"""Stage 3: Deterministic 3-tier tool-call alignment linking wire calls to internal ToolResults."""

from __future__ import annotations

from traj_store.alignment import align_tool_calls
from traj_store.ingest.stages.contracts import Stage1Artifacts, Stage2Turns, Stage3Aligned


def run_stage3_alignment(
    stage1: Stage1Artifacts,
    stage2: Stage2Turns,
) -> Stage3Aligned:
    """Execute Stage 3: deterministic 3-tier tool call alignment."""
    alignment = align_tool_calls(
        list(stage2.wire_tool_calls),
        stage1.artifacts.internal_tool_results,
        activity_bridge=stage1.artifacts.activity_bridge,
        alias_to_snapshot=stage1.artifacts.alias_to_snapshot,
    )
    return Stage3Aligned(
        alignment=alignment,
        enriched_steps=tuple(stage2.steps),
        exchanges=stage2.exchanges,
        content_versions=stage2.content_versions,
    )
