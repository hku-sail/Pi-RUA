"""Tier-1 deterministic online working state package for manipulation episodes."""
from __future__ import annotations

from pi_rua.embodied.manipulation.working_state.extractors import (
    extract_anchored_points,
    extract_arm_cause_hint,
    extract_arm_cause_hints,
    extract_snapshot_state_version,
    is_empty_grasp,
)
from pi_rua.embodied.manipulation.working_state.ledger import WorkingStateLedger
from pi_rua.embodied.manipulation.working_state.renderer import (
    ArmWorkingState,
    CompletedSubtaskRecord,
    WorkingStateSnapshot,
    render_working_state_block,
)

# Backwards-compatible aliases used by existing unit tests.
_extract_snapshot_state_version = extract_snapshot_state_version
_is_empty_grasp = is_empty_grasp

__all__ = [
    "ArmWorkingState",
    "CompletedSubtaskRecord",
    "WorkingStateLedger",
    "WorkingStateSnapshot",
    "extract_anchored_points",
    "extract_arm_cause_hint",
    "extract_arm_cause_hints",
    "extract_snapshot_state_version",
    "is_empty_grasp",
    "render_working_state_block",
]
