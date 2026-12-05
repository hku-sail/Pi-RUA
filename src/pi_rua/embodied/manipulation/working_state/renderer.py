"""Deterministic guidance messages and `<working_state>` block rendering."""
from __future__ import annotations

from dataclasses import dataclass

from pi_rua.embodied.manipulation.working_state.extractors import round_xyz


@dataclass(frozen=True)
class CompletedSubtaskRecord:
    """Summary of one completed subtask in a sequential multi-subtask chain."""

    subtask_index: int
    summary: str
    next_subtask_index: int | None = None
    next_instruction: str | None = None


@dataclass(frozen=True)
class ArmWorkingState:
    """Immutable point-in-time view of one arm's Tier-1 working state."""

    name: str
    holding: bool = False
    motion_failure_streak: int = 0
    consecutive_failure_streak: int = 0
    empty_grasp_streak: int = 0
    taboo_targets_xyz: tuple[tuple[float, float, float], ...] = ()


@dataclass(frozen=True)
class WorkingStateSnapshot:
    """Immutable snapshot of ``WorkingStateLedger`` for deterministic rendering."""

    latest_state_version: int | None
    arms: tuple[ArmWorkingState, ...]
    completed_subtasks: tuple[CompletedSubtaskRecord, ...]
    anchor_count: int = 0
    mutation_count: int = 0


def empty_grasp_guidance(*, near_previous_attempt: bool) -> str:
    if near_previous_attempt:
        return (
            "Gripper closed empty repeatedly near this pose; do not re-grasp the same "
            "coordinates — re-localize the target from the latest snapshot and check "
            "wrist alignment."
        )
    return (
        "Gripper closed empty on consecutive attempts; pause and re-localize the target "
        "from the latest snapshot and verify grasp depth, height, and wrist alignment "
        "before attempting another grasp."
    )


def motion_guidance(stop_reason: str, cause_hint: str | None, *, same_direction: bool) -> str:
    if cause_hint == "joint_limit_pinned":
        return (
            "Joint/wrist limit is pinned; do not repeat the same blocked motion — "
            "retract toward mid-workspace or unwind/re-approach from a different clearance path."
        )
    if stop_reason == "planning_rejected":
        return (
            "Motion planning rejected repeated targets; check workspace bounds/IK reachability "
            "and command a smaller intermediate waypoint or safer orientation."
        )
    if same_direction:
        return (
            "Repeated stall along the same blocked direction; stop pushing this axis — "
            "retract/clear perpendicularly, inspect housing/wrist clearance, or re-approach."
        )
    return (
        "Repeated motion failure on this arm; retract to clear obstacles/limits and "
        "change approach direction or intermediate waypoint before retrying."
    )


def oscillating_motion_guidance(cause_hint: str | None) -> str:
    if cause_hint == "joint_limit_pinned":
        return (
            "Repeated motion failures oscillating within a blocked region with joint/wrist limits pinned; "
            "stop making small local adjustments — retract decisively to open clearance and unwind "
            "joint/wrist limits before re-approaching from a different path."
        )
    return (
        "Repeated motion failures oscillating within a blocked region without real progress; "
        "stop making small local adjustments — retract decisively to open clearance before "
        "re-approaching from a different path or orientation."
    )


def compact_motion_guidance(stop_reason: str, cause_hint: str | None, streak: int) -> str:
    label = f"{stop_reason} ({cause_hint})" if cause_hint else stop_reason
    return f"Persistent {label} (streak={streak}); change clearance/approach instead of retrying."


def render_working_state_block(snapshot: WorkingStateSnapshot) -> str:
    """Render a deterministic compact ``<working_state>`` XML block (empty when idle)."""
    lines: list[str] = []
    for arm in snapshot.arms:
        parts: list[str] = []
        if arm.holding:
            parts.append("holding=true")
        if arm.motion_failure_streak > 0 or arm.consecutive_failure_streak > 0:
            parts.append(
                f"motion_failures={max(arm.motion_failure_streak, arm.consecutive_failure_streak)}"
            )
        if arm.empty_grasp_streak > 0:
            parts.append(f"empty_grasps={arm.empty_grasp_streak}")
        if arm.taboo_targets_xyz:
            coords = ", ".join(str(round_xyz(pt)) for pt in arm.taboo_targets_xyz[-3:])
            parts.append(f"taboo=[{coords}]")
        if parts:
            lines.append(f"- arm {arm.name}: {'; '.join(parts)}")
    for item in snapshot.completed_subtasks:
        summary = " ".join(item.summary.split())
        lines.append(f"- completed subtask #{item.subtask_index}: {summary}")
    if not lines:
        return ""
    header = (
        f"<working_state state_version=\"{snapshot.latest_state_version}\">"
        if snapshot.latest_state_version is not None
        else "<working_state>"
    )
    return "\n".join([header, *lines, "</working_state>"])
