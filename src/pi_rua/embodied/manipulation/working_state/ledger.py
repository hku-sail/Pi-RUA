"""Tier-1 deterministic online working state ledger for manipulation episodes.

Tracks per-arm repeated motion stalls/rejections, repeated empty grasps, and
3D spatial anchor staleness across physical mutations (grasp/release/subtask).
Emits compact tail alerts *only* when an anomaly threshold triggers so healthy
steps remain completely silent and the KV-cache prefix is never mutated.
"""
from __future__ import annotations

import threading
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pi_rua.embodied.manipulation.memory.gripper_status import (
    LOCAL_MUTATION_RADIUS_M,
    ArmHoldingTracker,
)
from pi_rua.embodied.manipulation.working_state.extractors import (
    as_xyz,
    cosine,
    dist,
    extract_anchored_points,
    extract_arm_cause_hint,
    extract_arm_move_command,
    extract_arm_stop_reason,
    extract_attributed_arms,
    extract_snapshot_state_version,
    is_empty_grasp,
    is_int,
    resolve_arm_position,
    round_xyz,
    unit_dir,
)
from pi_rua.embodied.manipulation.working_state.renderer import (
    ArmWorkingState,
    CompletedSubtaskRecord,
    WorkingStateSnapshot,
    compact_motion_guidance,
    empty_grasp_guidance,
    motion_guidance,
    oscillating_motion_guidance,
    render_working_state_block,
)

_MOTION_FAILURE_REASONS = frozenset({"stalled", "diverging", "planning_rejected"})
_GRIPPER_HARD_FAILURE_REASONS = frozenset({"stalled", "diverging", "planning_rejected", "unsafe_motion"})
_PROGRESS_DISPLACEMENT_M = 0.025
_OSCILLATION_NET_M = 0.08
_OSCILLATION_EFFICIENCY_RATIO = 0.45
_ESCAPE_DISPLACEMENT_M = 0.15
_RECENT_FAILURE_POS_LEN = 4
_NEAR_TARGET_M = 0.035
_NEAR_EMPTY_GRASP_M = 0.035
_NEAR_STALE_ANCHOR_M = 0.06
_LOCAL_MUTATION_RADIUS_M = LOCAL_MUTATION_RADIUS_M
_SAME_DIR_COS_THRESHOLD = 0.5
_MAX_TABOO_ENTRIES = 6
_MAX_ANCHORS = 12
_MAX_MUTATIONS = 64


@dataclass
class _ArmState:
    motion_failure_streak: int = 0
    consecutive_failure_streak: int = 0
    recent_failure_positions: deque[tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=_RECENT_FAILURE_POS_LEN)
    )
    oscillating_alerted: bool = False
    last_failed_dir: tuple[float, float, float] | None = None
    last_failed_rotate: tuple[str, tuple[float, float, float]] | None = None
    taboo_targets: deque[tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=_MAX_TABOO_ENTRIES)
    )
    last_alert_sig: tuple[str, str | None] | None = None
    last_alert_stale_key: tuple[int, str] | None = None
    empty_grasp_streak: int = 0
    empty_grasp_positions: deque[tuple[float, float, float]] = field(
        default_factory=lambda: deque(maxlen=_MAX_TABOO_ENTRIES)
    )
    holding: bool = False

    def reset_motion_failures(self) -> None:
        self.motion_failure_streak = 0
        self.consecutive_failure_streak = 0
        self.recent_failure_positions.clear()
        self.oscillating_alerted = False
        self.last_failed_dir = None
        self.last_failed_rotate = None
        self.last_alert_sig = None
        self.last_alert_stale_key = None


@dataclass(frozen=True)
class _SpatialAnchor:
    point_xyz: tuple[float, float, float]
    state_version: int
    source: str


@dataclass(frozen=True)
class _MutationEvent:
    state_version: int
    reason: str
    kind: Literal["grasp", "release", "subtask"] = "subtask"
    positions: tuple[tuple[float, float, float], ...] = ()
    global_scope: bool = False
    token: Any = None


def _mutation_applies_to_point(mut: _MutationEvent, point_xyz: tuple[float, float, float]) -> bool:
    if mut.global_scope or not mut.positions:
        return True
    return any(dist(point_xyz, mpos) <= _LOCAL_MUTATION_RADIUS_M for mpos in mut.positions)


def _is_oscillating_window(arm_state: _ArmState) -> bool:
    if arm_state.consecutive_failure_streak < 3:
        return False
    pts = list(arm_state.recent_failure_positions)
    if len(pts) < 3:
        return False
    win_net = dist(pts[0], pts[-1])
    win_path = sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))
    if win_path < 2 * _PROGRESS_DISPLACEMENT_M:
        return False
    return win_net < _OSCILLATION_NET_M or (win_net / win_path) < _OSCILLATION_EFFICIENCY_RATIO


class WorkingStateLedger:
    """Thread-safe per-episode working state ledger (Tier-1 M1)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._arms: dict[str, _ArmState] = {}
        self._anchors: deque[_SpatialAnchor] = deque(maxlen=_MAX_ANCHORS)
        self._mutations: deque[_MutationEvent] = deque(maxlen=_MAX_MUTATIONS)
        self._latest_state_version: int | None = None
        self._holding_tracker = ArmHoldingTracker()
        self._mutation_seq: int = 0
        self._completed_subtasks: list[CompletedSubtaskRecord] = []

    def _arm(self, name: str) -> _ArmState:
        state = self._arms.get(name)
        if state is None:
            state = _ArmState()
            self._arms[name] = state
        return state

    def _next_mutation_token_locked(self) -> int:
        self._mutation_seq += 1
        return self._mutation_seq

    def _record_mutation_locked(
        self,
        state_version: int,
        reason: str,
        *,
        kind: Literal["grasp", "release", "subtask"],
        positions: tuple[tuple[float, float, float], ...] = (),
        global_scope: bool = False,
        token: Any = None,
    ) -> None:
        self._mutations.append(
            _MutationEvent(
                state_version=state_version,
                reason=reason,
                kind=kind,
                positions=positions,
                global_scope=global_scope,
                token=token,
            )
        )

    def _record_move_positions_locked(
        self,
        *,
        arms_fb: Mapping[str, Any],
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
    ) -> None:
        if start_pos_map:
            self._holding_tracker.record_move_positions(start_pos_map)
        move_end_positions: dict[str, tuple[float, float, float]] = {}
        for arm_name, raw_fb in arms_fb.items():
            if isinstance(raw_fb, Mapping):
                pt = end_pos_map.get(arm_name) or as_xyz(raw_fb.get("actual_position"))
                if pt is not None:
                    move_end_positions[arm_name] = pt
        for arm_name, pt in end_pos_map.items():
            if arm_name not in move_end_positions:
                move_end_positions[arm_name] = pt
        if move_end_positions:
            self._holding_tracker.record_move_positions(move_end_positions)

    def _stale_anchor_near(
        self,
        pt: tuple[float, float, float] | None,
        *,
        global_only: bool = False,
    ) -> tuple[_SpatialAnchor, str] | None:
        if pt is None or not self._mutations:
            return None
        near_anchors = [
            anchor
            for anchor in reversed(self._anchors)
            if dist(anchor.point_xyz, pt) <= _NEAR_STALE_ANCHOR_M
        ]
        if not near_anchors:
            return None
        max_anchor_sv = max(anchor.state_version for anchor in near_anchors)
        for anchor in near_anchors:
            latest_mut = self._latest_applicable_mutation(anchor, global_only=global_only)
            if latest_mut is not None and max_anchor_sv < latest_mut.state_version:
                return (anchor, latest_mut.reason)
        return None

    def _latest_applicable_mutation(
        self,
        anchor: _SpatialAnchor,
        *,
        global_only: bool,
    ) -> _MutationEvent | None:
        latest_mut: _MutationEvent | None = None
        for mut in self._mutations:
            if mut.state_version <= anchor.state_version:
                continue
            if global_only and mut.kind != "subtask":
                continue
            if not _mutation_applies_to_point(mut, anchor.point_xyz):
                continue
            if latest_mut is None or mut.state_version >= latest_mut.state_version:
                latest_mut = mut
        return latest_mut

    def _reset_subtask_local_state_locked(self) -> None:
        for arm_state in self._arms.values():
            arm_state.reset_motion_failures()
            arm_state.taboo_targets.clear()
            arm_state.empty_grasp_streak = 0
            arm_state.empty_grasp_positions.clear()

    def on_subtask_advance(
        self,
        *,
        completed_subtask_index: int,
        next_subtask_index: int | None,
        next_instruction: str | None,
        summary: str,
        preserve_physical_holding: bool = True,
        state_version: int | None = None,
    ) -> None:
        """Reset subtask-local state when advancing a sequential chain while preserving physical holding."""
        with self._lock:
            if is_int(state_version):
                self._latest_state_version = state_version
            self._reset_subtask_local_state_locked()
            if not preserve_physical_holding:
                for arm_state in self._arms.values():
                    arm_state.holding = False
                self._holding_tracker = ArmHoldingTracker()
            self._anchors.clear()
            mut_sv = state_version if is_int(state_version) else self._latest_state_version
            if is_int(mut_sv):
                self._record_mutation_locked(
                    mut_sv,
                    f"submit_subtask@sv{mut_sv}",
                    kind="subtask",
                    positions=(),
                    global_scope=True,
                )
            self._completed_subtasks.append(
                CompletedSubtaskRecord(
                    subtask_index=int(completed_subtask_index),
                    summary=str(summary),
                    next_subtask_index=next_subtask_index,
                    next_instruction=next_instruction,
                )
            )

    def snapshot(self) -> WorkingStateSnapshot:
        """Return an immutable point-in-time view of ledger state for rendering or inspection."""
        with self._lock:
            arms = tuple(
                ArmWorkingState(
                    name=name,
                    holding=arm_state.holding,
                    motion_failure_streak=arm_state.motion_failure_streak,
                    consecutive_failure_streak=arm_state.consecutive_failure_streak,
                    empty_grasp_streak=arm_state.empty_grasp_streak,
                    taboo_targets_xyz=tuple(arm_state.taboo_targets),
                )
                for name, arm_state in sorted(self._arms.items())
            )
            return WorkingStateSnapshot(
                latest_state_version=self._latest_state_version,
                arms=arms,
                completed_subtasks=tuple(self._completed_subtasks),
                anchor_count=len(self._anchors),
                mutation_count=len(self._mutations),
            )

    def render_working_state(self) -> str:
        """Render the current ledger state as a deterministic ``<working_state>`` XML block."""
        return render_working_state_block(self.snapshot())

    def record_motion(
        self,
        tool_name: str,
        feedback: Mapping[str, Any],
        *,
        request: Any = None,
        start_positions: Mapping[str, tuple[float, float, float]] | None = None,
        end_positions: Mapping[str, tuple[float, float, float]] | None = None,
        end_arm_states: Mapping[str, Any] | None = None,
        end_state_version: int | None = None,
    ) -> dict[str, Any] | None:
        """Update failure/taboo/mutation state from one motion tool call.

        Returns a compact ``working_state_alert`` dict only when an anomaly
        threshold triggers, else ``None``.
        """
        start_pos_map = start_positions or {}
        end_pos_map = end_positions or {}
        end_arm_state_map = end_arm_states or {}
        raw_arms = feedback.get("arms")
        arms_fb: Mapping[str, Any] = raw_arms if isinstance(raw_arms, Mapping) else {}
        steps_executed = int(feedback.get("steps_executed") or 0)
        stop_reason = str(feedback.get("stop_reason") or "")

        alerts: list[dict[str, Any]] = []
        with self._lock:
            if is_int(end_state_version):
                self._latest_state_version = end_state_version

            if stop_reason == "subtask_advanced":
                self._handle_subtask_advanced_locked(
                    tool_name=tool_name,
                    arms_fb=arms_fb,
                    feedback=feedback,
                    stop_reason=stop_reason,
                    steps_executed=steps_executed,
                    start_pos_map=start_pos_map,
                    end_pos_map=end_pos_map,
                    end_arm_state_map=end_arm_state_map,
                    end_state_version=end_state_version,
                )
                return None

            if stop_reason == "native_end":
                return None

            if tool_name == "move":
                self._handle_move_locked(
                    arms_fb=arms_fb,
                    feedback=feedback,
                    stop_reason=stop_reason,
                    start_pos_map=start_pos_map,
                    end_pos_map=end_pos_map,
                    alerts=alerts,
                    request=request,
                )
            elif tool_name in ("grasp", "release"):
                self._apply_gripper_transition_locked(
                    tool_name,
                    arms_fb=arms_fb,
                    feedback=feedback,
                    stop_reason=stop_reason,
                    steps_executed=steps_executed,
                    start_pos_map=start_pos_map,
                    end_pos_map=end_pos_map,
                    end_arm_state_map=end_arm_state_map,
                    end_state_version=end_state_version,
                    alerts=alerts,
                    is_subtask_advance=False,
                )

        if not alerts:
            return None
        if len(alerts) == 1:
            return alerts[0]
        return {"kind": "multi_arm_alerts", "alerts": alerts}

    def _handle_subtask_advanced_locked(
        self,
        *,
        tool_name: str,
        arms_fb: Mapping[str, Any],
        feedback: Mapping[str, Any],
        stop_reason: str,
        steps_executed: int,
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
        end_arm_state_map: Mapping[str, Any],
        end_state_version: int | None,
    ) -> None:
        self._reset_subtask_local_state_locked()
        if tool_name == "move":
            self._record_move_positions_locked(
                arms_fb=arms_fb,
                start_pos_map=start_pos_map,
                end_pos_map=end_pos_map,
            )
        elif tool_name in ("grasp", "release"):
            self._apply_gripper_transition_locked(
                tool_name,
                arms_fb=arms_fb,
                feedback=feedback,
                stop_reason=stop_reason,
                steps_executed=steps_executed,
                start_pos_map=start_pos_map,
                end_pos_map=end_pos_map,
                end_arm_state_map=end_arm_state_map,
                end_state_version=end_state_version,
                alerts=[],
                is_subtask_advance=True,
            )
        if (
            steps_executed > 0
            and tool_name in ("move", "grasp", "release")
            and is_int(end_state_version)
        ):
            self._record_mutation_locked(
                end_state_version,
                f"{tool_name}_subtask@sv{end_state_version}",
                kind="subtask",
                positions=(),
                global_scope=True,
            )

    def _handle_move_locked(
        self,
        *,
        arms_fb: Mapping[str, Any],
        feedback: Mapping[str, Any],
        stop_reason: str,
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
        alerts: list[dict[str, Any]],
        request: Any = None,
    ) -> None:
        self._record_move_positions_locked(
            arms_fb=arms_fb,
            start_pos_map=start_pos_map,
            end_pos_map=end_pos_map,
        )
        is_failure = stop_reason in _MOTION_FAILURE_REASONS
        attributed_arms = extract_attributed_arms(feedback.get("stop_evidence")) if is_failure else set()

        for arm_name, raw_fb in arms_fb.items():
            if not isinstance(raw_fb, Mapping):
                continue
            alert = self._process_arm_move_locked(
                arm_name=arm_name,
                raw_fb=raw_fb,
                feedback=feedback,
                stop_reason=stop_reason,
                is_failure=is_failure,
                attributed_arms=attributed_arms,
                start_pos_map=start_pos_map,
                end_pos_map=end_pos_map,
                request=request,
            )
            if alert is not None:
                alerts.append(alert)

    def _process_arm_move_locked(
        self,
        *,
        arm_name: str,
        raw_fb: Mapping[str, Any],
        feedback: Mapping[str, Any],
        stop_reason: str,
        is_failure: bool,
        attributed_arms: set[str],
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
        request: Any,
    ) -> dict[str, Any] | None:
        arm_state = self._arm(arm_name)
        start_pt = start_pos_map.get(arm_name)
        actual_pt = as_xyz(raw_fb.get("actual_position")) or end_pos_map.get(arm_name)
        target_pt = as_xyz(raw_fb.get("target_position")) or as_xyz(raw_fb.get("target_pose"))
        pose_reached = raw_fb.get("pose_reached")
        displaced = dist(start_pt, actual_pt) if start_pt is not None and actual_pt is not None else 0.0

        if not _arm_move_failed(
            arm_name,
            is_failure=is_failure,
            attributed_arms=attributed_arms,
            pose_reached=pose_reached,
            stop_reason=stop_reason,
        ):
            if pose_reached is True or displaced >= _PROGRESS_DISPLACEMENT_M:
                arm_state.reset_motion_failures()
            return None

        arm_stop_reason = extract_arm_stop_reason(feedback, arm_name, stop_reason)
        cause_hint = extract_arm_cause_hint(feedback, arm_name)
        has_explicit_translation, rotate_sig = extract_arm_move_command(request, arm_name)
        is_in_place_rotate = _is_in_place_rotate_command(
            rotate_sig,
            has_explicit_translation=has_explicit_translation,
            start_pt=start_pt,
            target_pt=target_pt,
        )
        if is_in_place_rotate and rotate_sig is not None:
            same_direction = _record_rotate_failure(
                arm_state, rotate_sig, start_pt=start_pt, actual_pt=actual_pt
            )
        else:
            same_direction = _record_translation_failure(
                arm_state,
                start_pt=start_pt,
                actual_pt=actual_pt,
                target_pt=target_pt,
                displaced=displaced,
                cause_hint=cause_hint,
            )

        if arm_state.motion_failure_streak < 2 and arm_state.consecutive_failure_streak < 3:
            return None
        return self._build_move_alert_locked(
            arm_name=arm_name,
            arm_state=arm_state,
            arm_stop_reason=arm_stop_reason,
            cause_hint=cause_hint,
            same_direction=same_direction,
            is_in_place_rotate=is_in_place_rotate,
            target_pt=target_pt,
        )

    def _build_move_alert_locked(
        self,
        *,
        arm_name: str,
        arm_state: _ArmState,
        arm_stop_reason: str,
        cause_hint: str | None,
        same_direction: bool,
        is_in_place_rotate: bool,
        target_pt: tuple[float, float, float] | None,
    ) -> dict[str, Any]:
        effective_streak = max(
            arm_state.motion_failure_streak,
            arm_state.consecutive_failure_streak,
        )
        alert_sig = (arm_stop_reason, cause_hint)
        promote_oscillating = _is_oscillating_window(arm_state) and not arm_state.oscillating_alerted
        is_repeat_same_cause = (
            effective_streak >= 3
            and alert_sig == arm_state.last_alert_sig
            and not promote_oscillating
        )
        if is_repeat_same_cause:
            guidance = compact_motion_guidance(arm_stop_reason, cause_hint, effective_streak)
        elif promote_oscillating:
            arm_state.oscillating_alerted = True
            guidance = oscillating_motion_guidance(cause_hint)
        else:
            guidance = motion_guidance(arm_stop_reason, cause_hint, same_direction=same_direction)

        alert: dict[str, Any] = {
            "kind": "repeated_motion_failure",
            "arm": arm_name,
            "streak": effective_streak,
            "stop_reason": arm_stop_reason,
            "same_direction": same_direction,
            "guidance": guidance,
        }
        if cause_hint:
            alert["cause_hint"] = cause_hint
        if arm_state.taboo_targets:
            alert["taboo_targets_xyz"] = [round_xyz(pt) for pt in list(arm_state.taboo_targets)[-3:]]

        stale = (
            None
            if is_in_place_rotate
            else self._stale_anchor_near(target_pt, global_only=True)
        )
        stale_key = (stale[0].state_version, stale[1]) if stale is not None else None
        if stale is not None and not (
            is_repeat_same_cause and stale_key == arm_state.last_alert_stale_key
        ):
            stale_anchor, mut_reason = stale
            alert["stale_anchor_warning"] = (
                f"Target is near a stale 3D anchor from state_version {stale_anchor.state_version} "
                f"(predates {mut_reason}); re-localize from the latest snapshot."
            )
        arm_state.last_alert_sig = alert_sig
        arm_state.last_alert_stale_key = stale_key
        return alert

    def _apply_gripper_transition_locked(
        self,
        action: Literal["grasp", "release"],
        *,
        arms_fb: Mapping[str, Any],
        feedback: Mapping[str, Any],
        stop_reason: str,
        steps_executed: int,
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
        end_arm_state_map: Mapping[str, Any],
        end_state_version: int | None,
        alerts: list[dict[str, Any]],
        is_subtask_advance: bool,
    ) -> None:
        """Unified grasp/release holding and mutation handler for normal and subtask-advance steps."""
        if steps_executed <= 0 or feedback.get("no_execution"):
            return
        if not is_subtask_advance and stop_reason in _GRIPPER_HARD_FAILURE_REASONS:
            return
        if action == "grasp":
            self._apply_grasp_transition_locked(
                arms_fb=arms_fb,
                feedback=feedback,
                stop_reason=stop_reason,
                start_pos_map=start_pos_map,
                end_pos_map=end_pos_map,
                end_arm_state_map=end_arm_state_map,
                end_state_version=end_state_version,
                alerts=alerts,
                is_subtask_advance=is_subtask_advance,
            )
            return
        self._apply_release_transition_locked(
            arms_fb=arms_fb,
            start_pos_map=start_pos_map,
            end_pos_map=end_pos_map,
            end_state_version=end_state_version,
            is_subtask_advance=is_subtask_advance,
        )

    def _apply_grasp_transition_locked(
        self,
        *,
        arms_fb: Mapping[str, Any],
        feedback: Mapping[str, Any],
        stop_reason: str,
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
        end_arm_state_map: Mapping[str, Any],
        end_state_version: int | None,
        alerts: list[dict[str, Any]],
        is_subtask_advance: bool,
    ) -> None:
        arm_entries = [
            (arm_name, raw_fb)
            for arm_name, raw_fb in arms_fb.items()
            if isinstance(raw_fb, Mapping)
        ]
        if arm_entries:
            acquired_arms: list[tuple[str, tuple[float, float, float] | None, Any]] = []
            for arm_name, raw_fb in arm_entries:
                acquired = self._apply_single_arm_grasp_locked(
                    arm_name=arm_name,
                    raw_fb=raw_fb,
                    feedback=feedback,
                    stop_reason=stop_reason,
                    start_pos_map=start_pos_map,
                    end_pos_map=end_pos_map,
                    arm_state_obj=end_arm_state_map.get(arm_name),
                    alerts=alerts,
                    is_subtask_advance=is_subtask_advance,
                )
                if acquired is not None:
                    acquired_arms.append(acquired)
            if not is_subtask_advance and is_int(end_state_version):
                for _arm_name, arm_pos, active_tok in acquired_arms:
                    self._record_mutation_locked(
                        end_state_version,
                        f"grasp@sv{end_state_version}",
                        kind="grasp",
                        positions=(arm_pos,) if arm_pos is not None else (),
                        global_scope=False,
                        token=active_tok,
                    )
            return

        fallback_arms = (
            list(end_pos_map.keys())
            or list(start_pos_map.keys())
            or list(self._arms.keys())
            or ["arm"]
        )
        acquired_flag = feedback.get("grasp_acquired") is not False
        for arm_name in fallback_arms:
            if not acquired_flag:
                self._holding_tracker.record_grasp(arm_name, acquired=False)
                self._arm(arm_name).holding = False
                continue
            arm_pos = end_pos_map.get(arm_name) or start_pos_map.get(arm_name)
            tok = None if is_subtask_advance else self._next_mutation_token_locked()
            _, active_tok = self._holding_tracker.record_grasp(
                arm_name,
                acquired=True,
                pos=arm_pos,
                token=tok,
            )
            self._arm(arm_name).holding = self._holding_tracker.is_holding(arm_name)
            if not is_subtask_advance and is_int(end_state_version):
                self._record_mutation_locked(
                    end_state_version,
                    f"grasp@sv{end_state_version}",
                    kind="grasp",
                    positions=(arm_pos,) if arm_pos is not None else (),
                    global_scope=False,
                    token=active_tok,
                )

    def _apply_single_arm_grasp_locked(
        self,
        *,
        arm_name: str,
        raw_fb: Mapping[str, Any],
        feedback: Mapping[str, Any],
        stop_reason: str,
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
        arm_state_obj: Any,
        alerts: list[dict[str, Any]],
        is_subtask_advance: bool,
    ) -> tuple[str, tuple[float, float, float] | None, Any] | None:
        arm_state = self._arm(arm_name)
        empty = is_empty_grasp(raw_fb, arm_state_obj)
        unacquired_unavailable = (
            feedback.get("grasp_acquired") is False
            and raw_fb.get("opening_status") in (None, "unavailable")
        )
        if empty:
            self._holding_tracker.record_grasp(arm_name, acquired=False)
            arm_state.holding = False
            if not is_subtask_advance:
                alert = self._record_empty_grasp_locked(
                    arm_name=arm_name,
                    arm_state=arm_state,
                    raw_fb=raw_fb,
                    start_pos_map=start_pos_map,
                    end_pos_map=end_pos_map,
                )
                if alert is not None:
                    alerts.append(alert)
            return None
        if unacquired_unavailable:
            self._holding_tracker.record_grasp(arm_name, acquired=False)
            arm_state.holding = False
            return None

        arm_pos = resolve_arm_position(arm_name, raw_fb, start_pos_map, end_pos_map)
        tok = None if is_subtask_advance else self._next_mutation_token_locked()
        _, active_tok = self._holding_tracker.record_grasp(
            arm_name,
            acquired=True,
            pos=arm_pos,
            token=tok,
        )
        arm_state.holding = self._holding_tracker.is_holding(arm_name)
        if not is_subtask_advance:
            arm_state.empty_grasp_streak = 0
            arm_state.empty_grasp_positions.clear()
            if stop_reason in ("gripper_settled", "opening_stalled"):
                arm_state.reset_motion_failures()
        return (arm_name, arm_pos, active_tok)

    def _record_empty_grasp_locked(
        self,
        *,
        arm_name: str,
        arm_state: _ArmState,
        raw_fb: Mapping[str, Any],
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
    ) -> dict[str, Any] | None:
        grasp_pt = resolve_arm_position(arm_name, raw_fb, start_pos_map, end_pos_map)
        near_prev = bool(
            grasp_pt is not None
            and any(dist(grasp_pt, prev) <= _NEAR_EMPTY_GRASP_M for prev in arm_state.empty_grasp_positions)
        )
        arm_state.empty_grasp_streak += 1
        if grasp_pt is not None:
            arm_state.empty_grasp_positions.append(grasp_pt)
        if arm_state.empty_grasp_streak < 2:
            return None

        alert: dict[str, Any] = {
            "kind": "repeated_empty_grasp",
            "arm": arm_name,
            "streak": arm_state.empty_grasp_streak,
            "near_previous_attempt": near_prev,
            "guidance": empty_grasp_guidance(near_previous_attempt=near_prev),
        }
        if arm_state.empty_grasp_positions:
            alert["failed_grasp_xyz"] = [
                round_xyz(pt) for pt in list(arm_state.empty_grasp_positions)[-3:]
            ]
        stale = self._stale_anchor_near(grasp_pt, global_only=False)
        if stale is not None:
            stale_anchor, mut_reason = stale
            alert["stale_anchor_warning"] = (
                f"Grasp pose is near a stale 3D anchor from state_version {stale_anchor.state_version} "
                f"(predates {mut_reason}); re-localize from a fresh snapshot."
            )
        return alert

    def _apply_release_transition_locked(
        self,
        *,
        arms_fb: Mapping[str, Any],
        start_pos_map: Mapping[str, tuple[float, float, float]],
        end_pos_map: Mapping[str, tuple[float, float, float]],
        end_state_version: int | None,
        is_subtask_advance: bool,
    ) -> None:
        acting_arms = [
            arm_name
            for arm_name, raw_fb in arms_fb.items()
            if isinstance(raw_fb, Mapping)
        ]
        rel_positions: dict[str, tuple[float, float, float]] = dict(start_pos_map)
        for arm_name, raw_fb in arms_fb.items():
            if isinstance(raw_fb, Mapping):
                pt = as_xyz(raw_fb.get("actual_position"))
                if pt is not None:
                    rel_positions[arm_name] = pt
        rel_positions.update(end_pos_map)

        outcome = self._holding_tracker.record_release(
            acting_arms or None,
            positions=rel_positions,
        )
        sync_arms = acting_arms if acting_arms else list(self._arms.keys())
        for arm_name in sync_arms:
            self._arm(arm_name).holding = self._holding_tracker.is_holding(arm_name)

        if is_subtask_advance:
            return

        if outcome.retracted_tokens:
            retracted_set = set(outcome.retracted_tokens)
            self._mutations = deque(
                (m for m in self._mutations if m.token is None or m.token not in retracted_set),
                maxlen=_MAX_MUTATIONS,
            )

        if outcome.transported_arms and is_int(end_state_version):
            for arm_name in outcome.transported_arms:
                arm_pos = rel_positions.get(arm_name)
                self._record_mutation_locked(
                    end_state_version,
                    f"release@sv{end_state_version}",
                    kind="release",
                    positions=(arm_pos,) if arm_pos is not None else (),
                    global_scope=False,
                    token=None,
                )

    def record_localization(
        self,
        payload: Mapping[str, Any],
        *,
        source: str,
        current_state_version: int | None = None,
    ) -> None:
        """Silently record 3D anchors from ``locate`` / ``ground_target``.

        Does not emit alerts on localization calls so reading historical
        snapshots for static placement targets stays silent. Recorded anchors
        are surfaced via ``stale_anchor_warning`` only when a repeated motion
        or empty-grasp failure targets within 6 cm of a stale anchor.
        """
        snapshot_sv = extract_snapshot_state_version(payload)
        anchored = extract_anchored_points(payload, default_sv=snapshot_sv)
        with self._lock:
            if is_int(current_state_version):
                self._latest_state_version = current_state_version
            for pt, pt_sv in anchored:
                self._anchors.append(
                    _SpatialAnchor(point_xyz=pt, state_version=pt_sv, source=source)
                )


def _arm_move_failed(
    arm_name: str,
    *,
    is_failure: bool,
    attributed_arms: set[str],
    pose_reached: Any,
    stop_reason: str,
) -> bool:
    if not is_failure:
        return False
    if attributed_arms:
        return arm_name in attributed_arms
    return pose_reached is False or stop_reason == "planning_rejected"


def _is_in_place_rotate_command(
    rotate_sig: tuple[str, tuple[float, float, float]] | None,
    *,
    has_explicit_translation: bool,
    start_pt: tuple[float, float, float] | None,
    target_pt: tuple[float, float, float] | None,
) -> bool:
    if rotate_sig is None:
        return False
    if not has_explicit_translation:
        return True
    return start_pt is not None and target_pt is not None and dist(start_pt, target_pt) < _NEAR_TARGET_M


def _append_failure_positions(
    arm_state: _ArmState,
    *,
    start_pt: tuple[float, float, float] | None,
    actual_pt: tuple[float, float, float] | None,
) -> None:
    if arm_state.consecutive_failure_streak == 0 and start_pt is not None:
        arm_state.recent_failure_positions.append(start_pt)
    arm_state.consecutive_failure_streak += 1
    if actual_pt is not None:
        arm_state.recent_failure_positions.append(actual_pt)


def _record_rotate_failure(
    arm_state: _ArmState,
    rotate_sig: tuple[str, tuple[float, float, float]],
    *,
    start_pt: tuple[float, float, float] | None,
    actual_pt: tuple[float, float, float] | None,
) -> bool:
    same_rotate = bool(
        arm_state.last_failed_rotate is not None
        and arm_state.last_failed_rotate[0] == rotate_sig[0]
        and cosine(rotate_sig[1], arm_state.last_failed_rotate[1]) > _SAME_DIR_COS_THRESHOLD
    )
    if same_rotate:
        arm_state.motion_failure_streak += 1
    else:
        arm_state.motion_failure_streak = 1
    _append_failure_positions(arm_state, start_pt=start_pt, actual_pt=actual_pt)
    arm_state.last_failed_rotate = rotate_sig
    arm_state.last_failed_dir = None
    return same_rotate


def _record_translation_failure(
    arm_state: _ArmState,
    *,
    start_pt: tuple[float, float, float] | None,
    actual_pt: tuple[float, float, float] | None,
    target_pt: tuple[float, float, float] | None,
    displaced: float,
    cause_hint: str | None,
) -> bool:
    arm_state.last_failed_rotate = None
    cmd_dir = unit_dir(start_pt, target_pt) if start_pt is not None and target_pt is not None else None
    same_direction = bool(
        cmd_dir is not None
        and arm_state.last_failed_dir is not None
        and cosine(cmd_dir, arm_state.last_failed_dir) > _SAME_DIR_COS_THRESHOLD
    )
    near_prev = bool(
        target_pt is not None
        and any(dist(target_pt, prev) <= _NEAR_TARGET_M for prev in arm_state.taboo_targets)
    )
    if displaced >= _PROGRESS_DISPLACEMENT_M and not near_prev:
        arm_state.motion_failure_streak = 1
    else:
        arm_state.motion_failure_streak += 1

    if (
        displaced >= _ESCAPE_DISPLACEMENT_M
        and not near_prev
        and cause_hint != "joint_limit_pinned"
    ):
        arm_state.consecutive_failure_streak = 1
        arm_state.oscillating_alerted = False
        arm_state.last_alert_sig = None
        arm_state.last_alert_stale_key = None
        arm_state.recent_failure_positions.clear()
        if start_pt is not None:
            arm_state.recent_failure_positions.append(start_pt)
        if actual_pt is not None:
            arm_state.recent_failure_positions.append(actual_pt)
    else:
        _append_failure_positions(arm_state, start_pt=start_pt, actual_pt=actual_pt)

    arm_state.last_failed_dir = cmd_dir
    if target_pt is not None:
        arm_state.taboo_targets.append(target_pt)
    return same_direction
