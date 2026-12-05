"""Pure-Python gripper grasp status and physical holding state machine for manipulation."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_EMPTY_PENDING_GRASP_OPENING_M = 0.006
_EMPTY_PENDING_GRASP_GRIPPER = 0.075
_EMPTY_UNCALIBRATED_GRASP_GRIPPER = 0.19
_EMPTY_UNCALIBRATED_GRASP_CMD_MAX = 0.1

LOCAL_MUTATION_RADIUS_M = 0.08
TRANSPORT_DISP_THRESHOLD_M = 0.025

Vec3 = tuple[float, float, float]


def _dist3(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _as_vec3(value: Any) -> Vec3 | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    if any(isinstance(value[i], bool) for i in range(3)):
        return None
    try:
        x, y, z = float(value[0]), float(value[1]), float(value[2])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (x, y, z)


@dataclass
class ArmHoldingState:
    """Per-arm physical holding state for mutation and transport tracking."""

    holding: bool = False
    grasp_pos: Vec3 | None = None
    max_carry_disp_m: float = 0.0
    grasp_token: Any = None


@dataclass(frozen=True)
class ReleaseOutcome:
    """Normalized outcome of an executed release across acting arms."""

    effective_arms: tuple[str, ...]
    transported_arms: tuple[str, ...]
    retracted_tokens: tuple[Any, ...]


class ArmHoldingTracker:
    """Shared per-arm physical holding & transport state machine (M1 online & M2 offline).

    Invariants:
    - Conservative default: an arm is ``holding=False`` until a non-empty grasp is observed
      (prevents defensive/pre-grasp releases from emitting bogus world mutations).
    - Re-grasping while already holding preserves the original ``grasp_pos`` and
      accumulates ``max_carry_disp_m`` rather than zeroing out prior transport.
    - Releasing while holding always counts as an ``effective`` release (for visual/action
      milestones), but only counts as a ``transported`` world mutation when either
      coordinates are unavailable (fail-open) or carry displacement reached
      ``transport_disp_threshold_m`` (distinguishing movable-object transport from
      in-place clamping/releasing of a fixed fixture such as a stove knob).
    - In-place releases return the arm's tentative ``grasp_token`` in ``retracted_tokens``
      so callers can retract the tentative local grasp mutation.
    """

    def __init__(self, *, transport_disp_threshold_m: float = TRANSPORT_DISP_THRESHOLD_M) -> None:
        self.transport_disp_threshold_m = float(transport_disp_threshold_m)
        self._arms: dict[str, ArmHoldingState] = {}

    def _state(self, arm: str) -> ArmHoldingState:
        st = self._arms.get(arm)
        if st is None:
            st = ArmHoldingState()
            self._arms[arm] = st
        return st

    def snapshot(self) -> dict[str, ArmHoldingState]:
        """Return a shallow immutable-value copy of current per-arm holding states."""
        return {
            arm: ArmHoldingState(
                holding=st.holding,
                grasp_pos=st.grasp_pos,
                max_carry_disp_m=st.max_carry_disp_m,
                grasp_token=st.grasp_token,
            )
            for arm, st in self._arms.items()
        }

    def is_holding(self, arm: str) -> bool:
        st = self._arms.get(arm)
        return bool(st is not None and st.holding)

    def any_holding(self) -> bool:
        return any(st.holding for st in self._arms.values())

    def record_move_positions(self, positions: Mapping[str, Any] | None) -> None:
        """Update max carry displacement for any currently holding arm."""
        if not positions:
            return
        for arm, raw_pos in positions.items():
            st = self._arms.get(str(arm))
            if st is None or not st.holding or st.grasp_pos is None:
                continue
            pos = _as_vec3(raw_pos)
            if pos is not None:
                disp = _dist3(pos, st.grasp_pos)
                if disp > st.max_carry_disp_m:
                    st.max_carry_disp_m = disp

    def record_grasp(
        self,
        arm: str,
        *,
        acquired: bool,
        pos: Any = None,
        token: Any = None,
    ) -> tuple[bool, Any]:
        """Advance holding state for one arm after an executed grasp.

        Returns ``(is_newly_acquired_or_holding, active_token)``. When ``acquired`` is
        False, clears holding state and returns ``(False, None)``. When already holding,
        preserves original ``grasp_pos`` and updates ``max_carry_disp_m``.
        """
        st = self._state(str(arm))
        vec = _as_vec3(pos)
        if not acquired:
            st.holding = False
            st.grasp_pos = None
            st.max_carry_disp_m = 0.0
            st.grasp_token = None
            return False, None
        if st.holding:
            if st.grasp_pos is None:
                st.grasp_pos = vec
            elif vec is not None:
                disp = _dist3(vec, st.grasp_pos)
                if disp > st.max_carry_disp_m:
                    st.max_carry_disp_m = disp
            if st.grasp_token is None and token is not None:
                st.grasp_token = token
            return True, st.grasp_token
        st.holding = True
        st.grasp_pos = vec
        st.max_carry_disp_m = 0.0
        st.grasp_token = token
        return True, token

    def record_release(
        self,
        arms: Iterable[str] | None,
        *,
        positions: Mapping[str, Any] | None = None,
    ) -> ReleaseOutcome:
        """Advance holding state for an executed release and classify transport vs in-place.

        Passing ``arms=None`` releases all currently holding arms; passing an explicit
        empty iterable ``arms=[]`` releases zero arms; passing a bare ``str`` or ``bytes``
        raises :class:`TypeError` to prevent character-by-character arm splitting.
        """
        if isinstance(arms, (str, bytes)):
            raise TypeError(
                f"arms must be an iterable of arm names or None, not {type(arms).__name__}"
            )
        pos_map = positions or {}
        if arms is not None:
            target_arms = [str(a) for a in arms]
            if not target_arms:
                return ReleaseOutcome(
                    effective_arms=(),
                    transported_arms=(),
                    retracted_tokens=(),
                )
        else:
            target_arms = [name for name, st in self._arms.items() if st.holding]

        effective: list[str] = []
        transported: list[str] = []
        retracted: list[Any] = []
        for arm in target_arms:
            st = self._arms.get(arm)
            if st is None:
                continue
            if st.holding:
                effective.append(arm)
                rel_pos = _as_vec3(pos_map.get(arm))
                if st.grasp_pos is None or rel_pos is None:
                    is_transported = True
                else:
                    disp = max(_dist3(rel_pos, st.grasp_pos), st.max_carry_disp_m)
                    is_transported = disp >= self.transport_disp_threshold_m
                if is_transported:
                    transported.append(arm)
                elif st.grasp_token is not None:
                    retracted.append(st.grasp_token)
            st.holding = False
            st.grasp_pos = None
            st.max_carry_disp_m = 0.0
            st.grasp_token = None
        return ReleaseOutcome(
            effective_arms=tuple(effective),
            transported_arms=tuple(transported),
            retracted_tokens=tuple(retracted),
        )


def is_empty_grasp_arm(info: Mapping[str, Any]) -> bool:
    """Return True when a grasp arm closed empty (reached, near-zero pending, or legacy uncalibrated floor)."""
    if not isinstance(info, Mapping):
        return False
    st = info.get("opening_status")
    if st == "reached":
        return True
    opening_m = info.get("opening_m")
    grip = info.get("gripper")
    if st == "pending":
        if (
            isinstance(opening_m, (int, float))
            and not isinstance(opening_m, bool)
            and opening_m <= _EMPTY_PENDING_GRASP_OPENING_M
        ):
            return True
        if (
            isinstance(grip, (int, float))
            and not isinstance(grip, bool)
            and grip <= _EMPTY_PENDING_GRASP_GRIPPER
        ):
            return True
    # Legacy/uncalibrated gripper floor (e.g. pre-fix RoboTwin AgileX Aloha empty floor ~0.182)
    if opening_m is None and st in ("stalled", "pending"):
        cmd = info.get("gripper_command")
        cmd_closing = cmd is None or (
            isinstance(cmd, (int, float))
            and not isinstance(cmd, bool)
            and cmd <= _EMPTY_UNCALIBRATED_GRASP_CMD_MAX
        )
        if (
            cmd_closing
            and isinstance(grip, (int, float))
            and not isinstance(grip, bool)
            and grip <= _EMPTY_UNCALIBRATED_GRASP_GRIPPER
        ):
            return True
    return False


__all__ = [
    "ArmHoldingState",
    "ArmHoldingTracker",
    "LOCAL_MUTATION_RADIUS_M",
    "ReleaseOutcome",
    "TRANSPORT_DISP_THRESHOLD_M",
    "Vec3",
    "is_empty_grasp_arm",
]
