"""Model-facing metric openings and gripper settle criteria."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from pi_rua.core.contracts import RequestRejected

SETTLE_MIN_STEPS = 4
SETTLE_STATIC_FALLBACK_STEPS = 8
SETTLE_DELTA_TOL = 0.003
SETTLE_NEAR_TARGET_DELTA_TOL = 0.010
SETTLE_STATIC_TOTAL_DRIFT_TOL = 0.003
SETTLE_PROGRESS_MIN = 0.03
SETTLE_TARGET_TOL = 0.05


def native_opening(opening_m, model):
    if model["kind"] != "affine_pad_gap_v1":
        raise RequestRejected("Unsupported gripper opening calibration")
    if (isinstance(opening_m, bool) or not isinstance(opening_m, (float, int))
            or not math.isfinite(opening_m) or not 0 <= opening_m <= model["max_opening_m"]):
        raise RequestRejected(f"Opening must be finite and between 0 and {model['max_opening_m']} meters")
    if opening_m <= model["min_opening_m"]:
        command, effective = model["closed_command"], model["min_opening_m"]
    else:
        command = (opening_m - model["command_offset_m"]) / model["command_scale_m"]
        effective = opening_m
    if not 0 <= command <= 1:
        raise RequestRejected("Calibrated opening exceeds native command limits")
    return float(command), {"requested_opening_m": float(opening_m), "effective_target_opening_m": float(effective),
                            "opening_saturated": opening_m < model["min_opening_m"]}


class OpeningTracker:
    """Track a calibrated gap target independently of arm arrival and contact identity."""

    tolerance_m = .002
    progress_m = .0005
    window_steps = 8

    def __init__(self, command, model):
        target = model["command_offset_m"] + model["command_scale_m"] * command
        self.target_m = max(model["min_opening_m"], min(model["max_opening_m"], target))
        self.actual_m = None
        self.errors = []

    def update(self, arm, *, advanced=True):
        """Refresh the gap; rejected attempts must pass advanced=False."""
        value = arm.metadata.get("gripper_opening_m")
        self.actual_m = float(value) if value is not None and math.isfinite(value) else None
        if self.actual_m is None:
            self.errors.clear()
        elif advanced:
            self.errors.append(abs(self.actual_m - self.target_m))
            self.errors = self.errors[-self.window_steps:]

    @property
    def reached(self):
        return None if self.actual_m is None else abs(self.actual_m - self.target_m) <= self.tolerance_m

    @property
    def stalled(self):
        return (self.reached is False and len(self.errors) == self.window_steps
                and self.errors[0] - min(self.errors[1:]) <= self.progress_m)

    def feedback(self):
        status = ("unknown" if self.reached is None else "reached" if self.reached
                  else "stalled" if self.stalled else "pending")
        return {"target_opening_m": self.target_m, "actual_opening_m": self.actual_m,
                "opening_error_m": None if self.actual_m is None else abs(self.actual_m - self.target_m),
                "opening_tolerance_m": self.tolerance_m, "opening_reached": self.reached,
                "opening_status": status}


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def is_normalized_gripper_settled(
    history: list[float],
    target: float,
    executed: int,
    *,
    action: str = "grasp",
    initial_command: float | None = None,
) -> bool:
    if executed < SETTLE_MIN_STEPS or len(history) < 3:
        return False
    d1 = abs(history[-1] - history[-2])
    d2 = abs(history[-2] - history[-3])
    near_target = abs(history[-1] - target) <= SETTLE_TARGET_TOL
    if near_target and d1 <= SETTLE_NEAR_TARGET_DELTA_TOL and d2 <= SETTLE_NEAR_TARGET_DELTA_TOL:
        return True
    if action != "grasp":
        return False
    if d1 > SETTLE_DELTA_TOL or d2 > SETTLE_DELTA_TOL:
        return False
    moved_toward_target = abs(history[-1] - target) <= abs(history[0] - target) - SETTLE_PROGRESS_MIN
    if moved_toward_target:
        return True
    already_closing_cmd = initial_command is None or initial_command <= 0.5
    total_drift = abs(history[-1] - history[0])
    return (
        executed >= SETTLE_STATIC_FALLBACK_STEPS
        and already_closing_cmd
        and total_drift <= SETTLE_STATIC_TOTAL_DRIFT_TOL
    )


def normalized_opening_feedback(
    arm_control: Any,
    history: list[float],
    target_val: float,
    settled: bool,
) -> dict[str, Any]:
    if (arm_control is not None and arm_control.gripper == "fixed") or not history:
        return {"opening_reached": None, "opening_status": "unavailable"}
    if abs(history[-1] - target_val) <= SETTLE_TARGET_TOL:
        return {"opening_reached": True, "opening_status": "reached"}
    if settled:
        return {"opening_reached": False, "opening_status": "stalled"}
    return {"opening_reached": False, "opening_status": "pending"}


class StationaryGripperMonitor:
    """Track calibrated openings and normalized settle progress during stationary gripper actions."""

    def __init__(
        self,
        grippers: Mapping[str, float],
        *,
        arms: Mapping[str, Any],
        state: Any,
        models: Mapping[str, Any],
        action: str,
    ) -> None:
        self.grippers = dict(grippers)
        self.arms = arms
        self.action = action
        self.openings = {
            name: OpeningTracker(value, models[name])
            for name, value in grippers.items()
            if name in models
        }
        for name, opening in self.openings.items():
            opening.update(state.arms[name], advanced=False)
        self.histories: dict[str, list[float]] = {}
        self.initial_commands: dict[str, float | None] = {}
        for name in grippers:
            val = _finite_float(state.arms[name].gripper)
            self.histories[name] = [val] if val is not None else []
            self.initial_commands[name] = _finite_float(state.arms[name].gripper_command)

    def update(self, state: Any, *, advanced: bool = True) -> None:
        for name, opening in self.openings.items():
            opening.update(state.arms[name], advanced=advanced)
        if advanced:
            for name in self.grippers:
                val = _finite_float(state.arms[name].gripper)
                if val is not None:
                    self.histories[name].append(val)

    def arm_settled(self, name: str, executed: int) -> bool:
        ctrl = self.arms[name].control
        if ctrl is not None and ctrl.gripper == "fixed":
            return False
        if name in self.openings:
            opening = self.openings[name]
            if opening.reached is None:
                return False
            return executed >= 3 and (opening.reached is True or opening.stalled)
        return is_normalized_gripper_settled(
            self.histories[name],
            self.grippers[name],
            executed,
            action=self.action,
            initial_command=self.initial_commands[name],
        )

    def all_settled(self, executed: int) -> bool:
        return bool(self.grippers) and all(self.arm_settled(name, executed) for name in self.grippers)

    def settled_stop_reason(self) -> str:
        if self.openings and all(name in self.openings for name in self.grippers):
            return (
                "opening_reached"
                if all(self.openings[name].reached is True for name in self.grippers)
                else "opening_stalled"
            )
        return "gripper_settled"

    def has_unavailable_opening(self) -> bool:
        return bool(self.openings) and any(o.reached is None for o in self.openings.values())

    def arms_feedback(self, executed: int) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for name, value in self.grippers.items():
            settled = self.arm_settled(name, executed)
            extra = (
                self.openings[name].feedback()
                if name in self.openings
                else normalized_opening_feedback(
                    self.arms[name].control, self.histories.get(name) or [], value, settled,
                )
            )
            result[name] = {"target_gripper": value, "settled": settled, **extra}
        return result
