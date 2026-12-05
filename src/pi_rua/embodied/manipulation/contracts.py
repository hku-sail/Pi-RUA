"""Model-facing gripper intents.

The environment service speaks only the primitive protocol.  These request
models describe higher-level tool intentions and therefore live beside the
tool programs that expand them into one or more ``StepRequest`` values.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import Field, model_validator

from pi_rua.core.contracts import (
    Contract,
    FiniteFloat,
    Vector3,
)

Profile = Literal["standard", "approach", "precision"]


class RelativeRotation(Contract):
    axis: Vector3
    angle_rad: FiniteFloat = Field(ge=-3.0, le=3.0)
    frame: Literal["world", "local"] = "world"

    @model_validator(mode="after")
    def _validate_axis(self) -> RelativeRotation:
        if math.hypot(*self.axis) <= 1e-12:
            raise ValueError("rotate.axis must be a non-zero 3-vector")
        return self


class MoveTarget(Contract):
    arm: str
    pose: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    position: Vector3 | None = None
    rotate: RelativeRotation | None = None
    gripper: FiniteFloat | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _validate_target_form(self) -> MoveTarget:
        if self.pose is not None:
            if self.position is not None or self.rotate is not None:
                raise ValueError("Specify either pose or position/rotate, not both")
            return self
        if self.position is None and self.rotate is None:
            raise ValueError("Each move target must specify pose, position, or rotate")
        return self


class MotionParameters(Contract):
    max_step_m: FiniteFloat
    position_tolerance_m: FiniteFloat
    orientation_tolerance_rad: FiniteFloat
    max_rotation_rad: FiniteFloat = 0.6


MOTION_PROFILES: dict[str, MotionParameters] = {
    "standard": MotionParameters(
        max_step_m=0.05,
        position_tolerance_m=0.03,
        orientation_tolerance_rad=0.1,
        max_rotation_rad=0.35,
    ),
    "approach": MotionParameters(
        max_step_m=0.04,
        position_tolerance_m=0.02,
        orientation_tolerance_rad=0.05,
        max_rotation_rad=0.20,
    ),
    "precision": MotionParameters(
        max_step_m=0.01,
        position_tolerance_m=0.005,
        orientation_tolerance_rad=0.05,
        max_rotation_rad=0.10,
    ),
}


class MoveRequest(Contract):
    targets: list[MoveTarget] = Field(min_length=1)
    profile: Profile = "standard"
    max_steps: int = Field(default=24, ge=1, le=200, strict=True)
    position_tolerance_m: FiniteFloat | None = Field(default=None, ge=0.001, le=0.1)
    orientation_tolerance_rad: FiniteFloat | None = Field(default=None, ge=0.02, le=0.5)

    def parameters(self) -> MotionParameters:
        defaults = MOTION_PROFILES[self.profile]
        return defaults.model_copy(update={key: getattr(self, key) for key in (
            "position_tolerance_m", "orientation_tolerance_rad"
        ) if getattr(self, key) is not None})


DEFAULT_GRIPPER_STEPS = 16
MAX_GRIPPER_STEPS = 16


class GripperRequest(Contract):
    arms: list[str] = Field(min_length=1)
    action: Literal["grasp", "release"]
    openings: dict[str, FiniteFloat] = Field(default_factory=dict)
    steps: int = Field(default=DEFAULT_GRIPPER_STEPS, ge=1, le=MAX_GRIPPER_STEPS, strict=True)


class HoldRequest(Contract):
    steps: int = Field(default=1, ge=1, le=40, strict=True)
