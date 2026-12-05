"""Planning is an explicitly non-executing tool, never an alias for move."""

from typing import Literal

from pydantic import Field, model_validator

from pi_rua.core.contracts import ActionCommand, Contract, FiniteFloat, Pose
from pi_rua.core.tool_contracts import ToolConfigSpec, ToolExecutionPolicy, ToolOutput, ToolProvider, tool

TOOL_CONFIG_SPECS = (ToolConfigSpec(name="plan_motion", default_enabled=False),)


class PlanningRequest(Contract):
    operation: Literal["fk", "ik", "validate", "preview"]
    expected_state_version: int = Field(ge=0, strict=True)
    arm: str | None = None
    joints: list[FiniteFloat] | None = Field(default=None, min_length=1, max_length=32)
    pose: Pose | None = None
    commands: list[ActionCommand] | None = Field(default=None, min_length=1, max_length=50)

    @model_validator(mode="after")
    def shape(self):
        return self.validate_shape()

    def validate_shape(self):
        if self.operation == "fk":
            valid = self.arm is not None and self.joints is not None and self.pose is None and self.commands is None
        elif self.operation == "ik":
            valid = self.arm is not None and self.pose is not None and self.commands is None
        else:
            valid = self.commands is not None and self.arm is None and self.joints is None and self.pose is None
        if not valid:
            raise ValueError("fk: arm+joints; ik: arm+pose and optional seed joints; validate/preview: commands only")
        return self


class PlanningTools(ToolProvider):
    provider_id = "planning"

    def __init__(self, episode):
        self.episode = episode

    def _invoke_tool(self, handler, *args, **kwargs):
        return self.episode.invoke(handler, *args, **kwargs)

    @tool(
        args_model=PlanningRequest,
        readonly=True,
        policy=ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
    )
    def plan_motion(self, request: PlanningRequest):
        """Solve FK/IK, validate commands or preview a nominal trajectory without executing it.

        Use the observed state_version. Poses are absolute world metres and wxyz,
        relative to the environment's explicitly registered control frame. An IK
        solution or valid preview is not collision clearance or execution approval.
        """
        self.episode.require_active()
        return ToolOutput(extra=self.episode.env._post("planning", request))
