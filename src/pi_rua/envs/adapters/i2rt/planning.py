"""i2rt planning contract and complete schema; shared tool export remains untouched."""

from copy import deepcopy
from dataclasses import replace

from pydantic import model_validator

from pi_rua.core.tool_contracts import ToolExecutionPolicy, ToolOutput, tool
from pi_rua.embodied.manipulation.contracts import MoveRequest
from pi_rua.embodied.planning.provider import PlanningRequest as BaseRequest
from pi_rua.embodied.planning.provider import PlanningTools as BaseTools


class PlanningRequest(BaseRequest):
    move: MoveRequest | None = None

    @model_validator(mode="after")
    def shape(self):
        if self.move is not None:
            if self.operation not in ("preview", "validate") or any(
                v is not None for v in (self.arm, self.joints, self.pose, self.commands)
            ):
                raise ValueError("move: preview/validate only; do not combine with arm/joints/pose/commands")
            return self
        return self.validate_shape()


def complete_schema(model):
    raw = model.model_json_schema()
    definitions = raw.pop("$defs", {})

    def expand(node, seen=()):
        if isinstance(node, list):
            return [expand(v, seen) for v in node]
        if not isinstance(node, dict):
            return deepcopy(node)
        if "$ref" in node:
            name = node["$ref"].removeprefix("#/$defs/")
            if name not in definitions or name in seen:
                raise ValueError("Unresolved or recursive i2rt planning schema reference: " + name)
            return expand({**definitions[name], **{k: v for k, v in node.items() if k != "$ref"}}, (*seen, name))
        return {k: expand(v, seen) for k, v in node.items() if k not in ("$defs", "discriminator", "title")}

    return expand(raw)


def prepare_schema(provider, spec):
    return replace(spec, input_schema=complete_schema(PlanningRequest))


class PlanningTools(BaseTools):
    @tool(
        args_model=PlanningRequest,
        readonly=True,
        prepare=prepare_schema,
        policy=ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
    )
    def plan_motion(self, request: PlanningRequest):
        """Read-only i2rt FK/IK and path planning. Use current expected_state_version.

        To preview the same segmented path as move, provide operation='preview' and
        move={targets:[{arm:'left',position:[x,y,z]}],profile:'approach',position_tolerance_m:0.005}.
        Pass those SAME move arguments to the move tool after checking the result.
        move supports position, relative rotate or absolute xyz+RPY, exactly as move.
        Preview uses the shared move loop with predicted perfect tracking, then validates
        every joint waypoint. Actual move refreshes measured feedback and can diverge.
        Do not change gripper in a move preview; use separate grasp/release tools.

        operation='ik' uses arm + pose (world metres, quaternion wxyz), optional seed joints.
        Its solution is limited to 1 rad per joint from the current measured state in live mode.
        IK_STEP_LIMIT means use segmented move preview, not increase the velocity.
        IK_JOINT_BOUNDARY / IK_POSE_RESIDUAL / IK_SEARCH_EXHAUSTED mean revise orientation/path.
        Legacy commands preview/validate describes individual primitives, NOT a high-level move:
        commands=[{kind:'pose',arms:{left:{pose:{position:[x,y,z],quaternion:[w,x,y,z]},gripper:1}}}].
        fk uses arm+joints. No motion occurs. A valid path does not certify collision clearance.
        """
        self.episode.require_active()
        return ToolOutput(extra=self.episode.env._post("planning", request))
