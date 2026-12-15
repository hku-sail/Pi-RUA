"""Reuse shared motion tools with truthful i2rt-specific execution descriptions."""

from pi_rua.core.contracts import EnvironmentState, RequestRejected
from pi_rua.core.tool_contracts import ToolOutput
from pi_rua.embodied.manipulation.provider import GripperTools
from pi_rua.envs.services.environment.client import EnvironmentRequestError


class I2rtGripperTools(GripperTools):
    def _run_motion_program(self, request, method, **kwargs):
        # Shared tools seed their command from episode.state. On real hardware that cached
        # state can predate settled HOLD by minutes even while generation is unchanged.
        # Refresh every action, including the idle arm, before constructing a pose target.
        self.episode.require_active()
        self.episode.state = EnvironmentState.model_validate(self.episode.env._get("state"))
        start_steps = self.episode.state.native_steps
        try:
            result = super()._run_motion_program(request, method, **kwargs)
            result.extra["control_contract_sha256"] = self.episode.state.metadata.get("control_contract_sha256")
            if method == "move":
                result.extra["resolved_move_parameters"] = request.parameters().model_dump(mode="json")
            return result
        except Exception as error:
            completed = self.episode.state.native_steps - start_steps
            if completed <= 0:
                raise
            # A primitive-level rejection only describes the next waypoint, not
            # the whole multi-waypoint model action. Preserve acknowledged work.
            rejected = isinstance(error, RequestRejected) or (
                isinstance(error, EnvironmentRequestError) and error.error.execution_status == "not_started"
            )
            uncertain = bool(self.episode.env.uncertain) or not rejected
            feedback = dict(
                no_execution=False,
                execution_status="unknown" if uncertain else "partial",
                execution_uncertain=uncertain,
                completed_primitive_steps=completed,
                stop_reason="later_waypoint_failed",
                failed_primitive_error=str(error),
                state_source="last_acknowledged_primitive",
                note="Earlier waypoints executed. Inspect the current state before revising the remaining path; do not replay the full action.",
            )
            self.episode.latest_feedback = feedback
            return ToolOutput(
                success=False,
                error=str(error),
                extra={
                    **feedback,
                    "state": self.episode.state.model_dump(mode="json"),
                    "feedback": feedback,
                },
            )

    def _build_tool_defs(self, *, include_hidden=False):
        tools = super()._build_tool_defs(include_hidden=include_hidden)
        descriptions = {
            "move": (
                "Move the declared control TCP in world metres using the shared motion profiles. "
                "Use position=[x,y,z] to retain orientation, rotate={axis,angle_rad,frame}, or absolute "
                "pose=[x,y,z,roll,pitch,yaw] with R=Rz(yaw)@Ry(pitch)@Rx(roll). "
                "pose excludes position/rotate. Omit gripper to preserve its drive intent. "
                "This i2rt bridge rejects displacement combined with a changed gripper command; "
                "use separate release/grasp operations. One or both arms may move in the same request; "
                "listed arms use a synchronized joint trajectory, unlisted arms hold. Target lists are simultaneous, not sequential. "
                "Profile increments and tool steps are not servo rates. Inspect returned state, "
                "stop_reason, errors and images; arrival does not establish contact or attachment. "
                "Before movement use plan_motion(operation='preview', expected_state_version=..., move={the same move arguments}). "
                "This previews the shared segmented move loop. Live IK permits up to 1 rad change per joint per waypoint. "
                "IK_STEP_LIMIT requires intermediate waypoints; other IK codes require checking target orientation/path. "
                "Limits are not collision clearance."
            ),
            "grasp": (
                "Close selected calibrated grippers with contact-aware PEAR endpoint operations while "
                "holding measured arm poses. Omit steps for the shared default budget. "
                "Inspect measured opening, retained command and images; resistance does not prove attachment. "
                "No simultaneous arm displacement. Failure or uncertain execution requires operator handoff."
            ),
            "release": (
                "Open selected calibrated grippers with PEAR endpoint operations while holding arm poses. "
                "Omit steps for the shared default budget. Inspect images for release and object support. "
                "Use separately from arm displacement; there is no simultaneous reopen-in-transit capability."
            ),
            "hold": (
                "Maintain measured arm poses and existing gripper commands through the selected number "
                "of shared control operations. These are not simulator ticks or a calibrated wait duration. "
                "Returns state and images; inspect feedback."
            ),
        }
        for tool in tools:
            if tool.name in descriptions:
                tool.spec["description"] = descriptions[tool.name]
        return tools
