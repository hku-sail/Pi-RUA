"""Model-facing arm-pose and scalar-gripper operations."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError, create_model, model_validator

from pi_rua.core.contracts import FiniteFloat, RequestRejected, Vector3
from pi_rua.core.spec import BASELINE_V2_TOOL_CONFIG_SPECS
from pi_rua.core.tool_contracts import (
    TOOL_TAG_PHYSICAL,
    ToolConfigSpec,
    ToolExecutionPolicy,
    ToolMetadata,
    ToolSpec,
    pydantic_model_to_input_schema,
)
from pi_rua.embodied.manipulation.contracts import (
    DEFAULT_GRIPPER_STEPS,
    MAX_GRIPPER_STEPS,
    MOTION_PROFILES,
    GripperRequest,
    HoldRequest,
    MoveRequest,
    MoveTarget,
    Profile,
    RelativeRotation,
)
from pi_rua.embodied.manipulation.motion import ClientPrimitiveBackend, MotionExecutor
from pi_rua.embodied.manipulation.opening import native_opening
from pi_rua.embodied.perception.perception import snapshot_images, snapshot_metadata
from pi_rua.embodied.presentation import (
    compact_motion_payload,
    compact_move_payload,
    state_for_model,
)
from pi_rua.runtime.context.prompt import PromptContribution
from pi_rua.runtime.tools.presentation import round_physical
from pi_rua.runtime.tools.toolkit import ToolOutput, ToolProvider, tool

NAMES = ("move", "grasp", "release", "hold")
_MOTION_POLICY = ToolExecutionPolicy(
    resource_key="episode",
    return_mode="background",
    concurrency="exclusive",
    mutates_world=True,
)
_MOTION_TAGS = frozenset({TOOL_TAG_PHYSICAL, "motion", "produces_snapshot"})

TOOL_CONFIG_SPECS: tuple[ToolConfigSpec, ...] = tuple(
    spec for spec in BASELINE_V2_TOOL_CONFIG_SPECS if spec.name in NAMES
)

_POSE6_DESC = (
    "Absolute world grasp-site [x,y,z,roll,pitch,yaw]; metres and fixed-axis XYZ radians, "
    "R=Rz(yaw)@Ry(pitch)@Rx(roll). Mutually exclusive with position/rotate."
)
_POSITION3_DESC = (
    "Absolute world grasp-site [x,y,z] in metres. Omit pose to hold the current orientation "
    "directly in SO(3) without Euler drift/gimbal lock (or combine with rotate)."
)
_POSITION3_TRANSLATION_ONLY_DESC = (
    "Absolute world grasp-site [x,y,z] in metres. Orientation is fixed by the environment."
)
_ROTATE_DESC = (
    "Singularity-free relative axis-angle rotation applied to the arm's measured orientation at call start. "
    "Mutually exclusive with pose; omit position to rotate in place."
)
_OPENING_NORM_DESC = "Normalized opening: 0=closed, 1=open."
_OPENING_METRIC_DESC = (
    "Full inward pad gap in metres; 0 requests native preload closure. Omit to retain the drive target."
)


def _no_bool_int(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("boolean values are not valid integers")
    return value


class _RotateInput(RelativeRotation):
    axis: Vector3 = Field(description="Non-zero rotation axis [ax,ay,az].")
    angle_rad: FiniteFloat = Field(
        ge=-3.0,
        le=3.0,
        description="Signed right-hand rotation angle in radians ([-3.0, 3.0]; split larger turns into two calls).",
    )
    frame: Literal["world", "local"] = Field(
        default="world",
        description="Reference frame for axis: world or tool-local.",
    )


_StrictInt = Annotated[int, BeforeValidator(_no_bool_int)]
_OptionalFiniteFloat: TypeAlias = FiniteFloat | None


class HoldArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: _StrictInt = Field(default=1, ge=1, le=40)


def _arm_literal(arms: list[str] | tuple[str, ...]) -> Any:
    if not arms:
        return str
    return Literal[tuple(arms)]  # type: ignore[valid-type]


def _is_translation_only(arms: Any) -> bool:
    arm_list = list(arms)
    return bool(arm_list) and all(
        getattr(arm, "control", None) is not None and arm.control.rotation == "fixed"
        for arm in arm_list
    )


def _build_move_args_model(
    arms: list[str],
    *,
    opening_models: dict[str, Any] | None = None,
    max_steps_per_call: int = 24,
    translation_only: bool = False,
) -> type[BaseModel]:
    opening_models = opening_models or {}
    arm_type = _arm_literal(arms)
    max_targets = max(1, len(arms))
    sample_arm = arms[0] if arms else "arm"
    opening_key = "gripper_opening_m" if opening_models else "gripper"

    class _BaseMoveArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

        @classmethod
        def format_validation_hint(
            cls,
            field_path: str,
            constraint: str,
            message: str,
            raw_arguments: Mapping[str, Any],
        ) -> str | None:
            del raw_arguments
            if constraint == "extra_forbidden" and field_path == "profiles":
                return 'Use top-level profile="standard" | "approach" | "precision" (singular), not profiles.'
            if constraint == "extra_forbidden" and field_path.startswith("targets."):
                leaf = field_path.rsplit(".", 1)[-1]
                if leaf in {
                    "profile",
                    "profiles",
                    "max_steps",
                    "position_tolerance_m",
                    "orientation_tolerance_rad",
                }:
                    return "Put profile, max_steps, and tolerances at the top level, not inside targets[]."
            is_top_level_target_field = constraint == "extra_forbidden" and field_path in {
                "position",
                "pose",
                "rotate",
                "gripper",
                "gripper_opening_m",
                "arm",
                "positions",
            }
            is_target_structure_error = field_path == "targets" or (
                field_path.startswith("targets.")
                and (
                    constraint in {"missing", "extra_forbidden", "model_type", "dict_type"}
                    or "must specify" in message.lower()
                )
            )
            if is_top_level_target_field or is_target_structure_error:
                if translation_only:
                    return (
                        f'Nest per-arm fields inside targets: '
                        f'targets=[{{"arm": "{sample_arm}", "position": [x, y, z], "{opening_key}": ...}}].'
                    )
                return (
                    f'Nest per-arm fields inside targets: '
                    f'targets=[{{"arm": "{sample_arm}", "position": [x, y, z], "{opening_key}": ...}}] '
                    "(each target needs pose, position, or rotate)."
                )
            return None

    target_fields: dict[str, Any] = {"arm": (arm_type, ...)}
    if opening_models:
        max_open = max(m["max_opening_m"] for m in opening_models.values())
        target_fields["gripper_opening_m"] = (
            _OptionalFiniteFloat,
            Field(default=None, ge=0, le=max_open, description=_OPENING_METRIC_DESC),
        )
    else:
        target_fields["gripper"] = (
            _OptionalFiniteFloat,
            Field(default=None, ge=0, le=1, description=_OPENING_NORM_DESC),
        )

    if translation_only:
        class _TranslationOnlyMoveTarget(BaseModel):
            model_config = ConfigDict(extra="forbid")
            arm: Any
            position: Vector3 = Field(description=_POSITION3_TRANSLATION_ONLY_DESC)

        TargetModel = create_model(
            "DynamicMoveTarget",
            __base__=_TranslationOnlyMoveTarget,
            **target_fields,
        )
        args_fields: dict[str, Any] = {
            "profile": (Profile, "standard"),
            "targets": (list[TargetModel], Field(min_length=1, max_length=max_targets)),
            "max_steps": (_StrictInt, Field(default=max_steps_per_call, ge=1, le=max_steps_per_call)),
            "position_tolerance_m": (_OptionalFiniteFloat, Field(default=None, ge=0.001, le=0.1)),
        }
        return create_model(
            "DynamicMoveArgs",
            __base__=_BaseMoveArgs,
            **args_fields,
        )

    class _BaseMoveTarget(BaseModel):
        model_config = ConfigDict(extra="forbid")
        arm: Any
        pose: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = Field(
            default=None, description=_POSE6_DESC
        )
        position: Vector3 | None = Field(default=None, description=_POSITION3_DESC)
        rotate: _RotateInput | None = Field(default=None, description=_ROTATE_DESC)

        @model_validator(mode="after")
        def _validate_target_form(self):
            if self.pose is not None:
                if self.position is not None or self.rotate is not None:
                    raise ValueError("Specify either pose or position/rotate, not both")
                return self
            if self.position is None and self.rotate is None:
                raise ValueError("Each move target must specify pose, position, or rotate")
            return self

    TargetModel = create_model(
        "DynamicMoveTarget",
        __base__=_BaseMoveTarget,
        **target_fields,
    )
    args_fields = {
        "profile": (Profile, "standard"),
        "targets": (list[TargetModel], Field(min_length=1, max_length=max_targets)),
        "max_steps": (_StrictInt, Field(default=max_steps_per_call, ge=1, le=max_steps_per_call)),
        "position_tolerance_m": (_OptionalFiniteFloat, Field(default=None, ge=0.001, le=0.1)),
        "orientation_tolerance_rad": (_OptionalFiniteFloat, Field(default=None, ge=0.02, le=0.5)),
    }
    return create_model(
        "DynamicMoveArgs",
        __base__=_BaseMoveArgs,
        **args_fields,
    )


def _build_gripper_args_model(
    arms: list[str],
    *,
    opening_models: dict[str, Any] | None = None,
    allow_opening_m: bool = False,
) -> type[BaseModel]:
    opening_models = opening_models or {}
    arm_type = _arm_literal(arms)
    max_targets = max(1, len(arms))
    target_fields: dict[str, Any] = {"arm": (arm_type, ...)}
    if allow_opening_m and opening_models:
        max_open = max(m["max_opening_m"] for m in opening_models.values())
        target_fields["opening_m"] = (
            _OptionalFiniteFloat,
            Field(default=None, ge=0, le=max_open, description=_OPENING_METRIC_DESC),
        )
    TargetModel = create_model(
        "DynamicGripperTarget",
        __config__=ConfigDict(extra="forbid"),
        **target_fields,
    )
    args_fields: dict[str, Any] = {
        "targets": (list[TargetModel], Field(min_length=1, max_length=max_targets)),
        "steps": (_StrictInt, Field(default=DEFAULT_GRIPPER_STEPS, ge=1, le=MAX_GRIPPER_STEPS)),
    }
    return create_model(
        "DynamicGripperArgs",
        __config__=ConfigDict(extra="forbid"),
        **args_fields,
    )


def tool_policies() -> dict[str, ToolExecutionPolicy]:
    return {name: _MOTION_POLICY for name in NAMES}


def tool_specs(
    arms,
    *,
    opening_models=None,
    max_steps_per_call: int = 24,
    skill_routing_enabled: bool = False,
    translation_only: bool = False,
) -> list[ToolSpec]:
    arms = list(arms)
    opening_models = opening_models or {}
    if opening_models and set(opening_models) != set(arms):
        raise ValueError("Opening calibration must cover all tool arms")
    opening_key = "gripper_opening_m" if opening_models else "gripper"
    single_arm = len(arms) == 1

    if translation_only:
        profiles = "; ".join(
            f"{name}: {limits.max_step_m:g}m max step/{limits.position_tolerance_m:g}m position tolerance"
            for name, limits in MOTION_PROFILES.items()
        )
        move_desc_parts = [
            "Move arm grasp site in world metres."
            if single_arm
            else "Move coordinated arms' grasp sites in world metres.",
            "Translation-only control: orientation is fixed by the environment. Specify each target with position=[x,y,z] in world metres.",
            f"Top-level fields: targets (list of objects), profile, max_steps, position_tolerance_m. Per-target fields inside targets[]: arm, position, {opening_key} (never put profile or tolerance inside targets[]).",
            "Omitted gripper preserves the previous command; a supplied opening applies during motion, not after arrival.",
            f"Profiles: {profiles}. Profile step sizes are per-step command caps, not guaranteed physical speed—closed-loop tracking typically progresses slower under dynamics (often ~1–2 cm/step), and move stops automatically upon pose_reached or stalled; therefore omit max_steps (using the full per-call budget) for clear long-distance transit rather than capping max_steps tightly and fragmenting motion across extra calls. Profiles add no offset; tolerances define final arrival around the goal. Use standard for clear long-distance transit (>8 cm); use approach (with position_tolerance_m if tight arrival is needed) for final 3-8 cm approaches and test lifts; reserve precision strictly for short local contact adjustments (<=3 cm—never use precision for >3 cm travel).",
            "Inspect completed feedback before dependent actions.",
        ]
    else:
        profiles = "; ".join(
            f"{name}: {limits.max_step_m:g}m/{limits.max_rotation_rad:g}rad max increments/"
            f"{limits.position_tolerance_m:g}m position/{limits.orientation_tolerance_rad:g}rad orientation tolerance"
            for name, limits in MOTION_PROFILES.items()
        )
        move_desc_parts = [
            "Move arm grasp site in world metres."
            if single_arm
            else "Move coordinated arms' grasp sites in world metres.",
            "Specify each target with either: (1) position=[x,y,z] alone to translate while holding the current orientation directly in SO(3) (zero Euler drift/gimbal lock); (2) rotate={axis, angle_rad, frame} (|angle_rad|<=3.0, optionally combined with position, or alone to rotate in place) for singularity-free tilts/twists; or (3) absolute 6D pose=[x,y,z,roll,pitch,yaw] in metres and fixed-axis XYZ radians (R=Rz(yaw)@Ry(pitch)@Rx(roll)). pose is mutually exclusive with position/rotate.",
            f"Top-level fields: targets (list of objects), profile, max_steps, position_tolerance_m, orientation_tolerance_rad. Per-target fields inside targets[]: arm, {opening_key}, plus either pose OR position/rotate (never put profile or tolerance inside targets[]).",
            "Omitted gripper preserves the previous command; a supplied opening applies during motion, not after arrival.",
            f"Profiles: {profiles}. Profile step sizes are per-step command caps, not guaranteed physical speed—closed-loop tracking typically progresses slower under dynamics (often ~1–2 cm/step), and move stops automatically upon pose_reached or stalled; therefore omit max_steps (using the full per-call budget) for clear long-distance transit or large rotations rather than capping max_steps tightly and fragmenting motion across extra calls. Profiles add no offset; tolerances define final arrival around the goal. Use standard for clear long-distance transit (>8 cm) and rotations (>20 deg); use approach (with position_tolerance_m if tight arrival is needed) for final 3-8 cm approaches and test lifts; reserve precision strictly for short local contact adjustments (<=3 cm, <=0.10 rad/step—never use precision for >3 cm travel or >20 deg rotations such as rotary knobs).",
            "Position and orientation interpolate together; use separate calls for move-then-rotate and inspect completed feedback before dependent actions.",
        ]
    if not single_arm:
        move_desc_parts.append("Unlisted arms hold; target list order is not a sequence.")
    if opening_models:
        move_desc_parts.append(
            "A calibrated explicit opening is tracked within the same max_steps budget; opening_stalled/opening_unavailable are not target completion or contact evidence."
        )
    suggested_move = "feedback.suggested_skill (if present), " if skill_routing_enabled else ""
    if translation_only:
        move_desc_parts.append(
            f"Inspect feedback.pose_reached, targets_reached, steps_executed, stop_reason, proactive feedback.arms[arm].joint_limit_tightest (when <0.15 rad), {suggested_move}and on stalled/diverging/max_steps inspect stop_evidence (cause_hint, remaining_delta_xyz, total_translation_m, position_reached, joint_limit_margin_rad, joint_limit_tightest). Position arrival is not object contact. "
            "Returns state, feedback, snapshot_id and final RGB images."
        )
    else:
        move_desc_parts.append(
            f"Inspect feedback.pose_reached, targets_reached, steps_executed, stop_reason, proactive feedback.arms[arm].joint_limit_tightest (when <0.15 rad), {suggested_move}and on stalled/diverging/max_steps inspect stop_evidence (cause_hint, remaining_delta_xyz, total_translation_m, total_rotation_rad, position_reached, orientation_reached, joint_limit_margin_rad, joint_limit_tightest, wrist_clearance_tilt_axis_world). Pose arrival is not object contact. "
            "Returns state, feedback, snapshot_id and final RGB images."
        )

    def _grip_desc(name: str, verb: str) -> str:
        suggested = ", and feedback.suggested_skill if present" if (skill_routing_enabled and name == "grasp") else ""
        reopen_hint = (
            f'move(targets=[{{"arm": ..., "position": ..., "{opening_key}": ...}}])'
        )
        if single_arm:
            return (
                f"{verb} gripper while holding arm pose. Stops early once measured opening settles (gripper_settled, or opening_reached/opening_stalled when calibrated; opening_unavailable if metric telemetry is missing); omit steps to use default {DEFAULT_GRIPPER_STEPS} so closure/opening completes instead of stopping mid-travel (budget 1..{MAX_GRIPPER_STEPS}). Reports executed steps, measured opening{suggested}; verify object attachment/release from returned RGB images (after an empty grasp, reopen in transit via {reopen_hint} instead of a separate release)."
            )
        return (
            f"{verb} selected grippers while holding fresh arm poses. Stops early once measured openings settle (gripper_settled, or opening_reached/opening_stalled when calibrated; opening_unavailable if metric telemetry is missing); omit steps to use default {DEFAULT_GRIPPER_STEPS} so closure/opening completes instead of stopping mid-travel. Reports executed control steps, measured opening{suggested}; object attachment or release must be verified from observations (after an empty grasp, reopen in transit via {reopen_hint} instead of a separate release). Returns snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available; inspect the object effect. Shared control-step budget 1..{MAX_GRIPPER_STEPS}; unlisted arms hold."
        )

    move_model = _build_move_args_model(
        arms,
        opening_models=opening_models,
        max_steps_per_call=max_steps_per_call,
        translation_only=translation_only,
    )
    grasp_model = _build_gripper_args_model(arms, opening_models=opening_models, allow_opening_m=False)
    release_model = _build_gripper_args_model(arms, opening_models=opening_models, allow_opening_m=True)

    move_meta = ToolMetadata(policy=_MOTION_POLICY, tags=_MOTION_TAGS, group="@motion", compact_fn=compact_move_payload)
    motion_meta = ToolMetadata(policy=_MOTION_POLICY, tags=_MOTION_TAGS, group="@motion", compact_fn=compact_motion_payload)

    specs = [
        ToolSpec(
            "move",
            " ".join(move_desc_parts),
            pydantic_model_to_input_schema(move_model),
            readonly=False,
            args_model=move_model,
            metadata=move_meta,
        ),
        ToolSpec(
            "grasp",
            _grip_desc("grasp", "Close"),
            pydantic_model_to_input_schema(grasp_model),
            readonly=False,
            args_model=grasp_model,
            metadata=motion_meta,
        ),
        ToolSpec(
            "release",
            _grip_desc("release", "Open"),
            pydantic_model_to_input_schema(release_model),
            readonly=False,
            args_model=release_model,
            metadata=motion_meta,
        ),
        ToolSpec(
            "hold",
            "Advance physics holding measured arm poses and existing gripper commands. steps=1..40; native termination stops early. Returns snapshot_id and the first scene camera RGB image when available. Inspect completed feedback and images; this consumes action steps.",
            pydantic_model_to_input_schema(HoldArgs),
            readonly=False,
            args_model=HoldArgs,
            metadata=motion_meta,
        ),
    ]
    if opening_models:
        notes = {
            "move": " gripper_opening_m is a full pad gap in metres; omit to retain the drive target.",
            "release": " Optional opening_m per target requests a partial opening in metres; omission opens fully.",
        }
        specs = [
            replace(spec, description=spec.description + notes.get(spec.name, ""))
            for spec in specs
        ]
    return specs


def _opening_models_cache_key(opening_models: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    return tuple(
        (name, float(model.get("max_opening_m", 0.0)))
        for name, model in sorted(opening_models.items())
    )


def _prepare_gripper_tool(provider: GripperTools, spec: ToolSpec) -> ToolSpec | None:
    env_arms = provider.episode.description.environment.arms
    arm_names = tuple(arm.name for arm in env_arms)
    translation_only = _is_translation_only(env_arms)
    cache_key = (
        arm_names,
        _opening_models_cache_key(provider.opening_models),
        provider.max_steps_per_call,
        provider.skill_router is not None,
        translation_only,
    )
    if provider._spec_cache is None or provider._spec_cache[0] != cache_key:
        by_name = {
            item.name: item
            for item in tool_specs(
                list(arm_names),
                opening_models=provider.opening_models,
                max_steps_per_call=provider.max_steps_per_call,
                skill_routing_enabled=provider.skill_router is not None,
                translation_only=translation_only,
            )
        }
        provider._spec_cache = (cache_key, by_name)
    return provider._spec_cache[1].get(spec.name)


def _validate_or_reject(model_cls: type[BaseModel], payload: dict[str, Any], *, label: str) -> Any:
    try:
        return model_cls.model_validate(payload)
    except ValidationError as exc:
        details = []
        for err in exc.errors()[:2]:
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", str(err))
            details.append(f"{loc}: {msg}" if loc else msg)
        raise RequestRejected(f"Invalid {label} request: {'; '.join(details)}") from exc


def _arm_positions(state: Any) -> dict[str, tuple[float, float, float]]:
    arms = getattr(state, "arms", None)
    if not isinstance(arms, dict):
        return {}
    out: dict[str, tuple[float, float, float]] = {}
    for name, arm in arms.items():
        pose = getattr(arm, "control_pose", None)
        pos = getattr(pose, "position", None) if pose is not None else None
        if isinstance(pos, (list, tuple)) and len(pos) >= 3:
            try:
                out[name] = (float(pos[0]), float(pos[1]), float(pos[2]))
            except (TypeError, ValueError):
                continue
    return out


class GripperTools(ToolProvider):
    provider_id = "gripper"
    group = "@motion"

    def __init__(
        self,
        episode,
        *,
        max_steps_per_call: int | None = None,
        mcp_tools=None,
        raw_outputs: bool = False,
        skill_router=None,
        working_state=None,
    ):
        self.episode = episode
        if max_steps_per_call is None and mcp_tools is not None:
            move_cfg = mcp_tools.config_for("move")
            max_steps_per_call = getattr(move_cfg, "max_steps_per_call", 24)
        self.max_steps_per_call = int(24 if max_steps_per_call is None else max_steps_per_call)
        self.raw_outputs = bool(raw_outputs)
        self.skill_router = skill_router
        self.working_state = working_state
        self.opening_models = episode.description.environment.metadata.get("gripper_opening_models", {})
        self._active_tool_names: frozenset[str] | None = None
        self._spec_cache: tuple[tuple[Any, ...], dict[str, ToolSpec]] | None = None

    def _invoke_tool(self, handler, *args, **arguments):
        return self.episode.invoke(handler, *args, **arguments)

    @property
    def prompt_contributions(self):
        names = tuple(
            n for n in NAMES
            if self._active_tool_names is None or n in self._active_tool_names
        )
        if not names:
            return ()
        env_arms = self.episode.description.environment.arms
        translation_only = _is_translation_only(env_arms)
        parts = [
            "Gripper operation labels (not fixed callable names): " + ", ".join(names) + ". ",
            "Tool schemas define parameters, defaults, limits and returned evidence. ",
            "Read each arm's control_frame and grasp_site_description in the environment description. ",
            "call_ok reports call validity, not motion or object success. ",
            "Direct feedback reports the whole call: steps_executed counts accepted control commands; executed_native_steps counts environment steps. ",
            "Read state.native_steps, state.ended and remaining_steps for episode progress. ",
        ]
        if translation_only:
            parts.append(
                "Environment state uses arms[arm].control_pose (plus arms[arm].pose when compact formatting is active), gripper (normalized measured opening) and gripper_command (retained normalized drive intent). "
            )
        else:
            parts.append(
                "Environment state uses arms[arm].control_pose (plus arms[arm].pose [x,y,z,roll,pitch,yaw] matching move when compact formatting is active), gripper (normalized measured opening) and gripper_command (retained normalized drive intent). "
            )
        if self.opening_models:
            parts.append(
                "When metric calibration is available, arm metadata.gripper_opening_m is the actual signed pad gap in metres; "
                "gripper_target_opening_m describes the retained intent, and gripper_applied_target_opening_m describes the native slew-limited target. "
            )
        parts.append(
            "To preserve grip, omit the gripper argument; copying measured opening changes the command. "
        )
        if translation_only:
            parts.append(
                "Arms use fixed orientation (translation-only); move accepts position=[x,y,z] targets in world metres while preserving the fixed orientation, and feedback.arms[arm].target_pose/actual_pose measure the registered grasp site. Grasp-site arrival does not establish object attachment. "
            )
        else:
            parts.append(
                "State control_pose keeps its position and wxyz quaternion; move accepts singularity-free position/rotate targets or absolute 6-value pose targets [x,y,z,roll,pitch,yaw] (metres and fixed-axis XYZ radians), and feedback.arms[arm].target_pose/actual_pose report six values measuring the registered grasp site. Grasp-site arrival does not establish object attachment. "
            )
        parts.append(
            "When RGB triangulation is available, use the action snapshot_id directly if its receipt includes both views and their calibration. "
            "If a required view, calibration, or depth measurement is missing, request a fresh scene capture."
        )
        if not translation_only and any(arm.control is not None and arm.control.rotation == "fixed" for arm in env_arms):
            parts.append(
                " Arms with fixed rotation are translation-only; use position (without rotate) or preserve the arm's target or current orientation in move()."
            )
        if self.working_state is not None:
            parts.append(
                " When feedback includes working_state_alert, treat it as a deterministic anomaly/staleness warning and change approach or re-localize instead of repeating the failed action or stale coordinate."
            )
        return (PromptContribution(system="".join(parts), source="tools/gripper"),)

    def action_output(self, reply, *, cameras=None):
        self.episode.publish(reply)
        image_error = None
        image_metadata = {}
        try:
            images = [] if reply.snapshot is None or cameras == [] else snapshot_images(
                self.episode.env, reply.snapshot, cameras, mirror=self.episode.artifact_mirror
            )
            if images:
                image_metadata = snapshot_metadata(
                    reply.snapshot,
                    [image.name for image in images],
                    mirror=self.episode.artifact_mirror,
                    raw=self.raw_outputs,
                )
        except Exception as error:  # noqa: BLE001 - image transport must not replay acknowledged physical work.
            images = []
            image_error = f"{type(error).__name__}: {error}"
        state_raw = self.episode.state.model_dump(mode="json")
        state_payload = state_raw if self.raw_outputs else state_for_model(state_raw)
        feedback_payload = reply.feedback if self.raw_outputs else round_physical(reply.feedback)
        return ToolOutput(
            extra={
                "state": state_payload,
                "remaining_steps": self.episode.remaining_steps,
                "feedback": feedback_payload,
                **({"artifact_error": error} if (error := reply.artifact_error or image_error) else {}),
                "snapshot_id": None if reply.snapshot is None else reply.snapshot["snapshot_id"],
                **image_metadata,
                "image_cameras": [image.name for image in images],
            },
            images=images,
        )

    def _run_motion_program(self, request, method, *, cameras=None, opening_feedback=None, tool_name=None):
        """Run a model-level action by composing primitive service requests.

        ``EnvironmentClient.step`` is the canonical path: the tool program
        owns waypoint generation and stopping policy, while the service only
        executes one physical command at a time.
        """
        self.episode.require_active()
        start_state = self.episode.state.model_copy(deep=True)
        backend = ClientPrimitiveBackend(self.episode.env, start_state, on_reply=self.episode.accept_primitive)
        feedback = getattr(MotionExecutor(backend), method)(request)
        if opening_feedback:
            feedback["opening_requests"] = opening_feedback
        reply = backend.last_reply
        if reply is None:
            raise RequestRejected("The motion program did not execute a primitive step")
        if self.skill_router is not None and tool_name:
            suggested = self.skill_router.evaluate(tool_name, feedback)
            if suggested:
                feedback["suggested_skill"] = suggested
        if self.working_state is not None and tool_name:
            alert = self.working_state.record_motion(
                tool_name,
                feedback,
                request=request,
                start_positions=_arm_positions(start_state),
                end_positions=_arm_positions(reply.state_after),
                end_state_version=getattr(reply.state_after, "state_version", None),
                end_arm_states=getattr(reply.state_after, "arms", None),
            )
            if alert:
                feedback["working_state_alert"] = alert
        # Several primitive receipts form one model tool result. Publish only
        # the final receipt once and attach the aggregate tool feedback.
        reply = reply.model_copy(update={
            "state_before": start_state,
            "feedback": feedback,
        })
        return self.action_output(reply, cameras=cameras)

    def _metric_targets(self, targets, *, key="gripper_opening_m"):
        converted, feedback = [], {}
        for target in targets:
            row = target.model_dump(exclude_none=True) if isinstance(target, BaseModel) else dict(target)
            if self.opening_models and "gripper" in row:
                raise RequestRejected("Use gripper_opening_m in metres; native gripper is not a tool parameter")
            if key in row and row[key] is not None:
                model = self.opening_models.get(row["arm"])
                if model is None:
                    raise RequestRejected("This arm has no metric opening calibration")
                row["gripper"], feedback[row["arm"]] = native_opening(row.pop(key), model)
            converted.append(row)
        return converted, feedback

    @tool(
        policy=_MOTION_POLICY,
        tags=_MOTION_TAGS,
        compact=compact_move_payload,
        prepare=_prepare_gripper_tool,
    )
    def move(
        self,
        targets,
        profile: Profile = "standard",
        max_steps=None,
        position_tolerance_m=None,
        orientation_tolerance_rad=None,
    ):
        steps = self.max_steps_per_call if max_steps is None else max_steps
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= self.max_steps_per_call:
            raise RequestRejected(f"max_steps must be an integer between 1 and {self.max_steps_per_call}")
        already_validated = bool(targets) and all(isinstance(t, BaseModel) for t in targets)
        if already_validated:
            # Toolkit already validated MoveArgs once; construct MoveRequest without double validation.
            move_targets: list[MoveTarget] = []
            opening_feedback: dict[str, Any] = {}
            for item in targets:
                gripper_val = getattr(item, "gripper", None)
                if self.opening_models:
                    metric_val = getattr(item, "gripper_opening_m", None)
                    if metric_val is not None:
                        model = self.opening_models.get(item.arm)
                        if model is None:
                            raise RequestRejected("This arm has no metric opening calibration")
                        gripper_val, opening_feedback[item.arm] = native_opening(metric_val, model)
                rot = getattr(item, "rotate", None)
                rot_val = (
                    RelativeRotation.model_construct(axis=rot.axis, angle_rad=rot.angle_rad, frame=rot.frame)
                    if rot is not None
                    else None
                )
                move_targets.append(
                    MoveTarget.model_construct(
                        arm=item.arm,
                        pose=getattr(item, "pose", None),
                        position=getattr(item, "position", None),
                        rotate=rot_val,
                        gripper=gripper_val,
                    )
                )
            request = MoveRequest.model_construct(
                targets=move_targets,
                profile=profile,
                max_steps=steps,
                position_tolerance_m=position_tolerance_m,
                orientation_tolerance_rad=orientation_tolerance_rad,
            )
        else:
            raw_targets, opening_feedback = self._metric_targets(targets)
            request = _validate_or_reject(
                MoveRequest,
                {
                    "profile": profile,
                    "targets": raw_targets,
                    "max_steps": steps,
                    "position_tolerance_m": position_tolerance_m,
                    "orientation_tolerance_rad": orientation_tolerance_rad,
                },
                label="move",
            )
        return self._run_motion_program(
            request,
            "move",
            cameras=self._action_cameras([target.arm for target in request.targets]),
            opening_feedback=opening_feedback,
            tool_name="move",
        )

    def _action_cameras(self, arms):
        cameras = self.episode.description.environment.cameras
        scene = [camera.name for camera in cameras if camera.role == "scene"]
        wrist_cameras = [camera for camera in cameras if camera.role == "wrist"]
        arm_set = set(arms)
        if len(self.episode.description.environment.arms) == 1:
            wrists = [
                camera.name
                for camera in wrist_cameras
                if getattr(camera, "arm", None) in (None, *arm_set)
            ]
        elif any(getattr(camera, "arm", None) is not None for camera in wrist_cameras):
            wrists = [
                camera.name
                for camera in wrist_cameras
                if getattr(camera, "arm", None) in arm_set
            ]
        else:
            wrists = [
                camera.name
                for camera in wrist_cameras
                if any(arm in camera.name for arm in arms)
            ]
        return scene[:1] + wrists

    def _gripper(self, targets, action, steps):
        if not isinstance(targets, (list, tuple)) or not targets:
            raise RequestRejected(f"Invalid {action} request: targets must be a non-empty list")
        raw_targets, opening_feedback = self._metric_targets(targets, key="opening_m")
        if any("arm" not in target for target in raw_targets):
            raise RequestRejected(f"Invalid {action} request: each target requires an arm name")
        if action == "grasp" and any(set(target) != {"arm"} for target in raw_targets):
            raise RequestRejected("grasp takes arm names only and preserves the closing preload")
        request = _validate_or_reject(
            GripperRequest,
            {
                "arms": [target["arm"] for target in raw_targets],
                "action": action,
                "steps": steps,
                "openings": {target["arm"]: target["gripper"] for target in raw_targets if "gripper" in target},
            },
            label=action,
        )
        return self._run_motion_program(
            request,
            "gripper",
            cameras=self._action_cameras(request.arms),
            opening_feedback=opening_feedback,
            tool_name=action,
        )

    @tool(
        policy=_MOTION_POLICY,
        tags=_MOTION_TAGS,
        compact=compact_motion_payload,
        prepare=_prepare_gripper_tool,
    )
    def grasp(self, targets, steps=DEFAULT_GRIPPER_STEPS):
        return self._gripper(targets, "grasp", steps)

    @tool(
        policy=_MOTION_POLICY,
        tags=_MOTION_TAGS,
        compact=compact_motion_payload,
        prepare=_prepare_gripper_tool,
    )
    def release(self, targets, steps=DEFAULT_GRIPPER_STEPS):
        return self._gripper(targets, "release", steps)

    @tool(
        args_model=HoldArgs,
        policy=_MOTION_POLICY,
        tags=_MOTION_TAGS,
        compact=compact_motion_payload,
        prepare=_prepare_gripper_tool,
    )
    def hold(self, steps=1):
        cameras = [camera.name for camera in self.episode.description.environment.cameras if camera.role == "scene"]
        request = _validate_or_reject(HoldRequest, {"steps": steps}, label="hold")
        return self._run_motion_program(request, "hold", cameras=cameras[:1] or None, tool_name="hold")
