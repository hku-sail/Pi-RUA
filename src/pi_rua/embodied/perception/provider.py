"""Read and localize immutable scenes without owning motion or lifecycle."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, create_model, field_validator, model_validator

from pi_rua.core.contracts import CaptureRequest, RequestRejected
from pi_rua.core.spec import BASELINE_V2_TOOL_CONFIG_SPECS
from pi_rua.core.tool_contracts import (
    TOOL_TAG_INITIAL_SCENE,
    TOOL_TAG_LOCALIZATION,
    TOOL_TAG_OBSERVATION,
    ToolConfigSpec,
    ToolExecutionPolicy,
    ToolMetadata,
    ToolSpec,
    pydantic_model_to_input_schema,
)
from pi_rua.core.types import StrictNonNegInt, reject_bool_as_int
from pi_rua.embodied.perception.grounding_subloop import (
    GroundingRuntimeConfig,
    GroundTargetToolConfig,
    run_grounding_subloop,
)
from pi_rua.embodied.perception.methods import build_locate_tool_spec
from pi_rua.embodied.perception.methods.schemas import (
    normalize_crop_zoom_arguments,
    normalize_locate_arguments,
)
from pi_rua.embodied.perception.perception import crop_zoom, locate, snapshot_images, snapshot_metadata
from pi_rua.embodied.perception.snapshots import (
    format_camera_sizes_wh_clause,
    manifest_camera_size_hw,
)
from pi_rua.embodied.presentation import (
    compact_locate_payload,
    compact_scene_payload,
    state_for_model,
)
from pi_rua.runtime.context.prompt import PromptContribution
from pi_rua.runtime.tools.toolkit import ToolOutput, ToolProvider, tool

NAMES = ("view_env_state", "capture_scene", "locate", "crop_zoom", "ground_target")
_OPT_IN_LOCATE_METHODS = frozenset({"epipolar", "project"})


def _validate_ground_target_env(cfg: GroundTargetToolConfig, caps: Any) -> None:
    if cfg.enabled and not getattr(caps, "calibrated_cameras", ()):
        raise ValueError("mcp_tools.ground_target requires at least one calibrated camera")


GROUND_TARGET_TOOL_CONFIG_SPEC = ToolConfigSpec(
    name="ground_target",
    options_model=GroundTargetToolConfig,
    resolved_model=GroundTargetToolConfig,
    default_enabled=False,
    is_baseline_v2=False,
    validate_env_fn=_validate_ground_target_env,
)

TOOL_CONFIG_SPECS: tuple[ToolConfigSpec, ...] = (
    *(
        spec
        for spec in BASELINE_V2_TOOL_CONFIG_SPECS
        if spec.name in ("view_env_state", "capture_scene", "locate", "crop_zoom")
    ),
    GROUND_TARGET_TOOL_CONFIG_SPEC,
)

_VIEW_STATE_POLICY = ToolExecutionPolicy(resource_key="episode", concurrency="parallel")
_CAPTURE_POLICY = ToolExecutionPolicy(resource_key="episode", concurrency="exclusive")
_PERCEPTION_POLICY = ToolExecutionPolicy(resource_key="perception", concurrency="parallel")


NonNegInt = StrictNonNegInt
StepIndexInt = Annotated[int, Field(ge=-1), BeforeValidator(reject_bool_as_int)]
Pixel2 = tuple[NonNegInt, NonNegInt]
BoxXyxy = tuple[NonNegInt, NonNegInt, NonNegInt, NonNegInt]


def _cam_literal(cameras: list[str] | tuple[str, ...]) -> Any:
    if not cameras:
        return str
    return Literal[tuple(cameras)]  # type: ignore[valid-type]


def _build_camera_list_model(name: str, cameras: list[str], *, include_step: bool = False) -> type[BaseModel]:
    cam_type = _cam_literal(cameras)
    max_cams = max(1, len(cameras))

    class _BaseCamModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        @field_validator("cameras", check_fields=False)
        @classmethod
        def _unique_cameras(cls, value):
            if value is not None and len(set(value)) != len(value):
                raise ValueError("cameras must contain unique items")
            return value

    fields: dict[str, Any] = {}
    if include_step:
        fields["step"] = (StepIndexInt, -1)
    fields["cameras"] = (
        list[cam_type] | None,
        Field(default=None, min_length=1, max_length=max_cams, json_schema_extra={"uniqueItems": True}),
    )
    return create_model(name, __base__=_BaseCamModel, **fields)


def _build_crop_zoom_args(cameras: list[str], *, batch_boxes: bool = False) -> type[BaseModel]:
    cam_type = _cam_literal(cameras)
    if not batch_boxes:
        single_fields: dict[str, Any] = {
            "snapshot_id": (str, Field(min_length=1)),
            "camera": (cam_type, ...),
            "box_xyxy": (BoxXyxy, ...),
            "draw_grid": (bool, False),
        }
        return create_model(
            "DynamicCropZoomArgs",
            __config__=ConfigDict(extra="forbid"),
            **single_fields,
        )

    class _BaseCropBoxSpec(BaseModel):
        model_config = ConfigDict(extra="forbid")
        box_xyxy: BoxXyxy
        draw_grid: bool | None = None

    spec_fields: dict[str, Any] = {"camera": (cam_type | None, None)}
    CropBoxSpec = create_model(
        "DynamicCropBoxSpec",
        __base__=_BaseCropBoxSpec,
        **spec_fields,
    )

    class _BaseCropZoomModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        @field_validator("boxes", mode="before", check_fields=False)
        @classmethod
        def _normalize_bare_boxes(cls, value: Any) -> Any:
            if not isinstance(value, (list, tuple)):
                return value
            out = []
            for item in value:
                if isinstance(item, (list, tuple)):
                    out.append({"box_xyxy": item})
                else:
                    out.append(item)
            return out

        @model_validator(mode="after")
        def _validate_single_or_batch(self):
            has_single = getattr(self, "box_xyxy", None) is not None
            has_batch = getattr(self, "boxes", None) is not None
            if has_single == has_batch:
                raise ValueError("Specify exactly one of box_xyxy (single ROI) or boxes (1..4 ROIs)")
            top_camera = getattr(self, "camera", None)
            if has_single and top_camera is None:
                raise ValueError("camera is required when supplying box_xyxy")
            if has_batch:
                for entry in getattr(self, "boxes", None) or ():
                    entry_cam = getattr(entry, "camera", None) if isinstance(entry, BaseModel) else None
                    if entry_cam is None and top_camera is None:
                        raise ValueError("Each boxes entry must specify camera or provide top-level camera")
            return self

    batch_fields: dict[str, Any] = {
        "snapshot_id": (str, Field(min_length=1)),
        "camera": (cam_type | None, None),
        "box_xyxy": (BoxXyxy | None, None),
        "boxes": (
            list[CropBoxSpec] | None,
            Field(default=None, min_length=1, max_length=4),
        ),
        "draw_grid": (bool, False),
    }
    return create_model(
        "DynamicCropZoomArgs",
        __base__=_BaseCropZoomModel,
        **batch_fields,
    )


def _build_ground_target_args() -> type[BaseModel]:
    class _GroundTargetArgs(BaseModel):
        model_config = ConfigDict(extra="forbid")

        target_description: str = Field(
            min_length=1,
            max_length=500,
            description=(
                "Concise description of the exact physical surface or landmark to localize in 3D "
                "(e.g. 'red mug upright rim lip', 'stove knob center', 'wooden plate interior center')."
            ),
        )
        snapshot_id: str | None = Field(
            default=None,
            min_length=1,
            description="Optional immutable snapshot_id to inspect (defaults to latest recorded snapshot).",
        )
        anchor_hint: str | None = Field(
            default=None,
            max_length=300,
            description="Optional visual or spatial hint (e.g. 'left counter near toaster').",
        )
        max_turns: Annotated[int, Field(ge=1, le=12), BeforeValidator(reject_bool_as_int)] | None = Field(
            default=None,
            description="Optional per-call turn budget cap for the isolated visual search sub-loop.",
        )

    return _GroundTargetArgs


def tool_policies() -> dict[str, ToolExecutionPolicy]:
    return {
        "view_env_state": _VIEW_STATE_POLICY,
        "capture_scene": _CAPTURE_POLICY,
        "locate": _PERCEPTION_POLICY,
        "crop_zoom": _PERCEPTION_POLICY,
        "ground_target": _PERCEPTION_POLICY,
    }


def tool_specs(
    cameras,
    *,
    segmentation_enabled=True,
    depth_cameras=None,
    calibrated_cameras=None,
    scene_geometry=False,
    device_episode=False,
    crop_zoom_enabled=False,
    crop_zoom_batch_boxes=False,
    allowed_locate_methods=None,
    ground_target_enabled=False,
    camera_image_sizes_hw: Mapping[str, tuple[int, int]] | None = None,
) -> list[ToolSpec]:
    cameras = list(cameras)
    calibrated_cameras = list(cameras) if calibrated_cameras is None else list(calibrated_cameras)
    depth_cameras = list(cameras) if depth_cameras is None else list(depth_cameras)
    depth_cameras = [name for name in depth_cameras if name in calibrated_cameras]

    view_model = _build_camera_list_model("DynamicViewEnvStateArgs", cameras, include_step=True)
    capture_model = _build_camera_list_model("DynamicCaptureSceneArgs", cameras, include_step=False)

    view_meta = ToolMetadata(
        policy=_VIEW_STATE_POLICY,
        tags=frozenset({TOOL_TAG_OBSERVATION, "state_observation", TOOL_TAG_INITIAL_SCENE}),
        group="@scene",
        compact_fn=compact_scene_payload,
    )
    capture_meta = ToolMetadata(
        policy=_CAPTURE_POLICY,
        tags=frozenset({TOOL_TAG_OBSERVATION, "state_observation", "produces_snapshot", TOOL_TAG_INITIAL_SCENE}),
        group="@scene",
        compact_fn=compact_scene_payload,
    )
    locate_meta = ToolMetadata(
        policy=_PERCEPTION_POLICY,
        tags=frozenset({TOOL_TAG_OBSERVATION, TOOL_TAG_LOCALIZATION}),
        group="@scene",
        compact_fn=compact_locate_payload,
    )
    crop_zoom_meta = ToolMetadata(
        policy=_PERCEPTION_POLICY,
        tags=frozenset({TOOL_TAG_OBSERVATION}),
        group="@scene",
        compact_fn=compact_locate_payload,
    )

    specs = [
        ToolSpec(
            "view_env_state",
            "Read completed RGB/state records without depth capture or physics. Calibration may be unavailable; use the declared scene-capture tool for calibrated geometry. step=-1 selects the latest record; step=0 the initial record."
            if depth_cameras
            else "Read completed RGB/state records without advancing physics. Calibration may be unavailable; use capture_scene for calibrated geometry. step=-1 selects the latest record; step=0 the initial record.",
            pydantic_model_to_input_schema(view_model),
            readonly=True,
            args_model=view_model,
            metadata=view_meta,
        ),
        ToolSpec(
            "capture_scene",
            "Freeze RGB, depth and calibration from one state without advancing action steps. Pass the returned immutable snapshot_id to the declared feature-localization tool; RGB is attached."
            if depth_cameras
            else "Freeze RGB and calibration from one state without advancing action steps. RGB is attached; use its immutable snapshot_id for localization. Calibration belongs to each returned image grid.",
            pydantic_model_to_input_schema(capture_model),
            readonly=True,
            args_model=capture_model,
            metadata=capture_meta,
        ),
    ]
    if device_episode:
        specs = [
            replace(
                spec,
                description=(
                    "Read completed immutable image/state records; step is the record index, not simulated physics."
                    if spec.name == "view_env_state"
                    else "Freeze current camera streams and calibration into an immutable snapshot. Camera timing and depth pairing are described in its metadata; capture does not calibrate devices."
                ),
            )
            for spec in specs
        ]
    if not calibrated_cameras:
        specs = [
            replace(
                spec,
                description=(
                    "Read completed RGB/state records without advancing physics; world-frame camera calibration is unavailable. "
                    "step=-1 selects the latest record; step=0 the initial record."
                    if spec.name == "view_env_state"
                    else "Freeze RGB into an immutable snapshot; camera extrinsics are unavailable. Intrinsics may be provided in snapshot metadata. "
                    "Use snapshot_id for 2D segmentation when exposed; capture does not recover calibration."
                ),
            )
            for spec in specs
        ]

    locate_spec = build_locate_tool_spec(
        cameras,
        segmentation_enabled=segmentation_enabled,
        depth_cameras=depth_cameras,
        calibrated_cameras=calibrated_cameras,
        scene_geometry=scene_geometry,
        allowed_locate_methods=allowed_locate_methods,
        camera_image_sizes_hw=camera_image_sizes_hw,
    )
    if locate_spec is not None:
        specs.append(replace(locate_spec, metadata=locate_meta))

    enabled_locate_methods = (
        tuple(locate_spec.input_schema.get("properties", {}).get("method", {}).get("enum", ()))
        if locate_spec is not None
        else ()
    )
    if crop_zoom_enabled:
        if "epipolar" in enabled_locate_methods:
            if "project" in enabled_locate_methods:
                locate_hint = " (for standard 3D localization, prefer locate(method='epipolar') -> optional locate(method='project') -> move first)"
            else:
                locate_hint = " (for standard 3D localization, prefer locate(method='epipolar') -> move first)"
        else:
            locate_hint = ""
        crop_model = _build_crop_zoom_args(cameras, batch_boxes=bool(crop_zoom_batch_boxes))
        batch_hint = (
            " (or optionally boxes=[{camera?, box_xyxy, draw_grid?}, ...] for up to 4 crops)"
            if crop_zoom_batch_boxes
            else ""
        )
        bounds_clause = format_camera_sizes_wh_clause(
            camera_image_sizes_hw, cameras, style="crop_bounds"
        )
        specs.append(
            ToolSpec(
                "crop_zoom",
                "Crop and magnify a small or unclear region of interest from one immutable snapshot without advancing physics"
                f"{locate_hint}. "
                f"Supply camera and box_xyxy=[x_min,y_min,x_max,y_max] in absolute pixels within {bounds_clause} "
                "(never 0..1000 normalized; check image_sizes_wh [width, height] returned with each image; minimum 8x8 px)"
                f"{batch_hint}. "
                "Set draw_grid=true to overlay full-image x=/y= tick lines when reading precise [x,y] coordinates for locate().",
                pydantic_model_to_input_schema(crop_model),
                readonly=True,
                args_model=crop_model,
                metadata=crop_zoom_meta,
            )
        )
    if ground_target_enabled and calibrated_cameras:
        gt_model = _build_ground_target_args()
        specs.append(
            ToolSpec(
                "ground_target",
                "Run an isolated read-only multi-view visual grounding sub-loop (crop_zoom + epipolar/triangulate + project) "
                "on one immutable snapshot without advancing physics or cluttering your main context. "
                "Prefer calling ground_target(target_description=...) FIRST when you need a calibrated 3D [x,y,z] coordinate "
                "for an object, rim, handle, control, or placement destination; returns the verified 3D point_3d, "
                "per-camera pixel projections, confidence, and numbered crosshair verification overlay(s).",
                pydantic_model_to_input_schema(gt_model),
                readonly=True,
                args_model=gt_model,
                metadata=locate_meta,
            )
        )
    return specs


def _prepare_scene_tool(provider: SceneTools, spec: ToolSpec) -> ToolSpec | None:
    return provider._get_cached_specs().get(spec.name)


class SceneTools(ToolProvider):
    provider_id = "scene"
    group = "@scene"

    def __init__(
        self,
        episode,
        *,
        perception=None,
        mcp_tools=None,
        crop_zoom_enabled=None,
        crop_zoom_batch_boxes=None,
        allowed_locate_methods=None,
        epipolar_guidance=None,
        ground_target_config: GroundTargetToolConfig | None = None,
        grounding_runtime: GroundingRuntimeConfig | None = None,
        raw_outputs: bool = False,
        working_state=None,
    ):
        self.episode = episode
        self.perception = perception
        if mcp_tools is not None:
            cz_cfg = mcp_tools.config_for("crop_zoom", False)
            if crop_zoom_enabled is None:
                crop_zoom_enabled = bool(cz_cfg)
            if crop_zoom_batch_boxes is None:
                crop_zoom_batch_boxes = bool(getattr(cz_cfg, "batch_boxes", False))
            locate_cfg = mcp_tools.config_for("locate")
            if locate_cfg is not None:
                if epipolar_guidance is None:
                    epipolar_guidance = bool(getattr(locate_cfg, "epipolar_guidance", False))
                if allowed_locate_methods is None:
                    allowed_locate_methods = (
                        getattr(locate_cfg, "methods", ()) if getattr(locate_cfg, "enabled", False) else ()
                    )
            if ground_target_config is None:
                gt_cfg = mcp_tools.config_for("ground_target")
                if isinstance(gt_cfg, GroundTargetToolConfig):
                    ground_target_config = gt_cfg
                elif isinstance(gt_cfg, bool):
                    ground_target_config = GroundTargetToolConfig(enabled=gt_cfg)
        self.crop_zoom_enabled = bool(crop_zoom_enabled)
        self.crop_zoom_batch_boxes = bool(crop_zoom_batch_boxes) and self.crop_zoom_enabled
        self.epipolar_guidance = bool(epipolar_guidance)
        self.allowed_locate_methods = (
            tuple(allowed_locate_methods) if allowed_locate_methods is not None else None
        )
        self.ground_target_config = ground_target_config or GroundTargetToolConfig(enabled=False)
        self.grounding_runtime = grounding_runtime
        self.raw_outputs = bool(raw_outputs)
        self.working_state = working_state
        self._active_tool_names: frozenset[str] | None = None
        self._cached_specs_key: tuple[Any, ...] | None = None
        self._cached_specs: dict[str, ToolSpec] = {}
        self._cached_specs_list: list[ToolSpec] = []

    def _invoke_tool(self, handler, *args, **arguments):
        return self.episode.invoke(handler, *args, **arguments)

    def _resolve_camera_image_sizes_hw(self) -> dict[str, tuple[int, int]]:
        caps = getattr(self.episode, "_effective_capabilities", None)
        cap_sizes = getattr(caps, "camera_image_sizes_hw", None)
        if isinstance(cap_sizes, Mapping) and cap_sizes:
            return {str(k): (int(v[0]), int(v[1])) for k, v in cap_sizes.items() if len(v) == 2}
        snap = getattr(self.episode, "latest_snapshot", None)
        snap_cams = snap.get("cameras") if isinstance(snap, Mapping) else None
        if isinstance(snap_cams, Mapping):
            sizes: dict[str, tuple[int, int]] = {}
            for cam, entry in snap_cams.items():
                if isinstance(entry, Mapping):
                    try:
                        sizes[str(cam)] = manifest_camera_size_hw(entry)
                    except ValueError:
                        pass
            return sizes
        return {}

    def _spec_cache_key(self) -> tuple[Any, ...]:
        env = self.episode.description.environment
        cam_sig = tuple((c.name, bool(getattr(c, "has_depth", False)), bool(getattr(c, "has_calibration", False))) for c in env.cameras)
        sizes_hw = self._resolve_camera_image_sizes_hw()
        sizes_sig = tuple(sorted((cam, hw[0], hw[1]) for cam, hw in sizes_hw.items()))
        return (
            cam_sig,
            sizes_sig,
            self.perception is not None,
            bool(env.metadata.get("scene_geometry", False)),
            getattr(self.episode.description, "protocol_version", None) == "devices-1",
            self.crop_zoom_enabled,
            self.crop_zoom_batch_boxes,
            self.allowed_locate_methods,
            bool(self.ground_target_config.enabled),
        )

    def _get_cached_specs(self) -> dict[str, ToolSpec]:
        key = self._spec_cache_key()
        if self._cached_specs_key != key:
            cameras = self.episode.description.environment.cameras
            sizes_hw = self._resolve_camera_image_sizes_hw()
            specs = tool_specs(
                [camera.name for camera in cameras],
                segmentation_enabled=self.perception is not None,
                depth_cameras=[camera.name for camera in cameras if getattr(camera, "has_depth", False)],
                calibrated_cameras=[camera.name for camera in cameras if getattr(camera, "has_calibration", False)],
                scene_geometry=self.episode.description.environment.metadata.get("scene_geometry", False),
                device_episode=getattr(self.episode.description, "protocol_version", None) == "devices-1",
                crop_zoom_enabled=self.crop_zoom_enabled,
                crop_zoom_batch_boxes=self.crop_zoom_batch_boxes,
                allowed_locate_methods=self.allowed_locate_methods,
                ground_target_enabled=bool(self.ground_target_config.enabled),
                camera_image_sizes_hw=sizes_hw or None,
            )
            self._cached_specs_list = specs
            self._cached_specs = {spec.name: spec for spec in specs}
            self._cached_specs_key = key
        return self._cached_specs

    def _specs(self, *, respect_active: bool = True) -> list[ToolSpec]:
        self._get_cached_specs()
        specs = list(self._cached_specs_list)
        if respect_active and self._active_tool_names is not None:
            specs = [s for s in specs if s.name in self._active_tool_names]
        return specs

    @property
    def prompt_contributions(self):
        specs = self._specs(respect_active=True)
        if not specs:
            return ()
        methods = next(
            (spec.input_schema["properties"]["method"]["enum"] for spec in specs if spec.name == "locate"),
            [],
        )
        method_description = ", ".join(methods)
        if "pixels" in methods and "triangulate" not in methods and "project" not in methods:
            method_description = "segment and pixels" if "segment" in methods else "pixels only; segmentation is unavailable"
        has_ground_target = any(spec.name == "ground_target" for spec in specs)
        ground_target_hint = (
            " Prefer ground_target(target_description=...) first when you need a calibrated 3D [x,y,z] coordinate "
            "from a snapshot; it isolates multi-view zooming and epipolar/triangulation search and returns the "
            "verified 3D point with crosshair overlay(s)."
            if has_ground_target
            else ""
        )
        return (
            PromptContribution(
                system=(
                    "Scene operation labels (not fixed callable names): "
                    + ", ".join(spec.name for spec in specs)
                    + ". "
                    + (
                        f"Available locate methods: {method_description}. "
                        if methods
                        else "Feature localization is unavailable. "
                    )
                    + "See the tool schema for arguments and result fields. "
                    "Snapshots are immutable historical measurements, not promises that objects remain in those locations."
                    + ground_target_hint
                ),
                source="tools/scene",
            ),
        )

    def robot_reference(self):
        metadata = self.episode.description.environment.metadata
        ref = metadata.get("artifacts", {}).get("robot_calibration")
        if ref is None:
            return {}
        return {
            "robot_calibration_path": str(self.episode.artifact_mirror.local_path(ref)),
            "robot_calibration_sha256": ref["sha256"],
            "robot_manual": metadata["robot_manual"],
        }

    @tool(
        policy=_VIEW_STATE_POLICY,
        tags=(TOOL_TAG_OBSERVATION, "state_observation", TOOL_TAG_INITIAL_SCENE),
        readonly=True,
        compact=compact_scene_payload,
        prepare=_prepare_scene_tool,
    )
    def view_env_state(self, step=-1, cameras=None):
        manifest = self.episode.env.record(step)
        images = snapshot_images(self.episode.env, manifest, cameras, mirror=self.episode.artifact_mirror)
        state_payload = manifest["state"] if self.raw_outputs else state_for_model(manifest["state"])
        return ToolOutput(
            extra={
                "record_index": manifest.get("record_index", step),
                "state": state_payload,
                "state_version": manifest["state_version"],
                **(
                    {"command_index": manifest["state"]["completed_commands"]}
                    if manifest["state"].get("kind") == "devices"
                    else {"step": manifest["state"]["native_steps"]}
                ),
                "snapshot_id": manifest["snapshot_id"],
                "image_cameras": [image.name for image in images],
                **snapshot_metadata(
                    manifest,
                    [image.name for image in images],
                    mirror=self.episode.artifact_mirror,
                    raw=self.raw_outputs,
                ),
                **self.robot_reference(),
            },
            images=images,
        )

    @tool(
        policy=_CAPTURE_POLICY,
        tags=(TOOL_TAG_OBSERVATION, "state_observation", "produces_snapshot", TOOL_TAG_INITIAL_SCENE),
        readonly=True,
        compact=compact_scene_payload,
        prepare=_prepare_scene_tool,
    )
    def capture_scene(self, cameras=None):
        manifest: Any = self.episode.env.capture(CaptureRequest(cameras=cameras))
        record_snapshot: Any = getattr(self.episode, "record_snapshot", None)
        if callable(record_snapshot):
            manifest = record_snapshot(manifest)
        else:
            self.episode.latest_snapshot = manifest
        images = snapshot_images(self.episode.env, manifest, cameras, mirror=self.episode.artifact_mirror)
        state_payload = manifest["state"] if self.raw_outputs else state_for_model(manifest["state"])
        return ToolOutput(
            extra={
                "snapshot_id": manifest["snapshot_id"],
                "state_version": manifest["state_version"],
                "state": state_payload,
                "cameras": list(manifest["cameras"]),
                "image_cameras": [image.name for image in images],
                **snapshot_metadata(
                    manifest,
                    [image.name for image in images],
                    mirror=self.episode.artifact_mirror,
                    raw=self.raw_outputs,
                ),
                **self.robot_reference(),
            },
            images=images,
        )

    @tool(
        policy=_PERCEPTION_POLICY,
        tags=(TOOL_TAG_OBSERVATION, TOOL_TAG_LOCALIZATION),
        readonly=True,
        compact=compact_locate_payload,
        prepare=_prepare_scene_tool,
    )
    def locate(self, **arguments):
        normalized = normalize_locate_arguments(arguments)

        method = normalized.get("method")
        if self.allowed_locate_methods is not None:
            if method not in self.allowed_locate_methods:
                raise RequestRejected(f"Locate method {method!r} is disabled")
        elif method in _OPT_IN_LOCATE_METHODS:
            raise RequestRejected(f"Locate method {method!r} is disabled")
        output = locate(
            self.episode,
            perception=self.perception,
            raw_outputs=self.raw_outputs,
            epipolar_guidance=self.epipolar_guidance,
            **normalized,
        )
        if self.working_state is not None and output.success:
            current_sv = getattr(getattr(self.episode, "state", None), "state_version", None)
            self.working_state.record_localization(
                output.extra,
                source=f"locate:{method}",
                current_state_version=current_sv,
            )
        return output

    @tool(
        policy=_PERCEPTION_POLICY,
        tags=("observation",),
        readonly=True,
        compact=compact_locate_payload,
        prepare=_prepare_scene_tool,
    )
    def crop_zoom(self, **arguments):
        normalized = normalize_crop_zoom_arguments(arguments)
        if normalized.get("boxes") is not None and not self.crop_zoom_batch_boxes:
            raise RequestRejected(
                "crop_zoom batch boxes is disabled; supply camera and box_xyxy"
            )
        return crop_zoom(self.episode, raw_outputs=self.raw_outputs, **normalized)

    @tool(
        policy=_PERCEPTION_POLICY,
        tags=(TOOL_TAG_OBSERVATION, TOOL_TAG_LOCALIZATION),
        readonly=True,
        compact=compact_locate_payload,
        prepare=_prepare_scene_tool,
    )
    def ground_target(
        self,
        *,
        target_description: str,
        snapshot_id: str | None = None,
        anchor_hint: str | None = None,
        max_turns: int | None = None,
    ):
        if not self.ground_target_config.enabled:
            raise RequestRejected("ground_target is disabled")
        output = run_grounding_subloop(
            self.episode,
            target_description=target_description,
            config=self.ground_target_config,
            runtime=self.grounding_runtime,
            snapshot_id=snapshot_id,
            anchor_hint=anchor_hint,
            max_turns=max_turns,
            allowed_locate_methods=self.allowed_locate_methods,
            epipolar_guidance=self.epipolar_guidance,
        )
        if self.working_state is not None and output.success:
            current_sv = getattr(getattr(self.episode, "state", None), "state_version", None)
            self.working_state.record_localization(
                output.extra,
                source="ground_target",
                current_state_version=current_sv,
            )
        return output
