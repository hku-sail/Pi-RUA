"""Synchronous isolated visual grounding sub-loop (`ground_target`).

Isolates multi-turn static visual search (`crop_zoom` + calibrated `locate`) and
its pixel-hunting reasoning CoT inside an ephemeral child sub-loop via an
injected Layer-1 ``SubloopModelClient`` so Layer 2 stays free of HTTP/provider
transport details and the main robot actor's append-only KV-cache prefix stays
untouched.
"""

from __future__ import annotations

import base64
import functools
import inspect
import json
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_serializer

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.types import reject_bool_as_int
from pi_rua.embodied.perception.methods import resolve_enabled_locate_methods
from pi_rua.embodied.perception.methods.schemas import (
    normalize_crop_zoom_arguments,
    normalize_locate_arguments,
)
from pi_rua.embodied.perception.perception import crop_zoom, locate, snapshot_images
from pi_rua.embodied.perception.snapshots import (
    manifest_camera_size_hw,
    manifest_camera_size_wh,
    resolve_snapshot_token,
)
from pi_rua.runtime.context.projection import inject_image_sizes_wh
from pi_rua.runtime.provider.subloop_client import (
    SubloopModelClient,
    SubloopModelClientFactory,
    SubloopToolCall,
    SubloopTurnError,
    SubloopTurnRequest,
    SubloopTurnResponse,
    create_runtime_subloop_client,
)
from pi_rua.runtime.telemetry.logging import get_logger
from pi_rua.embodied.presentation import (
    LOCATE_DECIMALS_ANGLE_ERROR,
    LOCATE_DECIMALS_METERS,
    LOCATE_DECIMALS_PIXELS,
)
from pi_rua.runtime.tools.presentation import round_compact
from pi_rua.runtime.tools.toolkit import ImageAttachment, ToolOutput

logger = get_logger("perception.ground_target")

_DEFAULT_MAX_TURNS = 6
_DEFAULT_MAX_OUTPUT_TOKENS = 16384
_DEFAULT_RETURN_PROJECT_VIEWS = 2
_ALLOWED_SUBLOOP_LOCATE_METHODS = ("epipolar", "triangulate", "project")
_ALLOWED_SUBLOOP_TOOLS = frozenset({"crop_zoom", "locate"})
_VALID_STATUSES = frozenset({"ok", "not_visible", "ambiguous"})
_VALID_CONFIDENCES = frozenset({"high", "medium", "low"})

_OUTPUT_JSON_CONTRACT = (
    '{"status": "ok" | "not_visible" | "ambiguous", '
    '"point_3d": [x, y, z] | null, '
    '"confidence": "high" | "medium" | "low", '
    '"reprojection_error_px": number | null, '
    '"ray_angle_deg": number | null, '
    '"notes": "short factual note (<= 200 chars)"}'
)


def build_subloop_instructions(
    allowed_methods: frozenset[str],
    *,
    has_depth: bool,
    has_calibration: bool,
) -> str:
    """Dynamically assemble sub-loop system instructions matching enabled locate methods."""
    steps: list[str] = [
        "Inspect the provided camera views. When the target is small, distant, or ambiguous, "
        "call crop_zoom(camera=..., box_xyxy=[x_min,y_min,x_max,y_max], draw_grid=true) to read exact [x, y] pixels."
    ]
    if has_calibration and "epipolar" in allowed_methods:
        tri_clause = (
            " Follow with locate(method='triangulate', ...) only when sub-tick precision is needed."
            if "triangulate" in allowed_methods
            else ""
        )
        steps.append(
            "Call locate(method='epipolar', snapshot_id=..., camera=..., point=[x,y], target_camera=...) "
            "from your clearest anchor view into another calibrated view. Inspect the numbered cyan ticks along "
            "the epipolar line (valid samples already provide calibrated point_xyz)." + tri_clause
        )
    elif has_calibration and "triangulate" in allowed_methods:
        steps.append(
            "Call locate(method='triangulate', snapshot_id=..., observations=[{camera, pixel:[x,y]}, ...]) "
            "using 2-3 corresponding observations of the exact same physical landmark across distinct calibrated views."
        )
    elif has_depth and has_calibration and "pixels" in allowed_methods:
        steps.append(
            "Call locate(method='pixels', snapshot_id=..., camera=..., points=[[x,y], ...]) "
            "on clear interior surface pixels to read depth-projected 3D coordinates."
        )

    if has_calibration and "project" in allowed_methods:
        steps.append(
            "Call locate(method='project', snapshot_id=..., points_xyz=[[x,y,z]]) to confirm crosshair #1 lands squarely "
            "on the exact requested target surface (not the table, background, or a neighboring object)."
        )

    steps.append(
        "Once verified (or if the target is genuinely not visible in this snapshot), STOP calling tools and reply with "
        f"ONLY a raw JSON object matching:\n{_OUTPUT_JSON_CONTRACT}"
    )

    numbered = "\n".join(f"{idx}. {step}" for idx, step in enumerate(steps, start=1))
    return (
        "You are an isolated 3D visual grounding specialist operating on a frozen robot scene snapshot. "
        "Your ONLY task is to find the accurate world-frame 3D [x, y, z] coordinate of the requested target "
        "surface or landmark using the read-only crop_zoom and locate tools, then verify it visually.\n"
        f"Strict workflow (be concise, typically 2-4 turns):\n{numbered}"
    )


class GroundTargetToolConfig(BaseModel):
    """Declarative Harness v2 configuration for the opt-in `ground_target` tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    model: str | None = Field(default=None, min_length=1)
    reasoning_effort: Literal["low", "medium", "high"] | None = None
    max_turns: Annotated[int, Field(ge=1, le=12), BeforeValidator(reject_bool_as_int)] = (
        _DEFAULT_MAX_TURNS
    )
    max_output_tokens: Annotated[
        int, Field(ge=256, le=65536), BeforeValidator(reject_bool_as_int)
    ] = _DEFAULT_MAX_OUTPUT_TOKENS
    return_project_views: Annotated[int, Field(ge=0, le=3), BeforeValidator(reject_bool_as_int)] = (
        _DEFAULT_RETURN_PROJECT_VIEWS
    )

    @model_serializer(mode="plain")
    def _serialize(self) -> bool | dict[str, Any]:
        if (
            self.model is None
            and self.reasoning_effort is None
            and self.max_turns == _DEFAULT_MAX_TURNS
            and self.max_output_tokens == _DEFAULT_MAX_OUTPUT_TOKENS
            and self.return_project_views == _DEFAULT_RETURN_PROJECT_VIEWS
        ):
            return bool(self.enabled)
        return {
            "enabled": bool(self.enabled),
            **({"model": self.model} if self.model is not None else {}),
            **(
                {"reasoning_effort": self.reasoning_effort}
                if self.reasoning_effort is not None
                else {}
            ),
            **({"max_turns": self.max_turns} if self.max_turns != _DEFAULT_MAX_TURNS else {}),
            **(
                {"max_output_tokens": self.max_output_tokens}
                if self.max_output_tokens != _DEFAULT_MAX_OUTPUT_TOKENS
                else {}
            ),
            **(
                {"return_project_views": self.return_project_views}
                if self.return_project_views != _DEFAULT_RETURN_PROJECT_VIEWS
                else {}
            ),
        }


@dataclass(frozen=True)
class GroundingRuntimeConfig:
    """Runtime transport/model wiring supplied to `SceneTools` for `ground_target`."""

    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    adapter_profile: str = "passthrough.responses"
    reasoning_effort: str | None = None
    image_format: str | None = None
    request_timeout_s: float = 300.0
    max_retries: int = 2
    retry_backoff_initial_s: float = 2.0
    session_dir: Path | None = None
    tracer: Any = None
    client_factory: Callable[..., Any] | None = None

    def __repr__(self) -> str:
        return (
            f"GroundingRuntimeConfig(model={self.model!r}, base_url={self.base_url!r}, "
            f"adapter_profile={self.adapter_profile!r}, reasoning_effort={self.reasoning_effort!r})"
        )


def _png_data_url(image: ImageAttachment) -> str:
    mime = image.mime_type or "image/png"
    b64 = base64.b64encode(image.data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _finite_point3(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    out: list[float] = []
    for coord in value:
        if isinstance(coord, bool) or not isinstance(coord, (int, float)):
            return None
        f = float(coord)
        if not math.isfinite(f):
            return None
        out.append(f)
    return out


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def extract_reprojection_error_px(geom: Mapping[str, Any]) -> float | None:
    """Extract the worst finite reprojection error from triangulation geometry diagnostics."""
    raw_errors = geom.get("reprojection_errors_px")
    if isinstance(raw_errors, (list, tuple)):
        finite = [val for err in raw_errors if (val := _finite_number(err)) is not None]
        if finite:
            return max(finite)
    for key in ("max_reprojection_error_px", "reprojection_error_px"):
        val = _finite_number(geom.get(key))
        if val is not None:
            return val
    return None


def _points_close(a: Sequence[float] | None, b: Sequence[float] | None, tol: float = 1e-4) -> bool:
    if a is None or b is None or len(a) != 3 or len(b) != 3:
        return False
    return all(abs(float(x) - float(y)) <= tol for x, y in zip(a, b, strict=True))


def _parse_json_object(text: str) -> dict[str, Any] | None:
    stripped = (text or "").strip()
    if not stripped:
        return None
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.IGNORECASE | re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    start = stripped.find("{")
    end = stripped.rfind("}")
    if 0 <= start < end:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return None


def _resolve_subloop_methods(
    allowed_locate_methods: Sequence[str] | None,
    calibrated_cameras: Sequence[str],
) -> tuple[str, ...]:
    """Intersect caller-allowed methods with sub-loop methods and snapshot capabilities."""
    candidates = tuple(
        m
        for m in _ALLOWED_SUBLOOP_LOCATE_METHODS
        if allowed_locate_methods is None or m in allowed_locate_methods
    )
    if not candidates:
        raise RequestRejected("No compatible locate methods enabled for current scene snapshot")
    enabled = tuple(
        resolve_enabled_locate_methods(
            segmentation_enabled=False,
            depth_cameras=[],
            calibrated_cameras=calibrated_cameras,
            scene_geometry=False,
            allowed_locate_methods=candidates,
        )
    )
    if not enabled:
        raise RequestRejected("No compatible locate methods enabled for current scene snapshot")
    return enabled


def _build_subloop_tool_declarations(
    *,
    cameras: list[str],
    calibrated_cameras: list[str],
    sub_methods: Sequence[str],
    camera_image_sizes_hw: Mapping[str, tuple[int, int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly read-only Responses API function schemas and specs for the child sub-loop."""
    from pi_rua.embodied.perception.provider import tool_specs

    if not sub_methods:
        raise RequestRejected("No compatible locate methods enabled for current scene snapshot")
    specs = tool_specs(
        cameras,
        segmentation_enabled=False,
        depth_cameras=[],
        calibrated_cameras=calibrated_cameras,
        scene_geometry=False,
        device_episode=False,
        crop_zoom_enabled=True,
        allowed_locate_methods=tuple(sub_methods),
        ground_target_enabled=False,
        camera_image_sizes_hw=camera_image_sizes_hw,
    )
    decls: list[dict[str, Any]] = []
    specs_by_name: dict[str, Any] = {}
    for spec in specs:
        if spec.name not in _ALLOWED_SUBLOOP_TOOLS:
            continue
        specs_by_name[spec.name] = spec
        decls.append(
            {
                "type": "function",
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.input_schema,
            }
        )
    return decls, specs_by_name


def _encode_tool_output_parts(
    payload: dict[str, Any], images: Sequence[ImageAttachment]
) -> list[dict[str, Any]]:
    out_payload = dict(payload)
    resolved_names = inject_image_sizes_wh(out_payload, images)
    parts: list[dict[str, Any]] = [
        {"type": "input_text", "text": json.dumps(out_payload, ensure_ascii=False)}
    ]
    for idx, img in enumerate(images):
        label = resolved_names[idx] if idx < len(resolved_names) else img.name
        dims = img.dimensions()
        size_suffix = f" (image_size_wh: {dims[0]}x{dims[1]} px)" if dims is not None else ""
        parts.append({"type": "input_text", "text": f"[Image: {label}{size_suffix}]"})
        parts.append({"type": "input_image", "image_url": _png_data_url(img)})
    return parts


def _persist_subagent_record(session_dir: Path | None, call_id: str, record: dict[str, Any]) -> None:
    if session_dir is None:
        return
    try:
        sub_dir = Path(session_dir) / "artifacts" / "subagents"
        sub_dir.mkdir(parents=True, exist_ok=True)
        target = sub_dir / f"ground_target_{call_id}.json"
        tmp = sub_dir / f".ground_target_{call_id}.json.tmp"
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
    except Exception as exc:  # noqa: BLE001 - audit failure must not crash the episode
        logger.warning("Failed to persist ground_target audit record %s: %s", call_id, exc)


def _any_projection_in_bounds(projections: Any) -> bool:
    if not isinstance(projections, dict):
        return False
    for entries in projections.values():
        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
            if bool(entries[0].get("in_front")) and bool(entries[0].get("in_bounds")):
                return True
    return False


def _select_project_views(
    projections: dict[str, list[dict[str, Any]]],
    images: Sequence[ImageAttachment],
    *,
    max_views: int,
) -> tuple[dict[str, list[int]], list[ImageAttachment], bool]:
    """Extract projected [x, y] per camera and select up to `max_views` verification overlays."""
    camera_pixels: dict[str, list[int]] = {}
    in_bounds_cams: list[str] = []
    in_front_cams: list[str] = []

    for cam, entries in projections.items():
        if not isinstance(entries, list) or not entries:
            continue
        entry = entries[0]
        if not isinstance(entry, dict):
            continue
        in_front = bool(entry.get("in_front"))
        in_bounds = bool(entry.get("in_bounds"))
        px = entry.get("pixel_xy")
        if in_front and isinstance(px, (list, tuple)) and len(px) == 2:
            x, y = _finite_number(px[0]), _finite_number(px[1])
            if x is not None and y is not None:
                camera_pixels[cam] = round_compact([x, y], LOCATE_DECIMALS_PIXELS)
                in_front_cams.append(cam)
                if in_bounds:
                    in_bounds_cams.append(cam)

    any_in_bounds = bool(in_bounds_cams)
    if max_views <= 0:
        return camera_pixels, [], any_in_bounds

    ordered_cams: list[str] = list(in_bounds_cams)
    for cam in in_front_cams:
        if cam not in ordered_cams:
            ordered_cams.append(cam)
    image_by_cam: dict[str, ImageAttachment] = {}
    for img in images:
        cam_name = (img.name or "").removeprefix("project_")
        image_by_cam[cam_name] = img
        if cam_name not in ordered_cams:
            ordered_cams.append(cam_name)

    selected_images: list[ImageAttachment] = []
    for cam in ordered_cams[:max_views]:
        img = image_by_cam.get(cam)
        if img is not None:
            selected_images.append(
                ImageAttachment(img.data, mime_type=img.mime_type, name=f"ground_target_{cam}")
            )
    return camera_pixels, selected_images, any_in_bounds


def _resolve_target_snapshot(episode: Any, snapshot_id: str | None) -> tuple[str, dict[str, Any]]:
    if snapshot_id is not None:
        resolved_sid = resolve_snapshot_token(episode, snapshot_id)
        return resolved_sid, episode.env.snapshot(resolved_sid)
    latest = getattr(episode, "latest_snapshot", None)
    if isinstance(latest, dict) and isinstance(latest.get("snapshot_id"), str) and latest["snapshot_id"]:
        resolved_sid = latest["snapshot_id"]
        return resolved_sid, episode.env.snapshot(resolved_sid)
    manifest = episode.env.record(-1)
    return manifest["snapshot_id"], manifest


def _snapshot_has_calibration(manifest: Mapping[str, Any], calibrated_cameras: Sequence[str]) -> bool:
    snap_cams = manifest.get("cameras") or {}
    for cam in calibrated_cameras:
        entry = snap_cams.get(cam)
        if isinstance(entry, Mapping) and (
            entry.get("intrinsic_K") is not None and entry.get("T_world_from_optical") is not None
        ):
            return True
    return False


def _parse_raw_tool_args(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError as exc:
            return None, f"Invalid JSON arguments: {exc}"
    elif isinstance(raw_args, dict):
        parsed = dict(raw_args)
    else:
        return None, "Tool arguments must be a JSON object"
    if not isinstance(parsed, dict):
        return None, "Tool arguments must be a JSON object"
    return parsed, None


@dataclass(frozen=True, slots=True)
class ToolDispatchResult:
    """Normalized child tool execution outcome plus optional geometric measurements."""

    payload: dict[str, Any]
    images: list[ImageAttachment]
    measured_point: list[float] | None = None
    reprojection_error_px: float | None = None
    ray_angle_deg: float | None = None
    project_point: list[float] | None = None
    project_output: ToolOutput | None = None
    project_in_bounds: bool = False


class ToolDispatcher:
    """Single-path validation and execution boundary for read-only sub-loop child tools."""

    def __init__(
        self,
        *,
        episode: Any,
        resolved_sid: str,
        child_specs: Mapping[str, Any],
        allowed_methods: frozenset[str],
        epipolar_guidance: bool,
    ) -> None:
        self._episode = episode
        self._resolved_sid = resolved_sid
        self._child_specs = child_specs
        self._allowed_methods = allowed_methods
        self._epipolar_guidance = epipolar_guidance

    def _validate_and_normalize(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self._child_specs[name]
        if spec.args_model is not None:
            validated = spec.args_model.model_validate(args)
            dumped = validated.model_dump(exclude_none=True)
        else:
            dumped = dict(args)
        if name == "crop_zoom":
            return normalize_crop_zoom_arguments(dumped)
        return normalize_locate_arguments(dumped)

    def _extract_triangulate_measurement(
        self, payload: Mapping[str, Any]
    ) -> tuple[list[float] | None, float | None, float | None]:
        candidates: list[Mapping[str, Any]] = []
        if isinstance(payload.get("geometry"), Mapping):
            candidates.append(payload["geometry"])
        pts = payload.get("points")
        if isinstance(pts, list):
            for pt in pts:
                if isinstance(pt, Mapping) and isinstance(pt.get("geometry"), Mapping):
                    candidates.append(pt["geometry"])
        for geom in candidates:
            if geom.get("valid") is False:
                continue
            p3 = _finite_point3(geom.get("point_xyz") or geom.get("world_xyz"))
            if p3 is not None:
                return p3, extract_reprojection_error_px(geom), _finite_number(geom.get("ray_angle_deg"))
        return None, None, None

    def dispatch(self, name: str, raw_args: Any) -> ToolDispatchResult:
        if name not in _ALLOWED_SUBLOOP_TOOLS or name not in self._child_specs:
            return ToolDispatchResult(
                payload={"ok": False, "error": f"Tool {name!r} is not permitted in ground_target sub-loop"},
                images=[],
            )
        args, parse_err = _parse_raw_tool_args(raw_args)
        if parse_err is not None or args is None:
            return ToolDispatchResult(payload={"ok": False, "error": parse_err or "Invalid arguments"}, images=[])

        if not args.get("snapshot_id"):
            args["snapshot_id"] = self._resolved_sid

        try:
            clean_args = self._validate_and_normalize(name, args)
            out = self._invoke(name, clean_args)
        except Exception as exc:  # noqa: BLE001 - feed tool error back to subloop for self-correction
            return ToolDispatchResult(payload={"ok": False, "error": f"{type(exc).__name__}: {exc}"}, images=[])

        payload = dict(out.extra)
        payload.pop("camera_calibration", None)
        payload.pop("captured_at", None)
        if not out.success:
            payload["ok"] = False
            if out.error:
                payload["error"] = out.error
            return ToolDispatchResult(payload=payload, images=list(out.images))

        return self._build_success_result(name, clean_args, payload, out)

    def _invoke(self, name: str, clean_args: dict[str, Any]) -> ToolOutput:
        if name == "crop_zoom":
            return crop_zoom(self._episode, raw_outputs=False, **clean_args)
        method = clean_args.get("method")
        if method not in self._allowed_methods:
            raise RequestRejected(
                f"Locate method {method!r} is disabled in ground_target (allowed: {sorted(self._allowed_methods)})"
            )
        return locate(
            self._episode,
            perception=None,
            raw_outputs=False,
            epipolar_guidance=self._epipolar_guidance,
            **clean_args,
        )

    def _build_success_result(
        self,
        name: str,
        clean_args: Mapping[str, Any],
        payload: dict[str, Any],
        out: ToolOutput,
    ) -> ToolDispatchResult:
        if name != "locate":
            return ToolDispatchResult(payload=payload, images=list(out.images))
        method = clean_args.get("method")
        if method == "triangulate":
            p3, reproj_err, ray_angle = self._extract_triangulate_measurement(payload)
            return ToolDispatchResult(
                payload=payload,
                images=list(out.images),
                measured_point=p3,
                reprojection_error_px=reproj_err,
                ray_angle_deg=ray_angle,
            )
        if method == "project":
            p_list = clean_args.get("points_xyz")
            p3 = _finite_point3(p_list[0]) if isinstance(p_list, list) and len(p_list) == 1 else None
            same_snap = payload.get("snapshot_id") == self._resolved_sid
            return ToolDispatchResult(
                payload=payload,
                images=list(out.images),
                project_point=p3 if same_snap else None,
                project_output=out if (same_snap and p3 is not None) else None,
                project_in_bounds=bool(p3 is not None and _any_projection_in_bounds(payload.get("projections"))),
            )
        return ToolDispatchResult(payload=payload, images=list(out.images))


@dataclass
class _GroundingSession:
    """Explicit state holder for a single bounded grounding sub-loop execution."""

    episode: Any
    target_snapshot: dict[str, Any]
    resolved_sid: str
    calibrated_cameras: list[str]
    allowed_methods: frozenset[str]
    dispatcher: ToolDispatcher
    client: SubloopModelClient
    max_turns: int
    max_output_tokens: int
    return_project_views: int
    instructions: str
    tool_declarations: list[dict[str, Any]]
    audit_record: dict[str, Any]
    usage_totals: dict[str, int]
    tool_trace: list[dict[str, Any]]
    tool_calls_executed: int = 0
    candidate_points: list[dict[str, Any]] = field(default_factory=list)
    last_measured_point: list[float] | None = None
    last_reprojection_error_px: float | None = None
    last_ray_angle_deg: float | None = None
    cached_project_point: list[float] | None = None
    cached_project_output: ToolOutput | None = None
    overlays: dict[str, dict[str, Any]] = field(default_factory=dict)
    transcript_items: list[dict[str, Any]] = field(default_factory=list)

    @property
    def _max_tool_turns(self) -> int:
        # max_turns == 1 still allows 1 tool-calling turn plus an optional synthesis turn;
        # max_turns >= 2 reserves the final turn for tool_choice="none" synthesis.
        return max(1, self.max_turns - 1)

    def _should_allow_tools(self, turn_index: int) -> bool:
        return turn_index <= self._max_tool_turns

    def _merge_usage(self, turn_usage: Mapping[str, int]) -> None:
        for key in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens", "exchanges"):
            self.usage_totals[key] += int(turn_usage.get(key) or 0)

    def _record_dispatch(self, turn_idx: int, tool_name: str, result: ToolDispatchResult) -> None:
        self.tool_calls_executed += 1
        self.tool_trace.append(
            {
                "turn": turn_idx,
                "tool": tool_name,
                "ok": result.payload.get("ok", True),
                "images_returned": len(result.images),
            }
        )
        if result.measured_point is not None:
            self.last_measured_point = result.measured_point
            self.last_reprojection_error_px = result.reprojection_error_px
            self.last_ray_angle_deg = result.ray_angle_deg
            self.candidate_points.append({"point_3d": list(result.measured_point), "turn": turn_idx})
        if result.project_output is not None and result.project_point is not None:
            self.cached_project_point = result.project_point
            self.cached_project_output = result.project_output
            if self.last_measured_point is None and result.project_in_bounds:
                self.last_measured_point = result.project_point
        raw_overlays = result.payload.get("overlays")
        if isinstance(raw_overlays, dict):
            self.overlays.update(raw_overlays)

    def _execute_turn_calls(self, turn_idx: int, response: SubloopTurnResponse) -> None:
        self.transcript_items.extend(response.output_items)
        for call in response.tool_calls:
            call_id = call.call_id or f"sub_{turn_idx}_{len(self.tool_trace)}"
            result = self.dispatcher.dispatch(call.name, call.arguments_json)
            self._record_dispatch(turn_idx, call.name, result)
            self.transcript_items.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _encode_tool_output_parts(result.payload, result.images),
                }
            )
        if turn_idx == self._max_tool_turns:
            self.transcript_items.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Final turn next: do not call more tools. "
                                "Return ONLY the final JSON summary using your best verified measurements."
                            ),
                        }
                    ],
                }
            )

    def run(self, user_content: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str]:
        self.transcript_items = [{"role": "user", "content": user_content}]
        total_turn_limit = self._max_tool_turns + 1
        for turn_idx in range(1, total_turn_limit + 1):
            self.audit_record["turns"] = turn_idx
            allow_tools = self._should_allow_tools(turn_idx)
            req = SubloopTurnRequest(
                instructions=self.instructions,
                input_items=self.transcript_items,
                tools=self.tool_declarations,
                tool_choice="auto" if allow_tools else "none",
                max_output_tokens=self.max_output_tokens,
            )
            try:
                response = self.client.complete_turn(req)
            except SubloopTurnError as exc:
                self._merge_usage(exc.usage)
                if exc.incomplete_details is not None:
                    self.audit_record["incomplete_details"] = exc.incomplete_details
                raise
            self._merge_usage(response.usage)
            if response.tool_calls and allow_tools:
                self._execute_turn_calls(turn_idx, response)
                continue
            return _parse_json_object(response.assistant_text), response.assistant_text
        return None, ""

    def _maybe_run_auto_project(self, final_xyz: list[float]) -> ToolOutput | None:
        if "project" not in self.allowed_methods:
            return None
        if not self.calibrated_cameras or not _snapshot_has_calibration(
            self.target_snapshot, self.calibrated_cameras
        ):
            return None
        cached_cams = (
            set((self.cached_project_output.extra.get("projections") or {}).keys())
            if self.cached_project_output is not None
            else set()
        )
        if (
            self.cached_project_output is not None
            and _points_close(self.cached_project_point, final_xyz)
            and cached_cams >= set(self.calibrated_cameras)
        ):
            return self.cached_project_output
        try:
            return locate(
                self.episode,
                perception=None,
                method="project",
                snapshot_id=self.resolved_sid,
                points_xyz=[final_xyz],
                cameras=self.calibrated_cameras,
                raw_outputs=False,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("ground_target auto-project failed: %s", exc)
            return None

    def _resolve_parsed_outcome(
        self,
        parsed_final: dict[str, Any] | None,
        final_raw_text: str,
    ) -> tuple[str, list[float] | None, str, float | None, float | None, str]:
        status = "ambiguous"
        point_3d: list[float] | None = None
        confidence = "low"
        reproj_err = self.last_reprojection_error_px
        ray_angle = self.last_ray_angle_deg
        notes = ""

        if isinstance(parsed_final, dict):
            if parsed_final.get("status") in _VALID_STATUSES:
                status = str(parsed_final["status"])
            point_3d = _finite_point3(parsed_final.get("point_3d"))
            if parsed_final.get("confidence") in _VALID_CONFIDENCES:
                confidence = str(parsed_final["confidence"])
            if (parsed_err := _finite_number(parsed_final.get("reprojection_error_px"))) is not None:
                reproj_err = parsed_err
            if (parsed_angle := _finite_number(parsed_final.get("ray_angle_deg"))) is not None:
                ray_angle = parsed_angle
            if isinstance(parsed_final.get("notes"), str):
                notes = parsed_final["notes"].strip()[:240]

        if point_3d is None and status != "not_visible" and self.last_measured_point is not None:
            point_3d = list(self.last_measured_point)
            status = "ok"
            confidence = "medium"
            suffix = "Recovered from last verified locate measurement."
            notes = f"{notes} {suffix}".strip()[:240] if notes else suffix
        elif point_3d is None and status == "ok":
            status = "ambiguous"
            confidence = "low"
            if not notes:
                notes = final_raw_text[:200] if final_raw_text else "Sub-loop did not yield a finite 3D point."

        return status, point_3d, confidence, reproj_err, ray_angle, notes

    def assemble_output(
        self,
        *,
        desc: str,
        parsed_final: dict[str, Any] | None,
        final_raw_text: str,
        started_at: float,
        session_dir: Path | None,
        call_id: str,
    ) -> ToolOutput:
        status, point_3d, confidence, reproj_err, ray_angle, notes = self._resolve_parsed_outcome(
            parsed_final, final_raw_text
        )

        camera_pixels: dict[str, list[int]] = {}
        return_images: list[ImageAttachment] = []
        verified_by_project = False
        if point_3d is not None:
            proj_output = self._maybe_run_auto_project(point_3d)
            if proj_output is not None and proj_output.success:
                projections = proj_output.extra.get("projections") or {}
                camera_pixels, return_images, any_in_bounds = _select_project_views(
                    projections,
                    proj_output.images,
                    max_views=self.return_project_views,
                )
                verified_by_project = bool(any_in_bounds)
                if not any_in_bounds:
                    confidence = "low"
                    warn = "Warning: projected 3D point falls outside all camera views; verify before moving."
                    notes = f"{notes} {warn}".strip()[:240] if notes else warn

        result_payload: dict[str, Any] = {
            "status": status,
            "snapshot_id": self.resolved_sid,
            "image_state_version": self.target_snapshot.get("state_version"),
            "target_description": desc,
            "point_3d": round_compact(point_3d, LOCATE_DECIMALS_METERS) if point_3d is not None else None,
            "camera_pixels": camera_pixels,
            "confidence": confidence,
            "verified_by_project": verified_by_project,
            "subloop_turns": self.audit_record["turns"],
        }
        if reproj_err is not None:
            result_payload["reprojection_error_px"] = round_compact(reproj_err, LOCATE_DECIMALS_ANGLE_ERROR)
        if ray_angle is not None:
            result_payload["ray_angle_deg"] = round_compact(ray_angle, LOCATE_DECIMALS_ANGLE_ERROR)
        if notes:
            result_payload["notes"] = notes
        if return_images:
            result_payload["image_cameras"] = [img.name for img in return_images]

        self.audit_record["elapsed_s"] = round(time.monotonic() - started_at, 3)
        self.audit_record["result"] = result_payload
        _persist_subagent_record(session_dir, call_id, self.audit_record)
        return ToolOutput(extra=result_payload, images=return_images)


def _build_initial_user_content(
    *,
    desc: str,
    resolved_sid: str,
    manifest: Mapping[str, Any],
    calibrated_cameras: Sequence[str],
    init_images: Sequence[ImageAttachment],
    anchor_hint: str | None,
    effective_max_turns: int,
) -> list[dict[str, Any]]:
    snap_cam_map = manifest.get("cameras") or {}
    cam_size_lines: list[str] = []
    cam_sizes_wh: dict[str, tuple[int, int]] = {}
    for cam in calibrated_cameras:
        cam_entry = snap_cam_map.get(cam)
        if isinstance(cam_entry, Mapping):
            try:
                w, h = manifest_camera_size_wh(cam_entry)
            except ValueError:
                cam_size_lines.append(f"- {cam}")
            else:
                cam_sizes_wh[cam] = (w, h)
                cam_size_lines.append(
                    f"- {cam}: {w}x{h} px (x in 0..{w - 1}, y in 0..{h - 1})"
                )
        else:
            cam_size_lines.append(f"- {cam}")

    header_lines = [
        f"Target to localize in 3D world coordinates: {desc}",
        f"Frozen snapshot_id: {resolved_sid} (state_version={manifest.get('state_version')})",
        "Available calibrated cameras:",
        *cam_size_lines,
    ]
    if anchor_hint and anchor_hint.strip():
        header_lines.append(f"Caller hint: {anchor_hint.strip()}")
    header_lines.append(
        f"Turn budget: up to {effective_max_turns} turns. Return the final JSON as soon as verified."
    )

    content: list[dict[str, Any]] = [{"type": "input_text", "text": "\n".join(header_lines)}]
    for img in init_images:
        dims = cam_sizes_wh.get(img.name or "") or img.dimensions()
        size_suffix = f" (image_size_wh: {dims[0]}x{dims[1]} px)" if dims is not None else ""
        content.append({"type": "input_text", "text": f"[Snapshot camera: {img.name}{size_suffix}]"})
        content.append({"type": "input_image", "image_url": _png_data_url(img)})
    return content


def _factory_creates_ephemeral_client(factory: Callable[..., Any]) -> bool:
    """Return True when ``factory`` directly constructs an unowned client per call."""
    target: Any = factory
    while isinstance(target, functools.partial):
        target = target.func
    return target is create_runtime_subloop_client


def _invoke_client_factory(
    factory: Callable[..., Any],
    *,
    runtime: GroundingRuntimeConfig,
    model_name: str,
    reasoning_effort: str | None,
) -> Any:
    sig = inspect.signature(factory)
    if not sig.parameters:
        return factory()
    candidate_kwargs: dict[str, Any] = {
        "provider": runtime.adapter_profile,
        "model": model_name,
        "base_url": runtime.base_url,
        "api_key": runtime.api_key,
        "api_key_env": None,
        "timeout_s": runtime.request_timeout_s,
        "reasoning_effort": reasoning_effort,
        "image_format": runtime.image_format,
        "max_retries": runtime.max_retries,
        "retry_backoff_initial_s": runtime.retry_backoff_initial_s,
        "tracer": runtime.tracer,
    }
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()):
        return factory(**candidate_kwargs)
    accepted = {
        name
        for name, param in sig.parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return factory(**{key: value for key, value in candidate_kwargs.items() if key in accepted})


def _acquire_subloop_client(
    *,
    client: SubloopModelClient | None,
    runtime: GroundingRuntimeConfig,
    model_name: str,
    reasoning_effort: str | None,
) -> tuple[SubloopModelClient, bool]:
    """Acquire a ``SubloopModelClient`` and whether this sub-loop owns its lifecycle.

    Ownership rules:
    - Direct ``client`` injection: caller-owned (``owns_client=False``).
    - ``runtime.client_factory``:
      - Direct ``create_runtime_subloop_client`` (or ``partial`` wrapping it) allocates an
        unowned HTTP client per call, so this sub-loop owns and closes it (``owns_client=True``).
      - Other factories (such as ``gripper.py``'s session-cached factory or 0-arg test mock
        factories) retain lifecycle ownership (``owns_client=False``) so shared/cached clients
        are reused across calls without premature closure.
    - Default (no ``client`` or ``client_factory``): allocated here and closed in ``finally``.
    """
    if client is not None:
        return client, False
    if runtime.client_factory is not None:
        produced = _invoke_client_factory(
            runtime.client_factory,
            runtime=runtime,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
        )
        owns_produced = _factory_creates_ephemeral_client(runtime.client_factory)
        if isinstance(produced, SubloopModelClient):
            return produced, owns_produced
        wrapped = create_runtime_subloop_client(
            model=model_name,
            api_key=runtime.api_key,
            reasoning_effort=reasoning_effort,
            client=produced,
        )
        return wrapped, False
    created = create_runtime_subloop_client(
        provider=runtime.adapter_profile,
        model=model_name,
        base_url=runtime.base_url,
        api_key=runtime.api_key,
        timeout_s=runtime.request_timeout_s,
        reasoning_effort=reasoning_effort,
        image_format=runtime.image_format,
        max_retries=runtime.max_retries,
        retry_backoff_initial_s=runtime.retry_backoff_initial_s,
        tracer=runtime.tracer,
    )
    return created, True


def _validate_subloop_inputs(
    *,
    target_description: str,
    config: GroundTargetToolConfig,
    runtime: GroundingRuntimeConfig | None,
    client: SubloopModelClient | None,
    max_turns: int | None,
) -> tuple[str, str, int, GroundingRuntimeConfig]:
    desc = (target_description or "").strip()
    if not desc:
        raise RequestRejected("target_description must be a non-empty string")
    if runtime is None:
        raise RequestRejected("ground_target requires an active model runtime configuration")
    model_name = config.model or runtime.model
    if not model_name:
        raise RequestRejected("ground_target requires a configured model name")
    if client is None and runtime.client_factory is None and not runtime.base_url:
        raise RequestRejected("ground_target requires a provider base_url or client_factory")
    effective_max_turns = config.max_turns
    if max_turns is not None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1:
            raise RequestRejected("max_turns must be a positive integer")
        effective_max_turns = min(max_turns, config.max_turns)
    return desc, model_name, effective_max_turns, runtime


def _build_failure_output(
    *,
    exc: Exception,
    runtime: GroundingRuntimeConfig,
    call_id: str,
    resolved_sid: str,
    manifest: Mapping[str, Any],
    desc: str,
    started_at: float,
    audit_record: dict[str, Any],
) -> ToolOutput:
    audit_record["elapsed_s"] = round(time.monotonic() - started_at, 3)
    err_msg = str(exc)
    if runtime.api_key:
        err_msg = err_msg.replace(runtime.api_key, "[REDACTED]")
    audit_record["error"] = f"{type(exc).__name__}: {err_msg}"
    _persist_subagent_record(runtime.session_dir, call_id, audit_record)
    logger.warning("ground_target sub-loop failed (%s): %s", call_id, audit_record["error"])
    return ToolOutput(
        success=False,
        error=f"ground_target sub-loop failed: {audit_record['error']}",
        extra={
            "status": "error",
            "snapshot_id": resolved_sid,
            "image_state_version": manifest.get("state_version"),
            "target_description": desc,
            "no_execution": True,
            "fallback_hint": "Fall back to direct locate(method='epipolar') / crop_zoom.",
        },
    )


def run_grounding_subloop(
    episode: Any,
    *,
    target_description: str,
    config: GroundTargetToolConfig,
    runtime: GroundingRuntimeConfig | None,
    snapshot_id: str | None = None,
    anchor_hint: str | None = None,
    max_turns: int | None = None,
    allowed_locate_methods: Sequence[str] | None = None,
    epipolar_guidance: bool = True,
    client: SubloopModelClient | None = None,
) -> ToolOutput:
    """Execute a bounded read-only visual grounding sub-loop and persist merged cost accounting."""
    desc, model_name, effective_max_turns, active_runtime = _validate_subloop_inputs(
        target_description=target_description,
        config=config,
        runtime=runtime,
        client=client,
        max_turns=max_turns,
    )
    resolved_sid, manifest = _resolve_target_snapshot(episode, snapshot_id)
    env_cameras = list(episode.description.environment.cameras)
    snap_cam_map = manifest.get("cameras") or {}
    available_cameras = [cam.name for cam in env_cameras if cam.name in snap_cam_map]
    calibrated_cameras = [
        cam.name for cam in env_cameras if cam.has_calibration and cam.name in snap_cam_map
    ]
    if not calibrated_cameras:
        raise RequestRejected("ground_target requires at least one calibrated camera in the snapshot")

    sub_locate_methods = _resolve_subloop_methods(allowed_locate_methods, calibrated_cameras)
    allowed_method_set = frozenset(sub_locate_methods)
    snap_sizes_hw: dict[str, tuple[int, int]] = {}
    for cam in available_cameras:
        cam_entry = snap_cam_map.get(cam)
        if isinstance(cam_entry, Mapping):
            try:
                snap_sizes_hw[cam] = manifest_camera_size_hw(cam_entry)
            except ValueError:
                pass
    child_tools, child_specs = _build_subloop_tool_declarations(
        cameras=available_cameras,
        calibrated_cameras=calibrated_cameras,
        sub_methods=sub_locate_methods,
        camera_image_sizes_hw=snap_sizes_hw or None,
    )
    has_depth = any(bool(getattr(cam, "has_depth", False)) for cam in env_cameras if cam.name in snap_cam_map)
    instructions = build_subloop_instructions(
        allowed_method_set,
        has_depth=has_depth,
        has_calibration=bool(calibrated_cameras),
    )

    init_images = snapshot_images(
        episode.env, manifest, calibrated_cameras, mirror=episode.artifact_mirror
    )
    user_content = _build_initial_user_content(
        desc=desc,
        resolved_sid=resolved_sid,
        manifest=manifest,
        calibrated_cameras=calibrated_cameras,
        init_images=init_images,
        anchor_hint=anchor_hint,
        effective_max_turns=effective_max_turns,
    )

    reasoning_effort = config.reasoning_effort or active_runtime.reasoning_effort
    call_id = uuid4().hex[:12]
    started_at = time.monotonic()
    usage_totals = {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "exchanges": 0,
    }
    tool_trace: list[dict[str, Any]] = []
    audit_record: dict[str, Any] = {
        "tool": "ground_target",
        "call_id": call_id,
        "snapshot_id": resolved_sid,
        "image_state_version": manifest.get("state_version"),
        "target_description": desc,
        "anchor_hint": anchor_hint,
        "model": model_name,
        "reasoning_effort": reasoning_effort,
        "max_turns": effective_max_turns,
        "usage_summary": usage_totals,
        "tool_trace": tool_trace,
        "turns": 0,
        "elapsed_s": 0.0,
        "result": None,
        "error": None,
    }

    dispatcher = ToolDispatcher(
        episode=episode,
        resolved_sid=resolved_sid,
        child_specs=child_specs,
        allowed_methods=allowed_method_set,
        epipolar_guidance=epipolar_guidance,
    )
    subloop_client: SubloopModelClient | None = None
    owns_client = False
    try:
        subloop_client, owns_client = _acquire_subloop_client(
            client=client,
            runtime=active_runtime,
            model_name=model_name,
            reasoning_effort=reasoning_effort,
        )
        session = _GroundingSession(
            episode=episode,
            target_snapshot=manifest,
            resolved_sid=resolved_sid,
            calibrated_cameras=calibrated_cameras,
            allowed_methods=allowed_method_set,
            dispatcher=dispatcher,
            client=subloop_client,
            max_turns=effective_max_turns,
            max_output_tokens=config.max_output_tokens,
            return_project_views=config.return_project_views,
            instructions=instructions,
            tool_declarations=child_tools,
            audit_record=audit_record,
            usage_totals=usage_totals,
            tool_trace=tool_trace,
        )
        parsed_final, final_raw_text = session.run(user_content)
    except Exception as exc:  # noqa: BLE001 - degrade gracefully so main episode can fall back
        return _build_failure_output(
            exc=exc,
            runtime=active_runtime,
            call_id=call_id,
            resolved_sid=resolved_sid,
            manifest=manifest,
            desc=desc,
            started_at=started_at,
            audit_record=audit_record,
        )
    finally:
        if owns_client and subloop_client is not None:
            try:
                subloop_client.close()
            except Exception:  # noqa: BLE001
                logger.debug("Failed to close grounding sub-loop client", exc_info=True)

    return session.assemble_output(
        desc=desc,
        parsed_final=parsed_final,
        final_raw_text=final_raw_text,
        started_at=started_at,
        session_dir=active_runtime.session_dir,
        call_id=call_id,
    )


__all__ = [
    "GroundTargetToolConfig",
    "GroundingRuntimeConfig",
    "SubloopModelClient",
    "SubloopModelClientFactory",
    "SubloopToolCall",
    "SubloopTurnError",
    "SubloopTurnRequest",
    "SubloopTurnResponse",
    "ToolDispatchResult",
    "ToolDispatcher",
    "build_subloop_instructions",
    "extract_reprojection_error_px",
    "run_grounding_subloop",
]
