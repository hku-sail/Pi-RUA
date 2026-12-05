"""RUA perception-only episode: fresh measured captures, SceneTools and evidence submission.

No motor driver or manipulation provider is available. Capture is supplied by
the operator-owned runner, never as model-generated code or a shell command.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, ValidationError

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.tool_contracts import TOOL_TAG_COMPLETION, TOOL_TAG_MAIN_AGENT_ONLY, ToolOutput, ToolProvider, tool
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.envs.adapters.i2rt.replay import RecordedScene
from pi_rua.runtime.artifacts.mirror import RemoteArtifactMirror
from pi_rua.runtime.tools.toolkit import Toolkit

CAMERAS = ("head", "left_wrist", "right_wrist")
ALLOWED_TOOLS = frozenset({"capture_scene", "view_env_state", "crop_zoom", "locate", "finish"})


def _plain(value) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class PerceptionEpisode:
    def __init__(self, output, artifacts, capture, *, max_captures=3, max_tool_calls=60, image_size=(480, 640)):
        self.output = Path(output)
        self.artifacts = artifacts
        self.artifact_mirror = RemoteArtifactMirror(self, artifacts)
        self.env = self
        self.state = SimpleNamespace(state_version=0)
        self.description = SimpleNamespace(
            protocol_version="4",
            environment=SimpleNamespace(
                cameras=[SimpleNamespace(name=n, has_calibration=True, has_depth=False) for n in CAMERAS], metadata={}
            ),
        )
        self._capture = capture
        if tuple(image_size) not in ((480, 640), (480, 848)):
            raise ValueError("Unsupported perception image size")
        self.image_size = tuple(image_size)
        self.max_captures, self.max_tool_calls = max_captures, max_tool_calls
        self.scenes, self.records = {}, {}
        self.finished, self.submission = False, None
        self.calls = 0
        self.capture_attempts = 0
        self.latest_snapshot = None

    def capture(self, request):
        if request.cameras and not set(request.cameras) <= set(CAMERAS):
            raise RequestRejected("Unknown camera")
        if self.capture_attempts >= self.max_captures:
            raise RequestRejected("Capture limit reached; use the existing snapshot")
        index = self.capture_attempts
        self.capture_attempts += 1
        scene = RecordedScene(Path(self._capture(index)))
        try:
            manifest = scene.manifest
            if set(manifest["cameras"]) != set(CAMERAS):
                raise ValueError("All three cameras are required")
            for frame in manifest["cameras"].values():
                if tuple(frame["image_size"]) != self.image_size or frame["T_world_from_optical"] is None:
                    raise ValueError(f"Expected calibrated snapshots with image_size={self.image_size}")
                candidate = frame.get("calibration", {}).get("perception_candidate") or {}
                if candidate.get("model") != "mounts_A_train" or type(candidate.get("motion_approved")) is not bool:
                    raise ValueError("Expected mounts_A_train calibration with explicit deployment status")
                if candidate["motion_approved"] and (
                    candidate.get("status") != "validated_for_manipulation"
                    or candidate.get("accuracy_validated") is not True
                ):
                    raise ValueError("Inconsistent deployment calibration status")
            sid = manifest["snapshot_id"]
            if sid in self.scenes:
                raise ValueError("Capture returned a previously used snapshot")
            self.scenes[sid] = scene
            self.latest_snapshot = manifest
            return manifest
        except BaseException:
            scene.close()
            raise

    @property
    def calibration_validated(self):
        cameras = (self.latest_snapshot or {}).get("cameras", {})
        return bool(cameras) and all(
            frame.get("calibration", {}).get("perception_candidate", {}).get("accuracy_validated") is True
            for frame in cameras.values()
        )

    def record(self, index=-1):
        if not self.scenes:
            self.capture(SimpleNamespace(cameras=None))
        scenes = list(self.scenes.values())
        if index < -1 or index >= len(scenes):
            raise RequestRejected("Unknown recorded capture")
        return dict(scenes[index].manifest, record_index=len(scenes) - 1 if index == -1 else index)

    def snapshot(self, snapshot_id):
        if snapshot_id not in self.scenes:
            raise RequestRejected("Snapshot was not acquired in this perception session")
        return self.scenes[snapshot_id].manifest

    def artifact_bytes(self, artifact_id):
        for scene in self.scenes.values():
            try:
                return scene.artifact_bytes(artifact_id)
            except KeyError:
                continue
        raise RequestRejected("Unknown captured artifact")

    def _check_pixels(self, args):
        if args.get("target_snapshot_id") not in (None, args["snapshot_id"]):
            raise RequestRejected("Use one capture for this stationary perception session")
        observations = list(args.get("observations") or [])
        for group in args.get("correspondences") or []:
            observations.extend(group)
        if args.get("point") is not None:
            observations.append(dict(camera=args["camera"], pixel=args["point"]))
        for obs in observations:
            sid = obs.get("snapshot_id") or args["snapshot_id"]
            if sid != args["snapshot_id"]:
                raise RequestRejected("Do not mix captures when matching object features")
            self.snapshot(sid)
            name, pixel = obs["camera"], obs["pixel"]
            if name not in CAMERAS:
                raise RequestRejected("Unknown camera")
            mask = np.asarray(Image.open(self.scenes[sid].run / f"{name}-valid.png"))
            if len(pixel) != 2 or any(type(v) is not int for v in pixel):
                raise RequestRejected("Pixels must be integer [row,col]")
            row, col = pixel
            if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1] and mask[row, col]):
                raise RequestRejected("Pixel outside the rectified valid region")

    def invoke(self, handler, *args, **kwargs):
        try:
            kwargs = _plain(kwargs)
            if self.finished:
                raise RequestRejected("Perception session already finished")
            self.calls += 1
            if self.calls > self.max_tool_calls:
                raise RequestRejected("Perception tool-call limit reached")
            if handler.__name__ == "locate":
                self._check_pixels(kwargs)
            result = handler(*args, **kwargs)
            record_id = f"p{self.calls}"
            result.extra["perception_record_id"] = record_id
            result.extra["motion_enabled"] = False
            result.extra["accuracy_validated"] = self.calibration_validated
            record = dict(tool=handler.__name__, arguments=kwargs, output=result.extra)
            self.records[record_id] = json.loads(json.dumps(record))
            with (self.output / "perception-calls.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(id=record_id, **record), allow_nan=False) + "\n")
            return result
        except (RequestRejected, ValueError, ValidationError) as error:
            return ToolOutput(success=False, error=str(error), extra={"no_execution": True, "motion_enabled": False})

    def close(self):
        for scene in self.scenes.values():
            scene.close()


class PerceptionCompletion(ToolProvider):
    provider_id = "i2rt_perception_result"

    def __init__(self, episode):
        self.episode = episode

    def _invoke_tool(self, handler, *args, **kwargs):
        return self.episode.invoke(handler, *args, **kwargs)

    @tool(readonly=True, tags=frozenset({TOOL_TAG_COMPLETION, TOOL_TAG_MAIN_AGENT_ONLY}))
    def finish(
        self,
        status: str,
        object_name: str,
        feature: str,
        limitations: str,
        locate_record_id: str = "",
        project_record_id: str = "",
    ):
        """Submit perception only. status is localized or inconclusive. For localized,
        cite a valid single-point triangulate record and its project record after
        visually checking the returned overlays. Coordinates are copied from tool
        evidence, never supplied by you. Describe object/feature and uncertainty.
        No robot action occurs and this does not certify absolute accuracy.
        """
        ep = self.episode
        if status not in {"localized", "inconclusive"} or not object_name.strip() or not limitations.strip():
            raise RequestRejected("Provide localized/inconclusive, object name and limitations")
        submission = dict(
            status=status,
            object_name=object_name,
            feature=feature,
            limitations=limitations,
            motion_enabled=False,
            accuracy_validated=ep.calibration_validated,
            semantic_verification="model_reported",
        )
        if status == "localized":
            if not feature.strip():
                raise RequestRejected("Describe the matched physical feature")
            tri = ep.records.get(locate_record_id, {}).get("output", {})
            project = ep.records.get(project_record_id, {}).get("output", {})
            if tri.get("method") != "triangulate" or not tri.get("geometry", {}).get("valid"):
                raise RequestRejected("Cite an existing valid single-point triangulation")
            if project.get("method") != "project" or project.get("snapshot_id") != tri.get("snapshot_id"):
                raise RequestRejected("Cite a projection from the same snapshot")
            point = tri["geometry"]["point_xyz"]
            if not any(np.allclose(point, p, atol=1e-6, rtol=0) for p in project.get("points_xyz", [])):
                raise RequestRejected("Projection must verify the selected triangulated point")
            if set(project.get("projections", {})) != set(CAMERAS):
                raise RequestRejected("Reproject into all three views before submission")
            submission.update(
                point_xyz=point,
                snapshot_id=tri["snapshot_id"],
                geometry=tri["geometry"],
                locate_record_id=locate_record_id,
                project_record_id=project_record_id,
                observations=ep.records[locate_record_id]["arguments"].get("observations"),
            )
        ep.submission, ep.finished = submission, True
        (ep.output / "localization.json").write_text(json.dumps(submission, indent=2, allow_nan=False) + "\n")
        return ToolOutput(extra=dict(submitted=True, **submission))


def build_toolkit(episode):
    scene = SceneTools(
        episode, allowed_locate_methods=("epipolar", "triangulate", "project"), crop_zoom_enabled=True, raw_outputs=True
    )
    completion = PerceptionCompletion(episode)
    toolkit = Toolkit()
    definitions = [*scene.get_tools(), *completion.get_tools()]
    if {d.name for d in definitions} != ALLOWED_TOOLS or not all(d.readonly for d in definitions):
        raise ValueError("Unexpected tool surface in perception-only session")
    toolkit.register_tools(definitions)
    toolkit.set_solved_fn(lambda: bool(episode.submission and episode.submission["status"] == "localized"))
    return toolkit
