"""Immutable snapshot alias resolution, memoized loading, and cross-snapshot validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from io import BytesIO
from itertools import combinations
from typing import Any

import numpy as np
from PIL import Image

from pi_rua.core.contracts import RequestRejected
from pi_rua.embodied.perception.frames import CameraFrame
from pi_rua.embodied.perception.triangulation import pinhole_calibration

MIN_CROSS_SNAPSHOT_BASELINE_M = 0.01
CROSS_SNAPSHOT_NOTE = (
    "Cross-snapshot stereo assumes the targeted feature did not move between snapshots."
)


@dataclass(frozen=True)
class ViewRequest:
    """Requested (snapshot_id, camera) view before alias resolution and loading."""

    snapshot_id: str
    camera: str


@dataclass(frozen=True)
class LoadedView:
    """Loaded immutable camera frame paired with canonical resolved snapshot metadata."""

    snapshot_id: str
    requested_snapshot_id: str
    camera: str
    frame: CameraFrame
    rgb_bytes: bytes
    state_version: int


def resolve_snapshot_token(episode: Any, snapshot_id: str) -> str:
    """Resolve short snapshot alias (e.g. 's1') to canonical full snapshot ID."""
    if not isinstance(snapshot_id, str) or not snapshot_id.strip():
        raise RequestRejected("snapshot_id must be a non-empty string")
    resolver = getattr(episode, "resolve_snapshot_id", None)
    if callable(resolver):
        return str(resolver(snapshot_id))
    return snapshot_id


def frame_and_image(
    manifest: dict[str, Any],
    camera: str,
    *,
    mirror: Any,
    load_depth: bool = True,
) -> tuple[CameraFrame, bytes]:
    """Load RGB, optional depth, and pinhole calibration for one camera from a snapshot manifest."""
    if camera not in manifest["cameras"]:
        raise RequestRejected(f"Camera {camera!r} is absent from the snapshot")
    item = manifest["cameras"][camera]
    rgb_data = mirror.store.read_bytes(mirror.mirror_ref(item["rgb"])["artifact_id"])
    with Image.open(BytesIO(rgb_data)) as image:
        rgb = np.asarray(image.convert("RGB"))
    depth = item.get("depth_m") if load_depth else None
    if depth is None:
        depth_data = None
    else:
        depth_data = mirror.store.read_bytes(mirror.mirror_ref(depth)["artifact_id"])
    frame = CameraFrame(
        rgb=rgb,
        depth_m=None if depth_data is None else np.load(BytesIO(depth_data), allow_pickle=False),
        intrinsic_K=None if item.get("intrinsic_K") is None else np.asarray(item["intrinsic_K"], dtype=float),
        T_world_from_optical=(
            None
            if item.get("T_world_from_optical") is None
            else np.asarray(item["T_world_from_optical"], dtype=float)
        ),
        calibration=item.get("calibration"),
    )
    return frame, rgb_data


def validate_cross_snapshot_baseline(
    views: Sequence[LoadedView],
    *,
    min_baseline_m: float = MIN_CROSS_SNAPSHOT_BASELINE_M,
) -> None:
    """Reject degenerate same-pose cross-snapshot captures with camera baseline < min_baseline_m."""
    if len({v.snapshot_id for v in views}) <= 1:
        return
    centers: list[np.ndarray] = []
    for view in views:
        _, pose = pinhole_calibration(view.frame)
        centers.append(pose[:3, 3])
    for (v_i, c_i), (v_j, c_j) in combinations(zip(views, centers, strict=True), 2):
        if v_i.snapshot_id == v_j.snapshot_id:
            continue
        baseline = float(np.linalg.norm(c_i - c_j))
        if baseline < min_baseline_m:
            raise RequestRejected(
                f"Cross-snapshot views ({v_i.camera}, {v_j.camera}) have insufficient camera baseline "
                f"{baseline:.4f} m (< {min_baseline_m:.2f} m); capture from distinct camera poses."
            )


def mixed_snapshot_metadata(
    views: Sequence[LoadedView],
    *,
    completed_state_version: int | None = None,
) -> dict[str, Any]:
    """Compute canonical state_version, cross-snapshot caveat, and historical flags across views."""
    if not views:
        raise ValueError("mixed_snapshot_metadata requires at least one LoadedView")
    versions = [int(v.state_version) for v in views]
    distinct_snapshots = len({v.snapshot_id for v in views}) > 1
    meta: dict[str, Any] = {
        "state_version": max(versions),
    }
    if len(set(versions)) > 1:
        meta["state_versions"] = versions
    if distinct_snapshots:
        meta["cross_snapshot_note"] = CROSS_SNAPSHOT_NOTE
    if (
        isinstance(completed_state_version, int)
        and not isinstance(completed_state_version, bool)
        and min(versions) < completed_state_version
    ):
        meta["snapshot_is_historical"] = True
        meta["latest_completed_state_version"] = completed_state_version
    return meta


class SnapshotViewResolver:
    """Resolve snapshot aliases, memoize remote snapshot fetches, and load validated views."""

    def __init__(self, episode: Any) -> None:
        self.episode = episode
        self._manifest_cache: dict[str, dict[str, Any]] = {}

    def resolve_id(self, snapshot_id: str) -> str:
        return resolve_snapshot_token(self.episode, snapshot_id)

    def get_manifest(self, snapshot_id: str) -> tuple[str, dict[str, Any]]:
        full_sid = self.resolve_id(snapshot_id)
        manifest = self._manifest_cache.get(full_sid)
        if manifest is None:
            manifest = self.episode.env.snapshot(full_sid)
            self._manifest_cache[full_sid] = manifest
        return full_sid, manifest

    def load_view(self, request: ViewRequest, *, load_depth: bool = False) -> LoadedView:
        full_sid, manifest = self.get_manifest(request.snapshot_id)
        frame, rgb_bytes = frame_and_image(
            manifest,
            request.camera,
            mirror=self.episode.artifact_mirror,
            load_depth=load_depth,
        )
        return LoadedView(
            snapshot_id=full_sid,
            requested_snapshot_id=request.snapshot_id,
            camera=request.camera,
            frame=frame,
            rgb_bytes=rgb_bytes,
            state_version=int(manifest["state_version"]),
        )

    def load_views(
        self,
        requests: Sequence[ViewRequest],
        *,
        load_depth: bool = False,
        require_distinct_pairs: bool = True,
        min_cross_snapshot_baseline_m: float | None = None,
    ) -> list[LoadedView]:
        resolved_ids = [self.resolve_id(req.snapshot_id) for req in requests]
        if require_distinct_pairs:
            seen: set[tuple[str, str]] = set()
            for full_sid, req in zip(resolved_ids, requests, strict=True):
                pair = (full_sid, req.camera)
                if pair in seen:
                    raise RequestRejected(
                        "Views must use distinct (snapshot_id, camera) pairs"
                    )
                seen.add(pair)
        views = [self.load_view(req, load_depth=load_depth) for req in requests]
        if min_cross_snapshot_baseline_m is not None:
            validate_cross_snapshot_baseline(
                views, min_baseline_m=min_cross_snapshot_baseline_m
            )
        return views
