"""Phase 4 (Architecture v2.1 B2 + B5 + Pillar 1) unit & contract tests.

Covers:
- Layer 0 LocateMethodMeta & import isolation (zero numpy/PIL in harness_spec/harness_resolver)
- Unchanged methods=='auto' resolution & frozen harness_sha256 stability
- Pure pinhole reprojection (project_world_points, round-trip with triangulate,
  behind-camera, out-of-bounds, 0-visible-points unannotated overlay)
- Cross-snapshot triangulate & epipolar with SnapshotViewResolver memoization,
  same-camera overlay & guide index disambiguation, cross_snapshot_note survival
- Degenerate zero-baseline (<0.01 m) & duplicate (snapshot_id, camera) rejection
- Monocular 1-camera schema (minItems=2, maxItems=3) & dynamic required fields
- Mixed-snapshot state_version / state_versions / snapshot_is_historical semantics
- Epipolar max_samples=9 default & collision-free tick label placement
- Recursive snapshot_id / target_snapshot_id alias rewriting guarded on raw_output.success
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.resolver import resolve_harness
from pi_rua.core.spec import LOCATE_METHOD_META, PresentationPolicy
from pi_rua.embodied.perception.epipolar import (
    draw_guide,
    place_tick_labels,
    sample_segment,
)
from pi_rua.embodied.perception.methods import LOCATE_METHOD_REGISTRY
from pi_rua.embodied.perception.overlay import LabelBox, boxes_overlap
from pi_rua.embodied.perception.provider import SceneTools, tool_specs
from pi_rua.embodied.perception.reprojection import (
    draw_reprojection_markers,
    project_world_points,
)
from pi_rua.embodied.perception.snapshots import (
    CROSS_SNAPSHOT_NOTE,
    SnapshotViewResolver,
    ViewRequest,
)
from pi_rua.embodied.perception.triangulation import triangulate
from pi_rua.embodied.presentation import compact_embodied_tool_payload as compact_tool_payload
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.envs.services.environment.snapshots import CameraFrame
from pi_rua.runtime.artifacts.assets import freeze_assets
from pi_rua.runtime.context.projection import SNAPSHOT_ALIASES_FILENAME, ModelPayloadProjector
from pi_rua.runtime.tools.toolkit import ToolOutput


def _make_png(width: int = 320, height: int = 320, color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def _make_pose(translation: list[float], euler_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    pose = np.eye(4, dtype=float)
    pose[:3, :3] = _rot_xyz(*euler_xyz)
    pose[:3, 3] = np.asarray(translation, dtype=float)
    return pose


def _make_episode(
    *,
    camera_specs: list[tuple[str, bool, bool]],
    manifests: dict[str, dict],
    aliases: dict[str, str] | None = None,
    rgb_by_ref: dict[str, bytes] | None = None,
    completed_state_version: int | None = None,
    scene_geometry: bool = False,
):
    default_png = _make_png(320, 320, (255, 255, 255))
    rgb_map = dict(rgb_by_ref or {})

    mirror = Mock()
    mirror.mirror_ref.side_effect = lambda ref: {"artifact_id": ref} if isinstance(ref, str) else ref
    mirror.store.read_bytes.side_effect = lambda aid: rgb_map.get(aid, default_png)

    env = Mock()
    env.snapshot.side_effect = lambda sid: manifests[sid]

    counter = {"n": 0}

    def put_bytes(data: bytes, mime: str):
        counter["n"] += 1
        return {"artifact_id": f"art_{counter['n']}"}

    artifacts = Mock()
    artifacts.put_bytes.side_effect = put_bytes

    alias_map = dict(aliases or {})
    cams = [
        SimpleNamespace(name=name, has_calibration=has_cal, has_depth=has_depth)
        for name, has_cal, has_depth in camera_specs
    ]
    meta = {"scene_geometry": True} if scene_geometry else {}
    ep = SimpleNamespace(
        env=env,
        artifact_mirror=mirror,
        artifacts=artifacts,
        resolve_snapshot_id=lambda tok: alias_map.get(tok, tok),
        description=SimpleNamespace(
            protocol_version="4",
            environment=SimpleNamespace(cameras=cams, metadata=meta),
        ),
    )
    if completed_state_version is not None:
        ep.state = SimpleNamespace(state_version=completed_state_version)
    return ep


class Layer0MetadataAndResolverTests(unittest.TestCase):
    def test_layer0_import_isolation_no_numpy_or_pil(self) -> None:
        harness_src = str(Path(__file__).resolve().parents[3] / "src")
        env = {**os.environ, "PYTHONPATH": harness_src}
        code = (
            "import sys, pi_rua.core.spec, pi_rua.core.resolver; "
            "assert 'numpy' not in sys.modules, f'numpy leaked: {list(sys.modules)}'; "
            "assert 'PIL' not in sys.modules, f'PIL leaked: {list(sys.modules)}'; "
            "print('ISOLATED_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-S", "-c", f"import sys; sys.path.insert(0, {harness_src!r}); " + code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        # Fallback without -S when site-packages (pydantic) are required in venv
        if proc.returncode != 0 and "pydantic" in proc.stderr:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ISOLATED_OK", proc.stdout)

    def test_locate_method_meta_registry_parity_and_monocular_validation(self) -> None:
        self.assertEqual(set(LOCATE_METHOD_META.keys()), {"segment", "pixels", "triangulate", "epipolar", "project"})
        self.assertEqual(set(LOCATE_METHOD_REGISTRY.keys()), set(LOCATE_METHOD_META.keys()))
        self.assertEqual(LOCATE_METHOD_META["triangulate"].min_calibrated_cameras, 1)
        self.assertEqual(LOCATE_METHOD_META["epipolar"].min_calibrated_cameras, 1)
        self.assertEqual(LOCATE_METHOD_META["epipolar"].requires_methods, ("triangulate",))
        self.assertEqual(LOCATE_METHOD_META["project"].min_calibrated_cameras, 1)
        self.assertFalse(LOCATE_METHOD_META["project"].requires_single_camera)
        self.assertTrue(LOCATE_METHOD_META["pixels"].requires_single_camera)
        self.assertTrue(LOCATE_METHOD_META["segment"].requires_single_camera)

        # Monocular 1-camera explicit triangulate + epipolar + project resolves cleanly
        mono = resolve_harness(
            {
                "schema_version": 2,
                "name": "mono_stereo",
                "sensors": {"cameras": ["wrist"], "image_size": 320, "depth": False},
                "mcp_tools": {
                    "locate": {
                        "enabled": True,
                        "methods": ["triangulate", "epipolar", "project"],
                        "sam3": False,
                    }
                },
                "skills": {"enabled": False},
            },
            model={"model": "m"},
        )
        self.assertEqual(mono.mcp_tools.locate.methods, ("triangulate", "epipolar", "project"))

        # Explicit project without calibration fails validation
        with self.assertRaises(ValueError):
            resolve_harness(
                {
                    "schema_version": 2,
                    "name": "project_no_cal",
                    "sensors": {
                        "cameras": ["wrist"],
                        "image_size": 320,
                        "calibration": {"intrinsics": False, "extrinsics": False},
                    },
                    "mcp_tools": {"locate": {"enabled": True, "methods": ["project"]}},
                    "skills": {"enabled": False},
                },
                model={"model": "m"},
            )

    def test_methods_auto_unchanged_fingerprint(self) -> None:
        protocol = {
            "schema_version": 2,
            "name": "auto_fingerprint_check",
            "sensors": {"cameras": ["agentview", "robot0_eye_in_hand"], "image_size": 320, "depth": False},
            "mcp_tools": {"locate": {"enabled": True, "methods": "auto", "sam3": False}},
            "skills": {"enabled": False},
        }
        resolved = resolve_harness(protocol, model={"model": "m"})
        # methods=='auto' stays strictly ('triangulate',); never silently adds 'project' or 'epipolar'
        self.assertEqual(resolved.mcp_tools.locate.methods, ("triangulate",))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            b1 = freeze_assets(resolved, workspace_root=root, run_dir=root / "run1")
            b2 = freeze_assets(resolved, workspace_root=root, run_dir=root / "run2")
            self.assertEqual(b1.harness_sha256, b2.harness_sha256)
            # Serialized resolved locate matches pre-v2.1 schema exactly
            self.assertEqual(
                resolved.mcp_tools.locate.model_dump(mode="json"),
                {"enabled": True, "sam3": False, "methods": ["triangulate"]},
            )

        # Monocular with methods=='auto' still fails (unchanged auto policy)
        with self.assertRaises(ValueError):
            resolve_harness(
                {
                    "schema_version": 2,
                    "name": "mono_auto_still_rejected",
                    "sensors": {"cameras": ["wrist"], "image_size": 320, "depth": False},
                    "mcp_tools": {"locate": {"enabled": True, "methods": "auto", "sam3": False}},
                    "skills": {"enabled": False},
                },
                model={"model": "m"},
            )


class PinholeReprojectionTests(unittest.TestCase):
    def test_exact_reprojection_round_trip_with_triangulate_and_rotated_camera(self) -> None:
        k = np.array([[220.0, 0.0, 160.0], [0.0, 210.0, 150.0], [0.0, 0.0, 1.0]])
        pose_a = _make_pose([0.0, 0.0, 0.0], (0.0, 0.0, 0.0))
        pose_b = _make_pose([0.45, -0.1, 0.05], (0.05, -0.25, 0.03))
        fa = CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=pose_a)
        fb = CameraFrame(np.zeros((320, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=pose_b)

        world_pt = [0.18, -0.07, 1.15]
        proj = project_world_points({"a": fa, "b": fb}, [world_pt])
        pa = proj["a"][0]
        pb = proj["b"][0]
        self.assertTrue(pa["in_front"] and pa["in_bounds"])
        self.assertTrue(pb["in_front"] and pb["in_bounds"])
        self.assertAlmostEqual(pa["depth_m"], 1.15, places=6)

        # Manual formula check for rotated camera b: p_cam = R^T (p_world - t)
        p_cam_b = pose_b[:3, :3].T @ (np.asarray(world_pt) - pose_b[:3, 3])
        exp_u = k[0, 0] * (p_cam_b[0] / p_cam_b[2]) + k[0, 2]
        exp_v = k[1, 1] * (p_cam_b[1] / p_cam_b[2]) + k[1, 2]
        self.assertAlmostEqual(pb["depth_m"], float(p_cam_b[2]), places=6)
        self.assertAlmostEqual(pb["pixel_xy"][0], float(exp_u), places=6)
        self.assertAlmostEqual(pb["pixel_xy"][1], float(exp_v), places=6)

        # Round-trip with triangulate using exact integer [x, y] pixels
        px_a = [int(round(pa["pixel_xy"][0])), int(round(pa["pixel_xy"][1]))]
        px_b = [int(round(pb["pixel_xy"][0])), int(round(pb["pixel_xy"][1]))]
        tri = triangulate([fa, fb], [px_a, px_b])
        self.assertTrue(tri["valid"], tri)
        back = project_world_points({"a": fa, "b": fb}, [tri["point_xyz"]])
        np.testing.assert_allclose(back["a"][0]["pixel_xy"], tri["reprojected_pixels_xy"][0], atol=1e-4)
        np.testing.assert_allclose(back["b"][0]["pixel_xy"], tri["reprojected_pixels_xy"][1], atol=1e-4)

    def test_behind_camera_out_of_bounds_and_zero_visible_camera_overlay(self) -> None:
        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 160.0], [0.0, 0.0, 1.0]])
        pose_front = _make_pose([0.0, 0.0, 0.0])
        # Second camera faces opposite direction (+Z flipped to -Z via 180 deg pitch)
        pose_back = _make_pose([0.0, 0.0, 0.0], (math.pi, 0.0, 0.0))

        png_front = _make_png(320, 320, (250, 250, 250))
        png_back = _make_png(320, 320, (120, 130, 140))
        sha1 = "a" * 64
        manifests = {
            sha1: {
                "snapshot_id": sha1,
                "state_version": 4,
                "cameras": {
                    "front": {"rgb": "r_front", "intrinsic_K": k, "T_world_from_optical": pose_front},
                    "rear": {"rgb": "r_rear", "intrinsic_K": k, "T_world_from_optical": pose_back},
                },
            }
        }
        ep = _make_episode(
            camera_specs=[("front", True, False), ("rear", True, False)],
            manifests=manifests,
            aliases={"s1": sha1},
            rgb_by_ref={"r_front": png_front, "r_rear": png_back},
        )
        tools = SceneTools(ep, allowed_locate_methods=["project"], raw_outputs=True)

        # Point 1: visible in front (in_front=True, in_bounds=True), behind rear
        # Point 2: in front of front, but far off to right (in_bounds=False)
        # Point 3: behind front (z = -0.5 -> in_front=False, pixel_xy=None)
        out = tools.locate(
            method="project",
            snapshot_id="s1",
            points_xyz=[
                [0.1, 0.05, 1.0],
                [5.0, 0.0, 1.0],
                [0.0, 0.0, -0.5],
            ],
        )
        self.assertEqual(out.extra["snapshot_id"], sha1)
        self.assertEqual(out.extra["image_cameras"], ["project_front", "project_rear"])
        self.assertEqual(len(out.images), 2)

        front_proj = out.extra["projections"]["front"]
        self.assertTrue(front_proj[0]["in_front"] and front_proj[0]["in_bounds"])
        self.assertTrue(front_proj[1]["in_front"] and not front_proj[1]["in_bounds"])
        self.assertIsNotNone(front_proj[1]["pixel_xy"])
        self.assertFalse(front_proj[2]["in_front"])
        self.assertFalse(front_proj[2]["in_bounds"])
        self.assertIsNone(front_proj[2]["pixel_xy"])

        # Test a camera with 0 visible points: project only points in front of 'front' (all behind 'rear')
        zero_vis = tools.locate(
            method="project",
            snapshot_id="s1",
            points_xyz=[[0.0, 0.0, 1.0], [5.0, 0.0, 1.0]],
        )
        rear_proj = zero_vis.extra["projections"]["rear"]
        self.assertEqual(len(rear_proj), 2)
        self.assertTrue(all((not p["in_front"]) and (not p["in_bounds"]) and p["pixel_xy"] is None for p in rear_proj))
        # Rear camera STILL attaches an unannotated frame identical to original png_back pixels
        self.assertEqual(zero_vis.images[1].name, "project_rear")
        with Image.open(BytesIO(zero_vis.images[1].data)) as im_out, Image.open(BytesIO(png_back)) as im_src:
            np.testing.assert_array_equal(np.asarray(im_out), np.asarray(im_src))
        # Front camera HAS high-contrast crosshair annotations (magenta/black pixels drawn)
        with Image.open(BytesIO(zero_vis.images[0].data)) as im_front:
            arr = np.asarray(im_front)
            self.assertTrue(np.any((arr[:, :, 0] == 255) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 255)))
            self.assertTrue(np.any((arr[:, :, 0] == 0) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)))

        # Compact projection rounds projections & points_xyz and strips overlays
        compact = compact_tool_payload("locate", zero_vis.extra)
        self.assertNotIn("overlays", compact)
        self.assertNotIn("message", compact)
        self.assertIn("projections", compact)
        self.assertIsNone(compact["projections"]["rear"][0]["pixel_xy"])

        # Disabled project method raises RequestRejected
        disabled = SceneTools(ep, allowed_locate_methods=["triangulate"])
        with self.assertRaises(RequestRejected):
            disabled.locate(method="project", snapshot_id="s1", points_xyz=[[0.0, 0.0, 1.0]])

        # Invalid point counts / values rejected
        for bad_pts in ([], [[0, 0, 1]] * 5, [[0, 0]], [[0, True, 1]], [[float("nan"), 0, 1]]):
            with self.subTest(bad_pts=bad_pts):
                with self.assertRaises(RequestRejected):
                    tools.locate(method="project", snapshot_id="s1", points_xyz=bad_pts)

    def test_draw_reprojection_markers_handles_edge_pixels(self) -> None:
        rgb = _make_png(100, 100, (255, 255, 255))
        out = draw_reprojection_markers(
            rgb,
            [
                {"id": 1, "pixel_xy": [0.0, 0.0], "in_front": True, "in_bounds": True, "depth_m": 1.0},
                {"id": 2, "pixel_xy": [99.9, 99.9], "in_front": True, "in_bounds": True, "depth_m": 1.0},
            ],
        )
        with Image.open(BytesIO(out)) as im:
            self.assertEqual(im.size, (100, 100))


class CrossSnapshotStereoAndDisambiguationTests(unittest.TestCase):
    def _make_mono_two_snapshot_episode(
        self,
        *,
        baseline_x: float = 0.4,
        sv1: int = 5,
        sv2: int = 12,
        completed_sv: int | None = 12,
        scene_geometry: bool = False,
    ):
        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 160.0], [0.0, 0.0, 1.0]])
        sha1 = "1" * 64
        sha2 = "2" * 64
        pose1 = _make_pose([0.0, 0.0, 0.0])
        pose2 = _make_pose([baseline_x, 0.0, 0.0])
        manifests = {
            sha1: {
                "snapshot_id": sha1,
                "state_version": sv1,
                "cameras": {"wrist": {"rgb": "w1", "intrinsic_K": k, "T_world_from_optical": pose1}},
            },
            sha2: {
                "snapshot_id": sha2,
                "state_version": sv2,
                "cameras": {"wrist": {"rgb": "w2", "intrinsic_K": k, "T_world_from_optical": pose2}},
            },
        }
        ep = _make_episode(
            camera_specs=[("wrist", True, False)],
            manifests=manifests,
            aliases={"s1": sha1, "s2": sha2},
            completed_state_version=completed_sv,
            scene_geometry=scene_geometry,
        )
        return ep, sha1, sha2

    def test_cross_snapshot_triangulate_same_camera_disambiguation_and_note_survival(self) -> None:
        ep, sha1, sha2 = self._make_mono_two_snapshot_episode(baseline_x=0.4, sv1=5, sv2=12, completed_sv=12)
        tools = SceneTools(
            ep,
            allowed_locate_methods=["triangulate", "epipolar", "project"],
            epipolar_guidance=True,
            raw_outputs=True,
        )

        # Exact 3D point (0.2, 0.1, 1.0): s1 wrist -> [x=200, y=180], s2 wrist -> [x=120, y=180]
        res = tools.locate(
            method="triangulate",
            snapshot_id="s1",
            observations=[
                {"camera": "wrist", "pixel": [200, 180]},
                {"camera": "wrist", "pixel": [120, 180], "snapshot_id": "s2"},
            ],
        )
        self.assertTrue(res.extra["geometry"]["valid"])
        np.testing.assert_allclose(res.extra["geometry"]["point_xyz"], [0.2, 0.1, 1.0], atol=1e-4)
        # Raw outputs normalized to resolved full SHA256s
        self.assertEqual(res.extra["snapshot_id"], sha1)
        self.assertEqual(res.extra["observations"][0]["snapshot_id"], sha1)
        self.assertEqual(res.extra["observations"][1]["snapshot_id"], sha2)
        # Overlay keys & attachment names disambiguated by index
        self.assertEqual(list(res.extra["overlays"].keys()), ["wrist_1", "wrist_2"])
        self.assertEqual([im.name for im in res.images], ["triangulate_wrist_1", "triangulate_wrist_2"])
        # Mixed-snapshot metadata: state_version=max, state_versions=[5,12], historical because min(5,12) < 12
        self.assertEqual(res.extra["state_version"], 12)
        self.assertEqual(res.extra["state_versions"], [5, 12])
        self.assertTrue(res.extra["snapshot_is_historical"])
        self.assertEqual(res.extra["latest_completed_state_version"], 12)
        self.assertEqual(res.extra["cross_snapshot_note"], CROSS_SNAPSHOT_NOTE)

        # Compact projection strips message & overlays, preserves cross_snapshot_note!
        compact = compact_tool_payload("locate", res.extra)
        self.assertNotIn("message", compact)
        self.assertNotIn("overlays", compact)
        self.assertEqual(compact["cross_snapshot_note"], CROSS_SNAPSHOT_NOTE)

        # Failed cross-snapshot same-camera triangulation draws epipolar guide ONLY on observation index 1!
        bad = tools.locate(
            method="triangulate",
            snapshot_id="s1",
            observations=[
                {"camera": "wrist", "pixel": [200, 180]},
                {"camera": "wrist", "pixel": [120, 210], "snapshot_id": "s2"},
            ],
        )
        self.assertFalse(bad.extra["geometry"]["valid"])
        self.assertIn("epipolar_guide", bad.extra["geometry"])
        with Image.open(BytesIO(bad.images[0].data)) as im0, Image.open(BytesIO(bad.images[1].data)) as im1:
            arr0, arr1 = np.asarray(im0), np.asarray(im1)
            has_cyan_0 = bool(np.any((arr0[:, :, 0] == 0) & (arr0[:, :, 1] == 255) & (arr0[:, :, 2] == 255)))
            has_cyan_1 = bool(np.any((arr1[:, :, 0] == 0) & (arr1[:, :, 1] == 255) & (arr1[:, :, 2] == 255)))
            self.assertFalse(has_cyan_0, "Epipolar guide must NOT be drawn on observation index 0")
            self.assertTrue(has_cyan_1, "Epipolar guide MUST be drawn on observation index 1")

    def test_cross_snapshot_epipolar_same_camera_and_anti_overlap_ticks(self) -> None:
        ep, sha1, sha2 = self._make_mono_two_snapshot_episode(baseline_x=0.4, sv1=5, sv2=12, completed_sv=12)
        tools = SceneTools(ep, allowed_locate_methods=["triangulate", "epipolar", "project"], raw_outputs=True)

        preview = tools.locate(
            method="epipolar",
            snapshot_id="s1",
            camera="wrist",
            point=[200, 180],
            target_camera="wrist",
            target_snapshot_id="s2",
        )
        self.assertEqual(preview.extra["snapshot_id"], sha1)
        self.assertEqual(preview.extra["target_snapshot_id"], sha2)
        self.assertEqual(preview.extra["cross_snapshot_note"], CROSS_SNAPSHOT_NOTE)
        self.assertEqual(preview.extra["state_version"], 12)
        self.assertEqual(preview.extra["state_versions"], [5, 12])
        self.assertTrue(preview.extra["snapshot_is_historical"])
        self.assertEqual([im.name for im in preview.images], ["epipolar_anchor_wrist", "epipolar_target_wrist"])
        self.assertGreaterEqual(len(preview.extra["samples"]), 2)
        self.assertTrue(any("point_xyz" in s for s in preview.extra["samples"]))

        # Anchor image has NO cyan line; target image HAS cyan epipolar guide
        with Image.open(BytesIO(preview.images[0].data)) as im0, Image.open(BytesIO(preview.images[1].data)) as im1:
            arr0, arr1 = np.asarray(im0), np.asarray(im1)
            self.assertFalse(bool(np.any((arr0[:, :, 0] == 0) & (arr0[:, :, 1] == 255) & (arr0[:, :, 2] == 255))))
            self.assertTrue(bool(np.any((arr1[:, :, 0] == 0) & (arr1[:, :, 1] == 255) & (arr1[:, :, 2] == 255))))

        # Default sample_segment yields up to 9 samples along a long segment ([x, y])
        long_samples = sample_segment([[10, 160], [310, 160]])
        self.assertEqual(len(long_samples), 9)

        # Anti-overlap placement with 9 closely packed ticks AND edge-hugging segment ([x, y])
        for segment, spacing in (
            ([[140, 160], [180, 160]], 4.0),   # 9 dense ticks in 40px span
            ([[20, 3], [300, 3]], 32.0),        # hugging top edge (forces -7*n flip)
            ([[20, 316], [300, 316]], 32.0),    # hugging bottom edge
        ):
            with self.subTest(segment=segment):
                samples = sample_segment(segment, max_samples=9, spacing_px=spacing)
                img = Image.new("RGB", (320, 320), color=(255, 255, 255))
                placements = place_tick_labels(samples, segment, img.size)
                self.assertEqual(len(placements), len(samples))
                boxes = [p[3] for p in placements]
                for x0, y0, x1, y1 in boxes:
                    self.assertGreaterEqual(x0, 0)
                    self.assertGreaterEqual(y0, 0)
                    self.assertLessEqual(x1, 320)
                    self.assertLessEqual(y1, 320)
                for i in range(len(boxes)):
                    for j in range(i + 1, len(boxes)):
                        self.assertFalse(
                            boxes_overlap(LabelBox(*boxes[i]), LabelBox(*boxes[j]), pad=0),
                            f"Overlapping tick boxes {boxes[i]} and {boxes[j]} for segment {segment}",
                        )
                # Rendering draw_guide succeeds cleanly
                draw_guide(img, {"segment_xy": segment, "samples": samples})

    def test_degenerate_zero_baseline_and_duplicate_pairs_rejected(self) -> None:
        # 0.0 m baseline and 0.005 m (< 0.01 m) baseline both rejected with RequestRejected
        for baseline in (0.0, 0.005):
            with self.subTest(baseline=baseline):
                ep, sha1, _ = self._make_mono_two_snapshot_episode(baseline_x=baseline)
                tools = SceneTools(ep, allowed_locate_methods=["triangulate", "epipolar"])
                with self.assertRaises(RequestRejected):
                    tools.locate(
                        method="triangulate",
                        snapshot_id="s1",
                        observations=[
                            {"camera": "wrist", "pixel": [180, 200]},
                            {"camera": "wrist", "pixel": [180, 120], "snapshot_id": "s2"},
                        ],
                    )
                with self.assertRaises(RequestRejected):
                    tools.locate(
                        method="epipolar",
                        snapshot_id="s1",
                        camera="wrist",
                        point=[180, 200],
                        target_camera="wrist",
                        target_snapshot_id="s2",
                    )

        # Duplicate resolved (snapshot_id, camera) rejected even across alias 's1' + full sha1
        ep_ok, sha1, _ = self._make_mono_two_snapshot_episode(baseline_x=0.4)
        tools_ok = SceneTools(ep_ok, allowed_locate_methods=["triangulate", "epipolar"])
        with self.assertRaises(RequestRejected):
            tools_ok.locate(
                method="triangulate",
                snapshot_id="s1",
                observations=[
                    {"camera": "wrist", "pixel": [180, 200], "snapshot_id": "s1"},
                    {"camera": "wrist", "pixel": [180, 120], "snapshot_id": sha1},
                ],
            )

    def test_snapshot_resolver_memoizes_remote_fetches(self) -> None:
        k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 160.0], [0.0, 0.0, 1.0]])
        sha1 = "a" * 64
        manifests = {
            sha1: {
                "snapshot_id": sha1,
                "state_version": 8,
                "cameras": {
                    "c1": {"rgb": "r1", "intrinsic_K": k, "T_world_from_optical": _make_pose([0.0, 0.0, 0.0])},
                    "c2": {"rgb": "r2", "intrinsic_K": k, "T_world_from_optical": _make_pose([0.3, 0.0, 0.0])},
                },
            }
        }
        ep = _make_episode(
            camera_specs=[("c1", True, False), ("c2", True, False)],
            manifests=manifests,
            aliases={"s1": sha1},
        )
        resolver = SnapshotViewResolver(ep)
        views = resolver.load_views([ViewRequest("s1", "c1"), ViewRequest(sha1, "c2")])
        self.assertEqual(len(views), 2)
        ep.env.snapshot.assert_called_once_with(sha1)

    def test_same_state_version_non_historical_omits_state_versions_and_flag(self) -> None:
        ep, _, _ = self._make_mono_two_snapshot_episode(baseline_x=0.4, sv1=12, sv2=12, completed_sv=12)
        tools = SceneTools(ep, allowed_locate_methods=["triangulate"])
        res = tools.locate(
            method="triangulate",
            snapshot_id="s1",
            observations=[
                {"camera": "wrist", "pixel": [180, 200]},
                {"camera": "wrist", "pixel": [180, 120], "snapshot_id": "s2"},
            ],
        )
        self.assertEqual(res.extra["state_version"], 12)
        self.assertNotIn("state_versions", res.extra)
        self.assertNotIn("snapshot_is_historical", res.extra)
        self.assertEqual(res.extra["cross_snapshot_note"], CROSS_SNAPSHOT_NOTE)


class SchemaAndProjectionTests(unittest.TestCase):
    def test_monocular_schema_maxitems_and_dynamic_required_fields(self) -> None:
        # Monocular 1-camera schema: observations has minItems=2, maxItems=3 (valid JSON Schema!)
        mono_specs = tool_specs(
            ["wrist"],
            segmentation_enabled=False,
            depth_cameras=[],
            calibrated_cameras=["wrist"],
            crop_zoom_enabled=True,
            allowed_locate_methods=["triangulate", "epipolar", "project"],
        )
        loc = next(s for s in mono_specs if s.name == "locate")
        obs = loc.input_schema["properties"]["observations"]
        self.assertEqual(obs["minItems"], 2)
        self.assertEqual(obs["maxItems"], 3)
        self.assertIn("snapshot_id", obs["items"]["properties"])
        self.assertIn("target_snapshot_id", loc.input_schema["properties"])
        self.assertIn("points_xyz", loc.input_schema["properties"])
        # When triangulate is enabled, top-level snapshot_id may be omitted iff every observation has one.
        self.assertEqual(loc.input_schema["required"], ["method"])
        self.assertIn("epipolar", loc.description)
        self.assertIn("project", loc.description)

        cz = next(s for s in mono_specs if s.name == "crop_zoom")
        self.assertIn("epipolar", cz.description)
        self.assertIn("project", cz.description)

        # pixels + project: MUST NOT require singular 'camera'
        pix_proj = next(
            s
            for s in tool_specs(
                ["agentview"],
                segmentation_enabled=False,
                depth_cameras=["agentview"],
                calibrated_cameras=["agentview"],
                allowed_locate_methods=["pixels", "project"],
            )
            if s.name == "locate"
        )
        self.assertEqual(pix_proj.input_schema["required"], ["method", "snapshot_id"])
        self.assertIn("camera", pix_proj.input_schema["properties"])

        # project-only: MUST NOT require 'camera'
        proj_only = next(
            s
            for s in tool_specs(
                ["agentview"],
                segmentation_enabled=False,
                depth_cameras=[],
                calibrated_cameras=["agentview"],
                allowed_locate_methods=["project"],
            )
            if s.name == "locate"
        )
        self.assertEqual(proj_only.input_schema["required"], ["method", "snapshot_id"])
        self.assertNotIn("camera", proj_only.input_schema["properties"])

        # pixels-only: requires 'camera'
        pix_only = next(
            s
            for s in tool_specs(
                ["agentview"],
                segmentation_enabled=False,
                depth_cameras=["agentview"],
                calibrated_cameras=["agentview"],
                allowed_locate_methods=["pixels"],
            )
            if s.name == "locate"
        )
        self.assertEqual(pix_only.input_schema["required"], ["method", "snapshot_id", "camera"])

    def test_recursive_snapshot_id_rewriting_and_failure_guard(self) -> None:
        sha1 = "a" * 64
        sha2 = "b" * 64
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = Path(tmp)
            projector = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                session_dir=session_dir,
                tool_metadata=default_embodied_tool_metadata(),
            )

            # 1. Failed call MUST NOT mint bogus sN aliases!
            failed_out = ToolOutput(
                success=False,
                error="Unknown snapshot",
                extra={
                    "snapshot_id": "bogus_missing_snap",
                    "target_snapshot_id": "bogus_target_snap",
                    "observations": [{"camera": "wrist", "pixel": [1, 2], "snapshot_id": "bogus_nested"}],
                },
            )
            failed_proj = projector.project("c_fail", "locate", failed_out).payload
            self.assertEqual(failed_proj["snapshot_id"], "bogus_missing_snap")
            self.assertEqual(failed_proj["target_snapshot_id"], "bogus_target_snap")
            self.assertEqual(projector.snapshot_aliases(), {})
            self.assertFalse((session_dir / SNAPSHOT_ALIASES_FILENAME).exists())

            # 2. Successful captures mint s1 and s2
            projector.project("c_cap1", "capture_scene", ToolOutput(extra={"snapshot_id": sha1, "state_version": 1}))
            projector.project("c_cap2", "capture_scene", ToolOutput(extra={"snapshot_id": sha2, "state_version": 2}))

            # 3. Recursive rewrite across top-level snapshot_id, observations[].snapshot_id, points[], and target_snapshot_id
            tri_raw = ToolOutput(
                extra={
                    "method": "triangulate",
                    "snapshot_id": sha1,
                    "state_version": 2,
                    "state_versions": [1, 2],
                    "cross_snapshot_note": CROSS_SNAPSHOT_NOTE,
                    "observations": [
                        {"camera": "wrist", "pixel": [180, 200], "snapshot_id": sha1},
                        {"camera": "wrist", "pixel": [180, 120], "snapshot_id": sha2},
                    ],
                    "points": [
                        {
                            "snapshot_id": sha1,
                            "observations": [
                                {"camera": "wrist", "pixel": [10, 20], "snapshot_id": sha1},
                                {"camera": "wrist", "pixel": [10, 30], "snapshot_id": sha2},
                            ],
                        }
                    ],
                    "overlays": {"wrist_1": {"artifact_id": "a1"}, "wrist_2": {"artifact_id": "a2"}},
                    "message": "strip me",
                }
            )
            tri_raw_before = deepcopy(tri_raw.extra)
            tri_wire = projector.project("c_tri", "locate", tri_raw).payload
            # Raw untouched
            self.assertEqual(tri_raw.extra, tri_raw_before)
            # Recursive aliases applied everywhere
            self.assertEqual(tri_wire["snapshot_id"], "s1")
            self.assertEqual(tri_wire["observations"][0]["snapshot_id"], "s1")
            self.assertEqual(tri_wire["observations"][1]["snapshot_id"], "s2")
            self.assertEqual(tri_wire["points"][0]["snapshot_id"], "s1")
            self.assertEqual(tri_wire["points"][0]["observations"][1]["snapshot_id"], "s2")
            self.assertEqual(tri_wire["cross_snapshot_note"], CROSS_SNAPSHOT_NOTE)
            self.assertNotIn("message", tri_wire)
            self.assertNotIn("overlays", tri_wire)

            # 4. Cross-snapshot epipolar rewrites target_snapshot_id too
            epi_raw = ToolOutput(
                extra={
                    "method": "epipolar",
                    "snapshot_id": sha1,
                    "target_snapshot_id": sha2,
                    "cross_snapshot_note": CROSS_SNAPSHOT_NOTE,
                }
            )
            epi_wire = projector.project("c_epi", "locate", epi_raw).payload
            self.assertEqual(epi_wire["snapshot_id"], "s1")
            self.assertEqual(epi_wire["target_snapshot_id"], "s2")
            self.assertEqual(epi_wire["cross_snapshot_note"], CROSS_SNAPSHOT_NOTE)

            # Only valid s1/s2 in snapshot_aliases.json (zero bogus entries)
            aliases_disk = json.loads((session_dir / SNAPSHOT_ALIASES_FILENAME).read_text())
            self.assertEqual(aliases_disk["alias_to_snapshot"], {"s1": sha1, "s2": sha2})

    def test_tool_descriptions_gate_disabled_locate_methods(self) -> None:
        from pi_rua.embodied.perception.provider import tool_specs

        # 1. project disabled (e.g. direct_rgb_compact_v3: triangulate + epipolar)
        specs_no_project = {
            spec.name: spec
            for spec in tool_specs(
                cameras=("front", "wrist"),
                calibrated_cameras=("front", "wrist"),
                allowed_locate_methods=("triangulate", "epipolar"),
                crop_zoom_enabled=True,
            )
        }
        self.assertNotIn("method=project", specs_no_project["locate"].description)
        self.assertIn("method=epipolar", specs_no_project["locate"].description)
        self.assertNotIn("method='project'", specs_no_project["crop_zoom"].description)
        self.assertIn("epipolar", specs_no_project["crop_zoom"].description)

        # 2. epipolar + project disabled (e.g. RGB-D pixels only)
        specs_pixels = {
            spec.name: spec
            for spec in tool_specs(
                cameras=("front", "wrist"),
                depth_cameras=("front", "wrist"),
                calibrated_cameras=("front", "wrist"),
                allowed_locate_methods=("pixels",),
                crop_zoom_enabled=True,
            )
        }
        self.assertNotIn("epipolar", specs_pixels["crop_zoom"].description)
        self.assertNotIn("project", specs_pixels["crop_zoom"].description)

        # 3. epipolar + project enabled (v4)
        specs_v4 = {
            spec.name: spec
            for spec in tool_specs(
                cameras=("front", "wrist"),
                calibrated_cameras=("front", "wrist"),
                allowed_locate_methods=("triangulate", "epipolar", "project"),
                crop_zoom_enabled=True,
            )
        }
        self.assertIn("method=project", specs_v4["locate"].description)
        self.assertIn("method='project'", specs_v4["crop_zoom"].description)


if __name__ == "__main__":
    unittest.main()
