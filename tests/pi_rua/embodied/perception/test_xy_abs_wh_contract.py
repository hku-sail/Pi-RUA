"""Comprehensive non-square (320x240) tests for the xy_abs_wh coordinate & image_sizes_wh contract.

Covers Section 5.2 of coordinate_xy_and_image_size_plan.md plus P0-4, P0-5, P0-7,
Mechanism A.2 dynamic camera bounds, ImageAttachment header dimension parsing,
ModelPayloadProjector / encode_call_result / wait_for_tools / native_pruning,
grounding_subloop, snap_tools, traj_store coord_convention persistence, and the
SFT parquet exporter coord_convention hard gate.
"""

from __future__ import annotations

import base64
import gzip
import importlib.resources
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.harness_spec import EffectiveCapabilities
from pi_rua.core.perception_contracts import PointQuery
from pi_rua.core.spec import PresentationPolicy
from pi_rua.core.tool_contracts import ImageAttachment, ToolMetadata, ToolOutput
from pi_rua.embodied.perception.epipolar import (
    correspondence_guide,
    draw_guide,
    place_tick_labels,
)
from pi_rua.embodied.perception.geometry import mask_geometry_quality, project_mask
from pi_rua.embodied.perception.grounding_subloop import (
    _build_initial_user_content,
    _encode_tool_output_parts,
)
from pi_rua.embodied.perception.perception import crop_zoom, snapshot_metadata
from pi_rua.embodied.perception.provider import SceneTools, tool_specs
from pi_rua.embodied.perception.snapshots import (
    manifest_camera_size_hw,
    manifest_camera_size_wh,
)
from pi_rua.embodied.perception.triangulation import triangulate
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.envs.services.environment.snapshots import CameraFrame
from pi_rua.runtime.artifacts.store import ArtifactStore
from pi_rua.runtime.context.memory.native_pruning import _prune_output_images
from pi_rua.runtime.context.projection import ModelPayloadProjector, inject_image_sizes_wh
from pi_rua.runtime.context.responses_items import extract_tool_output_json
from pi_rua.runtime.execution import ExecutionResult
from pi_rua.runtime.execution.scheduler import JobRegistry
from pi_rua.runtime.mcp.results import encode_call_result
from pi_rua.runtime.tools.jobs import JobTools

REPO_ROOT = Path(__file__).resolve().parents[4]


def _encode_img(width: int, height: int, fmt: str = "PNG", color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = BytesIO()
    img = Image.new("RGB", (width, height), color=color)
    kwargs = {"lossless": True} if fmt == "WEBP" else {}
    img.save(buf, format=fmt, **kwargs)
    return buf.getvalue()


def _make_non_square_stereo_episode(
    *,
    width: int = 320,
    height: int = 240,
    perception: Any = None,
    has_depth: bool = False,
):
    """Build a synthetic 320x240 (W=320, H=240) stereo episode with calibrated cameras a & b."""
    k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_a = np.eye(4, dtype=np.float64)
    t_b = np.eye(4, dtype=np.float64)
    t_b[:3, 3] = [0.4, 0.0, 0.0]

    png_a = _encode_img(width, height, "PNG", (250, 250, 250))
    png_b = _encode_img(width, height, "PNG", (245, 245, 245))
    depth_buf = BytesIO()
    np.save(depth_buf, np.full((height, width), 1.0, dtype=np.float32))
    depth_bytes = depth_buf.getvalue()
    rgb_by_ref = {"ref_a": png_a, "ref_b": png_b, "depth_a": depth_bytes, "depth_b": depth_bytes}

    mirror = Mock()
    mirror.store.read_bytes.side_effect = lambda ref: rgb_by_ref[ref]
    mirror.mirror_ref.side_effect = lambda ref: {"artifact_id": ref}
    mirror.local_path.side_effect = lambda ref: Path(f"/tmp/{ref}.png")

    sha = "a" * 64
    manifest = {
        "snapshot_id": sha,
        "state_version": 4,
        "captured_at": 1.0,
        "state": {},
        "cameras": {
            "a": {
                "image_size": [height, width],  # internal schema v2 [H, W] = [240, 320]
                "rgb": "ref_a",
                "depth_m": "depth_a" if has_depth else None,
                "intrinsic_K": k,
                "T_world_from_optical": t_a,
                "calibration": {"status": "valid"},
            },
            "b": {
                "image_size": [height, width],
                "rgb": "ref_b",
                "depth_m": "depth_b" if has_depth else None,
                "intrinsic_K": k,
                "T_world_from_optical": t_b,
                "calibration": {"status": "valid"},
            },
        },
    }
    cameras = [
        SimpleNamespace(name="a", has_depth=has_depth, has_calibration=True),
        SimpleNamespace(name="b", has_depth=has_depth, has_calibration=True),
    ]
    artifacts = Mock()
    artifacts.put_bytes.return_value = {"artifact_id": "overlay_art"}
    env = Mock()
    env.snapshot.side_effect = lambda sid: manifest if sid in (sha, "s1") else (_ for _ in ()).throw(RequestRejected("bad sid"))

    episode = SimpleNamespace(
        env=env,
        artifact_mirror=mirror,
        artifacts=artifacts,
        perception=perception,
        resolve_snapshot_id=lambda token: sha if token in ("s1", sha) else token,
        description=SimpleNamespace(
            protocol_version="v4",
            environment=SimpleNamespace(cameras=cameras, metadata={}),
        ),
        invoke=lambda fn, **kw: fn(**kw),
    )
    return episode, manifest, k, t_a, t_b


class ImageDimensionsHeaderParserTests(unittest.TestCase):
    def test_png_jpeg_webp_header_dimensions_without_full_decode(self) -> None:
        for fmt in ("PNG", "JPEG", "WEBP"):
            raw = _encode_img(320, 240, fmt=fmt)
            att = ImageAttachment(data=raw, mime_type=f"image/{fmt.lower()}", name=f"img_{fmt}")
            self.assertEqual(att.dimensions(), (320, 240), msg=f"format={fmt}")

        # Lossy WebP (VP8 chunk)
        buf = BytesIO()
        Image.new("RGB", (320, 240), (10, 20, 30)).save(buf, format="WEBP", lossless=False)
        self.assertEqual(ImageAttachment(data=buf.getvalue(), mime_type="image/webp").dimensions(), (320, 240))

        # Explicit width/height override works even for placeholder bytes
        explicit = ImageAttachment(data=b"placeholder", width=320, height=240, name="explicit")
        self.assertEqual(explicit.dimensions(), (320, 240))

        # Corrupt / unknown bytes return None gracefully
        self.assertIsNone(ImageAttachment(data=b"not-an-image").dimensions())


class NonSquareCropZoomTests(unittest.TestCase):
    def test_crop_zoom_320x240_bounds_grid_wire_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            width, height = 320, 240
            raw = _encode_img(width, height, "PNG", (255, 255, 255))
            artifacts = ArtifactStore(Path(tmp))
            try:
                ref = artifacts.put_bytes(raw, "image/png")
                mirror = SimpleNamespace(
                    store=artifacts,
                    mirror_ref=lambda _: ref,
                    local_path=lambda _: Path(tmp) / "agentview.png",
                )
                manifest = {
                    "snapshot_id": "1" * 64,
                    "state_version": 2,
                    "captured_at": 1.0,
                    "state": {},
                    "cameras": {
                        "agentview": {
                            "image_size": [height, width],  # internal [H, W] = [240, 320]
                            "rgb": ref,
                            "calibration": {"status": "valid"},
                        }
                    },
                }
                ep = SimpleNamespace(
                    description=SimpleNamespace(
                        protocol_version="v4",
                        environment=SimpleNamespace(
                            cameras=[SimpleNamespace(name="agentview", has_depth=False, has_calibration=True)],
                            metadata={},
                        ),
                    ),
                    env=SimpleNamespace(snapshot=lambda sid: manifest),
                    artifacts=artifacts,
                    artifact_mirror=mirror,
                    invoke=lambda fn, **kw: fn(**kw),
                )

                # manifest_camera_size_hw vs manifest_camera_size_wh boundary helpers
                self.assertEqual(manifest_camera_size_hw(manifest["cameras"]["agentview"]), (240, 320))
                self.assertEqual(manifest_camera_size_wh(manifest["cameras"]["agentview"]), (320, 240))

                # snapshot_metadata outputs image_size_wh=[320, 240] and NO bare image_size
                meta = snapshot_metadata(manifest, ["agentview"], mirror=mirror)
                cam_meta = meta["camera_calibration"]["agentview"]
                self.assertEqual(cam_meta["image_size_wh"], [320, 240])
                self.assertNotIn("image_size", cam_meta)

                # Valid non-square box: x up to 310 (> 240), y within 240
                out = crop_zoom(
                    ep,
                    snapshot_id="1" * 64,
                    camera="agentview",
                    box_xyxy=[250, 10, 310, 230],
                    draw_grid=True,
                )
                self.assertEqual(out.extra["source_image_size_wh"], [320, 240])
                self.assertEqual(out.extra["coordinate_order"], "xyxy")
                self.assertIn("[x, y]", out.extra["message"])
                self.assertNotIn("[row, col]", out.extra["message"])
                with Image.open(BytesIO(out.images[0].data)) as im:
                    out_w, out_h = im.size
                self.assertEqual(out.extra["zoomed_image_size_wh"], [out_w, out_h])
                # Grid lines & x=/y= text drew non-white pixels on white canvas
                with Image.open(BytesIO(out.images[0].data)) as im:
                    arr = np.asarray(im)
                    self.assertTrue(np.any(arr < 255))

                # Swapped box with y=250..310 (> H=240) MUST be rejected with [0..320, 0..240]
                with self.assertRaisesRegex(RequestRejected, r"\[0\.\.320, 0\.\.240\]"):
                    crop_zoom(
                        ep,
                        snapshot_id="1" * 64,
                        camera="agentview",
                        box_xyxy=[10, 250, 100, 310],
                    )

                # Compact + dedup wire projection emits image_sizes_wh, preserves source_image_size_wh, drops bare image_size
                projector = ModelPayloadProjector(
                    PresentationPolicy(mode="compact", dedup_static_fields=True),
                    tool_metadata=default_embodied_tool_metadata(),
                )
                wire = projector.project("cz1", "crop_zoom", out).payload
                self.assertEqual(wire["image_sizes_wh"], {"crop_zoom_agentview": [out_w, out_h]})
                self.assertEqual(wire["source_image_size_wh"], [320, 240])
                self.assertNotIn("zoomed_image_size_wh", wire)
                self.assertNotIn("image_size", wire)
            finally:
                artifacts.close()


class NonSquareLocateAllMethodsTests(unittest.TestCase):
    def test_project_triangulate_epipolar_pixels_segment_and_batch_320x240(self) -> None:
        # Mock SAM3 perception client capturing the PointQuery sent over the wire
        captured_queries: list[Any] = []

        class _FakePerception:
            def segment(self, rgb_bytes: bytes, *, query: Any, min_score: float = 0.2):
                captured_queries.append(query)
                mask = np.zeros((240, 320), dtype=bool)
                mask[45:56, 275:286] = True  # centered at x=280, y=50
                return SimpleNamespace(
                    status="matched",
                    mask=mask,
                    score=0.95,
                    box_xyxy=[275, 45, 285, 55],
                    reason=None,
                )

        fake_perception = _FakePerception()
        ep, manifest, k, t_a, t_b = _make_non_square_stereo_episode(
            width=320,
            height=240,
            perception=fake_perception,
            has_depth=True,
        )
        ep.description.environment.metadata["scene_geometry"] = True
        tools = SceneTools(
            ep,
            perception=fake_perception,
            allowed_locate_methods=["triangulate", "epipolar", "project", "pixels", "segment"],
            epipolar_guidance=True,
            raw_outputs=True,
        )

        # 1. project -> triangulate roundtrip for world point projecting to x=280, y=50 in cam a
        # cam a: u = 160 + 200*(X/Z) = 280 -> X = 0.6*Z; v = 120 + 200*(Y/Z) = 50 -> Y = -0.35*Z
        # Choose Z = 1.0 -> world_pt = [0.6, -0.35, 1.0]
        # cam b (tx=0.4): u_b = 160 + 200*(0.2) = 200, v_b = 50
        world_pt = [0.6, -0.35, 1.0]
        proj_out = tools.locate(method="project", snapshot_id="s1", points_xyz=[world_pt])
        self.assertEqual(proj_out.extra["coordinate_order"], "xy")
        pa = proj_out.extra["projections"]["a"][0]
        pb = proj_out.extra["projections"]["b"][0]
        self.assertTrue(pa["in_front"] and pa["in_bounds"])
        self.assertTrue(pb["in_front"] and pb["in_bounds"])
        np.testing.assert_allclose(pa["pixel_xy"], [280.0, 50.0], atol=1e-6)
        np.testing.assert_allclose(pb["pixel_xy"], [200.0, 50.0], atol=1e-6)

        tri_out = tools.locate(
            method="triangulate",
            snapshot_id="s1",
            observations=[
                {"camera": "a", "pixel": [280, 50]},
                {"camera": "b", "pixel": [200, 50]},
            ],
        )
        self.assertEqual(tri_out.extra["coordinate_order"], "xy")
        geom = tri_out.extra["geometry"]
        self.assertTrue(geom["valid"], geom)
        np.testing.assert_allclose(geom["point_xyz"], world_pt, atol=1e-4)
        np.testing.assert_allclose(geom["reprojected_pixels_xy"][0], [280.0, 50.0], atol=1e-4)
        np.testing.assert_allclose(geom["reprojected_pixels_xy"][1], [200.0, 50.0], atol=1e-4)

        # Out-of-bounds [50, 280] (y=280 >= H=240) MUST raise ValueError citing [0..319, 0..239]
        with self.assertRaisesRegex(ValueError, r"\[0\.\.319, 0\.\.239\]"):
            tools.locate(
                method="triangulate",
                snapshot_id="s1",
                observations=[
                    {"camera": "a", "pixel": [50, 280]},
                    {"camera": "b", "pixel": [200, 50]},
                ],
            )

        # 2. epipolar on 320x240: segment_xy, samples[].pixel, place_tick_labels, draw_guide, hint all [x, y]
        epi_out = tools.locate(
            method="epipolar",
            snapshot_id="s1",
            camera="a",
            point=[280, 50],
            target_camera="b",
        )
        self.assertEqual(epi_out.extra["coordinate_order"], "xy")
        seg_xy = epi_out.extra["segment_xy"]
        self.assertIsNotNone(seg_xy)
        # Horizontal epipolar line at y=50, ending at x=280 in cam b
        self.assertEqual(seg_xy[0][1], 50)
        self.assertEqual(seg_xy[1][1], 50)
        self.assertEqual(seg_xy[1][0], 280)
        self.assertNotIn("[row, col]", epi_out.extra["message"])

        samples = epi_out.extra["samples"]
        self.assertGreaterEqual(len(samples), 2)
        for s in samples:
            self.assertEqual(s["pixel"][1], 50)
            if "point_xyz" in s:
                pt = np.asarray(s["point_xyz"], dtype=float)
                u_b = 160.0 + 200.0 * ((pt[0] - 0.4) / pt[2])
                v_b = 120.0 + 200.0 * (pt[1] / pt[2])
                self.assertLessEqual(float(np.hypot(u_b - s["pixel"][0], v_b - s["pixel"][1])), 1.0)

        # place_tick_labels & draw_guide work cleanly on (320, 240)
        img_target = Image.new("RGB", (320, 240), (255, 255, 255))
        placements = place_tick_labels(samples, seg_xy, img_target.size)
        self.assertEqual(len(placements), len(samples))
        for _sid, _cx, _cy, (x0, y0, x1, y1) in placements:
            self.assertGreaterEqual(x0, 0)
            self.assertGreaterEqual(y0, 0)
            self.assertLessEqual(x1, 320)
            self.assertLessEqual(y1, 240)
        draw_guide(img_target, {"segment_xy": seg_xy, "samples": samples})
        # Cyan epipolar pixel exists at (x=200, y=50)
        self.assertEqual(img_target.getpixel((200, 50)), (0, 255, 255))

        # correspondence_guide on failed triangulate uses segment_xy and [x, y] hint
        fa = CameraFrame(np.zeros((240, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t_a)
        fb = CameraFrame(np.zeros((240, 320, 3), np.uint8), intrinsic_K=k, T_world_from_optical=t_b)
        bad_obs = [{"camera": "a", "pixel": [280, 50]}, {"camera": "b", "pixel": [200, 90]}]
        bad_tri = triangulate([fa, fb], [o["pixel"] for o in bad_obs])
        guide = correspondence_guide([fa, fb], bad_obs, bad_tri)
        self.assertIsNotNone(guide)
        self.assertIn("segment_xy", guide)
        self.assertIn("[x, y]", guide["hint"])
        self.assertNotIn("[row, col]", guide["hint"])

        # 3. pixels on 320x240: [280, 50] valid, [50, 280] rejected, image_size_wh == [320, 240]
        px_out = tools.locate(method="pixels", snapshot_id="s1", camera="a", points=[[280, 50]])
        self.assertEqual(px_out.extra["coordinate_order"], "xy")
        self.assertEqual(px_out.extra["image_size_wh"], [320, 240])
        self.assertIn("Numbered markers follow input [x,y] order.", px_out.extra["message"])
        with Image.open(BytesIO(px_out.images[0].data)) as im_px:
            self.assertEqual(im_px.size, (320, 240))
            # Red outline circle (radius 4) around (280, 50) hits (280, 46)
            self.assertEqual(im_px.getpixel((280, 46)), (255, 0, 0))
        with self.assertRaisesRegex(ValueError, r"\[0\.\.319, 0\.\.239\]"):
            tools.locate(method="pixels", snapshot_id="s1", camera="a", points=[[50, 280]])

        # 4. segment on 320x240: point=[280, 50] -> PointQuery(point=(50, 280)) at SAM3 v2 boundary
        seg_out = tools.locate(method="segment", snapshot_id="s1", camera="a", point=[280, 50])
        self.assertTrue(seg_out.extra["found"])
        self.assertEqual(captured_queries[-1], PointQuery(point=(50, 280)))
        self.assertEqual(seg_out.extra["geometry"]["image_size_wh"], [320, 240])
        # Out-of-bounds point=[50, 280] rejected before hitting SAM3
        with self.assertRaisesRegex(ValueError, r"\[0\.\.319, 0\.\.239\]"):
            tools.locate(method="segment", snapshot_id="s1", camera="a", point=[50, 280])

        # Verify project_mask & mask_geometry_quality directly on 320x240
        mask = np.zeros((240, 320), dtype=bool)
        mask[45:56, 275:286] = True
        depth_frame = CameraFrame(
            np.zeros((240, 320, 3), np.uint8),
            depth_m=np.full((240, 320), 1.0, dtype=np.float32),
            intrinsic_K=k,
            T_world_from_optical=t_a,
        )
        mgeom = project_mask(depth_frame, mask)
        self.assertEqual(mgeom["image_size_wh"], [320, 240])
        np.testing.assert_allclose(mgeom["median_xyz"], [0.6, -0.35, 1.0], atol=0.02)
        mqual = mask_geometry_quality(mgeom)
        self.assertTrue(mqual["valid"])

        # 5. batch triangulate(correspondences=...) -> unique triangulate_p{idx}_{cam} names + aligned image_sizes_wh
        batch_out = tools.locate(
            method="triangulate",
            snapshot_id="s1",
            correspondences=[
                [
                    {"camera": "a", "pixel": [280, 50]},
                    {"camera": "b", "pixel": [200, 50]},
                ],
                [
                    {"camera": "a", "pixel": [240, 120]},
                    {"camera": "b", "pixel": [160, 120]},
                ],
            ],
        )
        expected_names = ["triangulate_p0_a", "triangulate_p0_b", "triangulate_p1_a", "triangulate_p1_b"]
        self.assertEqual([img.name for img in batch_out.images], expected_names)
        self.assertEqual(batch_out.extra["image_cameras"], expected_names)
        projector = ModelPayloadProjector(
            PresentationPolicy(mode="compact", dedup_static_fields=True),
            tool_metadata=default_embodied_tool_metadata(),
        )
        batch_wire = projector.project("bt1", "locate", batch_out).payload
        self.assertEqual(batch_wire["image_cameras"], expected_names)
        self.assertEqual(
            batch_wire["image_sizes_wh"],
            {name: [320, 240] for name in expected_names},
        )


class PerceptionSchemaAndToolDescriptionTests(unittest.TestCase):
    def test_p0_4_p0_5_p0_7_and_mechanism_a2_dynamic_bounds(self) -> None:
        specs = tool_specs(
            ["agentview", "wrist"],
            segmentation_enabled=True,
            depth_cameras=["agentview"],
            calibrated_cameras=["agentview", "wrist"],
            allowed_locate_methods=["triangulate", "epipolar", "project", "pixels", "segment"],
            crop_zoom_enabled=True,
            camera_image_sizes_hw={"agentview": (240, 320), "wrist": (180, 240)},
        )
        by_name = {s.name: s for s in specs}

        # P0-4 + P1: locate.snapshot_id has no default (never says "defaults to");
        # only optional in JSON schema when triangulate is enabled (per-observation snapshot_id).
        locate_spec = by_name["locate"]
        snap_desc = locate_spec.input_schema["properties"]["snapshot_id"]["description"]
        self.assertIn("Required", snap_desc)
        self.assertNotIn("defaults to", snap_desc.lower())
        self.assertEqual(locate_spec.input_schema.get("required", []), ["method"])
        non_tri_specs = {
            s.name: s
            for s in tool_specs(
                ["agentview", "wrist"],
                segmentation_enabled=True,
                depth_cameras=["agentview"],
                calibrated_cameras=["agentview", "wrist"],
                allowed_locate_methods=["epipolar", "project", "pixels", "segment"],
                crop_zoom_enabled=True,
            )
        }
        self.assertIn("snapshot_id", non_tri_specs["locate"].input_schema.get("required", []))

        # P0-5: crop_zoom warns absolute pixels, never 0..1000, image_sizes_wh, 8x8 px, x=/y=
        cz_spec = by_name["crop_zoom"]
        self.assertIn("box_xyxy", cz_spec.description)
        self.assertIn("never 0..1000", cz_spec.description)
        self.assertIn("image_sizes_wh", cz_spec.description)
        self.assertIn("8x8", cz_spec.description)
        self.assertIn("x=/y=", cz_spec.description)
        self.assertNotIn("[row, col]", cz_spec.description)

        # P0-7: epipolar reminds exact arg names (not anchor_camera / anchor_pixel)
        self.assertIn("camera (not anchor_camera)", locate_spec.description)
        self.assertIn("point=[x,y] (not anchor_pixel)", locate_spec.description)
        self.assertNotIn("[row, col]", locate_spec.description)

        # Mechanism A.2: dynamic camera bounds printed in WxH (never swapped HxW!)
        self.assertIn("agentview: [0..320, 0..240]", cz_spec.description)
        self.assertIn("wrist: [0..240, 0..180]", cz_spec.description)
        self.assertNotIn("240x320", cz_spec.description)
        self.assertIn("agentview=320x240", locate_spec.description)
        self.assertIn("wrist=240x180", locate_spec.description)
        self.assertNotIn("240x320", locate_spec.description)

        # SceneTools picks up EffectiveCapabilities.camera_image_sizes_hw automatically
        ep, _, _, _, _ = _make_non_square_stereo_episode(width=320, height=240)
        ep._effective_capabilities = EffectiveCapabilities(
            cameras=("a", "b"),
            camera_image_sizes_hw={"a": (240, 320), "b": (240, 320)},
            calibrated_cameras=("a", "b"),
            has_calibration=True,
            has_intrinsics=True,
            has_extrinsics=True,
        )
        scene_tools = SceneTools(ep, crop_zoom_enabled=True)
        live_specs = {t.name: t.spec for t in scene_tools.get_tools()}
        self.assertIn("[0..320, 0..240]", live_specs["crop_zoom"]["description"])
        self.assertIn("320x240 px (x in 0..319, y in 0..239)", live_specs["locate"]["description"])


class ProjectionWaitForToolsAndPruningTests(unittest.TestCase):
    def test_all_image_bearing_tools_inject_monomorphic_image_sizes_wh_and_disambiguate(self) -> None:
        png_320x240 = _encode_img(320, 240, "PNG")
        png_160x120 = _encode_img(160, 120, "PNG")
        meta = default_embodied_tool_metadata()
        projector = ModelPayloadProjector(
            PresentationPolicy(mode="compact", dedup_static_fields=True),
            tool_metadata=meta,
        )

        # All image-bearing tools emit monomorphic image_sizes_wh and no bare image_size
        tool_cases = [
            (
                "capture_scene",
                ToolOutput(
                    extra={
                        "snapshot_id": "1" * 64,
                        "state_version": 1,
                        "state": {"state_version": 1, "ended": False, "arms": {}},
                        "camera_calibration": {"agentview": {"image_size_wh": [320, 240]}},
                        "image_cameras": ["agentview"],
                    },
                    images=[ImageAttachment(png_320x240, name="agentview")],
                ),
                {"agentview": [320, 240]},
            ),
            (
                "move",
                ToolOutput(
                    extra={
                        "snapshot_id": "2" * 64,
                        "state_version": 2,
                        "state": {"state_version": 2, "ended": False, "arms": {}},
                        "feedback": {"pose_reached": True, "arms": {}},
                        "image_cameras": ["agentview"],
                    },
                    images=[ImageAttachment(png_320x240, name="agentview")],
                ),
                {"agentview": [320, 240]},
            ),
            (
                "grasp",
                ToolOutput(
                    extra={"snapshot_id": "3" * 64, "state_version": 3, "image_cameras": ["wrist"]},
                    images=[ImageAttachment(png_160x120, name="wrist")],
                ),
                {"wrist": [160, 120]},
            ),
            (
                "release",
                ToolOutput(
                    extra={"snapshot_id": "4" * 64, "state_version": 4, "image_cameras": ["wrist"]},
                    images=[ImageAttachment(png_160x120, name="wrist")],
                ),
                {"wrist": [160, 120]},
            ),
            (
                "crop_zoom",
                ToolOutput(
                    extra={
                        "snapshot_id": "5" * 64,
                        "state_version": 5,
                        "source_image_size_wh": [320, 240],
                        "zoomed_image_size_wh": [160, 120],
                        "crop_box_xyxy": [0, 0, 80, 60],
                        "image_cameras": ["crop_zoom_agentview"],
                    },
                    images=[ImageAttachment(png_160x120, name="crop_zoom_agentview")],
                ),
                {"crop_zoom_agentview": [160, 120]},
            ),
            (
                "locate",
                ToolOutput(
                    extra={"snapshot_id": "6" * 64, "method": "pixels", "image_cameras": ["pixels_agentview"]},
                    images=[ImageAttachment(png_320x240, name="pixels_agentview")],
                ),
                {"pixels_agentview": [320, 240]},
            ),
            (
                "view_env_state",
                ToolOutput(
                    extra={"snapshot_id": "7" * 64, "state_version": 7, "image_cameras": ["agentview"]},
                    images=[ImageAttachment(png_320x240, name="agentview")],
                ),
                {"agentview": [320, 240]},
            ),
        ]
        for idx, (tool_name, raw_out, expected_sizes) in enumerate(tool_cases):
            with self.subTest(tool=tool_name):
                wire = projector.project(f"call_{idx}", tool_name, raw_out).payload
                self.assertEqual(wire["image_sizes_wh"], expected_sizes)
                self.assertNotIn("image_size", wire)

        # Duplicate & empty attachment names are disambiguated in sync with image_cameras
        dup_payload: dict[str, Any] = {"image_cameras": ["cam", "cam", ""]}
        dup_images = [
            ImageAttachment(png_320x240, name="cam"),
            ImageAttachment(png_160x120, name="cam"),
            ImageAttachment(png_320x240, name=""),
        ]
        names = inject_image_sizes_wh(dup_payload, dup_images)
        self.assertEqual(names, ("cam_0", "cam_1", "image_2"))
        self.assertEqual(dup_payload["image_cameras"], ["cam_0", "cam_1", "image_2"])
        self.assertEqual(
            dup_payload["image_sizes_wh"],
            {"cam_0": [320, 240], "cam_1": [160, 120], "image_2": [320, 240]},
        )

        # encode_call_result fallback (projector=None) also injects image_sizes_wh in a single JSON text block
        fallback_res = encode_call_result(
            ExecutionResult(
                status="completed",
                output=ToolOutput(
                    extra={"snapshot_id": "s1", "image_cameras": ["agentview"]},
                    images=[ImageAttachment(png_320x240, name="agentview")],
                ),
            ),
            projector=None,
            tool_name="capture_scene",
        )
        text_blocks = [b for b in fallback_res["content"] if b.get("type") == "text"]
        self.assertEqual(len(text_blocks), 1)
        fallback_json = json.loads(text_blocks[0]["text"])
        self.assertEqual(fallback_json["image_sizes_wh"], {"agentview": [320, 240]})

    def test_wait_for_tools_preserves_subjob_image_sizes_wh_without_outer_collision(self) -> None:
        png_a = _encode_img(320, 240, "PNG")
        png_b = _encode_img(160, 120, "PNG")
        meta = dict(default_embodied_tool_metadata())
        meta["wait_for_tools"] = ToolMetadata(
            tags=frozenset({"aggregates_projected_outputs"}),
        )
        projector = ModelPayloadProjector(
            PresentationPolicy(mode="compact", dedup_static_fields=True),
            tool_metadata=meta,
        )
        sub1 = projector.project(
            "sub1",
            "capture_scene",
            ToolOutput(extra={"snapshot_id": "1" * 64, "image_cameras": ["agentview"]}, images=[ImageAttachment(png_a, name="agentview")]),
        )
        sub2 = projector.project(
            "sub2",
            "crop_zoom",
            ToolOutput(extra={"snapshot_id": "1" * 64, "image_cameras": ["agentview"]}, images=[ImageAttachment(png_b, name="agentview")]),
        )
        agg_out = ToolOutput(
            extra={
                "results": [
                    {"job_id": "j1", "tool_name": "capture_scene", "output": sub1.payload},
                    {"job_id": "j2", "tool_name": "crop_zoom", "output": sub2.payload},
                ]
            },
            images=[ImageAttachment(png_a, name="agentview"), ImageAttachment(png_b, name="agentview")],
        )
        wire = projector.project("w1", "wait_for_tools", agg_out).payload
        # Outer wait_for_tools does NOT overwrite/collide into an outer image_sizes_wh
        self.assertNotIn("image_sizes_wh", wire)
        self.assertEqual(wire["results"][0]["output"]["image_sizes_wh"], {"agentview": [320, 240]})
        self.assertEqual(wire["results"][1]["output"]["image_sizes_wh"], {"agentview": [160, 120]})

    def test_wait_for_tools_without_projector_injects_subjob_image_sizes_wh(self) -> None:
        png_a = _encode_img(320, 240, "PNG")
        png_b = _encode_img(160, 120, "PNG")
        registry = JobRegistry()
        j1 = registry.create("capture_scene", {}, "episode")
        registry.complete(
            j1.job_id,
            ToolOutput(
                extra={"snapshot_id": "s1", "image_cameras": ["agentview"]},
                images=[ImageAttachment(png_a, name="agentview")],
            ),
        )
        j2 = registry.create("crop_zoom", {}, "perception")
        registry.complete(
            j2.job_id,
            ToolOutput(
                extra={"snapshot_id": "s1", "image_cameras": ["crop_zoom_agentview"]},
                images=[ImageAttachment(png_b, name="crop_zoom_agentview")],
            ),
        )
        job_tools = JobTools(registry, Mock(), projector=None)
        wait_res = job_tools.wait_for_tools([j1.job_id, j2.job_id])
        assert wait_res.output is not None
        self.assertTrue(wait_res.output.success)
        self.assertNotIn("image_sizes_wh", wait_res.output.extra)
        self.assertEqual(
            wait_res.output.extra["results"][0]["output"]["image_sizes_wh"],
            {"agentview": [320, 240]},
        )
        self.assertEqual(
            wait_res.output.extra["results"][1]["output"]["image_sizes_wh"],
            {"crop_zoom_agentview": [160, 120]},
        )

    def test_native_pruning_preserves_image_sizes_wh(self) -> None:
        png_b64 = base64.b64encode(_encode_img(320, 240, "PNG")).decode("ascii")
        payload = {
            "snapshot_id": "s1",
            "image_cameras": ["agentview"],
            "image_sizes_wh": {"agentview": [320, 240]},
        }
        output_parts = [
            {"type": "input_text", "text": json.dumps(payload)},
            {"type": "input_image", "image_url": f"data:image/png;base64,{png_b64}"},
        ]
        pruned, did_omit, retained, omitted = _prune_output_images(
            output_parts,
            eid="r1.1",
            remaining_tail_keys=Counter(),
            image_hash_cache=None,
        )
        self.assertTrue(did_omit)
        self.assertEqual((retained, omitted), (0, 1))
        pruned_texts = [p["text"] for p in pruned if isinstance(p.get("text"), str)]
        preserved_json, _ = extract_tool_output_json(pruned_texts)
        self.assertEqual(preserved_json["image_sizes_wh"], {"agentview": [320, 240]})
        self.assertTrue(any("[image omitted: r1.1 s1 agentview]" in t for t in pruned_texts))


class GroundingSubloopAndSnapToolsNonSquareTests(unittest.TestCase):
    def test_grounding_subloop_initial_user_content_formats_320x240_wh(self) -> None:
        png = _encode_img(320, 240, "PNG")
        manifest = {
            "snapshot_id": "1" * 64,
            "state_version": 3,
            "cameras": {
                "agentview": {"image_size": [240, 320]},  # internal [H, W]
                "wrist": {"image_size": [180, 240]},
            },
        }
        content = _build_initial_user_content(
            desc="red mug handle",
            resolved_sid="1" * 64,
            manifest=manifest,
            calibrated_cameras=["agentview", "wrist"],
            init_images=[
                ImageAttachment(png, name="agentview"),
                ImageAttachment(_encode_img(240, 180, "PNG"), name="wrist"),
            ],
            anchor_hint=None,
            effective_max_turns=6,
        )
        header_text = content[0]["text"]
        self.assertIn("- agentview: 320x240 px (x in 0..319, y in 0..239)", header_text)
        self.assertIn("- wrist: 240x180 px (x in 0..239, y in 0..179)", header_text)
        self.assertNotIn("240x320", header_text)
        # Image headers annotate image_size_wh
        all_texts = [c["text"] for c in content if c.get("type") == "input_text"]
        self.assertTrue(any("image_size_wh: 320x240 px" in t for t in all_texts))
        self.assertTrue(any("image_size_wh: 240x180 px" in t for t in all_texts))

    def test_grounding_subloop_encode_tool_output_parts_injects_image_sizes_wh_on_320x240_overlay(self) -> None:
        overlay_png = _encode_img(320, 240, "PNG", (220, 230, 240))
        raw_payload = {
            "snapshot_id": "s1",
            "method": "epipolar",
            "coordinate_order": "xy",
            "image_cameras": ["epipolar_b"],
        }
        parts = _encode_tool_output_parts(
            raw_payload,
            [ImageAttachment(overlay_png, name="epipolar_b")],
        )
        # Does not mutate caller's payload dict
        self.assertNotIn("image_sizes_wh", raw_payload)
        serialized = json.loads(parts[0]["text"])
        self.assertEqual(serialized["image_sizes_wh"], {"epipolar_b": [320, 240]})
        self.assertEqual(parts[1]["text"], "[Image: epipolar_b (image_size_wh: 320x240 px)]")
        self.assertEqual(parts[2]["type"], "input_image")

    def test_snap_tools_320x240_crops_and_ray_xy(self) -> None:
        raw_script = (
            importlib.resources.files("pi_rua.resources")
            .joinpath("scratch", "snap_tools.py")
            .read_bytes()
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            scratch = tmp_dir / "scratch"
            scratch.mkdir()
            script = scratch / "snap_tools.py"
            script.write_bytes(raw_script)

            img_path = tmp_dir / "cam_320x240.png"
            img_path.write_bytes(_encode_img(320, 240, "PNG", (90, 110, 130)))

            # Camera looking straight down (+Z_opt = -Z_world) from (0, 0, 1.0)
            k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            t = np.eye(4, dtype=np.float64)
            t[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
            t[:3, 3] = [0.0, 0.0, 1.0]

            # World point (0.6, 0.35, 0.0) -> cam opt (0.6, -0.35, 1.0) -> x=280, y=50
            snap_path = scratch / "latest_snapshot.json"
            snap_path.write_text(
                json.dumps(
                    {
                        "snapshot_id": "s1",
                        "state_version": 1,
                        "image_cameras": ["agentview"],
                        "camera_calibration": {
                            "agentview": {
                                "image_size_wh": [320, 240],
                                "image_path": str(img_path),
                                "intrinsic_K": k.tolist(),
                                "T_world_from_optical": t.tolist(),
                            }
                        },
                    }
                )
            )

            def _run(args: list[str]) -> tuple[int, dict[str, Any]]:
                proc = subprocess.run(
                    [sys.executable, str(script), *args],
                    cwd=str(tmp_dir),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                return proc.returncode, json.loads(proc.stdout)

            code, info = _run(["info"])
            self.assertEqual(code, 0, msg=info)
            self.assertEqual(info["cameras"]["agentview"]["image_size_wh"], [320, 240])

            # sheet with non-square crop [x0=200, y0=20, x1=310, y1=120] and --xyz 0.6,0.35,0.0 -> xy=[280.0, 50.0]
            out_png = scratch / "sheet_320x240.png"
            code, sheet = _run(
                [
                    "sheet",
                    "--crops",
                    "agentview:200,20,310,120",
                    "--xyz",
                    "pt:0.6,0.35,0.0",
                    "--out",
                    str(out_png),
                ]
            )
            self.assertEqual(code, 0, msg=sheet)
            self.assertEqual(sheet["panels"][0]["crop_xyxy"], [200, 20, 310, 120])
            pt_proj = sheet["projections"]["agentview"]["points"]["pt"]
            self.assertEqual(pt_proj["xy"], [280.0, 50.0])
            self.assertTrue(pt_proj["in_bounds"] and pt_proj["in_crop"])

            # ray cam:280,50 --z 0.0 -> recovers [0.6, 0.35, 0.0]
            code, ray = _run(["ray", "agentview:280,50", "--z", "0.0"])
            self.assertEqual(code, 0, msg=ray)
            self.assertTrue(ray["in_front"])
            self.assertEqual(ray["pixel_xy"], [280.0, 50.0])
            np.testing.assert_allclose(ray["point_xyz"], [0.6, 0.35, 0.0], atol=1e-4)

            # Swapped ray cam:50,280 (y=280 >= H=240) and exact upper-bound x=320 / y=240 MUST fail
            for bad_spec in ("agentview:50,280", "agentview:320,50", "agentview:50,240"):
                code, bad_ray = _run(["ray", bad_spec, "--z", "0.0"])
                self.assertEqual(code, 1, msg=bad_spec)
                self.assertFalse(bad_ray["ok"], msg=bad_spec)


def _write_minimal_pi_agent_session(
    session_dir: Path,
    *,
    coord_convention: str | None = None,
    write_session_resolved_harness: bool = True,
) -> Path:
    """Create a minimal wire-complete pi_agent session with NO legacy coordinate marker strings."""
    session_dir.mkdir(parents=True, exist_ok=True)
    img_path = session_dir / "images" / "obs_1.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(_encode_img(320, 240, "PNG", (80, 120, 160)))

    if write_session_resolved_harness:
        if coord_convention is not None:
            (session_dir / "resolved_harness.json").write_text(
                json.dumps({"coord_convention": coord_convention}),
                encoding="utf-8",
            )
        else:
            (session_dir / "resolved_harness.json").write_text(json.dumps({}), encoding="utf-8")

    tools = [
        {
            "type": "function",
            "name": "capture_scene",
            "description": "Capture scene observation.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }
    ]
    req1 = {
        "model": "qwen3.8-flash",
        "instructions": "You are a robot planner.",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Inspect the scene."}],
            }
        ],
        "tools": tools,
    }
    resp1 = {
        "id": "resp_1",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Capture scene."}]},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "capture_scene",
                "arguments": "{}",
            },
        ],
        "usage": {"input_tokens": 50, "output_tokens": 15, "total_tokens": 65},
    }
    # Intentionally neutral observation text: NO "image_size": / "coordinate_order": "row_col" markers!
    req2 = {
        "model": "qwen3.8-flash",
        "instructions": "You are a robot planner.",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Inspect the scene."}],
            },
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Capture scene."}]},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "capture_scene",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s1"})},
                    {
                        "type": "input_image",
                        "image_url": {"$pi_rua_image": "images/obs_1.png", "media_type": "image/png"},
                    },
                ],
            },
        ],
        "tools": tools,
    }
    resp2 = {
        "id": "resp_2",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done."}],
            }
        ],
        "usage": {"input_tokens": 80, "output_tokens": 10, "total_tokens": 90},
    }

    for idx, (req, resp) in enumerate(((req1, resp1), (req2, resp2)), start=1):
        ex_dir = session_dir / "pi_agent_responses" / f"exchange_{idx:04d}"
        ex_dir.mkdir(parents=True, exist_ok=True)
        (ex_dir / "request.training.json.gz").write_bytes(gzip.compress(json.dumps(req).encode("utf-8")))
        (ex_dir / "response.training.body.gz").write_bytes(gzip.compress(json.dumps(resp).encode("utf-8")))
        (ex_dir / "meta.json").write_text(
            json.dumps({"index": idx, "model": "qwen3.8-flash", "status": 200, "complete": True}),
            encoding="utf-8",
        )

    (session_dir / ".pi_agent").mkdir(parents=True, exist_ok=True)
    (session_dir / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "SessionStart", "agent_backend": "pi_agent", "model": "qwen3.8-flash"}),
                json.dumps({"type": "ToolCall", "call_id": "call_1", "tool_name": "capture_scene", "timestamp": 1.0}),
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "call_1",
                        "tool_name": "capture_scene",
                        "arguments": {},
                        "success": True,
                        "output": {"call_ok": True, "snapshot_id": "s1"},
                        "images": [{"camera": "agentview", "path": "images/obs_1.png"}],
                        "timestamp": 1.2,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (session_dir / "result.json").write_text(
        json.dumps({"task": "task_a", "accepted": True, "task_success": True, "steps": 2, "elapsed_s": 1.5}),
        encoding="utf-8",
    )
    (session_dir / "native_outcome.json").write_text(
        json.dumps({"task_success": True, "native_steps": 2}),
        encoding="utf-8",
    )
    return session_dir


class CoordConventionIngestAndSftGateTests(unittest.TestCase):
    @staticmethod
    def _load_sft_module():
        script_path = REPO_ROOT / "projects" / "sft" / "scripts" / "build_sft_parquet_from_hdfs.py"
        spec = importlib.util.spec_from_file_location("build_sft_parquet_from_hdfs", script_path)
        assert spec is not None and spec.loader is not None
        sft_mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = sft_mod
        spec.loader.exec_module(sft_mod)
        return sft_mod

    def test_traj_store_extract_coord_convention_and_sft_hard_gate(self) -> None:
        # Import traj_store discovery helper
        traj_store_root = REPO_ROOT / "tools" / "traj_store"
        if str(traj_store_root) not in sys.path:
            sys.path.insert(0, str(traj_store_root))
        from traj_store.ingest.stages.discovery import (
            load_session_artifacts,
            resolve_episode_identity_and_meta,
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_1"
            sdir = run_dir / "sessions" / "ep_001"
            sdir.mkdir(parents=True)
            (run_dir / "resolved_harness.json").write_text(
                json.dumps({"coord_convention": "xy_abs_wh"}),
                encoding="utf-8",
            )
            artifacts = load_session_artifacts(sdir)
            meta = resolve_episode_identity_and_meta(artifacts, default_backend="pi_agent")
            self.assertEqual(meta["coord_convention"], "xy_abs_wh")

            # Unmarked legacy resolved_harness.json without coord_convention MUST resolve to "unknown" (never "xy_abs_wh")
            (run_dir / "resolved_harness.json").write_text(json.dumps({}), encoding="utf-8")
            artifacts_default = load_session_artifacts(sdir)
            meta_default = resolve_episode_identity_and_meta(artifacts_default, default_backend="pi_agent")
            self.assertEqual(meta_default["coord_convention"], "unknown")

        # Load SFT exporter script module and verify hard gate
        sft_mod = self._load_sft_module()

        # Matching explicit xy_abs_wh passes
        traj_new = {"extra": {"coord_convention": "xy_abs_wh"}}
        self.assertEqual(sft_mod.detect_episode_coord_convention(traj_new), ("xy_abs_wh", "explicit"))
        self.assertEqual(
            sft_mod.verify_episode_coord_convention(traj_new, expected="xy_abs_wh", episode_key="ep1")[0],
            "xy_abs_wh",
        )

        # Missing or "unknown" coord_convention (even with no legacy wire strings) MUST be REJECTED for xy_abs_wh
        for label, traj_unmarked in (
            ("missing", {"extra": {}}),
            ("unknown", {"extra": {"coord_convention": "unknown"}}),
        ):
            with self.subTest(case=label):
                self.assertEqual(sft_mod.detect_episode_coord_convention(traj_unmarked)[0], "unknown")
                with self.assertRaisesRegex(ValueError, "coord_convention mismatch"):
                    sft_mod.verify_episode_coord_convention(
                        traj_unmarked, expected="xy_abs_wh", episode_key=f"ep_{label}"
                    )
                # Explicit --coord-convention legacy_row_col accepts pre-provenance unmarked episodes
                sft_mod.verify_episode_coord_convention(
                    traj_unmarked, expected="legacy_row_col", episode_key=f"ep_{label}"
                )

        # Heuristic xy wire marker WITHOUT explicit coord_convention provenance is still rejected for xy_abs_wh
        traj_unproven = {
            "extra": {"coord_convention": "unknown"},
            "steps": [{"observation": {"results": [{"content": '{"image_sizes_wh": {"a": [320, 240]}}'}]}}],
        }
        with self.assertRaisesRegex(ValueError, "coord_convention mismatch"):
            sft_mod.verify_episode_coord_convention(traj_unproven, expected="xy_abs_wh", episode_key="ep_unproven")

        # Explicit --coord-convention legacy_row_col rejects xy_abs_wh
        with self.assertRaisesRegex(ValueError, "coord_convention mismatch"):
            sft_mod.verify_episode_coord_convention(traj_new, expected="legacy_row_col", episode_key="ep_new")

    def test_e2e_ingest_to_sft_export_rejects_unmarked_legacy_and_leaves_zero_orphaned_shards(self) -> None:
        traj_store_root = REPO_ROOT / "tools" / "traj_store"
        if str(traj_store_root) not in sys.path:
            sys.path.insert(0, str(traj_store_root))
        from traj_store import ParquetStore, ingest_session

        sft_mod = self._load_sft_module()

        class _FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False):
                return SimpleNamespace(ids=text.split() or ["x"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Ep 1: verified xy_abs_wh; Ep 2: unmarked legacy run with NO literal legacy marker strings
            s1 = _write_minimal_pi_agent_session(tmp_dir / "ep_001", coord_convention="xy_abs_wh")
            s2 = _write_minimal_pi_agent_session(tmp_dir / "ep_002", coord_convention=None)

            rec1 = ingest_session(s1, run_meta={"run_id": "run_mix", "episode_id": "ep_001", "benchmark": "libero"})
            rec2 = ingest_session(s2, run_meta={"run_id": "run_mix", "episode_id": "ep_002", "benchmark": "libero"})
            self.assertEqual(rec1.trajectory["extra"]["coord_convention"], "xy_abs_wh")
            self.assertEqual(rec2.trajectory["extra"]["coord_convention"], "unknown")

            pq_dir = tmp_dir / "parquet_store"
            store = ParquetStore(pq_dir)
            store.write_episode(rec1)
            store.write_episode(rec2)

            fake_tok = tmp_dir / "tokenizer.json"
            fake_tok.write_text("{}", encoding="utf-8")
            out_dir = tmp_dir / "sft_out"

            test_source = sft_mod.SourceSpec(
                source_run="test_mix_run",
                benchmark="libero",
                teacher_model="qwen3.8-flash",
                backend="pi_agent",
                tool_regime="crop",
                locate_enabled=True,
                crop_zoom=True,
                store_dir=str(pq_dir),
            )

            with (
                patch.object(sft_mod, "DEFAULT_SOURCES", (test_source,)),
                patch.object(sft_mod, "_load_hf_tokenizer", return_value=_FakeTokenizer()),
            ):
                # target-shard-mb=0 forces shard 0 to flush after ep_001 BEFORE ep_002 fails the gate!
                with self.assertRaisesRegex(RuntimeError, "Hard coord_convention gate failed"):
                    sft_mod.main(
                        [
                            "--output-dir",
                            str(out_dir),
                            "--tokenizer-json",
                            str(fake_tok),
                            "--workers",
                            "1",
                            "--target-shard-mb",
                            "0",
                            "--coord-convention",
                            "xy_abs_wh",
                        ]
                    )

                # Late gate failure MUST leave zero orphaned parquet shards in final data/
                data_dir = out_dir / "data"
                self.assertEqual(list(data_dir.glob("*.parquet")) if data_dir.exists() else [], [])

                # Subsequent clean retry on the exact same output_dir (ep_001 only) succeeds cleanly!
                rc = sft_mod.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--tokenizer-json",
                        str(fake_tok),
                        "--workers",
                        "1",
                        "--max-per-source",
                        "1",
                        "--coord-convention",
                        "xy_abs_wh",
                    ]
                )
                self.assertEqual(rc, 0)
                published = sorted(p.name for p in data_dir.glob("*.parquet"))
                self.assertEqual(published, ["train-00000-of-00001.parquet"])

    def test_discover_run_sessions_5_level_coord_convention_provenance_and_audit(self) -> None:
        traj_store_root = REPO_ROOT / "tools" / "traj_store"
        if str(traj_store_root) not in sys.path:
            sys.path.insert(0, str(traj_store_root))
        from traj_store.ingest.stages.discovery import _extract_coord_convention

        from pi_rua.core.resolver import resolve_harness
        from pi_rua.runtime.artifacts.assets import freeze_assets
        from pi_rua.runtime.audit import _write_effective_audit_artifacts
        from pi_rua.runtime.context.prompt import Prompt
        from traj_store import discover_run_sessions, ingest_session

        sft_mod = self._load_sft_module()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            def _make_5_level_run(
                name: str,
                *,
                resolved_harness_payload: dict[str, Any],
                write_effective_harness_via_audit: bool = False,
                legacy_effective_harness: bool = False,
            ) -> tuple[Path, Path]:
                run_dir = tmp_dir / name
                att_dir = run_dir / "episodes" / "ep_001" / "attempt_001"
                sess_dir = att_dir / "runs" / "session_001"
                _write_minimal_pi_agent_session(
                    sess_dir,
                    coord_convention=None,
                    write_session_resolved_harness=False,
                )
                (att_dir / "archive_commit.json").write_text(
                    json.dumps({"outputs": {"raw": {"state": "committed", "artifact_dir": "."}}}),
                    encoding="utf-8",
                )
                (run_dir / "resolved_harness.json").write_text(
                    json.dumps(resolved_harness_payload),
                    encoding="utf-8",
                )
                if write_effective_harness_via_audit:
                    resolved = resolve_harness(
                        {
                            "schema_version": 2,
                            "name": "audit_xy_test",
                            "sensors": {"cameras": ["agentview", "wrist"], "image_size": 320},
                            "skills": {"enabled": False},
                            "telemetry": {"strict_startup_audit": False},
                        },
                        model={"model": "qwen3.8-flash"},
                    )
                    bundle = freeze_assets(resolved, workspace_root=REPO_ROOT, run_dir=run_dir / "_bundle")
                    fake_session = SimpleNamespace(
                        episode=SimpleNamespace(_effective_capabilities=EffectiveCapabilities(), _skill_catalog=None),
                        tool_providers=(),
                    )
                    _write_effective_audit_artifacts(
                        harness_bundle=bundle,
                        session=fake_session,
                        session_dir=sess_dir,
                        final_schemas=[],
                        assembled_prompt=Prompt(user="task", system="sys"),
                        allow_storage_access=False,
                    )
                elif legacy_effective_harness:
                    (sess_dir / "effective_harness.json").write_text(
                        json.dumps({"bundle_format_version": 1, "resolved_harness_sha256": "0" * 64}),
                        encoding="utf-8",
                    )
                return run_dir, sess_dir

            # (a1) New xy_abs_wh bundle with resolved_harness.json at <run_dir> (5 levels above <session>)
            run_rh, sess_rh = _make_5_level_run(
                "run_xy_resolved",
                resolved_harness_payload={
                    "bundle_format_version": 1,
                    "harness_sha256": "a" * 64,
                    "resolved": {"schema_version": 2, "coord_convention": "xy_abs_wh"},
                },
            )
            discovered_rh = discover_run_sessions(run_rh)
            self.assertEqual(len(discovered_rh), 1)
            self.assertEqual(discovered_rh[0].session_dir, sess_rh)
            self.assertEqual(discovered_rh[0].run_meta.get("coord_convention"), "xy_abs_wh")
            rec_rh = ingest_session(discovered_rh[0].session_dir, run_meta=discovered_rh[0].run_meta)
            self.assertEqual(rec_rh.trajectory["extra"]["coord_convention"], "xy_abs_wh")
            self.assertEqual(
                sft_mod.verify_episode_coord_convention(
                    rec_rh.trajectory, expected="xy_abs_wh", episode_key="ep_rh"
                )[0],
                "xy_abs_wh",
            )
            # Even if run_meta only supplies run_dir (without pre-forwarded coord_convention), discovery resolves it
            self.assertEqual(
                _extract_coord_convention(sess_rh, {"run_dir": str(run_rh)}, {}),
                "xy_abs_wh",
            )
            # Invalid run_dir paths are ignored cleanly without raising
            self.assertEqual(
                _extract_coord_convention(sess_rh, {"run_dir": "\x00invalid/path"}, {}),
                "unknown",
            )

            # (a2) New xy_abs_wh effective_harness.json written by _write_effective_audit_artifacts in <session>
            run_eff, sess_eff = _make_5_level_run(
                "run_xy_effective",
                resolved_harness_payload={"bundle_format_version": 1, "resolved": {"schema_version": 2}},
                write_effective_harness_via_audit=True,
            )
            eff_json = json.loads((sess_eff / "effective_harness.json").read_text(encoding="utf-8"))
            self.assertEqual(eff_json["coord_convention"], "xy_abs_wh")
            discovered_eff = discover_run_sessions(run_eff)
            self.assertEqual(len(discovered_eff), 1)
            self.assertNotIn("coord_convention", discovered_eff[0].run_meta)
            rec_eff = ingest_session(discovered_eff[0].session_dir, run_meta=discovered_eff[0].run_meta)
            self.assertEqual(rec_eff.trajectory["extra"]["coord_convention"], "xy_abs_wh")
            self.assertEqual(
                sft_mod.verify_episode_coord_convention(
                    rec_eff.trajectory, expected="xy_abs_wh", episode_key="ep_eff"
                )[0],
                "xy_abs_wh",
            )

            # (b) Unmarked legacy bundle at <run_dir> (no coord_convention in resolved_harness or effective_harness)
            run_leg, _ = _make_5_level_run(
                "run_legacy_unmarked",
                resolved_harness_payload={"bundle_format_version": 1, "resolved": {"schema_version": 2}},
                legacy_effective_harness=True,
            )
            discovered_leg = discover_run_sessions(run_leg)
            self.assertEqual(len(discovered_leg), 1)
            self.assertNotIn("coord_convention", discovered_leg[0].run_meta)
            rec_leg = ingest_session(discovered_leg[0].session_dir, run_meta=discovered_leg[0].run_meta)
            self.assertEqual(rec_leg.trajectory["extra"]["coord_convention"], "unknown")
            with self.assertRaisesRegex(ValueError, "coord_convention mismatch"):
                sft_mod.verify_episode_coord_convention(
                    rec_leg.trajectory, expected="xy_abs_wh", episode_key="ep_leg"
                )

    def test_sft_atomic_staging_mid_publish_rollback_and_clean_retry(self) -> None:
        traj_store_root = REPO_ROOT / "tools" / "traj_store"
        if str(traj_store_root) not in sys.path:
            sys.path.insert(0, str(traj_store_root))
        from traj_store import ParquetStore, ingest_session

        sft_mod = self._load_sft_module()

        class _FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False):
                return SimpleNamespace(ids=text.split() or ["x"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            s1 = _write_minimal_pi_agent_session(tmp_dir / "ep_001", coord_convention="xy_abs_wh")
            s2 = _write_minimal_pi_agent_session(tmp_dir / "ep_002", coord_convention="xy_abs_wh")

            rec1 = ingest_session(s1, run_meta={"run_id": "run_ok", "episode_id": "ep_001", "benchmark": "libero"})
            rec2 = ingest_session(s2, run_meta={"run_id": "run_ok", "episode_id": "ep_002", "benchmark": "libero"})

            pq_dir = tmp_dir / "parquet_store"
            store = ParquetStore(pq_dir)
            store.write_episode(rec1)
            store.write_episode(rec2)

            fake_tok = tmp_dir / "tokenizer.json"
            fake_tok.write_text("{}", encoding="utf-8")
            out_dir = tmp_dir / "sft_atomic_out"

            test_source = sft_mod.SourceSpec(
                source_run="test_ok_run",
                benchmark="libero",
                teacher_model="qwen3.8-flash",
                backend="pi_agent",
                tool_regime="crop",
                locate_enabled=True,
                crop_zoom=True,
                store_dir=str(pq_dir),
            )

            real_replace = sft_mod.os.replace
            replace_calls: list[tuple[Path, Path]] = []

            def _fail_second_replace(src: Any, dst: Any) -> None:
                src_p, dst_p = Path(src), Path(dst)
                replace_calls.append((src_p, dst_p))
                # Confirm staged shard lives inside output_dir (same filesystem, not /tmp)
                self.assertEqual(src_p.parent.parent, out_dir)
                self.assertTrue(src_p.parent.name.startswith(".staging_"))
                if len(replace_calls) == 2:
                    raise OSError("simulated mid-publish I/O failure")
                real_replace(src, dst)

            with (
                patch.object(sft_mod, "DEFAULT_SOURCES", (test_source,)),
                patch.object(sft_mod, "_load_hf_tokenizer", return_value=_FakeTokenizer()),
            ):
                with (
                    patch.object(sft_mod.os, "replace", side_effect=_fail_second_replace),
                    self.assertRaisesRegex(OSError, "simulated mid-publish I/O failure"),
                ):
                    sft_mod.main(
                        [
                            "--output-dir",
                            str(out_dir),
                            "--tokenizer-json",
                            str(fake_tok),
                            "--workers",
                            "1",
                            "--target-shard-mb",
                            "0",
                            "--coord-convention",
                            "xy_abs_wh",
                        ]
                    )

                # Rollback MUST remove shard 0, any temp files, and the staging dir so retry is unblocked
                data_dir = out_dir / "data"
                self.assertEqual(list(data_dir.glob("*.parquet")), [])
                self.assertEqual(list(data_dir.glob("*.parquet.tmp")), [])
                self.assertEqual(list(out_dir.glob(".staging_*")), [])

                # Immediate clean retry on the exact same output_dir succeeds and publishes both shards
                rc = sft_mod.main(
                    [
                        "--output-dir",
                        str(out_dir),
                        "--tokenizer-json",
                        str(fake_tok),
                        "--workers",
                        "1",
                        "--target-shard-mb",
                        "0",
                        "--coord-convention",
                        "xy_abs_wh",
                    ]
                )
                self.assertEqual(rc, 0)
                published = sorted(p.name for p in data_dir.glob("*.parquet"))
                self.assertEqual(
                    published,
                    ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
                )
                self.assertEqual(list(out_dir.glob(".staging_*")), [])


if __name__ == "__main__":
    unittest.main()
