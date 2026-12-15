"""P1 tests: triangulate top-level snapshot_id relaxation and structured validation hints."""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError

from pi_rua.core.contracts import RequestRejected
from pi_rua.core.spec import PresentationPolicy
from pi_rua.core.tool_contracts import ToolDef, ToolSpec, validate_tool_arguments
from pi_rua.embodied.manipulation.provider import tool_specs as manipulation_tool_specs
from pi_rua.embodied.perception.methods.schemas import PixelObservation, TriangulateLocateArgs
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.embodied.perception.provider import tool_specs as perception_tool_specs
from pi_rua.embodied.registry import default_embodied_tool_metadata
from pi_rua.runtime.context.projection import ModelPayloadProjector
from pi_rua.runtime.tools.toolkit import Toolkit


def _make_png(width: int = 320, height: int = 240, color: tuple[int, int, int] = (240, 240, 240)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def _spec_to_tool_def(spec: ToolSpec) -> ToolDef:
    return ToolDef(
        name=spec.name,
        spec={
            "name": spec.name,
            "description": spec.description,
            "input_schema": spec.input_schema,
        },
        handler=lambda **_: None,
        args_model=spec.args_model,
    )


def _make_stereo_episode(*, scene_geometry: bool = False):
    """Minimal synthetic stereo episode with two snapshots (s1/s2) and cameras (a, b)."""
    width, height = 320, 240
    k = np.array([[200.0, 0.0, 160.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_a = np.eye(4, dtype=np.float64)
    t_b = np.eye(4, dtype=np.float64)
    t_b[:3, 3] = [0.4, 0.0, 0.0]

    png_a = _make_png(width, height, (250, 250, 250))
    png_b = _make_png(width, height, (245, 245, 245))
    rgb_by_ref = {"ref_a": png_a, "ref_b": png_b}

    mirror = Mock()
    mirror.store.read_bytes.side_effect = lambda ref: rgb_by_ref[ref]
    mirror.mirror_ref.side_effect = lambda ref: {"artifact_id": ref}
    mirror.local_path.side_effect = lambda ref: Path(f"/tmp/{ref}.png")

    sha1 = "a" * 64
    sha2 = "b" * 64

    def _manifest(sid: str, state_version: int) -> dict[str, Any]:
        return {
            "snapshot_id": sid,
            "state_version": state_version,
            "captured_at": float(state_version),
            "state": {},
            "cameras": {
                "a": {
                    "image_size": [height, width],
                    "rgb": "ref_a",
                    "depth_m": None,
                    "intrinsic_K": k,
                    "T_world_from_optical": t_a,
                    "calibration": {"status": "valid"},
                },
                "b": {
                    "image_size": [height, width],
                    "rgb": "ref_b",
                    "depth_m": None,
                    "intrinsic_K": k,
                    "T_world_from_optical": t_b,
                    "calibration": {"status": "valid"},
                },
            },
        }

    manifests = {sha1: _manifest(sha1, 1), sha2: _manifest(sha2, 2)}
    alias_map = {"s1": sha1, sha1: sha1, "s2": sha2, sha2: sha2}
    cameras = [
        SimpleNamespace(name="a", has_depth=False, has_calibration=True),
        SimpleNamespace(name="b", has_depth=False, has_calibration=True),
    ]
    artifacts = Mock()
    artifacts.put_bytes.return_value = {"artifact_id": "overlay_art"}
    env = Mock()
    env.snapshot.side_effect = lambda sid: (
        manifests[alias_map[sid]] if sid in alias_map else (_ for _ in ()).throw(RequestRejected("bad sid"))
    )

    def _project(point_xyz: tuple[float, float, float], pose: np.ndarray) -> list[int]:
        p_cam = np.linalg.inv(pose) @ np.array([*point_xyz, 1.0], dtype=np.float64)
        u = int(round(k[0, 0] * p_cam[0] / p_cam[2] + k[0, 2]))
        v = int(round(k[1, 1] * p_cam[1] / p_cam[2] + k[1, 2]))
        return [u, v]

    episode = SimpleNamespace(
        env=env,
        artifact_mirror=mirror,
        artifacts=artifacts,
        perception=None,
        resolve_snapshot_id=lambda token: alias_map.get(token, token),
        description=SimpleNamespace(
            protocol_version="v4",
            environment=SimpleNamespace(
                cameras=cameras,
                metadata={"scene_geometry": scene_geometry},
            ),
        ),
        invoke=lambda fn, **kw: fn(**kw),
    )
    return episode, sha1, sha2, lambda pt: (_project(pt, t_a), _project(pt, t_b))


class GenericValidationHintHookTests(unittest.TestCase):
    def test_hook_attaches_hint_when_present_and_preserves_contract_keys(self) -> None:
        class _ArgsWithHint(BaseModel):
            model_config = ConfigDict(extra="forbid")
            x: int

            @classmethod
            def format_validation_hint(
                cls,
                field_path: str,
                constraint: str,
                message: str,
                raw_arguments: Mapping[str, Any],
            ) -> str | None:
                del message, raw_arguments
                if field_path == "x" and constraint == "missing":
                    return "  Pass x as an integer.  "
                return None

        td = ToolDef(
            name="demo",
            spec={
                "name": "demo",
                "description": "demo",
                "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
            },
            handler=lambda **_: None,
            args_model=_ArgsWithHint,
        )
        _, err = validate_tool_arguments(td, {})
        self.assertIsNotNone(err)
        assert err is not None
        self.assertFalse(err.success)
        self.assertIn("Hint: Pass x as an integer.", err.error or "")
        validation = err.extra["validation"]
        self.assertTrue(err.extra["no_execution"])
        self.assertEqual(validation["field"], "x")
        self.assertEqual(validation["constraint"], "missing")
        self.assertEqual(validation["hint"], "Pass x as an integer.")
        self.assertIn("message", validation)
        self.assertIn("received", validation)

    def test_model_without_hook_or_blank_hint_has_no_hint_key(self) -> None:
        class _PlainArgs(BaseModel):
            model_config = ConfigDict(extra="forbid")
            x: int

        class _BlankHintArgs(BaseModel):
            model_config = ConfigDict(extra="forbid")
            x: int

            @classmethod
            def format_validation_hint(cls, *_args: Any) -> str | None:
                return "   "

        for model in (_PlainArgs, _BlankHintArgs):
            with self.subTest(model=model.__name__):
                td = ToolDef(
                    name="plain",
                    spec={
                        "name": "plain",
                        "description": "plain",
                        "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
                    },
                    handler=lambda **_: None,
                    args_model=model,
                )
                _, err = validate_tool_arguments(td, {})
                self.assertIsNotNone(err)
                assert err is not None
                self.assertNotIn("Hint:", err.error or "")
                self.assertNotIn("hint", err.extra["validation"])


class TriangulateSnapshotIdRelaxationTests(unittest.TestCase):
    def _make_locate_tool_def(self, *, scene_geometry: bool = False) -> ToolDef:
        specs = perception_tool_specs(
            ["agentview", "wrist"],
            segmentation_enabled=True,
            depth_cameras=["agentview"],
            calibrated_cameras=["agentview", "wrist"],
            allowed_locate_methods=["triangulate", "epipolar", "project", "pixels", "segment"],
            scene_geometry=scene_geometry,
        )
        return _spec_to_tool_def(next(s for s in specs if s.name == "locate"))

    def test_locate_schema_remains_strictly_flat_when_triangulate_enabled(self) -> None:
        td = self._make_locate_tool_def(scene_geometry=True)
        schema_str = json.dumps(td.spec["input_schema"])
        self.assertNotIn('"anyOf"', schema_str)
        self.assertNotIn('"$defs"', schema_str)
        self.assertNotIn('"oneOf"', schema_str)
        snap_prop = td.spec["input_schema"]["properties"]["snapshot_id"]
        self.assertEqual(snap_prop["type"], "string")
        self.assertEqual(snap_prop["minLength"], 1)

    def test_triangulate_accepts_omitted_or_null_top_level_snapshot_id_when_all_obs_have_one(self) -> None:
        td = self._make_locate_tool_def()
        for extra_top in ({}, {"snapshot_id": None}):
            with self.subTest(extra_top=extra_top):
                validated, err = validate_tool_arguments(
                    td,
                    {
                        "method": "triangulate",
                        **extra_top,
                        "observations": [
                            {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "s1"},
                            {"camera": "wrist", "pixel": [80, 90], "snapshot_id": "s2"},
                        ],
                    },
                )
                self.assertIsNone(err)
                self.assertEqual(validated["snapshot_id"], "s1")

    def test_triangulate_accepts_omitted_top_level_snapshot_id_for_correspondences(self) -> None:
        td = self._make_locate_tool_def(scene_geometry=True)
        validated, err = validate_tool_arguments(
            td,
            {
                "method": "triangulate",
                "correspondences": [
                    [
                        {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "s1"},
                        {"camera": "wrist", "pixel": [80, 90], "snapshot_id": "s1"},
                    ],
                    [
                        {"camera": "agentview", "pixel": [110, 130], "snapshot_id": "s2"},
                        {"camera": "wrist", "pixel": [90, 95], "snapshot_id": "s2"},
                    ],
                ],
            },
        )
        self.assertIsNone(err)
        self.assertEqual(validated["snapshot_id"], "s1")

    def test_triangulate_rejects_omitted_or_null_top_level_snapshot_id_when_any_obs_missing_it(self) -> None:
        td = self._make_locate_tool_def(scene_geometry=True)
        cases = [
            {
                "method": "triangulate",
                "observations": [
                    {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "s1"},
                    {"camera": "wrist", "pixel": [80, 90]},
                ],
            },
            {
                "method": "triangulate",
                "snapshot_id": None,
                "observations": [
                    {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "s1"},
                    {"camera": "wrist", "pixel": [80, 90]},
                ],
            },
            {
                "method": "triangulate",
                "correspondences": [
                    [
                        {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "s1"},
                        {"camera": "wrist", "pixel": [80, 90], "snapshot_id": "s1"},
                    ],
                    [
                        {"camera": "agentview", "pixel": [110, 130]},
                        {"camera": "wrist", "pixel": [90, 95], "snapshot_id": "s2"},
                    ],
                ],
            },
            {
                # Both observations and correspondences without top-level snapshot_id must be rejected.
                "method": "triangulate",
                "observations": [
                    {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "s1"},
                    {"camera": "wrist", "pixel": [80, 90], "snapshot_id": "s2"},
                ],
                "correspondences": [
                    [
                        {"camera": "agentview", "pixel": [100, 120]},
                        {"camera": "wrist", "pixel": [80, 90]},
                    ]
                ],
            },
        ]
        for args in cases:
            with self.subTest(args=args):
                _, err = validate_tool_arguments(td, args)
                self.assertIsNotNone(err)
                assert err is not None
                self.assertEqual(err.extra["validation"]["field"], "snapshot_id")
                self.assertEqual(err.extra["validation"]["constraint"], "missing")
                self.assertIn("snapshot_id", err.extra["validation"].get("hint", ""))

    def test_whitespace_only_snapshot_id_rejected_at_pydantic_layer(self) -> None:
        td = self._make_locate_tool_def()
        blank_cases = [
            (
                {"method": "project", "snapshot_id": "   ", "points_xyz": [[0.0, 0.0, 0.0]]},
                "snapshot_id",
            ),
            (
                {
                    "method": "triangulate",
                    "snapshot_id": "   ",
                    "observations": [
                        {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "s1"},
                        {"camera": "wrist", "pixel": [80, 90], "snapshot_id": "s2"},
                    ],
                },
                "snapshot_id",
            ),
            (
                {
                    "method": "triangulate",
                    "snapshot_id": "s1",
                    "observations": [
                        {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "   "},
                        {"camera": "wrist", "pixel": [80, 90], "snapshot_id": "s2"},
                    ],
                },
                "observations.0.snapshot_id",
            ),
            (
                {
                    "method": "triangulate",
                    "observations": [
                        {"camera": "agentview", "pixel": [100, 120], "snapshot_id": "   "},
                        {"camera": "wrist", "pixel": [80, 90], "snapshot_id": "s2"},
                    ],
                },
                "observations.0.snapshot_id",
            ),
        ]
        for args, expected_field in blank_cases:
            with self.subTest(expected_field=expected_field, args=args):
                _, err = validate_tool_arguments(td, args)
                self.assertIsNotNone(err)
                assert err is not None
                self.assertEqual(err.extra["validation"]["field"], expected_field)
                self.assertEqual(err.extra["validation"]["constraint"], "value_error")
                self.assertIn("snapshot_id", err.extra["validation"].get("hint", ""))

        with self.assertRaises(ValidationError):
            PixelObservation.model_validate({"camera": "a", "pixel": [1, 2], "snapshot_id": "  "})

    def test_non_triangulate_methods_strictly_require_top_level_snapshot_id(self) -> None:
        td = self._make_locate_tool_def()
        non_tri_cases = [
            {"method": "epipolar", "camera": "agentview", "point": [100, 100], "target_camera": "wrist"},
            {"method": "project", "points_xyz": [[0.1, 0.2, 0.3]]},
            {"method": "project", "snapshot_id": None, "points_xyz": [[0.1, 0.2, 0.3]]},
            {"method": "pixels", "camera": "agentview", "points": [[100, 100]]},
            {"method": "segment", "camera": "agentview", "prompt": "mug"},
        ]
        for args in non_tri_cases:
            with self.subTest(args=args):
                _, err = validate_tool_arguments(td, args)
                self.assertIsNotNone(err)
                assert err is not None
                self.assertEqual(err.extra["validation"]["field"], "snapshot_id")
                self.assertEqual(err.extra["validation"]["constraint"], "missing")
                self.assertIn("Hint:", err.error or "")

    def test_triangulate_locate_args_model_direct_validation(self) -> None:
        ok = TriangulateLocateArgs.model_validate(
            {
                "method": "triangulate",
                "observations": [
                    {"camera": "a", "pixel": [10, 20], "snapshot_id": "s1"},
                    {"camera": "b", "pixel": [30, 40], "snapshot_id": "s2"},
                ],
            }
        )
        self.assertEqual(ok.snapshot_id, "s1")

        with self.assertRaises(ValidationError) as cm:
            TriangulateLocateArgs.model_validate(
                {
                    "method": "triangulate",
                    "observations": [
                        {"camera": "a", "pixel": [10, 20], "snapshot_id": "s1"},
                        {"camera": "b", "pixel": [30, 40]},
                    ],
                }
            )
        self.assertEqual(cm.exception.errors()[0]["loc"], ("snapshot_id",))
        self.assertEqual(cm.exception.errors()[0]["type"], "missing")

    def test_end_to_end_toolkit_and_projector_parity_without_top_level_snapshot_id(self) -> None:
        ep, sha1, sha2, project_pair = _make_stereo_episode(scene_geometry=True)
        world_pt = (0.15, -0.05, 1.2)
        world_pt2 = (0.20, 0.05, 1.1)
        px_a, px_b = project_pair(world_pt)
        px2_a, px2_b = project_pair(world_pt2)
        scene_tools = SceneTools(
            ep,
            allowed_locate_methods=["triangulate", "epipolar", "project"],
        )
        toolkit = Toolkit()
        toolkit.register_tools(scene_tools.get_tools())

        # 1. observations without top-level snapshot_id vs explicit snapshot_id="s1"
        omitted_args = {
            "method": "triangulate",
            "observations": [
                {"camera": "a", "pixel": px_a, "snapshot_id": "s1"},
                {"camera": "b", "pixel": px_b, "snapshot_id": "s2"},
            ],
        }
        explicit_args = {"snapshot_id": "s1", **omitted_args}
        out_omitted = toolkit.execute_tool("locate", omitted_args)
        out_explicit = toolkit.execute_tool("locate", explicit_args)
        self.assertTrue(out_omitted.success, msg=out_omitted.error)
        self.assertEqual(out_omitted.extra["snapshot_id"], sha1)
        self.assertEqual([obs["snapshot_id"] for obs in out_omitted.extra["observations"]], [sha1, sha2])
        self.assertEqual(out_omitted.extra["state_versions"], [1, 2])
        self.assertTrue(out_omitted.extra["geometry"]["valid"])
        pt = out_omitted.extra["geometry"]["point_xyz"]
        self.assertAlmostEqual(pt[0], world_pt[0], delta=0.02)
        self.assertAlmostEqual(pt[1], world_pt[1], delta=0.02)
        self.assertAlmostEqual(pt[2], world_pt[2], delta=0.02)

        # ModelPayloadProjector(short_snapshot_ids=True) produces identical projected JSON
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            proj1 = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                session_dir=Path(tmp1),
                tool_metadata=default_embodied_tool_metadata(),
            )
            proj2 = ModelPayloadProjector(
                PresentationPolicy(mode="compact", calibration_delta="off", short_snapshot_ids=True),
                session_dir=Path(tmp2),
                tool_metadata=default_embodied_tool_metadata(),
            )
            p1 = proj1.project("c1", "locate", out_omitted).payload
            p2 = proj2.project("c1", "locate", out_explicit).payload
            self.assertEqual(p1, p2)
            self.assertEqual(p1["snapshot_id"], "s1")
            self.assertEqual([obs["snapshot_id"] for obs in p1["observations"]], ["s1", "s2"])

        # 2. correspondences without top-level snapshot_id end-to-end
        out_corr = toolkit.execute_tool(
            "locate",
            {
                "method": "triangulate",
                "correspondences": [
                    [
                        {"camera": "a", "pixel": px_a, "snapshot_id": "s1"},
                        {"camera": "b", "pixel": px_b, "snapshot_id": "s2"},
                    ],
                    [
                        {"camera": "a", "pixel": px2_a, "snapshot_id": "s2"},
                        {"camera": "b", "pixel": px2_b, "snapshot_id": "s1"},
                    ],
                ],
            },
        )
        self.assertTrue(out_corr.success, msg=out_corr.error)
        self.assertEqual(out_corr.extra["snapshot_id"], sha1)
        self.assertEqual(len(out_corr.extra["points"]), 2)
        self.assertTrue(all(p["geometry"]["valid"] for p in out_corr.extra["points"]))

        # 3. Direct Python call to SceneTools.locate with snapshot_id=None for non-triangulate rejects cleanly.
        with self.assertRaises(RequestRejected):
            scene_tools.locate(
                method="project",
                snapshot_id=None,
                points_xyz=[[0.1, 0.2, 0.3]],
            )


class LocateAndMoveValidationHintTests(unittest.TestCase):
    def _locate_td(self, *, scene_geometry: bool = False) -> ToolDef:
        specs = perception_tool_specs(
            ["agentview", "wrist"],
            segmentation_enabled=True,
            depth_cameras=["agentview"],
            calibrated_cameras=["agentview", "wrist"],
            allowed_locate_methods=["triangulate", "epipolar", "project", "pixels", "segment"],
            scene_geometry=scene_geometry,
        )
        return _spec_to_tool_def(next(s for s in specs if s.name == "locate"))

    def _move_td(
        self,
        *,
        arms: tuple[str, ...] = ("arm",),
        translation_only: bool = False,
        metric_opening: bool = False,
    ) -> ToolDef:
        opening_models = {a: {"max_opening_m": 0.08} for a in arms} if metric_opening else None
        specs = manipulation_tool_specs(
            arms,
            opening_models=opening_models,
            translation_only=translation_only,
        )
        return _spec_to_tool_def(next(s for s in specs if s.name == "move"))

    def test_locate_points_xyz_hints(self) -> None:
        td = self._locate_td()
        _, err_long = validate_tool_arguments(
            td,
            {
                "method": "project",
                "snapshot_id": "s1",
                "points_xyz": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
            },
        )
        self.assertIsNotNone(err_long)
        assert err_long is not None
        self.assertIn("at most 4", err_long.extra["validation"]["hint"])
        self.assertIn("Hint:", err_long.error or "")

        _, err_shape = validate_tool_arguments(
            td,
            {"method": "project", "snapshot_id": "s1", "points_xyz": [[0.1, 0.2]]},
        )
        self.assertIsNotNone(err_shape)
        assert err_shape is not None
        self.assertIn("points_xyz=[[x, y, z], ...]", err_shape.extra["validation"]["hint"])

    def test_locate_extra_field_hints_respect_method(self) -> None:
        td_basic = self._locate_td(scene_geometry=False)
        for bad_key in ("samples", "observation", "points_2d", "pixels"):
            with self.subTest(method="triangulate", bad_key=bad_key):
                _, err = validate_tool_arguments(
                    td_basic,
                    {"method": "triangulate", "snapshot_id": "s1", bad_key: []},
                )
                self.assertIsNotNone(err)
                assert err is not None
                hint = err.extra["validation"]["hint"]
                self.assertIn("observations=", hint)
                self.assertIn(f"(2..3 views, not {bad_key})", hint)
                self.assertNotIn("correspondences", hint)

        # P1.1 regression: method="pixels" with pixels/points_2d must guide to points=[[x, y], ...], NOT triangulate!
        for bad_key in ("pixels", "points_2d"):
            with self.subTest(method="pixels", bad_key=bad_key):
                _, err = validate_tool_arguments(
                    td_basic,
                    {"method": "pixels", "snapshot_id": "s1", "camera": "agentview", bad_key: [[10, 20]]},
                )
                self.assertIsNotNone(err)
                assert err is not None
                hint = err.extra["validation"]["hint"]
                self.assertIn('method="pixels"', hint)
                self.assertIn("points=[[x, y], ...]", hint)
                self.assertNotIn("triangulate", hint)

        td_geom = self._locate_td(scene_geometry=True)
        _, err_geom = validate_tool_arguments(
            td_geom,
            {"method": "triangulate", "snapshot_id": "s1", "samples": []},
        )
        self.assertIsNotNone(err_geom)
        assert err_geom is not None
        self.assertIn("correspondences", err_geom.extra["validation"]["hint"])

        for bad_key in ("anchor_camera", "anchor_pixel"):
            with self.subTest(bad_key=bad_key):
                _, err = validate_tool_arguments(
                    td_basic,
                    {"method": "epipolar", "snapshot_id": "s1", bad_key: "agentview"},
                )
                self.assertIsNotNone(err)
                assert err is not None
                self.assertIn("camera and point=[x, y]", err.extra["validation"]["hint"])

    def test_move_validation_hints_standard_and_translation_only(self) -> None:
        td_std = self._move_td(arms=("right",), translation_only=False, metric_opening=False)
        for bad_args in (
            {"position": [0.1, 0.2, 0.3], "gripper": 0.0},
            {"pose": [0.1, 0.2, 0.3, 0, 0, 0, 1]},
            {"targets": [{"arm": "right"}]},
            {"targets": []},
        ):
            with self.subTest(bad_args=bad_args):
                _, err = validate_tool_arguments(td_std, bad_args)
                self.assertIsNotNone(err)
                assert err is not None
                hint = err.extra["validation"]["hint"]
                self.assertIn('targets=[{"arm": "right"', hint)
                self.assertIn('"gripper": ...', hint)
                self.assertIn("pose, position, or rotate", hint)

        # P1.2 regression: top-level fields mistakenly placed inside targets[] get top-level hint (not nesting!)
        for bad_inner_key, bad_val in (
            ("profile", "approach"),
            ("max_steps", 10),
            ("position_tolerance_m", 0.01),
        ):
            with self.subTest(bad_inner_key=bad_inner_key):
                _, err = validate_tool_arguments(
                    td_std,
                    {"targets": [{"arm": "right", "position": [0.1, 0.2, 0.3], bad_inner_key: bad_val}]},
                )
                self.assertIsNotNone(err)
                assert err is not None
                hint = err.extra["validation"]["hint"]
                self.assertIn("top level", hint)
                self.assertNotIn("Nest per-arm fields", hint)

        # P1.2 regression: top-level typo `profiles` guides to singular `profile`, not targets[]
        _, err_profiles = validate_tool_arguments(
            td_std,
            {"targets": [{"arm": "right", "position": [0.1, 0.2, 0.3]}], "profiles": "approach"},
        )
        self.assertIsNotNone(err_profiles)
        assert err_profiles is not None
        self.assertIn('profile="standard"', err_profiles.extra["validation"]["hint"])
        self.assertNotIn("Nest per-arm fields", err_profiles.extra["validation"]["hint"])

        # P1.2 regression: range error inside already-nested target must NOT attach noisy nesting hint
        _, err_range = validate_tool_arguments(
            td_std,
            {"targets": [{"arm": "right", "position": [0.1, 0.2, 0.3], "gripper": 2.5}]},
        )
        self.assertIsNotNone(err_range)
        assert err_range is not None
        self.assertNotIn("hint", err_range.extra["validation"])

        td_trans_metric = self._move_td(arms=("arm",), translation_only=True, metric_opening=True)
        _, err_metric = validate_tool_arguments(
            td_trans_metric,
            {"position": [0.1, 0.2, 0.3], "gripper_opening_m": 0.04},
        )
        self.assertIsNotNone(err_metric)
        assert err_metric is not None
        hint_metric = err_metric.extra["validation"]["hint"]
        self.assertIn('targets=[{"arm": "arm"', hint_metric)
        self.assertIn('"gripper_opening_m": ...', hint_metric)
        self.assertNotIn("rotate", hint_metric)

        # Unrelated extra field must not attach a bogus targets hint.
        _, err_unrelated = validate_tool_arguments(
            td_std,
            {"targets": [{"arm": "right", "position": [0.1, 0.2, 0.3]}], "totally_unrelated": 1},
        )
        self.assertIsNotNone(err_unrelated)
        assert err_unrelated is not None
        self.assertNotIn("hint", err_unrelated.extra["validation"])


if __name__ == "__main__":
    unittest.main()
