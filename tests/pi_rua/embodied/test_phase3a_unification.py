"""Unit tests for Phase 3A embodied unification contracts.

Covers:
1. Unified pinhole calibration & resize scaling (calibration.py).
2. Grounding subloop SubloopModelClient inversion & 5 bug fixes.
3. WorkingStateLedger.on_subtask_advance + EpisodeTools.submit_subtask + dual-tag guardrail.
4. Presentation 6-DoF SE(3) pose matching + single-source @tool(compact=...) resolution.
5. CameraDescription.arm wrist-camera selection + unified _validate_or_reject + motion/opening fixes.
6. NavigationTools tags, structured feedback, publish/record_snapshot, safe stop_reason, concurrency.
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image

from pi_rua.core.contracts import (
    ArmControlCapabilities,
    ArmDescription,
    ArmState,
    CameraDescription,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    Pose,
    RequestRejected,
    StepReceipt,
)
from pi_rua.core.harness_spec import GuardrailsPolicy
from pi_rua.core.tool_contracts import TOOL_TAG_OBSERVATION, TOOL_TAG_PHYSICAL
from pi_rua.embodied import presentation as embodied_presentation
from pi_rua.embodied.episode import EpisodeTools
from pi_rua.embodied.manipulation.contracts import GripperRequest, HoldRequest
from pi_rua.embodied.manipulation.motion import MotionExecutor
from pi_rua.embodied.manipulation.opening import StationaryGripperMonitor
from pi_rua.embodied.manipulation.provider import GripperTools
from pi_rua.embodied.manipulation.working_state import (
    WorkingStateLedger,
    extract_arm_cause_hints,
)
from pi_rua.embodied.navigation.provider import NavigationTools
from pi_rua.embodied.perception.calibration import (
    PIXEL_COORDINATES_INTEGER_CENTERS,
    scale_intrinsic_integer_centers,
    validate_intrinsic_matrix,
    validate_pinhole_calibration,
    validate_rigid_transform,
)
from pi_rua.embodied.perception.grounding_subloop import (
    GroundingRuntimeConfig,
    GroundTargetToolConfig,
    SubloopToolCall,
    SubloopTurnError,
    SubloopTurnRequest,
    SubloopTurnResponse,
    extract_reprojection_error_px,
    run_grounding_subloop,
)
from pi_rua.embodied.presentation import (
    _poses_match_se3,
    compact_embodied_tool_payload,
    compact_state_for_model,
)
from pi_rua.runtime.tools.toolkit import ToolOutput


class CalibrationUnificationTests(unittest.TestCase):
    def test_validate_intrinsic_and_rigid_transform_strict_tolerances(self) -> None:
        K = np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 239.5], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, 3] = [0.5, -0.2, 1.1]

        out_k, out_t, metrics = validate_pinhole_calibration(
            K,
            T,
            camera_name="head",
            calibration_metadata={"pixel_coordinates": PIXEL_COORDINATES_INTEGER_CENTERS},
        )
        self.assertTrue(np.allclose(out_k, K))
        self.assertIsNotNone(out_t)
        self.assertAlmostEqual(metrics.fx, 500.0)
        self.assertIsNotNone(metrics.det_R)
        self.assertIsNotNone(metrics.ortho_err)
        self.assertAlmostEqual(metrics.det_R or 0.0, 1.0)
        self.assertLessEqual(metrics.ortho_err if metrics.ortho_err is not None else 1.0, 1e-12)

        # Reject invalid intrinsic matrices
        for bad_k in (
            np.eye(2),
            np.array([[0.0, 0.0, 1.0], [0.0, 500.0, 1.0], [0.0, 0.0, 1.0]]),
            np.array([[500.0, 0.0, 1.0], [0.0, -10.0, 1.0], [0.0, 0.0, 1.0]]),
            np.array([[500.0, 0.0, 1.0], [0.0, 500.0, 1.0], [1e-4, 0.0, 1.0]]),
            np.array([[float("nan"), 0.0, 1.0], [0.0, 500.0, 1.0], [0.0, 0.0, 1.0]]),
        ):
            with self.assertRaises(ValueError):
                validate_intrinsic_matrix(bad_k, camera_name="bad")

        # Reject invalid extrinsics: reflection (det=-1), non-orthogonal, bad bottom row
        T_reflect = np.diag([1.0, 1.0, -1.0, 1.0])
        with self.assertRaises(ValueError):
            validate_rigid_transform(T_reflect, camera_name="reflect")

        T_shear = np.eye(4)
        T_shear[0, 1] = 1e-3
        with self.assertRaises(ValueError):
            validate_rigid_transform(T_shear, camera_name="shear")

        T_bad_row = np.eye(4)
        T_bad_row[3, 0] = 1e-4
        with self.assertRaises(ValueError):
            validate_rigid_transform(T_bad_row, camera_name="row")

        # Reject unsupported pixel_coordinates convention
        with self.assertRaises(ValueError):
            validate_pinhole_calibration(
                K,
                T,
                calibration_metadata={"pixel_coordinates": "top_left_corner"},
            )

        # Optional extrinsics
        k_only, t_none, _ = validate_pinhole_calibration(K, None, require_extrinsics=False)
        self.assertTrue(np.allclose(k_only, K))
        self.assertIsNone(t_none)

    def test_scale_intrinsic_integer_centers_preserves_centered_principal_point(self) -> None:
        K_orig = np.array([[600.0, 0.0, 640.0 / 2 - 0.5], [0.0, 600.0, 480.0 / 2 - 0.5], [0.0, 0.0, 1.0]])

        # 2x downsample (640x480 -> 320x240): cx' must be exact 159.5, NOT 159.75
        K_down = scale_intrinsic_integer_centers(K_orig, (640, 480), (320, 240))
        self.assertAlmostEqual(float(K_down[0, 0]), 300.0)
        self.assertAlmostEqual(float(K_down[1, 1]), 300.0)
        self.assertAlmostEqual(float(K_down[0, 2]), 320.0 / 2 - 0.5)
        self.assertAlmostEqual(float(K_down[1, 2]), 240.0 / 2 - 0.5)

        # 2x upsample (640x480 -> 1280x960): cx' must be exact 639.5, NOT 639.0
        K_up = scale_intrinsic_integer_centers(K_orig, (640, 480), (1280, 960))
        self.assertAlmostEqual(float(K_up[0, 2]), 1280.0 / 2 - 0.5)
        self.assertAlmostEqual(float(K_up[1, 2]), 960.0 / 2 - 0.5)


class _ScriptedSubloopClient:
    """Pure Layer-2 fake implementing SubloopModelClient with zero HTTP/ModelClient deps."""

    def __init__(self, turns: list[SubloopTurnResponse | Exception]) -> None:
        self._turns = list(turns)
        self.requests: list[SubloopTurnRequest] = []
        self.closed = False

    def complete_turn(self, request: SubloopTurnRequest) -> SubloopTurnResponse:
        self.requests.append(request)
        nxt = self._turns.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    def close(self) -> None:
        self.closed = True


class GroundingSubloopFixesTests(unittest.TestCase):
    def _make_episode_and_snapshot(self, tmp_dir: Path) -> tuple[Any, dict[str, Any]]:
        png_path = tmp_dir / "cam0.png"
        Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(png_path, format="PNG")
        K = [[50.0, 0.0, 15.5], [0.0, 50.0, 15.5], [0.0, 0.0, 1.0]]
        T0 = np.eye(4)
        T0[:3, 3] = [0.0, 0.0, 0.0]
        T1 = np.eye(4)
        T1[:3, 3] = [0.5, 0.0, 0.0]
        snapshot = {
            "snapshot_id": "snap_1",
            "state_version": 1,
            "cameras": {
                "cam0": {
                    "rgb": {"path": str(png_path)},
                    "image_size": [32, 32],
                    "intrinsic_K": K,
                    "T_world_from_optical": T0.tolist(),
                },
                "cam1": {
                    "rgb": {"path": str(png_path)},
                    "image_size": [32, 32],
                    "intrinsic_K": K,
                    "T_world_from_optical": T1.tolist(),
                },
            },
        }
        cam_desc = [
            CameraDescription(name="cam0", role="scene", has_depth=False, has_calibration=True),
            CameraDescription(name="cam1", role="scene", has_depth=False, has_calibration=True),
        ]
        png_bytes = png_path.read_bytes()
        artifacts = SimpleNamespace(
            put_bytes=lambda data, mime: {"artifact_id": "art_1", "media_type": mime},
            read_bytes=lambda aid: png_bytes,
        )
        episode = SimpleNamespace(
            latest_snapshot=snapshot,
            description=SimpleNamespace(environment=SimpleNamespace(cameras=cam_desc, metadata={})),
            env=SimpleNamespace(
                record=lambda step=-1: snapshot,
                snapshot=lambda sid: snapshot,
                artifact=lambda info: png_bytes,
            ),
            artifact_mirror=SimpleNamespace(
                store=artifacts,
                mirror_ref=lambda ref: {"artifact_id": "art_1", "path": str(png_path)},
                mirror_snapshot=lambda snap: snap,
                local_path=lambda info: Path(info["path"]),
                load_bytes=lambda info: png_bytes,
            ),
            artifacts=artifacts,
            state=SimpleNamespace(state_version=1),
        )
        return episode, snapshot

    def test_max_turns_1_executes_tool_turn_and_synthesis_turn_and_filters_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            episode, _ = self._make_episode_and_snapshot(tmp_path)
            fake_client = _ScriptedSubloopClient(
                [
                    SubloopTurnResponse(
                        response_id="r1",
                        output_items=(),
                        tool_calls=(
                            SubloopToolCall(
                                call_id="c1",
                                name="crop_zoom",
                                arguments_json=json.dumps(
                                    {"camera": "cam0", "box_xyxy": [0, 0, 16, 16], "snapshot_id": "snap_1"}
                                ),
                            ),
                        ),
                        assistant_text="",
                        usage={"input_tokens": 100, "output_tokens": 20, "exchanges": 1},
                    ),
                    SubloopTurnResponse(
                        response_id="r2",
                        output_items=(),
                        tool_calls=(),
                        assistant_text=json.dumps(
                            {
                                "status": "ok",
                                "point_3d": [0.25, 0.0, 1.0],
                                "confidence": "high",
                                "notes": "localized",
                            }
                        ),
                        usage={"input_tokens": 80, "output_tokens": 25, "exchanges": 1},
                    ),
                ]
            )
            cfg = GroundTargetToolConfig(enabled=True, max_turns=1)
            runtime = GroundingRuntimeConfig(
                model="test-subloop",
                session_dir=tmp_path,
                client_factory=lambda: fake_client,
            )
            out = run_grounding_subloop(
                episode,
                target_description="red block",
                config=cfg,
                runtime=runtime,
                snapshot_id="snap_1",
                allowed_locate_methods=("triangulate", "epipolar", "project"),
            )
            self.assertTrue(out.success)
            self.assertEqual(out.extra["status"], "ok")
            self.assertEqual(out.extra["point_3d"], [0.25, 0.0, 1.0])
            # Bug 1: max_turns=1 runs turn 1 with tool_choice="auto" and turn 2 synthesis with tool_choice="none"
            self.assertEqual([r.tool_choice for r in fake_client.requests], ["auto", "none"])
            # Bug 4: capture_scene / view_env_state / ground_target never exposed to subloop
            exposed_names = {t["name"] for t in fake_client.requests[0].tools}
            self.assertEqual(exposed_names, {"locate", "crop_zoom"})
            # Usage accumulated in persisted audit record
            audit_files = list((tmp_path / "artifacts" / "subagents").glob("*.json"))
            self.assertEqual(len(audit_files), 1)
            audit = json.loads(audit_files[0].read_text(encoding="utf-8"))
            self.assertEqual(audit["usage_summary"]["input_tokens"], 180)
            self.assertEqual(audit["usage_summary"]["output_tokens"], 45)

    def test_subloop_turn_error_preserves_prior_and_failed_turn_usage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            episode, _ = self._make_episode_and_snapshot(tmp_path)
            fake_client = _ScriptedSubloopClient(
                [
                    SubloopTurnResponse(
                        response_id="r1",
                        output_items=(),
                        tool_calls=(
                            SubloopToolCall(
                                call_id="c1",
                                name="crop_zoom",
                                arguments_json=json.dumps(
                                    {"camera": "cam0", "box_xyxy": [0, 0, 16, 16], "snapshot_id": "snap_1"}
                                ),
                            ),
                        ),
                        assistant_text="",
                        usage={"input_tokens": 50, "output_tokens": 10, "exchanges": 1},
                    ),
                    SubloopTurnError(
                        "Incomplete response: max_output_tokens",
                        usage={"input_tokens": 100, "output_tokens": 200, "exchanges": 1},
                        incomplete_details={"reason": "max_output_tokens"},
                    ),
                ]
            )
            cfg = GroundTargetToolConfig(enabled=True, max_turns=3)
            runtime = GroundingRuntimeConfig(
                model="test-subloop",
                session_dir=tmp_path,
                client_factory=lambda: fake_client,
            )
            out = run_grounding_subloop(
                episode,
                target_description="blue mug",
                config=cfg,
                runtime=runtime,
                snapshot_id="snap_1",
                allowed_locate_methods=("triangulate", "epipolar", "project"),
            )
            self.assertFalse(out.success)
            self.assertEqual(out.extra["status"], "error")
            audit_files = list((tmp_path / "artifacts" / "subagents").glob("*.json"))
            self.assertEqual(len(audit_files), 1)
            audit = json.loads(audit_files[0].read_text(encoding="utf-8"))
            self.assertEqual(audit["usage_summary"]["input_tokens"], 150)
            self.assertEqual(audit["usage_summary"]["output_tokens"], 210)
            self.assertEqual(audit["usage_summary"]["exchanges"], 2)

    def test_extract_reprojection_error_px_list_and_scalar_keys(self) -> None:
        self.assertAlmostEqual(
            extract_reprojection_error_px({"reprojection_errors_px": [0.4, 1.85, 0.9]}) or -1.0,
            1.85,
        )
        self.assertAlmostEqual(
            extract_reprojection_error_px({"max_reprojection_error_px": 2.1}) or -1.0,
            2.1,
        )
        self.assertAlmostEqual(
            extract_reprojection_error_px({"reprojection_error_px": 0.75}) or -1.0,
            0.75,
        )
        self.assertIsNone(extract_reprojection_error_px({"reprojection_errors_px": [float("nan"), True]}))


class WorkingStateSubtaskAndEpisodeGuardrailTests(unittest.TestCase):
    def test_on_subtask_advance_resets_local_state_and_preserves_holding(self) -> None:
        ws = WorkingStateLedger()
        # Acquire object on arm "main"
        ws.record_motion(
            "grasp",
            {
                "stop_reason": "opening_stalled",
                "steps_executed": 6,
                "arms": {"main": {"opening_status": "stalled", "actual_opening_m": 0.03}},
            },
            end_positions={"main": (0.2, 0.3, 0.8)},
            end_state_version=2,
        )
        # Accumulate motion failure streak + localization anchor
        ws.record_localization(
            {"method": "triangulate", "state_version": 2, "geometry": {"valid": True, "point_xyz": [0.2, 0.3, 0.8]}},
            source="locate:triangulate",
            current_state_version=2,
        )
        ws.record_motion(
            "move",
            {
                "stop_reason": "stalled",
                "steps_executed": 4,
                "arms": {"main": {"pose_reached": False, "target_position": [0.4, 0.3, 0.8], "actual_position": [0.2, 0.3, 0.8]}},
            },
            start_positions={"main": (0.2, 0.3, 0.8)},
            end_positions={"main": (0.2, 0.3, 0.8)},
            end_state_version=3,
        )
        snap_before = ws.snapshot()
        self.assertEqual(snap_before.arms[0].holding, True)
        self.assertEqual(snap_before.arms[0].motion_failure_streak, 1)
        self.assertEqual(snap_before.anchor_count, 1)

        ws.on_subtask_advance(
            completed_subtask_index=0,
            next_subtask_index=1,
            next_instruction="place object on shelf",
            summary="grasped red block",
            preserve_physical_holding=True,
            state_version=4,
        )
        snap_after = ws.snapshot()
        self.assertTrue(snap_after.arms[0].holding)
        self.assertEqual(snap_after.arms[0].motion_failure_streak, 0)
        self.assertEqual(snap_after.arms[0].taboo_targets_xyz, ())
        self.assertEqual(snap_after.anchor_count, 0)
        self.assertEqual(len(snap_after.completed_subtasks), 1)
        rendered = ws.render_working_state()
        self.assertIn("<working_state state_version=\"4\">", rendered)
        self.assertIn("holding=true", rendered)
        self.assertIn("completed subtask #0: grasped red block", rendered)

        # preserve_physical_holding=False clears holding state too
        ws.on_subtask_advance(
            completed_subtask_index=1,
            next_subtask_index=None,
            next_instruction=None,
            summary="reset chain",
            preserve_physical_holding=False,
            state_version=5,
        )
        self.assertFalse(ws.snapshot().arms[0].holding)

    def test_episode_tools_submit_subtask_wires_working_state_and_dual_tag_guardrail(self) -> None:
        ws = WorkingStateLedger()
        ws.record_motion(
            "grasp",
            {
                "stop_reason": "opening_stalled",
                "steps_executed": 5,
                "arms": {"arm": {"opening_status": "stalled", "actual_opening_m": 0.03}},
            },
            end_positions={"arm": (0.1, 0.1, 0.8)},
            end_state_version=2,
        )
        recorded_snaps: list[dict[str, Any]] = []
        state = EnvironmentState(
            arms={
                "arm": ArmState(
                    control_pose=Pose(position=(0.1, 0.1, 0.8), quaternion=(1.0, 0.0, 0.0, 0.0)),
                    gripper=0.4,
                    gripper_command=0.0,
                )
            },
            state_version=3,
            native_steps=3,
            ended=False,
        )
        desc = EpisodeInfo(
            episode_id="ep1",
            task="chain",
            integration="calvin",
            environment=EnvironmentDescription(
                arms=[
                    ArmDescription(
                        name="arm",
                        control_frame="world",
                        grasp_site_description="tcp",
                        rotation_radius_m=0.1,
                    )
                ],
                cameras=[],
                control_frequency_hz=20.0,
                max_episode_steps=100,
            ),
            metadata={"sequential_chain": {"completion_mode": "agent_finish"}},
        )
        next_state_dict = state.model_copy(update={"state_version": 4, "native_steps": 4}).model_dump(mode="json")
        fake_ep = SimpleNamespace(
            description=desc,
            state=state,
            finished=False,
            instruction="step 1",
            latest_snapshot=None,
            record_snapshot=lambda snap: recorded_snaps.append(snap),
            invoke=lambda fn, **kw: fn(**kw),
            finalize=lambda **kw: None,
            env=SimpleNamespace(
                submit_subtask=lambda req: {
                    "receipt": {
                        "subtask_index": 0,
                        "subtask_passed": True,
                        "chain_completed_len": 1,
                        "total_subtasks": 2,
                        "next_subtask_index": 1,
                        "next_instruction": "step 2",
                        "remaining_subtask_steps": 50,
                        "ended": False,
                    },
                    "state_after": next_state_dict,
                    "snapshot": {"snapshot_id": "snap_4", "state_version": 4},
                }
            ),
        )
        et = EpisodeTools(
            fake_ep,
            guardrails=GuardrailsPolicy(require_observation_after_motion=True, max_stagnant_calls=3),
            working_state=ws,
        )
        # Dual-tagged tool ("physical" + "observation" + "state_observation") updates BOTH watermarks!
        et.record_tool_completed(
            "step",
            3,
            tags=frozenset({TOOL_TAG_PHYSICAL, "motion", TOOL_TAG_OBSERVATION, "state_observation"}),
            output=ToolOutput(extra={"feedback": {"steps_executed": 2}}),
        )
        out = et.submit_subtask("completed first subtask")
        self.assertTrue(out.extra["submitted"])
        self.assertEqual(recorded_snaps, [{"snapshot_id": "snap_4", "state_version": 4}])
        self.assertEqual(et.consecutive_stagnant_calls, 0)
        self.assertEqual(len(ws.snapshot().completed_subtasks), 1)
        self.assertTrue(ws.snapshot().arms[0].holding)

    def test_dual_tagged_physical_observation_accumulates_stagnation(self) -> None:
        et = EpisodeTools(
            SimpleNamespace(),
            guardrails=GuardrailsPolicy(require_observation_after_motion=True, max_stagnant_calls=2),
        )
        dual_tags = frozenset({TOOL_TAG_PHYSICAL, TOOL_TAG_OBSERVATION, "state_observation"})

        # First stagnant dual-tagged call increments streak AND still updates observation watermark.
        et.record_tool_completed(
            "step",
            1,
            tags=dual_tags,
            output=ToolOutput(extra={"feedback": {"steps_executed": 0}}),
        )
        self.assertEqual(et.consecutive_stagnant_calls, 1)
        et._check_observation_guardrail("finish")
        et.check_stagnation_before_motion()

        # Second stagnant dual-tagged call (stop_reason="stalled") reaches threshold and triggers guardrail.
        et.record_tool_completed(
            "step",
            2,
            tags=dual_tags,
            output=ToolOutput(extra={"feedback": {"steps_executed": 1, "stop_reason": "stalled"}}),
        )
        self.assertEqual(et.consecutive_stagnant_calls, 2)
        with self.assertRaises(RequestRejected):
            et.check_stagnation_before_motion()

        # A dedicated non-physical observation call clears stagnation.
        et.record_tool_completed(
            "observe",
            2,
            tags=frozenset({TOOL_TAG_OBSERVATION, "state_observation"}),
            output=ToolOutput(extra={}),
        )
        self.assertEqual(et.consecutive_stagnant_calls, 0)
        et.check_stagnation_before_motion()

        # Progressing dual-tagged call resets an accumulated stagnant streak as well.
        et.record_tool_completed(
            "step",
            3,
            tags=dual_tags,
            output=ToolOutput(extra={"feedback": {"steps_executed": 0}}),
        )
        self.assertEqual(et.consecutive_stagnant_calls, 1)
        et.record_tool_completed(
            "step",
            4,
            tags=dual_tags,
            output=ToolOutput(extra={"feedback": {"steps_executed": 2}}),
        )
        self.assertEqual(et.consecutive_stagnant_calls, 0)

    def test_extract_arm_cause_hints_single_source(self) -> None:
        hints = extract_arm_cause_hints(
            {
                "cause_hint": "top_level",
                "stop_evidence": {
                    "failures": {"left": {"cause_hint": "joint_limit_pinned"}},
                    "arms": {"right": {"cause_hint": "lateral_contact"}},
                },
            }
        )
        self.assertEqual(hints["left"], ["joint_limit_pinned"])
        self.assertEqual(hints["right"], ["lateral_contact"])
        self.assertEqual(hints["*"], ["top_level"])


class PresentationSe3AndSingleSourceCompactionTests(unittest.TestCase):
    def test_poses_match_se3_checks_both_translation_and_rotation(self) -> None:
        cp_identity = {"position": [0.1, 0.2, 0.3], "quaternion": [1.0, 0.0, 0.0, 0.0]}
        self.assertTrue(_poses_match_se3([0.1, 0.2, 0.3, 0.0, 0.0, 0.0], cp_identity))

        # Identical position, 90-deg yaw rotation -> MUST NOT match!
        self.assertFalse(_poses_match_se3([0.1, 0.2, 0.3, 0.0, 0.0, math.pi / 2], cp_identity))
        # Tiny rotation beyond rot_tol_rad (0.01 rad > 1e-3 rad) -> MUST NOT match!
        self.assertFalse(_poses_match_se3([0.1, 0.2, 0.3, 0.01, 0.0, 0.0], cp_identity))
        # Position error > pos_tol_m -> MUST NOT match!
        self.assertFalse(_poses_match_se3([0.101, 0.2, 0.3, 0.0, 0.0, 0.0], cp_identity))

        # compact_state_for_model preserves control_pose when orientation disagrees
        state_mismatch = {
            "state_version": 1,
            "native_steps": 1,
            "ended": False,
            "arms": {
                "arm": {
                    "pose": [0.1, 0.2, 0.3, 0.0, 0.0, 0.5],
                    "control_pose": cp_identity,
                    "gripper": 1.0,
                    "gripper_command": 1.0,
                }
            },
        }
        compacted_mismatch = compact_state_for_model(state_mismatch, dedup_static_fields=True)
        self.assertIn("control_pose", compacted_mismatch["arms"]["arm"])

        # When pose and control_pose truly match in SE(3), control_pose is deduplicated
        state_match = {
            "state_version": 1,
            "native_steps": 1,
            "ended": False,
            "arms": {
                "arm": {
                    "control_pose": {"position": [0.1, 0.2, 0.3], "quaternion": [0.70710678, 0.70710678, 0.0, 0.0]},
                    "gripper": 1.0,
                    "gripper_command": 1.0,
                }
            },
        }
        compacted_match = compact_state_for_model(state_match, dedup_static_fields=True)
        self.assertIn("pose", compacted_match["arms"]["arm"])
        self.assertNotIn("control_pose", compacted_match["arms"]["arm"])

    def test_single_source_compaction_has_no_hardcoded_table(self) -> None:
        self.assertFalse(hasattr(embodied_presentation, "_EMBODIED_COMPACT_FNS"))
        compacted = compact_embodied_tool_payload(
            "locate",
            {"call_ok": True, "message": "verbose", "overlay": {"artifact_id": "a1"}},
        )
        self.assertNotIn("message", compacted)
        self.assertNotIn("overlay", compacted)


class ManipulationAndCameraArmTests(unittest.TestCase):
    def test_camera_description_arm_selection_and_substring_fallback(self) -> None:
        # Explicit arm metadata overrides brittle substring matching
        desc_explicit = EnvironmentDescription(
            arms=[
                ArmDescription(name="left", control_frame="world", grasp_site_description="l", rotation_radius_m=0.1),
                ArmDescription(name="right", control_frame="world", grasp_site_description="r", rotation_radius_m=0.1),
            ],
            cameras=[
                CameraDescription(name="head", role="scene"),
                CameraDescription(name="cam_aux_a", role="wrist", arm="left"),
                CameraDescription(name="cam_aux_b", role="wrist", arm="right"),
            ],
            control_frequency_hz=20.0,
            max_episode_steps=100,
        )
        ep = SimpleNamespace(description=SimpleNamespace(environment=desc_explicit))
        tools = GripperTools(ep)
        self.assertEqual(tools._action_cameras(["right"]), ["head", "cam_aux_b"])
        self.assertEqual(tools._action_cameras(["left"]), ["head", "cam_aux_a"])

        # Substring fallback when all wrist cameras omit arm
        desc_fallback = EnvironmentDescription(
            arms=desc_explicit.arms,
            cameras=[
                CameraDescription(name="head", role="scene"),
                CameraDescription(name="left_wrist", role="wrist"),
                CameraDescription(name="right_wrist", role="wrist"),
            ],
            control_frequency_hz=20.0,
            max_episode_steps=100,
        )
        tools_fb = GripperTools(SimpleNamespace(description=SimpleNamespace(environment=desc_fallback)))
        self.assertEqual(tools_fb._action_cameras(["left"]), ["head", "left_wrist"])

    def test_validate_or_reject_covers_grasp_release_and_hold(self) -> None:
        desc = EnvironmentDescription(
            arms=[ArmDescription(name="arm", control_frame="world", grasp_site_description="t", rotation_radius_m=0.1)],
            cameras=[],
            control_frequency_hz=20.0,
            max_episode_steps=100,
        )
        tools = GripperTools(SimpleNamespace(description=SimpleNamespace(environment=desc)))
        with self.assertRaises(RequestRejected):
            tools.hold(steps=0)
        with self.assertRaises(RequestRejected):
            tools.hold(steps=999)
        with self.assertRaises(RequestRejected):
            tools.grasp(targets=[])
        with self.assertRaises(RequestRejected):
            tools.grasp(targets=[{"arm": "arm"}], steps=0)
        with self.assertRaises(RequestRejected):
            tools.release(targets=[{"bad_key": "arm"}])

    def test_stationary_anchors_to_start_pose_and_monitor_checks_fixed_first(self) -> None:
        model = {
            "kind": "affine_pad_gap_v1",
            "min_opening_m": 0.0,
            "max_opening_m": 0.08,
            "closed_command": 0.0,
            "command_offset_m": 0.0,
            "command_scale_m": 0.08,
        }

        class _DriftingBackend:
            def __init__(self) -> None:
                self.description = EnvironmentDescription(
                    arms=[
                        ArmDescription(
                            name="arm",
                            control_frame="world",
                            grasp_site_description="tcp",
                            rotation_radius_m=0.1,
                            control=ArmControlCapabilities(commands=["pose"], gripper="fixed"),
                        )
                    ],
                    cameras=[],
                    control_frequency_hz=20.0,
                    max_episode_steps=50,
                    metadata={"gripper_opening_models": {"arm": model}},
                )
                self._step = 0
                self.sent_positions: list[tuple[float, float, float]] = []

            def read_state(self) -> EnvironmentState:
                return EnvironmentState(
                    arms={
                        "arm": ArmState(
                            control_pose=Pose(position=(0.1 + 0.005 * self._step, 0.0, 0.8), quaternion=(1.0, 0.0, 0.0, 0.0)),
                            gripper=0.5,
                            gripper_command=0.5,
                            metadata={"gripper_opening_m": 0.0},
                        )
                    },
                    state_version=self._step,
                    native_steps=self._step,
                    ended=False,
                )

            def step_pose(self, command: Any) -> StepReceipt:
                self.sent_positions.append(tuple(command.arms["arm"].pose.position))
                self._step += 1
                return StepReceipt(accepted=True, state=self.read_state(), diagnostics={})

        backend = _DriftingBackend()
        # 1. StationaryGripperMonitor init passes advanced=False (errors list stays empty)
        mon = StationaryGripperMonitor(
            {"arm": 0.0},
            arms={a.name: a for a in backend.description.arms},
            state=backend.read_state(),
            models={"arm": model},
            action="grasp",
        )
        self.assertEqual(mon.openings["arm"].errors, [])
        # 2. Fixed gripper returns False even when calibrated opening is already at target
        self.assertFalse(mon.arm_settled("arm", executed=5))

        # 3. _stationary commands stay anchored at start position (0.1, 0.0, 0.8), not chasing drift
        fb = MotionExecutor(backend).hold(HoldRequest(steps=4))
        self.assertEqual(fb["steps_executed"], 4)
        self.assertEqual(backend.sent_positions, [(0.1, 0.0, 0.8)] * 4)

        # 4. Fixed calibrated gripper does not settle early on grasp
        fb_g = MotionExecutor(backend).gripper(GripperRequest(arms=["arm"], action="grasp", steps=4))
        self.assertEqual(fb_g["stop_reason"], "requested_step_budget")
        self.assertFalse(fb_g["arms"]["arm"]["settled"])


class NavigationToolsAlignmentAndConcurrencyTests(unittest.TestCase):
    def test_tags_feedback_publish_record_snapshot_and_missing_stop_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "ego.png"
            Image.fromarray(np.full((8, 8, 3), 80, dtype=np.uint8)).save(img_path, format="PNG")
            sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
            snap1 = {
                "snapshot_id": "snap-1",
                "state_version": 1,
                "cameras": {"ego": {"rgb": {"path": str(img_path), "sha256": sha}}},
            }

            published: list[Any] = []
            recorded: list[Any] = []
            finalized: list[str] = []

            class _State:
                def __init__(self, sv: int, ended: bool = False) -> None:
                    self.state_version = sv
                    self.native_steps = sv
                    self.ended = ended
                    self.metadata: dict[str, Any] | None = None

                def model_copy(self, deep: bool = False) -> _State:
                    return _State(self.state_version, self.ended)

            ep = SimpleNamespace(
                state=_State(0, ended=False),
                latest_snapshot=None,
                remaining_steps=10,
                storage_errors={},
                require_active=lambda: None,
                image_paths=lambda manifest: {"ego": manifest["cameras"]["ego"]["rgb"]["path"]},
                record_snapshot=lambda snap: (recorded.append(snap), setattr(ep, "latest_snapshot", snap)),
                publish=lambda receipt: published.append(receipt),
                finalize=lambda reason: finalized.append(reason),
                accept_primitive=lambda reply: setattr(ep, "state", reply.state_after),
                env=SimpleNamespace(
                    step=lambda req: SimpleNamespace(
                        state_after=_State(1, ended=True),
                        feedback={},
                        snapshot=None,
                        artifact_error=None,
                    ),
                    capture=lambda req: snap1,
                ),
            )
            nav = NavigationTools(ep, observe_after_step=True, visual_progress=True)
            step_tool = next(t for t in nav.get_tools() if t.name == "step")
            self.assertTrue(
                {TOOL_TAG_PHYSICAL, TOOL_TAG_OBSERVATION, "state_observation"}.issubset(
                    step_tool.metadata.tags
                )
            )

            # observe() routes snapshot update through record_snapshot
            obs_out = nav.observe()
            self.assertEqual(len(obs_out.images), 1)
            self.assertEqual(len(recorded), 1)

            # step() safely handles metadata=None (no KeyError), includes extra["feedback"]["steps_executed"], publishes receipt
            step_out = nav.step([0])
            self.assertEqual(finalized, ["native_end"])
            self.assertEqual(step_out.extra["feedback"]["steps_executed"], 1)
            self.assertEqual(step_out.extra["feedback"]["stop_reason"], "native_end")
            self.assertEqual(len(published), 1)
            self.assertEqual(published[0].feedback["steps_executed"], 1)

    def test_turn_history_and_stagnant_streak_are_thread_safe(self) -> None:
        nav = NavigationTools(SimpleNamespace(), visual_progress=True)
        errors: list[Exception] = []

        def _worker(idx: int) -> None:
            try:
                for step_i in range(50):
                    extra: dict[str, Any] = {}
                    seq = [2] if (idx + step_i) % 2 == 0 else [3]
                    nav._update_turn_oscillation(seq, extra)
                    with nav._lock:
                        if len(nav._turn_history) > 6:
                            raise AssertionError(f"_turn_history exceeded bound: {len(nav._turn_history)}")
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
