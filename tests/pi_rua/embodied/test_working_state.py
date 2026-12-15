"""Unit and integration tests for Tier-1 online WorkingStateLedger (M1)."""
from __future__ import annotations

import unittest
from unittest import mock

from pi_rua.core.contracts import (
    ActionReply,
    ArmDescription,
    ArmState,
    EnvironmentDescription,
    EnvironmentState,
    EpisodeInfo,
    Pose,
    RequestIdentity,
)
from pi_rua.core.tool_contracts import CompactContext
from pi_rua.embodied.manipulation.provider import GripperTools
from pi_rua.embodied.manipulation.working_state import (
    WorkingStateLedger,
    _extract_snapshot_state_version,
    _is_empty_grasp,
    extract_anchored_points,
)
from pi_rua.embodied.perception.grounding_subloop import GroundTargetToolConfig
from pi_rua.embodied.perception.provider import SceneTools
from pi_rua.embodied.presentation import (
    compact_motion_payload,
    compact_move_payload,
)
from pi_rua.runtime.tools.toolkit import ToolOutput


def _move_fb(
    *,
    arm: str = "main",
    stop_reason: str = "pose_reached",
    pose_reached: bool = True,
    target_pos: list[float] | tuple[float, float, float] = (0.1, 0.2, 0.3),
    actual_pos: list[float] | tuple[float, float, float] = (0.1, 0.2, 0.3),
    steps_executed: int = 5,
    stop_evidence: dict | None = None,
) -> dict:
    return {
        "stop_reason": stop_reason,
        "steps_executed": steps_executed,
        "pose_reached": pose_reached,
        "stop_evidence": stop_evidence,
        "arms": {
            arm: {
                "pose_reached": pose_reached,
                "target_position": list(target_pos),
                "actual_position": list(actual_pos),
                "target_pose": [*target_pos, 0.0, 0.0, 0.0],
                "actual_pose": [*actual_pos, 0.0, 0.0, 0.0],
            }
        },
    }


def _make_env_state(pos: tuple[float, float, float], sv: int, *, gripper: float = 1.0) -> EnvironmentState:
    return EnvironmentState(
        arms={
            "main": ArmState(
                control_pose=Pose(position=pos, quaternion=(1.0, 0.0, 0.0, 0.0)),
                gripper=gripper,
                gripper_command=gripper,
            )
        },
        state_version=sv,
        native_steps=sv,
        ended=False,
    )


class _StubEnvClient:
    """Minimal EnvironmentClient stub returning real ActionReply objects."""

    def __init__(self, initial_state: EnvironmentState) -> None:
        self.info = EpisodeInfo(
            episode_id="ep-m1-test",
            task="test-task",
            integration="test",
            environment=EnvironmentDescription(
                arms=[
                    ArmDescription(
                        name="main",
                        control_frame="world",
                        grasp_site_description="grasp site",
                        rotation_radius_m=0.05,
                    )
                ],
                cameras=[],
                control_frequency_hz=10.0,
                max_episode_steps=100,
            ),
        )
        self.state = initial_state
        self._seq = 0

    def step(self, request):
        self._seq += 1
        before = self.state.model_copy(deep=True)
        # Arm is physically blocked: position barely moves so MotionExecutor detects stall.
        after = _make_env_state(before.arms["main"].control_pose.position, before.state_version + 1)
        self.state = after
        return ActionReply(
            identity=RequestIdentity(
                episode_id=self.info.episode_id,
                request_id=f"req-{self._seq}",
                sequence=self._seq,
            ),
            state_before=before,
            state_after=after,
            feedback={"accepted": True, "diagnostics": {}},
            snapshot=None,
        )


class _StubEpisode:
    def __init__(self, env_client: _StubEnvClient) -> None:
        self.env = env_client
        self.description = env_client.info
        self.state = env_client.state.model_copy(deep=True)
        self.remaining_steps = 100
        self.artifact_mirror = None

    def require_active(self) -> None:
        pass

    def accept_primitive(self, reply: ActionReply) -> None:
        self.state = reply.state_after.model_copy(deep=True)

    def publish(self, reply: ActionReply) -> None:
        self.state = reply.state_after.model_copy(deep=True)


class TestWorkingStateLedger(unittest.TestCase):
    def test_healthy_and_single_failure_are_silent(self) -> None:
        ws = WorkingStateLedger()
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(stop_reason="pose_reached", pose_reached=True),
                start_positions={"main": (0.0, 0.0, 0.2)},
                end_positions={"main": (0.1, 0.2, 0.3)},
                end_state_version=1,
            )
        )
        # First isolated stall stays silent.
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=[0.1, 0.3, 0.3],
                    actual_pos=[0.1, 0.205, 0.3],
                ),
                start_positions={"main": (0.1, 0.2, 0.3)},
                end_positions={"main": (0.1, 0.205, 0.3)},
                end_state_version=2,
            )
        )

    def test_repeated_stall_emits_alert_and_resets_after_progress(self) -> None:
        ws = WorkingStateLedger()
        # Stall 1 (silent)
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=[0.1, 0.35, 0.3],
                    actual_pos=[0.1, 0.205, 0.3],
                ),
                start_positions={"main": (0.1, 0.2, 0.3)},
                end_positions={"main": (0.1, 0.205, 0.3)},
                end_state_version=1,
            )
        )
        # Stall 2 along same direction with joint_limit_pinned -> alerts
        alert = ws.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=[0.1, 0.36, 0.3],
                actual_pos=[0.1, 0.207, 0.3],
                stop_evidence={
                    "arm": "main",
                    "cause_hint": "joint_limit_pinned",
                    "failures": {"main": {"cause_hint": "joint_limit_pinned"}},
                },
            ),
            start_positions={"main": (0.1, 0.205, 0.3)},
            end_positions={"main": (0.1, 0.207, 0.3)},
            end_state_version=2,
        )
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert["kind"], "repeated_motion_failure")
        self.assertEqual(alert["arm"], "main")
        self.assertEqual(alert["streak"], 2)
        self.assertTrue(alert["same_direction"])
        self.assertEqual(alert["cause_hint"], "joint_limit_pinned")
        self.assertIn("Joint/wrist limit", alert["guidance"])
        self.assertEqual(len(alert["taboo_targets_xyz"]), 2)

        # Successful move resets streak so next single stall is silent again
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="pose_reached",
                    pose_reached=True,
                    target_pos=[0.0, 0.1, 0.4],
                    actual_pos=[0.0, 0.1, 0.4],
                ),
                start_positions={"main": (0.1, 0.207, 0.3)},
                end_positions={"main": (0.0, 0.1, 0.4)},
                end_state_version=3,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=[0.0, 0.1, 0.1],
                    actual_pos=[0.0, 0.1, 0.39],
                ),
                start_positions={"main": (0.0, 0.1, 0.4)},
                end_positions={"main": (0.0, 0.1, 0.39)},
                end_state_version=4,
            )
        )

    def test_repeated_planning_rejected(self) -> None:
        ws = WorkingStateLedger()
        fb = _move_fb(
            stop_reason="planning_rejected",
            pose_reached=False,
            steps_executed=0,
            target_pos=[0.9, 0.9, 0.5],
            actual_pos=[0.1, 0.1, 0.3],
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                fb,
                start_positions={"main": (0.1, 0.1, 0.3)},
                end_positions={"main": (0.1, 0.1, 0.3)},
                end_state_version=1,
            )
        )
        alert = ws.record_motion(
            "move",
            fb,
            start_positions={"main": (0.1, 0.1, 0.3)},
            end_positions={"main": (0.1, 0.1, 0.3)},
            end_state_version=1,
        )
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert["kind"], "repeated_motion_failure")
        self.assertEqual(alert["stop_reason"], "planning_rejected")
        self.assertEqual(alert["streak"], 2)

    def test_dual_arm_failures_attribution_never_blames_bystander_arm(self) -> None:
        """B3: MotionExecutor places per-arm stall diagnostics in stop_evidence['failures']; bystander arm is never blamed."""
        ws = WorkingStateLedger()
        # Left stalls early; right was mid-transit so right.pose_reached is False and barely moved yet.
        left_only_stall = {
            "stop_reason": "stalled",
            "steps_executed": 4,
            "pose_reached": False,
            "stop_evidence": {
                "arm": "left",
                "cause_hint": "joint_limit_pinned",
                "failures": {
                    "left": {
                        "stop_reason": "stalled",
                        "cause_hint": "joint_limit_pinned",
                    }
                },
            },
            "arms": {
                "left": {
                    "pose_reached": False,
                    "target_position": [-0.2, 0.1, 0.2],
                    "actual_position": [-0.1, 0.1, 0.2],
                },
                "right": {
                    "pose_reached": False,
                    "target_position": [0.3, 0.1, 0.2],
                    "actual_position": [0.205, 0.1, 0.2],
                },
            },
        }
        # Stall 1 on left -> silent; bystander right must NOT get streak=1.
        self.assertIsNone(
            ws.record_motion(
                "move",
                left_only_stall,
                start_positions={"left": (-0.1, 0.1, 0.2), "right": (0.2, 0.1, 0.2)},
                end_positions={"left": (-0.1, 0.1, 0.2), "right": (0.205, 0.1, 0.2)},
                end_state_version=1,
            )
        )
        # Stall 2 on left -> ONLY left alerts; bystander right still NOT blamed!
        alert = ws.record_motion(
            "move",
            left_only_stall,
            start_positions={"left": (-0.1, 0.1, 0.2), "right": (0.205, 0.1, 0.2)},
            end_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_state_version=2,
        )
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert["kind"], "repeated_motion_failure")
        self.assertEqual(alert["arm"], "left")
        self.assertEqual(alert["cause_hint"], "joint_limit_pinned")

        # Planning rejection attributed solely to left also never blames right
        left_reject = {
            "stop_reason": "planning_rejected",
            "steps_executed": 0,
            "pose_reached": False,
            "stop_evidence": {"reason": "ik_failed", "arm": "left", "arms": {"left": {"ik_status": "failed"}}},
            "arms": {
                "left": {"pose_reached": False, "target_position": [-0.9, 0.1, 0.2], "actual_position": [-0.1, 0.1, 0.2]},
                "right": {"pose_reached": False, "target_position": [0.3, 0.1, 0.2], "actual_position": [0.21, 0.1, 0.2]},
            },
        }
        rej_alert = ws.record_motion(
            "move",
            left_reject,
            start_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_state_version=2,
        )
        assert rej_alert is not None
        self.assertEqual(rej_alert["kind"], "repeated_motion_failure")
        self.assertEqual(rej_alert["arm"], "left")

        # Now BOTH arms appear in stop_evidence['failures'] with distinct cause_hints
        both_fail = {
            "stop_reason": "stalled",
            "steps_executed": 4,
            "pose_reached": False,
            "stop_evidence": {
                "arm": "left",
                "cause_hint": "joint_limit_pinned",
                "failures": {
                    "left": {"stop_reason": "stalled", "cause_hint": "joint_limit_pinned"},
                    "right": {"stop_reason": "stalled", "cause_hint": "external_collision_joints_free"},
                },
            },
            "arms": {
                "left": {"pose_reached": False, "target_position": [-0.2, 0.1, 0.2], "actual_position": [-0.1, 0.1, 0.2]},
                "right": {"pose_reached": False, "target_position": [0.3, 0.1, 0.2], "actual_position": [0.21, 0.1, 0.2]},
            },
        }
        # First real failure on right -> right streak becomes 1 (proving it was 0 before!), only left alerts
        a1 = ws.record_motion(
            "move",
            both_fail,
            start_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_state_version=3,
        )
        assert a1 is not None
        self.assertEqual(a1["kind"], "repeated_motion_failure")
        self.assertEqual(a1["arm"], "left")

        # Second real failure on right -> both alert with their own distinct cause_hints
        a2 = ws.record_motion(
            "move",
            both_fail,
            start_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_state_version=4,
        )
        assert a2 is not None
        self.assertEqual(a2["kind"], "multi_arm_alerts")
        by_arm = {item["arm"]: item for item in a2["alerts"]}
        self.assertEqual(set(by_arm.keys()), {"left", "right"})
        self.assertEqual(by_arm["left"]["cause_hint"], "joint_limit_pinned")
        self.assertEqual(by_arm["right"]["cause_hint"], "external_collision_joints_free")

        # Dual-arm failure where right has a distinct stop_reason and no cause_hint:
        # must report right's own stop_reason and never leak left's top-level cause_hint.
        mixed_fail = {
            "stop_reason": "stalled",
            "steps_executed": 4,
            "pose_reached": False,
            "stop_evidence": {
                "cause_hint": "joint_limit_pinned",
                "failures": {
                    "left": {"stop_reason": "stalled", "cause_hint": "joint_limit_pinned"},
                    "right": {"stop_reason": "diverging"},
                },
            },
            "arms": {
                "left": {"pose_reached": False, "target_position": [-0.2, 0.1, 0.2], "actual_position": [-0.1, 0.1, 0.2]},
                "right": {"pose_reached": False, "target_position": [0.3, 0.1, 0.2], "actual_position": [0.21, 0.1, 0.2]},
            },
        }
        a3 = ws.record_motion(
            "move",
            mixed_fail,
            start_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_positions={"left": (-0.1, 0.1, 0.2), "right": (0.21, 0.1, 0.2)},
            end_state_version=5,
        )
        assert a3 is not None
        self.assertEqual(a3["kind"], "multi_arm_alerts")
        by_arm3 = {item["arm"]: item for item in a3["alerts"]}
        self.assertEqual(by_arm3["left"]["cause_hint"], "joint_limit_pinned")
        self.assertNotIn("cause_hint", by_arm3["right"])
        self.assertEqual(by_arm3["right"]["stop_reason"], "diverging")

    def test_empty_grasp_persists_across_release_and_handles_guidance_and_fixed_gripper(self) -> None:
        """B4 + Refinement 1 + Refinement 4."""
        ws = WorkingStateLedger()
        empty_grasp = {
            "steps_executed": 6,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 0.0}},
        }
        # Fixed gripper (opening_status="unavailable") must NEVER be flagged as empty grasp
        fixed_grasp = {
            "steps_executed": 6,
            "stop_reason": "opening_unavailable",
            "arms": {"main": {"opening_status": "unavailable", "target_gripper": 0.0}},
        }
        for sv in (1, 2):
            self.assertIsNone(
                ws.record_motion("grasp", fixed_grasp, end_positions={"main": (0.1, 0.0, 0.8)}, end_state_version=sv)
            )

        # Empty grasp 1 -> silent
        self.assertIsNone(
            ws.record_motion("grasp", empty_grasp, end_positions={"main": (0.12, -0.05, 0.85)}, end_state_version=3)
        )
        # Re-opening via release must NOT clear empty_grasp_streak or positions (B4)
        self.assertIsNone(
            ws.record_motion(
                "release",
                {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "reached"}}},
                end_positions={"main": (0.12, -0.05, 0.85)},
                end_state_version=4,
            )
        )
        # Empty grasp 2 at same spot -> triggers alert with near_previous_attempt=True
        alert_near = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": (0.125, -0.048, 0.85)}, end_state_version=5
        )
        assert alert_near is not None
        self.assertEqual(alert_near["kind"], "repeated_empty_grasp")
        self.assertEqual(alert_near["streak"], 2)
        self.assertTrue(alert_near["near_previous_attempt"])
        self.assertIn("same coordinates", alert_near["guidance"])

        # Empty grasp 3 far away -> near_previous_attempt=False, guidance must NOT claim "same coordinates"
        alert_far = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": (0.35, 0.25, 0.85)}, end_state_version=6
        )
        assert alert_far is not None
        self.assertEqual(alert_far["kind"], "repeated_empty_grasp")
        self.assertEqual(alert_far["streak"], 3)
        self.assertFalse(alert_far["near_previous_attempt"])
        self.assertNotIn("same coordinates", alert_far["guidance"])
        self.assertNotIn("near this pose", alert_far["guidance"])

        # Non-empty grasp (opening stalled on held object) clears streak and history
        held_grasp = {
            "steps_executed": 6,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", held_grasp, end_positions={"main": (0.35, 0.25, 0.85)}, end_state_version=7)
        )
        # Next single empty grasp at the earlier spot is silent again
        self.assertIsNone(
            ws.record_motion("grasp", empty_grasp, end_positions={"main": (0.125, -0.048, 0.85)}, end_state_version=8)
        )

    def test_localization_is_silent_and_fresh_relocalization_clears_stale_warning(self) -> None:
        """B5 + Refinement 2: record_localization never spams alerts; fresh re-localization suppresses stale_anchor_warning."""
        ws = WorkingStateLedger()
        # Locate object at sv=1 using real triangulate geometry shape
        self.assertIsNone(
            ws.record_localization(
                {
                    "method": "triangulate",
                    "state_version": 1,
                    "geometry": {"valid": True, "point_xyz": [0.15, 0.25, 0.82]},
                },
                source="locate:triangulate",
                current_state_version=1,
            )
        )
        # Real physical mutation (pick at distant origin then release near the localized object) at sv=2
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {"steps_executed": 4, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "stalled"}}},
                end_positions={"main": (-0.10, 0.25, 0.82)},
                end_state_version=2,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "release",
                {"steps_executed": 4, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "reached"}}},
                end_positions={"main": (0.15, 0.25, 0.82)},
                end_state_version=2,
            )
        )
        # Empty grasp 1 at sv=3 (silent; empty grasps do not record mutations)
        empty_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", empty_grasp, end_positions={"main": (0.15, 0.25, 0.82)}, end_state_version=3)
        )
        # Querying historical snapshot sv=1 (e.g. static placement target) MUST remain silent (Refinement 2)
        self.assertIsNone(
            ws.record_localization(
                {
                    "method": "project",
                    "state_version": 1,
                    "points_xyz": [[0.40, -0.20, 0.80]],
                    "projections": {"cam0": [{"in_front": True, "in_bounds": True}]},
                },
                source="locate:project",
                current_state_version=3,
            )
        )
        # Empty grasp 2 near stale sv=1 anchor -> includes stale_anchor_warning
        grasp_alert = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": (0.155, 0.25, 0.82)}, end_state_version=4
        )
        assert grasp_alert is not None
        self.assertIn("stale_anchor_warning", grasp_alert)
        self.assertIn("state_version 1", grasp_alert["stale_anchor_warning"])

        # Now model re-localizes the SAME coordinate from fresh snapshot sv=4 (>= last_mutation_sv=4)
        self.assertIsNone(
            ws.record_localization(
                {
                    "method": "triangulate",
                    "state_version": 4,
                    "geometry": {"valid": True, "point_xyz": [0.152, 0.25, 0.82]},
                },
                source="locate:triangulate",
                current_state_version=4,
            )
        )
        # Empty grasp 3 near that re-localized coordinate -> NO false stale_anchor_warning (B5)!
        grasp_alert_fresh = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": (0.152, 0.25, 0.82)}, end_state_version=5
        )
        assert grasp_alert_fresh is not None
        self.assertEqual(grasp_alert_fresh["kind"], "repeated_empty_grasp")
        self.assertNotIn("stale_anchor_warning", grasp_alert_fresh)

        # Even if a later historical query at sv=1 touches the same coordinate AFTER a fresh sv=5
        # localization, the fresh anchor in the deque still prevents false stale_anchor_warning.
        ws.record_localization(
            {"method": "triangulate", "state_version": 5, "geometry": {"valid": True, "point_xyz": [0.152, 0.25, 0.82]}},
            source="locate:triangulate",
            current_state_version=5,
        )
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": [0.152, 0.25, 0.82]}},
            source="locate:triangulate",
            current_state_version=5,
        )
        self.assertIsNone(ws._stale_anchor_near((0.152, 0.25, 0.82)))

        # Repeated motion failure near an anchor predating a global subtask mutation emits stale_anchor_warning,
        # and re-localizing from a fresh snapshot clears it on subsequent motion failures too.
        ws2 = WorkingStateLedger()
        ws2.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": [0.25, 0.10, 0.80]}},
            source="locate:triangulate",
            current_state_version=1,
        )
        ws2.record_motion(
            "move",
            _move_fb(
                stop_reason="subtask_advanced",
                pose_reached=False,
                steps_executed=4,
                target_pos=[0.10, 0.10, 0.80],
                actual_pos=[0.10, 0.10, 0.80],
            ),
            end_state_version=2,
        )
        stall_fb = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=[0.255, 0.10, 0.80],
            actual_pos=[0.10, 0.10, 0.80],
        )
        self.assertIsNone(
            ws2.record_motion(
                "move",
                stall_fb,
                start_positions={"main": (0.10, 0.10, 0.80)},
                end_positions={"main": (0.10, 0.10, 0.80)},
                end_state_version=3,
            )
        )
        move_alert_stale = ws2.record_motion(
            "move",
            stall_fb,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=4,
        )
        assert move_alert_stale is not None
        self.assertEqual(move_alert_stale["kind"], "repeated_motion_failure")
        self.assertIn("stale_anchor_warning", move_alert_stale)
        self.assertIn("state_version 1", move_alert_stale["stale_anchor_warning"])

        ws2.record_localization(
            {"method": "triangulate", "state_version": 4, "geometry": {"valid": True, "point_xyz": [0.255, 0.10, 0.80]}},
            source="locate:triangulate",
            current_state_version=4,
        )
        self.assertIsNone(ws2._stale_anchor_near((0.255, 0.10, 0.80)))
        move_alert_fresh = ws2.record_motion(
            "move",
            stall_fb,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=5,
        )
        assert move_alert_fresh is not None
        self.assertEqual(move_alert_fresh["kind"], "repeated_motion_failure")
        self.assertNotIn("stale_anchor_warning", move_alert_fresh)

    def test_extract_real_perception_payload_contracts(self) -> None:
        """B2: verify _extract_3d_points and _extract_snapshot_state_version against all real perception methods."""
        # 1. triangulate (valid vs invalid)
        tri_valid = {
            "method": "triangulate",
            "state_version": 5,
            "state_versions": [2, 5],
            "geometry": {"valid": True, "point_xyz": [0.1, 0.2, 0.3]},
        }
        self.assertEqual(
            extract_anchored_points(tri_valid, default_sv=_extract_snapshot_state_version(tri_valid)),
            [((0.1, 0.2, 0.3), 2)],
        )
        self.assertEqual(_extract_snapshot_state_version(tri_valid), 2)

        tri_invalid = {
            "method": "triangulate",
            "state_version": 5,
            "geometry": {"valid": False, "reasons": ["inconsistent_reprojection"], "point_xyz": [0.1, 0.2, 0.3]},
        }
        self.assertEqual(
            extract_anchored_points(tri_invalid, default_sv=_extract_snapshot_state_version(tri_invalid)),
            [],
        )

        # 2. batch triangulate with nested points[i].state_versions
        tri_batch = {
            "method": "triangulate",
            "state_version": 7,
            "points": [
                {"state_version": 7, "state_versions": [1, 7], "geometry": {"valid": True, "point_xyz": [0.1, 0.1, 0.8]}},
                {"state_version": 6, "geometry": {"valid": False, "point_xyz": [9.0, 9.0, 9.0]}},
                {"state_version": 7, "geometry": {"valid": True, "point_xyz": [0.5, 0.5, 0.8]}},
            ],
        }
        self.assertEqual(
            extract_anchored_points(tri_batch, default_sv=_extract_snapshot_state_version(tri_batch)),
            [((0.1, 0.1, 0.8), 1), ((0.5, 0.5, 0.8), 7)],
        )
        self.assertEqual(_extract_snapshot_state_version(tri_batch), 1)

        # Verify per-item state_version preservation in batch triangulate:
        # point 0 (sv=1) is stale after global subtask mutation at sv=4, while point 2 (sv=7) is fresh!
        ws = WorkingStateLedger()
        ws.record_motion(
            "move",
            _move_fb(
                stop_reason="subtask_advanced",
                pose_reached=False,
                steps_executed=4,
                target_pos=[0.0, 0.0, 0.8],
                actual_pos=[0.0, 0.0, 0.8],
            ),
            end_state_version=4,
        )
        ws.record_localization(tri_batch, source="locate:triangulate", current_state_version=7)
        self.assertIsNotNone(ws._stale_anchor_near((0.1, 0.1, 0.8)))
        self.assertIsNone(ws._stale_anchor_near((0.5, 0.5, 0.8)))

        # 3. pixels (geometry.valid is a list of bools, coordinates in geometry.points_xyz & median_xyz)
        pixels_payload = {
            "method": "pixels",
            "state_version": 3,
            "geometry": {
                "valid": [True, False],
                "points_xyz": [[0.2, 0.3, 0.75]],
                "median_xyz": [0.2, 0.3, 0.75],
            },
        }
        self.assertEqual(
            extract_anchored_points(pixels_payload, default_sv=_extract_snapshot_state_version(pixels_payload)),
            [((0.2, 0.3, 0.75), 3)],
        )
        self.assertEqual(_extract_snapshot_state_version(pixels_payload), 3)
        pixels_all_invalid = {
            "method": "pixels",
            "state_version": 3,
            "geometry": {"valid": [False, False], "points_xyz": [], "median_xyz": [0.2, 0.3, 0.75]},
        }
        self.assertEqual(
            extract_anchored_points(
                pixels_all_invalid,
                default_sv=_extract_snapshot_state_version(pixels_all_invalid),
            ),
            [],
        )

        # 4. segment (geometry.median_xyz gated by geometry_valid)
        seg_valid = {
            "method": "segment",
            "state_version": 4,
            "found": True,
            "geometry_valid": True,
            "geometry": {"median_xyz": [0.3, -0.1, 0.82]},
        }
        self.assertEqual(
            extract_anchored_points(seg_valid, default_sv=_extract_snapshot_state_version(seg_valid)),
            [((0.3, -0.1, 0.82), 4)],
        )

        seg_invalid = {**seg_valid, "geometry_valid": False}
        self.assertEqual(
            extract_anchored_points(seg_invalid, default_sv=_extract_snapshot_state_version(seg_invalid)),
            [],
        )

        # 5. project (top-level points_xyz filtered by projections visibility)
        proj_payload = {
            "method": "project",
            "state_version": 6,
            "points_xyz": [[0.11, 0.22, 0.83], [5.0, 5.0, 5.0]],
            "projections": {
                "cam0": [
                    {"in_front": True, "in_bounds": True},
                    {"in_front": True, "in_bounds": False},
                ]
            },
        }
        self.assertEqual(
            extract_anchored_points(proj_payload, default_sv=_extract_snapshot_state_version(proj_payload)),
            [((0.11, 0.22, 0.83), 6)],
        )

        # 6. epipolar (cross-snapshot state_versions min extracted; ray samples do not pollute anchors)
        epi_payload = {
            "method": "epipolar",
            "state_version": 7,
            "state_versions": [2, 7],
            "samples": [{"id": 1, "pixel": [100, 120], "point_xyz": [0.1, 0.2, 0.8]}],
        }
        self.assertEqual(_extract_snapshot_state_version(epi_payload), 2)
        self.assertEqual(
            extract_anchored_points(epi_payload, default_sv=_extract_snapshot_state_version(epi_payload)),
            [],
        )

        # 7. ground_target (image_state_version + point_3d; skips unverified / not_visible)
        gt_payload = {"status": "ok", "image_state_version": 8, "point_3d": [0.4, -0.2, 0.79], "verified_by_project": True}
        self.assertEqual(
            extract_anchored_points(gt_payload, default_sv=_extract_snapshot_state_version(gt_payload)),
            [((0.4, -0.2, 0.79), 8)],
        )
        self.assertEqual(_extract_snapshot_state_version(gt_payload), 8)
        self.assertEqual(
            extract_anchored_points(
                {"status": "ok", "image_state_version": 8, "point_3d": [0.4, -0.2, 0.79], "verified_by_project": False},
                default_sv=8,
            ),
            [],
        )
        self.assertEqual(
            extract_anchored_points(
                {"status": "not_visible", "image_state_version": 8, "point_3d": [0.4, -0.2, 0.79]},
                default_sv=8,
            ),
            [],
        )

    def test_subtask_advanced_clears_state_and_native_end_never_alerts(self) -> None:
        """Refinement 3: subtask_advanced clears streaks/taboo; native_end & subtask_advanced never emit alerts."""
        ws = WorkingStateLedger()
        # Accumulate 1 stall and 1 empty grasp in subtask 1
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(stop_reason="stalled", pose_reached=False, target_pos=[0.1, 0.3, 0.3], actual_pos=[0.1, 0.2, 0.3]),
                start_positions={"main": (0.1, 0.2, 0.3)},
                end_positions={"main": (0.1, 0.2, 0.3)},
                end_state_version=1,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "reached"}}},
                end_positions={"main": (0.1, 0.2, 0.3)},
                end_state_version=2,
            )
        )
        # Even if a second empty grasp finishes with native_end, NO alert is emitted
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {"steps_executed": 5, "stop_reason": "native_end", "arms": {"main": {"opening_status": "reached"}}},
                end_positions={"main": (0.1, 0.2, 0.3)},
                end_state_version=3,
            )
        )
        # Advancing subtask clears all per-arm streaks and taboo history without emitting alert
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(stop_reason="subtask_advanced", pose_reached=False, target_pos=[0.1, 0.3, 0.3], actual_pos=[0.1, 0.2, 0.3]),
                start_positions={"main": (0.1, 0.2, 0.3)},
                end_positions={"main": (0.1, 0.2, 0.3)},
                end_state_version=4,
            )
        )
        # In subtask 2, a single stall and a single empty grasp at the same coordinates must both be silent!
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(stop_reason="stalled", pose_reached=False, target_pos=[0.1, 0.3, 0.3], actual_pos=[0.1, 0.2, 0.3]),
                start_positions={"main": (0.1, 0.2, 0.3)},
                end_positions={"main": (0.1, 0.2, 0.3)},
                end_state_version=5,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "reached"}}},
                end_positions={"main": (0.1, 0.2, 0.3)},
                end_state_version=6,
            )
        )

    def test_gripper_tools_run_motion_program_with_real_action_reply(self) -> None:
        """B1 integration test: GripperTools._run_motion_program reads reply.state_after from a real ActionReply."""
        env_client = _StubEnvClient(_make_env_state((0.1, 0.2, 0.3), sv=0))
        episode = _StubEpisode(env_client)
        ws = WorkingStateLedger()
        tools = GripperTools(episode, raw_outputs=True, working_state=ws)

        # Disabled working_state leaves system prompt untouched (zero baseline drift)
        tools_off = GripperTools(episode, raw_outputs=True, working_state=None)
        prompt_off = " ".join(c.system for c in tools_off.prompt_contributions)
        self.assertNotIn("working_state_alert", prompt_off)

        # Prompt contribution mentions working_state_alert on feedback, not stale_snapshot_localization
        prompt_text = " ".join(c.system for c in tools.prompt_contributions)
        self.assertIn("working_state_alert", prompt_text)
        self.assertNotIn("localization output", prompt_text)
        self.assertNotIn("stale_snapshot_localization", prompt_text)

        # First blocked move stalls -> silent (no AttributeError on ActionReply.state_after!)
        out1 = tools.move(targets=[{"arm": "main", "position": [0.1, 0.35, 0.3]}], max_steps=10)
        self.assertEqual(out1.extra["feedback"]["stop_reason"], "stalled")
        self.assertNotIn("working_state_alert", out1.extra["feedback"])

        # Second blocked move along same direction stalls -> emits working_state_alert
        out2 = tools.move(targets=[{"arm": "main", "position": [0.1, 0.36, 0.3]}], max_steps=10)
        self.assertEqual(out2.extra["feedback"]["stop_reason"], "stalled")
        alert = out2.extra["feedback"].get("working_state_alert")
        self.assertIsNotNone(alert)
        assert alert is not None
        self.assertEqual(alert["kind"], "repeated_motion_failure")
        self.assertEqual(alert["arm"], "main")
        self.assertEqual(alert["streak"], 2)
        self.assertTrue(alert["same_direction"])

    def test_scene_tools_locate_silently_records_anchors_without_mutating_output(self) -> None:
        """Refinement 2 integration test: SceneTools.locate never injects working_state_alert into locate outputs."""
        env_client = _StubEnvClient(_make_env_state((0.1, 0.2, 0.3), sv=5))
        episode = _StubEpisode(env_client)
        ws = WorkingStateLedger()
        # Mutate world globally at sv=3 (subtask_advanced)
        ws.record_motion(
            "move",
            _move_fb(
                stop_reason="subtask_advanced",
                pose_reached=False,
                steps_executed=4,
                target_pos=[0.1, 0.2, 0.3],
                actual_pos=[0.1, 0.2, 0.3],
            ),
            end_state_version=3,
        )
        scene_tools = SceneTools(
            episode,
            allowed_locate_methods=("triangulate",),
            ground_target_config=GroundTargetToolConfig(enabled=True),
            working_state=ws,
        )
        fake_output = ToolOutput(
            extra={
                "method": "triangulate",
                "state_version": 1,
                "geometry": {"valid": True, "point_xyz": [0.2, 0.3, 0.8]},
            }
        )
        with mock.patch("pi_rua.embodied.perception.provider.locate", return_value=fake_output):
            out = scene_tools.locate(method="triangulate", snapshot_id="s1", observations=[])
        self.assertNotIn("working_state_alert", out.extra)
        # Anchor WAS silently recorded at sv=1 (stale relative to mutation@sv3)
        self.assertIsNotNone(ws._stale_anchor_near((0.2, 0.3, 0.8)))

        fake_gt_output = ToolOutput(
            extra={
                "status": "ok",
                "image_state_version": 2,
                "point_3d": [0.45, -0.15, 0.78],
                "verified_by_project": True,
            }
        )
        with mock.patch("pi_rua.embodied.perception.provider.run_grounding_subloop", return_value=fake_gt_output):
            gt_out = scene_tools.ground_target(target_description="red mug rim")
        self.assertNotIn("working_state_alert", gt_out.extra)
        self.assertIsNotNone(ws._stale_anchor_near((0.45, -0.15, 0.78)))

    def test_presentation_preserves_working_state_alert(self) -> None:
        alert = {
            "kind": "repeated_motion_failure",
            "arm": "main",
            "streak": 2,
            "stop_reason": "stalled",
            "guidance": "Change direction.",
        }
        move_payload = {
            "state": {"native_steps": 10, "state_version": 2, "ended": False, "arms": {}},
            "feedback": {
                "stop_reason": "stalled",
                "steps_executed": 4,
                "arms": {},
                "working_state_alert": alert,
            },
        }
        ctx = CompactContext(state_version=2)
        compacted_move = compact_move_payload(move_payload, ctx)
        self.assertEqual(compacted_move["feedback"]["working_state_alert"], alert)

        compacted_motion = compact_motion_payload(move_payload, ctx)
        self.assertEqual(compacted_motion["feedback"]["working_state_alert"], alert)

    def test_contact_stalled_and_diverging_do_not_invalidate_anchors(self) -> None:
        """Stove knob scenario: contact_stalled / diverging on static fixtures must never trigger stale_anchor_warning."""
        ws = WorkingStateLedger()
        knob_xyz = (0.20, 0.30, 0.85)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(knob_xyz)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        stall_fb = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=knob_xyz,
            actual_pos=(0.20, 0.25, 0.85),
            steps_executed=6,
        )
        div_fb = _move_fb(
            stop_reason="diverging",
            pose_reached=False,
            target_pos=knob_xyz,
            actual_pos=(0.20, 0.25, 0.85),
            steps_executed=6,
        )
        # First stall -> silent, does NOT record a mutation
        self.assertIsNone(
            ws.record_motion(
                "move",
                stall_fb,
                start_positions={"main": (0.20, 0.25, 0.85)},
                end_positions={"main": (0.20, 0.25, 0.85)},
                end_state_version=2,
            )
        )
        self.assertIsNone(ws._stale_anchor_near(knob_xyz))

        # Second stall -> alerts, but NO stale_anchor_warning
        alert2 = ws.record_motion(
            "move",
            stall_fb,
            start_positions={"main": (0.20, 0.25, 0.85)},
            end_positions={"main": (0.20, 0.25, 0.85)},
            end_state_version=3,
        )
        assert alert2 is not None
        self.assertEqual(alert2["kind"], "repeated_motion_failure")
        self.assertNotIn("stale_anchor_warning", alert2)
        self.assertIsNone(ws._stale_anchor_near(knob_xyz))

        # Diverging at streak=3 -> cause changed so full alert emits, still NO stale_anchor_warning
        alert3 = ws.record_motion(
            "move",
            div_fb,
            start_positions={"main": (0.20, 0.25, 0.85)},
            end_positions={"main": (0.20, 0.25, 0.85)},
            end_state_version=4,
        )
        assert alert3 is not None
        self.assertEqual(alert3["stop_reason"], "diverging")
        self.assertNotIn("stale_anchor_warning", alert3)
        self.assertIsNone(ws._stale_anchor_near(knob_xyz))

    def test_empty_grasp_does_not_invalidate_anchors(self) -> None:
        """Empty grasps (opening_status='reached') do not touch the object and must not mark anchors stale."""
        ws = WorkingStateLedger()
        obj_xyz = (0.15, 0.25, 0.82)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(obj_xyz)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        empty_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", empty_grasp, end_positions={"main": obj_xyz}, end_state_version=2)
        )
        self.assertIsNone(ws._stale_anchor_near(obj_xyz))

        alert = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": (0.155, 0.25, 0.82)}, end_state_version=3
        )
        assert alert is not None
        self.assertEqual(alert["kind"], "repeated_empty_grasp")
        self.assertNotIn("stale_anchor_warning", alert)
        self.assertIsNone(ws._stale_anchor_near(obj_xyz))

        # Non-empty grasp (opening_status='stalled') DOES record a local mutation
        held_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", held_grasp, end_positions={"main": obj_xyz}, end_state_version=4)
        )
        stale = ws._stale_anchor_near(obj_xyz)
        self.assertIsNotNone(stale)
        assert stale is not None
        self.assertEqual(stale[0].state_version, 1)
        self.assertEqual(stale[1], "grasp@sv4")

    def test_spatial_proximity_mutation_list_pick_a_release_b_static_c(self) -> None:
        """Pick A then release at B: A stays stale (list not overwritten by B), while distant static container C stays fresh."""
        ws = WorkingStateLedger()
        pos_a = (0.10, 0.10, 0.80)
        pos_b = (0.10, 0.40, 0.80)  # 0.30 m from A
        pos_c = (0.50, 0.50, 0.80)  # >0.40 m from both A and B
        pos_near_a = (0.17, 0.10, 0.80)  # 0.07 m from A (<= 0.08 m)
        pos_outside_a = (0.24, 0.10, 0.80)  # 0.14 m from A (> 0.08 m), far from B

        for pt in (pos_a, pos_b, pos_c, pos_near_a, pos_outside_a):
            ws.record_localization(
                {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(pt)}},
                source="locate:triangulate",
                current_state_version=1,
            )

        # Pick A at sv=3 (non-empty grasp)
        ws.record_motion(
            "grasp",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "stalled"}}},
            end_positions={"main": pos_a},
            end_state_version=3,
        )
        # Release at B at sv=5
        ws.record_motion(
            "release",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "reached"}}},
            end_positions={"main": pos_b},
            end_state_version=5,
        )

        # Anchor near A is STILL stale because mutation list retains grasp@sv3
        stale_a = ws._stale_anchor_near(pos_a)
        self.assertIsNotNone(stale_a)
        assert stale_a is not None
        self.assertEqual(stale_a[1], "grasp@sv3")

        # Anchor at 0.07 m from A is stale; anchor at 0.14 m from A (>0.08 m) is NOT stale
        self.assertIsNotNone(ws._stale_anchor_near(pos_near_a))
        self.assertIsNone(ws._stale_anchor_near(pos_outside_a))

        # Anchor near B is stale from release@sv5
        stale_b = ws._stale_anchor_near(pos_b)
        self.assertIsNotNone(stale_b)
        assert stale_b is not None
        self.assertEqual(stale_b[1], "release@sv5")

        # Static container C (>0.15 m from both A and B) is NOT stale
        self.assertIsNone(ws._stale_anchor_near(pos_c))

        # Repeated motion failure targeting static container C emits NO stale_anchor_warning
        stall_c = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=pos_c,
            actual_pos=(0.45, 0.50, 0.80),
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                stall_c,
                start_positions={"main": (0.45, 0.50, 0.80)},
                end_positions={"main": (0.45, 0.50, 0.80)},
                end_state_version=6,
            )
        )
        alert_c = ws.record_motion(
            "move",
            stall_c,
            start_positions={"main": (0.45, 0.50, 0.80)},
            end_positions={"main": (0.45, 0.50, 0.80)},
            end_state_version=7,
        )
        assert alert_c is not None
        self.assertNotIn("stale_anchor_warning", alert_c)

    def test_bimanual_arm_isolation_for_grasp_and_release_mutations(self) -> None:
        """Right-arm grasp/release only invalidates anchors near the right arm, leaving distant left-arm anchors fresh."""
        ws = WorkingStateLedger()
        left_pos = (-0.25, 0.10, 0.80)
        right_pos = (0.25, 0.10, 0.80)
        right_drop_pos = (0.25, 0.30, 0.80)  # 0.20 m transport from right_pos
        for pt in (left_pos, right_pos, right_drop_pos):
            ws.record_localization(
                {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(pt)}},
                source="locate:triangulate",
                current_state_version=1,
            )

        # Single-arm right grasp (end_positions carries both arms as in GripperTools._run_motion_program)
        ws.record_motion(
            "grasp",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"right": {"opening_status": "stalled"}}},
            end_positions={"left": left_pos, "right": right_pos},
            end_state_version=3,
        )
        self.assertIsNotNone(ws._stale_anchor_near(right_pos))
        self.assertIsNone(ws._stale_anchor_near(left_pos))

        # Dual-arm grasp where left closes empty and right holds an object -> left anchor stays fresh
        ws.record_motion(
            "grasp",
            {
                "steps_executed": 5,
                "stop_reason": "gripper_settled",
                "arms": {
                    "left": {"opening_status": "reached"},
                    "right": {"opening_status": "stalled"},
                },
            },
            end_positions={"left": left_pos, "right": right_pos},
            end_state_version=4,
        )
        self.assertIsNone(ws._stale_anchor_near(left_pos))
        stale_right = ws._stale_anchor_near(right_pos)
        self.assertIsNotNone(stale_right)
        assert stale_right is not None
        self.assertEqual(stale_right[1], "grasp@sv4")

        # Right-arm transport + release -> invalidates right_drop_pos, keeps right_pos committed, leaves left fresh
        ws.record_motion(
            "release",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"right": {"opening_status": "reached"}}},
            end_positions={"left": left_pos, "right": right_drop_pos},
            end_state_version=5,
        )
        self.assertIsNone(ws._stale_anchor_near(left_pos))
        stale_right2 = ws._stale_anchor_near(right_drop_pos)
        self.assertIsNotNone(stale_right2)
        assert stale_right2 is not None
        self.assertEqual(stale_right2[1], "release@sv5")

    def test_move_subtask_advanced_records_global_mutation(self) -> None:
        """move with stop_reason='subtask_advanced' records a global mutation invalidating distant anchors."""
        ws = WorkingStateLedger()
        far_anchor = (0.60, -0.40, 0.85)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(far_anchor)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="subtask_advanced",
                    pose_reached=False,
                    steps_executed=5,
                    target_pos=(0.0, 0.0, 0.80),
                    actual_pos=(0.0, 0.0, 0.80),
                ),
                start_positions={"main": (0.0, 0.0, 0.80)},
                end_positions={"main": (0.0, 0.0, 0.80)},
                end_state_version=3,
            )
        )
        stale = ws._stale_anchor_near(far_anchor)
        self.assertIsNotNone(stale)
        assert stale is not None
        self.assertEqual(stale[0].state_version, 1)
        self.assertEqual(stale[1], "move_subtask@sv3")

        # Fresh re-localization at sv=3 clears global staleness
        ws.record_localization(
            {"method": "triangulate", "state_version": 3, "geometry": {"valid": True, "point_xyz": list(far_anchor)}},
            source="locate:triangulate",
            current_state_version=3,
        )
        self.assertIsNone(ws._stale_anchor_near(far_anchor))

    def test_repeat_alert_denoising_and_cause_change_restores_full_guidance(self) -> None:
        """Same-cause streak>=3 shortens guidance and suppresses duplicate stale_anchor_warning; new cause emits full guidance."""
        ws = WorkingStateLedger()
        target_xyz = (0.25, 0.10, 0.80)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(target_xyz)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        # Global subtask mutation at sv=2 so anchor is stale for repeated_motion_failure
        ws.record_motion(
            "move",
            _move_fb(
                stop_reason="subtask_advanced",
                pose_reached=False,
                steps_executed=4,
                target_pos=target_xyz,
                actual_pos=(0.10, 0.10, 0.80),
            ),
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=2,
        )
        stall_plain = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=target_xyz,
            actual_pos=(0.10, 0.10, 0.80),
        )
        # Streak 1 -> silent
        self.assertIsNone(
            ws.record_motion(
                "move",
                stall_plain,
                start_positions={"main": (0.10, 0.10, 0.80)},
                end_positions={"main": (0.10, 0.10, 0.80)},
                end_state_version=3,
            )
        )
        # Streak 2 -> full detailed guidance + stale_anchor_warning
        alert2 = ws.record_motion(
            "move",
            stall_plain,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=4,
        )
        assert alert2 is not None
        self.assertEqual(alert2["kind"], "repeated_motion_failure")
        self.assertEqual(alert2["streak"], 2)
        self.assertIn("Repeated stall", alert2["guidance"])
        self.assertIn("stale_anchor_warning", alert2)
        self.assertIn("move_subtask@sv2", alert2["stale_anchor_warning"])

        # Streak 3 with SAME (stop_reason, cause_hint) -> concise 1-line guidance, no duplicate stale_anchor_warning
        alert3 = ws.record_motion(
            "move",
            stall_plain,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=5,
        )
        assert alert3 is not None
        self.assertEqual(alert3["kind"], "repeated_motion_failure")
        self.assertEqual(alert3["arm"], "main")
        self.assertEqual(alert3["streak"], 3)
        self.assertEqual(alert3["stop_reason"], "stalled")
        self.assertTrue(alert3["same_direction"])
        self.assertIn("taboo_targets_xyz", alert3)
        self.assertLess(len(alert3["guidance"]), len(alert2["guidance"]))
        self.assertIn("streak=3", alert3["guidance"])
        self.assertNotIn("stale_anchor_warning", alert3)

        # Streak 4 with SAME sig -> stays concise and keeps suppressing duplicate stale_anchor_warning
        alert4 = ws.record_motion(
            "move",
            stall_plain,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=6,
        )
        assert alert4 is not None
        self.assertEqual(alert4["streak"], 4)
        self.assertIn("streak=4", alert4["guidance"])
        self.assertNotIn("stale_anchor_warning", alert4)

        # Streak 5 with CHANGED cause_hint -> restores full guidance and re-emits stale_anchor_warning
        stall_pinned = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=target_xyz,
            actual_pos=(0.10, 0.10, 0.80),
            stop_evidence={"arm": "main", "cause_hint": "joint_limit_pinned"},
        )
        alert5 = ws.record_motion(
            "move",
            stall_pinned,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=7,
        )
        assert alert5 is not None
        self.assertEqual(alert5["streak"], 5)
        self.assertEqual(alert5["cause_hint"], "joint_limit_pinned")
        self.assertIn("Joint/wrist limit", alert5["guidance"])
        self.assertIn("stale_anchor_warning", alert5)

        # Streak 6 with SAME new sig -> concise guidance with cause_hint, suppresses duplicate stale_anchor_warning
        alert6 = ws.record_motion(
            "move",
            stall_pinned,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=8,
        )
        assert alert6 is not None
        self.assertEqual(alert6["streak"], 6)
        self.assertEqual(alert6["cause_hint"], "joint_limit_pinned")
        self.assertLess(len(alert6["guidance"]), len(alert5["guidance"]))
        self.assertIn("joint_limit_pinned", alert6["guidance"])
        self.assertNotIn("stale_anchor_warning", alert6)

        # Streak 7 with CHANGED stop_reason -> restores full planning_rejected guidance
        reject_fb = _move_fb(
            stop_reason="planning_rejected",
            pose_reached=False,
            steps_executed=0,
            target_pos=target_xyz,
            actual_pos=(0.10, 0.10, 0.80),
        )
        alert7 = ws.record_motion(
            "move",
            reject_fb,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=8,
        )
        assert alert7 is not None
        self.assertEqual(alert7["streak"], 7)
        self.assertEqual(alert7["stop_reason"], "planning_rejected")
        self.assertIn("Motion planning rejected", alert7["guidance"])
        self.assertIn("stale_anchor_warning", alert7)

        # Progress resets alert signature so a subsequent streak=2 gets full guidance again
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="pose_reached",
                    pose_reached=True,
                    target_pos=(0.0, 0.0, 0.85),
                    actual_pos=(0.0, 0.0, 0.85),
                ),
                start_positions={"main": (0.10, 0.10, 0.80)},
                end_positions={"main": (0.0, 0.0, 0.85)},
                end_state_version=9,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                reject_fb,
                start_positions={"main": (0.0, 0.0, 0.85)},
                end_positions={"main": (0.0, 0.0, 0.85)},
                end_state_version=9,
            )
        )
        alert_reset2 = ws.record_motion(
            "move",
            reject_fb,
            start_positions={"main": (0.0, 0.0, 0.85)},
            end_positions={"main": (0.0, 0.0, 0.85)},
            end_state_version=9,
        )
        assert alert_reset2 is not None
        self.assertEqual(alert_reset2["streak"], 2)
        self.assertIn("Motion planning rejected", alert_reset2["guidance"])
        self.assertIn("stale_anchor_warning", alert_reset2)

    def test_pseudo_progress_stalls_alert_on_third_and_denoise_on_fourth(self) -> None:
        """cabinet-k8 / libero-10-0 pseudo-progress pattern: 4 stalls with disp=0.04m and distinct targets."""
        ws = WorkingStateLedger()
        moves = [
            ((0.00, 0.0, 0.30), (0.04, 0.0, 0.30), (0.12, 0.0, 0.30)),
            ((0.04, 0.0, 0.30), (0.08, 0.0, 0.30), (0.18, 0.0, 0.30)),
            ((0.08, 0.0, 0.30), (0.12, 0.0, 0.30), (0.24, 0.0, 0.30)),
            ((0.12, 0.0, 0.30), (0.16, 0.0, 0.30), (0.30, 0.0, 0.30)),
        ]
        results = []
        for idx, (start_pt, end_pt, target_pt) in enumerate(moves, start=1):
            results.append(
                ws.record_motion(
                    "move",
                    _move_fb(
                        stop_reason="stalled",
                        pose_reached=False,
                        target_pos=target_pt,
                        actual_pos=end_pt,
                    ),
                    start_positions={"main": start_pt},
                    end_positions={"main": end_pt},
                    end_state_version=idx,
                )
            )

        self.assertIsNone(results[0])
        self.assertIsNone(results[1])

        alert3 = results[2]
        assert alert3 is not None
        self.assertEqual(alert3["kind"], "repeated_motion_failure")
        self.assertEqual(alert3["arm"], "main")
        self.assertEqual(alert3["streak"], 3)
        self.assertEqual(alert3["stop_reason"], "stalled")
        self.assertNotIn("Persistent stalled", alert3["guidance"])

        alert4 = results[3]
        assert alert4 is not None
        self.assertEqual(alert4["kind"], "repeated_motion_failure")
        self.assertEqual(alert4["streak"], 4)
        self.assertIn("streak=4", alert4["guidance"])
        self.assertLess(len(alert4["guidance"]), len(alert3["guidance"]))

    def test_entry_move_into_trap_then_sliding_window_oscillation_latch(self) -> None:
        """Entry move (disp=0.13m) into trap followed by <0.08m oscillation fires oscillating guidance once then denoises."""
        ws = WorkingStateLedger()
        # Move 1: 0.13m entry into trap (< 0.15m escape threshold)
        # Moves 2-6: back-and-forth 0.04m stalls inside [0.13, 0.17] with distinct targets (> 0.05m apart)
        moves = [
            ((0.00, 0.0, 0.30), (0.13, 0.0, 0.30), (0.20, 0.0, 0.30)),
            ((0.13, 0.0, 0.30), (0.17, 0.0, 0.30), (0.26, 0.0, 0.30)),
            ((0.17, 0.0, 0.30), (0.13, 0.0, 0.30), (0.04, 0.0, 0.30)),
            ((0.13, 0.0, 0.30), (0.17, 0.0, 0.30), (0.32, 0.0, 0.30)),
            ((0.17, 0.0, 0.30), (0.13, 0.0, 0.30), (-0.04, 0.0, 0.30)),
            ((0.13, 0.0, 0.30), (0.17, 0.0, 0.30), (0.38, 0.0, 0.30)),
        ]
        results = []
        for idx, (start_pt, end_pt, target_pt) in enumerate(moves, start=1):
            results.append(
                ws.record_motion(
                    "move",
                    _move_fb(
                        stop_reason="stalled",
                        pose_reached=False,
                        target_pos=target_pt,
                        actual_pos=end_pt,
                    ),
                    start_positions={"main": start_pt},
                    end_positions={"main": end_pt},
                    end_state_version=idx,
                )
            )

        self.assertIsNone(results[0])
        self.assertIsNone(results[1])

        # Move 3: window still includes entry origin (win_net=0.13m, ratio=0.13/0.21=0.62) -> normal full alert
        alert3 = results[2]
        assert alert3 is not None
        self.assertEqual(alert3["streak"], 3)
        self.assertNotIn("oscillating", alert3["guidance"].lower())
        self.assertNotIn("Persistent stalled", alert3["guidance"])

        # Move 4: entry origin evicted -> window [0.13, 0.17, 0.13, 0.17] has win_net=0.04m < 0.08m -> promotes once
        alert4 = results[3]
        assert alert4 is not None
        self.assertEqual(alert4["streak"], 4)
        self.assertIn("oscillating", alert4["guidance"].lower())
        self.assertIn("retract decisively", alert4["guidance"].lower())

        # Moves 5 & 6: oscillating_alerted latch prevents flip-flopping -> compact denoised guidance
        alert5 = results[4]
        assert alert5 is not None
        self.assertEqual(alert5["streak"], 5)
        self.assertIn("streak=5", alert5["guidance"])
        self.assertLess(len(alert5["guidance"]), len(alert4["guidance"]))

        alert6 = results[5]
        assert alert6 is not None
        self.assertEqual(alert6["streak"], 6)
        self.assertIn("streak=6", alert6["guidance"])
        self.assertLess(len(alert6["guidance"]), len(alert4["guidance"]))

    def test_promote_oscillating_after_prior_streak_two_alert(self) -> None:
        """Prior motion_failure_streak==2 alert followed by oscillation emits full oscillating guidance once."""
        ws = WorkingStateLedger()
        # Move 1 & 2: small stalls -> streak=2 alerts and records last_alert_sig=("stalled", None)
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.25, 0.0, 0.30),
                    actual_pos=(0.11, 0.0, 0.30),
                ),
                start_positions={"main": (0.10, 0.0, 0.30)},
                end_positions={"main": (0.11, 0.0, 0.30)},
                end_state_version=1,
            )
        )
        alert2 = ws.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.26, 0.0, 0.30),
                actual_pos=(0.12, 0.0, 0.30),
            ),
            start_positions={"main": (0.11, 0.0, 0.30)},
            end_positions={"main": (0.12, 0.0, 0.30)},
            end_state_version=2,
        )
        assert alert2 is not None
        self.assertEqual(alert2["streak"], 2)
        self.assertNotIn("oscillating", alert2["guidance"].lower())

        # Move 3: pseudo-progress stall oscillating back (disp=0.04m, distinct target)
        # win_path = 0.01 + 0.01 + 0.04 = 0.06 >= 0.05, win_net = 0.02 < 0.08 -> promote_oscillating overrides last_alert_sig
        alert3 = ws.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.00, 0.0, 0.30),
                actual_pos=(0.08, 0.0, 0.30),
            ),
            start_positions={"main": (0.12, 0.0, 0.30)},
            end_positions={"main": (0.08, 0.0, 0.30)},
            end_state_version=3,
        )
        assert alert3 is not None
        self.assertEqual(alert3["streak"], 3)
        self.assertIn("oscillating", alert3["guidance"].lower())
        self.assertIn("retract decisively", alert3["guidance"].lower())
        self.assertNotIn("Persistent stalled", alert3["guidance"])

        # Move 4: continues oscillating with same signature -> denoises
        alert4 = ws.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.35, 0.0, 0.30),
                actual_pos=(0.12, 0.0, 0.30),
            ),
            start_positions={"main": (0.08, 0.0, 0.30)},
            end_positions={"main": (0.12, 0.0, 0.30)},
            end_state_version=4,
        )
        assert alert4 is not None
        self.assertEqual(alert4["streak"], 4)
        self.assertIn("streak=4", alert4["guidance"])
        self.assertLess(len(alert4["guidance"]), len(alert3["guidance"]))

        # Verify joint_limit_pinned variant of oscillating guidance mentions unwinding joint/wrist limits
        ws_pinned = WorkingStateLedger()
        pinned_ev = {"arm": "main", "cause_hint": "joint_limit_pinned"}
        self.assertIsNone(
            ws_pinned.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.25, 0.0, 0.30),
                    actual_pos=(0.11, 0.0, 0.30),
                    stop_evidence=pinned_ev,
                ),
                start_positions={"main": (0.10, 0.0, 0.30)},
                end_positions={"main": (0.11, 0.0, 0.30)},
                end_state_version=1,
            )
        )
        self.assertIsNotNone(
            ws_pinned.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.26, 0.0, 0.30),
                    actual_pos=(0.12, 0.0, 0.30),
                    stop_evidence=pinned_ev,
                ),
                start_positions={"main": (0.11, 0.0, 0.30)},
                end_positions={"main": (0.12, 0.0, 0.30)},
                end_state_version=2,
            )
        )
        pinned_osc = ws_pinned.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.00, 0.0, 0.30),
                actual_pos=(0.08, 0.0, 0.30),
                stop_evidence=pinned_ev,
            ),
            start_positions={"main": (0.12, 0.0, 0.30)},
            end_positions={"main": (0.08, 0.0, 0.30)},
            end_state_version=3,
        )
        assert pinned_osc is not None
        self.assertEqual(pinned_osc["streak"], 3)
        self.assertEqual(pinned_osc["cause_hint"], "joint_limit_pinned")
        self.assertIn("oscillating", pinned_osc["guidance"].lower())
        self.assertIn("retract decisively", pinned_osc["guidance"].lower())
        self.assertIn("unwind", pinned_osc["guidance"].lower())
        self.assertIn("joint/wrist", pinned_osc["guidance"].lower())

    def test_large_escape_retraction_resets_unless_joint_limit_pinned(self) -> None:
        """disp >= 0.15m non-pinned escape resets consecutive_failure_streak=1 (silent); joint_limit_pinned does NOT."""
        ws = WorkingStateLedger()
        # Accumulate 3 pseudo-progress stalls so alert fires and last_alert_sig is populated
        for idx, (s, e, t) in enumerate(
            [
                ((0.00, 0.0, 0.30), (0.04, 0.0, 0.30), (0.12, 0.0, 0.30)),
                ((0.04, 0.0, 0.30), (0.08, 0.0, 0.30), (0.18, 0.0, 0.30)),
                ((0.08, 0.0, 0.30), (0.12, 0.0, 0.30), (0.24, 0.0, 0.30)),
            ],
            start=1,
        ):
            res = ws.record_motion(
                "move",
                _move_fb(stop_reason="stalled", pose_reached=False, target_pos=t, actual_pos=e),
                start_positions={"main": s},
                end_positions={"main": e},
                end_state_version=idx,
            )
            if idx < 3:
                self.assertIsNone(res)
            else:
                self.assertIsNotNone(res)

        # Escape move: disp = 0.16m >= 0.15m to a distinct region -> resets consecutive_failure_streak=1 and stays silent
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.12, 0.30, 0.30),
                    actual_pos=(0.12, 0.16, 0.30),
                ),
                start_positions={"main": (0.12, 0.0, 0.30)},
                end_positions={"main": (0.12, 0.16, 0.30)},
                end_state_version=4,
            )
        )
        # Next pseudo-progress stall -> consecutive_failure_streak=2 -> still silent
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.12, 0.40, 0.30),
                    actual_pos=(0.12, 0.20, 0.30),
                ),
                start_positions={"main": (0.12, 0.16, 0.30)},
                end_positions={"main": (0.12, 0.20, 0.30)},
                end_state_version=5,
            )
        )
        # Third stall after escape -> alerts with full guidance (last_alert_sig was cleared on escape)
        post_escape_alert = ws.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.12, 0.50, 0.30),
                actual_pos=(0.12, 0.24, 0.30),
            ),
            start_positions={"main": (0.12, 0.20, 0.30)},
            end_positions={"main": (0.12, 0.24, 0.30)},
            end_state_version=6,
        )
        assert post_escape_alert is not None
        self.assertEqual(post_escape_alert["streak"], 3)
        self.assertNotIn("Persistent stalled", post_escape_alert["guidance"])

        # Now test joint_limit_pinned with >= 0.15m displacement -> MUST NOT reset consecutive_failure_streak
        ws_pinned = WorkingStateLedger()
        for idx, (s, e, t) in enumerate(
            [
                ((0.00, 0.0, 0.30), (0.04, 0.0, 0.30), (0.12, 0.0, 0.30)),
                ((0.04, 0.0, 0.30), (0.08, 0.0, 0.30), (0.18, 0.0, 0.30)),
            ],
            start=1,
        ):
            self.assertIsNone(
                ws_pinned.record_motion(
                    "move",
                    _move_fb(stop_reason="stalled", pose_reached=False, target_pos=t, actual_pos=e),
                    start_positions={"main": s},
                    end_positions={"main": e},
                    end_state_version=idx,
                )
            )
        pinned_large_alert = ws_pinned.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.08, 0.35, 0.30),
                actual_pos=(0.08, 0.16, 0.30),
                stop_evidence={"arm": "main", "cause_hint": "joint_limit_pinned"},
            ),
            start_positions={"main": (0.08, 0.0, 0.30)},
            end_positions={"main": (0.08, 0.16, 0.30)},
            end_state_version=3,
        )
        assert pinned_large_alert is not None
        self.assertEqual(pinned_large_alert["streak"], 3)
        self.assertEqual(pinned_large_alert["cause_hint"], "joint_limit_pinned")

    def test_settled_non_empty_grasp_resets_motion_streak_but_empty_and_unsettled_do_not(self) -> None:
        """Settled non-empty grasp (gripper_settled / opening_stalled) resets consecutive_failure_streak; empty/unsettled do not."""
        ws = WorkingStateLedger()
        # Two pseudo-progress stalls -> consecutive_failure_streak = 2
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.12, 0.0, 0.30),
                    actual_pos=(0.04, 0.0, 0.30),
                ),
                start_positions={"main": (0.00, 0.0, 0.30)},
                end_positions={"main": (0.04, 0.0, 0.30)},
                end_state_version=1,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.18, 0.0, 0.30),
                    actual_pos=(0.08, 0.0, 0.30),
                ),
                start_positions={"main": (0.04, 0.0, 0.30)},
                end_positions={"main": (0.08, 0.0, 0.30)},
                end_state_version=2,
            )
        )

        # Empty grasp (opening_status == "reached") must NOT reset motion streaks
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {
                    "steps_executed": 5,
                    "stop_reason": "gripper_settled",
                    "arms": {"main": {"opening_status": "reached", "target_gripper": 0.0}},
                },
                end_positions={"main": (0.08, 0.0, 0.30)},
                end_state_version=3,
            )
        )
        # Unsettled grasp (stop_reason == "requested_step_budget") must NOT reset motion streaks
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {
                    "steps_executed": 5,
                    "stop_reason": "requested_step_budget",
                    "arms": {"main": {"opening_status": "moving", "target_gripper": 0.0}},
                },
                end_positions={"main": (0.08, 0.0, 0.30)},
                end_state_version=4,
            )
        )
        # 3rd stall immediately triggers streak=3, proving neither grasp cleared the streak
        alert3 = ws.record_motion(
            "move",
            _move_fb(
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.24, 0.0, 0.30),
                actual_pos=(0.12, 0.0, 0.30),
            ),
            start_positions={"main": (0.08, 0.0, 0.30)},
            end_positions={"main": (0.12, 0.0, 0.30)},
            end_state_version=5,
        )
        assert alert3 is not None
        self.assertEqual(alert3["streak"], 3)

        # Settled non-empty grasp (gripper_settled) DOES reset motion streaks
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {
                    "steps_executed": 5,
                    "stop_reason": "gripper_settled",
                    "arms": {"main": {"opening_status": "stalled", "target_gripper": 0.0}},
                },
                end_positions={"main": (0.12, 0.0, 0.30)},
                end_state_version=6,
            )
        )
        # Next two pseudo-progress stalls are silent (streak 1 -> 2)
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.30, 0.0, 0.30),
                    actual_pos=(0.16, 0.0, 0.30),
                ),
                start_positions={"main": (0.12, 0.0, 0.30)},
                end_positions={"main": (0.16, 0.0, 0.30)},
                end_state_version=7,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.36, 0.0, 0.30),
                    actual_pos=(0.20, 0.0, 0.30),
                ),
                start_positions={"main": (0.16, 0.0, 0.30)},
                end_positions={"main": (0.20, 0.0, 0.30)},
                end_state_version=8,
            )
        )

        # Settled non-empty grasp (opening_stalled) ALSO resets motion streaks
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {
                    "steps_executed": 5,
                    "stop_reason": "opening_stalled",
                    "arms": {"main": {"opening_status": "stalled", "target_gripper": 0.0}},
                },
                end_positions={"main": (0.20, 0.0, 0.30)},
                end_state_version=9,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.42, 0.0, 0.30),
                    actual_pos=(0.24, 0.0, 0.30),
                ),
                start_positions={"main": (0.20, 0.0, 0.30)},
                end_positions={"main": (0.24, 0.0, 0.30)},
                end_state_version=10,
            )
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.48, 0.0, 0.30),
                    actual_pos=(0.28, 0.0, 0.30),
                ),
                start_positions={"main": (0.24, 0.0, 0.30)},
                end_positions={"main": (0.28, 0.0, 0.30)},
                end_state_version=11,
            )
        )

    def test_bimanual_isolation_subtask_reset_and_none_positions_safety(self) -> None:
        """Bimanual isolation, subtask_advanced reset of new fields, and planning_rejected with None positions."""
        ws = WorkingStateLedger()
        # Left accumulates 2 pseudo-progress stalls; right is bystander in dual-arm feedback
        for idx, (ls, le, lt) in enumerate(
            [
                ((-0.20, 0.0, 0.30), (-0.16, 0.0, 0.30), (-0.08, 0.0, 0.30)),
                ((-0.16, 0.0, 0.30), (-0.12, 0.0, 0.30), (-0.02, 0.0, 0.30)),
            ],
            start=1,
        ):
            self.assertIsNone(
                ws.record_motion(
                    "move",
                    {
                        "stop_reason": "stalled",
                        "steps_executed": 4,
                        "pose_reached": False,
                        "stop_evidence": {"arm": "left", "failures": {"left": {"stop_reason": "stalled"}}},
                        "arms": {
                            "left": {"pose_reached": False, "target_position": list(lt), "actual_position": list(le)},
                            "right": {
                                "pose_reached": False,
                                "target_position": [0.30, 0.0, 0.30],
                                "actual_position": [0.20, 0.0, 0.30],
                            },
                        },
                    },
                    start_positions={"left": ls, "right": (0.20, 0.0, 0.30)},
                    end_positions={"left": le, "right": (0.20, 0.0, 0.30)},
                    end_state_version=idx,
                )
            )

        # Right completes a settled non-empty grasp -> must NOT reset left's consecutive_failure_streak
        self.assertIsNone(
            ws.record_motion(
                "grasp",
                {
                    "steps_executed": 5,
                    "stop_reason": "gripper_settled",
                    "arms": {"right": {"opening_status": "stalled", "target_gripper": 0.0}},
                },
                end_positions={"left": (-0.12, 0.0, 0.30), "right": (0.20, 0.0, 0.30)},
                end_state_version=3,
            )
        )
        # Left's 3rd pseudo-progress stall still triggers streak=3 on left only
        left_alert = ws.record_motion(
            "move",
            _move_fb(
                arm="left",
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.04, 0.0, 0.30),
                actual_pos=(-0.08, 0.0, 0.30),
            ),
            start_positions={"left": (-0.12, 0.0, 0.30)},
            end_positions={"left": (-0.08, 0.0, 0.30)},
            end_state_version=4,
        )
        assert left_alert is not None
        self.assertEqual(left_alert["arm"], "left")
        self.assertEqual(left_alert["streak"], 3)

        # Right's first stall is silent (proving bystander moves never accumulated on right)
        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    arm="right",
                    stop_reason="stalled",
                    pose_reached=False,
                    target_pos=(0.35, 0.0, 0.30),
                    actual_pos=(0.24, 0.0, 0.30),
                ),
                start_positions={"right": (0.20, 0.0, 0.30)},
                end_positions={"right": (0.24, 0.0, 0.30)},
                end_state_version=5,
            )
        )

        # Trigger oscillation latch on left, then verify subtask_advanced resets all new fields
        osc_left = ws.record_motion(
            "move",
            _move_fb(
                arm="left",
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(-0.25, 0.0, 0.30),
                actual_pos=(-0.12, 0.0, 0.30),
            ),
            start_positions={"left": (-0.08, 0.0, 0.30)},
            end_positions={"left": (-0.12, 0.0, 0.30)},
            end_state_version=6,
        )
        assert osc_left is not None
        self.assertIn("oscillating", osc_left["guidance"].lower())

        self.assertIsNone(
            ws.record_motion(
                "move",
                _move_fb(
                    arm="left",
                    stop_reason="subtask_advanced",
                    pose_reached=False,
                    target_pos=(-0.12, 0.0, 0.30),
                    actual_pos=(-0.12, 0.0, 0.30),
                ),
                start_positions={"left": (-0.12, 0.0, 0.30)},
                end_positions={"left": (-0.12, 0.0, 0.30)},
                end_state_version=7,
            )
        )
        # After subtask_advanced, 2 pseudo-progress stalls on left are silent and oscillation can promote again
        for idx, (ls, le, lt) in enumerate(
            [
                ((-0.12, 0.0, 0.30), (-0.08, 0.0, 0.30), (0.00, 0.0, 0.30)),
                ((-0.08, 0.0, 0.30), (-0.12, 0.0, 0.30), (-0.20, 0.0, 0.30)),
            ],
            start=8,
        ):
            self.assertIsNone(
                ws.record_motion(
                    "move",
                    _move_fb(
                        arm="left",
                        stop_reason="stalled",
                        pose_reached=False,
                        target_pos=lt,
                        actual_pos=le,
                    ),
                    start_positions={"left": ls},
                    end_positions={"left": le},
                    end_state_version=idx,
                )
            )
        re_osc = ws.record_motion(
            "move",
            _move_fb(
                arm="left",
                stop_reason="stalled",
                pose_reached=False,
                target_pos=(0.06, 0.0, 0.30),
                actual_pos=(-0.08, 0.0, 0.30),
            ),
            start_positions={"left": (-0.12, 0.0, 0.30)},
            end_positions={"left": (-0.08, 0.0, 0.30)},
            end_state_version=10,
        )
        assert re_osc is not None
        self.assertEqual(re_osc["streak"], 3)
        self.assertIn("oscillating", re_osc["guidance"].lower())

        # planning_rejected with start_positions=None / end_positions=None and no actual_position must not crash
        ws_none = WorkingStateLedger()
        reject_no_pos = {
            "stop_reason": "planning_rejected",
            "steps_executed": 0,
            "pose_reached": False,
            "stop_evidence": {"reason": "ik_failed"},
            "arms": {
                "main": {
                    "pose_reached": False,
                    "target_position": [0.9, 0.9, 0.5],
                }
            },
        }
        self.assertIsNone(
            ws_none.record_motion(
                "move",
                reject_no_pos,
                start_positions=None,
                end_positions=None,
                end_state_version=1,
            )
        )
        rej2 = ws_none.record_motion(
            "move",
            reject_no_pos,
            start_positions=None,
            end_positions=None,
            end_state_version=1,
        )
        assert rej2 is not None
        self.assertEqual(rej2["kind"], "repeated_motion_failure")
        self.assertEqual(rej2["stop_reason"], "planning_rejected")
        self.assertEqual(rej2["streak"], 2)

        rej3 = ws_none.record_motion(
            "move",
            reject_no_pos,
            start_positions=None,
            end_positions=None,
            end_state_version=1,
        )
        assert rej3 is not None
        self.assertEqual(rej3["streak"], 3)
        self.assertIn("streak=3", rej3["guidance"])

    def test_is_empty_grasp_aligns_pending_and_uncalibrated_floors(self) -> None:
        """P0-2: _is_empty_grasp catches LIBERO near-zero pending and RoboTwin uncalibrated <=0.19 floors."""
        # LIBERO near-zero pending via arm_fb.actual_opening_m (single-arg call)
        self.assertTrue(
            _is_empty_grasp({"opening_status": "pending", "actual_opening_m": 0.0052, "target_gripper": 0.0})
        )
        # LIBERO near-zero pending via arm_state.metadata.gripper_opening_m
        self.assertTrue(
            _is_empty_grasp(
                {"opening_status": "pending", "target_gripper": 0.0},
                {"metadata": {"gripper_opening_m": 0.0052}, "gripper": 0.12, "gripper_command": 0.0},
            )
        )
        # LIBERO non-empty pending (0.014 m) and thin-rim calibrated stalled (0.0109 m)
        self.assertFalse(
            _is_empty_grasp(
                {"opening_status": "pending", "actual_opening_m": 0.014, "target_gripper": 0.0},
                {"gripper": 0.175, "gripper_command": 0.0},
            )
        )
        self.assertFalse(
            _is_empty_grasp(
                {"opening_status": "stalled", "actual_opening_m": 0.0109, "target_gripper": 0.0},
                {"gripper": 0.14, "gripper_command": 0.0},
            )
        )
        # Pending empty via low normalized gripper <= 0.075
        self.assertTrue(
            _is_empty_grasp({"opening_status": "pending"}, {"gripper": 0.07, "gripper_command": 0.0})
        )
        # RoboTwin uncalibrated empty floor (~0.182) vs held (0.374) vs RoboCasa (0.240)
        self.assertTrue(
            _is_empty_grasp(
                {"opening_status": "stalled", "target_gripper": 0.0},
                {"gripper": 0.182, "gripper_command": 0.0},
            )
        )
        self.assertTrue(
            _is_empty_grasp(
                {"opening_status": "pending", "actual_gripper": 0.182, "target_gripper": 0.0}
            )
        )
        self.assertFalse(
            _is_empty_grasp(
                {"opening_status": "stalled", "target_gripper": 0.0},
                {"gripper": 0.374, "gripper_command": 0.0},
            )
        )
        self.assertFalse(
            _is_empty_grasp(
                {"opening_status": "stalled", "target_gripper": 0.0},
                {"gripper": 0.240, "gripper_command": 0.0},
            )
        )
        self.assertFalse(
            _is_empty_grasp(
                {"opening_status": "stalled", "target_gripper": 1.0},
                {"gripper": 0.182, "gripper_command": 1.0},
            )
        )

        # End-to-end WorkingStateLedger alerts on repeated LIBERO pending & RoboTwin uncalibrated empty grasps
        ws = WorkingStateLedger()
        obj_xyz = (0.15, 0.20, 0.80)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(obj_xyz)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        libero_empty_fb = {
            "steps_executed": 10,
            "stop_reason": "requested_step_budget",
            "arms": {"main": {"opening_status": "pending", "actual_opening_m": 0.0052, "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", libero_empty_fb, end_positions={"main": obj_xyz}, end_state_version=2)
        )
        alert_libero = ws.record_motion("grasp", libero_empty_fb, end_positions={"main": obj_xyz}, end_state_version=3)
        assert alert_libero is not None
        self.assertEqual(alert_libero["kind"], "repeated_empty_grasp")
        self.assertEqual(alert_libero["streak"], 2)
        # Empty grasp must NOT invalidate the anchor
        self.assertIsNone(ws._stale_anchor_near(obj_xyz))

        ws_rt = WorkingStateLedger()
        rt_empty_fb = {
            "steps_executed": 8,
            "stop_reason": "gripper_settled",
            "arms": {"left": {"opening_status": "stalled", "target_gripper": 0.0}},
        }
        rt_arm_states = {"left": {"gripper": 0.182, "gripper_command": 0.0}}
        self.assertIsNone(
            ws_rt.record_motion(
                "grasp", rt_empty_fb, end_positions={"left": obj_xyz}, end_arm_states=rt_arm_states, end_state_version=2
            )
        )
        alert_rt = ws_rt.record_motion(
            "grasp", rt_empty_fb, end_positions={"left": obj_xyz}, end_arm_states=rt_arm_states, end_state_version=3
        )
        assert alert_rt is not None
        self.assertEqual(alert_rt["kind"], "repeated_empty_grasp")
        self.assertEqual(alert_rt["arm"], "left")
        self.assertEqual(alert_rt["streak"], 2)

    def test_provider_run_motion_program_passes_end_arm_states_to_working_state(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from pi_rua.core.contracts import ArmState, EnvironmentState, Pose
        from pi_rua.embodied.manipulation.provider import GripperTools

        class _FakeReply:
            def __init__(self, state_before, state_after, feedback):
                self.state_before = state_before
                self.state_after = state_after
                self.feedback = feedback

            def model_copy(self, *, update=None):
                upd = update or {}
                return _FakeReply(
                    upd.get("state_before", self.state_before),
                    upd.get("state_after", self.state_after),
                    upd.get("feedback", self.feedback),
                )

        def _make_state(sv: int, opening_m: float, gripper: float) -> EnvironmentState:
            return EnvironmentState(
                native_steps=sv,
                state_version=sv,
                arms={
                    "arm": ArmState(
                        control_pose=Pose(position=[0.1, 0.2, 0.8], quaternion=[0.0, 0.0, 0.0, 1.0]),
                        gripper=gripper,
                        gripper_command=0.0,
                        metadata={"gripper_opening_m": opening_m},
                    )
                },
            )

        ws = WorkingStateLedger()
        episode = SimpleNamespace(
            state=_make_state(0, 0.08, 1.0),
            env=SimpleNamespace(),
            require_active=lambda: None,
            accept_primitive=lambda reply: None,
        )
        provider = GripperTools.__new__(GripperTools)
        provider.episode = episode
        provider.skill_router = None
        provider.working_state = ws
        provider.action_output = lambda reply, cameras=None: reply.feedback

        def _fake_grasp(sv: int):
            reply = _FakeReply(
                state_before=episode.state,
                state_after=_make_state(sv, 0.0051, 0.064),
                feedback={},
            )

            class _FakeBackend:
                def __init__(self, env, start_state, on_reply=None):
                    self.last_reply = reply

            class _FakeExec:
                def __init__(self, backend):
                    self.backend = backend

                def grasp(self, req):
                    return {
                        "action": "grasp",
                        "steps_executed": 10,
                        "stop_reason": "requested_step_budget",
                        "arms": {"arm": {"opening_status": "pending", "target_gripper": 0.0}},
                    }

            with patch("pi_rua.embodied.manipulation.provider.ClientPrimitiveBackend", _FakeBackend), \
                 patch("pi_rua.embodied.manipulation.provider.MotionExecutor", _FakeExec):
                return provider._run_motion_program({}, "grasp", tool_name="grasp")

        fb1 = _fake_grasp(1)
        self.assertNotIn("working_state_alert", fb1)
        fb2 = _fake_grasp(2)
        self.assertIn("working_state_alert", fb2)
        self.assertEqual(fb2["working_state_alert"]["kind"], "repeated_empty_grasp")
        self.assertEqual(fb2["working_state_alert"]["streak"], 2)

    def test_release_mutation_guard_aligned_with_holding_and_hard_failures(self) -> None:
        """Fix 1+2: empty-grasp->release never invalidates anchors; non-empty->release does; hard failures do not."""
        from pi_rua.embodied.manipulation.memory import gripper_status, timeline

        self.assertIs(gripper_status.is_empty_grasp_arm, timeline.is_empty_grasp_arm)

        # 1. Empty grasp -> release must NOT record a mutation or trigger stale_anchor_warning.
        ws = WorkingStateLedger()
        obj_xyz = (0.15, 0.25, 0.82)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(obj_xyz)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        empty_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 0.0}},
        }
        release_ok = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 1.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", empty_grasp, end_positions={"main": obj_xyz}, end_state_version=2)
        )
        self.assertIs(ws._arm("main").holding, False)
        self.assertIsNone(
            ws.record_motion("release", release_ok, end_positions={"main": obj_xyz}, end_state_version=3)
        )
        self.assertIsNone(ws._stale_anchor_near(obj_xyz))

        # Second empty grasp near obj_xyz alerts on repeated_empty_grasp, with NO stale_anchor_warning.
        alert_empty = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": (0.155, 0.25, 0.82)}, end_state_version=4
        )
        assert alert_empty is not None
        self.assertEqual(alert_empty["kind"], "repeated_empty_grasp")
        self.assertNotIn("stale_anchor_warning", alert_empty)

        # Hard-failed grasp (unsafe_motion) must NOT flip holding to True or record a mutation.
        hard_fail_grasp = {
            "steps_executed": 4,
            "stop_reason": "unsafe_motion",
            "arms": {"main": {"opening_status": "pending", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", hard_fail_grasp, end_positions={"main": obj_xyz}, end_state_version=5)
        )
        self.assertIs(ws._arm("main").holding, False)
        self.assertIsNone(ws._stale_anchor_near(obj_xyz))
        self.assertIsNone(
            ws.record_motion("release", release_ok, end_positions={"main": obj_xyz}, end_state_version=6)
        )
        self.assertIsNone(ws._stale_anchor_near(obj_xyz))

        # 2. Non-empty grasp -> hard-failed release must NOT record a mutation or clear holding;
        #    subsequent successful release DOES record a mutation and clears holding.
        drop_xyz = (0.45, 0.25, 0.82)
        ws.record_localization(
            {"method": "triangulate", "state_version": 6, "geometry": {"valid": True, "point_xyz": list(drop_xyz)}},
            source="locate:triangulate",
            current_state_version=6,
        )
        held_grasp = {
            "steps_executed": 6,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", held_grasp, end_positions={"main": obj_xyz}, end_state_version=7)
        )
        self.assertIs(ws._arm("main").holding, True)

        for hard_reason in ("unsafe_motion", "stalled", "diverging", "planning_rejected"):
            self.assertIsNone(
                ws.record_motion(
                    "release",
                    {
                        "steps_executed": 4,
                        "stop_reason": hard_reason,
                        "arms": {"main": {"opening_status": "pending", "target_gripper": 1.0}},
                    },
                    end_positions={"main": drop_xyz},
                    end_state_version=8,
                )
            )
            self.assertIs(ws._arm("main").holding, True)
            self.assertIsNone(ws._stale_anchor_near(drop_xyz))

        # Now real release succeeds -> records mutation near drop_xyz and sets holding = False.
        self.assertIsNone(
            ws.record_motion("release", release_ok, end_positions={"main": drop_xyz}, end_state_version=9)
        )
        self.assertIs(ws._arm("main").holding, False)
        stale_drop = ws._stale_anchor_near(drop_xyz)
        self.assertIsNotNone(stale_drop)
        assert stale_drop is not None
        self.assertEqual(stale_drop[1], "release@sv9")

        # Re-releasing an already-released arm at another static anchor does NOT invalidate it.
        other_xyz = (0.70, 0.25, 0.82)
        ws.record_localization(
            {"method": "triangulate", "state_version": 9, "geometry": {"valid": True, "point_xyz": list(other_xyz)}},
            source="locate:triangulate",
            current_state_version=9,
        )
        self.assertIsNone(
            ws.record_motion("release", release_ok, end_positions={"main": other_xyz}, end_state_version=10)
        )
        self.assertIsNone(ws._stale_anchor_near(other_xyz))

    def test_p1_2_fixed_fixture_inplace_grasp_and_release_retracts_tentative_mutation(self) -> None:
        """P1-2: In-place clamp+release on fixed fixture (<0.025m) retracts tentative grasp(s) and keeps anchor FRESH."""
        ws = WorkingStateLedger()
        knob_xyz = (0.20, 0.30, 0.85)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(knob_xyz)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        held_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled", "target_gripper": 0.0}},
        }
        release_ok = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 1.0}},
        }
        # Clamp knob -> tentative grasp mutation recorded while holding
        ws.record_motion("grasp", held_grasp, end_positions={"main": knob_xyz}, end_state_version=2)
        self.assertIs(ws._arm("main").holding, True)
        self.assertIsNotNone(ws._stale_anchor_near(knob_xyz))

        # Re-clamp knob 5mm away while still holding -> shares original grasp token
        ws.record_motion("grasp", held_grasp, end_positions={"main": (0.205, 0.30, 0.85)}, end_state_version=3)
        self.assertIsNotNone(ws._stale_anchor_near(knob_xyz))

        # Release 10mm from original grasp (< 0.025m threshold) -> ALL tentative grasps retracted, no release emitted
        ws.record_motion("release", release_ok, end_positions={"main": (0.21, 0.30, 0.85)}, end_state_version=4)
        self.assertIs(ws._arm("main").holding, False)
        self.assertIsNone(ws._stale_anchor_near(knob_xyz))

        # Subsequent repeated empty grasp near knob must NOT emit stale_anchor_warning
        empty_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", empty_grasp, end_positions={"main": knob_xyz}, end_state_version=5)
        )
        alert = ws.record_motion("grasp", empty_grasp, end_positions={"main": knob_xyz}, end_state_version=6)
        assert alert is not None
        self.assertEqual(alert["kind"], "repeated_empty_grasp")
        self.assertNotIn("stale_anchor_warning", alert)

    def test_p1_2_neighboring_fixture_at_145mm_stays_fresh_under_80mm_radius(self) -> None:
        """P1-2: Local mutation radius is 0.08m so a neighboring fixture at 0.145m stays FRESH."""
        ws = WorkingStateLedger()
        knob1 = (0.20, 0.30, 0.85)
        within_radius = (0.275, 0.30, 0.85)  # 0.075 m <= 0.08 m
        knob2 = (0.345, 0.30, 0.85)  # 0.145 m > 0.08 m
        far_origin = (0.20, 0.60, 0.85)  # 0.30 m away

        for pt in (knob1, within_radius, knob2):
            ws.record_localization(
                {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(pt)}},
                source="locate:triangulate",
                current_state_version=1,
            )

        held_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled"}},
        }
        release_ok = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached"}},
        }

        # Committed grasp at knob1 then transport-release far away
        ws.record_motion("grasp", held_grasp, end_positions={"main": knob1}, end_state_version=2)
        ws.record_motion("release", release_ok, end_positions={"main": far_origin}, end_state_version=3)
        self.assertIsNotNone(ws._stale_anchor_near(knob1))
        self.assertIsNotNone(ws._stale_anchor_near(within_radius))
        self.assertIsNone(ws._stale_anchor_near(knob2))

        # Committed transport-release right at knob1 still leaves knob2 (0.145m away) FRESH
        ws.record_motion("grasp", held_grasp, end_positions={"main": far_origin}, end_state_version=4)
        ws.record_motion("release", release_ok, end_positions={"main": knob1}, end_state_version=5)
        stale_k1 = ws._stale_anchor_near(knob1)
        self.assertIsNotNone(stale_k1)
        assert stale_k1 is not None
        self.assertEqual(stale_k1[1], "release@sv5")
        self.assertIsNotNone(ws._stale_anchor_near(within_radius))
        self.assertIsNone(ws._stale_anchor_near(knob2))

    def test_p1_2_defensive_release_while_not_holding_emits_zero_mutations(self) -> None:
        """P1-2: Pre-grasp/defensive release while holding==False produces zero mutations and keeps anchors FRESH."""
        ws = WorkingStateLedger()
        anchor_xyz = (0.15, 0.25, 0.82)
        ws.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(anchor_xyz)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        # Explicit arm release while holding==False
        ws.record_motion(
            "release",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "reached"}}},
            end_positions={"main": anchor_xyz},
            end_state_version=2,
        )
        # Anonymous release while holding==False (even without positions)
        ws.record_motion(
            "release",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {}},
            end_state_version=3,
        )
        self.assertEqual(len(ws._mutations), 0)
        self.assertIsNone(ws._stale_anchor_near(anchor_xyz))

    def test_p1_2_real_transport_and_roundtrip_carry_displacement_commit_mutations(self) -> None:
        """P1-2: Transport >=0.025m (direct or round-trip via max_carry_disp_m, even on stalled move) commits mutations."""
        held_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled"}},
        }
        release_ok = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached"}},
        }

        # Case 1: Direct pick at A -> move to B (0.15m) -> release at B
        ws = WorkingStateLedger()
        pos_a = (0.10, 0.10, 0.80)
        pos_b = (0.10, 0.25, 0.80)  # 0.15 m from A
        near_b = (0.16, 0.25, 0.80)  # 0.06 m from B (<= 0.08 m)
        outside_b = (0.24, 0.25, 0.80)  # 0.14 m from B (> 0.08 m), >0.18 m from A
        for pt in (pos_a, pos_b, near_b, outside_b):
            ws.record_localization(
                {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(pt)}},
                source="locate:triangulate",
                current_state_version=1,
            )

        ws.record_motion("grasp", held_grasp, end_positions={"main": pos_a}, end_state_version=2)
        ws.record_motion(
            "move",
            _move_fb(stop_reason="pose_reached", pose_reached=True, target_pos=pos_b, actual_pos=pos_b),
            start_positions={"main": pos_a},
            end_positions={"main": pos_b},
            end_state_version=3,
        )
        ws.record_motion("release", release_ok, end_positions={"main": pos_b}, end_state_version=4)

        stale_a = ws._stale_anchor_near(pos_a)
        self.assertIsNotNone(stale_a)
        assert stale_a is not None
        self.assertEqual(stale_a[1], "grasp@sv2")
        stale_b = ws._stale_anchor_near(pos_b)
        self.assertIsNotNone(stale_b)
        assert stale_b is not None
        self.assertEqual(stale_b[1], "release@sv4")
        self.assertIsNotNone(ws._stale_anchor_near(near_b))
        self.assertIsNone(ws._stale_anchor_near(outside_b))

        # Case 2: Round-trip pick at A -> stalled move reaching B (0.10m) -> move back to A -> release at A
        ws_rt = WorkingStateLedger()
        mid_b = (0.10, 0.20, 0.80)  # 0.10 m from A
        ws_rt.record_localization(
            {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(pos_a)}},
            source="locate:triangulate",
            current_state_version=1,
        )
        ws_rt.record_motion("grasp", held_grasp, end_positions={"main": pos_a}, end_state_version=2)
        # Even a stalled move updates max_carry_disp_m to 0.10 m
        ws_rt.record_motion(
            "move",
            _move_fb(stop_reason="stalled", pose_reached=False, target_pos=(0.10, 0.30, 0.80), actual_pos=mid_b),
            start_positions={"main": pos_a},
            end_positions={"main": mid_b},
            end_state_version=3,
        )
        ws_rt.record_motion(
            "move",
            _move_fb(stop_reason="pose_reached", pose_reached=True, target_pos=pos_a, actual_pos=pos_a),
            start_positions={"main": mid_b},
            end_positions={"main": pos_a},
            end_state_version=4,
        )
        ws_rt.record_motion("release", release_ok, end_positions={"main": pos_a}, end_state_version=5)
        stale_rt = ws_rt._stale_anchor_near(pos_a)
        self.assertIsNotNone(stale_rt)
        assert stale_rt is not None
        self.assertEqual(stale_rt[1], "release@sv5")
        self.assertEqual([m.kind for m in ws_rt._mutations], ["grasp", "release"])

    def test_p1_2_regrasp_while_holding_preserves_original_grasp_pos(self) -> None:
        """P1-2: Re-grasping while already holding preserves original grasp_pos so release counts as transported."""
        ws = WorkingStateLedger()
        pos_a = (0.10, 0.10, 0.80)
        pos_b = (0.10, 0.20, 0.80)  # 0.10 m from A
        for pt in (pos_a, pos_b):
            ws.record_localization(
                {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(pt)}},
                source="locate:triangulate",
                current_state_version=1,
            )
        held_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled"}},
        }
        release_ok = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached"}},
        }
        ws.record_motion("grasp", held_grasp, end_positions={"main": pos_a}, end_state_version=2)
        ws.record_motion(
            "move",
            _move_fb(stop_reason="pose_reached", pose_reached=True, target_pos=pos_b, actual_pos=pos_b),
            start_positions={"main": pos_a},
            end_positions={"main": pos_b},
            end_state_version=3,
        )
        # Re-grasp at B while already holding -> must NOT overwrite grasp_pos=A
        ws.record_motion("grasp", held_grasp, end_positions={"main": pos_b}, end_state_version=4)
        # Release at B (0.0m from re-grasp, 0.10m from original grasp A) -> transported!
        ws.record_motion("release", release_ok, end_positions={"main": pos_b}, end_state_version=5)

        stale_a = ws._stale_anchor_near(pos_a)
        self.assertIsNotNone(stale_a)
        assert stale_a is not None
        self.assertEqual(stale_a[1], "grasp@sv2")
        stale_b = ws._stale_anchor_near(pos_b)
        self.assertIsNotNone(stale_b)
        assert stale_b is not None
        self.assertEqual(stale_b[1], "release@sv5")

    def test_p1_2_subtask_advanced_while_holding_preserves_holding_into_next_subtask(self) -> None:
        """P1-2: subtask_advanced never clears ArmHoldingTracker so Subtask 2 release still emits transport mutation."""
        held_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "stalled"}},
        }
        release_ok = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached"}},
        }
        pos_a = (0.10, 0.10, 0.80)
        pos_mid = (0.10, 0.18, 0.80)
        pos_b = (0.10, 0.30, 0.80)

        # Case 1: Grasp in Subtask 1 -> move triggers subtask_advanced -> release in Subtask 2
        ws = WorkingStateLedger()
        ws.record_motion("grasp", held_grasp, end_positions={"main": pos_a}, end_state_version=1)
        ws.record_motion(
            "move",
            _move_fb(stop_reason="subtask_advanced", pose_reached=False, target_pos=pos_mid, actual_pos=pos_mid),
            start_positions={"main": pos_a},
            end_positions={"main": pos_mid},
            end_state_version=2,
        )
        self.assertIs(ws._arm("main").holding, True)
        self.assertTrue(ws._holding_tracker.is_holding("main"))
        # Fresh anchor localized in Subtask 2 at sv=3 (post subtask_advanced@sv2)
        ws.record_localization(
            {"method": "triangulate", "state_version": 3, "geometry": {"valid": True, "point_xyz": list(pos_b)}},
            source="locate:triangulate",
            current_state_version=3,
        )
        ws.record_motion("release", release_ok, end_positions={"main": pos_b}, end_state_version=4)
        self.assertIs(ws._arm("main").holding, False)
        stale_b = ws._stale_anchor_near(pos_b)
        self.assertIsNotNone(stale_b)
        assert stale_b is not None
        self.assertEqual(stale_b[1], "release@sv4")

        # Case 2: Grasp itself triggers subtask_advanced -> release in Subtask 2 still emits transport mutation
        ws2 = WorkingStateLedger()
        ws2.record_motion(
            "grasp",
            {"steps_executed": 5, "stop_reason": "subtask_advanced", "arms": {"main": {"opening_status": "stalled"}}},
            end_positions={"main": pos_a},
            end_state_version=1,
        )
        self.assertIs(ws2._arm("main").holding, True)
        self.assertTrue(ws2._holding_tracker.is_holding("main"))
        ws2.record_localization(
            {"method": "triangulate", "state_version": 2, "geometry": {"valid": True, "point_xyz": list(pos_b)}},
            source="locate:triangulate",
            current_state_version=2,
        )
        ws2.record_motion("release", release_ok, end_positions={"main": pos_b}, end_state_version=3)
        stale_b2 = ws2._stale_anchor_near(pos_b)
        self.assertIsNotNone(stale_b2)
        assert stale_b2 is not None
        self.assertEqual(stale_b2[1], "release@sv3")

    def test_p1_2_m1_alert_decoupling_motion_failure_global_only_vs_empty_grasp_local(self) -> None:
        """P1-2: repeated_motion_failure only warns on global subtask mutations; repeated_empty_grasp warns on local <=0.08m."""
        ws = WorkingStateLedger()
        target_xyz = (0.25, 0.10, 0.80)
        neighbor_xyz = (0.395, 0.10, 0.80)  # 0.145 m from target_xyz (> 0.08 m)
        origin_xyz = (0.00, 0.10, 0.80)
        for pt in (target_xyz, neighbor_xyz):
            ws.record_localization(
                {"method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": list(pt)}},
                source="locate:triangulate",
                current_state_version=1,
            )

        # Committed local pick+release right on top of target_xyz
        ws.record_motion(
            "grasp",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "stalled"}}},
            end_positions={"main": origin_xyz},
            end_state_version=2,
        )
        ws.record_motion(
            "release",
            {"steps_executed": 5, "stop_reason": "gripper_settled", "arms": {"main": {"opening_status": "reached"}}},
            end_positions={"main": target_xyz},
            end_state_version=3,
        )

        # 1. repeated_motion_failure targeting target_xyz -> NO stale_anchor_warning (local release ignored)
        stall_fb = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=target_xyz,
            actual_pos=(0.10, 0.10, 0.80),
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                stall_fb,
                start_positions={"main": (0.10, 0.10, 0.80)},
                end_positions={"main": (0.10, 0.10, 0.80)},
                end_state_version=4,
            )
        )
        move_alert_local = ws.record_motion(
            "move",
            stall_fb,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=5,
        )
        assert move_alert_local is not None
        self.assertEqual(move_alert_local["kind"], "repeated_motion_failure")
        self.assertNotIn("stale_anchor_warning", move_alert_local)

        # 2. repeated_empty_grasp near target_xyz (<=0.08m from release@sv3) -> DOES emit stale_anchor_warning
        empty_grasp = {
            "steps_executed": 5,
            "stop_reason": "gripper_settled",
            "arms": {"main": {"opening_status": "reached", "target_gripper": 0.0}},
        }
        self.assertIsNone(
            ws.record_motion("grasp", empty_grasp, end_positions={"main": target_xyz}, end_state_version=6)
        )
        grasp_alert_local = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": target_xyz}, end_state_version=7
        )
        assert grasp_alert_local is not None
        self.assertEqual(grasp_alert_local["kind"], "repeated_empty_grasp")
        self.assertIn("stale_anchor_warning", grasp_alert_local)
        self.assertIn("release@sv3", grasp_alert_local["stale_anchor_warning"])

        # 3. repeated_empty_grasp near neighbor_xyz (0.145m > 0.08m from release@sv3) -> NO stale_anchor_warning
        grasp_alert_neighbor = ws.record_motion(
            "grasp", empty_grasp, end_positions={"main": neighbor_xyz}, end_state_version=8
        )
        assert grasp_alert_neighbor is not None
        self.assertEqual(grasp_alert_neighbor["kind"], "repeated_empty_grasp")
        self.assertNotIn("stale_anchor_warning", grasp_alert_neighbor)

        # 4. Global subtask_advanced mutation -> repeated_motion_failure DOES emit stale_anchor_warning
        ws.record_motion(
            "move",
            _move_fb(
                stop_reason="subtask_advanced",
                pose_reached=False,
                steps_executed=4,
                target_pos=(0.10, 0.10, 0.80),
                actual_pos=(0.10, 0.10, 0.80),
            ),
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=9,
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                stall_fb,
                start_positions={"main": (0.10, 0.10, 0.80)},
                end_positions={"main": (0.10, 0.10, 0.80)},
                end_state_version=10,
            )
        )
        move_alert_subtask = ws.record_motion(
            "move",
            stall_fb,
            start_positions={"main": (0.10, 0.10, 0.80)},
            end_positions={"main": (0.10, 0.10, 0.80)},
            end_state_version=11,
        )
        assert move_alert_subtask is not None
        self.assertEqual(move_alert_subtask["kind"], "repeated_motion_failure")
        self.assertIn("stale_anchor_warning", move_alert_subtask)
        self.assertIn("move_subtask@sv9", move_alert_subtask["stale_anchor_warning"])

    def test_in_place_rotate_opposite_direction_does_not_taboo_xyz_or_escalate(self) -> None:
        from pi_rua.embodied.manipulation.contracts import MoveRequest, MoveTarget, RelativeRotation

        pos = (0.15, -0.20, 0.85)
        stall_fb = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=pos,
            actual_pos=pos,
        )

        # Case 1: +1.5 rad then -1.5 rad around +z (MoveRequest objects)
        ws = WorkingStateLedger()
        req_pos = MoveRequest(
            targets=[MoveTarget(arm="main", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=1.5))]
        )
        req_neg_angle = MoveRequest(
            targets=[MoveTarget(arm="main", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=-1.5))]
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                stall_fb,
                request=req_pos,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=1,
            )
        )
        self.assertEqual(len(ws._arm("main").taboo_targets), 0)
        self.assertEqual(ws._arm("main").motion_failure_streak, 1)

        alert_opp = ws.record_motion(
            "move",
            stall_fb,
            request=req_neg_angle,
            start_positions={"main": pos},
            end_positions={"main": pos},
            end_state_version=2,
        )
        self.assertIsNone(alert_opp)
        self.assertEqual(len(ws._arm("main").taboo_targets), 0)
        self.assertEqual(ws._arm("main").motion_failure_streak, 1)

        # Case 2: +1.5 rad around +z then +1.5 rad around -z (opposite direction via flipped axis)
        ws_flip = WorkingStateLedger()
        req_neg_axis = {"targets": [{"arm": "main", "rotate": {"axis": [0.0, 0.0, -1.0], "angle_rad": 1.5}}]}
        self.assertIsNone(
            ws_flip.record_motion(
                "move",
                stall_fb,
                request=req_pos,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=1,
            )
        )
        self.assertIsNone(
            ws_flip.record_motion(
                "move",
                stall_fb,
                request=req_neg_axis,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=2,
            )
        )
        self.assertEqual(len(ws_flip._arm("main").taboo_targets), 0)
        self.assertEqual(ws_flip._arm("main").motion_failure_streak, 1)

    def test_in_place_rotate_same_direction_repeat_and_sign_equivalence_alerts(self) -> None:
        from pi_rua.embodied.manipulation.contracts import MoveRequest, MoveTarget, RelativeRotation

        pos = (0.15, -0.20, 0.85)
        stall_fb = _move_fb(
            stop_reason="stalled",
            pose_reached=False,
            target_pos=pos,
            actual_pos=pos,
        )

        # Case 1: identical direction repeated twice
        ws = WorkingStateLedger()
        req_z_pos = MoveRequest(
            targets=[MoveTarget(arm="main", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=1.5))]
        )
        self.assertIsNone(
            ws.record_motion(
                "move",
                stall_fb,
                request=req_z_pos,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=1,
            )
        )
        alert = ws.record_motion(
            "move",
            stall_fb,
            request=req_z_pos,
            start_positions={"main": pos},
            end_positions={"main": pos},
            end_state_version=2,
        )
        assert alert is not None
        self.assertEqual(alert["kind"], "repeated_motion_failure")
        self.assertEqual(alert["streak"], 2)
        self.assertTrue(alert["same_direction"])
        self.assertNotIn("taboo_targets_xyz", alert)
        self.assertEqual(len(ws._arm("main").taboo_targets), 0)

        # Case 2: ([0,0,1], +1.5) followed by equivalent ([0,0,-1], -1.5)
        ws_equiv = WorkingStateLedger()
        req_equiv = {"targets": [{"arm": "main", "rotate": {"axis": [0.0, 0.0, -1.0], "angle_rad": -1.5}}]}
        self.assertIsNone(
            ws_equiv.record_motion(
                "move",
                stall_fb,
                request=req_z_pos,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=1,
            )
        )
        alert_equiv = ws_equiv.record_motion(
            "move",
            stall_fb,
            request=req_equiv,
            start_positions={"main": pos},
            end_positions={"main": pos},
            end_state_version=2,
        )
        assert alert_equiv is not None
        self.assertEqual(alert_equiv["kind"], "repeated_motion_failure")
        self.assertEqual(alert_equiv["streak"], 2)
        self.assertTrue(alert_equiv["same_direction"])
        self.assertEqual(len(ws_equiv._arm("main").taboo_targets), 0)

        # Case 3: switching frame (world -> local) on a fresh ledger resets directional streak
        # so 2 stalls in different frames do not falsely trigger the 2-strike same-direction alert.
        ws_frame = WorkingStateLedger()
        self.assertIsNone(
            ws_frame.record_motion(
                "move",
                stall_fb,
                request=req_z_pos,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=1,
            )
        )
        req_local = MoveRequest(
            targets=[
                MoveTarget(
                    arm="main",
                    rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=1.5, frame="local"),
                )
            ]
        )
        self.assertIsNone(
            ws_frame.record_motion(
                "move",
                stall_fb,
                request=req_local,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=2,
            )
        )
        self.assertEqual(ws_frame._arm("main").motion_failure_streak, 1)
        self.assertEqual(ws_frame._arm("main").consecutive_failure_streak, 2)

        # Case 4: 3 alternating opposite in-place rotations keep incrementing consecutive_failure_streak
        # and fire the 3-strike repeated_motion_failure alert.
        ws_alt = WorkingStateLedger()
        req_z_neg = MoveRequest(
            targets=[MoveTarget(arm="main", rotate=RelativeRotation(axis=(0.0, 0.0, 1.0), angle_rad=-1.5))]
        )
        self.assertIsNone(
            ws_alt.record_motion(
                "move",
                stall_fb,
                request=req_z_pos,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=1,
            )
        )
        self.assertIsNone(
            ws_alt.record_motion(
                "move",
                stall_fb,
                request=req_z_neg,
                start_positions={"main": pos},
                end_positions={"main": pos},
                end_state_version=2,
            )
        )
        alert_alt = ws_alt.record_motion(
            "move",
            stall_fb,
            request=req_z_pos,
            start_positions={"main": pos},
            end_positions={"main": pos},
            end_state_version=3,
        )
        assert alert_alt is not None
        self.assertEqual(alert_alt["kind"], "repeated_motion_failure")
        self.assertEqual(alert_alt["streak"], 3)
        self.assertFalse(alert_alt["same_direction"])
        self.assertEqual(ws_alt._arm("main").consecutive_failure_streak, 3)


if __name__ == "__main__":
    unittest.main()
