"""Unit tests for 6-DoF rotate/orientation_error_rad handling in memory evidence & structured_facts."""
from __future__ import annotations

import json
import unittest

from pi_rua.embodied.manipulation.memory import (
    extract_round,
    is_wrist_camera,
    render_structured_facts,
)
from pi_rua.embodied.manipulation.memory.ledger import (
    _extract_explicit_move_positions,
    _extract_move_rotations,
    format_milestone,
)


def _move_round(
    round_idx: int,
    args: dict,
    *,
    state_arms: dict | None = None,
    fb_arms: dict | None = None,
    stop_reason: str = "stalled",
    pose_reached: bool = False,
    sv: int | None = None,
) -> list[dict]:
    cid = f"call_{round_idx}_1"
    eff_sv = round_idx if sv is None else sv
    payload = {
        "state_version": eff_sv,
        "state": {
            "state_version": eff_sv,
            "native_steps": round_idx * 5,
            "arms": state_arms
            if state_arms is not None
            else {
                "arm": {
                    "control_pose": {"position": [0.1, 0.2, 0.3], "rpy": [3.14, 0.0, 0.0]},
                    "gripper": 1.0,
                }
            },
        },
        "feedback": {
            "action": "move",
            "stop_reason": stop_reason,
            "pose_reached": pose_reached,
            "steps_executed": 10,
            "arms": fb_arms
            if fb_arms is not None
            else {
                "arm": {
                    "pose_reached": pose_reached,
                    "actual_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.0],
                    "target_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 1.57],
                    "position_error_m": 0.002,
                    "orientation_error_rad": 0.82345,
                }
            },
        },
    }
    return [
        {"type": "function_call", "name": "mcp__pi_rua__move", "arguments": json.dumps(args), "call_id": cid},
        {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
    ]


class TestEvidence6DofAndWristCamera(unittest.TestCase):
    def test_wrist_camera_recognizes_rgb_gripper(self) -> None:
        self.assertTrue(is_wrist_camera("rgb_gripper"))
        self.assertTrue(is_wrist_camera("RGB_Gripper"))

    def test_raw_rpy_fallback_when_control_pose_has_only_position(self) -> None:
        items = _move_round(
            1,
            {"targets": [{"arm": "arm", "rotate": {"axis": [0, 0, 1], "angle_rad": 1.57}}]},
            state_arms={
                "arm": {
                    "control_pose": {
                        "position": [0.1234, -0.2345, 0.3456],
                        "quaternion": [0.0, 1.0, 0.0, 0.0],
                    },
                    "gripper": 0.8,
                }
            },
            fb_arms={
                "arm": {
                    "pose_reached": False,
                    "actual_pose": [0.999, 0.999, 0.999, 3.14159, -0.1234, 0.7854],
                    "target_pose": [0.1234, -0.2345, 0.3456, 3.14159, -0.1234, 2.3562],
                    "position_error_m": 0.004,
                    "orientation_error_rad": 0.654321,
                }
            },
        )
        ev = extract_round(items, 1)
        arm_info = ev.records[0].domain_payload["arms"]["arm"]
        # pos comes from control_pose, while rpy still falls back to actual_pose[3:6]
        self.assertEqual(arm_info["pos"], [0.123, -0.234, 0.346])
        self.assertEqual(arm_info["rpy"], [3.142, -0.123, 0.785])
        self.assertEqual(arm_info["orientation_error_rad"], 0.6543)


class TestStructuredFactsMoveRotate(unittest.TestCase):
    def test_pure_in_place_rotate_cardinal_and_ang_err_no_misleading_xyz(self) -> None:
        ev = extract_round(
            _move_round(
                2,
                {"targets": [{"arm": "arm", "rotate": {"axis": [0, 0, 1], "angle_rad": 1.5708}}]},
            ),
            2,
        )
        rec = ev.records[0].domain_payload
        self.assertEqual(_extract_explicit_move_positions(rec), {})
        self.assertEqual(_extract_move_rotations(rec), {"arm": "z,+1.57rad"})
        line = format_milestone(rec)
        self.assertEqual(line, "- r2.1 move(arm rotate(z,+1.57rad)) stalled err=0.002m ang_err=0.82rad (sv=2)")
        self.assertNotIn("->[", line)

        card, _ = render_structured_facts([ev])
        self.assertIn("move(arm rotate(z,+1.57rad)) stalled err=0.002m ang_err=0.82rad", card)

    def test_negative_axis_canonicalization_local_frame_non_cardinal_and_string_axis(self) -> None:
        neg_pos = extract_round(
            _move_round(
                1,
                {"targets": [{"arm": "arm", "rotate": {"axis": [0, 0, -1], "angle_rad": 1.5708}}]},
            ),
            1,
        ).records[0].domain_payload
        self.assertEqual(_extract_move_rotations(neg_pos), {"arm": "z,-1.57rad"})

        neg_neg = extract_round(
            _move_round(
                2,
                {"targets": [{"arm": "arm", "rotate": {"axis": [0, 0, -1], "angle_rad": -1.5708}}]},
            ),
            2,
        ).records[0].domain_payload
        self.assertEqual(_extract_move_rotations(neg_neg), {"arm": "z,+1.57rad"})

        local_rot = extract_round(
            _move_round(
                3,
                {"targets": [{"arm": "arm", "rotate": {"axis": [0, 1, 0], "angle_rad": -0.7854, "frame": "local"}}]},
            ),
            3,
        ).records[0].domain_payload
        self.assertEqual(_extract_move_rotations(local_rot), {"arm": "y,-0.79rad,local"})
        self.assertIn("move(arm rotate(y,-0.79rad,local))", format_milestone(local_rot))

        non_cardinal = extract_round(
            _move_round(
                4,
                {"targets": [{"arm": "arm", "rotate": {"axis": [1, 1, 0], "angle_rad": 1.5708, "frame": "world"}}]},
            ),
            4,
        ).records[0].domain_payload
        self.assertEqual(_extract_move_rotations(non_cardinal), {"arm": "[0.71,0.71,0],+1.57rad"})
        self.assertIn("move(arm rotate([0.71,0.71,0],+1.57rad))", format_milestone(non_cardinal))

        single_arm_str = extract_round(
            _move_round(
                5,
                {"arm": "main", "rotate": {"axis": "x", "angle_rad": 0.5, "frame": "local"}},
            ),
            5,
        ).records[0].domain_payload
        self.assertEqual(_extract_move_rotations(single_arm_str), {"main": "x,+0.50rad,local"})

    def test_ang_err_threshold_and_reached_omission(self) -> None:
        small_err = extract_round(
            _move_round(
                1,
                {"targets": [{"arm": "arm", "rotate": {"axis": [0, 0, 1], "angle_rad": 0.5}}]},
                fb_arms={
                    "arm": {
                        "pose_reached": False,
                        "actual_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.0],
                        "target_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.5],
                        "position_error_m": 0.04,
                        "orientation_error_rad": 0.049,
                    }
                },
            ),
            1,
        ).records[0].domain_payload
        self.assertNotIn("ang_err=", format_milestone(small_err))

        reached = extract_round(
            _move_round(
                2,
                {"targets": [{"arm": "arm", "rotate": {"axis": [0, 0, 1], "angle_rad": 0.5}}]},
                stop_reason="pose_reached",
                pose_reached=True,
                fb_arms={
                    "arm": {
                        "pose_reached": True,
                        "actual_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.5],
                        "target_pose": [0.1, 0.2, 0.3, 3.14, 0.0, 0.5],
                        "position_error_m": 0.001,
                        "orientation_error_rad": 0.08,
                    }
                },
            ),
            2,
        ).records[0].domain_payload
        self.assertEqual(format_milestone(reached), "- r2.1 move(arm rotate(z,+0.50rad)) reached (sv=2)")

    def test_combined_position_and_rotate_and_dual_arm(self) -> None:
        combined = extract_round(
            _move_round(
                3,
                {
                    "targets": [
                        {
                            "arm": "arm",
                            "position": [0.25, -0.1, 0.45],
                            "rotate": {"axis": [0, 0, 1], "angle_rad": -0.7854, "frame": "local"},
                        }
                    ]
                },
            ),
            3,
        ).records[0].domain_payload
        self.assertEqual(
            format_milestone(combined),
            "- r3.1 move(arm->[0.250,-0.100,0.450]+rot(z,-0.79rad,local)) stalled err=0.002m ang_err=0.82rad (sv=3)",
        )

        dual = extract_round(
            _move_round(
                4,
                {
                    "targets": [
                        {"arm": "left", "position": [0.1, 0.2, 0.3]},
                        {"arm": "right", "rotate": {"axis": [1, 0, 0], "angle_rad": 1.0}},
                    ]
                },
                state_arms={
                    "left": {"control_pose": {"position": [0.1, 0.2, 0.3]}, "gripper": 1.0},
                    "right": {"control_pose": {"position": [-0.1, 0.2, 0.3]}, "gripper": 1.0},
                },
                fb_arms={
                    "left": {"pose_reached": True, "target_pose": [0.1, 0.2, 0.3, 0, 0, 0], "position_error_m": 0.001},
                    "right": {
                        "pose_reached": False,
                        "target_pose": [-0.1, 0.2, 0.3, 1.0, 0, 0],
                        "position_error_m": 0.001,
                        "orientation_error_rad": 0.55,
                    },
                },
            ),
            4,
        ).records[0].domain_payload
        self.assertEqual(
            format_milestone(dual),
            "- r4.1 move(left->[0.100,0.200,0.300], right rotate(x,+1.00rad)) stalled err=0.001m ang_err=0.55rad (sv=4)",
        )


if __name__ == "__main__":
    unittest.main()
