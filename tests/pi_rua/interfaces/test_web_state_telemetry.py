"""Unit tests for embodied telemetry extraction and run_reader telemetry projection."""

import json
import math
import unittest

from pi_rua.embodied.presentation import ManipulationTelemetryExtractor
from pi_rua.runtime.artifacts.run_reader import project

_EXTRACTOR = ManipulationTelemetryExtractor()


def _extract_telemetry(out):
    return _EXTRACTOR.extract_point("move", out)


class WebStateTelemetryTests(unittest.TestCase):
    def test_extract_telemetry_valid_and_sanitized_values(self):
        out = {
            "state": {
                "native_steps": 18,
                "arms": {
                    "arm": {
                        "control_pose": {"position": [0.123456, -0.05, 0.301]},
                        "gripper": 0.45678,
                        "gripper_command": "close",
                    }
                },
            },
            "feedback": {
                "position_error_m": 0.003219,
                "pose_reached": True,
                "stop_reason": "reached",
            },
        }
        telem = _extract_telemetry(out)
        self.assertIsNotNone(telem)
        self.assertEqual(telem["step"], 18)
        self.assertEqual(telem["eef_pos"], [0.12346, -0.05, 0.301])
        self.assertEqual(telem["gripper"], 0.4568)
        self.assertEqual(telem["gripper_cmd"], "close")
        self.assertEqual(telem["pos_err_m"], 0.00322)
        self.assertTrue(telem["pose_reached"])
        self.assertEqual(telem["stop_reason"], "reached")

        # Reject bools and non-finite floats so JSON serialization stays valid
        bad = {
            "state": {
                "native_steps": float("inf"),
                "arms": {
                    "arm": {
                        "control_pose": {"position": [0.1, math.nan, 0.2]},
                        "gripper": True,
                        "gripper_command": float("nan"),
                    }
                },
            },
            "feedback": {"position_error_m": float("inf")},
        }
        self.assertIsNone(_extract_telemetry(bad))

        # Non-finite gripper_command / native_steps sanitized even when another telemetry field is valid
        mixed = {
            "state": {
                "native_steps": float("nan"),
                "arms": {
                    "arm": {
                        "control_pose": {"position": [0.1, 0.2, 0.3]},
                        "gripper_command": float("inf"),
                    }
                },
            },
        }
        telem_mixed = _extract_telemetry(mixed)
        self.assertIsNotNone(telem_mixed)
        self.assertIsNone(telem_mixed["step"])
        self.assertIsNone(telem_mixed["gripper_cmd"])
        json.dumps(telem_mixed, allow_nan=False)

    def test_project_collects_telemetry_and_resolves_call_aliases(self):
        events = [
            {
                "type": "AgentActivity",
                "kind": "tool_started",
                "timestamp": 1.0,
                "item_id": "item_1",
                "transport_call_id": "call_1",
                "exchange_id": "ex_1",
                "tool_names": ["move"],
            },
            {
                "type": "ToolResult",
                "timestamp": 2.0,
                "call_id": "call_1",
                "tool_name": "move",
                "success": True,
                "output": {
                    "captured_at": 2.0,
                    "state": {
                        "native_steps": 12,
                        "arms": {"arm0": {"control_pose": {"position": [0.1, 0.2, 0.3]}, "gripper": 1.0}},
                    },
                    "feedback": {"position_error_m": 0.001, "pose_reached": True},
                },
            },
        ]
        state = project(events, [], {}, "ep_test", telemetry_extractor=_EXTRACTOR)
        self.assertEqual(len(state["telemetry"]), 1)
        t0 = state["telemetry"][0]
        self.assertEqual(t0["call_id"], "item_1")
        self.assertEqual(t0["batch_id"], "ex_1")
        self.assertEqual(t0["tool_name"], "move")
        self.assertEqual(t0["eef_pos"], [0.1, 0.2, 0.3])

    def test_extract_telemetry_falls_back_to_nested_arm_feedback(self):
        out = {
            "state": {
                "native_steps": 24,
                "arms": {
                    "arm": {
                        "control_pose": {"position": [0.02, -0.04, 1.05]},
                        "gripper": 0.998,
                        "gripper_command": 1.0,
                    }
                },
            },
            "feedback": {
                "targets_reached": False,
                "stop_reason": "stalled",
                "arms": {
                    "arm": {
                        "position_error_m": 0.107263,
                        "pose_reached": False,
                    }
                },
            },
        }
        telem = _extract_telemetry(out)
        self.assertIsNotNone(telem)
        self.assertEqual(telem["pos_err_m"], 0.10726)
        self.assertFalse(telem["pose_reached"])
        self.assertEqual(telem["stop_reason"], "stalled")


if __name__ == "__main__":
    unittest.main()
