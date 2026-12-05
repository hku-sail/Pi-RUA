"""Focused unit tests for P1-2 M2 holding state machine, P0-1 phase-scoped belief reconciliation, and P1-3 CALL_ERROR fidelity."""
from __future__ import annotations

import base64
import json
import unittest
from typing import Any

from pi_rua.embodied.manipulation.memory import (
    acted_arms_for_record,
    extract_round,
    keyframes_v2,
    render_structured_facts,
    select_keyframes_v2,
)
from pi_rua.embodied.manipulation.memory import anchors as anchors_mod
from pi_rua.embodied.manipulation.memory import note_filter as note_filter_mod

_SEC5_HEADER = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"


def _img(tag: str) -> dict[str, Any]:
    b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


def _mk_round(
    rnum: int,
    tool: str,
    args: dict[str, Any],
    payload: dict[str, Any],
    *,
    note: str | None = None,
    images: list[dict[str, Any]] | None = None,
) -> Any:
    cid = f"call_{rnum}_1"
    items: list[dict[str, Any]] = []
    if note is not None:
        items.append({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": note}],
        })
    out_parts: list[dict[str, Any]] = list(images or [])
    out_parts.append({"type": "input_text", "text": json.dumps(payload)})
    items.extend([
        {
            "type": "function_call",
            "name": f"mcp__pi_rua__{tool}",
            "arguments": json.dumps(args),
            "call_id": cid,
        },
        {"type": "function_call_output", "call_id": cid, "output": out_parts},
    ])
    return extract_round(items, rnum)


def _section(rendered: str, start_prefix: str, end_prefix: str | None = None) -> str:
    idx = rendered.index(start_prefix)
    tail = rendered[idx:]
    if end_prefix is not None and end_prefix in tail:
        return tail[: tail.index(end_prefix)]
    return tail


class TestP12HoldingStateMachineAndMutations(unittest.TestCase):
    def test_defensive_release_while_not_holding_no_mutation_and_no_slot_m(self) -> None:
        blocks = [
            _mk_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["agentview"]},
                images=[_img("s1_agent")],
            ),
            _mk_round(
                2,
                "ground_target",
                {"target_description": "knob"},
                {"call_ok": True, "point_3d": [0.30, 0.20, 0.80], "image_state_version": 0},
            ),
            _mk_round(
                3,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s3_def_rel",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.30, 0.20, 0.80]}}}},
                    "feedback": {
                        "action": "release",
                        "stop_reason": "gripper_settled",
                        "steps_executed": 6,
                        "arms": {"arm": {"opening_status": "reached"}},
                    },
                },
                images=[_img("s3_def_rel")],
            ),
            _mk_round(
                4,
                "move",
                {"arm": "arm", "position": [0.30, 0.20, 0.90]},
                {
                    "call_ok": True,
                    "snapshot_id": "s4_cut",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.30, 0.20, 0.90]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                images=[_img("s4_cut")],
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        self.assertIn('(sv=0, FRESH): [0.300,0.200,0.800] "knob"', rendered)
        self.assertNotIn("MAY_HAVE_MOVED", rendered)

        labels, _ = keyframes_v2(
            blocks,
            preserve_initial_frame=True,
            max_keyframes=6,
            max_milestone_keyframes=3,
        )
        snaps = [lbl["snapshot"] for lbl in labels]
        self.assertEqual(snaps, ["s1", "s4_cut"])
        self.assertNotIn("s3_def_rel", snaps)

    def test_in_place_fixture_grasp_and_release_retracts_mutation_preserves_phase_and_keeps_slot_m(self) -> None:
        blocks = [
            _mk_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["agentview"]},
                images=[_img("s1_agent")],
            ),
            _mk_round(
                2,
                "ground_target",
                {"target_description": "stove knob"},
                {"call_ok": True, "point_3d": [0.30, 0.20, 0.80], "image_state_version": 0},
            ),
            # Early draft belief note on stove knob (pre-grasp)
            _mk_round(
                3,
                "locate",
                {"method": "epipolar"},
                {"call_ok": True, "method": "epipolar", "state_version": 0},
            ),
            _mk_round(
                4,
                "crop_zoom",
                {},
                {"call_ok": True, "state_version": 0},
                note="Confirmed stove knob draft at [0.300, 0.200, 0.800].",
            ),
            # In-place clamp + twist (< 0.025m displacement) + release on fixed fixture
            _mk_round(
                5,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s5_grasp",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.300, 0.200, 0.800]}}}},
                    "feedback": {
                        "action": "grasp",
                        "stop_reason": "gripper_settled",
                        "steps_executed": 6,
                        "arms": {"arm": {"opening_status": "stalled"}},
                    },
                },
                images=[_img("s5_grasp")],
            ),
            _mk_round(
                6,
                "move",
                {"arm": "arm", "position": [0.305, 0.200, 0.800]},
                {
                    "call_ok": True,
                    "snapshot_id": "s6_twist",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.305, 0.200, 0.800]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                images=[_img("s6_twist")],
            ),
            _mk_round(
                7,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s7_rel",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [0.305, 0.200, 0.800]}}}},
                    "feedback": {
                        "action": "release",
                        "stop_reason": "gripper_settled",
                        "steps_executed": 6,
                        "arms": {"arm": {"opening_status": "reached"}},
                    },
                },
                images=[_img("s7_rel")],
            ),
            # Refined belief note AFTER in-place release: because in-place grasp was retracted,
            # r4 and r9 are in the SAME P0-1 phase -> r9 supersedes r4!
            _mk_round(
                8,
                "locate",
                {"method": "epipolar"},
                {"call_ok": True, "method": "epipolar", "state_version": 3},
            ),
            _mk_round(
                9,
                "move",
                {"arm": "arm", "position": [0.32, 0.22, 0.90]},
                {
                    "call_ok": True,
                    "snapshot_id": "s9_cut",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 4, "arms": {"arm": {"control_pose": {"position": [0.32, 0.22, 0.90]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                note="Confirmed stove knob refined center at [0.315, 0.205, 0.800].",
                images=[_img("s9_cut")],
            ),
        ]

        rendered, _ = render_structured_facts(blocks)
        # Tentative grasp retracted -> anchor stays FRESH
        self.assertIn('(sv=0, FRESH): [0.300,0.200,0.800] "stove knob"', rendered)
        self.assertNotIn("MAY_HAVE_MOVED", rendered)
        # In-place release did NOT split P0-1 phase -> r9 supersedes r4
        sec5 = _section(rendered, _SEC5_HEADER)
        self.assertNotIn("stove knob draft", sec5)
        self.assertIn("stove knob refined center", sec5)

        # In-place release STILL counts as an effective Slot M milestone keyframe!
        selected = select_keyframes_v2(
            blocks,
            preserve_initial_frame=True,
            max_keyframes=8,
            max_milestone_keyframes=4,
        )
        milestone_snaps = [sf.label["snapshot"] for sf in selected if sf.slot == "milestone"]
        self.assertIn("s5_grasp", milestone_snaps)
        self.assertIn("s7_rel", milestone_snaps)

    def test_transported_release_uses_008m_radius_and_splits_phase(self) -> None:
        blocks = [
            _mk_round(
                1,
                "ground_target",
                {"target_description": "src obj"},
                {"call_ok": True, "point_3d": [0.10, 0.00, 0.80], "image_state_version": 0},
            ),
            # 0.05m from drop point [0.25, 0.00, 0.80] -> <= 0.08m -> MAY_HAVE_MOVED<release>
            _mk_round(
                2,
                "ground_target",
                {"target_description": "near drop"},
                {"call_ok": True, "point_3d": [0.30, 0.00, 0.80], "image_state_version": 0},
            ),
            # 0.14m from drop point [0.25, 0.00, 0.80] -> > 0.08m -> STATIC_REF (NOT MAY_HAVE_MOVED!)
            _mk_round(
                3,
                "ground_target",
                {"target_description": "neighbor 14cm"},
                {"call_ok": True, "point_3d": [0.39, 0.00, 0.80], "image_state_version": 0},
            ),
            # Separate r3 ground_target from r5 epipolar with a non-exploratory move at r4
            _mk_round(
                4,
                "move",
                {"arm": "arm", "position": [0.10, 0.00, 0.92]},
                {"call_ok": True, "state_version": 0},
            ),
            # Pre-transport belief note (after epipolar at r5 so it lives in Section 5)
            _mk_round(
                5,
                "locate",
                {"method": "epipolar"},
                {"call_ok": True, "method": "epipolar", "state_version": 0},
            ),
            _mk_round(
                6,
                "move",
                {"arm": "arm", "position": [0.10, 0.00, 0.88]},
                {"call_ok": True, "state_version": 0},
                note="Confirmed target zone pre-transport at [0.250, 0.000, 0.800].",
            ),
            _mk_round(
                7,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "stalled"}}},
                },
            ),
            _mk_round(
                8,
                "move",
                {"arm": "arm", "position": [0.25, 0.00, 0.80]},
                {
                    "call_ok": True,
                    "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.25, 0.00, 0.80]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
            ),
            _mk_round(
                9,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [0.25, 0.00, 0.80]}}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "reached"}}},
                },
            ),
            # Post-transport belief note at same XY -> different phase -> MUST NOT supersede r6!
            _mk_round(
                10,
                "locate",
                {"method": "epipolar"},
                {"call_ok": True, "method": "epipolar", "state_version": 3},
            ),
            _mk_round(
                11,
                "move",
                {"arm": "arm", "position": [0.25, 0.00, 0.90]},
                {"call_ok": True, "state_version": 4},
                note="Confirmed target zone post-transport at [0.255, 0.005, 0.800].",
            ),
        ]

        rendered, _ = render_structured_facts(blocks)
        self.assertIn('(sv=0, MAY_HAVE_MOVED<grasp@sv1>): [0.100,0.000,0.800] "src obj"', rendered)
        self.assertIn('(sv=0, MAY_HAVE_MOVED<release@sv3>): [0.300,0.000,0.800] "near drop"', rendered)
        self.assertIn('(sv=0, STATIC_REF(pre-release@sv3)): [0.390,0.000,0.800] "neighbor 14cm"', rendered)
        sec5 = _section(rendered, _SEC5_HEADER)
        self.assertIn("target zone pre-transport", sec5)
        self.assertIn("target zone post-transport", sec5)

    def test_regrasp_and_subtask_transition_while_holding_preserve_holding_state(self) -> None:
        blocks = [
            _mk_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["agentview"]},
                images=[_img("s1")],
            ),
            _mk_round(
                2,
                "ground_target",
                {"target_description": "drop pad"},
                {"call_ok": True, "point_3d": [0.40, 0.00, 0.80], "image_state_version": 3},
            ),
            # Grasp at x=0.10
            _mk_round(
                3,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s3_g1",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "stalled"}}},
                },
                images=[_img("s3_g1")],
            ),
            # Stalled move partway to x=0.40 still records carry displacement!
            _mk_round(
                4,
                "move",
                {"arm": "arm", "position": [0.40, 0.00, 0.80]},
                {
                    "call_ok": True,
                    "snapshot_id": "s4_mv",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.39, 0.00, 0.80]}}}},
                    "feedback": {"stop_reason": "stalled", "pose_reached": False},
                },
                images=[_img("s4_mv")],
            ),
            # Re-grasp at x=0.39 while already holding preserves original grasp_pos & max_carry_disp_m
            _mk_round(
                5,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s5_g2",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.39, 0.00, 0.80]}}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "stalled"}}},
                },
                images=[_img("s5_g2")],
            ),
            # Subtask transition while holding MUST NOT reset holding tracker
            _mk_round(
                6,
                "submit_subtask",
                {},
                {"call_ok": True, "state_version": 3, "feedback": {"stop_reason": "subtask_advanced"}},
            ),
            # Release in subtask 2 at x=0.39 (0.29m from original grasp at x=0.10!) -> effective & transported!
            _mk_round(
                7,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s7_rel",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 4, "arms": {"arm": {"control_pose": {"position": [0.39, 0.00, 0.80]}}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "reached"}}},
                },
                images=[_img("s7_rel")],
            ),
            _mk_round(
                8,
                "move",
                {"arm": "arm", "position": [0.39, 0.00, 0.90]},
                {
                    "call_ok": True,
                    "snapshot_id": "s8_cut",
                    "image_cameras": ["agentview"],
                    "state": {"state_version": 5, "arms": {"arm": {"control_pose": {"position": [0.39, 0.00, 0.90]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                images=[_img("s8_cut")],
            ),
        ]

        rendered, _ = render_structured_facts(blocks)
        self.assertIn('(sv=3, MAY_HAVE_MOVED<release@sv4>): [0.400,0.000,0.800] "drop pad"', rendered)

        selected = select_keyframes_v2(
            blocks,
            preserve_initial_frame=True,
            max_keyframes=10,
            max_milestone_keyframes=6,
        )
        milestone_snaps = [sf.label["snapshot"] for sf in selected if sf.slot == "milestone"]
        self.assertIn("s7_rel", milestone_snaps)

    def test_is_far_from_formal_keeps_015m_radius(self) -> None:
        # Formal anchor at [0.00, 0.00, 0.80];
        # Early distant project anchor at [0.50, 0.00, 0.80] (0.50m > 0.15m);
        # Two later near-formal project anchors at [0.12, 0.00, 0.80] (0.12m <= 0.15m, > 0.08m!)
        # and [0.13, 0.00, 0.80] (0.13m <= 0.15m, > 0.08m!).
        # Because _is_far_from_formal still uses 0.15m, the two 0.12m/0.13m probes are NOT far
        # and MUST NOT evict the distant [0.50, 0.00, 0.80] project anchor!
        self.assertEqual(anchors_mod._ANCHOR_PROXIMITY_RADIUS_M, 0.15)
        self.assertEqual(anchors_mod._LOCAL_MUTATION_RADIUS_M, 0.08)

        blocks = [
            _mk_round(
                1,
                "locate",
                {"method": "triangulate"},
                {
                    "call_ok": True,
                    "method": "triangulate",
                    "state_version": 0,
                    "geometry": {"valid": True, "point_xyz": [0.00, 0.00, 0.80]},
                },
            ),
            _mk_round(
                2,
                "locate",
                {"method": "project", "points_xyz": [[0.50, 0.00, 0.80]]},
                {
                    "call_ok": True,
                    "method": "project",
                    "state_version": 0,
                    "points_xyz": [[0.50, 0.00, 0.80]],
                    "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
                },
            ),
            _mk_round(
                3,
                "locate",
                {"method": "project", "points_xyz": [[0.12, 0.00, 0.80], [0.13, 0.05, 0.80]]},
                {
                    "call_ok": True,
                    "method": "project",
                    "state_version": 0,
                    "points_xyz": [[0.12, 0.00, 0.80], [0.13, 0.05, 0.80]],
                    "projections": {
                        "agentview": [
                            {"id": 1, "in_front": True, "in_bounds": True},
                            {"id": 2, "in_front": True, "in_bounds": True},
                        ]
                    },
                },
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec2 = _section(rendered, "[2. Spatial Anchors", "[3. Physical Action")
        self.assertIn("[0.500,0.000,0.800]", sec2)


class TestP01PhaseScopedBeliefReconciliation(unittest.TestCase):
    def test_same_phase_single_target_refinement_supersedes_earlier_draft(self) -> None:
        blocks = [
            _mk_round(1, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
            _mk_round(
                2,
                "crop_zoom",
                {},
                {"call_ok": True, "state_version": 0},
                note="Confirmed bowl initial estimate at [0.100, 0.200, 0.800].",
            ),
            _mk_round(3, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
            _mk_round(
                4,
                "move",
                {"arm": "arm", "position": [0.13, 0.21, 0.90]},
                {"call_ok": True, "state_version": 0},
                note="Confirmed bowl actual center at [0.130, 0.210, 0.800].",
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec5 = _section(rendered, _SEC5_HEADER)
        self.assertNotIn("bowl initial estimate", sec5)
        self.assertIn("- r4 (locate): Confirmed bowl actual center at [0.130, 0.210, 0.800].", sec5)

    def test_multi_object_note_not_superseded_by_single_object_update(self) -> None:
        blocks = [
            _mk_round(1, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
            _mk_round(
                2,
                "crop_zoom",
                {},
                {"call_ok": True, "state_version": 0},
                note="Localized bowl at [0.100, 0.200, 0.800] and cup at [0.500, -0.100, 0.820].",
            ),
            _mk_round(3, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
            _mk_round(
                4,
                "move",
                {"arm": "arm", "position": [0.12, 0.21, 0.90]},
                {"call_ok": True, "state_version": 0},
                note="Localized bowl refined at [0.120, 0.210, 0.800].",
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec5 = _section(rendered, _SEC5_HEADER)
        # Cup [0.500, -0.100] is NOT covered by r4 -> r2 MUST survive!
        self.assertIn("- r2 (locate): Localized bowl at [0.100, 0.200, 0.800] and cup at [0.500, -0.100, 0.820].", sec5)
        self.assertIn("- r4 (locate): Localized bowl refined at [0.120, 0.210, 0.800].", sec5)

    def test_cross_phase_notes_never_supersede_and_pre_grasp_text_belongs_to_pre_grasp_phase(self) -> None:
        # r2 note (phase 0) and r3 note authored BEFORE r3 grasp (phase 0 -> < 3!) are same phase,
        # so r3 supersedes r2. Meanwhile r5 note (phase 1, AFTER r3 grasp) is in a different phase
        # so r5 MUST NOT supersede r3!
        blocks = [
            _mk_round(1, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
            _mk_round(
                2,
                "crop_zoom",
                {},
                {"call_ok": True, "state_version": 0},
                note="Confirmed mug draft at [0.100, 0.200, 0.800].",
            ),
            # r3 assistant note is written BEFORE r3 grasp executes -> belongs to phase 0 (< 3)!
            _mk_round(
                3,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.11, 0.20, 0.80]}}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "stalled"}}},
                },
                note="Confirmed mug pre-grasp refined at [0.110, 0.200, 0.800].",
            ),
            _mk_round(4, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 1}),
            _mk_round(
                5,
                "move",
                {"arm": "arm", "position": [0.11, 0.20, 0.90]},
                {"call_ok": True, "state_version": 2},
                note="Confirmed mug post-grasp position at [0.115, 0.205, 0.800].",
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec5 = _section(rendered, _SEC5_HEADER)
        # r3 (phase 0) superseded r2 (phase 0)
        self.assertNotIn("mug draft", sec5)
        self.assertIn("mug pre-grasp refined", sec5)
        # r5 (phase 1) did NOT supersede r3 (phase 0)
        self.assertIn("mug post-grasp position", sec5)

    def test_milestone_notes_and_coordinate_free_qualitative_notes_never_superseded(self) -> None:
        blocks = [
            _mk_round(1, "capture_scene", {}, {"call_ok": True, "state_version": 0}),
            # Coordinate-free qualitative note (matches _CONFIRMED_FACT_RE, zero coords)
            _mk_round(
                2,
                "crop_zoom",
                {},
                {"call_ok": True, "state_version": 0},
                note="Confirmed cabinet door is hinged on the left side.",
            ),
            # Recovery milestone note mentioning [0.100, 0.200, 0.800]
            _mk_round(
                3,
                "move",
                {"arm": "arm", "position": [0.10, 0.20, 0.80]},
                {"call_ok": True, "state_version": 0, "feedback": {"stop_reason": "stalled"}},
            ),
            _mk_round(
                4,
                "move",
                {"arm": "arm", "position": [0.10, 0.20, 0.90]},
                {"call_ok": True, "state_version": 0, "feedback": {"stop_reason": "pose_reached"}},
                note="Stalled contacting lip at [0.100, 0.200, 0.800]; retracted safely.",
            ),
            # Later same-phase Belief Note at identical XY [0.100, 0.200]
            _mk_round(5, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
            _mk_round(
                6,
                "crop_zoom",
                {},
                {"call_ok": True, "state_version": 0},
                note="Confirmed updated knob point at [0.105, 0.202, 0.800].",
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec5 = _section(rendered, _SEC5_HEADER)
        self.assertIn("cabinet door is hinged on the left side", sec5)
        self.assertIn("- r4 (recovery): Stalled contacting lip at [0.100, 0.200, 0.800]", sec5)
        self.assertIn("- r6 (locate): Confirmed updated knob point at [0.105, 0.202, 0.800].", sec5)

    def test_catchall_drops_pure_eef_status_note_using_prev_round_pose_not_current_round(self) -> None:
        blocks = [
            _mk_round(
                1,
                "move",
                {"arm": "arm", "position": [0.21, -0.30, 0.45]},
                {
                    "call_ok": True,
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.21, -0.30, 0.45]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
            ),
            # r2: pure EEF status note whose only coordinate [0.215, -0.300, 0.450] is 0.005m <= 0.03m
            # from round_arm_poses[1] -> MUST be dropped!
            _mk_round(
                2,
                "move",
                {"arm": "arm", "position": [0.22, -0.30, 0.45]},
                {
                    "call_ok": True,
                    "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.22, -0.30, 0.45]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                note="Arm is now at [0.215, -0.300, 0.450], trying slight adjustment.",
            ),
            # r3: target note mentions [0.550, 0.120, 0.780] which IS round_arm_poses[3] (after r3 move),
            # NOT round_arm_poses[2] ([0.22, -0.30, 0.45]) -> MUST be KEPT because r - 1 pose is far!
            _mk_round(
                3,
                "move",
                {"arm": "arm", "position": [0.55, 0.12, 0.78]},
                {
                    "call_ok": True,
                    "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [0.55, 0.12, 0.78]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                note="Heading to bowl rim [0.550, 0.120, 0.780] now.",
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec5 = _section(rendered, _SEC5_HEADER)
        self.assertNotIn("Arm is now at [0.215, -0.300, 0.450]", sec5)
        self.assertIn("- r3 (note): Heading to bowl rim [0.550, 0.120, 0.780] now.", sec5)

    def test_world_xy_coord_extractor_filters_non_world_tuples_and_handles_unicode_minus(self) -> None:
        # Reject 4-tuples, integer pairs, out-of-range floats, and keyword-prefixed tuples
        noise = (
            "pixel=(200, 350), px=[0.12, 0.34], bbox=[0.10, 0.20, 0.50, 0.60], "
            "quat=(0.0, 0.0, 0.707, 0.707), rpy=[0.10, 0.20, 1.57], "
            "euler=(0.1, 0.2, 0.3), size=[0.12, 0.08, 0.05], dim=(0.15, 0.10), "
            "extent=[0.2, 0.3, 0.4], resolution=(640.0, 480.0), big=[12.5, 0.5, 0.8], "
            "four=(0.1, 0.2, 0.3, 0.4)"
        )
        self.assertEqual(note_filter_mod._extract_world_xy_coords(noise), [])

        # Accept valid 2-tuples and 3-tuples including Unicode minus, strip EEF within <= 0.03m
        text = "EEF at [0.210, −0.300, 0.450]; target bowl at (−0.125, 0.340, 0.810) and tray [0.40, −0.10]."
        coords = note_filter_mod._extract_world_xy_coords(
            text, prev_arm_poses=[(0.215, -0.300, 0.455)]
        )
        self.assertEqual(coords, [(-0.125, 0.34), (0.4, -0.1)])

    def test_soft_cap_trims_oldest_generic_before_locate_while_preserving_all_milestones(self) -> None:
        blocks: list[Any] = [_mk_round(1, "capture_scene", {}, {"call_ok": True, "state_version": 0})]
        r = 2
        # 5 generic (note) entries at distinct non-overlapping XY positions
        for i in range(5):
            blocks.append(
                _mk_round(
                    r,
                    "crop_zoom",
                    {},
                    {"call_ok": True, "state_version": 0},
                    note=f"Confirmed generic_note_{i} at [{0.10 * i:.3f}, 0.800, 0.800].",
                )
            )
            r += 1
        # 5 (locate) entries at distinct non-overlapping XY positions
        for j in range(5):
            blocks.append(
                _mk_round(r, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0})
            )
            r += 1
            blocks.append(
                _mk_round(
                    r,
                    "crop_zoom",
                    {},
                    {"call_ok": True, "state_version": 0},
                    note=f"Confirmed locate_note_{j} at [{0.10 * j:.3f}, -0.800, 0.800].",
                )
            )
            r += 1
        # 3 (recovery) milestone notes -> MUST ALL survive regardless of the 8-Belief cap!
        for k in range(3):
            blocks.append(
                _mk_round(
                    r,
                    "move",
                    {"arm": "arm", "position": [0.0, 0.0, 0.9]},
                    {"call_ok": True, "state_version": 0, "feedback": {"stop_reason": "stalled"}},
                )
            )
            r += 1
            blocks.append(
                _mk_round(
                    r,
                    "move",
                    {"arm": "arm", "position": [0.0, 0.0, 0.95]},
                    {"call_ok": True, "state_version": 0, "feedback": {"stop_reason": "pose_reached"}},
                    note=f"Recovery milestone_{k} succeeded after stall.",
                )
            )
            r += 1

        # Total: 10 Belief Notes (5 generic + 5 locate) + 3 Milestone Notes -> cap drops 2 oldest generic!
        rendered, _ = render_structured_facts(blocks)
        sec5 = _section(rendered, _SEC5_HEADER)
        self.assertNotIn("generic_note_0", sec5)
        self.assertNotIn("generic_note_1", sec5)
        for i in (2, 3, 4):
            self.assertIn(f"generic_note_{i}", sec5)
        for j in range(5):
            self.assertIn(f"locate_note_{j}", sec5)
        for k in range(3):
            self.assertIn(f"Recovery milestone_{k}", sec5)

        # Overflow beyond all generic entries (2 generic + 9 locate = 11 belief notes):
        # drops both generic notes first, then oldest locate_note_0, keeping locate_note_1..8.
        blocks_loc: list[Any] = [_mk_round(1, "capture_scene", {}, {"call_ok": True, "state_version": 0})]
        r2 = 2
        for i in range(2):
            blocks_loc.append(
                _mk_round(
                    r2,
                    "crop_zoom",
                    {},
                    {"call_ok": True, "state_version": 0},
                    note=f"Confirmed gen_overflow_{i} at [{0.20 * i:.3f}, 0.900, 0.800].",
                )
            )
            r2 += 1
        for j in range(9):
            blocks_loc.append(
                _mk_round(r2, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0})
            )
            r2 += 1
            blocks_loc.append(
                _mk_round(
                    r2,
                    "crop_zoom",
                    {},
                    {"call_ok": True, "state_version": 0},
                    note=f"Confirmed loc_overflow_{j} at [{0.20 * j:.3f}, -0.900, 0.800].",
                )
            )
            r2 += 1
        rendered_loc, _ = render_structured_facts(blocks_loc)
        sec5_loc = _section(rendered_loc, _SEC5_HEADER)
        self.assertNotIn("gen_overflow_0", sec5_loc)
        self.assertNotIn("gen_overflow_1", sec5_loc)
        self.assertNotIn("loc_overflow_0", sec5_loc)
        for j in range(1, 9):
            self.assertIn(f"loc_overflow_{j}", sec5_loc)

    def test_inlined_complete_belief_note_supersedes_older_same_phase_draft_without_duplication(self) -> None:
        blocks = [
            # Earlier draft belief note at [0.100, 0.200, 0.800] (not inlined in Section 2)
            _mk_round(1, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
            _mk_round(
                2,
                "crop_zoom",
                {},
                {"call_ok": True, "state_version": 0},
                note="Confirmed bowl draft via epipolar at [0.100, 0.200, 0.800].",
            ),
            # Later formal triangulate anchor at [0.120, 0.210, 0.800] whose short r4 confirmation
            # is inlined completely in Section 2 (inlined_complete_rounds={4})
            _mk_round(
                3,
                "locate",
                {"method": "triangulate"},
                {
                    "call_ok": True,
                    "method": "triangulate",
                    "state_version": 0,
                    "geometry": {"valid": True, "point_xyz": [0.12, 0.21, 0.80]},
                },
            ),
            _mk_round(
                4,
                "move",
                {"arm": "arm", "position": [0.12, 0.21, 0.90]},
                {"call_ok": True, "state_version": 0},
                note="Confirmed bowl final at [0.120, 0.210, 0.800].",
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec2 = _section(rendered, "[2. Spatial Anchors", "[3. Physical Action")
        self.assertIn('note="Confirmed bowl final at [0.120, 0.210, 0.800]."', sec2)
        # r4 (inlined) superseded r2 (stale draft) AND r4 itself is not duplicated in Section 5!
        self.assertNotIn("bowl draft via epipolar", rendered)
        self.assertNotIn(_SEC5_HEADER, rendered)


class TestP13TabooCallErrorFidelity(unittest.TestCase):
    def test_call_error_renders_compact_80_char_cause_and_collapses_float_variants(self) -> None:
        long_err = (
            "RequestRejected: target pose exceeds workspace safety boundary along +X axis "
            "because wrist link would collide with enclosure wall at x=0.950m"
        )
        blocks = [
            _mk_round(
                1,
                "move",
                {"arm": "arm", "position": [0.912, 0.103, 0.501]},
                {
                    "call_ok": False,
                    "error": "RequestRejected: target [0.912, 0.103, 0.501] out of bounds",
                    "state_version": 0,
                },
            ),
            _mk_round(
                2,
                "move",
                {"arm": "arm", "position": [0.925, 0.110, 0.505]},
                {
                    "call_ok": False,
                    "error": "RequestRejected: target [0.925, 0.110, 0.505] out of bounds",
                    "state_version": 0,
                },
            ),
            _mk_round(
                3,
                "move",
                {"arm": "arm", "position": [-0.950, 0.000, 0.500]},
                {
                    "call_ok": False,
                    "error": long_err,
                    "state_version": 0,
                },
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec4 = _section(rendered, "[4. Failure / Taboo Ledger")

        # Repeated parameterized rejections collapse into CALL_ERROR x2 with latest error text
        self.assertIn(
            "- CALL_ERROR x2 on arm toward [0.925,0.110,0.505] "
            "(cause_hint=RequestRejected: target [0.925, 0.110, 0.505] out of bounds; rounds 1,2)",
            sec4,
        )
        # Long error is truncated to <= 80 chars and rendered as cause_hint
        long_line = next(
            ln for ln in sec4.splitlines() if "toward [-0.950,0.000,0.500]" in ln
        )
        self.assertIn("CALL_ERROR x1 on arm", long_line)
        self.assertIn("cause_hint=RequestRejected: target pose exceeds workspace", long_line)
        hint_part = long_line.split("cause_hint=", 1)[1].split("; rounds", 1)[0]
        self.assertLessEqual(len(hint_part), 80)
        self.assertTrue(hint_part.endswith("..."))

    def test_p0_1_box_noun_mixed_int_coord_and_carried_eef_pose_after_locate(self) -> None:
        # "box" as an object noun ("butter box at [...]") and mixed int/float 3-tuples
        # ([0, 0.20, 0.80]) must be parsed; "box=[...]" stays rejected.
        self.assertEqual(
            note_filter_mod._extract_world_xy_coords(
                "Butter box at [0.100, 0.200, 0.800]; px (50.0, 60.0) -> [0, 0.250, 0.800]; box=[0.50, 0.50]"
            ),
            [(0.1, 0.2), (0.0, 0.25)],
        )

        # Round 1 updates arm pose; round 2 is crop_zoom (no state.arms); round 3 note
        # mentions only round 1's carried-forward EEF pose -> must be dropped by catch-all.
        # Round 4 & 5 refine "butter box" -> round 4 must be superseded by round 5.
        blocks = [
            _mk_round(
                1,
                "move",
                {"arm": "arm", "position": [0.210, -0.300, 0.450]},
                {
                    "call_ok": True,
                    "state": {
                        "arms": {
                            "arm": {
                                "control_pose": {"position": [0.210, -0.300, 0.450]},
                                "gripper": 1.0,
                            }
                        }
                    },
                    "feedback": {"steps_executed": 5, "stop_reason": "reached"},
                },
            ),
            _mk_round(
                2,
                "crop_zoom",
                {"view": "head"},
                {"call_ok": True, "ok": True},
            ),
            _mk_round(
                3,
                "move",
                {"arm": "arm", "position": [0.220, -0.300, 0.450]},
                {
                    "call_ok": True,
                    "state": {
                        "arms": {
                            "arm": {
                                "control_pose": {"position": [0.220, -0.300, 0.450]},
                                "gripper": 1.0,
                            }
                        }
                    },
                    "feedback": {"steps_executed": 5, "stop_reason": "reached"},
                },
                note="Arm currently at [0.210, -0.300, 0.450], retrying approach.",
            ),
            _mk_round(
                4,
                "crop_zoom",
                {"view": "head"},
                {"call_ok": True, "ok": True},
                note="Butter box at [0.100, 0.200, 0.800].",
            ),
            _mk_round(
                5,
                "crop_zoom",
                {"view": "head"},
                {"call_ok": True, "ok": True},
                note="Refined butter box at [0.120, 0.210, 0.800].",
            ),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec5 = _section(rendered, "[5. Recent Archived Agent Notes")
        self.assertNotIn("r3", sec5)
        self.assertNotIn("r4", sec5)
        self.assertIn("r5", sec5)
        self.assertIn("Refined butter box", sec5)

    def test_p1_2_bimanual_acted_arm_parity_in_evidence_and_long_call_error_dedup(self) -> None:
        # evidence._acted_arms_for_record must match structured_facts on opening_status fallback
        rec_fb_only = {
            "tool": "release",
            "args": {},
            "arms": {
                "left": {"pos": [0.1, 0.2, 0.3], "gripper": 0.5},
                "right": {"pos": [0.4, 0.5, 0.6], "gripper": 1.0, "opening_status": "reached"},
            },
        }
        self.assertEqual(acted_arms_for_record(rec_fb_only), ["right"])
        # And preserve explicit args even when state.arms only reports one arm
        rec_partial = {
            "tool": "release",
            "args": {"arms": ["left", "right"]},
            "arms": {"left": {"pos": [0.1, 0.2, 0.3], "gripper": 1.0}},
        }
        self.assertEqual(acted_arms_for_record(rec_partial), ["left", "right"])

        # Long >80-char CALL_ERROR with varying float sign/length must still collapse via pre-truncation norm
        err_a = "RequestRejected: target pose [0.912, 0.103, 0.501] violates workspace safety envelope margin check"
        err_b = "RequestRejected: target pose [-0.9125, -0.1034, 0.5019] violates workspace safety envelope margin check"
        blocks = [
            _mk_round(1, "move", {"arm": "arm", "position": [0.91, 0.10, 0.50]}, {"call_ok": False, "error": err_a}),
            _mk_round(2, "move", {"arm": "arm", "position": [0.91, 0.10, 0.50]}, {"call_ok": False, "error": err_b}),
        ]
        rendered, _ = render_structured_facts(blocks)
        sec4 = _section(rendered, "[4. Failure / Taboo Ledger")
        self.assertIn("CALL_ERROR x2 on arm", sec4)


if __name__ == "__main__":
    unittest.main()
