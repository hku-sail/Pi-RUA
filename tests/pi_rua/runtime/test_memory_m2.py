"""Comprehensive unit tests for Tier-2 Semantic-Boundary Epoch Handoff (M2)."""
from __future__ import annotations

import base64
import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pi_rua.core.spec import ExecutionPolicy, HarnessSpec, MemoryOptions
from pi_rua.embodied.manipulation.memory import (
    ManipulationMemoryAdapter,
    extract_round,
    is_wrist_camera,
    keyframes_legacy,
    keyframes_v2,
    render_structured_facts,
)
from pi_rua.embodied.manipulation.memory import anchors as anchors_mod
from pi_rua.embodied.manipulation.memory import note_filter as note_filter_mod
from pi_rua.runtime.context.history import (
    DEFAULT_IMAGE_TOKENS,
    ContextPolicyRuntime,
    ContextRequest,
    count_images,
    create_context_policy,
    estimate_tokens,
)
from pi_rua.runtime.context.memory.rounds import CALLS, OUTPUTS


def _img_part(tag: str, *, archived_key: str | None = None) -> dict:
    if archived_key == "$pi_rua_image":
        return {
            "type": "input_image",
            "image_url": {"$pi_rua_image": f"images/{tag}.png", "media_type": "image/png", "size": 1234},
        }
    if archived_key == "image_ref":
        return {"type": "input_image", "image_url": {"image_ref": f"images/{tag}.png"}}
    b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
    return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}


def _make_round(
    round_idx: int,
    tool: str,
    args: dict,
    payload: dict,
    *,
    images: list[dict] | None = None,
    reasoning_text: str = "step reasoning",
) -> list[dict]:
    cid = f"call_{round_idx}_1"
    out_parts: list[dict] = list(images or [])
    out_parts.append({"type": "input_text", "text": json.dumps(payload)})
    return [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": reasoning_text}]},
        {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
        {"type": "function_call_output", "call_id": cid, "output": out_parts},
    ]


def _assert_no_orphans(testcase: unittest.TestCase, items: tuple[dict, ...] | list[dict]) -> None:
    """Assert every function_call has a matching function_call_output and no dangling reasoning."""
    pending: set[str] = set()
    seen: set[str] = set()
    for idx, item in enumerate(items):
        kind = item.get("type")
        if kind in CALLS:
            cid = item["call_id"]
            testcase.assertNotIn(cid, seen)
            seen.add(cid)
            pending.add(cid)
        elif kind in OUTPUTS:
            cid = item["call_id"]
            testcase.assertIn(cid, pending, f"Orphaned tool output {cid} at index {idx}")
            pending.remove(cid)
        elif kind == "reasoning":
            # Reasoning should not be orphaned without following assistant/tool activity in our synthetic history
            testcase.assertLess(idx + 1, len(items))
    testcase.assertEqual(pending, set(), f"Unpaired tool calls remaining: {pending}")


class TestMemoryM2Schema(unittest.TestCase):
    def test_memory_options_validation_and_hash_invariance(self) -> None:
        # Legacy default dump must omit all new M2 fields bit-for-bit.
        legacy = MemoryOptions(mode="facts").model_dump()
        self.assertEqual(
            set(legacy.keys()),
            {
                "mode",
                "first_round",
                "interval",
                "keep_recent",
                "note_interval",
                "aux_model",
                "aux_effort",
                "aux_max_output_tokens",
            },
        )
        # Explicitly passing default M2 values serializes identically to omitting them.
        explicit_defaults = MemoryOptions(
            mode="facts",
            trigger_policy="fixed_round",
            soft_input_tokens=140_000,
            hard_input_tokens=180_000,
            soft_images=48,
            hard_images=64,
            min_rounds_between_handoffs=12,
            preserve_initial_frame=False,
            max_keyframes=None,
        ).model_dump()
        self.assertEqual(legacy, explicit_defaults)

        # Non-default M2 options serialize cleanly.
        m2 = MemoryOptions(
            mode="structured_facts",
            trigger_policy="high_water_mark",
            preserve_initial_frame=True,
            max_keyframes=6,
        ).model_dump()
        self.assertEqual(m2["mode"], "structured_facts")
        self.assertEqual(m2["trigger_policy"], "high_water_mark")
        self.assertTrue(m2["preserve_initial_frame"])
        self.assertEqual(m2["max_keyframes"], 6)
        self.assertNotIn("soft_input_tokens", m2)

        # HarnessSpec / ExecutionPolicy roundtrip invariance with default memory=None.
        spec_a = HarnessSpec(name="base_a")
        spec_b = HarnessSpec(name="base_a", execution=ExecutionPolicy(context_policy="identity"))
        self.assertEqual(spec_a.model_dump(), spec_b.model_dump())

        # Validation constraints
        with self.assertRaises(ValueError):
            MemoryOptions(mode="structured_facts", soft_input_tokens=180_000, hard_input_tokens=180_000)
        with self.assertRaises(ValueError):
            MemoryOptions(mode="structured_facts", soft_input_tokens=200_000, hard_input_tokens=180_000)
        with self.assertRaises(ValueError):
            MemoryOptions(mode="structured_facts", soft_images=64, hard_images=64)
        with self.assertRaises(ValueError):
            MemoryOptions(mode="notes", trigger_policy="high_water_mark")

    def test_freeze_assets_memory_options_hash_invariance(self) -> None:
        from pi_rua.core.resolver import resolve_harness
        from pi_rua.runtime.artifacts.assets import (
            RESOLVED_HARNESS_FILENAME,
            freeze_assets,
            load_and_verify_bundle,
        )

        benchmark = {
            "name": "libero",
            "cameras": ["agentview"],
            "default_image_size": 320,
        }
        model = {"name": "deepseek", "provider_profile": "passthrough.responses"}
        base_spec = HarnessSpec(
            name="mem_freeze_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(context_policy="memory", memory=MemoryOptions(mode="facts")),
        )
        explicit_defaults_spec = HarnessSpec(
            name="mem_freeze_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(
                    mode="facts",
                    trigger_policy="fixed_round",
                    soft_input_tokens=140_000,
                    hard_input_tokens=180_000,
                    soft_images=48,
                    hard_images=64,
                    min_rounds_between_handoffs=12,
                    preserve_initial_frame=False,
                    max_keyframes=None,
                ),
            ),
        )
        m2_spec = HarnessSpec(
            name="mem_freeze_test",
            skills={"enabled": False},
            mcp_tools={"locate": {"enabled": False}},
            execution=ExecutionPolicy(
                context_policy="memory",
                memory=MemoryOptions(
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                    preserve_initial_frame=True,
                    max_keyframes=6,
                ),
            ),
        )

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            ws.mkdir()
            b_base = freeze_assets(
                resolve_harness(base_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "base",
            )
            b_exp = freeze_assets(
                resolve_harness(explicit_defaults_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "exp",
            )
            b_m2 = freeze_assets(
                resolve_harness(m2_spec, benchmark=benchmark, model=model),
                workspace_root=ws,
                run_dir=root / "m2",
            )
            self.assertEqual(b_base.harness_sha256, b_exp.harness_sha256)
            self.assertNotEqual(b_m2.harness_sha256, b_base.harness_sha256)
            reloaded = load_and_verify_bundle(root / "m2" / RESOLVED_HARNESS_FILENAME)
            self.assertEqual(reloaded.harness_sha256, b_m2.harness_sha256)
            self.assertEqual(reloaded.resolved.execution.memory.trigger_policy, "high_water_mark")

    def test_code_router_and_sglang_allowed_for_deterministic_modes(self) -> None:
        from pi_rua.runtime.artifacts.store import ArtifactStore
        from pi_rua.runtime.provider.gateway import ProviderGateway
        from pi_rua.runtime.provider.registry import build_provider_adapter

        with TemporaryDirectory() as directory:
            artifacts = ArtifactStore(directory)
            try:
                for profile in ("code_router.responses", "sglang.responses"):
                    for mode in ("facts", "structured_facts"):
                        gw = ProviderGateway(
                            "http://127.0.0.1:9",
                            artifacts=artifacts,
                            trace_dir=Path(directory) / f"trace_{profile}_{mode}",
                            adapter=build_provider_adapter(profile, client_protocol="responses"),
                            context_policy="memory",
                            context_options={"mode": mode, "trigger_policy": "high_water_mark"},
                        )
                        self.assertIsNone(gw._context_manager._policy._owned_aux_client)
                        self.assertIsNone(gw._context_manager._policy.auxiliary)
                        gw.close()

                # Direct ContextPolicyRuntime check for code_router.responses
                rt = ContextPolicyRuntime(
                    trace_dir=Path(directory) / "direct_trace",
                    adapter_profile="code_router.responses",
                )
                policy = create_context_policy(
                    "memory",
                    runtime=rt,
                    mode="structured_facts",
                    trigger_policy="high_water_mark",
                )
                self.assertIsNone(policy.auxiliary)
            finally:
                artifacts.close()

    def test_image_ref_estimation_and_counting(self) -> None:
        items = [
            _img_part("a", archived_key="$pi_rua_image"),
            _img_part("b", archived_key="image_ref"),
            _img_part("c"),
        ]
        self.assertEqual(count_images(items), 3)
        self.assertEqual(estimate_tokens(items), 3 * DEFAULT_IMAGE_TOKENS + 1)


class TestMemoryM2EvidenceAndStructuredFacts(unittest.TestCase):
    def test_dual_arm_robotwin_and_single_arm_extraction_and_rendering(self) -> None:
        blocks = []
        # Round 1: initial capture_scene (dual-arm RoboTwin step=0, sv=0)
        blocks.append(extract_round(_make_round(
            1,
            "capture_scene",
            {},
            {
                "call_ok": True,
                "snapshot_id": "s1",
                "state_version": 0,
                "image_cameras": ["head_camera", "left_camera", "right_camera"],
                "state": {
                    "native_steps": 0,
                    "arms": {
                        "left": {
                            "control_pose": {"position": [-0.3001, -0.1938, 0.9420], "quaternion": [0.7, 0.0, 0.0, 0.71]},
                            "gripper": 0.99,
                            "gripper_command": 1.0,
                            "metadata": {"gripper_opening_m": 0.08},
                        },
                        "right": {
                            "pose": [0.3002, -0.1941, 0.9415, 0.0, 1.57, 0.0],
                            "gripper": 0.98,
                            "gripper_command": 1.0,
                        },
                    },
                },
            },
            images=[_img_part("s1_head"), _img_part("s1_left"), _img_part("s1_right")],
        ), 1))
        self.assertEqual(blocks[-1].boundary_kind, "capture_scene")

        # Round 2: exploratory crop_zoom + failed triangulate with huge epipolar_guide
        giant_guide = {"polyline": [[i, i * 2] for i in range(400)], "huge_marker": "SHOULD_NOT_LEAK"}
        blocks.append(extract_round([
            *_make_round(
                2,
                "crop_zoom",
                {"camera": "head_camera", "snapshot_id": "s1"},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["head_camera"]},
                images=[_img_part("crop_2")],
            ),
            {
                "type": "function_call",
                "name": "mcp__pi_rua__locate",
                "arguments": json.dumps({"method": "triangulate", "snapshot_id": "s1"}),
                "call_id": "call_2_2",
            },
            {
                "type": "function_call_output",
                "call_id": "call_2_2",
                "output": [
                    _img_part("bad_tri_1"),
                    {"type": "input_text", "text": json.dumps({
                        "call_ok": True,
                        "method": "triangulate",
                        "snapshot_id": "s1",
                        "state_version": 0,
                        "geometry": {
                            "valid": False,
                            "reprojection_errors_px": [12.4, 15.8],
                            "epipolar_guide": giant_guide,
                        },
                        "image_cameras": ["triangulate_head"],
                    })},
                ],
            },
        ], 2))
        self.assertIsNone(blocks[-1].boundary_kind)

        # Round 3: valid triangulate + project verify + read_skill
        blocks.append(extract_round([
            *_make_round(
                3,
                "locate",
                {"method": "triangulate", "snapshot_id": "s1"},
                {
                    "call_ok": True,
                    "method": "triangulate",
                    "snapshot_id": "s1",
                    "state_version": 0,
                    "geometry": {
                        "valid": True,
                        "point_xyz": [0.1421, -0.0882, 0.8154],
                        "reprojection_errors_px": [0.5, 0.9],
                        "ray_angle_deg": 70.4,
                    },
                    "image_cameras": ["triangulate_head", "triangulate_left"],
                },
                images=[_img_part("tri_ok_1"), _img_part("tri_ok_2")],
            ),
            {
                "type": "function_call",
                "name": "mcp__pi_rua__locate",
                "arguments": json.dumps({"method": "project", "snapshot_id": "s1", "points_xyz": [[0.142, -0.088, 0.815]]}),
                "call_id": "call_3_2",
            },
            {
                "type": "function_call_output",
                "call_id": "call_3_2",
                "output": [
                    _img_part("proj_head"),
                    {"type": "input_text", "text": json.dumps({
                        "call_ok": True,
                        "method": "project",
                        "snapshot_id": "s1",
                        "state_version": 0,
                        "points_xyz": [[0.142, -0.088, 0.815]],
                        "projections": {"head_camera": [{"id": 1, "in_front": True, "in_bounds": True}]},
                        "image_cameras": ["project_head_camera"],
                    })},
                ],
            },
            {
                "type": "function_call",
                "name": "mcp__pi_rua__read_skill",
                "arguments": json.dumps({"path": "grasp-geometry.md"}),
                "call_id": "call_3_3",
            },
            {
                "type": "function_call_output",
                "call_id": "call_3_3",
                "output": [{"type": "input_text", "text": json.dumps({"call_ok": True, "content": "..."})}],
            },
        ], 3))

        # Round 4: move stalled with state_version inside state, stop_evidence.failures, working_state_alert
        blocks.append(extract_round(_make_round(
            4,
            "move",
            {"targets": [{"arm": "right", "position": [0.21, 0.34, 0.91]}]},
            {
                "call_ok": True,
                "snapshot_id": "s2",
                "remaining_steps": 650,
                "state": {
                    "native_steps": 24,
                    "state_version": 1,
                    "arms": {
                        "left": {"control_pose": {"position": [-0.30, -0.19, 0.94]}, "gripper": 0.99, "gripper_command": 1.0},
                        "right": {"control_pose": {"position": [0.20, 0.30, 0.90]}, "gripper": 0.98, "gripper_command": 1.0},
                    },
                },
                "feedback": {
                    "stop_reason": "stalled",
                    "pose_reached": False,
                    "arms": {
                        "right": {"pose_reached": False, "position_error_m": 0.042},
                    },
                    "stop_evidence": {
                        "failures": [{"arm": "right", "cause_hint": "joint_limit_pinned", "joint_limit_margin_rad": 0.02}],
                    },
                    "working_state_alert": {
                        "kind": "repeated_motion_failure",
                        "arm": "right",
                        "guidance": "Retract toward mid-workspace.",
                        "stale_anchor_warning": "Target is within 6cm of stale anchor from sv=0.",
                    },
                },
                "image_cameras": ["head_camera"],
            },
            images=[_img_part("s2_head")],
        ), 4))
        self.assertEqual(blocks[-1].facts["r4.1"]["state_version"], 1)

        # Round 5: empty grasp (opening_status == "reached") mutating sv to 2
        blocks.append(extract_round(_make_round(
            5,
            "grasp",
            {"arm": "left"},
            {
                "call_ok": True,
                "snapshot_id": "s3",
                "remaining_steps": 635,
                "state": {
                    "native_steps": 39,
                    "state_version": 2,
                    "arms": {
                        "left": {"control_pose": {"position": [0.142, -0.088, 0.815]}, "gripper": 0.02, "gripper_command": 0.0},
                        "right": {"control_pose": {"position": [0.20, 0.30, 0.90]}, "gripper": 0.98, "gripper_command": 1.0},
                    },
                },
                "feedback": {
                    "action": "grasp",
                    "stop_reason": "gripper_settled",
                    "arms": {"left": {"opening_status": "reached"}},
                },
                "image_cameras": ["head_camera"],
            },
            images=[_img_part("s3_head")],
        ), 5))

        # Round 6: fresh ground_target at sv=2
        blocks.append(extract_round(_make_round(
            6,
            "ground_target",
            {"target_description": "red bowl"},
            {
                "status": "ok",
                "snapshot_id": "s3",
                "image_state_version": 2,
                "target_description": "red bowl",
                "point_3d": [-0.055, 0.120, 0.822],
                "verified_by_project": True,
                "reprojection_error_px": 0.7,
                "image_cameras": ["project_head_camera"],
            },
            images=[_img_part("gt_head")],
        ), 6))

        # Round 7..11: 5 later multi-view capture_scene calls (must NOT evict s1 from keyframes_v2!)
        for idx in range(7, 12):
            blocks.append(extract_round(_make_round(
                idx,
                "capture_scene",
                {},
                {
                    "call_ok": True,
                    "snapshot_id": f"s{idx}",
                    "state_version": 2,
                    "image_cameras": ["head_camera", "left_camera", "right_camera"],
                    "state": {
                        "native_steps": 40 + idx,
                        "arms": {
                            "left": {"control_pose": {"position": [0.14, -0.09, 0.85]}, "gripper": 0.99, "gripper_command": 1.0},
                            "right": {"control_pose": {"position": [0.20, 0.30, 0.90]}, "gripper": 0.98, "gripper_command": 1.0},
                        },
                    },
                },
                images=[_img_part(f"s{idx}_head"), _img_part(f"s{idx}_left"), _img_part(f"s{idx}_right")],
            ), idx))

        text, cited = render_structured_facts(blocks)
        self.assertGreater(len(cited), 0)
        # All 4 sections present
        self.assertIn("[1. Robot State Snapshot]", text)
        self.assertIn("[2. Spatial Anchors (3D, latest per target/method)]", text)
        self.assertIn("[3. Physical Action Milestones", text)
        self.assertIn("[4. Failure / Taboo Ledger & Consulted Skills]", text)
        # Dual-arm initial step=0 + cutoff poses preserved
        self.assertIn("Initial (step=0, sv=0):", text)
        self.assertIn("left pos=[-0.300,-0.194,0.942]", text)
        self.assertIn("right pos=[0.300,-0.194,0.942]", text)
        # Anchor freshness (empty grasp does NOT invalidate) + project verification + no epipolar_guide leak
        self.assertIn("locate:triangulate (sv=0, FRESH)", text)
        self.assertNotIn("STALE<grasp@sv2>", text)
        self.assertIn("verified by r3.2 project", text)
        self.assertIn("ground_target (sv=2, FRESH)", text)
        self.assertNotIn("SHOULD_NOT_LEAK", text)
        # No public assistant messages in synthetic rounds -> Section 5 omitted cleanly
        self.assertNotIn("[5. Recent Archived Agent Notes", text)
        # Failure ledger + EMPTY_GRASP + cause_hint + working_state_alert + skills
        self.assertIn("STALLED x1 on right", text)
        self.assertIn("cause_hint=joint_limit_pinned", text)
        self.assertIn("EMPTY_GRASP x1 on left", text)
        self.assertIn("repeated_motion_failure(right)", text)
        self.assertIn("Skills already read: grasp-geometry", text)

        # keyframes_v2 pins s1 even after 5 later capture_scene calls, respects max_keyframes=6,
        # and keeps all 3 RoboTwin cutoff cameras (head + left_camera + right_camera).
        labels_v2, parts_v2 = keyframes_v2(blocks, preserve_initial_frame=True, max_keyframes=6)
        self.assertLessEqual(len(labels_v2), 6)
        self.assertEqual(len(parts_v2), 2 * len(labels_v2))
        self.assertEqual(labels_v2[0]["snapshot"], "s1")
        self.assertEqual(labels_v2[0]["camera"], "head_camera")
        cutoff_cams = {lbl["camera"] for lbl in labels_v2 if lbl["snapshot"] == "s11"}
        self.assertEqual(cutoff_cams, {"head_camera", "left_camera", "right_camera"})
        # Legacy keyframes() loses the initial capture_scene (r1.1) once overwritten by later capture_scene
        labels_legacy, _ = keyframes_legacy(blocks)
        self.assertNotIn("r1.1", [lbl["id"] for lbl in labels_legacy])
        self.assertEqual(labels_v2[0]["id"], "r1.1")

    def test_real_trace_edge_cases_failed_project_unsafe_arms_and_targets_args(self) -> None:
        blocks = []
        # 1. Failed locate(method="project") returning plain Error text must NOT emit verified anchors.
        blocks.append(extract_round([
            {
                "type": "function_call",
                "name": "mcp__pi_rua__locate",
                "arguments": json.dumps({"method": "project", "points_xyz": [[0.04, -0.15, 1.0]]}),
                "call_id": "err_proj_1",
            },
            {
                "type": "function_call_output",
                "call_id": "err_proj_1",
                "output": [{"type": "input_text", "text": "Error: invalid snapshot_id"}],
            },
        ], 1))
        self.assertEqual(blocks[-1].records[0].domain_payload["anchors"], [])
        self.assertFalse(blocks[-1].records[0].domain_payload["locate_valid"])

        # 2. Dual-arm move(targets=[{arm: right, pose: [...]}]) with unsafe_motion stop_evidence.unsafe_arms
        blocks.append(extract_round(_make_round(
            2,
            "move",
            {"profile": "standard", "targets": [{"arm": "right", "gripper": 0.05, "pose": [0.33, -0.1, 0.83, 0, 0, 2.19]}]},
            {
                "call_ok": True,
                "snapshot_id": "s2",
                "remaining_steps": 600,
                "state": {
                    "native_steps": 12,
                    "state_version": 12,
                    "arms": {
                        "left": {"control_pose": {"position": [-0.30, -0.19, 0.94]}, "gripper": 0.99},
                        "right": {"control_pose": {"position": [0.44, 0.09, 0.83]}, "gripper": 0.05},
                    },
                },
                "feedback": {
                    "stop_reason": "unsafe_motion",
                    "pose_reached": False,
                    "arms": {"right": {"pose_reached": False, "position_error_m": 0.224}},
                    "stop_evidence": {
                        "arms": {"left": {"translation_m": 2e-5}, "right": {"translation_m": 0.15}},
                        "unsafe_arms": ["right"],
                    },
                },
            },
        ), 2))

        # 3. Dual-arm grasp with targets=[{"arm": "left"}] must only report left in milestone
        blocks.append(extract_round(_make_round(
            3,
            "grasp",
            {"targets": [{"arm": "left"}]},
            {
                "call_ok": True,
                "snapshot_id": "s3",
                "remaining_steps": 584,
                "state": {
                    "native_steps": 28,
                    "state_version": 28,
                    "arms": {
                        "left": {"control_pose": {"position": [-0.10, 0.05, 0.80]}, "gripper": 0.45},
                        "right": {"control_pose": {"position": [0.44, 0.09, 0.83]}, "gripper": 0.98},
                    },
                },
                "feedback": {
                    "action": "grasp",
                    "stop_reason": "gripper_settled",
                    "arms": {"left": {"opening_status": "stalled"}},
                },
            },
        ), 3))

        text, _ = render_structured_facts(blocks)
        self.assertNotIn("[0.040,-0.150,1.000]", text)
        self.assertIn("UNSAFE_MOTION x1 on right toward [0.330,-0.100,0.830]", text)
        self.assertNotIn("UNSAFE_MOTION x1 on left", text)
        self.assertIn("r3.1 grasp(left=stalled@[-0.100,0.050,0.800])", text)
        self.assertNotIn("grasp(left=stalled@[-0.100,0.050,0.800], right", text)

    def test_keyframes_v2_retains_cutoff_capture_scene_and_nested_skill_path(self) -> None:
        blocks = [
            extract_round(_make_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["robot0_agentview_left", "robot0_agentview_right"]},
                images=[_img_part("s1_l"), _img_part("s1_r")],
            ), 1),
            extract_round(_make_round(
                2,
                "locate",
                {"method": "triangulate"},
                {"call_ok": True, "method": "triangulate", "snapshot_id": "s1", "state_version": 0, "geometry": {"valid": True, "point_xyz": [1.0, 2.0, 0.8]}, "image_cameras": ["tri_l", "tri_r"]},
                images=[_img_part("tri_l"), _img_part("tri_r")],
            ), 2),
            extract_round(_make_round(
                3,
                "move",
                {"position": [1.0, 2.0, 0.9]},
                {"call_ok": True, "snapshot_id": "s2", "state_version": 10, "image_cameras": ["robot0_agentview_left", "robot0_eye_in_hand"]},
                images=[_img_part("s2_l"), _img_part("s2_w")],
            ), 3),
            extract_round(_make_round(
                4,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s3", "state_version": 10, "image_cameras": ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]},
                images=[_img_part("s3_l"), _img_part("s3_r"), _img_part("s3_w")],
            ), 4),
            extract_round([
                {"type": "function_call", "name": "mcp__pi_rua__read_skill", "arguments": json.dumps({"path": "grasp-geometry/references/contact-calculation.md"}), "call_id": "sk1"},
                {"type": "function_call_output", "call_id": "sk1", "output": [{"type": "input_text", "text": "skill text"}]},
            ], 5),
        ]
        labels, _ = keyframes_v2(blocks[:4], preserve_initial_frame=True, max_keyframes=6)
        snaps = [lbl["snapshot"] for lbl in labels]
        self.assertEqual(len(labels), 6)
        self.assertIn("s1", snaps)
        self.assertIn("s3", snaps)
        self.assertNotIn("s2", snaps)
        # All 3 RoboCasa cutoff cameras (agentview_left, agentview_right, eye_in_hand) preserved!
        s3_cams = {lbl["camera"] for lbl in labels if lbl["snapshot"] == "s3"}
        self.assertEqual(s3_cams, {"robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"})
        text, _ = render_structured_facts(blocks)
        self.assertIn("Skills already read: grasp-geometry/references/contact-calculation", text)

    def test_keyframes_v2_dynamic_slot4_limit_across_2_3_4_cameras(self) -> None:
        # Camera classification: external views never misclassified as wrist.
        for ext_cam in (
            "agentview",
            "robot0_agentview_left",
            "robot0_agentview_right",
            "head_camera",
            "front_camera",
            "top_left_camera",
            "overview_cam",
        ):
            self.assertFalse(is_wrist_camera(ext_cam), f"{ext_cam} must NOT be wrist")
        for wrist_cam in (
            "robot0_eye_in_hand",
            "left_wrist",
            "right_wrist",
            "left_camera",
            "right_camera",
            "left_cam",
            "right_cam",
        ):
            self.assertTrue(is_wrist_camera(wrist_cam), f"{wrist_cam} must be wrist")

        def _build_camera_episode(cams: list[str], *, with_locate: bool = True) -> list:
            out = [
                extract_round(_make_round(
                    1,
                    "capture_scene",
                    {},
                    {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": cams},
                    images=[_img_part(f"s1_{c}") for c in cams],
                ), 1),
            ]
            if with_locate:
                out.append(extract_round(_make_round(
                    2,
                    "locate",
                    {"method": "triangulate"},
                    {
                        "call_ok": True,
                        "method": "triangulate",
                        "snapshot_id": "s1",
                        "state_version": 0,
                        "geometry": {"valid": True, "point_xyz": [0.1, 0.2, 0.8]},
                        "image_cameras": ["tri_0", "tri_1"],
                    },
                    images=[_img_part("tri_0"), _img_part("tri_1")],
                ), 2))
            out.append(extract_round(_make_round(
                3,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s_cut", "state_version": 2, "image_cameras": cams},
                images=[_img_part(f"scut_{c}") for c in cams],
            ), 3))
            return out

        # 1. 2-camera LIBERO: preserves both cutoff cameras + s1 + locate
        libero_blocks = _build_camera_episode(["agentview", "robot0_eye_in_hand"])
        lbl_libero, _ = keyframes_v2(libero_blocks, preserve_initial_frame=True, max_keyframes=6)
        self.assertEqual(
            [lbl["camera"] for lbl in lbl_libero if lbl["snapshot"] == "s_cut"],
            ["agentview", "robot0_eye_in_hand"],
        )

        # 2. 3-camera RoboTwin on capture_scene cutoff: all 3 cameras preserved!
        rt_blocks = _build_camera_episode(["head_camera", "left_camera", "right_camera"])
        lbl_rt, _ = keyframes_v2(rt_blocks, preserve_initial_frame=True, max_keyframes=6)
        self.assertEqual(len(lbl_rt), 6)
        self.assertEqual(
            [lbl["camera"] for lbl in lbl_rt if lbl["snapshot"] == "s_cut"],
            ["head_camera", "left_camera", "right_camera"],
        )

        # 3. 3-camera RoboCasa on capture_scene cutoff: all 3 cameras preserved!
        rc_blocks = _build_camera_episode(["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"])
        lbl_rc, _ = keyframes_v2(rc_blocks, preserve_initial_frame=True, max_keyframes=6)
        self.assertEqual(len(lbl_rc), 6)
        self.assertEqual(
            {lbl["camera"] for lbl in lbl_rc if lbl["snapshot"] == "s_cut"},
            {"robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"},
        )

        # 4. 4-camera robot:
        #    - Tight cap=6 with 2-frame s1 + locate -> degrades gracefully to [head, left_camera, right_camera] + 1 locate
        #    - cap=6 without locate OR cap=10 with locate OR cap=None -> keeps all 4 cutoff cameras!
        four_cams = ["head", "front", "left_camera", "right_camera"]
        four_blocks = _build_camera_episode(four_cams, with_locate=True)
        lbl_4_tight, _ = keyframes_v2(four_blocks, preserve_initial_frame=True, max_keyframes=6)
        self.assertEqual(len(lbl_4_tight), 6)
        self.assertEqual(
            [lbl["camera"] for lbl in lbl_4_tight if lbl["snapshot"] == "s_cut"],
            ["head", "left_camera", "right_camera"],
        )

        lbl_4_wide, _ = keyframes_v2(four_blocks, preserve_initial_frame=True, max_keyframes=10)
        self.assertEqual(
            {lbl["camera"] for lbl in lbl_4_wide if lbl["snapshot"] == "s_cut"},
            set(four_cams),
        )

        four_no_loc = _build_camera_episode(four_cams, with_locate=False)
        lbl_4_noloc, _ = keyframes_v2(four_no_loc, preserve_initial_frame=True, max_keyframes=6)
        self.assertEqual(len(lbl_4_noloc), 6)
        self.assertEqual(
            {lbl["camera"] for lbl in lbl_4_noloc if lbl["snapshot"] == "s_cut"},
            set(four_cams),
        )

        lbl_4_unbounded, _ = keyframes_v2(four_blocks, preserve_initial_frame=True, max_keyframes=None)
        self.assertEqual(
            {lbl["camera"] for lbl in lbl_4_unbounded if lbl["snapshot"] == "s_cut"},
            set(four_cams),
        )

    def test_keyframes_v2_slot_m_milestones_subsampling_and_contact_fallback(self) -> None:
        # Scenario A: non-empty grasp & release kept, empty grasp skipped, subsampling retains latest milestone.
        blocks = [
            extract_round(_make_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["agentview", "robot0_eye_in_hand"]},
                images=[_img_part("s1_a"), _img_part("s1_w")],
            ), 1),
            # Empty grasp at round 2 -> MUST be skipped by Slot M
            extract_round(_make_round(
                2,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s_empty",
                    "state_version": 1,
                    "state": {"arms": {"arm": {"control_pose": {"position": [0.1, 0.0, 0.8]}}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
                    "image_cameras": ["agentview"],
                },
                images=[_img_part("empty_a")],
            ), 2),
        ]
        # 5 distinct milestones (rounds 3..7): grasp, release, grasp, release, subtask_advanced
        milestone_specs = [
            (3, "grasp", "s_m1", {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}}),
            (4, "release", "s_m2", {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}}),
            (5, "grasp", "s_m3", {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}}),
            (6, "release", "s_m4", {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}}),
            (7, "move", "s_m5", {"stop_reason": "subtask_advanced", "pose_reached": True}),
        ]
        for rnum, tool, snap, fb in milestone_specs:
            blocks.append(extract_round(_make_round(
                rnum,
                tool,
                {},
                {
                    "call_ok": True,
                    "snapshot_id": snap,
                    "state_version": rnum,
                    "state": {"arms": {"arm": {"control_pose": {"position": [0.1 * rnum, 0.0, 0.8]}}}},
                    "feedback": fb,
                    "image_cameras": ["agentview", "robot0_eye_in_hand"],
                },
                images=[_img_part(f"{snap}_a"), _img_part(f"{snap}_w")],
            ), rnum))
        # Cutoff move at round 8
        blocks.append(extract_round(_make_round(
            8,
            "move",
            {"position": [0.3, 0.2, 0.9]},
            {
                "call_ok": True,
                "snapshot_id": "s_cut",
                "state_version": 8,
                "image_cameras": ["agentview", "robot0_eye_in_hand"],
            },
            images=[_img_part("cut_a"), _img_part("cut_w")],
        ), 8))

        # Default max_milestone_keyframes=0 -> 0 milestones (backward compatible)
        lbl_default, _ = keyframes_v2(blocks, preserve_initial_frame=True, max_keyframes=10)
        snaps_default = [lbl["snapshot"] for lbl in lbl_default]
        self.assertEqual(snaps_default, ["s1", "s_cut", "s_cut"])

        # max_milestone_keyframes=3 -> 3 evenly subsampled milestones, ALWAYS keeps latest (s_m5), skips s_empty!
        lbl_m3, _ = keyframes_v2(blocks, preserve_initial_frame=True, max_keyframes=10, max_milestone_keyframes=3)
        snaps_m3 = [lbl["snapshot"] for lbl in lbl_m3]
        self.assertEqual(snaps_m3[0], "s1")
        self.assertEqual(snaps_m3[-2:], ["s_cut", "s_cut"])
        m_snaps = snaps_m3[1:-2]
        self.assertEqual(len(m_snaps), 3)
        self.assertNotIn("s_empty", m_snaps)
        self.assertEqual(m_snaps[0], "s_m1")
        self.assertEqual(m_snaps[-1], "s_m5")

        # Milestone without its own frame falls back to next observation frame within 1 round,
        # and deduplicates if milestone IS the cutoff call.
        blocks_nof = [
            extract_round(_make_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["agentview"]},
                images=[_img_part("nf_s1")],
            ), 1),
            extract_round(_make_round(
                2,
                "submit_subtask",
                {},
                {"call_ok": True, "state_version": 1},
                images=[],
            ), 2),
            extract_round(_make_round(
                3,
                "move",
                {"position": [0.1, 0.1, 0.8]},
                {"call_ok": True, "snapshot_id": "s_after_sub", "state_version": 2, "image_cameras": ["agentview"]},
                images=[_img_part("nf_after")],
            ), 3),
            extract_round(_make_round(
                4,
                "release",
                {},
                {"call_ok": True, "snapshot_id": "s_rel_cut", "state_version": 3, "feedback": {"action": "release"}, "image_cameras": ["agentview"]},
                images=[_img_part("nf_cut")],
            ), 4),
        ]
        lbl_nf, _ = keyframes_v2(blocks_nof, preserve_initial_frame=True, max_keyframes=8, max_milestone_keyframes=4)
        snaps_nf = [lbl["snapshot"] for lbl in lbl_nf]
        # s_rel_cut appears only once (deduped against Slot 4); s_after_sub picked for frame-less submit_subtask!
        self.assertEqual(snaps_nf, ["s1", "s_after_sub", "s_rel_cut"])

        # Scenario B: Pure-contact fallback (>= 6 physical calls, 0 grasp/release/subtask milestones)
        contact_blocks = [
            extract_round(_make_round(
                1,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["agentview"]},
                images=[_img_part("c_s1")],
            ), 1),
        ]
        for r in range(2, 9):  # 7 move calls: s2..s8, midpoint index 7//2 = 3 -> s5
            contact_blocks.append(extract_round(_make_round(
                r,
                "move",
                {"position": [0.1, 0.05 * r, 0.8]},
                {"call_ok": True, "snapshot_id": f"s{r}", "state_version": r, "image_cameras": ["agentview"]},
                images=[_img_part(f"c_s{r}")],
            ), r))
        lbl_contact, _ = keyframes_v2(contact_blocks, preserve_initial_frame=True, max_keyframes=8, max_milestone_keyframes=4)
        self.assertEqual([lbl["snapshot"] for lbl in lbl_contact], ["s1", "s5", "s8"])

        # Fewer than 6 physical calls -> no pure-contact fallback
        lbl_short, _ = keyframes_v2(contact_blocks[:6], preserve_initial_frame=True, max_keyframes=8, max_milestone_keyframes=4)
        self.assertEqual([lbl["snapshot"] for lbl in lbl_short], ["s1", "s6"])

    def test_structured_facts_formal_anchor_priority_project_merge_and_project_only_quota(self) -> None:
        # Part A: 0.03m merge (0.025m > old 0.015m) + formal anchor priority over many FRESH project probes
        blocks = []
        # Round 1: triangulate anchor at [0.100, 0.200, 0.800]
        blocks.append(extract_round(_make_round(
            1,
            "locate",
            {"method": "triangulate"},
            {
                "call_ok": True,
                "method": "triangulate",
                "snapshot_id": "s1",
                "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.100, 0.200, 0.800], "reprojection_errors_px": [0.6]},
            },
        ), 1))
        # Round 2: project at [0.125, 0.200, 0.800] (dist = 0.025m <= 0.03m) -> MUST merge as verified_by!
        blocks.append(extract_round(_make_round(
            2,
            "locate",
            {"method": "project", "points_xyz": [[0.125, 0.200, 0.800]]},
            {
                "call_ok": True,
                "method": "project",
                "snapshot_id": "s1",
                "state_version": 0,
                "points_xyz": [[0.125, 0.200, 0.800]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
            },
        ), 2))
        # Rounds 3..13: 11 more formal anchors (ground_target labeled + triangulate unlabeled) -> total 12 formal
        for idx in range(3, 14):
            if idx <= 6:
                blocks.append(extract_round(_make_round(
                    idx,
                    "ground_target",
                    {"target_description": f"obj_{idx}"},
                    {
                        "status": "ok",
                        "snapshot_id": "s1",
                        "image_state_version": 0,
                        "target_description": f"obj_{idx}",
                        "point_3d": [0.1 * idx, -0.2, 0.8],
                    },
                ), idx))
            else:
                blocks.append(extract_round(_make_round(
                    idx,
                    "locate",
                    {"method": "triangulate"},
                    {
                        "call_ok": True,
                        "method": "triangulate",
                        "snapshot_id": "s1",
                        "state_version": 0,
                        "geometry": {"valid": True, "point_xyz": [0.1 * idx, 0.4, 0.8]},
                    },
                ), idx))
        # Round 14: 6 standalone project probes (far from formal anchors) at newer sv=2
        proj_pts = [[-0.5 + 0.1 * i, -0.5, 0.7] for i in range(6)]
        blocks.append(extract_round(_make_round(
            14,
            "locate",
            {"method": "project", "points_xyz": proj_pts},
            {
                "call_ok": True,
                "method": "project",
                "snapshot_id": "s2",
                "state_version": 2,
                "points_xyz": proj_pts,
                "projections": {"agentview": [{"id": i + 1, "in_front": True, "in_bounds": True} for i in range(6)]},
            },
        ), 14))

        text, _ = render_structured_facts(blocks)
        anchor_sec = text.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        anchor_lines = [ln for ln in anchor_sec.splitlines() if ln.startswith("- ")]
        formal_lines = [ln for ln in anchor_lines if "locate:project" not in ln]
        project_lines = [ln for ln in anchor_lines if "locate:project" in ln]
        # 10 formal anchors + 2 standalone project anchors = 12 total; project probes NEVER evict formal!
        self.assertEqual(len(formal_lines), 10)
        self.assertEqual(len(project_lines), 2)
        # All 4 labeled ground_target anchors survived ranking
        for idx in range(3, 7):
            self.assertIn(f'"obj_{idx}"', anchor_sec)
        # Verify 0.025m project probe merged onto r1.1 rather than creating a standalone project line
        self.assertNotIn("[0.125,0.200,0.800]", anchor_sec)

        # Also check directly when < 10 formal anchors so r1.1 is guaranteed visible
        short_text, _ = render_structured_facts(blocks[:2])
        self.assertIn("verified by r2.1 project", short_text)
        self.assertNotIn("locate:project", short_text)

        # Part B: Project-only task (zero formal anchors, e.g. libero-goal-0) keeps up to 4 deduplicated points
        proj_only_blocks = []
        for r in range(1, 7):
            pt = [0.1 * r, 0.0, 0.8]
            proj_only_blocks.append(extract_round(_make_round(
                r,
                "locate",
                {"method": "project", "points_xyz": [pt]},
                {
                    "call_ok": True,
                    "method": "project",
                    "snapshot_id": f"s{r}",
                    "state_version": r,
                    "points_xyz": [pt],
                    "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
                },
            ), r))
        po_text, _ = render_structured_facts(proj_only_blocks)
        po_sec = po_text.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        po_lines = [ln for ln in po_sec.splitlines() if ln.startswith("- ")]
        self.assertEqual(len(po_lines), 4)
        # Retains the 4 most recent distinct project points (rounds 3..6), not just round 6
        for r in range(3, 7):
            self.assertIn(f"r{r}.1 locate:project", po_sec)

    def test_structured_facts_public_assistant_notes_and_no_private_reasoning_leak(self) -> None:
        def _round_with_assistant(
            rnum: int,
            tool: str,
            args: dict,
            payload: dict,
            *,
            assistant_text: str | None = None,
            reasoning_text: str = "PRIVATE_REASONING_DO_NOT_LEAK",
        ) -> list[dict]:
            cid = f"call_{rnum}_1"
            items: list[dict] = [
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": reasoning_text}]},
            ]
            if assistant_text is not None:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning_text", "text": "INNER_REASONING_SECRET"},
                        {"type": "output_text", "text": assistant_text},
                    ],
                })
            items.extend([
                {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
            ])
            return items

        long_note = (
            '- Target is the "alphabet soup" can near the left edge of the table; '
            "we will approach from above with vertical wrist orientation and close gently "
            + ("extra context detail " * 15)
        )
        blocks = [
            extract_round(_round_with_assistant(
                1,
                "locate",
                {"method": "triangulate"},
                {
                    "call_ok": True,
                    "method": "triangulate",
                    "snapshot_id": "s1",
                    "state_version": 0,
                    "geometry": {"valid": True, "point_xyz": [0.10, -0.10, 0.82]},
                },
                assistant_text=long_note,
            ), 1),
            # Round 2: anchor with post-result confirmation note on round 3 (r + 1)
            extract_round(_round_with_assistant(
                2,
                "locate",
                {"method": "triangulate"},
                {
                    "call_ok": True,
                    "method": "triangulate",
                    "snapshot_id": "s1",
                    "state_version": 0,
                    "geometry": {"valid": True, "point_xyz": [0.40, 0.20, 0.82]},
                },
                assistant_text=None,
            ), 2),
            extract_round(_round_with_assistant(
                3,
                "move",
                {"arm": "arm", "position": [0.10, -0.10, 0.88]},
                {
                    "call_ok": True,
                    "snapshot_id": "s2",
                    "state_version": 0,
                    "state": {"arms": {"arm": {"control_pose": {"position": [0.10, -0.10, 0.88]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                assistant_text="## Step 3\n- Basket confirmed at round 2 anchor; moving above soup can.",
            ), 3),
            extract_round(_round_with_assistant(
                4,
                "grasp",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s3",
                    "state_version": 1,
                    "state": {"arms": {"arm": {"control_pose": {"position": [0.10, -0.10, 0.82]}}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
                },
                assistant_text=None,
            ), 4),
            extract_round(_round_with_assistant(
                5,
                "move",
                {"arm": "arm", "position": [0.40, 0.20, 0.90]},
                {
                    "call_ok": True,
                    "snapshot_id": "s3b",
                    "state_version": 1,
                    "state": {"arms": {"arm": {"control_pose": {"position": [0.40, 0.20, 0.90]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                },
                assistant_text="Grasped the soup can cleanly; moving above wooden basket.",
            ), 5),
            extract_round(_round_with_assistant(
                6,
                "release",
                {"arm": "arm"},
                {
                    "call_ok": True,
                    "snapshot_id": "s4",
                    "state_version": 2,
                    "state": {"arms": {"arm": {"control_pose": {"position": [0.40, 0.20, 0.82]}}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
                },
                assistant_text=None,
            ), 6),
            extract_round(_round_with_assistant(
                7,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s4b", "state_version": 2},
                assistant_text="Released soup can into the wooden basket. " + ("verification detail " * 14),
            ), 7),
            extract_round(_round_with_assistant(
                8,
                "submit_subtask",
                {},
                {"call_ok": True, "state_version": 3, "feedback": {"stop_reason": "subtask_advanced"}},
                assistant_text=None,
            ), 8),
            extract_round(_round_with_assistant(
                9,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s5", "state_version": 3},
                assistant_text="Subtask 1 completed; proceeding to tomato sauce can. " + ("next step plan " * 14),
            ), 9),
        ]

        # Private reasoning must NEVER appear in Evidence.assistant_note or rendered card
        for b in blocks:
            if b.assistant_note is not None:
                self.assertNotIn("PRIVATE_REASONING_DO_NOT_LEAK", b.assistant_note)
                self.assertNotIn("INNER_REASONING_SECRET", b.assistant_note)
                self.assertNotIn("\n", b.assistant_note)

        text, _ = render_structured_facts(blocks)
        self.assertNotIn("PRIVATE_REASONING_DO_NOT_LEAK", text)
        self.assertNotIn("INNER_REASONING_SECRET", text)

        # Inline note on anchor lines: present, quotes escaped, inner snippet <= _MAX_INLINE_NOTE_CHARS (180)
        anchor_sec = text.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn("note=\"Target is the 'alphabet soup' can", anchor_sec)
        self.assertIn('note="Step 3 Basket confirmed at round 2 anchor; moving above soup can."', anchor_sec)
        import re
        for m in re.finditer(r'note="([^"]*)"', anchor_sec):
            self.assertLessEqual(len(m.group(1)), anchors_mod._MAX_INLINE_NOTE_CHARS)

        # Section 5 present, contains milestone-associated notes, within safety fuse cap
        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"
        self.assertIn(sec5_header, text)
        sec5 = text[text.index(sec5_header):]
        self.assertLessEqual(len(sec5), note_filter_mod._MAX_NOTES_SECTION_CHARS)
        self.assertIn("r5 (grasp):", sec5)
        self.assertIn("r7 (release):", sec5)
        self.assertIn("r9 (subtask):", sec5)

    def test_structured_facts_post_result_note_alignment_r1_r2_and_epipolar(self) -> None:
        def _mk(rnum: int, tool: str, args: dict, payload: dict, note: str | None) -> Any:
            cid = f"call_{rnum}_1"
            items: list[dict] = []
            if note is not None:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": note}],
                })
            items.extend([
                {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
            ])
            return extract_round(items, rnum)

        blocks = [
            # Round 1: epipolar locate (pre-call intent in r1, confirmed 3D result in r2)
            _mk(1, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "snapshot_id": "s1", "state_version": 0},
                "Pre-call intent: checking epipolar line for red mug."),
            _mk(2, "move", {}, {"call_ok": True, "snapshot_id": "s1", "state_version": 0},
                "Red mug rim confirmed via epipolar: [0.120,-0.240,0.810] m. Moving above mug."),
            # Round 3: triangulate locate (pre-call intent in r3, post-result confirmation in r4)
            _mk(3, "locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "snapshot_id": "s1", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.350, 0.100, 0.790]},
            }, "Pre-call intent: triangulating basket center."),
            _mk(4, "move", {}, {"call_ok": True, "snapshot_id": "s2", "state_version": 0},
                "Wooden basket center confirmed: [0.350,0.100,0.790] m. Approaching mug."),
            # Round 5: grasp -> Round 6: test lift move -> Round 7: confirmed grasp note (r+2)
            _mk(5, "grasp", {"arm": "arm"}, {
                "call_ok": True, "snapshot_id": "s3", "state_version": 1,
                "state": {"arms": {"arm": {"control_pose": {"position": [0.12, -0.24, 0.81]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            }, "Closing jaws on mug rim."),
            _mk(6, "move", {}, {"call_ok": True, "snapshot_id": "s4", "state_version": 2},
                "Gripper stalled at 0.012m; performing test lift."),
            _mk(7, "move", {}, {"call_ok": True, "snapshot_id": "s5", "state_version": 3},
                "Grasp confirmed after test lift: mug rose cleanly with gripper."),
            # Round 8: release -> Round 9: capture_scene verify -> Round 10: confirmed placement note (r+2)
            _mk(8, "release", {"arm": "arm"}, {
                "call_ok": True, "snapshot_id": "s6", "state_version": 4,
                "state": {"arms": {"arm": {"control_pose": {"position": [0.35, 0.10, 0.82]}}}},
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            }, "Opening gripper above basket."),
            _mk(9, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s7", "state_version": 4},
                "Capturing scene to inspect release."),
            _mk(10, "move", {}, {"call_ok": True, "snapshot_id": "s8", "state_version": 4},
                "Placement verified: red mug resting inside wooden basket."),
            # Rounds 11..16: additional grasp/release milestones to exceed _MAX_ARCHIVED_NOTES=5
            _mk(11, "grasp", {"arm": "arm"}, {"call_ok": True, "state_version": 5, "feedback": {"action": "grasp"}}, "Grasp retry 1."),
            _mk(12, "release", {"arm": "arm"}, {"call_ok": True, "state_version": 6, "feedback": {"action": "release"}}, "Release retry 1."),
            _mk(13, "grasp", {"arm": "arm"}, {"call_ok": True, "state_version": 7, "feedback": {"action": "grasp"}}, "Grasp retry 2."),
            _mk(14, "release", {"arm": "arm"}, {"call_ok": True, "state_version": 8, "feedback": {"action": "release"}}, "Release retry 2."),
            _mk(15, "submit_subtask", {}, {"call_ok": True, "state_version": 9, "feedback": {"stop_reason": "subtask_advanced"}}, "Release retry 2 verified; submitting subtask."),
            _mk(16, "capture_scene", {}, {"call_ok": True, "state_version": 9}, "Subtask 1 done."),
        ]

        text, _ = render_structured_facts(blocks)
        anchor_sec = text.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        # Section 2 must attach round 4's post-result confirmation to round 3's triangulate anchor (not round 3's pre-call intent).
        self.assertIn('note="Wooden basket center confirmed: [0.350,0.100,0.790] m. Approaching mug."', anchor_sec)
        self.assertNotIn("Pre-call intent: triangulating basket center.", anchor_sec)

        # Section 5 on first 10 rounds: captures epipolar r2 (locate), grasp r7 (r+2), release r10 (r+2);
        # r4 is already shown verbatim in Section 2 so it is NOT duplicated in Section 5.
        text10, _ = render_structured_facts(blocks[:10])
        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"
        sec5_10 = text10[text10.index(sec5_header):]
        self.assertIn("r2 (locate): Red mug rim confirmed via epipolar", sec5_10)
        self.assertNotIn("r4 (locate):", sec5_10)
        self.assertIn("r7 (grasp): Grasp confirmed after test lift", sec5_10)
        self.assertIn("r10 (release): Placement verified: red mug resting inside wooden basket.", sec5_10)
        self.assertNotIn("Pre-call intent:", sec5_10)

        # Section 5 across all 16 rounds: since r4 is already verbatim in
        # Section 2, the non-inlined locate note (r2) survives instead of duplicating r4.
        sec5_all = text[text.index(sec5_header):]
        self.assertLessEqual(len(sec5_all), note_filter_mod._MAX_NOTES_SECTION_CHARS)
        self.assertIn("r2 (locate): Red mug rim confirmed via epipolar", sec5_all)
        self.assertNotIn("r4 (locate):", sec5_all)
        self.assertIn("r16 (subtask): Subtask 1 done.", sec5_all)

    def test_structured_facts_spatial_proximity_invalidation_list(self) -> None:
        # Locate object A, drop target B, and distant static basket C at sv=0
        base_blocks = [
            extract_round(_make_round(
                1,
                "ground_target",
                {"target_description": "object A"},
                {"status": "ok", "image_state_version": 0, "target_description": "object A", "point_3d": [0.10, 0.00, 0.80]},
            ), 1),
            extract_round(_make_round(
                2,
                "ground_target",
                {"target_description": "target B"},
                {"status": "ok", "image_state_version": 0, "target_description": "target B", "point_3d": [0.50, 0.00, 0.80]},
            ), 2),
            extract_round(_make_round(
                3,
                "ground_target",
                {"target_description": "static basket C"},
                {"status": "ok", "image_state_version": 0, "target_description": "static basket C", "point_3d": [-0.40, 0.30, 0.80]},
            ), 3),
        ]

        # 1. Empty grasp at A (sv=1) -> all anchors remain FRESH!
        empty_grasp = extract_round(_make_round(
            4,
            "grasp",
            {"arm": "arm"},
            {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            },
        ), 4)
        t_empty, _ = render_structured_facts([*base_blocks, empty_grasp])
        self.assertIn('(sv=0, FRESH): [0.100,0.000,0.800] "object A"', t_empty)
        self.assertIn('(sv=0, FRESH): [0.500,0.000,0.800] "target B"', t_empty)
        self.assertIn('(sv=0, FRESH): [-0.400,0.300,0.800] "static basket C"', t_empty)

        # 2. Pick A (non-empty grasp at sv=2) then release at B (sv=3):
        #    A must STILL be MAY_HAVE_MOVED<grasp@sv2> (not forgotten by later release at B!),
        #    B is MAY_HAVE_MOVED<release@sv3>, distant C is STATIC_REF(pre-release@sv3)!
        pick_a = extract_round(_make_round(
            5,
            "grasp",
            {"arm": "arm"},
            {
                "call_ok": True,
                "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.11, 0.01, 0.80]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            },
        ), 5)
        release_b = extract_round(_make_round(
            6,
            "release",
            {"arm": "arm"},
            {
                "call_ok": True,
                "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [0.49, 0.00, 0.80]}}}},
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            },
        ), 6)
        t_local, _ = render_structured_facts([*base_blocks, empty_grasp, pick_a, release_b])
        self.assertIn('(sv=0, MAY_HAVE_MOVED<grasp@sv2>): [0.100,0.000,0.800] "object A"', t_local)
        self.assertIn('(sv=0, MAY_HAVE_MOVED<release@sv3>): [0.500,0.000,0.800] "target B"', t_local)
        self.assertIn('(sv=0, STATIC_REF(pre-release@sv3)): [-0.400,0.300,0.800] "static basket C"', t_local)

        # 3. subtask_advanced (sv=4) -> global STALE<subtask@sv4> for all earlier anchors
        subtask_adv = extract_round(_make_round(
            7,
            "move",
            {"position": [0.0, 0.0, 0.9]},
            {
                "call_ok": True,
                "state": {"state_version": 4, "arms": {"arm": {"control_pose": {"position": [0.0, 0.0, 0.9]}}}},
                "feedback": {"stop_reason": "subtask_advanced", "pose_reached": True},
            },
        ), 7)
        t_sub, _ = render_structured_facts([*base_blocks, empty_grasp, pick_a, release_b, subtask_adv])
        self.assertIn('(sv=0, STALE<subtask@sv4>): [0.100,0.000,0.800] "object A"', t_sub)
        self.assertIn('(sv=0, STALE<subtask@sv4>): [-0.400,0.300,0.800] "static basket C"', t_sub)

        # 4. Pose-less grasp fallback -> global STALE<grasp@sv5>
        poseless_grasp = extract_round(_make_round(
            4,
            "grasp",
            {"arm": "arm"},
            {
                "call_ok": True,
                "state_version": 5,
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled"},
            },
        ), 4)
        t_poseless, _ = render_structured_facts([*base_blocks, poseless_grasp])
        self.assertIn('(sv=0, STALE<grasp@sv5>): [-0.400,0.300,0.800] "static basket C"', t_poseless)

    def test_review_edge_cases_opening_stalled_no_exec_partial_bimanual_and_thought_allowlist(self) -> None:
        # 1. Thought/summary blocks with thought=True or non-text types are excluded from assistant_note.
        thought_round = [
            {
                "role": "assistant",
                "content": [
                    {"thought": True, "text": "SECRET_GEMINI_THOUGHT"},
                    {"type": "summary_text", "text": "SECRET_SUMMARY"},
                    {"type": "redacted_thinking", "text": "SECRET_REDACTED"},
                    {"type": "output_text", "text": "Public note only."},
                ],
            },
            *_make_round(1, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s1", "state_version": 0}),
        ]
        ev_thought = extract_round(thought_round, 1)
        self.assertEqual(ev_thought.assistant_note, "Public note only.")

        # 2. release with opening_stalled (steps_executed > 0) after holding DOES record a transport mutation,
        # while release with no_execution=True or steps_executed=0 (or defensive pre-grasp release) does NOT.
        loc_a = extract_round(_make_round(
            1,
            "ground_target",
            {"target_description": "cup"},
            {"call_ok": True, "point_3d": [0.10, 0.00, 0.80], "image_state_version": 0},
            images=[_img_part("s1_agent")],
        ), 1)
        far_grasp = extract_round(_make_round(
            2,
            "grasp",
            {"arm": "arm"},
            {
                "call_ok": True,
                "snapshot_id": "s2_g",
                "image_cameras": ["agentview"],
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [-0.30, 0.00, 0.80]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "steps_executed": 6, "arms": {"arm": {"opening_status": "stalled"}}},
            },
            images=[_img_part("s2_g_agent")],
        ), 2)
        no_exec_rel = extract_round(_make_round(
            3,
            "release",
            {"arm": "arm"},
            {
                "call_ok": True,
                "snapshot_id": "s2",
                "image_cameras": ["agentview"],
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}}}},
                "feedback": {"action": "release", "stop_reason": "pose_reached", "no_execution": True, "steps_executed": 0},
            },
            images=[_img_part("s2_agent")],
        ), 3)
        t_no_exec, _ = render_structured_facts([loc_a, no_exec_rel])
        self.assertIn('(sv=0, FRESH): [0.100,0.000,0.800] "cup"', t_no_exec)

        stalled_rel = extract_round(_make_round(
            4,
            "release",
            {"arm": "arm"},
            {
                "call_ok": True,
                "snapshot_id": "s3",
                "image_cameras": ["agentview"],
                "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.12, 0.00, 0.80]}}}},
                "feedback": {"action": "release", "stop_reason": "opening_stalled", "steps_executed": 12},
            },
            images=[_img_part("s3_agent")],
        ), 4)
        # Defensive release without prior grasp does NOT mutate; after far_grasp it DOES mutate as transport release.
        t_defensive, _ = render_structured_facts([loc_a, stalled_rel])
        self.assertIn('(sv=0, FRESH): [0.100,0.000,0.800] "cup"', t_defensive)
        t_stalled, _ = render_structured_facts([loc_a, far_grasp, no_exec_rel, stalled_rel])
        self.assertIn('(sv=0, MAY_HAVE_MOVED<release@sv2>): [0.100,0.000,0.800] "cup"', t_stalled)

        # 3. Partial bimanual pose (left has pos, right missing pos) degrades conservatively to global STALE.
        bimanual_grasp = extract_round(_make_round(
            2,
            "grasp",
            {"arms": ["left", "right"]},
            {
                "call_ok": True,
                "state": {
                    "state_version": 1,
                    "arms": {
                        "left": {"control_pose": {"position": [-0.30, 0.50, 0.80]}},
                        "right": {"control_pose": {"position": [0.40, 0.50, 0.80]}},
                    },
                },
                "feedback": {
                    "action": "grasp",
                    "stop_reason": "gripper_settled",
                    "steps_executed": 8,
                    "arms": {"left": {"opening_status": "stalled"}, "right": {"opening_status": "stalled"}},
                },
            },
        ), 2)
        partial_bimanual = extract_round(_make_round(
            4,
            "release",
            {"arms": ["left", "right"]},
            {
                "call_ok": True,
                "state": {
                    "state_version": 3,
                    "arms": {
                        "left": {"control_pose": {"position": [-0.50, 0.50, 0.80]}},
                        "right": {},
                    },
                },
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "steps_executed": 10},
            },
        ), 4)
        t_partial, _ = render_structured_facts([loc_a, bimanual_grasp, partial_bimanual])
        self.assertIn('(sv=0, STALE<release@sv3>): [0.100,0.000,0.800] "cup"', t_partial)

        # 4. Slot M lookahead for imageless submit_subtask prefers capture_scene over leading crop_zoom in r+1.
        s1 = extract_round(_make_round(
            1, "capture_scene", {},
            {"call_ok": True, "snapshot_id": "s1", "state_version": 0, "image_cameras": ["agentview"]},
            images=[_img_part("s1_agent")],
        ), 1)
        sub = extract_round(_make_round(
            2, "submit_subtask", {},
            {"call_ok": True, "state_version": 1, "feedback": {"stop_reason": "subtask_advanced"}},
        ), 2)
        next_round_items = [
            *_make_round(
                3, "crop_zoom", {"camera": "agentview"},
                {"call_ok": True, "snapshot_id": "s2_crop", "state_version": 1, "image_cameras": ["agentview"]},
                images=[_img_part("s2_crop_img")],
            ),
            *_make_round(
                3, "capture_scene", {},
                {"call_ok": True, "snapshot_id": "s2_clean", "state_version": 1, "image_cameras": ["agentview"]},
                images=[_img_part("s2_clean_img")],
            ),
        ]
        # Give distinct call_ids for the two tool calls in round 3.
        next_round_items[-2]["call_id"] = "call_3_b"
        next_round_items[-1]["call_id"] = "call_3_b"
        r3 = extract_round(next_round_items, 3)
        cutoff = extract_round(_make_round(
            4, "capture_scene", {},
            {"call_ok": True, "snapshot_id": "s4", "state_version": 2, "image_cameras": ["agentview"]},
            images=[_img_part("s4_agent")],
        ), 4)
        labels, _ = keyframes_v2([s1, sub, r3, cutoff], preserve_initial_frame=True, max_keyframes=6, max_milestone_keyframes=2)
        snaps = [lbl["snapshot"] for lbl in labels]
        self.assertIn("s2_clean", snaps)
        self.assertNotIn("s2_crop", snaps)

    def test_section5_continuous_milestones_priority_and_no_overwrite(self) -> None:
        def _mk(rnum: int, calls: list[tuple[str, dict, dict]], note: str | None) -> Any:
            items: list[dict] = []
            if note is not None:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": note}],
                })
            for idx, (tool, args, payload) in enumerate(calls, 1):
                cid = f"call_{rnum}_{idx}"
                items.extend([
                    {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                    {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
                ])
            return extract_round(items, rnum)

        # Continuous locate -> locate (r3: epipolar -> r4: triangulate)
        # AND continuous grasp -> lift move -> release (r5: grasp -> r6: move -> r7: release)
        # without an r8 note: r4 and r7 must NOT be dropped, and r7's fallback must NOT overwrite r7 (grasp).
        blocks = [
            _mk(3, [("locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0})], "Intent r3"),
            _mk(
                4,
                [("locate", {"method": "triangulate"}, {
                    "call_ok": True,
                    "method": "triangulate",
                    "state_version": 0,
                    "geometry": {"valid": True, "point_xyz": [0.15, -0.05, 0.85]},
                })],
                "Epipolar confirmed rim at r3.",
            ),
            _mk(
                5,
                [("grasp", {"arm": "arm"}, {
                    "call_ok": True,
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.15, -0.05, 0.85]}}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
                })],
                "Triangulate confirmed target at [0.150,-0.050,0.850].",
            ),
            _mk(
                6,
                [("move", {"position": [0.15, -0.05, 0.95]}, {
                    "call_ok": True,
                    "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.15, -0.05, 0.95]}}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                })],
                "Gripper stalled; performing test lift.",
            ),
            _mk(
                7,
                [("release", {"arm": "arm"}, {
                    "call_ok": True,
                    "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [0.20, 0.10, 0.88]}}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
                })],
                "Lift confirmed grasp held securely; releasing now.",
            ),
        ]

        text, _ = render_structured_facts(blocks)
        sec2 = text.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"
        sec5 = text[text.index(sec5_header):]
        self.assertIn("- r4 (locate): Epipolar confirmed rim at r3.", sec5)
        # r5 is a grasp round (so locate does not steal it in Section 5; nearby anchor shows it in Section 2).
        self.assertIn('note="Triangulate confirmed target at [0.150,-0.050,0.850]."', sec2)
        self.assertNotIn("- r5 (locate):", sec5)
        # r5 grasp -> r6 clean lift -> r7 release: r7's assistant text confirms r5/r6 lift,
        # so r5 grasp takes r7 and r7 release never overwrites it with its own pre-action r7 note.
        self.assertIn("- r7 (grasp): Lift confirmed grasp held securely; releasing now.", sec5)
        self.assertNotIn("- r7 (release):", sec5)

        # Deterministic per-round milestone priority: subtask (4) > release (3) > grasp (2) > locate (1)
        # regardless of call order inside the same round.
        prio_blocks_a = [
            _mk(
                1,
                [
                    ("locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
                    ("grasp", {"arm": "arm"}, {"call_ok": True, "state_version": 1, "feedback": {"action": "grasp"}}),
                    ("release", {"arm": "arm"}, {"call_ok": True, "state_version": 2, "feedback": {"action": "release"}}),
                    ("submit_subtask", {}, {"call_ok": True, "state_version": 3, "feedback": {"stop_reason": "subtask_advanced"}}),
                ],
                None,
            ),
            _mk(2, [("capture_scene", {}, {"call_ok": True, "state_version": 3})], "Priority check done."),
        ]
        prio_blocks_b = [
            _mk(
                1,
                [
                    ("submit_subtask", {}, {"call_ok": True, "state_version": 3, "feedback": {"stop_reason": "subtask_advanced"}}),
                    ("release", {"arm": "arm"}, {"call_ok": True, "state_version": 2, "feedback": {"action": "release"}}),
                    ("grasp", {"arm": "arm"}, {"call_ok": True, "state_version": 1, "feedback": {"action": "grasp"}}),
                    ("locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}),
                ],
                None,
            ),
            _mk(2, [("capture_scene", {}, {"call_ok": True, "state_version": 3})], "Priority check done."),
        ]
        t_a, _ = render_structured_facts(prio_blocks_a)
        t_b, _ = render_structured_facts(prio_blocks_b)
        self.assertIn("- r2 (subtask): Priority check done.", t_a)
        self.assertIn("- r2 (subtask): Priority check done.", t_b)

    def test_section5_failed_followup_move_blocks_r_plus_2_lookahead(self) -> None:
        def _mk(rnum: int, tool: str, payload: dict, note: str | None) -> Any:
            cid = f"call_{rnum}_1"
            items: list[dict] = []
            if note is not None:
                items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": note}]})
            items.extend([
                {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": "{}", "call_id": cid},
                {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
            ])
            return extract_round(items, rnum)

        for failure_payload in (
            {"call_ok": True, "state_version": 2, "feedback": {"stop_reason": "stalled", "pose_reached": False}},
            {"call_ok": False, "state_version": 2, "feedback": {}},
            {"call_ok": True, "error": "ik_failed", "state_version": 2, "feedback": {}},
        ):
            blocks = [
                _mk(
                    5,
                    "grasp",
                    {"call_ok": True, "state_version": 1, "feedback": {"action": "grasp", "stop_reason": "gripper_settled"}},
                    "Pre-grasp intent.",
                ),
                _mk(6, "move", failure_payload, "Grasp settled; attempting lift."),
                _mk(7, "move", {"call_ok": True, "state_version": 3, "feedback": {"stop_reason": "pose_reached"}}, "Recovery move note."),
            ]
            text, _ = render_structured_facts(blocks)
            sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"
            sec5 = text[text.index(sec5_header):]
            self.assertIn("- r6 (grasp): Grasp settled; attempting lift.", sec5)
            self.assertNotIn("- r7 (grasp):", sec5)

    def test_section5_multi_object_formal_locate_preserved_over_project_and_fallback(self) -> None:
        def _mk(rnum: int, tool: str, args: dict, payload: dict, note: str | None) -> Any:
            cid = f"call_{rnum}_1"
            items: list[dict] = []
            if note is not None:
                items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": note}]})
            items.extend([
                {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
            ])
            return extract_round(items, rnum)

        # r2: epipolar(A), r5: epipolar(B), r10: project -> r2 and r5 both kept, r10 ignored!
        blocks = [
            _mk(2, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}, None),
            _mk(3, "move", {}, {"call_ok": True, "state_version": 0}, "Object A confirmed at [0.10,0.00,0.80]."),
            _mk(5, "locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0}, None),
            _mk(6, "move", {}, {"call_ok": True, "state_version": 0}, "Object B confirmed at [0.40,0.10,0.82]."),
            _mk(
                10,
                "locate",
                {"method": "project", "points_xyz": [[0.40, 0.10, 0.82]]},
                {
                    "call_ok": True,
                    "method": "project",
                    "state_version": 0,
                    "points_xyz": [[0.40, 0.10, 0.82]],
                    "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
                },
                None,
            ),
            _mk(11, "move", {}, {"call_ok": True, "state_version": 0}, "Routine project check on B."),
        ]
        text, _ = render_structured_facts(blocks)
        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"
        sec5 = text[text.index(sec5_header):]
        self.assertIn("- r3 (locate): Object A confirmed at [0.10,0.00,0.80].", sec5)
        self.assertIn("- r6 (locate): Object B confirmed at [0.40,0.10,0.82].", sec5)
        self.assertNotIn("Routine project check on B.", sec5)

        # Project-only episode (zero formal locates) attaches r3 inline in Section 2 and omits duplicate Section 5.
        proj_only = [
            _mk(
                2,
                "locate",
                {"method": "project", "points_xyz": [[0.20, 0.10, 0.80]]},
                {
                    "call_ok": True,
                    "method": "project",
                    "state_version": 0,
                    "points_xyz": [[0.20, 0.10, 0.80]],
                    "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
                },
                None,
            ),
            _mk(3, "move", {}, {"call_ok": True, "state_version": 0}, "Project-only anchor confirmed."),
        ]
        po_text, _ = render_structured_facts(proj_only)
        po_sec2 = po_text.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn('note="Project-only anchor confirmed."', po_sec2)
        self.assertNotIn(sec5_header, po_text)

    def test_section2_verified_round_guards_distant_grasp_and_multi_anchor_isolation(self) -> None:
        def _mk(rnum: int, calls: list[tuple[str, dict, dict]], note: str | None) -> Any:
            items: list[dict] = []
            if note is not None:
                items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": note}]})
            for idx, (tool, args, payload) in enumerate(calls, 1):
                cid = f"call_{rnum}_{idx}"
                items.extend([
                    {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                    {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
                ])
            return extract_round(items, rnum)

        # 1. verified_round + 1 picks up r5 confirmation after r3 triangulate + r4 project.
        #    Also standalone project probe at r6 gets NO inline note="...".
        blocks_ver = [
            _mk(3, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.10, 0.20, 0.80]},
            })], "Pre-triangulate r3."),
            _mk(4, [("locate", {"method": "project", "points_xyz": [[0.10, 0.20, 0.80]]}, {
                "call_ok": True, "method": "project", "state_version": 0,
                "points_xyz": [[0.10, 0.20, 0.80]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
            })], "Projecting candidate r4."),
            _mk(5, [("move", {}, {"call_ok": True, "state_version": 0})], "Verified kettle lid at [0.100,0.200,0.800] via r4 project."),
            _mk(6, [("locate", {"method": "project", "points_xyz": [[0.80, -0.50, 0.90]]}, {
                "call_ok": True, "method": "project", "state_version": 0,
                "points_xyz": [[0.80, -0.50, 0.90]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
            })], None),
            _mk(7, [("move", {}, {"call_ok": True, "state_version": 0})], "Should not attach to standalone project."),
        ]
        t_ver, _ = render_structured_facts(blocks_ver)
        sec2_ver = t_ver.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn('note="Verified kettle lid at [0.100,0.200,0.800] via r4 project."', sec2_ver)
        self.assertNotIn("Should not attach to standalone project.", sec2_ver)

        # 2. verified_round < anchor_round (dedup inherits older verified_by from r4 onto r10 re-triangulation):
        #    must NOT attach stale r5 note; must use r11 instead.
        blocks_dedup = [
            *blocks_ver[:3],
            _mk(10, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 1,
                "geometry": {"valid": True, "point_xyz": [0.105, 0.200, 0.800]},
            })], "Re-triangulating kettle lid."),
            _mk(11, [("move", {}, {"call_ok": True, "state_version": 1})], "Updated kettle lid at [0.105,0.200,0.800]."),
        ]
        t_dedup, _ = render_structured_facts(blocks_dedup)
        sec2_dedup = t_dedup.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn('r10.1 locate:triangulate', sec2_dedup)
        self.assertIn('verified by r4.1 project', sec2_dedup)
        self.assertIn('note="Updated kettle lid at [0.105,0.200,0.800]."', sec2_dedup)
        self.assertNotIn("Verified kettle lid at [0.100,0.200,0.800] via r4 project.", sec2_dedup)

        # 3. r-1 milestone blocks fallback to anchor_round (r4 grasp -> r5 triangulate with r4 confirmation note -> r6 no note).
        blocks_pred = [
            _mk(4, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [-0.30, -0.30, 0.80]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], None),
            _mk(5, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 1,
                "geometry": {"valid": True, "point_xyz": [0.30, 0.30, 1.20]},
            })], "Whisk grasped at r4; now locating upper shelf."),
            _mk(6, [("move", {}, {"call_ok": True, "state_version": 1})], None),
        ]
        t_pred, _ = render_structured_facts(blocks_pred)
        sec2_pred = t_pred.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn("r5.1 locate:triangulate", sec2_pred)
        self.assertNotIn("Whisk grasped at r4", sec2_pred)

        # 4. Distant r+1 grasp rejected (cabinet-k8 scenario: cabinet z=1.402, whisk grasp z=0.931);
        #    nearby r+1 grasp (within 0.15m) is still allowed.
        blocks_cab = [
            _mk(29, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 10,
                "geometry": {"valid": True, "point_xyz": [0.25, -0.15, 1.402]},
            })], None),
            _mk(30, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 11, "arms": {"arm": {"control_pose": {"position": [0.25, -0.15, 0.931]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], "Whisk handle grasped at z=0.931."),
        ]
        t_cab, _ = render_structured_facts(blocks_cab)
        sec2_cab = t_cab.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn("r29.1 locate:triangulate", sec2_cab)
        self.assertNotIn("Whisk handle grasped at z=0.931.", sec2_cab)

        blocks_near_grasp = [
            _mk(29, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 10,
                "geometry": {"valid": True, "point_xyz": [0.25, -0.15, 0.940]},
            })], None),
            _mk(30, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 11, "arms": {"arm": {"control_pose": {"position": [0.25, -0.15, 0.931]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], "Whisk handle confirmed at [0.250,-0.150,0.940]; grasping."),
        ]
        t_near, _ = render_structured_facts(blocks_near_grasp)
        sec2_near = t_near.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn('note="Whisk handle confirmed at [0.250,-0.150,0.940]; grasping."', sec2_near)

        # 5. Multi-anchor round with distant anchors (> 0.06m) skips ambiguous inline notes;
        #    multi-anchor round with close anchors (<= 0.06m) preserves inline note;
        #    single verified_round verifying >= 2 distant anchors skips verified_round + 1.
        blocks_multi_far = [
            _mk(
                2,
                [("locate", {"method": "triangulate"}, {
                    "call_ok": True,
                    "method": "triangulate",
                    "state_version": 0,
                    "points": [
                        {"geometry": {"valid": True, "point_xyz": [0.10, 0.00, 0.80]}},
                        {"geometry": {"valid": True, "point_xyz": [0.40, 0.00, 0.80]}},
                    ],
                })],
                None,
            ),
            _mk(3, [("move", {}, {"call_ok": True, "state_version": 0})], "Batch triangulated mug and bowl."),
        ]
        t_mf, _ = render_structured_facts(blocks_multi_far)
        sec2_mf = t_mf.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertNotIn("Batch triangulated mug and bowl.", sec2_mf)

        blocks_multi_close = [
            _mk(
                2,
                [("locate", {"method": "triangulate"}, {
                    "call_ok": True,
                    "method": "triangulate",
                    "state_version": 0,
                    "points": [
                        {"geometry": {"valid": True, "point_xyz": [0.10, 0.00, 0.80]}},
                        {"geometry": {"valid": True, "point_xyz": [0.14, 0.00, 0.80]}},
                    ],
                })],
                None,
            ),
            _mk(3, [("move", {}, {"call_ok": True, "state_version": 0})], "Single bowl rim cluster confirmed."),
        ]
        t_mc, _ = render_structured_facts(blocks_multi_close)
        sec2_mc = t_mc.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn('note="Single bowl rim cluster confirmed."', sec2_mc)

        blocks_multi_ver = [
            _mk(1, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.10, 0.00, 0.80]},
            })], None),
            _mk(2, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.50, 0.00, 0.80]},
            })], "Object A confirmed at r1."),
            _mk(3, [("locate", {"method": "project", "points_xyz": [[0.10, 0.00, 0.80], [0.50, 0.00, 0.80]]}, {
                "call_ok": True, "method": "project", "state_version": 0,
                "points_xyz": [[0.10, 0.00, 0.80], [0.50, 0.00, 0.80]],
                "projections": {"agentview": [
                    {"id": 1, "in_front": True, "in_bounds": True},
                    {"id": 2, "in_front": True, "in_bounds": True},
                ]},
            })], "Object B confirmed at r2."),
            _mk(4, [("move", {}, {"call_ok": True, "state_version": 0})], "Batch project verified both A and B."),
        ]
        t_mv, _ = render_structured_facts(blocks_multi_ver)
        sec2_mv = t_mv.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertNotIn("Batch project verified both A and B.", sec2_mv)
        self.assertIn('note="Object A confirmed at r1."', sec2_mv)
        self.assertIn('note="Object B confirmed at r2."', sec2_mv)

        # 6. Pre-overwrite multi_verified_rounds tracking (libero-10-0 scenario):
        #    r18.1 verifies both distant anchors r8.1 and r14.1, then r23.1 re-verifies only r8.1.
        #    r18 must still be recognized as multi-verified so r19's note does NOT attach to r14.1.
        blocks_overwrite_ver = [
            _mk(8, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [-0.099, 0.028, 0.523]},
            })], None),
            _mk(14, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [-0.107, -0.166, 0.513]},
            })], None),
            _mk(18, [("locate", {"method": "project", "points_xyz": [[-0.099, 0.028, 0.523], [-0.107, -0.166, 0.513]]}, {
                "call_ok": True, "method": "project", "state_version": 0,
                "points_xyz": [[-0.099, 0.028, 0.523], [-0.107, -0.166, 0.513]],
                "projections": {"agentview": [
                    {"id": 1, "in_front": True, "in_bounds": True},
                    {"id": 2, "in_front": True, "in_bounds": True},
                ]},
            })], None),
            _mk(19, [("move", {}, {"call_ok": True, "state_version": 1})], "Tomato sauce can projection confirmed; centering above it."),
            _mk(23, [("locate", {"method": "project", "points_xyz": [[-0.099, 0.028, 0.523]]}, {
                "call_ok": True, "method": "project", "state_version": 2,
                "points_xyz": [[-0.099, 0.028, 0.523]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
            })], None),
            _mk(24, [("move", {}, {"call_ok": True, "state_version": 3})], "Descending onto tomato sauce can."),
        ]
        t_ov, _ = render_structured_facts(blocks_overwrite_ver)
        sec2_ov = t_ov.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn("r14.1 locate:triangulate", sec2_ov)
        self.assertNotIn("Tomato sauce can projection confirmed", sec2_ov)
        self.assertIn('note="Descending onto tomato sauce can."', sec2_ov)

    def test_evidence_assistant_note_char_cap(self) -> None:
        from pi_rua.runtime.context.memory import evidence as ev_mod

        self.assertEqual(ev_mod._MAX_ASSISTANT_NOTE_CHARS, 600)
        note_420 = (
            "Red mug rim confirmed via epipolar at [0.124, -0.218, 0.812] m "
            "(agentview pixel [184, 241]); wooden basket center at [0.352, 0.104, 0.795] m "
            "(agentview pixel [162, 308]); handle offset +0.032 m in +x, approach clearance z=0.920 m; "
            "secondary yellow bowl measured at [-0.145, 0.210, 0.805] m with 0.040 m wall clearance; "
            "moving above mug rim for top-down grasp."
        )
        self.assertGreaterEqual(len(note_420), 340)
        self.assertLessEqual(len(note_420), 600)

        ev_short = extract_round([
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": note_420}]},
            *_make_round(1, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s1", "state_version": 0}),
        ], 1)
        self.assertEqual(ev_short.assistant_note, note_420)

        note_750 = note_420 + " " + ("extra trailing detail " * 16)
        self.assertGreater(len(note_750), 600)
        ev_long = extract_round([
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": note_750}]},
            *_make_round(2, "capture_scene", {}, {"call_ok": True, "snapshot_id": "s2", "state_version": 0}),
        ], 2)
        self.assertIsNotNone(ev_long.assistant_note)
        self.assertLessEqual(len(ev_long.assistant_note), 600)
        self.assertTrue(ev_long.assistant_note.endswith("..."))

    def test_working_note_probe_epipolar_project_recovery_dedup_and_empty_pending_grasp(self) -> None:
        def _mk(rnum: int, calls: list[tuple[str, dict, dict]], note: str | None) -> Any:
            items: list[dict] = []
            if note is not None:
                items.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": note}]})
            for idx, (tool, args, payload) in enumerate(calls, 1):
                cid = f"call_{rnum}_{idx}"
                items.extend([
                    {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                    {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
                ])
            return extract_round(items, rnum)

        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"

        # 1. Pure epipolar + project workflow (libero-spatial-0 / libero-goal-0):
        #    Ambiguous/intent epipolar notes must NOT suppress project confirmations,
        #    project looks ahead across silent crop_zoom, and grasp looks ahead to r+3 lift confirmation.
        epip_proj_blocks = [
            _mk(1, [("locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 0})], None),
            _mk(2, [("crop_zoom", {}, {"call_ok": True, "state_version": 0})], "The epipolar line is ambiguous in the wrist view. Let me zoom in."),
            _mk(3, [("locate", {"method": "project", "points_xyz": [[-0.066, 0.236, 0.93]]}, {
                "call_ok": True, "method": "project", "state_version": 0,
                "points_xyz": [[-0.066, 0.236, 0.93]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
            })], "Now let me verify the target bowl center by projecting a candidate point."),
            _mk(4, [("crop_zoom", {}, {"call_ok": True, "state_version": 0})], None),
            _mk(5, [("move", {}, {"call_ok": True, "state_version": 1, "feedback": {"stop_reason": "pose_reached"}})],
                "Confirmed geometry: target bowl center (-0.066, 0.236), rim z=0.94, diameter 0.126 m."),
            _mk(6, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [-0.06, 0.27, 0.93]}, "gripper": 0.136, "metadata": {"gripper_opening_m": 0.0109}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], "Closing gripper on rim."),
            _mk(7, [("move", {}, {"call_ok": True, "state_version": 3, "feedback": {"stop_reason": "pose_reached"}})],
                "Gripper stalled at 0.011 m; testing lift."),
            _mk(8, [("move", {}, {"call_ok": True, "state_version": 4, "feedback": {"stop_reason": "pose_reached"}})],
                "Bowl rose with gripper; lifting higher to confirm."),
            _mk(9, [("move", {}, {"call_ok": True, "state_version": 5, "feedback": {"stop_reason": "pose_reached"}})],
                "Target bowl lifted clear; held bowl sits -0.06 m toward -y from gripper center."),
        ]
        t_ep, _ = render_structured_facts(epip_proj_blocks)
        sec5_ep = t_ep[t_ep.index(sec5_header):]
        self.assertIn("- r5 (locate): Confirmed geometry: target bowl center (-0.066, 0.236)", sec5_ep)
        self.assertIn("- r8 (grasp): Bowl rose with gripper; lifting higher to confirm.", sec5_ep)
        self.assertIn("Target bowl lifted clear; held bowl sits -0.06 m", sec5_ep)
        self.assertNotIn("epipolar line is ambiguous", sec5_ep)
        self.assertNotIn("Now let me verify", sec5_ep)
        # Thin-rim stalled grasp (opening_m=0.0109) must NOT be misclassified as EMPTY_GRASP.
        self.assertNotIn("EMPTY_GRASP", t_ep)

        # 2. Multi-anchor triangulate + epipolar non-eviction + pending near-zero EMPTY_GRASP (libero-10-0):
        multi_can_blocks = [
            _mk(11, [
                ("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 0, "geometry": {"valid": True, "point_xyz": [-0.085, -0.161, 0.530]}}),
                ("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 0, "geometry": {"valid": True, "point_xyz": [-0.095, 0.038, 0.522]}}),
            ], None),
            _mk(12, [("move", {}, {"call_ok": True, "state_version": 1, "feedback": {"stop_reason": "pose_reached"}})],
                "Localized both cans: Blue (-0.085,-0.161,0.530), Red/green (-0.095,0.038,0.522)."),
            _mk(14, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [-0.082, -0.179, 0.533]}, "gripper": 0.054, "gripper_command": 0.0, "metadata": {"gripper_opening_m": 0.0043}}}},
                "feedback": {"action": "grasp", "stop_reason": "requested_step_budget", "arms": {"arm": {"opening_status": "pending"}}},
            })], None),
            _mk(15, [("capture_scene", {}, {"call_ok": True, "state_version": 2})], "Gripper closed nearly empty (0.004 m)."),
            _mk(19, [("locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 2})], None),
            _mk(20, [("crop_zoom", {}, {"call_ok": True, "state_version": 2})], "Let me verify the blue can position by projecting candidates."),
            _mk(24, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [-0.078, -0.171, 0.504]}, "gripper": 0.70, "metadata": {"gripper_opening_m": 0.056}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], None),
            _mk(25, [("move", {}, {"call_ok": True, "state_version": 4, "feedback": {"stop_reason": "pose_reached"}})], "Testing lift."),
            _mk(26, [("crop_zoom", {}, {"call_ok": True, "state_version": 4})], None),
            _mk(27, [("move", {}, {"call_ok": True, "state_version": 5, "feedback": {"stop_reason": "pose_reached"}})], "Blue can secured and lifted."),
            _mk(33, [("release", {"arm": "arm"}, {"call_ok": True, "state_version": 6, "feedback": {"action": "release", "stop_reason": "gripper_settled"}})], None),
            _mk(34, [("move", {}, {"call_ok": True, "state_version": 7, "feedback": {"stop_reason": "pose_reached"}})], "Lifting clear."),
            _mk(35, [("crop_zoom", {}, {"call_ok": True, "state_version": 7})], "Can 1 (blue) confirmed inside basket."),
            _mk(37, [("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 7, "geometry": {"valid": False}})], None),
            _mk(38, [("move", {}, {"call_ok": True, "state_version": 8, "feedback": {"stop_reason": "pose_reached"}})],
                "Can 1 done. Grasping second red/green can using (-0.095, 0.038, 0.522)."),
        ]
        t_mc, _ = render_structured_facts(multi_can_blocks)
        sec5_mc = t_mc[t_mc.index(sec5_header):]
        self.assertIn("r14.1 grasp(arm=pending[EMPTY]@[-0.082,-0.179,0.533])", t_mc)
        self.assertIn("EMPTY_GRASP x1 on arm near [-0.082,-0.179,0.533] (rounds 14)", t_mc)
        self.assertIn("- r12 (locate): Localized both cans: Blue (-0.085,-0.161,0.530)", sec5_mc)
        self.assertIn("- r27 (grasp): Blue can secured and lifted.", sec5_mc)
        self.assertIn("- r35 (release): Can 1 (blue) confirmed inside basket.", sec5_mc)
        self.assertIn("- r38 (locate): Can 1 done. Grasping second red/green can using (-0.095, 0.038, 0.522).", sec5_mc)
        self.assertNotIn("Let me verify the blue can position", sec5_mc)

        # 3. Recovery diagnostics, Section 2/5 dedup, distant project preservation, and MAX_STEPS deprioritization (kitchen8):
        kitchen_blocks = [
            _mk(13, [("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": [1.325, -0.555, 0.963]}})], None),
            _mk(14, [("move", {}, {"call_ok": True, "state_version": 2, "feedback": {"stop_reason": "pose_reached"}})], "Whisk handle-end localized at (1.325, -0.555, 0.963)."),
            _mk(20, [("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 2, "geometry": {"valid": True, "point_xyz": [1.342, -0.388, 0.949]}})], None),
            _mk(21, [("crop_zoom", {}, {"call_ok": True, "state_version": 2})], "Whisk handle runs to (1.342, -0.388, 0.949)."),
            _mk(26, [("locate", {"method": "project", "points_xyz": [[0.85, -0.30, 1.41], [1.10, -0.30, 1.41]]}, {
                "call_ok": True, "method": "project", "state_version": 3,
                "points_xyz": [[0.85, -0.30, 1.41], [1.10, -0.30, 1.41]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}, {"id": 2, "in_front": True, "in_bounds": True}]},
            })], None),
            _mk(28, [("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 3, "geometry": {"valid": True, "point_xyz": [1.412, -0.281, 1.005]}})], None),
            _mk(29, [("move", {"position": [1.33, -0.47, 1.28]}, {"call_ok": True, "state_version": 4, "feedback": {"stop_reason": "max_steps"}})],
                "Whisk measured end-to-end: (1.325,-0.555) to head tip (1.412,-0.281), ~29 cm, lying mostly along Y. Cabinet floor at z=1.41 with front lip at y=-0.373. Now I'll move above the whisk to grasp it."),
            _mk(31, [("move", {"position": [1.33, -0.47, 1.28]}, {"call_ok": True, "state_version": 5, "feedback": {"stop_reason": "stalled"}})], None),
            _mk(32, [("move", {"position": [1.30, -0.63, 1.08]}, {"call_ok": True, "state_version": 6, "feedback": {"stop_reason": "stalled"}})],
                "The wrist is contacting the cabinet lip at this height."),
            _mk(33, [("move", {"position": [1.32, -0.62, 1.39]}, {"call_ok": True, "state_version": 7, "feedback": {"stop_reason": "max_steps"}})],
                "The wrist is wedged against the cabinet lip and stalls."),
            _mk(35, [("move", {"position": [1.33, -0.53, 1.33]}, {"call_ok": True, "state_version": 8, "feedback": {"stop_reason": "stalled"}})], None),
            _mk(36, [("move", {"position": [1.10, -0.56, 1.05]}, {"call_ok": True, "state_version": 9, "feedback": {"stop_reason": "max_steps"}})],
                "The arm is hard-limited around z=1.44 at x=1.37."),
            _mk(37, [("move", {"position": [1.22, -0.74, 1.38]}, {"call_ok": True, "state_version": 10, "feedback": {"stop_reason": "max_steps"}})],
                "Fixed tool orientation becomes infeasible near cabinet; retracting."),
            # Near-formal project points on the whisk must NOT evict distant cabinet floor project points.
            _mk(38, [("locate", {"method": "project", "points_xyz": [[1.334, -0.470, 0.958], [1.415, -0.440, 0.960]]}, {
                "call_ok": True, "method": "project", "state_version": 10,
                "points_xyz": [[1.334, -0.470, 0.958], [1.415, -0.440, 0.960]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}, {"id": 2, "in_front": True, "in_bounds": True}]},
            })], None),
            _mk(39, [("move", {"position": [1.12, -0.60, 1.31]}, {"call_ok": True, "state_version": 11, "feedback": {"stop_reason": "pose_reached"}})], None),
            _mk(40, [("move", {"position": [1.34, -0.49, 1.10]}, {"call_ok": True, "state_version": 12, "feedback": {"stop_reason": "pose_reached"}})],
                "High-then-descend route works; arm recovered at z=1.33."),
        ]
        t_k8, _ = render_structured_facts(kitchen_blocks)
        sec2_k8 = t_k8.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        sec4_k8 = t_k8.split("[4. Failure / Taboo Ledger")[1].split("[5. Recent Archived")[0]
        sec5_k8 = t_k8[t_k8.index(sec5_header):]
        # Distant cabinet floor project anchors survive near-formal whisk projects, and 180-char inline cap preserves front lip y=-0.373.
        self.assertIn("[1.100,-0.300,1.410]", sec2_k8)
        self.assertIn("front lip at y=-0.373", sec2_k8)
        # STALLED ranks ahead of MAX_STEPS in Section 4.
        self.assertLess(sec4_k8.index("STALLED"), sec4_k8.index("MAX_STEPS"))
        # Section 5 evicts verbatim/near-complete-inlined r14/r21/r29 (<=220 chars already in Section 2)
        # so all 5 recovery diagnostics & recovery completion survive without duplicate bloat!
        self.assertNotIn("- r14 (locate):", sec5_k8)
        self.assertNotIn("- r21 (locate):", sec5_k8)
        self.assertNotIn("- r29 (locate):", sec5_k8)
        self.assertIn("- r32 (recovery): The wrist is contacting the cabinet lip", sec5_k8)
        self.assertIn("- r36 (recovery): The arm is hard-limited around z=1.44", sec5_k8)
        self.assertIn("- r37 (recovery): Fixed tool orientation becomes infeasible", sec5_k8)
        self.assertIn("- r40 (recovery): High-then-descend route works", sec5_k8)

        # 4. Section 2 blocks pure pre-action intent fallback and looks ahead over retry locates (handover_mic):
        mic_blocks = [
            _mk(15, [("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 1, "geometry": {"valid": True, "point_xyz": [0.169, 0.015, 0.764]}})],
                "Now I'll triangulate two mic landmarks (ball center and handle tip) using head + wrist views."),
            _mk(16, [("locate", {"method": "triangulate"}, {"call_ok": True, "method": "triangulate", "state_version": 1, "geometry": {"valid": False}})], None),
            _mk(17, [("locate", {"method": "epipolar"}, {"call_ok": True, "method": "epipolar", "state_version": 1})], None),
            _mk(18, [("locate", {"method": "project", "points_xyz": [[0.169, 0.015, 0.764]]}, {
                "call_ok": True, "method": "project", "state_version": 1,
                "points_xyz": [[0.169, 0.015, 0.764]],
                "projections": {"head_camera": [{"id": 1, "in_front": True, "in_bounds": True}]},
            })], "Triangulated ball center = (0.169, 0.015, 0.764); mic axis runs along -y."),
            _mk(31, [("move", {}, {"call_ok": True, "state_version": 2, "feedback": {"stop_reason": "stalled"}})], None),
            _mk(32, [("grasp", {"arm": "right"}, {
                "call_ok": True, "state": {"state_version": 3, "arms": {"right": {"control_pose": {"position": [0.169, 0.016, 0.776]}}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"right": {"opening_status": "stalled"}}},
            })], None),
            _mk(33, [("move", {}, {"call_ok": True, "state_version": 4, "feedback": {"stop_reason": "pose_reached"}})], "Testing lift."),
            _mk(34, [("move", {}, {"call_ok": True, "state_version": 5, "feedback": {"stop_reason": "pose_reached"}})], "Mic attached and lifted clear (opening 0.528)."),
        ]
        t_mic, _ = render_structured_facts(mic_blocks)
        sec2_mic = t_mic.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        sec5_mic = t_mic[t_mic.index(sec5_header):]
        self.assertIn('note="Triangulated ball center = (0.169, 0.015, 0.764)', sec2_mic)
        self.assertNotIn("Now I'll triangulate", sec2_mic)
        self.assertNotIn("Now I'll triangulate", sec5_mic)
        # Grasp ends the r31 move-failure streak so r34 is tagged (grasp), not (recovery).
        self.assertIn("- r34 (grasp): Mic attached and lifted clear", sec5_mic)
        self.assertNotIn("- r34 (recovery):", sec5_mic)


class TestMemoryM2HighWaterMark(unittest.TestCase):
    def _build_80_round_history(self) -> tuple[list[dict], list[int]]:
        """Build a realistic 80-round history (~2.8k-3.5k tokens/round) with semantic boundaries."""
        items: list[dict] = [{"role": "user", "content": "Place the bowl on the stove then turn it on."}]
        round_ends: list[int] = []
        sv = 0
        for r in range(1, 81):
            # Include ~11k chars (~2.75k text tokens) + 2 images (~1k image tokens) = ~3.8k tok/round
            # So 36 rounds ~ 137k (<140k), 38 rounds ~ 144k (>=140k soft)!
            filler = f"round_{r}_telemetry_" + ("x" * 10_500)
            if r == 1:
                tool = "capture_scene"
                payload = {
                    "call_ok": True,
                    "snapshot_id": "s1",
                    "state_version": 0,
                    "note": filler,
                    "image_cameras": ["agentview", "robot0_eye_in_hand"],
                    "state": {"native_steps": 0, "arms": {"arm": {"control_pose": {"position": [0.0, 0.0, 0.8]}, "gripper": 1.0, "gripper_command": 1.0}}},
                }
                imgs = [_img_part("s1_agent"), _img_part("s1_wrist")]
            elif r == 30:
                # Semantic boundary: release!
                sv += 1
                tool = "release"
                payload = {
                    "call_ok": True,
                    "snapshot_id": f"s{r}",
                    "remaining_steps": 800 - r * 5,
                    "note": filler,
                    "state": {"native_steps": r * 5, "state_version": sv, "arms": {"arm": {"control_pose": {"position": [0.1, 0.2, 0.7]}, "gripper": 0.99, "gripper_command": 1.0}}},
                    "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
                    "image_cameras": ["agentview"],
                }
                imgs = [_img_part(f"r{r}_a")]
            elif r == 65:
                # Semantic boundary: subtask_advanced!
                sv += 1
                tool = "move"
                payload = {
                    "call_ok": True,
                    "snapshot_id": f"s{r}",
                    "remaining_steps": 800 - r * 5,
                    "note": filler,
                    "state": {"native_steps": r * 5, "state_version": sv, "arms": {"arm": {"control_pose": {"position": [0.2, 0.1, 0.75]}, "gripper": 0.99, "gripper_command": 1.0}}},
                    "feedback": {"stop_reason": "subtask_advanced", "pose_reached": True},
                    "image_cameras": ["agentview"],
                }
                imgs = [_img_part(f"r{r}_a")]
            else:
                # Holding gripper closed (gripper_command=0.0) so not clear_transit -> clean boundary control!
                tool = "move"
                payload = {
                    "call_ok": True,
                    "snapshot_id": f"s{r}",
                    "remaining_steps": 800 - r * 5,
                    "note": filler,
                    "state": {"native_steps": r * 5, "state_version": sv, "arms": {"arm": {"control_pose": {"position": [0.05, 0.05, 0.72]}, "gripper": 0.2, "gripper_command": 0.0}}},
                    "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                    "image_cameras": ["agentview"],
                }
                imgs = [_img_part(f"r{r}_a")]
            items.extend(_make_round(r, tool, {"round": r}, payload, images=imgs))
            round_ends.append(len(items))
        return items, round_ends

    def test_multi_epoch_80_round_latching_cache_stability_and_zero_orphans(self) -> None:
        items, round_ends = self._build_80_round_history()
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=140_000,
                hard_input_tokens=180_000,
                soft_images=48,
                hard_images=64,
                keep_recent=8,
                min_rounds_between_handoffs=12,
                preserve_initial_frame=True,
                max_keyframes=6,
            )

            epoch1_round = None
            epoch1_handoff_bytes = None
            epoch1_stable_streak = 0
            epoch2_round = None
            epochs_seen: list[int] = []

            for r in range(1, 81):
                req = ContextRequest({"input": items[:round_ends[r - 1]]})
                dec = policy.select(req)
                _assert_no_orphans(self, dec.request.items)

                epoch = dec.options.get("epoch", 0)
                epochs_seen.append(epoch)

                if epoch == 0:
                    # Must never truncate below soft threshold (and must stay 0 before 140k & 48 imgs).
                    self.assertFalse(dec.truncated)
                    self.assertLess(dec.options["projected_tokens_before"], 180_000)
                elif epoch == 1:
                    self.assertTrue(dec.truncated)
                    handoff_msg = dec.request.items[1]
                    serialized = json.dumps(handoff_msg, sort_keys=True, ensure_ascii=False)
                    if epoch1_round is None:
                        epoch1_round = r
                        epoch1_handoff_bytes = serialized
                        self.assertEqual(dec.options["cutoff"], 30)
                        self.assertEqual(dec.options["boundary_kind"], "release")
                        # s1 must be pinned in the handoff message!
                        self.assertTrue(
                            any(
                                isinstance(part.get("text"), str) and '"snapshot":"s1"' in part["text"]
                                for part in handoff_msg["content"]
                            )
                        )
                    else:
                        # Byte-identical handoff message across every subsequent round of Epoch 1!
                        self.assertEqual(serialized, epoch1_handoff_bytes)
                        epoch1_stable_streak += 1
                elif epoch == 2:
                    self.assertTrue(dec.truncated)
                    if epoch2_round is None:
                        epoch2_round = r
                        # Epoch 2 must trigger on projected context, NOT immediately on the next round!
                        self.assertGreaterEqual(epoch2_round - epoch1_round, 15)
                        # Must have selected subtask_advanced (round 65) or hard_limit cleanly
                        self.assertIn(dec.options["boundary_kind"], ("subtask_advanced", "hard_limit"))

            self.assertIsNotNone(epoch1_round, "Epoch 1 should trigger once soft threshold is crossed")
            self.assertGreaterEqual(epoch1_round, 38, "Must stay 0 handoffs while under 140k & 48 imgs")
            self.assertGreaterEqual(
                epoch1_stable_streak,
                15,
                f"Expected >=15 consecutive byte-identical rounds after Epoch 1, got {epoch1_stable_streak}",
            )
            self.assertIsNotNone(epoch2_round, "Epoch 2 should trigger later in the 80-round trajectory")
            # Schedule file persisted atomically on disk
            schedule_files = list(Path(directory).rglob("epoch_schedule.json"))
            self.assertEqual(len(schedule_files), 1)
            schedule = json.loads(schedule_files[0].read_text())
            self.assertGreaterEqual(len(schedule["epochs"]), 2)

    def test_hard_limit_fallback_and_concurrent_idempotency(self) -> None:
        # Build history with NO semantic boundaries after round 1 so soft limit waits and hard limit triggers.
        items: list[dict] = [{"role": "user", "content": "Grasp and hold."}]
        round_ends: list[int] = []
        for r in range(1, 30):
            payload = {
                "call_ok": True,
                "snapshot_id": f"s{r}",
                "note": "y" * 16_000,  # ~4k text tok/round
                "state": {"native_steps": r, "state_version": 0, "arms": {"arm": {"control_pose": {"position": [0.0, 0.0, 0.8]}, "gripper": 0.1, "gripper_command": 0.0}}},
                "feedback": {"stop_reason": "stalled", "pose_reached": False},
                "image_cameras": ["agentview"],
            }
            items.extend(_make_round(r, "move", {"r": r}, payload, images=[_img_part(f"h{r}")]))
            round_ends.append(len(items))

        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=40_000,
                hard_input_tokens=60_000,
                soft_images=40,
                hard_images=50,
                keep_recent=6,
                min_rounds_between_handoffs=8,
                preserve_initial_frame=True,
                max_keyframes=4,
            )
            # Round 10 (~45k): above soft (40k), below hard (60k), NO semantic boundary -> awaits patiently!
            d10 = policy.select(ContextRequest({"input": items[:round_ends[9]]}))
            self.assertFalse(d10.truncated)
            self.assertEqual(d10.reason, "awaiting_semantic_boundary")

            # Round 15 (~67k): above hard (60k) -> triggers hard_limit; concurrent threads stay identical!
            req15 = ContextRequest({"input": items[:round_ends[14]]})
            with ThreadPoolExecutor(2) as pool:
                r1, r2 = list(pool.map(policy.select, [req15, req15]))
            self.assertTrue(r1.truncated)
            self.assertEqual(r1.request, r2.request)
            self.assertEqual(r1.options["boundary_kind"], "hard_limit")
            self.assertEqual(r1.options["cutoff"], 15 - 6)
            _assert_no_orphans(self, r1.request.items)

    def test_continuation_nudge_preserves_latched_epoch_while_real_control_resets(self) -> None:
        items, round_ends = self._build_80_round_history()
        with TemporaryDirectory() as directory:
            policy = create_context_policy(
                "memory",
                domain_adapter=ManipulationMemoryAdapter(),
                directory=directory,
                mode="structured_facts",
                trigger_policy="high_water_mark",
                soft_input_tokens=140_000,
                hard_input_tokens=180_000,
                soft_images=48,
                hard_images=64,
                keep_recent=8,
                min_rounds_between_handoffs=12,
                preserve_initial_frame=True,
                max_keyframes=6,
            )
            # Advance until Epoch 1 triggers
            trig_idx = None
            handoff_bytes = None
            for idx in range(30, 55):
                dec = policy.select(ContextRequest({"input": items[:round_ends[idx]]}))
                if dec.truncated and dec.options.get("epoch") == 1:
                    trig_idx = idx
                    handoff_bytes = json.dumps(dec.request.items[1], sort_keys=True, ensure_ascii=False)
                    break
            self.assertIsNotNone(trig_idx, "Expected Epoch 1 to trigger before round 55")

            # Inject automated Codex continuation nudge followed by another round
            nudge = {
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": (
                        "Your previous response ended without a tool call while the episode is still active. "
                        "Continue controlling the robot through the registered tools, or call finish once "
                        "task completion is verified."
                    ),
                }],
            }
            next_round = items[round_ends[trig_idx]:round_ends[trig_idx + 1]]
            with_nudge = [*items[:round_ends[trig_idx]], nudge, *next_round]
            d_next = policy.select(ContextRequest({"input": with_nudge}))
            self.assertTrue(d_next.truncated)
            self.assertEqual(d_next.options["epoch"], 1)
            self.assertEqual(
                json.dumps(d_next.request.items[1], sort_keys=True, ensure_ascii=False),
                handoff_bytes,
            )
            self.assertIn(nudge, d_next.request.items)
            _assert_no_orphans(self, d_next.request.items)

            # A genuine developer control reset must still reset cleanly
            with_reset = [*with_nudge, {"type": "message", "role": "developer", "content": "New instructions"}]
            d_reset = policy.select(ContextRequest({"input": with_reset}))
            self.assertFalse(d_reset.truncated)

    def test_resolver_and_config_allow_non_passthrough_for_deterministic_modes(self) -> None:
        from types import SimpleNamespace

        from pi_rua.core.resolver import resolve_harness
        from pi_rua.interfaces.config import resolve_context_config

        base = {
            "name": "test_m2_non_passthrough",
            "agent": {"backend": "codex"},
            "execution": {
                "context_policy": "memory",
                "memory": {"mode": "structured_facts", "trigger_policy": "high_water_mark"},
            },
        }
        for profile in ("code_router.responses", "code_router.chat_completions", "sglang.responses"):
            resolved = resolve_harness(
                base,
                benchmark={"cameras": ["agentview", "eye_in_hand"]},
                model={"model": "gpt-6.1-sol", "provider_profile": profile},
            )
            self.assertEqual(resolved.execution.context_policy, "memory")
            self.assertEqual(resolved.execution.memory.mode, "structured_facts")
            cfg = resolve_context_config(SimpleNamespace(
                context_policy="memory",
                context_memory={"mode": "structured_facts", "trigger_policy": "high_water_mark"},
                agent_backend="codex",
                provider_profile=profile,
            ))
            self.assertEqual(cfg["context_policy"], "memory")
            self.assertEqual(cfg["context_options"]["mode"], "structured_facts")

        # LLM-backed modes must still require passthrough.responses at both gates
        for llm_mode in ("notes", "summary"):
            llm_spec = {
                "name": f"test_m2_llm_{llm_mode}",
                "agent": {"backend": "codex"},
                "execution": {"context_policy": "memory", "memory": {"mode": llm_mode}},
            }
            with self.assertRaisesRegex(ValueError, "passthrough.responses"):
                resolve_harness(llm_spec, model={"model": "gpt-6.1-sol", "provider_profile": "code_router.responses"})
            with self.assertRaisesRegex(ValueError, "passthrough.responses"):
                resolve_context_config(SimpleNamespace(
                    context_policy="memory",
                    context_memory={"mode": llm_mode},
                    agent_backend="codex",
                    provider_profile="code_router.responses",
                ))

    def test_m1_multi_arm_alerts_ground_target_not_visible_and_per_arm_margins(self) -> None:
        blocks = [
            extract_round(_make_round(
                1,
                "move",
                {"targets": [{"arm": "left", "position": [-0.2, 0.1, 0.9]}, {"arm": "right", "position": [0.2, 0.1, 0.9]}]},
                {
                    "call_ok": True,
                    "snapshot_id": "s2",
                    "state": {
                        "native_steps": 12,
                        "state_version": 1,
                        "arms": {
                            "left": {"pose": [-0.2, 0.1, 0.9, 0.0, 0.0, 0.0], "gripper": 0.9},
                            "right": {"pose": [0.2, 0.1, 0.9, 0.0, 0.0, 0.0], "gripper": 0.9},
                        },
                    },
                    "feedback": {
                        "stop_reason": "stalled",
                        "arms": {
                            "left": {"pose_reached": False},
                            "right": {"pose_reached": False},
                        },
                        "stop_evidence": {
                            "failures": [
                                {"arm": "left", "cause_hint": "joint_limit_pinned", "joint_limit_margin_rad": 0.015},
                                {"arm": "right", "cause_hint": "external_collision", "joint_limit_margin_rad": 0.18},
                            ],
                        },
                        "working_state_alert": {
                            "kind": "multi_arm_alerts",
                            "alerts": [
                                {
                                    "kind": "repeated_motion_failure",
                                    "arm": "left",
                                    "guidance": "Back off left wrist.",
                                    "stale_anchor_warning": "Left target near stale sv=0 anchor.",
                                },
                                {
                                    "kind": "repeated_empty_grasp",
                                    "arm": "right",
                                    "guidance": "Re-localize right object.",
                                },
                            ],
                        },
                    },
                },
            ), 1),
            extract_round(_make_round(
                2,
                "ground_target",
                {"target_description": "occluded mug"},
                {
                    "status": "not_visible",
                    "point_3d": [0.5, 0.5, 0.5],
                    "image_state_version": 1,
                },
            ), 2),
        ]
        text, _ = render_structured_facts(blocks)
        self.assertIn("repeated_motion_failure(left): Back off left wrist.", text)
        self.assertIn("Left target near stale sv=0 anchor.", text)
        self.assertIn("repeated_empty_grasp(right): Re-localize right object.", text)
        self.assertIn("joint_margin=0.015rad", text)
        self.assertIn("joint_margin=0.18rad", text)
        self.assertNotIn("0.500", text)
        self.assertNotIn("occluded mug", text)

    def test_structured_facts_adversarial_review_regressions(self) -> None:
        def _mk(rnum: int, tool: str, args: dict, payload: dict, note: str | None) -> Any:
            cid = f"call_{rnum}_1"
            items: list[dict] = []
            if note is not None:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": note}],
                })
            items.extend([
                {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
            ])
            return extract_round(items, rnum)

        # P1.1 + P1.2: pending grasp with opening_m=0.0052 / gripper=0.065 is [EMPTY] AND must not
        # mutate spatial anchor freshness; while pending grasp with opening_m=0.014 / gripper=0.175
        # is non-empty and DOES mutate freshness.
        loc = _mk(1, "locate", {"method": "triangulate"}, {
            "call_ok": True, "method": "triangulate", "snapshot_id": "s1", "state_version": 0,
            "geometry": {"valid": True, "point_xyz": [0.10, 0.00, 0.80]},
        }, "Let me triangulate the bowl.")
        post_loc = _mk(2, "move", {"position": [0.10, 0.00, 0.90]}, {
            "call_ok": True, "snapshot_id": "s2", "state_version": 0,
        }, "Bowl confirmed at [0.100,0.000,0.800] m. Moving above.")
        empty_pending = _mk(3, "grasp", {"arm": "arm"}, {
            "call_ok": True, "snapshot_id": "s3", "state_version": 1,
            "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.065}}},
            "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "pending", "opening_m": 0.0052}}},
        }, "Closing on bowl.")
        t_ep, _ = render_structured_facts([loc, post_loc, empty_pending])
        self.assertIn("(sv=0, FRESH): [0.100,0.000,0.800]", t_ep)
        self.assertIn("[EMPTY]", t_ep)
        self.assertIn("EMPTY_GRASP", t_ep)

        non_empty_pending = _mk(4, "grasp", {"arm": "arm"}, {
            "call_ok": True, "snapshot_id": "s4", "state_version": 2,
            "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.175}}},
            "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "pending", "opening_m": 0.014}}},
        }, "Retrying grasp on bowl.")
        t_nep, _ = render_structured_facts([loc, post_loc, empty_pending, non_empty_pending])
        self.assertIn("MAY_HAVE_MOVED<grasp@sv2>", t_nep)

        # P1.3 + P1.4: distant project stops lookahead, and pure intent with bare "inside" or
        # target offsets "(2 cm...)" is NOT misclassified as a confirmed fact.
        blocks_lookahead = [
            _mk(1, "locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "snapshot_id": "s1", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.00, 0.00, 0.80]},
            }, "Let me triangulate object A."),
            _mk(2, "locate", {"method": "project", "points_xyz": [[0.50, 0.50, 0.80]]}, {
                "call_ok": True, "method": "project", "snapshot_id": "s1", "state_version": 0,
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
            }, "Let me measure the drop slot inside the compartment."),
            _mk(3, "move", {"position": [0.50, 0.50, 0.90]}, {
                "call_ok": True, "snapshot_id": "s2", "state_version": 0,
            }, "Object B drop slot confirmed at [0.500,0.500,0.800] m."),
            _mk(4, "move", {"position": [0.00, 0.00, 0.82]}, {
                "call_ok": True, "snapshot_id": "s3", "state_version": 0,
            }, "Now let me descend 2 cm above the table."),
        ]
        t_la, _ = render_structured_facts(blocks_lookahead)
        anchor_la = t_la.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        # Object A's triangulate anchor must NOT steal Object B's note across the distant project.
        self.assertNotIn('[0.000,0.000,0.800] note="Object B', anchor_la)
        self.assertNotIn("Let me measure the drop slot inside the compartment", t_la)
        self.assertNotIn("Now let me descend 2 cm above the table", t_la)

        # P2.1 + P2.2: max_steps WITH cause_hint=joint_limit_pinned is treated as a hard failure
        # (both Section 4 priority and Section 5 recovery milestone), and pure pre-grasp intent
        # chatter on r+1 is filtered while r1 recovery must not jump over r2 grasp to steal r3.
        blocks_rec = [
            _mk(1, "move", {"position": [0.1, 0.1, 0.9]}, {
                "call_ok": True, "snapshot_id": "s1", "state_version": 0,
                "feedback": {
                    "stop_reason": "max_steps",
                    "stop_evidence": {"failures": [{"arm": "arm", "cause_hint": "joint_limit_pinned", "joint_limit_margin_rad": 0.01}]},
                },
            }, "Approaching knob."),
            _mk(2, "grasp", {"arm": "arm"}, {
                "call_ok": True, "snapshot_id": "s2", "state_version": 1,
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            }, "Closing gripper now."),
            _mk(3, "move", {"position": [0.1, 0.1, 0.95]}, {
                "call_ok": True, "snapshot_id": "s3", "state_version": 2,
                "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            }, "Knob gripped cleanly and lifted."),
            _mk(4, "move", {"position": [0.2, 0.1, 0.95]}, {
                "call_ok": True, "snapshot_id": "s4", "state_version": 2,
                "feedback": {
                    "stop_reason": "max_steps",
                    "stop_evidence": {"failures": [{"arm": "arm", "cause_hint": "joint_limit_pinned", "joint_limit_margin_rad": 0.01}]},
                },
            }, "Now let me rotate toward goal."),
            _mk(5, "move", {"position": [0.15, 0.1, 1.0]}, {
                "call_ok": True, "snapshot_id": "s5", "state_version": 2,
                "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            }, "Joint limit pinned at r4; retreated upward to clear wrist."),
        ]
        t_rec, _ = render_structured_facts(blocks_rec)
        sec5_rec = t_rec[t_rec.index("[5. Recent Archived Agent Notes"):]
        self.assertIn("MAX_STEPS", t_rec)
        self.assertIn("joint_limit_pinned", t_rec)
        self.assertIn("r3 (grasp): Knob gripped cleanly and lifted.", sec5_rec)
        self.assertIn("r5 (recovery): Joint limit pinned at r4; retreated upward to clear wrist.", sec5_rec)
        # Pure pre-grasp intent on r2 is rejected, and r1 recovery does not jump over r2 grasp.
        self.assertNotIn("r2 (recovery):", sec5_rec)
        self.assertNotIn("r3 (recovery):", sec5_rec)

        # P0.1: When all locate notes are already verbatim in Section 2, Section 5 must NOT
        # re-insert an inlined locate note and evict a unique non-inlined grasp/release note.
        blocks_p0 = [
            _mk(1, "locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "snapshot_id": "s1", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.10, 0.20, 0.80]},
            }, "Locating kettle."),
            _mk(2, "move", {"position": [0.10, 0.20, 0.90]}, {
                "call_ok": True, "snapshot_id": "s2", "state_version": 0,
            }, "Kettle confirmed at [0.100,0.200,0.800] m."),
            _mk(3, "grasp", {"arm": "arm"}, {"call_ok": True, "state_version": 1, "feedback": {"action": "grasp"}}, "Closing 1."),
            _mk(4, "move", {}, {"call_ok": True, "state_version": 1}, "Lifting to verify grasp 1."),
            _mk(5, "move", {}, {"call_ok": True, "state_version": 1}, "Grasp 1 confirmed."),
            _mk(6, "release", {"arm": "arm"}, {"call_ok": True, "state_version": 2, "feedback": {"action": "release"}}, "Releasing 1."),
            _mk(7, "move", {}, {"call_ok": True, "state_version": 2}, "Release 1 confirmed."),
            _mk(8, "grasp", {"arm": "arm"}, {"call_ok": True, "state_version": 3, "feedback": {"action": "grasp"}}, "Closing 2."),
            _mk(9, "move", {}, {"call_ok": True, "state_version": 3}, "Lifting to verify grasp 2."),
            _mk(10, "move", {}, {"call_ok": True, "state_version": 3}, "Grasp 2 confirmed."),
            _mk(11, "release", {"arm": "arm"}, {"call_ok": True, "state_version": 4, "feedback": {"action": "release"}}, "Releasing 2."),
            _mk(12, "move", {}, {"call_ok": True, "state_version": 4}, "Release 2 confirmed."),
            _mk(13, "grasp", {"arm": "arm"}, {"call_ok": True, "state_version": 5, "feedback": {"action": "grasp"}}, "Closing 3."),
            _mk(14, "move", {}, {"call_ok": True, "state_version": 5}, "Grasp 3 confirmed."),
        ]
        t_p0, _ = render_structured_facts(blocks_p0)
        sec2_p0 = t_p0.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        sec5_p0 = t_p0[t_p0.index("[5. Recent Archived Agent Notes"):]
        self.assertIn('note="Kettle confirmed at [0.100,0.200,0.800] m."', sec2_p0)
        self.assertNotIn("r2 (locate):", sec5_p0)
        self.assertIn("r5 (grasp): Grasp 1 confirmed.", sec5_p0)
        self.assertIn("r14 (grasp): Grasp 3 confirmed.", sec5_p0)

    def test_structured_facts_option_a_part2_structural_fixes(self) -> None:
        def _mk(rnum: int, calls: list[tuple[str, dict, dict]], note: str | None = None) -> Any:
            items: list[dict] = []
            if note is not None:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": note}],
                })
            for idx, (tool, args, payload) in enumerate(calls, 1):
                cid = f"call_{rnum}_{idx}"
                items.extend([
                    {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                    {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
                ])
            return extract_round(items, rnum)

        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"

        # 1. P0-2 + P1-3 + P2-3: Empty-gripper release right after empty grasp (both reached and
        #    legacy RoboTwin empty floor grip=0.182) must NOT invalidate spatial anchors, and
        #    Section 1 must suppress misleading (cmd=0.00) on empty-floor grippers while keeping
        #    (cmd=0.00) when holding an object (grip=0.52).
        blocks_empty_rel = [
            _mk(1, [("ground_target", {"target_description": "green block"}, {
                "status": "ok", "image_state_version": 0, "target_description": "green block",
                "point_3d": [0.10, 0.00, 0.80],
            })]),
            _mk(2, [("grasp", {"arm": "left"}, {
                "call_ok": True,
                "state": {
                    "state_version": 1,
                    "arms": {
                        "left": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.182, "gripper_command": 0.0},
                        "right": {"control_pose": {"position": [0.30, 0.00, 0.80]}, "gripper": 0.520, "gripper_command": 0.0},
                    },
                },
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"left": {"opening_status": "stalled"}}},
            })]),
            _mk(3, [("release", {"arm": "left"}, {
                "call_ok": True,
                "state": {
                    "state_version": 2,
                    "arms": {
                        "left": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.182, "gripper_command": 0.0},
                        "right": {"control_pose": {"position": [0.30, 0.00, 0.80]}, "gripper": 0.520, "gripper_command": 0.0},
                    },
                },
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"left": {"opening_status": "reached"}}},
            })]),
            # Round 4 move (no opening_status) to inspect Section 1 Cutoff cmd rendering
            _mk(4, [("move", {"arm": "left", "position": [0.10, 0.00, 0.88]}, {
                "call_ok": True,
                "state": {
                    "state_version": 2,
                    "arms": {
                        "left": {"control_pose": {"position": [0.10, 0.00, 0.88]}, "gripper": 0.182, "gripper_command": 0.0},
                        "right": {"control_pose": {"position": [0.30, 0.00, 0.80]}, "gripper": 0.520, "gripper_command": 0.0},
                    },
                },
                "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            })]),
        ]
        t_er, _ = render_structured_facts(blocks_empty_rel)
        sec1_er = t_er.split("[1. Robot State Snapshot]")[1].split("[2. Spatial Anchors")[0]
        self.assertIn('(sv=0, FRESH): [0.100,0.000,0.800] "green block"', t_er)
        self.assertIn("r2.1 grasp(left=stalled[EMPTY]@[0.100,0.000,0.800])", t_er)
        self.assertIn("EMPTY_GRASP x1 on left", t_er)
        self.assertIn("left pos=[0.100,0.000,0.880] grip=0.182;", sec1_er)
        self.assertNotIn("grip=0.182(cmd=0.00)", sec1_er)
        self.assertIn("right pos=[0.300,0.000,0.800] grip=0.520(cmd=0.00)", sec1_er)

        # 2. P1-1 + P1-3: Multi-point diagnostic project (>6cm apart) must NOT promote an older
        #    MAY_HAVE_MOVED formal anchor back to FRESH, and Section 2 single-owner note budget
        #    must NEVER duplicate the same note across two anchors.
        blocks_diag = [
            _mk(1, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.10, 0.00, 0.80]},
            })]),
            _mk(2, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.55}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })]),
            # Multi-point diagnostic project: 1 point matches [0.10,0,0.80], 2nd is 30cm away -> MUST NOT promote to FRESH!
            _mk(3, [("locate", {"method": "project", "points_xyz": [[0.10, 0.00, 0.80], [0.40, 0.00, 0.80]]}, {
                "call_ok": True, "method": "project", "state_version": 2,
                "points_xyz": [[0.10, 0.00, 0.80], [0.40, 0.00, 0.80]],
                "projections": {"agentview": [
                    {"id": 1, "in_front": True, "in_bounds": True},
                    {"id": 2, "in_front": True, "in_bounds": True},
                ]},
            })]),
        ]
        t_diag, _ = render_structured_facts(blocks_diag)
        sec2_diag = t_diag.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn("(sv=0, MAY_HAVE_MOVED<grasp@sv1>): [0.100,0.000,0.800]", sec2_diag)
        self.assertNotIn("verified by r3.1 project", sec2_diag)

        # Single-owner note budget in Section 2: two close anchors in r2 sharing r3 note -> note appears ONLY ONCE.
        blocks_single_owner = [
            _mk(2, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "points": [
                    {"geometry": {"valid": True, "point_xyz": [0.10, 0.00, 0.80]}},
                    {"geometry": {"valid": True, "point_xyz": [0.14, 0.00, 0.80]}},
                ],
            })]),
            _mk(3, [("move", {}, {"call_ok": True, "state_version": 0})], "Bowl rim confirmed at [0.12,0.00,0.80]."),
        ]
        t_so, _ = render_structured_facts(blocks_single_owner)
        sec2_so = t_so.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertEqual(sec2_so.count("Bowl rim confirmed at [0.12,0.00,0.80]."), 1)

        # 3. P0-3 + P2-3: Section 5 grasp[EMPTY] preserves r+1 failure diagnosis (no +2 jump),
        #    grasp never falls back to pre-action rnum, f1 never jumps onto primary_milestone_round,
        #    locate never steals an immediately following grasp round's pre-action note, and
        #    pure-intent "Releasing..." / "Now a..." notes are filtered out.
        blocks_p03 = [
            _mk(1, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.10, 0.00, 0.80]},
            })]),
            _mk(2, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.02}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            })], "Pre-grasp note on r2 should not be stolen by r1 locate or r2 grasp."),
            _mk(3, [("move", {}, {"call_ok": True, "state_version": 1, "feedback": {"stop_reason": "pose_reached"}})],
                "Empty grasp detected: jaws missed 2 cm to the right."),
            _mk(4, [("move", {}, {"call_ok": True, "state_version": 1, "feedback": {"stop_reason": "pose_reached"}})],
                "Now a quick shift left to retry."),
            _mk(5, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.10, 0.02, 0.80]}, "gripper": 0.55}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], "Grasp 2 pre-action chatter only."),
            _mk(6, [("move", {}, {"call_ok": True, "state_version": 3, "feedback": {"stop_reason": "pose_reached"}})],
                "Lift test confirmed mug held at z=0.88."),
            _mk(7, [("release", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 4, "arms": {"arm": {"control_pose": {"position": [0.30, 0.00, 0.82]}, "gripper": 0.99}}},
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            })], "Releasing the mug above the tray."),
            # Standalone grasp at r8 with ONLY pre-action note and no r9 -> must NOT fall back to r8!
            _mk(8, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 5, "arms": {"arm": {"control_pose": {"position": [0.20, 0.00, 0.80]}, "gripper": 0.01}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            })], "Target gripped securely at r8 pre-action."),
        ]
        t_p03, _ = render_structured_facts(blocks_p03)
        sec5_p03 = t_p03[t_p03.index(sec5_header):]
        self.assertIn("- r3 (grasp): Empty grasp detected: jaws missed 2 cm to the right.", sec5_p03)
        self.assertIn("- r6 (grasp): Lift test confirmed mug held at z=0.88.", sec5_p03)
        self.assertNotIn("- r2 (locate):", sec5_p03)
        self.assertNotIn("- r2 (grasp):", sec5_p03)
        self.assertNotIn("- r7 (grasp):", sec5_p03)
        self.assertNotIn("- r8 (grasp):", sec5_p03)
        self.assertNotIn("Releasing the mug above the tray.", sec5_p03)
        self.assertNotIn("Now a quick shift left to retry.", sec5_p03)

        # 4. P1-1: Section 5 must NOT backfill verbatim or near-complete (<=220 chars) Section 2 notes;
        #    when every matched note is already covered in Section 2, Section 5 is omitted cleanly.
        near_complete_200 = (
            "Soup can confirmed at [0.120,-0.080,0.815] m with clean top-down clearance; "
            "rim diameter 0.075 m, neighboring box sits 0.14 m toward +x; moving above soup can for vertical grasp now."
        )
        self.assertGreater(len(near_complete_200), 180)
        self.assertLessEqual(len(near_complete_200), 220)
        blocks_no_backfill = [
            _mk(1, [("locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.12, -0.08, 0.815]},
            })]),
            _mk(2, [("move", {}, {"call_ok": True, "state_version": 0})], near_complete_200),
        ]
        t_nb, _ = render_structured_facts(blocks_no_backfill)
        self.assertIn("Soup can confirmed at [0.120,-0.080,0.815] m", t_nb)
        self.assertNotIn(sec5_header, t_nb)

        # 5. P1-2: Section 4 Alert full template preservation, word-boundary truncation, (x2) dedup,
        #    and RoboTwin joint_margin=7.96rad suppression vs <0.25rad / joint_limit_pinned preservation.
        template_msg = (
            "Repeated motion failure on right arm near workspace edge; stop pushing into the obstacle "
            "and retreat upward by at least 12 cm before re-planning a clear transit trajectory."
        )
        self.assertGreater(len(template_msg), 120)
        self.assertLessEqual(len(template_msg), 200)
        overlong_msg = (
            "Very detailed multi-clause motion alert explaining obstacle clearance and wrist rotation "
            "constraints across the cabinet door frame so we verify truncation lands strictly on a clean "
            "word boundary without splitting supercalifragilistic."
        )
        self.assertGreater(len(overlong_msg), 200)
        blocks_sec4 = [
            _mk(1, [("move", {"targets": [{"arm": "right", "position": [0.2, 0.1, 0.9]}]}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"right": {"pose": [0.2, 0.1, 0.9, 0, 0, 0]}}},
                "feedback": {
                    "stop_reason": "stalled",
                    "arms": {"right": {"pose_reached": False}},
                    "stop_evidence": {"failures": [{"arm": "right", "cause_hint": "external_collision", "joint_limit_margin_rad": 7.96}]},
                    "working_state_alert": {"kind": "repeated_motion_failure", "arm": "right", "guidance": template_msg},
                },
            })]),
            _mk(2, [("move", {"targets": [{"arm": "right", "position": [0.2, 0.1, 0.9]}]}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"right": {"pose": [0.2, 0.1, 0.9, 0, 0, 0]}}},
                "feedback": {
                    "stop_reason": "stalled",
                    "arms": {"right": {"pose_reached": False}},
                    "stop_evidence": {"failures": [{"arm": "right", "cause_hint": "external_collision", "joint_limit_margin_rad": 7.96}]},
                    "working_state_alert": {"kind": "repeated_motion_failure", "arm": "right", "guidance": template_msg},
                },
            })]),
            _mk(3, [("move", {"targets": [{"arm": "left", "position": [-0.2, 0.1, 0.9]}]}, {
                "call_ok": True,
                "state": {"state_version": 2, "arms": {"left": {"pose": [-0.2, 0.1, 0.9, 0, 0, 0]}}},
                "feedback": {
                    "stop_reason": "stalled",
                    "arms": {"left": {"pose_reached": False}},
                    "stop_evidence": {"failures": [{"arm": "left", "cause_hint": "joint_limit_pinned", "joint_limit_margin_rad": 0.015}]},
                    "working_state_alert": {"kind": "oscillating_motion", "arm": "left", "guidance": overlong_msg},
                },
            })]),
        ]
        t_s4, _ = render_structured_facts(blocks_sec4)
        self.assertIn(f"- Alert: r2.1 repeated_motion_failure(right): {template_msg} (x2)", t_s4)
        self.assertNotIn("r1.1 repeated_motion_failure(right)", t_s4)
        self.assertIn("joint_margin=0.015rad", t_s4)
        self.assertNotIn("joint_margin=7.96rad", t_s4)
        # Word-boundary truncation must not split "supercalifragilistic" mid-word
        osc_line = [ln for ln in t_s4.splitlines() if "oscillating_motion(left)" in ln][0]
        self.assertTrue(osc_line.endswith("..."))
        self.assertNotIn("supercal", osc_line)

        # 6. P2-1: Section 3 pins up to 4 most-recent earlier effective non-empty grasp/release
        #    milestones beyond the 16-call window, while excluding earlier empty grasps/releases.
        blocks_sec3 = [
            # Earlier empty grasp + empty release (r1, r2) -> must NOT be pinned!
            _mk(1, [("grasp", {"arm": "arm"}, {
                "call_ok": True, "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.1, 0.0, 0.8]}, "gripper": 0.01}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            })]),
            _mk(2, [("release", {"arm": "arm"}, {
                "call_ok": True, "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.1, 0.0, 0.8]}, "gripper": 0.99}}},
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            })]),
            # Earlier effective Object 1 grasp + release (r3, r4) -> MUST be pinned!
            _mk(3, [("grasp", {"arm": "arm"}, {
                "call_ok": True, "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [0.1, 0.0, 0.8]}, "gripper": 0.55}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })]),
            _mk(4, [("release", {"arm": "arm"}, {
                "call_ok": True, "state": {"state_version": 4, "arms": {"arm": {"control_pose": {"position": [0.3, 0.0, 0.8]}, "gripper": 0.99}}},
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            })]),
        ]
        for r in range(5, 23):
            blocks_sec3.append(_mk(r, [("move", {"arm": "arm", "position": [0.01 * r, 0.0, 0.9]}, {
                "call_ok": True,
                "state": {"state_version": 4, "arms": {"arm": {"control_pose": {"position": [0.01 * r, 0.0, 0.9]}}}},
                "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            })]))
        t_s3, _ = render_structured_facts(blocks_sec3)
        sec3_lines = t_s3.split("[3. Physical Action Milestones")[1].split("[4. Failure / Taboo Ledger")[0]
        self.assertNotIn("r1.1 grasp", sec3_lines)
        self.assertNotIn("r2.1 release", sec3_lines)
        self.assertIn("r3.1 grasp(arm=stalled@[0.100,0.000,0.800])", sec3_lines)
        self.assertIn("r4.1 release(arm=reached@[0.300,0.000,0.800])", sec3_lines)
        self.assertLess(sec3_lines.index("r3.1 grasp"), sec3_lines.index("r4.1 release"))
        self.assertLess(sec3_lines.index("r4.1 release"), sec3_lines.index("r7.1 move"))

        # 7. P2-2: Pure project workflow attaches r+1 note to single-target project anchor in
        #    Section 2, while skipping multi-point diagnostic project (>6cm) and grasp rounds.
        blocks_proj_only = [
            _mk(1, [("locate", {"method": "project", "points_xyz": [[0.20, 0.10, 0.80]]}, {
                "call_ok": True, "method": "project", "state_version": 0,
                "points_xyz": [[0.20, 0.10, 0.80]],
                "projections": {"agentview": [{"id": 1, "in_front": True, "in_bounds": True}]},
            })]),
            _mk(2, [("move", {}, {"call_ok": True, "state_version": 0})], "Red block center verified at [0.20, 0.10, 0.80]."),
            _mk(3, [("locate", {"method": "project", "points_xyz": [[-0.20, 0.00, 0.80], [0.50, 0.00, 0.80]]}, {
                "call_ok": True, "method": "project", "state_version": 0,
                "points_xyz": [[-0.20, 0.00, 0.80], [0.50, 0.00, 0.80]],
                "projections": {"agentview": [
                    {"id": 1, "in_front": True, "in_bounds": True},
                    {"id": 2, "in_front": True, "in_bounds": True},
                ]},
            })]),
            _mk(4, [("move", {}, {"call_ok": True, "state_version": 0})], "Diagnostic grid across left and right zones."),
        ]
        t_po, _ = render_structured_facts(blocks_proj_only)
        sec2_po = t_po.split("[2. Spatial Anchors")[1].split("[3. Physical Action")[0]
        self.assertIn('[0.200,0.100,0.800] in_bounds note="Red block center verified at [0.20, 0.10, 0.80]."', sec2_po)
        self.assertNotIn("Diagnostic grid across left and right zones.", sec2_po)

    def test_section5_note_alignment_consecutive_milestones_and_r2_before_r3(self) -> None:
        def _mk(rnum: int, calls: list[tuple[str, dict, dict]], note: str | None = None) -> Any:
            items: list[dict] = []
            if note is not None:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": note}],
                })
            for idx, (tool, args, payload) in enumerate(calls, 1):
                cid = f"call_{rnum}_{idx}"
                items.extend([
                    {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                    {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
                ])
            return extract_round(items, rnum)

        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"

        # 1. grasp -> move(lift) -> locate(container) keeps r+2 confirmation note, and locate keeps its r+1 note;
        #    release -> capture_scene -> submit_subtask keeps r+2 confirmation note.
        blocks_consec = [
            _mk(5, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.45}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], "Closing gripper on mug."),
            _mk(6, [("move", {"position": [0.10, 0.00, 0.92]}, {
                "call_ok": True,
                "state": {"state_version": 2, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.92]}}}},
                "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            })], "Gripper stalled; performing test lift."),
            _mk(7, [("locate", {"method": "epipolar"}, {
                "call_ok": True, "method": "epipolar", "state_version": 2,
            })], "Grasp confirmed after test lift; now locating target container."),
            _mk(8, [("release", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 3, "arms": {"arm": {"control_pose": {"position": [0.30, 0.10, 0.84]}, "gripper": 0.99}}},
                "feedback": {"action": "release", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "reached"}}},
            })], "Container confirmed via epipolar at [0.300,0.100,0.840]; releasing mug."),
            _mk(9, [("capture_scene", {}, {"call_ok": True, "state_version": 3})], "Capturing scene to inspect placement."),
            _mk(10, [("submit_subtask", {}, {
                "call_ok": True, "state_version": 4, "feedback": {"stop_reason": "subtask_advanced"},
            })], "Mug confirmed seated inside container; submitting subtask."),
            _mk(11, [("capture_scene", {}, {"call_ok": True, "state_version": 4})], "Subtask 1 done."),
        ]
        t_c, _ = render_structured_facts(blocks_consec)
        sec5_c = t_c[t_c.index(sec5_header):]
        self.assertIn("- r7 (grasp): Grasp confirmed after test lift; now locating target container.", sec5_c)
        self.assertIn("- r8 (locate): Container confirmed via epipolar at [0.300,0.100,0.840]; releasing mug.", sec5_c)
        self.assertIn("- r10 (release): Mug confirmed seated inside container; submitting subtask.", sec5_c)
        self.assertIn("- r11 (subtask): Subtask 1 done.", sec5_c)

        # 2. grasp -> move(lift) -> move(carry, note="Grasp confirmed...") -> move(lower, note="Lowering...")
        #    MUST pick r+2 (r7) instead of jumping to r+3 (r8) and dropping r7.
        blocks_r2_first = [
            _mk(5, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.45}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], "Closing gripper."),
            _mk(6, [("move", {"position": [0.10, 0.00, 0.90]}, {
                "call_ok": True, "state_version": 2, "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            })], "Testing lift."),
            _mk(7, [("move", {"position": [0.25, 0.05, 0.92]}, {
                "call_ok": True, "state_version": 3, "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            })], "Grasp confirmed, carrying bowl toward tray."),
            _mk(8, [("move", {"position": [0.25, 0.05, 0.84]}, {
                "call_ok": True, "state_version": 4, "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            })], "Lowering toward tray."),
        ]
        t_r2, _ = render_structured_facts(blocks_r2_first)
        sec5_r2 = t_r2[t_r2.index(sec5_header):]
        self.assertIn("- r7 (grasp): Grasp confirmed, carrying bowl toward tray.", sec5_r2)
        self.assertNotIn("- r8 (grasp):", sec5_r2)

        # 3. grasp -> move(lift) -> move(lift2, None or pure-intent) -> move(carry, note="Grasp confirmed...")
        #    STILL falls back cleanly to r+3 (r8).
        for r7_note in (None, "Now let me lift a bit higher."):
            blocks_r3_fallback = [
                _mk(5, [("grasp", {"arm": "arm"}, {
                    "call_ok": True,
                    "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.10, 0.00, 0.80]}, "gripper": 0.45}}},
                    "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
                })], "Closing gripper."),
                _mk(6, [("move", {"position": [0.10, 0.00, 0.88]}, {
                    "call_ok": True, "state_version": 2, "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                })], "Testing lift."),
                _mk(7, [("move", {"position": [0.10, 0.00, 0.96]}, {
                    "call_ok": True, "state_version": 3, "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                })], r7_note),
                _mk(8, [("move", {"position": [0.25, 0.05, 0.96]}, {
                    "call_ok": True, "state_version": 4, "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
                })], "Grasp confirmed after second lift; carrying bowl."),
            ]
            t_r3, _ = render_structured_facts(blocks_r3_fallback)
            sec5_r3 = t_r3[t_r3.index(sec5_header):]
            self.assertIn("- r8 (grasp): Grasp confirmed after second lift; carrying bowl.", sec5_r3)

        # 4. locate -> grasp keeps r+1 confirmation note (non-inlined epipolar / multi-anchor locate).
        blocks_loc_grasp = [
            _mk(6, [("locate", {"method": "epipolar"}, {
                "call_ok": True, "method": "epipolar", "state_version": 0,
            })], "Let me check epipolar line."),
            _mk(7, [("grasp", {"arm": "arm"}, {
                "call_ok": True,
                "state": {"state_version": 1, "arms": {"arm": {"control_pose": {"position": [0.12, -0.04, 0.81]}, "gripper": 0.50}}},
                "feedback": {"action": "grasp", "stop_reason": "gripper_settled", "arms": {"arm": {"opening_status": "stalled"}}},
            })], "Confirmed handle at [0.120,-0.040,0.810]; grasping now."),
            _mk(8, [("move", {"position": [0.12, -0.04, 0.90]}, {
                "call_ok": True, "state_version": 2, "feedback": {"stop_reason": "pose_reached", "pose_reached": True},
            })], "Handle grasped securely and lifted."),
        ]
        t_lg, _ = render_structured_facts(blocks_loc_grasp)
        sec5_lg = t_lg[t_lg.index(sec5_header):]
        self.assertIn("- r7 (locate): Confirmed handle at [0.120,-0.040,0.810]; grasping now.", sec5_lg)
        self.assertIn("- r8 (grasp): Handle grasped securely and lifted.", sec5_lg)

    def test_plain_text_error_detection_avoids_prose_false_positives_and_catches_real_errors(self) -> None:
        def _extract_plain(tool: str, text: str, rnum: int = 1) -> dict[str, Any]:
            ev = extract_round(
                [
                    {"type": "function_call", "call_id": f"c_{rnum}", "name": f"mcp__pi_rua__{tool}", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": f"c_{rnum}", "output": [{"type": "input_text", "text": text}]},
                ],
                rnum,
            )
            return ev.records[0].domain_payload

        # Benign list_skills / read_skill / plain-text prose mentioning "failed grasp" or "error recovery"
        # must NOT be flagged as call_ok=False.
        for tool, benign_text in (
            ("list_skills", "Available skills:\n- grasp-recovery: recover from a failed grasp\n- error-handling: error recovery guide"),
            ("read_skill", "# Recovery\nIf a failed grasp happens, follow error recovery.\nInvalid argument example in docs."),
            ("describe_scene", "Notes: previous failed grasp near bowl rim; use error recovery strategy."),
            ("view_env_state", "Calibration summary: no error detected; avoid invalid poses near table edge."),
        ):
            rec = _extract_plain(tool, benign_text)
            self.assertTrue(rec["call_ok"], f"False positive error on {tool}: {benign_text!r}")
            self.assertIsNone(rec["error"], f"Unexpected error text on {tool}: {rec['error']!r}")

        # Real plain-text errors MUST still be flagged as call_ok=False with compact error text.
        for tool, err_text in (
            ("move", "Error: target pose exceeds workspace limits"),
            ("grasp", "Tool call failed: simulator timed out waiting for step reply"),
            ("locate", "Invalid argument 'pixels': expected list of [u, v] pairs"),
            ("move", "Traceback (most recent call last):\n  File 'x.py', line 1\nValueError: bad quaternion"),
            ("move", "MCP error -32602: Invalid params"),
            ("move", "Request rejected: arm calibration missing"),
            ("list_skills", "Error: skill index unavailable"),
            ("read_skill", "unsupported call: read_skill"),
        ):
            rec = _extract_plain(tool, err_text)
            self.assertFalse(rec["call_ok"], f"Missed real plain-text error on {tool}: {err_text!r}")
            self.assertIsNotNone(rec["error"], f"Missing error text on {tool}: {err_text!r}")

    def test_section5_uncapped_retention_dedup_and_12k_safety_fuse(self) -> None:
        """Section 5 keeps all non-duplicate milestone/fact notes (no 5-slot cap)
        while preserving Head-Pin & Section 2 dedup, and enforces the 12k-char
        safety fuse cleanly on extreme overflow without shrinking recent notes."""
        def _mk(rnum: int, tool: str, args: dict, payload: dict, note: str | None) -> Any:
            cid = f"call_fuse_{rnum}"
            items: list[dict] = []
            if note is not None:
                items.append({
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": note}],
                })
            items.extend([
                {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": json.dumps(args), "call_id": cid},
                {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps(payload)}]},
            ])
            return extract_round(items, rnum)

        # Case 1: 12 unique milestone + measured-fact notes (> old 5-slot cap),
        # plus r1 pinned in Head (skip_note_rounds={1}) and r2 inlined in Section 2.
        blocks: list[Any] = [
            _mk(1, "crop_zoom", {}, {"call_ok": True, "state_version": 0},
                "Head-pinned crop observation of red mug at [0.10, -0.20, 0.80]."),
            _mk(2, "locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.20, -0.10, 0.82]},
            }, "Short inline note covered in Sec2."),
        ]
        # Note for r2 arrives on r3 (post-result alignment) so r3 is inlined in Sec2.
        blocks.append(
            _mk(3, "move", {}, {"call_ok": True, "state_version": 0},
                "Anchor confirmed at [0.20, -0.10, 0.82] in Sec2."),
        )
        # Rounds 4..15: 12 distinct measured-fact & milestone rounds (> old 5-slot cap)
        # including >350 char notes that previously got truncated at 220/320 chars.
        long_detail = "Measured clearance delta=0.015m after test lift; " + ("jaw alignment verified ok; " * 13)
        self.assertGreater(len(long_detail), 350)
        self.assertLess(len(long_detail), 550)
        for idx in range(12):
            rnum = 4 + idx
            if idx < 4:
                tool = "move"
                payload = {"call_ok": True, "state_version": rnum}
                note = f"Fact {idx:02d}: measured ee z=0.9{idx}0m, no collision detected."
            elif idx % 2 == 0:
                tool = "grasp"
                payload = {"call_ok": True, "state_version": rnum, "feedback": {"action": "grasp"}}
                note = f"Milestone {idx:02d}: {long_detail}"
            else:
                tool = "release"
                payload = {"call_ok": True, "state_version": rnum, "feedback": {"action": "release"}}
                note = f"Release {idx:02d}: settled cleanly on pad at z=0.81{idx % 9}."
            blocks.append(_mk(rnum, tool, {}, payload, note))

        text, _ = render_structured_facts(blocks, skip_note_rounds={1})
        sec5_header = "[5. Recent Archived Agent Notes (unverified self-notes; telemetry above is authoritative)]"
        self.assertIn(sec5_header, text)
        sec5 = text[text.index(sec5_header):]
        # Head-Pin dedup (r1) and Section 2 dedup (r3) still hold
        self.assertNotIn("- r1 (", sec5)
        self.assertNotIn("Head-pinned crop observation", sec5)
        self.assertNotIn("- r3 (", sec5)
        # All 12 non-duplicate notes (rounds 4..15) survive with NO 5-slot eviction
        for idx in range(12):
            rnum = 4 + idx
            self.assertIn(f"- r{rnum} (", sec5, f"Expected round {rnum} preserved without 5-slot cap")
        # Notes >350 chars are preserved verbatim (no longer clipped at 220 or 320)
        self.assertIn(long_detail.strip(), sec5)

        # Case 2: Extreme overflow (>12,000 chars across 42 verbose milestone notes + an early locate).
        # Safety fuse must cap total length <= 12,000, drop oldest entries first, preserve
        # the latest locate note, and keep recent notes full-length (up to 600 chars).
        big_blocks: list[Any] = [
            _mk(1, "locate", {"method": "triangulate"}, {
                "call_ok": True, "method": "triangulate", "state_version": 0,
                "geometry": {"valid": True, "point_xyz": [0.11, -0.22, 0.83]},
            }, "Pre-call triangulate."),
            _mk(2, "move", {}, {"call_ok": True, "state_version": 0},
                "Locate confirmed: mug handle at [0.110, -0.220, 0.830] with detailed multi-view verification note "
                + ("extra geometry check passed; " * 10)),
        ]
        # Note: r2 is > _INLINE_NOTE_COVERED_MAX_CHARS (220) so it is NOT marked covered by Sec2.
        for rnum in range(3, 45):
            payload = {"call_ok": True, "state_version": rnum, "feedback": {"action": "grasp"}}
            body = f"Round {rnum:02d} grasp check z=0.812m: " + (f"detail_{rnum:02d} " * 55)
            big_blocks.append(_mk(rnum, "grasp", {}, payload, body))

        big_text, _ = render_structured_facts(big_blocks)
        big_sec5 = big_text[big_text.index(sec5_header):]
        self.assertLessEqual(len(big_sec5), note_filter_mod._MAX_NOTES_SECTION_CHARS)
        # Latest locate note (r2) pinned across safety-fuse eviction
        self.assertIn("- r2 (locate):", big_sec5)
        # Most recent notes kept intact, oldest overflow notes evicted from the front
        self.assertIn("- r44 (grasp):", big_sec5)
        self.assertIn("- r43 (grasp):", big_sec5)
        self.assertNotIn("- r3 (grasp):", big_sec5)
        self.assertNotIn("- r4 (grasp):", big_sec5)
        # Verify recent line was NOT crushed below ~550 chars (unlike the old avail//N shrinker)
        r44_line = next(ln for ln in big_sec5.splitlines() if ln.startswith("- r44 (grasp):"))
        self.assertGreater(len(r44_line), 550)

    def test_audit_fixes_pure_intent_measured_facts_streak_dedup_and_slot3_cutoff(self) -> None:
        # 1. is_pure_intent preserves measured-fact notes starting with pre-action phrasing (Arm 5)
        self.assertFalse(note_filter_mod.is_pure_intent(
            "Now closing right arm on red mug rim at (0.142, -0.085, 0.891) m, head_camera [152, 198]."
        ))
        self.assertFalse(note_filter_mod.is_pure_intent(
            "Releasing left arm on mic shaft at (0.012, -0.105, 0.960) m; right arm opening 0.045 m."
        ))
        self.assertTrue(note_filter_mod.is_pure_intent("Now closing the gripper gently."))

        # 2. Section 3 working_state alert deduplicates (streak=N) so one stalled arm cannot evict another alert
        def _mk_alert(rnum: int, tool: str, alert: dict) -> Any:
            cid = f"call_al_{rnum}"
            return extract_round([
                {"type": "function_call", "name": f"mcp__pi_rua__{tool}", "arguments": "{}", "call_id": cid},
                {"type": "function_call_output", "call_id": cid, "output": [{"type": "input_text", "text": json.dumps({
                    "call_ok": True,
                    "state_version": rnum,
                    "feedback": {"action": tool, "working_state_alert": alert},
                })}]},
            ], rnum)

        blocks = [
            _mk_alert(1, "grasp", {"kind": "repeated_empty_grasp", "arm": "left", "guidance": "Empty grasp on left; re-localize."}),
            _mk_alert(2, "move", {"kind": "repeated_motion_failure", "arm": "right", "guidance": "Stalled repeatedly (streak=2); back off."}),
            _mk_alert(3, "move", {"kind": "repeated_motion_failure", "arm": "right", "guidance": "Stalled repeatedly (streak=3); back off."}),
            _mk_alert(4, "move", {"kind": "repeated_motion_failure", "arm": "right", "guidance": "Stalled repeatedly (streak=4); back off."}),
            _mk_alert(5, "move", {"kind": "repeated_motion_failure", "arm": "right", "guidance": "Stalled repeatedly (streak=5); back off."}),
            _mk_alert(6, "move", {"kind": "repeated_motion_failure", "arm": "right", "guidance": "Stalled repeatedly (streak=6); back off."}),
        ]
        rendered, _ = render_structured_facts(blocks)
        self.assertIn("repeated_empty_grasp(left)", rendered)
        self.assertIn("repeated_motion_failure(right)", rendered)
        self.assertIn("streak=6", rendered)
        self.assertIn("x5", rendered)

        # 3. select_keyframes_v2 slot3 must not steal slot4_overflow cameras from the cutoff call
        from pi_rua.embodied.manipulation.memory import select_keyframes_v2

        def _img(tag: str) -> dict:
            b64 = base64.b64encode(tag.encode("utf-8")).decode("ascii")
            return {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}

        ev_blocks = [
            extract_round([
                {"type": "function_call", "name": "mcp__pi_rua__capture_scene", "arguments": "{}", "call_id": "c1"},
                {"type": "function_call_output", "call_id": "c1", "output": [
                    {"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s1", "state_version": 0, "cameras": ["head_camera", "left_camera"]})},
                    _img("s1_head"), _img("s1_left"),
                ]},
            ], 1),
            extract_round([
                {"type": "function_call", "name": "mcp__pi_rua__capture_scene", "arguments": "{}", "call_id": "c2"},
                {"type": "function_call_output", "call_id": "c2", "output": [
                    {"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s2", "state_version": 1, "cameras": ["front_camera", "head_camera", "left_camera", "right_camera"]})},
                    _img("s2_front"), _img("s2_head"), _img("s2_left"), _img("s2_right"),
                ]},
            ], 2),
        ]
        sel = select_keyframes_v2(ev_blocks, preserve_initial_frame=True, max_keyframes=6)
        cutoff_slots = [(sf.label["camera"], sf.slot) for sf in sel if sf.label["id"] == "r2.1"]
        self.assertEqual(len(cutoff_slots), 4)
        self.assertTrue(all(slot == "cutoff" for _, slot in cutoff_slots), f"Expected all cutoff frames labeled cutoff, got {cutoff_slots}")

    def test_post_merge_audit_calibrated_grasp_opening_stalled_empty_guard_and_malformed_payload(self) -> None:
        """Regressions for H1 (grasp opening_stalled exemption), M2 (no-exec EMPTY_GRASP guard), and L4."""
        # 1. Calibrated grasp stopping with opening_stalled (non-empty) must NOT enter Failure/Taboo Ledger
        #    and must NOT mark the subsequent lift move as a recovery milestone.
        r1_items = _make_round(
            1,
            "grasp",
            {"arm": "left"},
            {
                "call_ok": True,
                "state": {
                    "state_version": 1,
                    "arms": {"left": {"control_pose": {"position": [0.1, 0.2, 0.8]}, "gripper": 0.45}},
                },
                "feedback": {
                    "action": "grasp",
                    "stop_reason": "opening_stalled",
                    "steps_executed": 10,
                    "arms": {"left": {"opening_status": "stalled", "measured_opening_m": 0.042}},
                },
            },
        ) + [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Confirmed cube gripped cleanly at 42 mm."}]}]
        r1 = extract_round(r1_items, 1)
        r2_items = _make_round(
            2,
            "move",
            {"targets": [{"arm": "left", "position": [0.1, 0.2, 0.95]}]},
            {
                "call_ok": True,
                "state": {
                    "state_version": 2,
                    "arms": {"left": {"control_pose": {"position": [0.1, 0.2, 0.95]}, "gripper": 0.45}},
                },
                "feedback": {
                    "action": "move",
                    "stop_reason": "pose_reached",
                    "pose_reached": True,
                    "steps_executed": 12,
                    "arms": {"left": {"pose_reached": True}},
                },
            },
        ) + [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Lifted cube cleanly to z=0.95."}]}]
        r2 = extract_round(r2_items, 2)
        # 2. Release with opening_stalled IS still logged as a failure.
        r3 = extract_round(
            _make_round(
                3,
                "release",
                {"arm": "left"},
                {
                    "call_ok": True,
                    "state": {
                        "state_version": 3,
                        "arms": {"left": {"control_pose": {"position": [0.1, 0.2, 0.95]}, "gripper": 0.45}},
                    },
                    "feedback": {
                        "action": "release",
                        "stop_reason": "opening_stalled",
                        "steps_executed": 10,
                        "arms": {"left": {"opening_status": "stalled", "measured_opening_m": 0.042}},
                    },
                },
            ),
            3,
        )
        # 3. Pre-rejected grasp (no_execution=True, steps_executed=0) with reached/zero gripper
        #    must NOT be tagged [EMPTY] or added to Failure/Taboo Ledger as EMPTY_GRASP.
        r4 = extract_round(
            _make_round(
                4,
                "grasp",
                {"arm": "right"},
                {
                    "call_ok": False,
                    "error": "arm right busy",
                    "state": {
                        "state_version": 3,
                        "arms": {"right": {"control_pose": {"position": [0.2, -0.1, 0.8]}, "gripper": 0.0}},
                    },
                    "feedback": {
                        "action": "grasp",
                        "no_execution": True,
                        "steps_executed": 0,
                        "stop_reason": "",
                        "arms": {"right": {"opening_status": "reached", "measured_opening_m": 0.0}},
                    },
                },
            ),
            4,
        )
        # 4. Malformed image_cameras (string instead of list) must not index by character or crash.
        r5 = extract_round(
            [
                {"type": "function_call", "name": "mcp__pi_rua__capture_scene", "arguments": "{}", "call_id": "c_mal"},
                {
                    "type": "function_call_output",
                    "call_id": "c_mal",
                    "output": [
                        {
                            "type": "input_text",
                            "text": json.dumps({
                                "call_ok": True,
                                "snapshot_id": "s_mal",
                                "state_version": 4,
                                "image_cameras": "not_a_list",
                            }),
                        },
                        _img_part("mal_img"),
                    ],
                },
            ],
            5,
        )
        self.assertEqual(r5.keyframes[0].label["camera"], "0")

        # 1b. Compound round with calibrated grasp (opening_stalled) + capture_scene keeps capture_scene boundary (evidence.py H1)
        r_compound = extract_round(
            [
                {"type": "function_call", "name": "mcp__pi_rua__grasp", "arguments": json.dumps({"arm": "left"}), "call_id": "c_cmp_1"},
                {
                    "type": "function_call_output",
                    "call_id": "c_cmp_1",
                    "output": json.dumps({
                        "call_ok": True,
                        "state": {"state_version": 10, "arms": {"left": {"control_pose": {"position": [0.1, 0.2, 0.8]}, "gripper": 0.3}}},
                        "feedback": {"action": "grasp", "stop_reason": "opening_stalled", "arms": {"left": {"opening_status": "stalled", "measured_opening_m": 0.04}}},
                    }),
                },
                {"type": "function_call", "name": "mcp__pi_rua__capture_scene", "arguments": "{}", "call_id": "c_cmp_2"},
                {
                    "type": "function_call_output",
                    "call_id": "c_cmp_2",
                    "output": [
                        {"type": "input_text", "text": json.dumps({"call_ok": True, "snapshot_id": "s_cmp", "state_version": 10})},
                        _img_part("cmp_1"),
                        _img_part("cmp_2"),
                    ],
                },
            ],
            9,
        )
        self.assertEqual(r_compound.boundary_kind, "capture_scene")

        # 1c. Subsequent rounds with factual notes after the calibrated grasp to verify no spurious (recovery) note tag.
        r2_ok_move = extract_round(
            _make_round(
                3,
                "move",
                {"arm": "left", "position": [0.12, 0.2, 0.9]},
                {
                    "call_ok": True,
                    "state": {"state_version": 2, "arms": {"left": {"control_pose": {"position": [0.12, 0.2, 0.9]}, "gripper": 0.3}}},
                    "feedback": {"pose_reached": True},
                },
            )
            + [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Moving bottle toward target tray smoothly."}]}],
            3,
        )
        r3_ok_note = extract_round(
            _make_round(
                4,
                "capture_scene",
                {},
                {"call_ok": True, "snapshot_id": "s_ok", "state_version": 2},
            )
            + [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Target tray is aligned directly under left arm."}]}],
            4,
        )
        card_grasp_only, _ = render_structured_facts([r1, r2, r2_ok_move, r3_ok_note])
        self.assertNotIn("OPENING_STALLED", card_grasp_only)
        self.assertNotIn("(recovery)", card_grasp_only)

        card_full, _ = render_structured_facts([r1, r2, r3, r4])
        self.assertIn("OPENING_STALLED x1 on left", card_full)
        self.assertNotIn("EMPTY_GRASP", card_full)
        self.assertNotIn("[EMPTY]", card_full)
        self.assertIn("CALL_ERROR x1 on right", card_full)


if __name__ == "__main__":
    unittest.main()
