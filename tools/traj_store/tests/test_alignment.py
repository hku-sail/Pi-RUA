"""Phase 1 tests: deterministic three-tier wire-to-internal alignment (P0-2)."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from traj_store.alignment import (
    InternalToolResultSpec,
    WireToolCallSpec,
    align_tool_calls,
)
from traj_store.ingest.pipeline import enrich_aligned_steps_and_observations
from traj_store.media import MediaRegistry


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    return buf.getvalue()


def test_tier1_explicit_id_bridge_disambiguates_identical_calls() -> None:
    # Two identical tool calls with identical args & images; AgentActivity bridge resolves 1:1
    wire = [
        WireToolCallSpec(
            wire_call_id="call_wire_1",
            function_name="mcp__uni_robot_agent__capture_scene",
            arguments={"cameras": ["agentview"]},
            resolved_arguments={"cameras": ["agentview"]},
            output_image_sha256s=("sha_same",),
        ),
        WireToolCallSpec(
            wire_call_id="call_wire_2",
            function_name="mcp__uni_robot_agent__capture_scene",
            arguments={"cameras": ["agentview"]},
            resolved_arguments={"cameras": ["agentview"]},
            output_image_sha256s=("sha_same",),
        ),
    ]
    internal = [
        InternalToolResultSpec(
            internal_call_id="mcp_aaa",
            tool_name="capture_scene",
            arguments={"cameras": ["agentview"]},
            success=True,
            output={"snapshot_id": "snap_1"},
            image_sha256s=("sha_same",),
            snapshot_id="snap_1",
        ),
        InternalToolResultSpec(
            internal_call_id="mcp_bbb",
            tool_name="capture_scene",
            arguments={"cameras": ["agentview"]},
            success=True,
            output={"snapshot_id": "snap_2"},
            image_sha256s=("sha_same",),
            snapshot_id="snap_2",
        ),
    ]
    bridge = {
        "call_wire_1": {"mcp_aaa"},
        "call_wire_2": {"mcp_bbb"},
    }

    outcome = align_tool_calls(wire, internal, activity_bridge=bridge)
    assert outcome.summary.matched == 2
    assert outcome.summary.ambiguous == 0
    assert outcome.summary.unmatched == 0
    assert outcome.records_by_wire_id["call_wire_1"].method == "explicit_id_bridge"
    assert outcome.records_by_wire_id["call_wire_1"].internal_call_id == "mcp_aaa"
    assert outcome.records_by_wire_id["call_wire_2"].internal_call_id == "mcp_bbb"


def test_tier1_direct_same_id_claude_style() -> None:
    wire = [
        WireToolCallSpec(
            wire_call_id="toolu_01ABC",
            function_name="mcp__uni_robot_agent__move",
            arguments={"max_steps": 10},
            resolved_arguments={"max_steps": 10},
        )
    ]
    internal = [
        InternalToolResultSpec(
            internal_call_id="toolu_01ABC",
            tool_name="move",
            arguments={"max_steps": 10},
            success=True,
            output={"success": True},
        )
    ]
    outcome = align_tool_calls(wire, internal)
    assert outcome.summary.matched == 1
    assert outcome.records_by_wire_id["toolu_01ABC"].method == "direct_same_id"
    assert "toolu_01ABC" in outcome.matched_results_by_wire_id


def test_tier2_content_anchor_unique_match_with_snapshot_alias() -> None:
    full_snap = "a" * 64
    aliases = {"s1": full_snap}
    wire = [
        WireToolCallSpec(
            wire_call_id="call_wire_locate",
            function_name="mcp__uni_robot_agent__locate",
            arguments={"snapshot_id": "s1", "pixel": [100, 120]},
            resolved_arguments={"snapshot_id": full_snap, "pixel": [100, 120]},
            output_image_sha256s=("sha_overlay_1",),
            output_snapshot_ids=("s1",),
        )
    ]
    internal = [
        InternalToolResultSpec(
            internal_call_id="mcp_other",
            tool_name="locate",
            arguments={"snapshot_id": "b" * 64, "pixel": [10, 20]},
            success=True,
            output={"snapshot_id": "b" * 64},
            image_sha256s=("sha_overlay_other",),
            snapshot_id="b" * 64,
        ),
        InternalToolResultSpec(
            internal_call_id="mcp_target",
            tool_name="locate",
            arguments={"snapshot_id": full_snap, "pixel": [100, 120]},
            success=True,
            output={"snapshot_id": full_snap},
            image_sha256s=("sha_overlay_1",),
            snapshot_id=full_snap,
        ),
    ]
    outcome = align_tool_calls(wire, internal, alias_to_snapshot=aliases)
    assert outcome.summary.matched == 1
    assert outcome.records_by_wire_id["call_wire_locate"].method == "content_anchor"
    assert outcome.records_by_wire_id["call_wire_locate"].internal_call_id == "mcp_target"


def test_tier2_single_candidate_is_ambiguous_when_other_calls_can_use_it() -> None:
    # Only one call retained its image on the wire. Either text-only call could own that result.
    args = {"max_steps": 1}
    wire = [
        WireToolCallSpec("text_b", "move", args, args),
        WireToolCallSpec("image", "move", args, args, output_image_sha256s=("frame_1",)),
        WireToolCallSpec("text_a", "move", args, args),
    ]
    internal = [
        InternalToolResultSpec("mcp_1", "move", args, True, {}, image_sha256s=("frame_1",)),
        InternalToolResultSpec("mcp_2", "move", args, True, {}, image_sha256s=("frame_2",)),
    ]

    outcome = align_tool_calls(wire, internal)

    record = outcome.records_by_wire_id["image"]
    assert record.status == "ambiguous"
    assert record.internal_call_id is None
    assert record.candidate_internal_call_ids == ["mcp_1"]
    assert record.evidence["reason"] == "competing_wire_calls_for_same_candidate"
    assert record.evidence["competing_wire_ids"] == ["image", "text_a", "text_b"]
    assert outcome.records_by_wire_id["text_a"].candidate_internal_call_ids == ["mcp_1", "mcp_2"]
    assert outcome.summary.ambiguous == 3
    assert outcome.matched_results_by_wire_id == {}


def test_ambiguous_duplicate_calls_without_bridge_never_misassign_calibration_or_physics() -> None:
    # No activity bridge; two identical calls with same name, same args, same image sha256
    blob_bytes = _png_bytes((10, 20, 30))
    reg = MediaRegistry()
    blob = reg.register_bytes(blob_bytes)
    obs1 = reg.add_observation(
        blob_id=blob.blob_id, source_role="tool_output", step_id=3, tool_call_id="wire_1"
    )
    obs2 = reg.add_observation(
        blob_id=blob.blob_id, source_role="tool_output", step_id=4, tool_call_id="wire_2"
    )

    wire = [
        WireToolCallSpec(
            wire_call_id="wire_1",
            function_name="move",
            arguments={"max_steps": 10},
            resolved_arguments={"max_steps": 10},
            output_image_sha256s=(blob.sha256,),
        ),
        WireToolCallSpec(
            wire_call_id="wire_2",
            function_name="move",
            arguments={"max_steps": 10},
            resolved_arguments={"max_steps": 10},
            output_image_sha256s=(blob.sha256,),
        ),
    ]
    fake_cal = {"agentview": {"intrinsic_K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}}
    internal = [
        InternalToolResultSpec(
            internal_call_id="mcp_1",
            tool_name="move",
            arguments={"max_steps": 10},
            success=True,
            output={"camera_calibration": fake_cal},
            image_sha256s=(blob.sha256,),
            physics_step_range=(1, 10),
            physics_steps=[{"i": 1, "ee": [0, 0, 0], "t": 0.05, "f": 0.0}],
        ),
        InternalToolResultSpec(
            internal_call_id="mcp_2",
            tool_name="move",
            arguments={"max_steps": 10},
            success=True,
            output={"camera_calibration": fake_cal},
            image_sha256s=(blob.sha256,),
            physics_step_range=(11, 20),
            physics_steps=[{"i": 11, "ee": [0, 0, 1], "t": 0.55, "f": 0.0}],
        ),
    ]

    outcome = align_tool_calls(wire, internal)
    assert outcome.summary.matched == 0
    assert outcome.summary.ambiguous == 2
    assert outcome.summary.unmatched == 0
    assert outcome.matched_results_by_wire_id == {}
    assert set(outcome.records_by_wire_id["wire_1"].candidate_internal_call_ids) == {"mcp_1", "mcp_2"}

    # Enrich steps and assert NO K/T calibration or physics_steps leak into ambiguous results!
    steps = [
        {
            "step_id": 3,
            "source": "agent",
            "message": "",
            "tool_calls": [{"tool_call_id": "wire_1", "function_name": "move", "arguments": {"max_steps": 10}}],
            "observation": {"results": [{"source_call_id": "wire_1", "content": "ok"}]},
        },
        {
            "step_id": 4,
            "source": "agent",
            "message": "",
            "tool_calls": [{"tool_call_id": "wire_2", "function_name": "move", "arguments": {"max_steps": 10}}],
            "observation": {"results": [{"source_call_id": "wire_2", "content": "ok"}]},
        },
    ]
    enrich_aligned_steps_and_observations(
        steps=steps,
        alignment=outcome,
        media_registry=reg,
        obs_ids_by_call_id={"wire_1": [obs1.obs_id], "wire_2": [obs2.obs_id]},
        alias_to_snapshot={},
        snapshot_to_alias={},
        episode_cal_precision="float64_raw",
    )

    for st in steps:
        tc_extra = st["tool_calls"][0]["extra"]
        assert tc_extra["alignment"]["status"] == "ambiguous"
        assert "physics_step_range" not in tc_extra
        res_extra = st["observation"]["results"][0]["extra"]
        assert res_extra["alignment_status"] == "ambiguous"
        assert "physics_steps" not in res_extra
        assert "robot_state" not in res_extra
    for obs in reg.observations:
        assert obs.calibration_json is None
        assert obs.calibration_precision == "unavailable"


def test_tier1_edge_cases_never_leak_to_tier2_and_handle_duplicates_and_orphans() -> None:
    # 1. Missing bridged transport_call_id MUST stay unmatched (never fall through to Tier 2!)
    wire_a = WireToolCallSpec(
        wire_call_id="wire_A",
        function_name="move",
        arguments={"steps": 5},
        resolved_arguments={"steps": 5},
    )
    unrelated_res = InternalToolResultSpec(
        internal_call_id="mcp_UNRELATED",
        tool_name="move",
        arguments={"steps": 5},
        success=True,
        output={"ok": True},
    )
    out1 = align_tool_calls(
        [wire_a],
        [unrelated_res],
        activity_bridge={"wire_A": {"mcp_MISSING"}},
    )
    assert out1.records_by_wire_id["wire_A"].status == "unmatched"
    assert out1.records_by_wire_id["wire_A"].method == "explicit_id_bridge"
    assert out1.matched_results_by_wire_id == {}

    # 2. Tier 1 contested internal_call_id MUST NOT be stolen by an unbridged Tier 2 call!
    w1 = WireToolCallSpec("w1", "move", {"x": 1}, {"x": 1})
    w2 = WireToolCallSpec("w2", "move", {"x": 1}, {"x": 1})
    w3 = WireToolCallSpec("w3", "move", {"x": 1}, {"x": 1})
    res_contested = InternalToolResultSpec("mcp_1", "move", {"x": 1}, True, {"ok": True})
    out2 = align_tool_calls(
        [w1, w2, w3],
        [res_contested],
        activity_bridge={"w1": {"mcp_1"}, "w2": {"mcp_1"}},
    )
    assert out2.records_by_wire_id["w1"].status == "ambiguous"
    assert out2.records_by_wire_id["w2"].status == "ambiguous"
    assert out2.records_by_wire_id["w3"].status == "unmatched"
    assert out2.matched_results_by_wire_id == {}

    # 3. Duplicate internal_call_id marks bridge/direct matches ambiguous
    dup1 = InternalToolResultSpec("mcp_dup", "move", {"x": 1}, True, {"v": 1})
    dup2 = InternalToolResultSpec("mcp_dup", "move", {"x": 1}, True, {"v": 2})
    out3 = align_tool_calls([w1], [dup1, dup2], activity_bridge={"w1": {"mcp_dup"}})
    assert out3.records_by_wire_id["w1"].status == "ambiguous"
    assert out3.matched_results_by_wire_id == {}

    # 4. Orphan wire call (has_wire_output=False) cannot enter Tier 2
    orphan_w = WireToolCallSpec("w_orphan", "move", {"steps": 5}, {"steps": 5}, has_wire_output=False)
    out4 = align_tool_calls([orphan_w], [unrelated_res])
    assert out4.records_by_wire_id["w_orphan"].status == "unmatched"
    assert out4.matched_results_by_wire_id == {}


def test_missing_image_in_tool_result_preserves_camera_index_alignment() -> None:
    # ToolResult.images[0] is missing on disk (sha=None), ToolResult.images[1] exists (robot0_eye_in_hand)
    b1 = _png_bytes((0, 255, 0))
    reg = MediaRegistry()
    blob = reg.register_bytes(b1)
    obs = reg.add_observation(
        blob_id=blob.blob_id, source_role="tool_output", step_id=3, tool_call_id="wire_1"
    )
    cal = {
        "agentview": {"intrinsic_K": [[300, 0, 16], [0, 300, 16], [0, 0, 1]]},
        "robot0_eye_in_hand": {"intrinsic_K": [[200, 0, 16], [0, 200, 16], [0, 0, 1]]},
    }
    res = InternalToolResultSpec(
        internal_call_id="mcp_1",
        tool_name="capture_scene",
        arguments={},
        success=True,
        output={"snapshot_id": "s" * 64, "camera_calibration": cal},
        images=[
            {"name": "agentview", "path": "images/missing.png"},
            {"name": "robot0_eye_in_hand", "path": "images/present.png"},
        ],
        image_sha256s=(None, blob.sha256),
        snapshot_id="s" * 64,
    )
    outcome = align_tool_calls(
        [WireToolCallSpec("wire_1", "capture_scene", {}, {}, (blob.sha256,))],
        [res],
        activity_bridge={"wire_1": {"mcp_1"}},
    )
    steps = [
        {
            "step_id": 3,
            "source": "agent",
            "message": "",
            "tool_calls": [{"tool_call_id": "wire_1", "function_name": "capture_scene", "arguments": {}}],
            "observation": {"results": [{"source_call_id": "wire_1", "content": "ok"}]},
        }
    ]
    enrich_aligned_steps_and_observations(
        steps=steps,
        alignment=outcome,
        media_registry=reg,
        obs_ids_by_call_id={"wire_1": [obs.obs_id]},
        alias_to_snapshot={},
        snapshot_to_alias={},
        episode_cal_precision="float64_raw",
    )
    enriched = reg.observations[0]
    assert enriched.camera == "robot0_eye_in_hand"
    assert '"intrinsic_K":[[200' in (enriched.calibration_json or "")


def test_real_v2_repeat01_achieves_25_of_25_zero_ambiguity_alignment() -> None:
    import os

    raw_sess = os.environ.get("PI_RUA_REAL_SESSION_DIR", "").strip()
    if not raw_sess:
        return
    real_sess = Path(raw_sess)
    if not real_sess.is_dir():
        return
    from traj_store.ingest import ingest_session

    rec = ingest_session(real_sess)
    assert rec.alignment_matched == 25
    assert rec.alignment_ambiguous == 0
    assert rec.alignment_unmatched == 0
