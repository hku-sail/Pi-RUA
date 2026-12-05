"""Step 2a permanent dual-read tests for legacy `uni_robot_agent` and new `pi_rua` artifacts."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import pytest
from PIL import Image
from traj_store.alignment import (
    InternalToolResultSpec,
    WireToolCallSpec,
    align_tool_calls,
    resolve_snapshot_aliases,
    strip_tool_namespace,
)
from traj_store.ingest import ingest_session
from traj_store.ingest.pipeline import (
    IMAGE_REF_KEY,
    IMAGE_REF_KEYS,
    extract_image_ref,
    extract_snapshot_ids_from_text,
    resolve_agent_name,
)
from traj_store.ingest.wire_claude import _extract_claude_image_ref
from traj_store.ingest.wire_codex import (
    _extract_image_ref_path,
    normalize_responses_tools,
)
from traj_store.models import validate_atif_dict


def _make_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (24, 24)) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data))


def _codex_sse_completed(resp_id: str, output: list[dict], usage: dict | None) -> bytes:
    lines = [
        "event: response.created",
        f"data: {json.dumps({'type': 'response.created', 'response': {'id': resp_id}})}",
        "",
    ]
    for idx, item in enumerate(output):
        lines.append("event: response.output_item.done")
        lines.append(
            f"data: {json.dumps({'type': 'response.output_item.done', 'output_index': idx, 'item': item})}"
        )
        lines.append("")
    comp_resp = {"id": resp_id, "status": "completed", "output": output}
    if usage is not None:
        comp_resp["usage"] = usage
    lines.append("event: response.completed")
    lines.append(f"data: {json.dumps({'type': 'response.completed', 'response': comp_resp})}")
    lines.append("")
    return "\n".join(lines).encode("utf-8")


def _claude_sse_completed(msg_id: str, blocks: list[dict], stop_reason: str) -> bytes:
    lines = [
        "event: message_start",
        f"data: {json.dumps({'type': 'message_start', 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'content': [], 'usage': {'input_tokens': 100, 'cache_creation_input_tokens': 0, 'cache_read_input_tokens': 0, 'output_tokens': 0}}})}",
        "",
    ]
    for idx, blk in enumerate(blocks):
        if blk["type"] == "text":
            lines += [
                "event: content_block_start",
                f"data: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'text', 'text': ''}})}",
                "",
                "event: content_block_delta",
                f"data: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'text_delta', 'text': blk['text']}})}",
                "",
                "event: content_block_stop",
                f"data: {json.dumps({'type': 'content_block_stop', 'index': idx})}",
                "",
            ]
        elif blk["type"] == "tool_use":
            raw_json = json.dumps(blk["input"], separators=(",", ":"))
            lines += [
                "event: content_block_start",
                f"data: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'tool_use', 'id': blk['id'], 'name': blk['name'], 'input': {}}})}",
                "",
                "event: content_block_delta",
                f"data: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'input_json_delta', 'partial_json': raw_json}})}",
                "",
                "event: content_block_stop",
                f"data: {json.dumps({'type': 'content_block_stop', 'index': idx})}",
                "",
            ]
    lines += [
        "event: message_delta",
        f"data: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_reason}, 'usage': {'output_tokens': 25}})}",
        "",
        "event: message_stop",
        'data: {"type":"message_stop"}',
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def test_extract_image_ref_dual_read_and_helpers() -> None:
    assert IMAGE_REF_KEY == "$pi_rua_image"
    assert IMAGE_REF_KEYS == ("$pi_rua_image", "$uni_robot_agent_image")

    assert extract_image_ref({"$pi_rua_image": "images/new.png"}) == "images/new.png"
    assert extract_image_ref({"$uni_robot_agent_image": "images/old.png"}) == "images/old.png"
    assert (
        extract_image_ref(
            {"$pi_rua_image": "images/new.png", "$uni_robot_agent_image": "images/old.png"}
        )
        == "images/new.png"
    )
    assert (
        extract_image_ref({"$pi_rua_image": "", "$uni_robot_agent_image": "images/old.png"})
        == "images/old.png"
    )
    assert extract_image_ref({}) is None
    assert extract_image_ref({"$pi_rua_image": None, "$uni_robot_agent_image": 123}) is None

    # Codex wire helper with both keys
    assert _extract_image_ref_path(
        {"type": "input_image", "image_url": {"$pi_rua_image": "images/p.png", "media_type": "image/png"}}
    ) == ("images/p.png", "image/png")
    assert _extract_image_ref_path(
        {"type": "input_image", "image_url": {"$uni_robot_agent_image": "images/u.png"}}
    ) == ("images/u.png", None)

    # Claude wire helper across all 3 structural placements with $pi_rua_image
    assert _extract_claude_image_ref(
        {"type": "image", "source": {"image_url": {"$pi_rua_image": "images/a.png"}, "media_type": "image/jpeg"}}
    ) == ("images/a.png", "image/jpeg")
    assert _extract_claude_image_ref(
        {"type": "image", "source": {"$pi_rua_image": "images/b.png", "media_type": "image/png"}}
    ) == ("images/b.png", "image/png")
    assert _extract_claude_image_ref(
        {"type": "image", "image_url": {"$pi_rua_image": "images/c.png"}}
    ) == ("images/c.png", "image/png")


def test_resolve_agent_name_and_fallback_ingestors(tmp_path: Path) -> None:
    assert resolve_agent_name({"pi_rua_version": "0.2.0"}) == "pi-rua"
    assert (
        resolve_agent_name({"pi_rua_version": "0.2.0", "uni_robot_agent_version": "0.1.1"})
        == "pi-rua"
    )
    assert resolve_agent_name({"uni_robot_agent_version": "0.1.1"}) == "uni-robot-agent"
    assert resolve_agent_name({"pi_rua_version": ""}) == "uni-robot-agent"
    assert resolve_agent_name({"pi_rua_version": "   "}) == "uni-robot-agent"
    assert resolve_agent_name({}) == "uni-robot-agent"
    assert resolve_agent_name(None) == "uni-robot-agent"

    # events_only with pi_rua_version -> agent.name == "pi-rua"
    s_ev = tmp_path / "events_pi_rua"
    s_ev.mkdir()
    (s_ev / "effective_harness.json").write_text(
        json.dumps({"provenance": {"pi_rua_version": "0.2.0+ev"}}), encoding="utf-8"
    )
    (s_ev / "trajectory.jsonl").write_text(
        json.dumps({"type": "SessionOpened", "instruction": "Test"}) + "\n", encoding="utf-8"
    )
    rec_ev = ingest_session(s_ev)
    validate_atif_dict(rec_ev.trajectory)
    assert rec_ev.trajectory["agent"]["name"] == "pi-rua"
    assert rec_ev.trajectory["agent"]["version"] == "0.2.0+ev"

    # training_only with pi_rua_version -> agent.name == "pi-rua"
    s_tr = tmp_path / "train_pi_rua"
    s_tr.mkdir()
    (s_tr / "effective_harness.json").write_text(
        json.dumps({"provenance": {"pi_rua_version": "0.2.0+tr"}}), encoding="utf-8"
    )
    sample = {
        "messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": "Done"},
        ],
        "tools": "[]",
        "images": [],
    }
    (s_tr / "train.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    rec_tr = ingest_session(s_tr)
    validate_atif_dict(rec_tr.trajectory)
    assert rec_tr.trajectory["agent"]["name"] == "pi-rua"
    assert rec_tr.trajectory["agent"]["version"] == "0.2.0+tr"


def test_strip_tool_namespace_and_target_snapshot_id_alignment() -> None:
    assert strip_tool_namespace("mcp__uni_robot_agent__move") == "move"
    assert strip_tool_namespace("mcp__pi_rua__move") == "move"
    assert strip_tool_namespace("mcp__pi_rua__capture_scene") == "capture_scene"
    assert strip_tool_namespace("move") == "move"
    assert strip_tool_namespace("") == ""

    s1 = "a" * 64
    s2 = "b" * 64
    aliases = {"s1": s1, "s2": s2}

    # resolve_snapshot_aliases resolves top-level and nested target_snapshot_id
    raw_args = {
        "snapshot_id": "s1",
        "requested_snapshot_id": "s1",
        "target_snapshot_id": "s2",
        "snapshot_ids": ["s1", "s2"],
        "nested": [{"target_snapshot_id": "s2"}],
    }
    resolved = resolve_snapshot_aliases(raw_args, aliases)
    assert resolved["snapshot_id"] == s1
    assert resolved["requested_snapshot_id"] == s1
    assert resolved["target_snapshot_id"] == s2
    assert resolved["snapshot_ids"] == [s1, s2]
    assert resolved["nested"] == [{"target_snapshot_id": s2}]

    # extract_snapshot_ids_from_text handles JSON, Output-prefixed JSON, and regex fallback
    assert extract_snapshot_ids_from_text('{"target_snapshot_id":"s2"}', aliases) == [s2]
    assert extract_snapshot_ids_from_text(
        '{"snapshot_id":"s1","target_snapshot_id":"s2"}', aliases
    ) == [s1, s2]
    assert extract_snapshot_ids_from_text(
        'Wall time: 0.1s\nOutput: {"target_snapshot_id": "s2"}', aliases
    ) == [s2]
    assert extract_snapshot_ids_from_text(
        'unparsed prefix {"extra": {"target_snapshot_id": "s2"}} trailing', aliases
    ) == [s2]

    # Tier 2 content-anchor alignment with mcp__pi_rua__locate and target_snapshot_id alias
    wire = [
        WireToolCallSpec(
            wire_call_id="call_epi",
            function_name="mcp__pi_rua__locate",
            arguments={"method": "epipolar", "snapshot_id": "s1", "target_snapshot_id": "s2"},
            resolved_arguments=resolve_snapshot_aliases(
                {"method": "epipolar", "snapshot_id": "s1", "target_snapshot_id": "s2"}, aliases
            ),
            output_snapshot_ids=("s1", "s2"),
        )
    ]
    internal = [
        InternalToolResultSpec(
            internal_call_id="mcp_other",
            tool_name="locate",
            arguments={"method": "epipolar", "snapshot_id": s1, "target_snapshot_id": "c" * 64},
            success=True,
            output={"snapshot_id": s1, "target_snapshot_id": "c" * 64},
            snapshot_id=s1,
        ),
        InternalToolResultSpec(
            internal_call_id="mcp_match",
            tool_name="locate",
            arguments={"method": "epipolar", "snapshot_id": s1, "target_snapshot_id": s2},
            success=True,
            output={"snapshot_id": s1, "target_snapshot_id": s2},
            snapshot_id=s1,
        ),
    ]
    outcome = align_tool_calls(wire, internal, alias_to_snapshot=aliases)
    assert outcome.summary.matched == 1
    assert outcome.records_by_wire_id["call_epi"].method == "content_anchor"
    assert outcome.records_by_wire_id["call_epi"].internal_call_id == "mcp_match"


@pytest.mark.parametrize(
    ("img_key", "ns", "prov_key", "prov_ver", "expected_agent_name"),
    [
        ("$uni_robot_agent_image", "mcp__uni_robot_agent", "uni_robot_agent_version", "0.1.1+legacy", "uni-robot-agent"),
        ("$pi_rua_image", "mcp__pi_rua", "pi_rua_version", "0.2.0+pirua", "pi-rua"),
    ],
)
def test_codex_ingest_dual_read_legacy_and_pi_rua(
    tmp_path: Path,
    img_key: str,
    ns: str,
    prov_key: str,
    prov_ver: str,
    expected_agent_name: str,
) -> None:
    sess = tmp_path / f"codex_{expected_agent_name}"
    img_bytes = _make_png(sess / "images" / "obs0.png", (42, 84, 126))
    s1 = "1" * 64
    s2 = "2" * 64

    tools_ns = [
        {
            "type": "namespace",
            "name": ns,
            "tools": [
                {"type": "function", "name": "capture_scene", "parameters": {"type": "object"}},
                {"type": "function", "name": "locate", "parameters": {"type": "object"}},
            ],
        }
    ]
    norm = normalize_responses_tools(tools_ns)
    assert [t["function"]["name"] for t in norm] == [f"{ns}__capture_scene", f"{ns}__locate"]

    (sess / "snapshot_aliases.json").write_text(
        json.dumps({"alias_to_snapshot": {"s1": s1, "s2": s2}}), encoding="utf-8"
    )
    (sess / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "hsha",
                "effective_tools_sha256": "tsha",
                "effective_prompt_sha256": "psha",
                "allowed_native_tools": [],
                "oracle_assisted": False,
                "provenance": {prov_key: prov_ver},
            }
        ),
        encoding="utf-8",
    )
    cal = {"agentview": {"intrinsic_K": [[300.0, 0.0, 12.0], [0.0, 300.0, 12.0], [0.0, 0.0, 1.0]]}}
    events = [
        {
            "type": "ToolResult",
            "call_id": "mcp_cap",
            "tool_name": "capture_scene",
            "arguments": {"cameras": ["agentview"]},
            "success": True,
            "output": {"snapshot_id": s1, "camera_calibration": cal, "state": {"native_steps": 0}},
            "images": [{"name": "agentview", "path": "images/obs0.png"}],
        },
        {
            "type": "ToolResult",
            "call_id": "mcp_loc",
            "tool_name": "locate",
            "arguments": {"method": "epipolar", "snapshot_id": s1, "target_snapshot_id": s2},
            "success": True,
            "output": {"snapshot_id": s1, "target_snapshot_id": s2},
            "images": [],
        },
        {"type": "SessionClosed", "task_success": True, "accepted": True},
    ]
    (sess / "trajectory.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )

    wire = sess / "codex_responses"
    user_in = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Inspect."}]}]
    req0 = {"model": "deepseek-flash", "instructions": "Sys", "tools": tools_ns, "input": user_in}
    out0 = [
        {
            "type": "function_call",
            "call_id": "call_cap",
            "name": "capture_scene",
            "namespace": ns,
            "arguments": '{"cameras":["agentview"]}',
        }
    ]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(
        wire / "exchange_0000" / "response.training.body.gz",
        _codex_sse_completed("r0", out0, {"input_tokens": 100, "output_tokens": 20}),
    )
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    fco_cap = {
        "type": "function_call_output",
        "call_id": "call_cap",
        "output": [
            {"type": "input_image", "image_url": {img_key: "images/obs0.png", "media_type": "image/png"}},
            {"type": "input_text", "text": '{"snapshot_id":"s1"}'},
        ],
    }
    req1 = {**req0, "input": user_in + out0 + [fco_cap]}
    out1 = [
        {
            "type": "function_call",
            "call_id": "call_loc",
            "name": "locate",
            "namespace": ns,
            "arguments": '{"method":"epipolar","snapshot_id":"s1","target_snapshot_id":"s2"}',
        }
    ]
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(
        wire / "exchange_0001" / "response.training.body.gz",
        _codex_sse_completed("r1", out1, {"input_tokens": 150, "output_tokens": 20}),
    )
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    fco_loc = {
        "type": "function_call_output",
        "call_id": "call_loc",
        "output": '{"snapshot_id":"s1","target_snapshot_id":"s2"}',
    }
    req2 = {**req0, "input": req1["input"] + out1 + [fco_loc]}
    out2 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}]
    _write_gz(wire / "exchange_0002" / "request.training.json.gz", json.dumps(req2).encode())
    _write_gz(
        wire / "exchange_0002" / "response.training.body.gz",
        _codex_sse_completed("r2", out2, {"input_tokens": 180, "output_tokens": 10}),
    )
    (wire / "exchange_0002" / "meta.json").write_text(json.dumps({"index": 2, "status": 200, "complete": True}))

    rec = ingest_session(sess)
    validate_atif_dict(rec.trajectory)
    assert rec.trajectory["agent"]["name"] == expected_agent_name
    assert rec.trajectory["agent"]["version"] == prov_ver
    assert rec.alignment_matched == 2
    assert rec.alignment_ambiguous == 0
    assert rec.alignment_unmatched == 0
    assert len(rec.media_blobs) == 1
    assert rec.media_blobs[0].data == img_bytes
    assert rec.image_observations[0].camera == "agentview"
    assert rec.image_observations[0].calibration_precision == "float64_raw"
    locate_tc = rec.trajectory["steps"][3]["tool_calls"][0]
    assert locate_tc["function_name"] == f"{ns}__locate"
    assert locate_tc["extra"]["resolved_arguments"]["target_snapshot_id"] == s2


@pytest.mark.parametrize(
    ("img_key", "prefix", "prov_key", "prov_ver", "expected_agent_name"),
    [
        ("$uni_robot_agent_image", "mcp__uni_robot_agent__", "uni_robot_agent_version", "0.1.1+claude", "uni-robot-agent"),
        ("$pi_rua_image", "mcp__pi_rua__", "pi_rua_version", "0.2.0+claude", "pi-rua"),
    ],
)
def test_claude_ingest_dual_read_legacy_and_pi_rua(
    tmp_path: Path,
    img_key: str,
    prefix: str,
    prov_key: str,
    prov_ver: str,
    expected_agent_name: str,
) -> None:
    sess = tmp_path / f"claude_{expected_agent_name}"
    img_bytes = _make_png(sess / "images" / "c0.png", (10, 200, 30))
    full_snap = "9" * 64
    tool_wire_name = f"{prefix}capture_scene"

    (sess / "snapshot_aliases.json").write_text(
        json.dumps({"alias_to_snapshot": {"s1": full_snap}}), encoding="utf-8"
    )
    (sess / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "h_cl",
                "effective_tools_sha256": "t_cl",
                "effective_prompt_sha256": "p_cl",
                "allowed_native_tools": [],
                "oracle_assisted": False,
                "provenance": {prov_key: prov_ver},
            }
        ),
        encoding="utf-8",
    )
    cal = {"agentview": {"intrinsic_K": [[300.0, 0.0, 12.0], [0.0, 300.0, 12.0], [0.0, 0.0, 1.0]]}}
    (sess / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "toolu_cap",
                        "tool_name": "capture_scene",
                        "arguments": {"cameras": ["agentview"]},
                        "success": True,
                        "output": {"snapshot_id": full_snap, "camera_calibration": cal, "state": {"native_steps": 0}},
                        "images": [{"name": "agentview", "path": "images/c0.png"}],
                    }
                ),
                json.dumps({"type": "SessionClosed", "task_success": True, "accepted": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tools = [{"name": tool_wire_name, "description": "cap", "input_schema": {"type": "object"}}]
    wire = sess / "claude_messages"
    req0 = {
        "model": "deepseek-flash",
        "system": [{"type": "text", "text": "Sys."}],
        "tools": tools,
        "messages": [{"role": "user", "content": "Capture."}],
    }
    blocks0 = [
        {"type": "tool_use", "id": "toolu_cap", "name": tool_wire_name, "input": {"cameras": ["agentview"]}}
    ]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(
        wire / "exchange_0000" / "response.training.body.gz",
        _claude_sse_completed("m0", blocks0, stop_reason="tool_use"),
    )
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    tr_block = {
        "type": "tool_result",
        "tool_use_id": "toolu_cap",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "image_url": {img_key: "images/c0.png", "media_type": "image/png"},
                },
            },
            {"type": "text", "text": '{"snapshot_id":"s1"}'},
        ],
    }
    req1 = {
        "model": "deepseek-flash",
        "system": [{"type": "text", "text": "Sys."}],
        "tools": tools,
        "messages": [
            {"role": "user", "content": "Capture."},
            {"role": "assistant", "content": blocks0},
            {"role": "user", "content": [tr_block]},
        ],
    }
    blocks1 = [{"type": "text", "text": "Done."}]
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(
        wire / "exchange_0001" / "response.training.body.gz",
        _claude_sse_completed("m1", blocks1, stop_reason="end_turn"),
    )
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    rec = ingest_session(sess)
    validate_atif_dict(rec.trajectory)
    assert rec.trajectory["agent"]["name"] == expected_agent_name
    assert rec.trajectory["agent"]["version"] == prov_ver
    assert rec.alignment_matched == 1
    assert rec.alignment_ambiguous == 0
    assert rec.alignment_unmatched == 0
    assert len(rec.media_blobs) == 1
    assert rec.media_blobs[0].data == img_bytes
    assert rec.image_observations[0].camera == "agentview"
    assert rec.image_observations[0].calibration_precision == "float64_raw"
