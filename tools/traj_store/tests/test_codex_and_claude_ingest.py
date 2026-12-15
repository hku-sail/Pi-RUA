"""Phase 1 tests: Codex SSE parsing, multi-part outputs, namespace tools, sliding-window context reconstruction, and v1/v2 ingest."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

from PIL import Image
from traj_store.ingest import ingest_session
from traj_store.ingest.wire_codex import (
    normalize_responses_tools,
    parse_responses_body,
)
from traj_store.models import reconstruct_exchange_context, validate_atif_dict


def _make_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data))


def _sse_completed(resp_id: str, output: list[dict], usage: dict | None) -> bytes:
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


def test_parse_responses_body_complete_truncated_and_json() -> None:
    # 1. Truncated SSE stream without response.completed -> reconstructs done + delta items, marks partial=True
    truncated_sse = "\n".join(
        [
            "event: response.created",
            'data: {"type":"response.created","response":{"id":"resp_trunc"}}',
            "",
            "event: response.output_item.done",
            'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"reasoning","content":[{"type":"reasoning_text","text":"thinking hard"}]}}',
            "",
            "event: response.output_item.added",
            'data: {"type":"response.output_item.added","output_index":1,"item":{"type":"message","role":"assistant","content":[]}}',
            "",
            "event: response.output_text.delta",
            'data: {"type":"response.output_text.delta","output_index":1,"delta":"Hello "}',
            "",
            "event: response.output_text.delta",
            'data: {"type":"response.output_text.delta","output_index":1,"delta":"world"}',
            "",
        ]
    ).encode("utf-8")
    parsed = parse_responses_body(truncated_sse)
    assert parsed.partial is True
    assert parsed.provider_response_id == "resp_trunc"
    assert len(parsed.output_items) == 2
    assert parsed.output_items[0]["type"] == "reasoning"
    assert parsed.output_items[1]["content"][0]["text"] == "Hello world"

    # 2. Plain JSON response
    json_resp = json.dumps(
        {
            "id": "resp_json",
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}],
            "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
        }
    ).encode("utf-8")
    p_json = parse_responses_body(json_resp)
    assert not p_json.partial
    assert p_json.usage.input_tokens == 100 and p_json.usage.output_tokens == 20


def test_normalize_namespace_tools() -> None:
    raw = [
        {
            "type": "namespace",
            "name": "mcp__uni_robot_agent",
            "tools": [
                {"type": "function", "name": "capture_scene", "description": "cap", "parameters": {"type": "object"}},
                {"type": "function", "name": "move", "description": "mv", "parameters": {"type": "object"}},
            ],
        }
    ]
    norm = normalize_responses_tools(raw)
    assert [t["function"]["name"] for t in norm] == [
        "mcp__uni_robot_agent__capture_scene",
        "mcp__uni_robot_agent__move",
    ]


def test_codex_sliding_window_image_eviction_retry_and_multipart_preservation(tmp_path: Path) -> None:
    sess = tmp_path / "robouse_sw"
    img0_bytes = _make_png(sess / "images" / "a0.png", (255, 0, 0))
    img1_bytes = _make_png(sess / "images" / "a1.png", (0, 255, 0))

    tools_ns = [
        {
            "type": "namespace",
            "name": "mcp__uni_robot_agent",
            "tools": [
                {"type": "function", "name": "capture_scene", "parameters": {"type": "object"}},
                {"type": "function", "name": "move", "parameters": {"type": "object"}},
            ],
        }
    ]

    # trajectory.jsonl with AgentActivity exact bridge + physics
    full_snap = "1" * 64
    (sess / "snapshot_aliases.json").write_text(
        json.dumps({"alias_to_snapshot": {"s1": full_snap}}), encoding="utf-8"
    )
    (sess / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "hsha",
                "effective_tools_sha256": "tsha",
                "effective_prompt_sha256": "psha",
                "effective_skills": ["rgb-grounding"],
                "allowed_native_tools": [],
                "oracle_assisted": False,
                "provenance": {"uni_robot_agent_version": "0.1.1+test"},
            }
        ),
        encoding="utf-8",
    )
    (sess / "native_outcome.json").write_text(
        json.dumps({"task_success": True, "native_steps": 2, "reason": "completion_claimed"}),
        encoding="utf-8",
    )
    (sess / "environment" / "native").mkdir(parents=True, exist_ok=True)
    (sess / "environment" / "native" / "physics.jsonl").write_text(
        '{"i":1,"ee":[0.1,0.2,0.3],"t":0.05,"f":0.0}\n'
        '{"i":2,"ee":[0.2,0.2,0.3],"t":0.10,"f":1.0}\n',
        encoding="utf-8",
    )
    cal = {
        "agentview": {"intrinsic_K": [[300.0, 0.0, 16.0], [0.0, 300.0, 16.0], [0.0, 0.0, 1.0]]},
        "robot0_eye_in_hand": {"intrinsic_K": [[200.0, 0.0, 16.0], [0.0, 200.0, 16.0], [0.0, 0.0, 1.0]]},
    }
    events = [
        {"type": "AgentActivity", "kind": "tool_completed", "item_id": "call_1", "transport_call_id": "mcp_1"},
        {
            "type": "ToolResult",
            "call_id": "mcp_1",
            "tool_name": "capture_scene",
            "arguments": {"cameras": ["agentview", "robot0_eye_in_hand"]},
            "success": True,
            "output": {"snapshot_id": full_snap, "camera_calibration": cal, "state": {"native_steps": 0}},
            "images": [
                {"name": "agentview", "path": "images/a0.png"},
                {"name": "robot0_eye_in_hand", "path": "images/a1.png"},
            ],
        },
        {"type": "AgentActivity", "kind": "tool_completed", "item_id": "call_2", "transport_call_id": "mcp_2"},
        {
            "type": "ToolResult",
            "call_id": "mcp_2",
            "tool_name": "move",
            "arguments": {"snapshot_id": full_snap},
            "success": True,
            "output": {
                "state": {"native_steps": 2},
                "feedback": {"executed_native_steps": 2, "stop_reason": "pose_reached"},
            },
            "images": [],
        },
        {"type": "SessionClosed", "task_success": True, "accepted": True},
    ]
    (sess / "trajectory.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )

    wire = sess / "codex_responses"

    # Exchange 0: FAILED 429 that is immediately retried in Exchange 1 (must be skipped in steps, counted in billing!)
    req0 = {
        "model": "deepseek-flash",
        "instructions": "System instructions.",
        "tools": tools_ns,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Do task."}]}],
    }
    ex0 = wire / "exchange_0000"
    _write_gz(ex0 / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(ex0 / "response.training.body.gz", b'{"error":{"message":"rate limit"}}')
    (ex0 / "meta.json").write_text(
        json.dumps({"index": 0, "status": 429, "complete": False, "request_digest": "d0"}),
        encoding="utf-8",
    )

    # Exchange 1: succeeds with reasoning + assistant text + function_call(call_1)
    ex1 = wire / "exchange_0001"
    _write_gz(ex1 / "request.training.json.gz", json.dumps(req0).encode())
    out1 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need to look first."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Capturing scene."}]},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "capture_scene",
            "namespace": "mcp__uni_robot_agent",
            "arguments": '{"cameras":["agentview","robot0_eye_in_hand"]}',
        },
    ]
    _write_gz(
        ex1 / "response.training.body.gz",
        _sse_completed("r1", out1, {"input_tokens": 500, "input_tokens_details": {"cached_tokens": 400}, "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 30}, "total_tokens": 550}),
    )
    (ex1 / "meta.json").write_text(
        json.dumps({"index": 1, "status": 200, "complete": True, "request_digest": "d0", "context_policy": {"name": "sliding_window", "truncated": False}}),
        encoding="utf-8",
    )

    # Exchange 2: multi-segment function_call_output (text + img0 + img1 + text) -> calls move(call_2)
    fco_1_full = {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": [
            {"type": "input_text", "text": "Wall time: 0.1s\nOutput:"},
            {"type": "input_image", "image_url": {"$uni_robot_agent_image": "images/a0.png", "media_type": "image/png"}},
            {"type": "input_image", "image_url": {"$uni_robot_agent_image": "images/a1.png", "media_type": "image/png"}},
            {"type": "input_text", "text": '{"snapshot_id":"s1"}'},
        ],
    }
    req2 = {
        "model": "deepseek-flash",
        "instructions": "System instructions.",
        "tools": tools_ns,
        "input": req0["input"] + out1 + [fco_1_full],
    }
    ex2 = wire / "exchange_0002"
    _write_gz(ex2 / "request.training.json.gz", json.dumps(req2).encode())
    out2 = [
        {
            "type": "function_call",
            "call_id": "call_2",
            "name": "move",
            "namespace": "mcp__uni_robot_agent",
            "arguments": '{"snapshot_id":"s1"}',
        }
    ]
    # Intentionally omit usage here to test usage_unknown_attempts != 0 and no silent 0 coercion!
    _write_gz(ex2 / "response.training.body.gz", _sse_completed("r2", out2, None))
    (ex2 / "meta.json").write_text(
        json.dumps({"index": 2, "status": 200, "complete": True, "request_digest": "d2", "context_policy": {"name": "sliding_window", "truncated": False}}),
        encoding="utf-8",
    )

    # Exchange 3: sliding_window EVICTS img0 from call_1 output (leaving only img1 + placeholder)!
    fco_1_evicted = {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": [
            {"type": "input_text", "text": "Wall time: 0.1s\nOutput: [image evicted]"},
            {"type": "input_image", "image_url": {"$uni_robot_agent_image": "images/a1.png", "media_type": "image/png"}},
            {"type": "input_text", "text": '{"snapshot_id":"s1"}'},
        ],
    }
    fco_2 = {"type": "function_call_output", "call_id": "call_2", "output": '{"success":true}'}
    req3 = {
        "model": "deepseek-flash",
        "instructions": "System instructions.",
        "tools": tools_ns,
        "input": req0["input"] + out1 + [fco_1_evicted] + out2 + [fco_2],
    }
    ex3 = wire / "exchange_0003"
    _write_gz(ex3 / "request.training.json.gz", json.dumps(req3).encode())
    out3 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "All done."}]}]
    _write_gz(
        ex3 / "response.training.body.gz",
        _sse_completed("r3", out3, {"input_tokens": 700, "input_tokens_details": {"cached_tokens": 500}, "output_tokens": 25, "total_tokens": 725}),
    )
    (ex3 / "meta.json").write_text(
        json.dumps({"index": 3, "status": 200, "complete": True, "request_digest": "d3", "context_policy": {"name": "sliding_window", "truncated": True}}),
        encoding="utf-8",
    )

    rec = ingest_session(sess)
    validate_atif_dict(rec.trajectory)

    # Billing vs effective turns
    assert rec.num_turns == 3
    assert rec.billing_http_attempts == 4
    assert rec.usage_unknown_attempts == 2  # ex0 (429 no usage) + ex2 (no usage)
    assert rec.cumulative_input_tokens == 1200
    assert rec.peak_prompt_tokens == 700
    assert rec.completeness == "wire_complete"
    assert rec.calibration_precision == "float64_raw"
    assert rec.alignment_matched == 2 and rec.alignment_ambiguous == 0 and rec.alignment_unmatched == 0

    # Multi-segment order preserved verbatim on step 3's observation (v1!)
    step3 = rec.trajectory["steps"][2]
    obs_parts = step3["observation"]["results"][0]["content"]
    assert [p["type"] for p in obs_parts] == ["text", "image", "image", "text"]
    assert obs_parts[1]["source"]["path"] == "media://blob_0000"
    assert obs_parts[2]["source"]["path"] == "media://blob_0001"
    assert rec.media_blobs[0].data == img0_bytes
    assert rec.media_blobs[1].data == img1_bytes

    # Physics steps sliced on move (step 4)
    step4 = rec.trajectory["steps"][3]
    assert step4["tool_calls"][0]["extra"]["physics_step_range"] == [1, 2]
    assert step4["tool_calls"][0]["extra"]["resolved_arguments"]["snapshot_id"] == full_snap
    assert len(step4["observation"]["results"][0]["extra"]["physics_steps"]) == 2
    assert step4["observation"]["results"][0]["extra"]["physics_schema"] == "robouse_ee_v1"

    # P0-1 Context reconstruction & immutable content_versions!
    ex_rec_2 = rec.exchanges[1]  # exchange_0002 (before eviction)
    ex_rec_3 = rec.exchanges[2]  # exchange_0003 (after image eviction)
    assert ex_rec_3.context_policy.truncated is True
    # is_copied_context MUST NOT be inferred from truncated=True!
    assert rec.trajectory["steps"][4].get("is_copied_context") is None

    ref_call1_ex2 = [r for r in ex_rec_2.input_refs if r.tool_call_id == "call_1" and r.kind == "step_tool_result"][0]
    ref_call1_ex3 = [r for r in ex_rec_3.input_refs if r.tool_call_id == "call_1" and r.kind == "step_tool_result"][0]
    assert ref_call1_ex2.content_version == 1 and ref_call1_ex2.omitted_blob_ids == []
    assert ref_call1_ex3.content_version == 2 and ref_call1_ex3.omitted_blob_ids == ["blob_0000"]

    ctx_ex2 = reconstruct_exchange_context(rec.trajectory, ex_rec_2, rec.content_versions)
    ctx_ex3 = reconstruct_exchange_context(rec.trajectory, ex_rec_3, rec.content_versions)
    tr_ex2 = [m for m in ctx_ex2 if m["kind"] == "tool_result" and m["tool_call_id"] == "call_1"][0]
    tr_ex3 = [m for m in ctx_ex3 if m["kind"] == "tool_result" and m["tool_call_id"] == "call_1"][0]
    assert [p["type"] for p in tr_ex2["content"]] == ["text", "image", "image", "text"]
    assert [p["type"] for p in tr_ex3["content"]] == ["text", "image", "text"]
    assert tr_ex3["content"][1]["source"]["path"] == "media://blob_0001"


def test_tool_schema_change_marks_untrainable_and_orphan_call_marks_partial(tmp_path: Path) -> None:
    sess = tmp_path / "robouse_drift"
    wire = sess / "codex_responses"
    req0 = {
        "model": "deepseek-flash",
        "instructions": "Sys",
        "tools": [{"type": "function", "name": "tool_a", "parameters": {"type": "object"}}],
        "input": [{"type": "message", "role": "user", "content": "Go"}],
    }
    out0 = [{"type": "function_call", "call_id": "c1", "name": "tool_a", "arguments": "{}"}]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(wire / "exchange_0000" / "response.training.body.gz", _sse_completed("r0", out0, None))
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    # Exchange 1 changes tools schema AND emits an orphan function_call c2 with no follow-up output!
    req1 = {
        "model": "deepseek-flash",
        "instructions": "Sys",
        "tools": [{"type": "function", "name": "tool_b", "parameters": {"type": "object"}}],
        "input": req0["input"] + out0 + [{"type": "function_call_output", "call_id": "c1", "output": "ok"}],
    }
    out1 = [{"type": "function_call", "call_id": "c2", "name": "tool_b", "arguments": "{}"}]
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(wire / "exchange_0001" / "response.training.body.gz", _sse_completed("r1", out1, None))
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    rec = ingest_session(sess)
    validate_atif_dict(rec.trajectory)
    assert rec.completeness == "partial"
    assert rec.trainable is False
    assert "tool_schema_changed" in rec.trajectory["extra"]["outcome"]["train_issues"]
    # Orphan tool_call c2 is preserved on the final step with observation=None
    assert rec.trajectory["steps"][-1]["tool_calls"][0]["tool_call_id"] == "c2"
    assert rec.trajectory["steps"][-1].get("observation") is None


def test_training_only_and_events_only_fallbacks(tmp_path: Path) -> None:
    # 1. events_only (including whitespace-only train.jsonl falling back cleanly!)
    s_ev = tmp_path / "sess_events_only"
    s_ev.mkdir()
    (s_ev / "train.jsonl").write_text("   \n\n", encoding="utf-8")
    (s_ev / "trajectory.jsonl").write_text(
        json.dumps({"type": "SessionOpened", "instruction": "Pick up cup"}) + "\n", encoding="utf-8"
    )
    rec_ev = ingest_session(s_ev)
    validate_atif_dict(rec_ev.trajectory)
    assert rec_ev.completeness == "events_only"
    assert rec_ev.trainable is False

    # 2. training_only (train.jsonl with user <image> AND tool_response <image> advancing img_cursor)
    s_tr = tmp_path / "sess_train_only"
    _make_png(s_tr / "images" / "u0.png", (1, 2, 3))
    _make_png(s_tr / "images" / "f0.png", (10, 20, 30))
    sample = {
        "messages": [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Initial view: <image>\nPick cup"},
            {"role": "assistant", "content": "Looking"},
            {"role": "tool_call", "content": json.dumps({"name": "capture_scene", "arguments": {}})},
            {"role": "tool_response", "content": json.dumps({"name": "capture_scene", "content": "ok", "images": "<image>"})},
            {"role": "assistant", "content": "Done"},
        ],
        "tools": json.dumps([{"type": "function", "function": {"name": "capture_scene", "parameters": {"type": "object"}}}]),
        "images": ["images/u0.png", "images/f0.png"],
    }
    (s_tr / "train.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    rec_tr = ingest_session(s_tr)
    validate_atif_dict(rec_tr.trajectory)
    assert rec_tr.completeness == "training_only"
    assert rec_tr.num_media_blobs == 2
    assert rec_tr.num_image_observations == 2
    assert rec_tr.image_observations[0].source_role == "user_initial"
    assert rec_tr.image_observations[1].source_role == "tool_output"


def test_repeated_assistant_text_reasoning_only_turn_chained_mode_and_all_failed_429(tmp_path: Path) -> None:
    # 1. Repeated identical assistant text + reasoning-only incomplete turn -> ZERO false truncation & exact step_ids
    sess = tmp_path / "sess_rep"
    wire = sess / "codex_responses"
    tools = [{"type": "function", "name": "capture_scene", "parameters": {"type": "object"}}]
    user_in = [{"type": "message", "role": "user", "content": "Go"}]

    out0 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "THINK_0"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Capturing scene."}]},
        {"type": "function_call", "call_id": "c0", "name": "capture_scene", "arguments": "{}"},
    ]
    req0 = {"model": "m", "instructions": "Sys", "tools": tools, "input": user_in}
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(wire / "exchange_0000" / "response.training.body.gz", _sse_completed("resp0", out0, {"input_tokens": 10, "output_tokens": 5}))
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    # Exchange 1: identical assistant text "Capturing scene." with THINK_1
    fco0 = {"type": "function_call_output", "call_id": "c0", "output": "ok0"}
    out1 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "THINK_1"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Capturing scene."}]},
        {"type": "function_call", "call_id": "c1", "name": "capture_scene", "arguments": "{}"},
    ]
    req1 = {"model": "m", "instructions": "Sys", "tools": tools, "input": user_in + out0 + [fco0]}
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(wire / "exchange_0001" / "response.training.body.gz", _sse_completed("resp1", out1, {"input_tokens": 20, "output_tokens": 5}))
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    # Exchange 2: incomplete reasoning-only turn (no assistant text, no tool call)
    fco1 = {"type": "function_call_output", "call_id": "c1", "output": "ok1"}
    out2_reasoning = {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "THINK_INCOMPLETE"}]}
    req2 = {"model": "m", "instructions": "Sys", "tools": tools, "input": user_in + out0 + [fco0] + out1 + [fco1]}
    _write_gz(wire / "exchange_0002" / "request.training.json.gz", json.dumps(req2).encode())
    incomplete_sse = (
        'event: response.incomplete\n'
        f'data: {json.dumps({"type": "response.incomplete", "response": {"id": "resp2", "status": "incomplete", "output": [out2_reasoning]}})}\n\n'
    ).encode()
    _write_gz(wire / "exchange_0002" / "response.training.body.gz", incomplete_sse)
    (wire / "exchange_0002" / "meta.json").write_text(json.dumps({"index": 2, "status": 200, "complete": True}))

    # Exchange 3: echoes all prior turns including the reasoning-only step!
    req3 = {"model": "m", "instructions": "Sys", "tools": tools, "input": req2["input"] + [out2_reasoning]}
    out3 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]}]
    _write_gz(wire / "exchange_0003" / "request.training.json.gz", json.dumps(req3).encode())
    _write_gz(wire / "exchange_0003" / "response.training.body.gz", _sse_completed("resp3", out3, {"input_tokens": 40, "output_tokens": 5}))
    (wire / "exchange_0003" / "meta.json").write_text(json.dumps({"index": 3, "status": 200, "complete": True}))

    rec = ingest_session(sess)
    validate_atif_dict(rec.trajectory)
    # Zero false truncation on exchange 2 or exchange 3!
    assert rec.exchanges[2].context_policy.truncated is False
    assert rec.exchanges[3].context_policy.truncated is False
    assert rec.exchanges[3].context_policy.dropped_item_ids == []
    # Unchanged v1 steps were pruned from content_versions!
    assert rec.content_versions == {}

    ctx3 = reconstruct_exchange_context(rec.trajectory, rec.exchanges[3], rec.content_versions)
    reasonings = [(m["step_id"], m["content"]) for m in ctx3 if m["kind"] == "reasoning"]
    assistants = [(m["step_id"], m["content"]) for m in ctx3 if m["kind"] == "message" and m["role"] == "assistant"]
    assert reasonings == [(3, "THINK_0"), (4, "THINK_1"), (5, "THINK_INCOMPLETE")]
    assert assistants == [(3, "Capturing scene."), (4, "Capturing scene.")]

    # 2. Chained previous_response_id mode reconstructs FULL context
    sess_chain = tmp_path / "sess_chain"
    w_chain = sess_chain / "codex_responses"
    _write_gz(w_chain / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(w_chain / "exchange_0000" / "response.training.body.gz", _sse_completed("resp0", out0, {"input_tokens": 10, "output_tokens": 5}))
    (w_chain / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))
    req_ch1 = {"model": "m", "instructions": "Sys", "previous_response_id": "resp0", "tools": tools, "input": [fco0]}
    _write_gz(w_chain / "exchange_0001" / "request.training.json.gz", json.dumps(req_ch1).encode())
    _write_gz(w_chain / "exchange_0001" / "response.training.body.gz", _sse_completed("resp1", out3, {"input_tokens": 20, "output_tokens": 5}))
    (w_chain / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    rec_ch = ingest_session(sess_chain)
    validate_atif_dict(rec_ch.trajectory)
    assert rec_ch.exchanges[1].previous_response_id == "resp0"
    ctx_ch1 = reconstruct_exchange_context(rec_ch.trajectory, rec_ch.exchanges[1], rec_ch.content_versions)
    assert [(m["kind"], m.get("role"), m.get("tool_call_id")) for m in ctx_ch1] == [
        ("message", "system", None),
        ("message", "user", None),
        ("reasoning", None, None),
        ("message", "assistant", None),
        ("tool_call", None, "c0"),
        ("tool_result", None, "c0"),
    ]

    # 3. All-failed turn-0 429 session archives cleanly as partial, trainable=False (never crashes!)
    sess_429 = tmp_path / "sess_429"
    w_429 = sess_429 / "codex_responses"
    _write_gz(w_429 / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(w_429 / "exchange_0000" / "response.training.body.gz", b'{"error":{"message":"rate limit"}}')
    (w_429 / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 429, "complete": False}))

    rec_429 = ingest_session(sess_429)
    validate_atif_dict(rec_429.trajectory)
    assert rec_429.completeness == "partial"
    assert rec_429.trainable is False
    assert rec_429.billing_http_attempts == 1
    assert rec_429.usage_unknown_attempts == 1
    assert rec_429.exchanges[0].output_step_id is None
    assert rec_429.exchanges[0].status == "failed"


def test_p1_regressions_interleaved_reasoning_text_only_turn_unmapped_obs_and_zero_cache_write(tmp_path: Path) -> None:
    from traj_store.ingest.wire_codex import _usage_from_dict

    # 1. cache_write_tokens == 0 must stay 0 (never coerced to None)
    u0 = _usage_from_dict(
        {"input_tokens": 100, "output_tokens": 10, "input_tokens_details": {"cached_tokens": 80, "cache_write_tokens": 0}}
    )
    assert u0.cache_write_tokens == 0

    # 2. Text-only assistant turn followed by [reasoning, assistant, function_call] turn
    sess = tmp_path / "sess_text_then_tool"
    wire = sess / "codex_responses"
    tools = [{"type": "function", "name": "move", "parameters": {"type": "object"}}]
    user_in = [{"type": "message", "role": "user", "content": "Go"}]

    out0 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Step3 text only"}]}]
    req0 = {"model": "m", "instructions": "Sys", "tools": tools, "input": user_in}
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(wire / "exchange_0000" / "response.training.body.gz", _sse_completed("r0", out0, {"input_tokens": 10, "output_tokens": 5}))
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    # Exchange 1 emits interleaved multi-reasoning + assistant + 2 function calls
    out1 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "R_A"}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Step4 msg"}]},
        {"type": "function_call", "call_id": "c1", "name": "move", "arguments": "{}"},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "R_B"}]},
        {"type": "function_call", "call_id": "c2", "name": "move", "arguments": "{}"},
    ]
    req1 = {"model": "m", "instructions": "Sys", "tools": tools, "input": user_in + out0}
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(wire / "exchange_0001" / "response.training.body.gz", _sse_completed("r1", out1, {"input_tokens": 20, "output_tokens": 5}))
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    # Exchange 2 replays text-only step 3 + interleaved step 4 + unmapped fco with image
    _make_png(sess / "images" / "u_orphan.png", (7, 8, 9))
    unmapped_fco = {
        "type": "function_call_output",
        "call_id": "call_from_missing_ex",
        "output": [{"type": "input_image", "image_url": {"$uni_robot_agent_image": "images/u_orphan.png", "media_type": "image/png"}}],
    }
    fco1 = {"type": "function_call_output", "call_id": "c1", "output": "ok1"}
    fco2 = {"type": "function_call_output", "call_id": "c2", "output": "ok2"}
    req2 = {"model": "m", "instructions": "Sys", "tools": tools, "input": user_in + out0 + out1 + [fco1, fco2, unmapped_fco]}
    out2 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Step5"}]}]
    _write_gz(wire / "exchange_0002" / "request.training.json.gz", json.dumps(req2).encode())
    _write_gz(wire / "exchange_0002" / "response.training.body.gz", _sse_completed("r2", out2, {"input_tokens": 30, "output_tokens": 5}))
    (wire / "exchange_0002" / "meta.json").write_text(json.dumps({"index": 2, "status": 200, "complete": True}))

    # Exchange 3 replays unmapped_fco again (must NOT duplicate ImageObservation!)
    req3 = {"model": "m", "instructions": "Sys", "tools": tools, "input": req2["input"] + out2}
    out3 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}]
    _write_gz(wire / "exchange_0003" / "request.training.json.gz", json.dumps(req3).encode())
    _write_gz(wire / "exchange_0003" / "response.training.body.gz", _sse_completed("r3", out3, {"input_tokens": 40, "output_tokens": 5}))
    (wire / "exchange_0003" / "meta.json").write_text(json.dumps({"index": 3, "status": 200, "complete": True}))

    rec = ingest_session(sess)
    validate_atif_dict(rec.trajectory)
    # Text-only step 3 MUST NOT be dropped or misattributed to step 4!
    assert rec.exchanges[2].context_policy.truncated is False
    assert rec.exchanges[2].context_policy.dropped_item_ids == []
    ctx2 = reconstruct_exchange_context(rec.trajectory, rec.exchanges[2], rec.content_versions)
    assistants = [(m["step_id"], m["content"]) for m in ctx2 if m["kind"] == "message" and m["role"] == "assistant"]
    assert assistants == [(3, "Step3 text only"), (4, "Step4 msg")]
    # Both interleaved reasoning blocks reconstruct with kind=="reasoning"!
    reasonings = [m["content"] for m in ctx2 if m["kind"] == "reasoning"]
    assert reasonings == ["R_A", "R_B"]
    # Unmapped fco replayed across 2 exchanges registers ONLY 1 ImageObservation!
    assert rec.num_media_blobs == 1
    assert rec.num_image_observations == 1


def _claude_sse_completed(
    msg_id: str,
    blocks: list[dict],
    in_tok: int,
    cache_read: int,
    out_tok: int,
    think_tok: int,
    stop_reason: str = "tool_use",
) -> bytes:
    lines = [
        "event: message_start",
        f"data: {json.dumps({'type': 'message_start', 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'content': [], 'usage': {'input_tokens': in_tok, 'cache_creation_input_tokens': 0, 'cache_read_input_tokens': cache_read, 'output_tokens': 0}}})}",
        "",
    ]
    for idx, blk in enumerate(blocks):
        btype = blk["type"]
        if btype == "thinking":
            lines += [
                "event: content_block_start",
                f"data: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'thinking', 'thinking': ''}})}",
                "",
                "event: content_block_delta",
                f"data: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'thinking_delta', 'thinking': blk['thinking']}})}",
                "",
                "event: content_block_stop",
                f"data: {json.dumps({'type': 'content_block_stop', 'index': idx})}",
                "",
            ]
        elif btype == "text":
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
        elif btype == "tool_use":
            raw_json = json.dumps(blk["input"], separators=(",", ":"))
            lines += [
                "event: content_block_start",
                f"data: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'tool_use', 'id': blk['id'], 'name': blk['name'], 'input': {}}})}",
                "",
                "event: content_block_delta",
                f"data: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'input_json_delta', 'partial_json': raw_json[:4]}})}",
                "",
                "event: content_block_delta",
                f"data: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'input_json_delta', 'partial_json': raw_json[4:]}})}",
                "",
                "event: content_block_stop",
                f"data: {json.dumps({'type': 'content_block_stop', 'index': idx})}",
                "",
            ]
    lines += [
        "event: message_delta",
        f"data: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_reason}, 'usage': {'output_tokens': out_tok, 'output_tokens_details': {'thinking_tokens': think_tok}}})}",
        "",
        "event: message_stop",
        'data: {"type":"message_stop"}',
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def test_claude_messages_ingest_sse_direct_alignment_usage_and_eviction(tmp_path: Path) -> None:
    from traj_store.ingest.wire_claude import parse_claude_response_body

    # 1. Truncated Claude SSE without message_stop -> partial=True
    trunc_sse = (
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"m_trunc","usage":{"input_tokens":50}}}\n\n'
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Halfway"}}\n\n'
    )
    p_trunc = parse_claude_response_body(trunc_sse)
    assert p_trunc.partial is True
    assert p_trunc.content_blocks[0]["text"] == "Halfway"

    # 2. Full multi-turn Claude Messages session with thinking + tool_use + tool_result image + eviction
    sess = tmp_path / "robouse_claude"
    img_bytes = _make_png(sess / "images" / "c0.png", (12, 34, 56))
    full_snap = "9" * 64
    (sess / "snapshot_aliases.json").write_text(
        json.dumps({"alias_to_snapshot": {"s1": full_snap}}), encoding="utf-8"
    )
    (sess / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "h_cl",
                "effective_tools_sha256": "t_cl",
                "effective_prompt_sha256": "p_cl",
                "effective_skills": ["rgb-grounding"],
                "allowed_native_tools": [],
                "oracle_assisted": False,
                "provenance": {"uni_robot_agent_version": "0.1.1+claude"},
            }
        ),
        encoding="utf-8",
    )
    cal = {"agentview": {"intrinsic_K": [[300.0, 0.0, 16.0], [0.0, 300.0, 16.0], [0.0, 0.0, 1.0]]}}
    (sess / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "toolu_01",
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

    tools = [{"name": "mcp__uni_robot_agent__capture_scene", "description": "cap", "input_schema": {"type": "object"}}]
    wire = sess / "claude_messages"

    req0 = {
        "model": "deepseek-flash",
        "system": [{"type": "text", "text": "System prompt."}],
        "tools": tools,
        "messages": [{"role": "user", "content": "Turn on the stove."}],
    }
    blocks0 = [
        {"type": "thinking", "thinking": "Plan capture."},
        {"type": "text", "text": "Capturing now."},
        {"type": "tool_use", "id": "toolu_01", "name": "mcp__uni_robot_agent__capture_scene", "input": {"cameras": ["agentview"]}},
    ]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(
        wire / "exchange_0000" / "response.training.body.gz",
        _claude_sse_completed("m0", blocks0, in_tok=500, cache_read=0, out_tok=40, think_tok=25, stop_reason="tool_use"),
    )
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    tr_full = {
        "type": "tool_result",
        "tool_use_id": "toolu_01",
        "content": [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "image_url": {"$uni_robot_agent_image": "images/c0.png", "media_type": "image/png"},
                },
            },
            {"type": "text", "text": '{"snapshot_id":"s1"}'},
        ],
    }
    req1 = {
        "model": "deepseek-flash",
        "system": [{"type": "text", "text": "System prompt."}],
        "tools": tools,
        "messages": [
            {"role": "user", "content": "Turn on the stove."},
            {"role": "assistant", "content": blocks0},
            {"role": "user", "content": [tr_full]},
        ],
    }
    blocks1 = [{"type": "thinking", "thinking": "All done."}, {"type": "text", "text": "Finished."}]
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(
        wire / "exchange_0001" / "response.training.body.gz",
        _claude_sse_completed("m1", blocks1, in_tok=100, cache_read=500, out_tok=20, think_tok=10, stop_reason="end_turn"),
    )
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    rec = ingest_session(sess)
    validate_atif_dict(rec.trajectory)
    assert rec.backend == "claude_code"
    assert rec.completeness == "wire_complete"
    assert rec.calibration_precision == "float64_raw"
    # Direct same-ID alignment matched 1/1!
    assert rec.alignment_matched == 1 and rec.alignment_ambiguous == 0 and rec.alignment_unmatched == 0
    assert rec.trajectory["steps"][2]["tool_calls"][0]["extra"]["alignment"]["method"] == "direct_same_id"
    # Anthropic total prompt = base_in + cache_read + cache_write: 500 + (100+500) = 1100
    assert rec.cumulative_input_tokens == 1100
    assert rec.cached_tokens == 500
    assert rec.peak_prompt_tokens == 600
    assert rec.output_tokens == 60
    assert rec.reasoning_tokens == 35
    assert rec.media_blobs[0].data == img_bytes
    assert rec.image_observations[0].camera == "agentview"
    assert rec.image_observations[0].calibration_precision == "float64_raw"
    # Context reconstruction works cleanly
    ctx1 = reconstruct_exchange_context(rec.trajectory, rec.exchanges[1], rec.content_versions)
    assert [c["kind"] for c in ctx1] == ["message", "message", "reasoning", "message", "tool_call", "tool_result"]


def test_calvin_chain_completed_len_subtask_index_reward_and_oracle_ingest(tmp_path: Path) -> None:
    """Verify traj_store ingests CALVIN chain_completed_len, partial reward, subtask_index, and step_oracle flag."""
    from traj_store.ingest.pipeline import load_session_artifacts, resolve_episode_identity_and_meta

    sess = tmp_path / "calvin_ep"
    (sess / "environment" / "native").mkdir(parents=True)
    (sess / "native_outcome.json").write_text(
        json.dumps(
            {
                "task_success": False,
                "chain_completed_len": 3,
                "total_subtasks": 5,
                "reward": 0.6,
                "advance_mode": "step_oracle",
                "oracle_assisted": True,
                "oracle_badge": "[Step-Oracle-Advance]",
                "native_steps": 142,
                "reason": "subtask_budget_exhausted",
            }
        ),
        encoding="utf-8",
    )
    events = [
        {"type": "AgentActivity", "kind": "tool_completed", "item_id": "call_m1", "transport_call_id": "mcp_move_1"},
        {
            "type": "ToolResult",
            "call_id": "mcp_move_1",
            "tool_name": "move",
            "arguments": {},
            "success": True,
            "output": {"state": {"native_steps": 10, "metadata": {"subtask_index": 0}}},
            "images": [],
        },
        {"type": "AgentActivity", "kind": "tool_completed", "item_id": "call_s1", "transport_call_id": "mcp_sub_1"},
        {
            "type": "ToolResult",
            "call_id": "mcp_sub_1",
            "tool_name": "submit_subtask",
            "arguments": {"summary": "opened drawer"},
            "success": True,
            "output": {"subtask_index": 0, "subtask_passed": True, "chain_completed_len": 1},
            "images": [],
        },
        {"type": "AgentActivity", "kind": "tool_completed", "item_id": "call_m2", "transport_call_id": "mcp_move_2"},
        {
            "type": "ToolResult",
            "call_id": "mcp_move_2",
            "tool_name": "move",
            "arguments": {},
            "success": True,
            "output": {"state": {"native_steps": 25, "metadata": {"subtask_index": 1}}},
            "images": [],
        },
        {"type": "SessionClosed", "task_success": False, "accepted": True},
    ]
    (sess / "trajectory.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    arts = load_session_artifacts(sess, run_meta={"benchmark": "calvin", "suite": "calvin_lh_mtlc", "task": "calvin_chain_000"})
    assert [r.subtask_index for r in arts.internal_tool_results] == [0, 0, 1]
    meta = resolve_episode_identity_and_meta(arts, default_backend="codex")
    assert meta["chain_completed_len"] == 3
    assert meta["reward"] == 0.6
    assert meta["task_success"] is False
    assert meta["oracle_assisted"] is True
    assert meta["native_steps"] == 142

    # Full ingest_session() -> ATIF tool_calls[].extra.subtask_index -> ParquetStore -> DuckDB -> export_dataset round-trip!
    from traj_store.exporter import export_dataset
    from traj_store.storage import ParquetStore, TrajectoryReader

    wire = sess / "codex_responses"
    (sess / "effective_harness.json").write_text(
        json.dumps(
            {
                "bundle_format_version": 1,
                "resolved_harness_sha256": "hsha_calvin",
                "effective_tools_sha256": "tsha_calvin",
                "effective_prompt_sha256": "psha_calvin",
                "effective_skills": [],
                "allowed_native_tools": [],
                "oracle_assisted": True,
                "provenance": {"uni_robot_agent_version": "0.1.1+test", "oracle_badge": "[Step-Oracle-Advance]"},
            }
        ),
        encoding="utf-8",
    )
    tools_spec = [
        {"type": "function", "name": "move", "parameters": {"type": "object", "properties": {}}},
        {"type": "function", "name": "submit_subtask", "parameters": {"type": "object", "properties": {}}},
    ]
    req0 = {
        "model": "deepseek-flash",
        "instructions": "Do CALVIN chain.",
        "tools": tools_spec,
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Open drawer."}]}],
    }
    ex0 = wire / "exchange_0000"
    _write_gz(ex0 / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(
        ex0 / "response.training.body.gz",
        _sse_completed(
            "resp_c0",
            [{"type": "function_call", "call_id": "call_m1", "name": "move", "arguments": "{}"}],
            {"input_tokens": 20, "output_tokens": 5},
        ),
    )
    (ex0 / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True, "request_digest": "dc0"}))

    req1 = {
        **req0,
        "input": [
            *req0["input"],
            {"type": "function_call", "call_id": "call_m1", "name": "move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_m1", "output": '{"ok":true}'},
        ],
    }
    ex1 = wire / "exchange_0001"
    _write_gz(ex1 / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(
        ex1 / "response.training.body.gz",
        _sse_completed(
            "resp_c1",
            [{"type": "function_call", "call_id": "call_m2", "name": "move", "arguments": "{}"}],
            {"input_tokens": 30, "output_tokens": 5},
        ),
    )
    (ex1 / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True, "request_digest": "dc1"}))

    req2 = {
        **req0,
        "input": [
            *req1["input"],
            {"type": "function_call", "call_id": "call_m2", "name": "move", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_m2", "output": '{"ok":true}'},
        ],
    }
    ex2 = wire / "exchange_0002"
    _write_gz(ex2 / "request.training.json.gz", json.dumps(req2).encode())
    _write_gz(
        ex2 / "response.training.body.gz",
        _sse_completed(
            "resp_c2",
            [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Finished."}]}],
            {"input_tokens": 40, "output_tokens": 5},
        ),
    )
    (ex2 / "meta.json").write_text(json.dumps({"index": 2, "status": 200, "complete": True, "request_digest": "dc2"}))

    rec = ingest_session(
        sess,
        run_meta={"run_id": "run_calvin", "episode_id": "calvin_ep", "attempt_id": "attempt_001", "benchmark": "calvin", "suite": "calvin_lh_mtlc", "task": "calvin_chain_000"},
    )
    assert rec.chain_completed_len == 3
    assert rec.reward == 0.6
    assert rec.oracle_assisted is True
    assert rec.trainable is False  # step_oracle trajectories are automatically excluded from SFT trainability!
    # Verify ATIF tool_calls[].extra.subtask_index populated end-to-end!
    sub_indices = [
        tc["extra"].get("subtask_index")
        for st in rec.trajectory["steps"]
        for tc in (st.get("tool_calls") or [])
    ]
    assert sub_indices == [0, 1]

    store_dir = tmp_path / "store"
    pstore = ParquetStore(store_dir)
    pstore.write_episode(rec)
    rows = TrajectoryReader(store_dir).query_sql("SELECT chain_completed_len, reward, oracle_assisted FROM episodes")
    assert len(rows) == 1
    assert rows[0]["chain_completed_len"] == 3
    assert abs(rows[0]["reward"] - 0.6) < 1e-6
    assert rows[0]["oracle_assisted"] is True

    rep_clean = export_dataset([store_dir], tmp_path / "exp_clean", fmt="openai_messages", only_success=False, allow_oracle_assisted=False, require_same_tools_sha256=False)
    assert rep_clean.exported_episodes == 0
    assert rep_clean.skipped_episodes[rec.episode_key] == "oracle_assisted"
    rep_oracle = export_dataset([store_dir], tmp_path / "exp_oracle", fmt="openai_messages", only_success=False, only_trainable=False, allow_oracle_assisted=True, require_same_tools_sha256=False)
    assert rep_oracle.exported_episodes == 1
