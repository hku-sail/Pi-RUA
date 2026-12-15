"""Tests for Pi Agent Responses (`pi_agent_responses`) ingest, alignment, reader, and exporters."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image
from traj_store.alignment import InternalToolResultSpec, WireToolCallSpec, align_tool_calls
from traj_store.atif_io import write_atif_directory
from traj_store.ingest import PI_AGENT_ADAPTER, detect_wire_adapter
from traj_store.models import validate_atif_dict
from traj_store.reader import (
    detect_source_kind,
    list_episode_wire_files,
    load_episode_atif,
    load_episode_bundle,
    load_episode_media,
    read_episode_wire_request,
)

from traj_store import (
    ParquetStore,
    export_dataset,
    ingest_pi_agent_session,
    ingest_session,
    parse_usage,
)


def _write_png(path: Path, rgb: tuple[int, int, int] = (30, 120, 210)) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    img = Image.new("RGB", (16, 16))
    img.paste(rgb, (0, 0, 16, 16))
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _build_pi_agent_session(
    session_dir: Path,
    *,
    use_leading_developer_fallback: bool = False,
    use_pi_fallback_filenames: bool = False,
    output_call_id: str = "call_1",
    input_call_id: str = "call_1",
    internal_call_id: str = "call_1",
) -> Path:
    img1 = session_dir / "images" / "obs_1.png"
    _write_png(img1, (40, 140, 220))

    tools = [
        {
            "type": "function",
            "name": "capture_scene",
            "description": "Capture current robot camera observation.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }
    ]

    # Turn 1: system prompt + user request -> reasoning + capture_scene tool call
    if use_leading_developer_fallback:
        req1: dict[str, Any] = {
            "model": "gpt-5.4",
            "input": [
                {"role": "developer", "content": "You are a robot planner."},
                {"role": "user", "content": [{"type": "input_text", "text": "Inspect the table."}]},
            ],
            "tools": tools,
        }
    else:
        req1 = {
            "model": "gpt-5.4",
            "instructions": "You are a robot planner.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Inspect the table."}],
                }
            ],
            "tools": tools,
        }

    resp1 = {
        "id": "resp_pi_1",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "First capture scene."}]},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": output_call_id,
                "name": "capture_scene",
                "arguments": "{}",
            },
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 25,
            "total_tokens": 125,
            "input_tokens_details": {"cached_tokens": 10},
            "output_tokens_details": {"reasoning_tokens": 8},
        },
    }

    # Turn 2: replayed history + function_call_output with image -> final assistant reply
    turn2_history: list[dict[str, Any]] = []
    if use_leading_developer_fallback:
        turn2_history.append({"role": "developer", "content": "You are a robot planner."})
    turn2_history.extend(
        [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Inspect the table."}],
            },
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "First capture scene."}]},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": input_call_id,
                "name": "capture_scene",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": input_call_id,
                "output": [
                    {"type": "input_text", "text": json.dumps({"ok": True, "snapshot_id": "snap_01"})},
                    {
                        "type": "input_image",
                        "image_url": {"$pi_rua_image": "images/obs_1.png", "media_type": "image/png"},
                    },
                ],
            },
        ]
    )
    req2: dict[str, Any] = {"model": "gpt-5.4", "input": turn2_history, "tools": tools}
    if not use_leading_developer_fallback:
        req2["instructions"] = "You are a robot planner."

    resp2 = {
        "id": "resp_pi_2",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Scene captured and inspected."}],
            }
        ],
        "usage": {
            "input_tokens": 160,
            "output_tokens": 20,
            "total_tokens": 180,
            "input_tokens_details": {"cached_tokens": 80},
        },
    }

    req_fname = "request.pi_agent.json.gz" if use_pi_fallback_filenames else "request.training.json.gz"
    resp_fname = "response.pi_agent.body.gz" if use_pi_fallback_filenames else "response.training.body.gz"

    for idx, (req, resp) in enumerate(((req1, resp1), (req2, resp2)), start=1):
        ex_dir = session_dir / "pi_agent_responses" / f"exchange_{idx:04d}"
        ex_dir.mkdir(parents=True, exist_ok=True)
        (ex_dir / req_fname).write_bytes(gzip.compress(json.dumps(req).encode("utf-8")))
        (ex_dir / resp_fname).write_bytes(gzip.compress(json.dumps(resp).encode("utf-8")))
        (ex_dir / "meta.json").write_text(
            json.dumps({"index": idx, "model": "gpt-5.4", "status": 200, "complete": True}),
            encoding="utf-8",
        )

    # Write minimal session artifacts (including internal ToolResult and .pi_agent state)
    (session_dir / ".pi_agent").mkdir(parents=True, exist_ok=True)
    (session_dir / ".pi_agent" / "models.json").write_text('{"providers":{}}\n', encoding="utf-8")
    (session_dir / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "SessionStart", "agent_backend": "pi_agent", "model": "gpt-5.4"}),
                json.dumps({"type": "ToolCall", "call_id": internal_call_id, "tool_name": "capture_scene", "timestamp": 1.0}),
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": internal_call_id,
                        "tool_name": "capture_scene",
                        "arguments": {},
                        "success": True,
                        "output": {"ok": True, "snapshot_id": "snap_01"},
                        "images": [{"camera": "agentview", "path": "images/obs_1.png"}],
                        "timestamp": 1.5,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (session_dir / "result.json").write_text(
        json.dumps({"task": "libero-spatial-0", "accepted": True, "task_success": True, "steps": 10, "elapsed_s": 4.2}),
        encoding="utf-8",
    )
    (session_dir / "native_outcome.json").write_text(
        json.dumps({"task_success": True, "native_steps": 10}),
        encoding="utf-8",
    )
    return session_dir


def test_pi_agent_ingest_reader_atif_parquet_and_exports(tmp_path: Path) -> None:
    sdir = _build_pi_agent_session(tmp_path / "pi_sess_std")
    assert detect_source_kind(sdir) == "raw_session"
    assert detect_wire_adapter(sdir) is PI_AGENT_ADAPTER

    # Usage parsing & wire file listing
    usages = parse_usage(sdir)
    assert len(usages) == 2
    assert usages[0].input_tokens == 100
    assert usages[0].reasoning_tokens == 8
    assert usages[1].cached_tokens == 80

    wire_files = list_episode_wire_files(sdir)
    assert len(wire_files) == 2
    assert wire_files[0]["protocol"] == "pi_agent_responses"
    req1 = read_episode_wire_request(sdir, 1)
    assert req1["instructions"] == "You are a robot planner."

    # Unified ingest_session and explicit ingest_pi_agent_session
    record = ingest_session(sdir, run_meta={"run_id": "pi_run", "episode_id": "ep_001", "benchmark": "libero"})
    record_explicit = ingest_pi_agent_session(
        sdir, run_meta={"run_id": "pi_run", "episode_id": "ep_001", "benchmark": "libero"}
    )
    assert record.backend == "pi_agent"
    assert record.completeness == "wire_complete"
    assert record.trainable is True
    assert record.num_turns == 2
    assert record.num_tool_calls == 1
    assert record.episode_content_sha256 == record_explicit.episode_content_sha256
    validate_atif_dict(record.trajectory)

    steps = record.trajectory["steps"]
    assert steps[0]["source"] == "system"
    assert steps[0]["message"] == "You are a robot planner."
    agent_steps = [s for s in steps if s.get("source") == "agent"]
    assert len(agent_steps) == 2
    assert agent_steps[0]["tool_calls"][0]["tool_call_id"] == "call_1"
    assert agent_steps[0]["observation"]["results"][0]["source_call_id"] == "call_1"
    assert record.trajectory["extra"]["alignment_summary"]["matched"] == 1
    assert record.trajectory["extra"]["alignment_summary"]["unmatched"] == 0

    # Media load & ATIF directory parity
    bundle = load_episode_bundle(sdir)
    assert bundle.media_blobs
    blob_id = bundle.media_blobs[0].blob_id
    raw_img, mime = load_episode_media(sdir, f"media://{blob_id}")
    assert mime == "image/png"
    assert raw_img.startswith(b"\x89PNG")

    atif_root = tmp_path / "atif_store"
    atif_res = write_atif_directory(record, atif_root)
    assert load_episode_atif(atif_res.target_dir)["session_id"] == record.trajectory["session_id"]

    # ParquetStore write + export to openai_messages and ms_swift
    pq_root = tmp_path / "parquet_store"
    store = ParquetStore(pq_root)
    store.write_episode(record)

    oai_out = tmp_path / "export_openai"
    oai_report = export_dataset([pq_root], oai_out, fmt="openai_messages")
    assert oai_report.exported_episodes == 1
    assert oai_report.exported_samples == 1
    assert oai_report.dataset_path is not None
    oai_sample = json.loads(oai_report.dataset_path.read_text(encoding="utf-8").splitlines()[0])
    assert oai_sample["messages"][0]["role"] == "system"
    assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_1" for m in oai_sample["messages"])

    swift_out = tmp_path / "export_swift"
    swift_report = export_dataset([pq_root], swift_out, fmt="ms_swift")
    assert swift_report.exported_episodes == 1
    assert swift_report.exported_samples == 1
    assert swift_report.dataset_path is not None
    swift_sample = json.loads(swift_report.dataset_path.read_text(encoding="utf-8").splitlines()[0])
    assert swift_sample["messages"][0]["role"] == "system"
    assert any(m.get("role") == "tool_call" for m in swift_sample["messages"])
    assert any(m.get("role") == "tool_response" for m in swift_sample["messages"])
    assert len(swift_sample["images"]) == 1


def test_pi_agent_leading_developer_fallback_and_pi_fallback_filenames(tmp_path: Path) -> None:
    sdir = _build_pi_agent_session(
        tmp_path / "pi_sess_fallback",
        use_leading_developer_fallback=True,
        use_pi_fallback_filenames=True,
    )
    assert detect_wire_adapter(sdir) is PI_AGENT_ADAPTER
    wire_files = list_episode_wire_files(sdir)
    assert len(wire_files) == 2
    assert str(wire_files[0]["request_path"]).endswith("request.pi_agent.json.gz")
    assert str(wire_files[0]["response_path"]).endswith("response.pi_agent.body.gz")

    record = ingest_session(sdir, run_meta={"run_id": "pi_fb", "episode_id": "ep_fb"})
    assert record.backend == "pi_agent"
    assert record.completeness == "wire_complete"
    validate_atif_dict(record.trajectory)
    steps = record.trajectory["steps"]
    system_steps = [s for s in steps if s.get("source") == "system"]
    # Leading developer item promoted cleanly to top system without duplication
    assert len(system_steps) == 1
    assert system_steps[0]["message"] == "You are a robot planner."
    assert system_steps[0]["extra"].get("effective_prompt_sha256")


def test_pi_agent_pipe_suffixed_call_id_matching_across_turns_and_alignment(tmp_path: Path) -> None:
    # 1. Output bare `call_1`, replayed input pipe-suffixed `call_1|fc_1`, internal ToolResult `call_1|fc_1`
    s1 = _build_pi_agent_session(
        tmp_path / "pi_bare_to_pipe",
        output_call_id="call_1",
        input_call_id="call_1|fc_1",
        internal_call_id="call_1|fc_1",
    )
    r1 = ingest_session(s1, run_meta={"run_id": "r1", "episode_id": "e1"})
    assert r1.completeness == "wire_complete"
    assert r1.trajectory["extra"]["alignment_summary"]["matched"] == 1
    assert r1.trajectory["extra"]["alignment_summary"]["unmatched"] == 0
    agent1 = [s for s in r1.trajectory["steps"] if s.get("source") == "agent"][0]
    assert agent1["tool_calls"][0]["tool_call_id"] == "call_1"
    assert agent1["observation"]["results"][0]["source_call_id"] == "call_1"

    # 2. Output pipe-suffixed `call_2|fc_2`, replayed input bare `call_2`, internal ToolResult bare `call_2`
    s2 = _build_pi_agent_session(
        tmp_path / "pi_pipe_to_bare",
        output_call_id="call_2|fc_2",
        input_call_id="call_2",
        internal_call_id="call_2",
    )
    r2 = ingest_session(s2, run_meta={"run_id": "r2", "episode_id": "e2"})
    assert r2.completeness == "wire_complete"
    assert r2.trajectory["extra"]["alignment_summary"]["matched"] == 1
    assert r2.trajectory["extra"]["alignment_summary"]["unmatched"] == 0
    agent2 = [s for s in r2.trajectory["steps"] if s.get("source") == "agent"][0]
    assert agent2["tool_calls"][0]["tool_call_id"] == "call_2|fc_2"
    assert agent2["observation"]["results"][0]["source_call_id"] == "call_2|fc_2"

    # 3. Direct align_tool_calls check for pipe-suffixed bridge + ambiguity guard
    wire_calls = [
        WireToolCallSpec(wire_call_id="call_a", function_name="move", arguments={}, resolved_arguments={}),
        WireToolCallSpec(wire_call_id="call_b|fc_b", function_name="grasp", arguments={}, resolved_arguments={}),
        WireToolCallSpec(wire_call_id="call_ambig", function_name="release", arguments={}, resolved_arguments={}),
    ]
    internal_results = [
        InternalToolResultSpec(internal_call_id="t_a", tool_name="move", arguments={}, success=True, output={}),
        InternalToolResultSpec(internal_call_id="call_b", tool_name="grasp", arguments={}, success=True, output={}),
        InternalToolResultSpec(
            internal_call_id="call_ambig|fc_1", tool_name="release", arguments={}, success=True, output={}
        ),
        InternalToolResultSpec(
            internal_call_id="call_ambig|fc_2", tool_name="release", arguments={}, success=True, output={}
        ),
    ]
    outcome = align_tool_calls(
        wire_calls,
        internal_results,
        activity_bridge={"call_a|fc_a": {"t_a"}},
    )
    assert outcome.records_by_wire_id["call_a"].status == "matched"
    assert outcome.records_by_wire_id["call_a"].method == "explicit_id_bridge"
    assert outcome.records_by_wire_id["call_a"].internal_call_id == "t_a"
    assert outcome.records_by_wire_id["call_b|fc_b"].status == "matched"
    assert outcome.records_by_wire_id["call_b|fc_b"].method == "direct_same_id"
    assert outcome.records_by_wire_id["call_b|fc_b"].internal_call_id == "call_b"
    assert outcome.records_by_wire_id["call_ambig"].status == "ambiguous"
