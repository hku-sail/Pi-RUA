"""Phase 3 tests: ATIF directory container, unpack, OpenAI/ms-swift/ATIF export, tools-hash & oracle guards, offline/source verify, and CLI."""

from __future__ import annotations

import gzip
import io
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image
from traj_store.atif_io import (
    AtifDirectoryConflictError,
    load_atif_directory_bundle,
    unpack_episode,
    verify_atif_directory,
    write_atif_directory,
)
from traj_store.cli import main as cli_main
from traj_store.config import AtifConfig, StorageConfig
from traj_store.exporter import ExportToolsConflictError, export_dataset
from traj_store.ingest import ingest_session
from traj_store.models import validate_atif_dict
from traj_store.saver import pack_run, pack_session
from traj_store.storage import ParquetStore
from traj_store.verifier import verify_store


def _make_png(path: Path, color: tuple[int, int, int]) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=color).save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data))


def _sse_completed(resp_id: str, output: list[dict], usage: dict) -> bytes:
    lines = [
        "event: response.created",
        f"data: {json.dumps({'type': 'response.created', 'response': {'id': resp_id}})}",
        "",
        "event: response.completed",
        f"data: {json.dumps({'type': 'response.completed', 'response': {'id': resp_id, 'status': 'completed', 'output': output, 'usage': usage}})}",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _build_codex_session(
    sess_dir: Path,
    *,
    tools_sha: str = "tools_sha_A",
    oracle_assisted: bool = False,
    task_success: bool = True,
    orphan_trailing_call: bool = False,
    color: tuple[int, int, int] = (10, 20, 30),
) -> Path:
    _make_png(sess_dir / "images" / "obs0.png", color)
    (sess_dir / "environment" / "native").mkdir(parents=True, exist_ok=True)
    (sess_dir / "environment" / "native" / "recording.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (sess_dir / "environment" / "native" / "physics.jsonl").write_text(
        '{"i":1,"ee":[0.1,0.2,0.3],"t":0.05,"f":0.0}\n', encoding="utf-8"
    )
    (sess_dir / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "h_sha",
                "effective_tools_sha256": tools_sha,
                "effective_prompt_sha256": "p_sha",
                "effective_skills": ["rgb-grounding"],
                "allowed_native_tools": [],
                "oracle_assisted": oracle_assisted,
                "provenance": {"uni_robot_agent_version": "0.1.1+test"},
            }
        ),
        encoding="utf-8",
    )
    (sess_dir / "native_outcome.json").write_text(
        json.dumps({"task_success": task_success, "native_steps": 1}), encoding="utf-8"
    )
    cal = {"agentview": {"intrinsic_K": [[300.0, 0.0, 12.0], [0.0, 300.0, 12.0], [0.0, 0.0, 1.0]]}}
    (sess_dir / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "AgentActivity", "kind": "tool_completed", "item_id": "c1", "transport_call_id": "mcp_1"}),
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "mcp_1",
                        "tool_name": "capture_scene",
                        "arguments": {"cameras": ["agentview"]},
                        "success": True,
                        "output": {"snapshot_id": "a" * 64, "camera_calibration": cal, "state": {"native_steps": 0}},
                        "images": [{"name": "agentview", "path": "images/obs0.png"}],
                    }
                ),
                json.dumps({"type": "SessionClosed", "task_success": task_success, "accepted": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tools = [{"type": "function", "name": "capture_scene", "parameters": {"type": "object"}}]
    wire = sess_dir / "codex_responses"
    req0 = {
        "model": "deepseek-flash",
        "instructions": "You control a robot.",
        "tools": tools,
        "input": [{"type": "message", "role": "user", "content": "Pick cup"}],
    }
    out0 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Let me look."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
        {"type": "function_call", "call_id": "c1", "name": "capture_scene", "arguments": '{"cameras":["agentview"]}'},
    ]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(
        wire / "exchange_0000" / "response.training.body.gz",
        _sse_completed("r0", out0, {"input_tokens": 100, "input_tokens_details": {"cached_tokens": 50}, "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 10}, "total_tokens": 120}),
    )
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    fco1 = {
        "type": "function_call_output",
        "call_id": "c1",
        "output": [
            {"type": "input_text", "text": "Captured:"},
            {"type": "input_image", "image_url": {"$uni_robot_agent_image": "images/obs0.png", "media_type": "image/png"}},
        ],
    }
    req1 = {
        "model": "deepseek-flash",
        "instructions": "You control a robot.",
        "tools": tools,
        "input": req0["input"] + out0 + [fco1],
    }
    if orphan_trailing_call:
        out1 = [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Trying one more"}]},
            {"type": "function_call", "call_id": "c_orphan", "name": "capture_scene", "arguments": "{}"},
        ]
    else:
        out1 = [
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Saw cup."}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Completed."}]},
        ]
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(
        wire / "exchange_0001" / "response.training.body.gz",
        _sse_completed("r1", out1, {"input_tokens": 200, "input_tokens_details": {"cached_tokens": 150}, "output_tokens": 30, "output_tokens_details": {"reasoning_tokens": 15}, "total_tokens": 230}),
    )
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))
    return sess_dir


def test_atif_directory_write_unpack_verify_and_conflicts(tmp_path: Path) -> None:
    sess = _build_codex_session(tmp_path / "src_ep")
    rec = ingest_session(sess, run_meta={"run_id": "r1", "episode_id": "ep1", "attempt_id": "attempt_001"})

    dir_store = tmp_path / "dir_store"
    res = pack_session(
        sess,
        dir_store,
        run_meta={"run_id": "r1", "episode_id": "ep1", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["atif"], atif=AtifConfig(container="directory"), video=True),
    )
    assert res.ok
    ep_dir = dir_store / "atif" / res.episode_file_key
    assert (ep_dir / "trajectory.json").is_file()
    assert (ep_dir / "images" / "blob_0000.png").is_file()
    assert verify_atif_directory(ep_dir) == (True, [])

    # Rewritten trajectory uses images/blob_0000.png (no media:// URIs left) and passes atif==1.8.0
    traj_disk = json.loads((ep_dir / "trajectory.json").read_text(encoding="utf-8"))
    validate_atif_dict(traj_disk)
    assert "media://" not in json.dumps(traj_disk)

    # Idempotency & conflict detection
    w_dup = write_atif_directory(rec, dir_store, overwrite=False)
    assert w_dup.skipped is True

    rec_mod = rec.model_copy(
        update={
            "trajectory": {
                **rec.trajectory,
                "notes": "modified",
            }
        }
    )
    with pytest.raises(AtifDirectoryConflictError):
        write_atif_directory(rec_mod, dir_store, overwrite=False)

    # Load back into EpisodeBundle restores media:// URIs
    loaded = load_atif_directory_bundle(ep_dir)
    assert loaded.episode_key == rec.episode_key
    assert loaded.media_blobs is not None and len(loaded.media_blobs) == 1

    # Negative verify_atif_directory: missing image fails verification
    img_p = ep_dir / "images" / "blob_0000.png"
    img_bytes = img_p.read_bytes()
    img_p.unlink()
    ok, errs = verify_atif_directory(ep_dir)
    assert not ok and any("Missing or symlinked image" in e for e in errs)
    img_p.write_bytes(img_bytes)

    # Unpack from Parquet store into standalone ATIF directory
    pq_store = tmp_path / "pq_store"
    ParquetStore(pq_store).write_episode(rec)
    unpacked_dir = tmp_path / "unpacked"
    u_res = unpack_episode(pq_store, rec.episode_key, unpacked_dir)
    assert u_res.image_count == 1
    assert verify_atif_directory(unpacked_dir) == (True, [])


def test_exporter_formats_tools_conflict_oracle_filter_and_orphan_truncation(tmp_path: Path) -> None:
    s_ok = _build_codex_session(tmp_path / "s_ok", tools_sha="sha_1", task_success=True, color=(1, 2, 3))
    s_fail = _build_codex_session(tmp_path / "s_fail", tools_sha="sha_1", task_success=False, color=(4, 5, 6))
    s_oracle = _build_codex_session(tmp_path / "s_oracle", tools_sha="sha_1", oracle_assisted=True, color=(7, 8, 9))
    s_orphan = _build_codex_session(tmp_path / "s_orphan", tools_sha="sha_1", orphan_trailing_call=True, color=(10, 11, 12))
    s_diff_tools = _build_codex_session(tmp_path / "s_diff", tools_sha="sha_2_DIFFERENT", task_success=True, color=(13, 14, 15))

    store_main = tmp_path / "store_main"
    for eid, sdir in [("ep_ok", s_ok), ("ep_fail", s_fail), ("ep_oracle", s_oracle), ("ep_orphan", s_orphan)]:
        pack_session(
            sdir,
            store_main,
            run_meta={"run_id": "runA", "episode_id": eid, "attempt_id": "attempt_001"},
            config=StorageConfig(outputs=["atif"], video=False),
        )

    store_other = tmp_path / "store_other"
    pack_session(
        s_diff_tools,
        store_other,
        run_meta={"run_id": "runB", "episode_id": "ep_diff", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["atif"], atif=AtifConfig(container="directory"), video=False),
    )

    # 1. Mixing different effective_tools_sha256 MUST fail by default!
    with pytest.raises(ExportToolsConflictError):
        export_dataset(
            [store_main, store_other],
            tmp_path / "exp_conflict",
            fmt="openai_messages",
            require_same_tools_sha256=True,
        )

    # 2. Export openai_messages (files mode): oracle skipped by default, orphan truncated to closed loop!
    out_oai = tmp_path / "exp_oai"
    rep_oai = export_dataset([store_main], out_oai, fmt="openai_messages", only_success=False, image_mode="files")
    assert rep_oai.exported_episodes == 3  # ok, fail, orphan (oracle skipped!)
    assert rep_oai.skipped_episodes["runA/ep_oracle/attempt_001"] == "oracle_assisted"
    assert rep_oai.effective_tools_sha256 == "sha_1"
    samples = [json.loads(line) for line in (out_oai / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(samples) == 3
    by_ep = {s["metadata"]["episode_id"]: s for s in samples}
    # Check ok sample structure + image file exists
    ok_msgs = by_ep["ep_ok"]["messages"]
    assert ok_msgs[0]["role"] == "system"
    assert ok_msgs[2]["role"] == "assistant" and ok_msgs[2]["reasoning_content"] == "Let me look."
    assert ok_msgs[3]["role"] == "tool" and ok_msgs[3]["tool_call_id"] == "c1"
    img_url = ok_msgs[3]["content"][1]["image_url"]["url"]
    assert (out_oai / img_url).is_file()
    # Orphan sample was truncated cleanly with partial=True and paired tool_calls == tool_results!
    assert by_ep["ep_orphan"]["metadata"]["partial"] is True
    orphan_tcs = [tc["id"] for m in by_ep["ep_orphan"]["messages"] for tc in (m.get("tool_calls") or [])]
    orphan_trs = [m["tool_call_id"] for m in by_ep["ep_orphan"]["messages"] if m["role"] == "tool"]
    assert orphan_tcs == ["c1"] and orphan_trs == ["c1"]

    # 3. Export ms_swift (base64 mode) with only_success=True
    out_swift = tmp_path / "exp_swift"
    rep_swift = export_dataset(
        [store_main], out_swift, fmt="ms_swift", only_success=True, image_mode="base64"
    )
    assert rep_swift.exported_episodes == 2  # ep_ok + ep_orphan (both task_success=True)
    swift_samples = [json.loads(line) for line in (out_swift / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    s0 = swift_samples[0]
    assert isinstance(s0["tools"], str) and json.loads(s0["tools"])
    assert len(s0["images"]) == 1 and s0["images"][0].startswith("data:image/png;base64,")
    assert sum(m["content"].count("<image>") for m in s0["messages"]) == 1
    assert any("<think>\nLet me look.\n</think>" in m["content"] for m in s0["messages"])

    # 4. Export atif_dir across BOTH parquet + directory stores with allow_mixed_tools=True & allow_oracle_assisted=True
    out_atif = tmp_path / "exp_atif"
    rep_atif = export_dataset(
        [store_main, store_other],
        out_atif,
        fmt="atif_dir",
        only_trainable=False,
        require_same_tools_sha256=False,
        allow_oracle_assisted=True,
    )
    assert rep_atif.exported_episodes == 5
    ep_dirs = [p for p in out_atif.iterdir() if p.is_dir()]
    assert len(ep_dirs) == 5
    for d in ep_dirs:
        assert verify_atif_directory(d) == (True, [])


def test_verifier_offline_and_source_reconciliation_plus_full_cli(tmp_path: Path) -> None:
    # Build a realistic run directory with summary.json
    run_dir = tmp_path / "demo_run"
    sess_dir = run_dir / "worker_00_t0" / "episodes" / "t0_repeat00" / "attempt_001" / "artifacts" / "runs" / "robouse_0"
    _build_codex_session(sess_dir)
    (run_dir / "experiment.json").write_text(
        json.dumps(
            {
                "benchmark": "libero",
                "protocol": "direct_rgb_compact_v2",
                "model": {"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
                "baseline": {"schema_version": 2},
                "harness_sha256": "h_sha",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "usage": {
                    "total_tokens": 350,
                    "input_tokens": 300,
                    "output_tokens": 50,
                    "cached_tokens": 200,
                    "reasoning_tokens": 25,
                }
            }
        ),
        encoding="utf-8",
    )

    store_root = tmp_path / "cli_store"

    # CLI: pack-run with outputs=raw,atif
    assert cli_main(["pack-run", str(run_dir), "--out", str(store_root), "--outputs", "raw,atif"]) == 0

    # CLI: verify WITH --source-run (reconciles episode coverage + exact token ledger!)
    assert cli_main(["verify", str(store_root), "--source-run", str(run_dir)]) == 0

    # Delete source run directory completely -> offline self-consistent verify MUST still pass!
    shutil.rmtree(run_dir)
    v_offline = verify_store(store_root)
    assert v_offline.ok, v_offline.errors
    assert v_offline.checked_raw_episodes == 1
    assert v_offline.checked_parquet_episodes == 1
    assert v_offline.checked_videos == 1

    # CLI: query, inspect, export, unpack, compact, gc
    assert cli_main(["query", str(store_root), "SELECT episode_id, total_tokens FROM episodes"]) == 0
    ep_key = "demo_run/t0_repeat00/attempt_001"
    assert cli_main(["inspect", str(store_root), ep_key, "--include-media"]) == 0
    assert cli_main(["export", str(store_root), "-o", str(tmp_path / "cli_exp"), "--format", "openai_messages"]) == 0
    assert cli_main(["unpack", str(store_root), ep_key, "-o", str(tmp_path / "cli_unpack")]) == 0
    assert cli_main(["compact", str(store_root)]) == 0
    assert cli_main(["gc", str(store_root), "--older-than", "0s", "--keep-manifests", "1"]) == 0
    assert cli_main(["verify", str(store_root)]) == 0

    # Tamper video file -> verify MUST fail with non-zero CLI exit code!
    vid = next((store_root / "viz" / "videos").glob("*.mp4"))
    vid.write_bytes(b"corrupted_mp4")
    assert cli_main(["verify", str(store_root)]) == 1


def test_phase3_p0_p1_regressions_verifier_atif_io_claude_exporter_cli(tmp_path: Path) -> None:
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq
    from traj_store.ingest.wire_claude import parse_claude_response_body
    from traj_store.saver import read_save_report
    from traj_store.storage import EPISODE_ARROW_SCHEMA, TrajectoryReader

    # 1. Verifier: empty store fails; tampered trajectory_json fails episode_content_sha256 check!
    empty_dir = tmp_path / "empty_store"
    empty_dir.mkdir()
    assert not verify_store(empty_dir).ok

    s1 = _build_codex_session(tmp_path / "run1" / "episodes" / "ep1" / "attempt_001" / "artifacts" / "runs" / "r1", tools_sha="sha_X")
    s2 = _build_codex_session(tmp_path / "run2" / "episodes" / "ep2" / "attempt_001" / "artifacts" / "runs" / "r2", tools_sha="sha_X", color=(99, 88, 77))
    (tmp_path / "run1" / "summary.json").write_text(
        json.dumps({"usage": {"total_tokens": 350, "input_tokens": 300, "output_tokens": 50, "cached_tokens": 200, "reasoning_tokens": 25}}),
        encoding="utf-8",
    )

    multi_store = tmp_path / "multi_run_store"
    assert pack_run(tmp_path / "run1", multi_store, config=StorageConfig(outputs=["raw", "atif"], video=False)).ok
    assert pack_run(tmp_path / "run2", multi_store, config=StorageConfig(outputs=["raw", "atif"], video=False)).ok

    # Multi-run store verified with --source-run run1 MUST scope tokens to run1 AND compare raw files!
    v_multi = verify_store(multi_store, source_run=tmp_path / "run1")
    assert v_multi.ok, v_multi.errors
    assert v_multi.reconciliation["raw_sessions_compared"] == 1
    assert v_multi.reconciliation["token_diffs"] == {}

    # Mutate a source file in run1 -> --source-run MUST catch raw-vs-source mismatch!
    (s1 / "native_outcome.json").write_text('{"task_success":false}', encoding="utf-8")
    v_drift = verify_store(multi_store, source_run=tmp_path / "run1")
    assert not v_drift.ok and any("raw file mismatch vs source" in e for e in v_drift.errors)

    # Tamper trajectory_json inside Parquet (still valid ATIF!) -> verifier MUST catch episode_content_sha256 tamper!
    tamper_store = tmp_path / "tamper_store"
    rec = ingest_session(s2, run_meta={"run_id": "run2", "episode_id": "ep2", "attempt_id": "attempt_001"})
    ParquetStore(tamper_store).write_episode(rec)
    assert verify_store(tamper_store).ok
    r_tamp = TrajectoryReader(tamper_store)
    row_rel = r_tamp.list_episodes()[0]["data_relpath"]
    p_path = tamper_store / "data" / row_rel
    tbl = pq.read_table(p_path)
    py_row = tbl.to_pylist()[0]
    traj_mod = json.loads(py_row["trajectory_json"])
    traj_mod["notes"] = "tampered note!"
    py_row["trajectory_json"] = json.dumps(traj_mod, separators=(",", ":"))
    pq.write_table(
        pa.Table.from_pydict({k: [py_row[k]] for k in EPISODE_ARROW_SCHEMA.names}, schema=EPISODE_ARROW_SCHEMA),
        p_path,
    )
    v_tamp = verify_store(tamper_store)
    assert not v_tamp.ok and any("episode_content_sha256 tampered" in e for e in v_tamp.errors)

    # 2. ATIF directory: symlinked images/, corrupt PNG, non-blob stem collision, and AtifDirectoryConflictError preserving save_report
    dir_store = tmp_path / "atif_dir_store"
    pack_res = pack_session(
        s2,
        dir_store,
        run_meta={"run_id": "run2", "episode_id": "ep2", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["atif"], atif=AtifConfig(container="directory"), video=False),
    )
    assert pack_res.ok
    # CLI inspect works on ATIF directory store; CLI query returns clean error (1)
    assert cli_main(["inspect", str(dir_store), pack_res.episode_key]) == 0
    assert cli_main(["query", str(dir_store), "SELECT 1"]) == 1

    # Conflict without overwrite MUST preserve intact complete status in save_report.json!
    (s2 / "native_outcome.json").write_text('{"task_success":false,"native_steps":99}', encoding="utf-8")
    pack_conflict = pack_session(
        s2,
        dir_store,
        run_meta={"run_id": "run2", "episode_id": "ep2", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["atif"], atif=AtifConfig(container="directory"), video=False),
        overwrite=False,
    )
    assert not pack_conflict.ok
    sr = read_save_report(dir_store)
    assert sr is not None and sr["episodes"][pack_res.episode_key]["outputs"]["atif"]["status"] == "complete"

    ep_dir = dir_store / "atif" / pack_res.episode_file_key
    # Inject corrupt PNG -> verify_atif_directory must fail
    img0 = ep_dir / "images" / "blob_0000.png"
    good_png = img0.read_bytes()
    img0.write_bytes(b"NOT_A_PNG")
    ok, errs = verify_atif_directory(ep_dir)
    assert not ok and any("Corrupted or unreadable image" in e for e in errs)
    img0.write_bytes(good_png)

    # Add extra valid PNG with non-blob stem -> load_atif_directory_bundle must NOT collide blob_id!
    (ep_dir / "images" / "a_extra.png").write_bytes(good_png)
    loaded_extra = load_atif_directory_bundle(ep_dir, include_media=True)
    blob_ids = [b.blob_id for b in (loaded_extra.media_blobs or [])]
    assert len(blob_ids) == len(set(blob_ids)) == 2
    (ep_dir / "images" / "a_extra.png").unlink()

    # Replace images/ with symlink -> verify_atif_directory must fail!
    real_imgs = tmp_path / "external_imgs"
    shutil.move(str(ep_dir / "images"), str(real_imgs))
    os.symlink(real_imgs, ep_dir / "images")
    ok, errs = verify_atif_directory(ep_dir)
    assert not ok and any("symlink" in e.lower() for e in errs)

    # 3. Claude SSE truncated before message_delta leaves output_tokens=None (never 0!)
    trunc_claude = (
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"m0","usage":{"input_tokens":100,"output_tokens":0}}}\n\n'
        b'event: content_block_start\ndata: {"type":"content_block_start","index":null,"content_block":{"type":"text","text":""}}\n\n'
    )
    parsed_c = parse_claude_response_body(trunc_claude)
    assert parsed_c.partial is True
    assert parsed_c.usage.output_tokens is None

    # 4. Exporter: empty effective_tools_sha256 rejected when require_same_tools_sha256=True,
    #    turn-0 orphan skipped without aborting batch, and interleaved multi-reasoning keeps OpenAI adjacency!
    s_no_sha = _build_codex_session(tmp_path / "s_nosha", tools_sha="")
    # Remove effective_harness.json and tools so effective_tools_sha256 is empty via manual override
    rec_empty_sha = ingest_session(s_no_sha, run_meta={"run_id": "rE", "episode_id": "eE", "attempt_id": "a1"}).model_copy(
        update={"effective_tools_sha256": ""}
    )
    empty_sha_store = tmp_path / "empty_sha_store"
    ParquetStore(empty_sha_store).write_episode(rec_empty_sha)
    with pytest.raises(ExportToolsConflictError):
        export_dataset([empty_sha_store], tmp_path / "out_nosha", require_same_tools_sha256=True)

    # Interleaved [reasoning_A, tool_call(c1), reasoning_B, tool_call(c2), tool_result(c1), tool_result(c2)]
    sess_int = tmp_path / "sess_interleaved"
    w_int = sess_int / "codex_responses"
    tools_int = [{"type": "function", "name": "move", "parameters": {"type": "object"}}]
    r0_in = [{"type": "message", "role": "user", "content": "Go"}]
    out_int0 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "R_A"}]},
        {"type": "function_call", "call_id": "c1", "name": "move", "arguments": '{"x":1}'},
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "R_B"}]},
        {"type": "function_call", "call_id": "c2", "name": "move", "arguments": '{"x":2}'},
    ]
    _write_gz(w_int / "exchange_0000" / "request.training.json.gz", json.dumps({"model": "m", "instructions": "Sys", "tools": tools_int, "input": r0_in}).encode())
    _write_gz(w_int / "exchange_0000" / "response.training.body.gz", _sse_completed("ri0", out_int0, {"input_tokens": 10, "output_tokens": 10}))
    (w_int / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))
    r1_in = r0_in + out_int0 + [
        {"type": "function_call_output", "call_id": "c1", "output": "ok1"},
        {"type": "function_call_output", "call_id": "c2", "output": "ok2"},
    ]
    out_int1 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}]
    _write_gz(w_int / "exchange_0001" / "request.training.json.gz", json.dumps({"model": "m", "instructions": "Sys", "tools": tools_int, "input": r1_in}).encode())
    _write_gz(w_int / "exchange_0001" / "response.training.body.gz", _sse_completed("ri1", out_int1, {"input_tokens": 20, "output_tokens": 5}))
    (w_int / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    # Also a turn-0 orphan episode in the same store (must be skipped cleanly, NOT crash batch!)
    sess_t0_orph = tmp_path / "sess_t0_orph"
    w_t0 = sess_t0_orph / "codex_responses"
    _write_gz(w_t0 / "exchange_0000" / "request.training.json.gz", json.dumps({"model": "m", "instructions": "Sys", "tools": tools_int, "input": r0_in}).encode())
    _write_gz(w_t0 / "exchange_0000" / "response.training.body.gz", _sse_completed("ro0", [{"type": "function_call", "call_id": "c_only", "name": "move", "arguments": "{}"}], {"input_tokens": 10, "output_tokens": 5}))
    (w_t0 / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    int_store = tmp_path / "int_store"
    pack_session(sess_int, int_store, run_meta={"run_id": "rI", "episode_id": "ep_int", "attempt_id": "a1"}, config=StorageConfig(outputs=["atif"], video=False))
    pack_session(sess_t0_orph, int_store, run_meta={"run_id": "rI", "episode_id": "ep_orph0", "attempt_id": "a1"}, config=StorageConfig(outputs=["atif"], video=False))

    rep_int_oai = export_dataset([int_store], tmp_path / "out_int_oai", fmt="openai_messages")
    assert rep_int_oai.exported_episodes == 1
    assert "rI/ep_orph0/a1" in rep_int_oai.skipped_episodes
    oai_sample = json.loads((tmp_path / "out_int_oai" / "dataset.jsonl").read_text().strip())
    # Must be [system, user, assistant(tool_calls=[c1, c2]), tool(c1), tool(c2), assistant(Done)]
    assert [m["role"] for m in oai_sample["messages"]] == ["system", "user", "assistant", "tool", "tool", "assistant"]
    assert [tc["id"] for tc in oai_sample["messages"][2]["tool_calls"]] == ["c1", "c2"]

    rep_int_swift = export_dataset([int_store], tmp_path / "out_int_swift", fmt="ms_swift")
    assert rep_int_swift.exported_episodes == 1
    swift_sample = json.loads((tmp_path / "out_int_swift" / "dataset.jsonl").read_text().strip())
    assert [m["role"] for m in swift_sample["messages"]] == [
        "system", "user", "assistant", "tool_call", "tool_call", "tool_response", "tool_response", "assistant"
    ]

    # 5. CLI regression: pack-episode -> compact -> gc -> verify AND pack-run -> compact --recompact-all -> gc -> verify!
    from traj_store.storage import compact_store, gc_store

    ep_cli_store = tmp_path / "ep_cli_compact_gc"
    assert cli_main(
        [
            "pack-episode",
            str(sess_int),
            "--out",
            str(ep_cli_store),
            "--run-id",
            "rC",
            "--episode-id",
            "eC",
            "--no-video",
        ]
    ) == 0
    # Even calling compact_store + gc_store directly (without CLI refresh) MUST pass verify_store!
    compact_store(ep_cli_store)
    gc_store(ep_cli_store, older_than_s=0.0, keep_manifests=1)
    assert verify_store(ep_cli_store).ok
    # And CLI compact --recompact-all -> gc -> verify MUST also pass!
    assert cli_main(["compact", str(ep_cli_store), "--recompact-all"]) == 0
    assert cli_main(["gc", str(ep_cli_store), "--older-than", "0s", "--keep-manifests", "1"]) == 0
    assert cli_main(["verify", str(ep_cli_store)]) == 0


def test_ws2_nonblocking_lock_timeout_meta_json_exit75_and_dynamic_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """WS-2: non-blocking flock timeout/remapping, pack-episode --meta-json & exit 75, dynamic discovery."""
    from traj_store.cli import EXIT_STORE_LOCK_CONFLICT
    from traj_store.cli import main as cli_main

    # 1. Non-blocking file_lock timeout + TRAJ_STORE_LOCK_DIR remapping + NaN/negative validation
    from traj_store.config import META_LOCK_FILENAME, StoreLockTimeoutError, file_lock
    from traj_store.saver import discover_run_sessions
    from traj_store.storage import TrajectoryReader

    remap_dir = tmp_path / "local_locks"
    monkeypatch.setenv("TRAJ_STORE_LOCK_DIR", str(remap_dir))
    target_lock = tmp_path / "store_a" / META_LOCK_FILENAME
    with pytest.raises(ValueError):
        with file_lock(target_lock, timeout_s=float("nan")):
            pass
    with file_lock(target_lock, timeout_s=1.0):
        # Remapped lock file should exist under remap_dir, not store_a
        assert not target_lock.exists()
        assert list(remap_dir.glob("*_.traj_store.lock"))
        with pytest.raises(StoreLockTimeoutError):
            with file_lock(target_lock, timeout_s=0.05, poll_interval_s=0.01):
                pass
        with pytest.raises(StoreLockTimeoutError):
            with file_lock(target_lock, timeout_s=-1.0, poll_interval_s=0.01):
                pass
    monkeypatch.delenv("TRAJ_STORE_LOCK_DIR")

    # 2. pack-episode --meta-json + --scenario online preserves rich scalar columns
    sess = tmp_path / "sess_ws2"
    wire = sess / "codex_responses"
    tools = [{"type": "function", "name": "move", "parameters": {"type": "object", "properties": {}}}]
    r0_in = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Go"}]}]
    r0_out = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]}]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps({"model": "ds", "instructions": "Sys", "tools": tools, "input": r0_in}).encode())
    _write_gz(wire / "exchange_0000" / "response.training.body.gz", _sse_completed("r0", r0_out, {"input_tokens": 12, "output_tokens": 4}))
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    meta_file = tmp_path / "run_meta.json"
    meta_file.write_text(
        json.dumps(
            {
                "run_id": "stable_run_001",
                "episode_id": "libero-goal-7_repeat00",
                "attempt_id": "attempt_001",
                "benchmark": "libero",
                "suite": "libero_goal",
                "task": "libero-goal-7",
                "task_sha256": "abc123",
                "seed": 7,
                "repeat": 2,
                "max_steps": 300,
                "model": "deepseek-flash",
                "protocol": "direct_rgb_compact_v2",
                "provider_profile": "passthrough.responses",
                "harness_schema_version": 2,
                "resolved_harness_sha256": "deadbeef",
                "status_classification": "success",
            }
        )
    )

    store = tmp_path / "ws2_store"
    rc = cli_main(
        [
            "pack-episode",
            str(sess),
            "--out",
            str(store),
            "--meta-json",
            str(meta_file),
            "--scenario",
            "online",
            "--outputs",
            "atif",
            "--row-group-rows",
            "1",
            "--no-video",
        ]
    )
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["ok"] is True
    assert out_json["episode_key"] == "stable_run_001/libero-goal-7_repeat00/attempt_001"

    reader = TrajectoryReader(store)
    rows = reader.query_sql(
        "SELECT run_id, episode_id, benchmark, suite, task, seed, repeat, model, protocol, resolved_harness_sha256 FROM episodes"
    )
    assert len(rows) == 1
    assert rows[0]["run_id"] == "stable_run_001"
    assert rows[0]["suite"] == "libero_goal"
    assert rows[0]["seed"] == 7
    assert rows[0]["repeat"] == 2
    assert rows[0]["resolved_harness_sha256"] == "deadbeef"

    # 2b. --scenario online defaults to [raw, atif] without --outputs, and explicit --run-id overrides --meta-json
    online_store = tmp_path / "ws2_online_default_store"
    rc_online = cli_main(
        [
            "pack-episode",
            str(sess),
            "--out",
            str(online_store),
            "--meta-json",
            str(meta_file),
            "--run-id",
            "override_run_id",
            "--scenario",
            "online",
            "--no-video",
        ]
    )
    assert rc_online == 0
    online_payload = json.loads(capsys.readouterr().out)
    assert online_payload["episode_key"] == "override_run_id/libero-goal-7_repeat00/attempt_001"
    assert set(online_payload["outputs"].keys()) == {"raw", "atif"}
    assert online_payload["outputs"]["raw"]["status"] == "complete"
    assert online_payload["outputs"]["atif"]["status"] == "complete"

    # 3. Lock conflict in CLI returns EXIT_STORE_LOCK_CONFLICT (75) with error_type=store_lock_conflict,
    #    AND never downgrades an already-complete output in save_report.json!
    monkeypatch.setenv("TRAJ_STORE_LOCK_TIMEOUT_S", "0.05")
    with file_lock(store / "data" / ".store.lock", timeout_s=1.0):
        # Re-packing already-complete episode under lock timeout must preserve save_report.json intact!
        rc_repack = cli_main(
            [
                "pack-episode",
                str(sess),
                "--out",
                str(store),
                "--meta-json",
                str(meta_file),
                "--outputs",
                "atif",
                "--overwrite",
                "--no-video",
            ]
        )
        assert rc_repack == EXIT_STORE_LOCK_CONFLICT
        repack_payload = json.loads(capsys.readouterr().out)
        assert repack_payload["error_type"] == "store_lock_conflict"

        rc_lock_ep = cli_main(
            [
                "pack-episode",
                str(sess),
                "--out",
                str(store),
                "--run-id",
                "stable_run_001",
                "--episode-id",
                "ep_locked",
                "--attempt-id",
                "attempt_001",
                "--outputs",
                "atif",
                "--no-video",
            ]
        )
        assert rc_lock_ep == EXIT_STORE_LOCK_CONFLICT
        ep_payload = json.loads(capsys.readouterr().out)
        assert ep_payload["ok"] is False
        assert ep_payload["error_type"] == "store_lock_conflict"

        rc_lock_cmp = cli_main(["compact", str(store)])
        assert rc_lock_cmp == EXIT_STORE_LOCK_CONFLICT
        cmp_payload = json.loads(capsys.readouterr().out)
        assert cmp_payload["ok"] is False
        assert cmp_payload["error_type"] == "store_lock_conflict"
    # Verify intact complete output was NOT clobbered in save_report.json
    saved_rep = json.loads((store / "save_report.json").read_text())
    assert saved_rep["episodes"]["stable_run_001/libero-goal-7_repeat00/attempt_001"]["outputs"]["atif"]["status"] == "complete"

    # Also lock conflict on .traj_store.lock hits main() path cleanly with exit 75
    with file_lock(store / META_LOCK_FILENAME, timeout_s=1.0):
        rc_meta_lock = cli_main(
            [
                "pack-episode",
                str(sess),
                "--out",
                str(store),
                "--meta-json",
                str(meta_file),
                "--outputs",
                "atif",
                "--no-video",
            ]
        )
        assert rc_meta_lock == EXIT_STORE_LOCK_CONFLICT
        meta_lock_payload = json.loads(capsys.readouterr().out)
        assert meta_lock_payload["error_type"] == "store_lock_conflict"
    monkeypatch.delenv("TRAJ_STORE_LOCK_TIMEOUT_S")

    # 4. discover_run_sessions + pack_run: stable run_id over renamed dir, relative custom raw/ in archive_commit.json,
    #    escape rejection (both archive_commit and symlinked artifacts/runs), and authoritative M2a nested outcome.json.
    renamed_run = tmp_path / "renamed_folder_name"
    renamed_run.mkdir(parents=True)
    (renamed_run / "experiment.json").write_text(
        json.dumps({"run_id": "canonical_run_id_99", "scheduler": "dynamic_worklist", "layout_version": 2})
    )
    (renamed_run / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "canonical_run_id_99",
                "benchmark": {"name": "libero"},
                "protocol": {"name": "direct_rgb_compact_v2"},
                "model": {"model": "deepseek-flash", "provider_profile": "passthrough.responses"},
                "jobs": [{"id": "libero-goal-7_repeat00", "task": "libero-goal-7", "suite": "libero_goal", "seed": 0, "repeat": 0}],
                "tasks": [{"id": "libero-goal-7", "suite": "libero_goal", "seed": 0, "max_steps": 300}],
            }
        )
    )
    att1 = renamed_run / "episodes" / "libero-goal-7_repeat00" / "attempt_001"
    custom_raw_sess = att1 / "custom_raw" / "runs" / "sess_001"
    custom_raw_sess.mkdir(parents=True)
    (att1 / "archive_commit.json").write_text(
        json.dumps({"outputs": {"raw": {"state": "committed", "artifact_dir": "custom_raw"}}})
    )
    # Stale status.json vs authoritative nested outcome.json
    (att1 / "status.json").write_text(json.dumps({"classification": "running", "elapsed_s": 1.0, "exit_code": 9}))
    (att1 / "outcome.json").write_text(
        json.dumps({"decision": {"classification": "task_failure"}, "elapsed_s": 42.5, "exit_code": 0})
    )

    # Attempt 2 has escaping artifact_dir -> must fall back to local raw/runs/, NOT read outside run_dir
    outside_sess = tmp_path / "outside_secret" / "runs" / "sess_outside"
    outside_sess.mkdir(parents=True)
    att2 = renamed_run / "episodes" / "libero-goal-7_repeat00" / "attempt_002"
    local_raw_sess = att2 / "raw" / "runs" / "sess_local"
    local_raw_sess.mkdir(parents=True)
    (att2 / "archive_commit.json").write_text(
        json.dumps({"outputs": {"raw": {"state": "committed", "artifact_dir": str(tmp_path / "outside_secret")}}})
    )

    # Attempt 3 has symlinked artifacts/ pointing outside run_root -> must be rejected (0 sessions discovered)
    att3 = renamed_run / "episodes" / "libero-goal-7_repeat00" / "attempt_003"
    att3.mkdir(parents=True)
    (att3 / "artifacts").symlink_to(tmp_path / "outside_secret")

    discovered = discover_run_sessions(renamed_run)
    assert len(discovered) == 2
    assert discovered[0].run_meta["run_id"] == "canonical_run_id_99"
    assert discovered[0].run_meta["status_classification"] == "task_failure"
    assert discovered[0].run_meta["status_elapsed_s"] == 42.5
    assert discovered[0].run_meta["status_exit_code"] == 0
    assert discovered[0].session_dir == custom_raw_sess
    assert discovered[1].session_dir == local_raw_sess

    # pack_run returns canonical run_id (not renamed_folder_name)
    from traj_store.saver import pack_run
    pack_rep = pack_run(
        renamed_run,
        tmp_path / "renamed_store",
        compact_after=False,
        config=StorageConfig(outputs=["raw"], video=False),
    )
    assert pack_rep.run_id == "canonical_run_id_99"

    # 5. Regression for c4bec6e: intact 'partial' output in save_report.json is preserved under lock timeout/conflict
    partial_sess = tmp_path / "partial_events_only_sess"
    partial_sess.mkdir(parents=True)
    (partial_sess / "trajectory.jsonl").write_text(json.dumps({"event": "session_start"}) + "\n")
    partial_store = tmp_path / "partial_preserve_store"
    rc_p1 = cli_main(
        [
            "pack-episode",
            str(partial_sess),
            "--out",
            str(partial_store),
            "--run-id",
            "rP",
            "--episode-id",
            "epP",
            "--attempt-id",
            "attempt_001",
            "--outputs",
            "atif",
            "--no-video",
        ]
    )
    assert rc_p1 == 0
    capsys.readouterr()
    rep_before = json.loads((partial_store / "save_report.json").read_text())
    orig_status = rep_before["episodes"]["rP/epP/attempt_001"]["outputs"]["atif"]["status"]
    assert orig_status in {"complete", "partial"}
    # Force status to 'partial' explicitly to test partial preservation under lock timeout
    rep_before["episodes"]["rP/epP/attempt_001"]["outputs"]["atif"]["status"] = "partial"
    (partial_store / "save_report.json").write_text(json.dumps(rep_before))
    monkeypatch.setenv("TRAJ_STORE_LOCK_TIMEOUT_S", "0.05")
    with file_lock(partial_store / "data" / ".store.lock", timeout_s=1.0):
        rc_p2 = cli_main(
            [
                "pack-episode",
                str(partial_sess),
                "--out",
                str(partial_store),
                "--run-id",
                "rP",
                "--episode-id",
                "epP",
                "--attempt-id",
                "attempt_001",
                "--outputs",
                "atif",
                "--overwrite",
                "--no-video",
            ]
        )
        assert rc_p2 == EXIT_STORE_LOCK_CONFLICT
        capsys.readouterr()
    monkeypatch.delenv("TRAJ_STORE_LOCK_TIMEOUT_S")
    rep_after = json.loads((partial_store / "save_report.json").read_text())
    assert rep_after["episodes"]["rP/epP/attempt_001"]["outputs"]["atif"]["status"] == "partial"


def test_terminal_episode_ended_tool_call_preserved_in_ingest_and_export(tmp_path: Path) -> None:
    """A1: stop_on_episode_ended interrupts after the winning tool call without a follow-up LLM turn.

    Verify that:
    1. A matched final tool call reporting `state.ended=True` is marked `executed_terminal_call=True`
       and keeps `completeness == "wire_complete"`, `trainable == True`.
    2. A benign raced trailing exchange (pending/disconnected after episode_ended) is ignored cleanly.
    3. Both `openai_messages` and `ms_swift` exports preserve the final winning tool call with
       `partial=False` (instead of truncating it as an unexplained orphan).
    """
    sess = _build_codex_session(tmp_path / "ep_term_end", tools_sha="sha_term", color=(40, 50, 60))
    # Replace trajectory.jsonl to bridge the terminal move call c_win -> mcp_win with state.ended=True.
    cal = {"agentview": {"intrinsic_K": [[300.0, 0.0, 12.0], [0.0, 300.0, 12.0], [0.0, 0.0, 1.0]]}}
    (sess / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"type": "AgentActivity", "kind": "tool_completed", "item_id": "c1", "transport_call_id": "mcp_1"}),
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "mcp_1",
                        "tool_name": "capture_scene",
                        "arguments": {"cameras": ["agentview"]},
                        "success": True,
                        "output": {"snapshot_id": "a" * 64, "camera_calibration": cal, "state": {"native_steps": 0}},
                        "images": [{"name": "agentview", "path": "images/obs0.png"}],
                    }
                ),
                json.dumps({"type": "AgentActivity", "kind": "tool_completed", "item_id": "c_win", "transport_call_id": "mcp_win"}),
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "mcp_win",
                        "tool_name": "move",
                        "arguments": {"targets": [{"arm": "arm", "position": [0.1, 0.2, 0.3]}]},
                        "success": True,
                        "output": {
                            "call_ok": True,
                            "state": {"native_steps": 10, "ended": True},
                            "feedback": {"stop_reason": "native_end", "executed_native_steps": 10},
                        },
                        "images": [],
                    }
                ),
                json.dumps({"type": "SessionClosed", "task_success": True, "accepted": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (sess / "result.json").write_text(
        json.dumps({"task_success": True, "accepted": True, "stop_reason": "episode_ended"}),
        encoding="utf-8",
    )

    wire = sess / "codex_responses"
    tools = [
        {"type": "function", "name": "capture_scene", "parameters": {"type": "object"}},
        {"type": "function", "name": "move", "parameters": {"type": "object"}},
    ]
    req0 = {
        "model": "deepseek-flash",
        "instructions": "You control a robot.",
        "tools": tools,
        "input": [{"type": "message", "role": "user", "content": "Pick cup"}],
    }
    out0 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Let me look."}]},
        {"type": "function_call", "call_id": "c1", "name": "capture_scene", "arguments": '{"cameras":["agentview"]}'},
    ]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(
        wire / "exchange_0000" / "response.training.body.gz",
        _sse_completed("r0", out0, {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
    )
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    fco1 = {
        "type": "function_call_output",
        "call_id": "c1",
        "output": [
            {"type": "input_text", "text": "Captured:"},
            {"type": "input_image", "image_url": {"$uni_robot_agent_image": "images/obs0.png", "media_type": "image/png"}},
        ],
    }
    req1 = {
        "model": "deepseek-flash",
        "instructions": "You control a robot.",
        "tools": tools,
        "input": req0["input"] + out0 + [fco1],
    }
    out1 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Move to target."}]},
        {
            "type": "function_call",
            "call_id": "c_win",
            "name": "move",
            "arguments": '{"targets":[{"arm":"arm","position":[0.1,0.2,0.3]}]}',
        },
    ]
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(
        wire / "exchange_0001" / "response.training.body.gz",
        _sse_completed("r1", out1, {"input_tokens": 200, "output_tokens": 30, "total_tokens": 230}),
    )
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))

    # Simulate a raced exchange_0002 cancelled by turn.interrupt() right after move returned ended=True
    req2 = {
        "model": "deepseek-flash",
        "instructions": "You control a robot.",
        "tools": tools,
        "input": req1["input"] + out1,
    }
    _write_gz(wire / "exchange_0002" / "request.training.json.gz", json.dumps(req2).encode())
    (wire / "exchange_0002" / "meta.json").write_text(
        json.dumps({"index": 2, "status": None, "complete": False, "started_at": 10.0, "finished_at": None, "error": None})
    )

    rec = ingest_session(sess, run_meta={"run_id": "r_term", "episode_id": "ep_term", "attempt_id": "attempt_001"})
    assert rec.completeness == "wire_complete"
    assert rec.trainable is True
    last_tc = rec.trajectory["steps"][-1]["tool_calls"][0]
    assert last_tc["tool_call_id"] == "c_win"
    assert last_tc["extra"]["executed_terminal_call"] is True
    assert last_tc["extra"]["terminal_episode_ended"] is True

    store_dir = tmp_path / "store_term"
    pack_session(
        sess,
        store_dir,
        run_meta={"run_id": "r_term", "episode_id": "ep_term", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["atif"], video=False),
    )

    oai_dir = tmp_path / "out_oai_term"
    rep_oai = export_dataset([store_dir], oai_dir, fmt="openai_messages", only_success=True)
    assert rep_oai.exported_episodes == 1
    oai_sample = json.loads((oai_dir / "dataset.jsonl").read_text(encoding="utf-8").strip())
    assert oai_sample["metadata"]["partial"] is False
    oai_msgs = oai_sample["messages"]
    assert oai_msgs[-1]["role"] == "assistant"
    assert [tc["id"] for tc in oai_msgs[-1]["tool_calls"]] == ["c_win"]
    assert oai_msgs[-1]["tool_calls"][0]["function"]["name"] == "move"

    swift_dir = tmp_path / "out_swift_term"
    rep_swift = export_dataset([store_dir], swift_dir, fmt="ms_swift", only_success=True)
    assert rep_swift.exported_episodes == 1
    swift_sample = json.loads((swift_dir / "dataset.jsonl").read_text(encoding="utf-8").strip())
    assert swift_sample["metadata"]["partial"] is False
    swift_msgs = swift_sample["messages"]
    assert swift_msgs[-1]["role"] == "tool_call"
    assert json.loads(swift_msgs[-1]["content"])["name"] == "move"

    vrep = verify_store(store_dir)
    assert vrep.ok is True, vrep.errors


def test_try_project_dynamic_outcomes_uses_scheduler_key(tmp_path: Path) -> None:
    from traj_store.saver import _try_project_dynamic_outcomes

    run_dir = tmp_path / "dyn_run"
    att_dir = run_dir / "episodes" / "ep_001" / "attempt_001"
    att_dir.mkdir(parents=True)
    manifest = {
        "schema_version": 2,
        "layout_version": 2,
        "scheduler": "dynamic_worklist",
        "run_id": "dyn_run",
        "jobs": [{"id": "ep_001", "task": "task_0", "seed": 0, "repeat": 0}],
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (att_dir / "status.json").write_text(
        json.dumps(
            {
                "state": "finished",
                "classification": "task_failure",
                "cleanup_confirmed": True,
            }
        ),
        encoding="utf-8",
    )
    (att_dir / "outcome.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "policy_version": 2,
                "run_id": "dyn_run",
                "job_id": "ep_001",
                "attempt_id": "attempt_001",
                "attempt_number": 1,
                "target_job_state": "COMPLETED_VALID",
                "attempt_state": "finished",
                "cleanup_confirmed": True,
                "has_execution_activity": True,
                "decision": {
                    "classification": "task_failure",
                    "retry_permission": "deny",
                    "failure_code": "none",
                    "failure_scope": "none",
                },
            }
        ),
        encoding="utf-8",
    )

    projected = _try_project_dynamic_outcomes(run_dir, manifest)
    assert projected == {("ep_001", "attempt_001"): "task_failure"}

    # Legacy/wrong key "mode" without "scheduler": "dynamic_worklist" must not trigger projection
    assert _try_project_dynamic_outcomes(run_dir, {"mode": "dynamic_worklist"}) == {}


