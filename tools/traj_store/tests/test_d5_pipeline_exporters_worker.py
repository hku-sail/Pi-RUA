"""D5 §2, §2.3 & pack-worker tests: 5-stage pipeline, behavioral fixes, qwen3_sft exporter, slim script, and persistent pack-worker."""

from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from traj_store.alignment import InternalToolResultSpec, WireToolCallSpec, align_tool_calls
from traj_store.atif_io import load_atif_directory_bundle, write_atif_directory
from traj_store.cli import main as cli_main
from traj_store.config import StorageConfig
from traj_store.exporter import (
    _convert_bundle_to_openai_messages,
    convert_bundle_to_openai_messages,
    export_dataset,
)
from traj_store.exporters.qwen3_sft import smart_resize_vision_tokens
from traj_store.ingest import CODEX_ADAPTER, ingest_session
from traj_store.ingest.pipeline import (
    IngestOptions,
    enrich_aligned_steps_and_observations,
    load_session_artifacts,
    resolve_episode_identity_and_meta,
    run_stage1_discovery,
    run_stage2_turns,
    run_stage3_alignment,
    run_stage4_media_calibration,
    run_stage5_atif_assembly,
)
from traj_store.media import MediaRegistry
from traj_store.saver import pack_session
from traj_store.storage import TrajectoryReader
from traj_store.verifier import verify_store


def _make_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (48, 48)) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data))


def _codex_sse(resp_id: str, output: list[dict[str, Any]], usage: dict[str, Any]) -> bytes:
    lines = [
        "event: response.created",
        f"data: {json.dumps({'type': 'response.created', 'response': {'id': resp_id}})}",
        "",
        "event: response.completed",
        f"data: {json.dumps({'type': 'response.completed', 'response': {'id': resp_id, 'status': 'completed', 'output': output, 'usage': usage}})}",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _build_wire_session(
    sess_dir: Path,
    *,
    wire_mode: str = "training_and_provider",
    include_reasoning: bool = True,
    tools_sha: str = "sha_d5_pipe",
    image_size: tuple[int, int] = (64, 64),
) -> Path:
    _make_png(sess_dir / "images" / "obs0.png", (15, 25, 35), size=image_size)
    (sess_dir / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "h_p",
                "effective_tools_sha256": tools_sha,
                "effective_prompt_sha256": "p_p",
                "effective_skills": ["rgb-grounding"],
                "allowed_native_tools": [],
                "oracle_assisted": False,
                "provenance": {"pi_rua_version": "0.2.0"},
            }
        ),
        encoding="utf-8",
    )
    (sess_dir / "native_outcome.json").write_text(
        json.dumps({"task_success": True, "native_steps": 1}), encoding="utf-8"
    )
    (sess_dir / "trajectory.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "ToolResult",
                        "call_id": "c1",
                        "tool_name": "capture_scene",
                        "arguments": {"cameras": ["agentview"]},
                        "success": True,
                        "output": {"snapshot_id": "b" * 64, "state": {"native_steps": 0}},
                        "images": [{"name": "agentview", "path": "images/obs0.png"}],
                    }
                ),
                json.dumps({"type": "SessionClosed", "task_success": True, "accepted": True}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tools = [{"type": "function", "name": "capture_scene", "parameters": {"type": "object"}}]
    wire = sess_dir / "codex_responses"
    req0 = {
        "model": "qwen3.8-flash",
        "instructions": "You control a robot arm.",
        "tools": tools,
        "input": [{"type": "message", "role": "user", "content": "Pick up the block."}],
    }
    out0: list[dict[str, Any]] = []
    if include_reasoning:
        out0.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Need to capture."}]})
    out0.extend(
        [
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Looking."}]},
            {"type": "function_call", "call_id": "c1", "name": "capture_scene", "arguments": '{"cameras":["agentview"]}'},
        ]
    )

    fco1 = {
        "type": "function_call_output",
        "call_id": "c1",
        "output": [
            {"type": "input_text", "text": "Scene ready."},
            {"type": "input_image", "image_url": {"$pi_rua_image": "images/obs0.png", "media_type": "image/png"}},
        ],
    }
    req1 = {
        "model": "qwen3.8-flash",
        "instructions": "You control a robot arm.",
        "tools": tools,
        "input": req0["input"] + out0 + [fco1],
    }
    out1: list[dict[str, Any]] = []
    if include_reasoning:
        out1.append({"type": "reasoning", "content": [{"type": "reasoning_text", "text": "All done."}]})
    out1.append({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Finished."}]})

    req_name = "request.training.json.gz" if wire_mode == "training_and_provider" else "request.provider.json.gz"
    resp_name = "response.training.body.gz" if wire_mode == "training_and_provider" else "response.body.gz"

    for idx, (req_obj, out_items, resp_id) in enumerate([(req0, out0, "r0"), (req1, out1, "r1")]):
        ex = wire / f"exchange_{idx:04d}"
        _write_gz(ex / req_name, json.dumps(req_obj).encode())
        if wire_mode != "missing_response":
            _write_gz(
                ex / resp_name,
                _codex_sse(resp_id, out_items, {"input_tokens": 100 + idx * 50, "output_tokens": 20, "total_tokens": 120 + idx * 50}),
            )
        (ex / "meta.json").write_text(json.dumps({"index": idx, "status": 200, "complete": True}))
    return sess_dir


def test_five_stage_pipeline_and_provider_only_wire_completeness(tmp_path: Path) -> None:
    # 1. Provider-only wire capture -> wire_complete + trainable=True + wire_capture_mode="provider_only"
    s_prov = _build_wire_session(tmp_path / "s_prov", wire_mode="provider_only")
    st1 = run_stage1_discovery(s_prov, default_backend="codex", wire_subdir="codex_responses")
    st2 = run_stage2_turns(st1, CODEX_ADAPTER)
    st3 = run_stage3_alignment(st1, st2)
    st4 = run_stage4_media_calibration(st1, st2, st3)
    rec_prov = run_stage5_atif_assembly(st1, st2, st3, st4, options=IngestOptions())

    assert st2.provider_wire_complete is True
    assert st2.training_wire_complete is False
    assert st2.wire_capture_mode == "provider_only"
    assert rec_prov.completeness == "wire_complete"
    assert rec_prov.trainable is True
    assert rec_prov.extra["wire_capture_mode"] == "provider_only"
    assert rec_prov.trajectory["extra"]["wire_capture_mode"] == "provider_only"

    # Default ATIF extra dedup: no duplicate tool_definitions / exchanges / image_observations in trajectory.extra
    assert "tool_definitions" not in rec_prov.trajectory["agent"]["extra"]
    assert "exchanges" not in rec_prov.trajectory["extra"]
    assert "image_observations" not in rec_prov.trajectory["extra"]
    assert len(rec_prov.trajectory["agent"]["tool_definitions"]) == 1
    assert len(rec_prov.exchanges) == 2
    assert len(rec_prov.image_observations) == 1

    # Standalone ATIF directory materializes exchanges & image_observations for lossless round-trip
    atif_dir = tmp_path / "atif_roundtrip"
    atif_res = write_atif_directory(rec_prov, atif_dir)
    loaded = load_atif_directory_bundle(atif_res.target_dir)
    assert len(loaded.exchanges) == 2
    assert len(loaded.image_observations) == 1

    # 2. Missing response bytes -> partial + trainable=False + missing_wire_payloads
    s_miss = _build_wire_session(tmp_path / "s_miss", wire_mode="missing_response")
    rec_miss = ingest_session(s_miss)
    assert rec_miss.completeness == "partial"
    assert rec_miss.trainable is False
    assert rec_miss.extra["wire_capture_mode"] == "partial"
    assert "missing_wire_payloads" in rec_miss.extra["train_issues"]


def test_matched_obs_shadowing_bug_fixed_for_crop_zoom(tmp_path: Path) -> None:
    """Regression test for pipeline.py:920 `matched` shadowing bug on crop_zoom calibration."""
    reg = MediaRegistry()
    p_base = tmp_path / "images" / "base.png"
    p_crop = tmp_path / "images" / "crop.png"
    _make_png(p_base, (10, 20, 30), size=(64, 64))
    _make_png(p_crop, (40, 50, 60), size=(32, 32))

    b_base = reg.register_file(p_base)
    b_crop = reg.register_file(p_crop)
    obs_base = reg.add_observation(
        blob_id=b_base.blob_id,
        source_role="tool_output",
        step_id=2,
        tool_call_id="c_cap",
        camera="agentview",
        snapshot_id="s" * 64,
        calibration_precision="float64_raw",
        calibration_dict={
            "intrinsic_K": [[300.0, 0.0, 32.0], [0.0, 300.0, 32.0], [0.0, 0.0, 1.0]],
        },
    )
    obs_crop = reg.add_observation(
        blob_id=b_crop.blob_id,
        source_role="tool_output",
        step_id=3,
        tool_call_id="c_crop",
    )
    assert obs_base.obs_id != obs_crop.obs_id

    wire_calls = [
        WireToolCallSpec(
            wire_call_id="c_crop",
            function_name="crop_zoom",
            arguments={"camera": "agentview", "bbox": [0.0, 0.0, 0.5, 0.5]},
            resolved_arguments={"camera": "agentview", "bbox": [0.0, 0.0, 0.5, 0.5]},
            output_image_sha256s=(b_crop.sha256,),
            output_snapshot_ids=("s" * 64,),
            has_wire_output=True,
        )
    ]
    internal_results = [
        InternalToolResultSpec(
            internal_call_id="c_crop",
            tool_name="crop_zoom",
            arguments={"camera": "agentview", "bbox": [0.0, 0.0, 0.5, 0.5]},
            success=True,
            output={
                "snapshot_id": "s" * 64,
                "crops": [
                    {
                        "image_camera": "agentview_crop",
                        "camera": "agentview",
                        "crop_box_xyxy": [0, 0, 32, 32],
                    }
                ],
            },
            images=[{"name": "agentview_crop", "path": "images/crop.png"}],
            image_sha256s=(b_crop.sha256,),
            snapshot_id="s" * 64,
        )
    ]
    alignment = align_tool_calls(wire_calls, internal_results)
    steps: list[dict[str, Any]] = [
        {
            "step_id": 3,
            "source": "agent",
            "message": "",
            "tool_calls": [{"tool_call_id": "c_crop", "function_name": "crop_zoom", "arguments": {}}],
        }
    ]
    calibrated_crops: dict[str, dict[str, Any]] = {}
    enrich_aligned_steps_and_observations(
        steps=steps,
        alignment=alignment,
        media_registry=reg,
        obs_ids_by_call_id={"c_crop": [obs_crop.obs_id]},
        alias_to_snapshot={},
        snapshot_to_alias={},
        episode_cal_precision="float64_raw",
        calibrated_crops_out=calibrated_crops,
    )
    # Without the shadowing fix, `matched.output` would have crashed with AttributeError on ImageObservation!
    updated_crop = next(o for o in reg.observations if o.obs_id == obs_crop.obs_id)
    assert updated_crop.camera == "agentview_crop"
    assert updated_crop.parent_obs_id == obs_base.obs_id
    assert updated_crop.crop_box_xyxy == [0, 0, 32, 32]
    assert updated_crop.calibration_json is not None
    assert "intrinsic_K" in json.loads(updated_crop.calibration_json)
    assert obs_crop.obs_id in calibrated_crops


@pytest.mark.parametrize(
    ("classification", "task_success", "failure_category", "expected_accepted"),
    [
        ("success", True, None, True),
        ("task_failure", False, "task_timeout", True),
        ("task_failure", False, "environment_error", False),
        ("task_failure", False, "provider_transport", False),
        ("invalid", True, None, False),
        ("interrupted", True, None, False),
        ("needs_review", False, None, False),
    ],
)
def test_five_class_accepted_parity(
    tmp_path: Path,
    classification: str,
    task_success: bool,
    failure_category: str | None,
    expected_accepted: bool,
) -> None:
    sdir = tmp_path / f"sess_{classification}_{failure_category}"
    sdir.mkdir(parents=True)
    (sdir / "native_outcome.json").write_text(
        json.dumps({"task_success": task_success, "reason": failure_category}), encoding="utf-8"
    )
    (sdir / "result.json").write_text(
        json.dumps({"accepted": True, "failure_category": failure_category}), encoding="utf-8"
    )
    art = load_session_artifacts(sdir, run_meta={"status_classification": classification})
    resolved = resolve_episode_identity_and_meta(art, default_backend="codex")
    assert resolved["accepted"] is expected_accepted


def test_o_n_user_signature_index_avoids_quadratic_reconversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = tmp_path / "sess_many_users"
    _make_png(sdir / "images" / "u0.png", (1, 2, 3))
    wire = sdir / "codex_responses"
    user_items = [
        {"type": "message", "role": "user", "content": f"User prompt #{i}"}
        for i in range(15)
    ]
    req0 = {"model": "m", "instructions": "sys", "tools": [], "input": user_items}
    out0 = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}]
    # Second turn mutates slot 0 while repeating slot 0's original text later at slot 14
    user_items_t1 = [
        {"type": "message", "role": "user", "content": "Mutated slot 0"},
        *user_items[1:],
        {"type": "message", "role": "user", "content": "User prompt #0"},
    ]
    req1 = {"model": "m", "instructions": "sys", "tools": [], "input": user_items_t1}

    for idx, req_obj in enumerate([req0, req1]):
        ex = wire / f"exchange_{idx:04d}"
        _write_gz(ex / "request.training.json.gz", json.dumps(req_obj).encode())
        _write_gz(
            ex / "response.training.body.gz",
            _codex_sse(f"r{idx}", out0, {"input_tokens": 50, "output_tokens": 5, "total_tokens": 55}),
        )
        (ex / "meta.json").write_text(json.dumps({"index": idx, "status": 200, "complete": True}))

    convert_calls = 0
    orig_convert = CODEX_ADAPTER.convert_content

    def _counting_convert(*args: Any, **kwargs: Any) -> Any:
        nonlocal convert_calls
        convert_calls += 1
        return orig_convert(*args, **kwargs)

    monkeypatch.setattr(CODEX_ADAPTER, "convert_content", _counting_convert)
    st1 = run_stage1_discovery(sdir, default_backend="codex", wire_subdir="codex_responses")
    st2 = run_stage2_turns(st1, CODEX_ADAPTER)

    assert len(st2.input_signatures) == 2
    assert len(st2.input_signatures[0]) == 15
    assert len(st2.input_signatures[1]) == 16
    # Quadratic lookahead would have called convert_content ~150+ times; O(N) calls <= 50!
    assert convert_calls <= 50


def test_qwen3_sft_exporter_relative_paths_token_budget_and_slim_script(tmp_path: Path) -> None:
    sdir = _build_wire_session(tmp_path / "sess_qwen3", image_size=(256, 256))
    store_root = tmp_path / "store_qwen3"
    pack_res = pack_session(
        sdir,
        store_root,
        run_meta={"run_id": "r_q3", "episode_id": "ep_q3"},
        config=StorageConfig(outputs=["atif"], video=False),
    )
    assert pack_res.ok

    # Public convert_bundle_to_openai_messages + deprecated alias
    with TrajectoryReader(store_root) as reader:
        bundle = reader.get_episode(pack_res.episode_key, include_media=True)
    oai = convert_bundle_to_openai_messages(bundle, images_out_dir=tmp_path / "oai_imgs")
    assert oai["messages"][0]["role"] == "system"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _convert_bundle_to_openai_messages(bundle, images_out_dir=tmp_path / "oai_imgs_dep")
        assert any(issubclass(w.category, DeprecationWarning) for w in caught)

    # Smart resize vision token math
    assert smart_resize_vision_tokens(256, 256, vision_patch_factor=32) == 64
    assert smart_resize_vision_tokens(224, 224, vision_patch_factor=28) == 64

    # CLI export --format qwen3_sft --image-path-mode relative
    out_rel = tmp_path / "qwen3_rel"
    rc = cli_main(
        [
            "export",
            str(store_root),
            "-o",
            str(out_rel),
            "--format",
            "qwen3_sft",
            "--image-path-mode",
            "relative",
            "--max-seq-tokens",
            "65536",
        ]
    )
    assert rc == 0
    rows = [json.loads(line) for line in (out_rel / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    row = rows[0]
    assert row["source"] == "qwen3_5_multimodal_chat"
    assert "# Tools" in row["conversations"][0]["value"]
    assert "<tool_call>\n<function=capture_scene>" in row["conversations"][2]["value"]
    assert "<think>\nNeed to capture.\n</think>" in row["conversations"][2]["value"]
    assert "<tool_response>" in row["conversations"][3]["value"]
    assert len(row["images"]) == 1
    assert not Path(row["images"][0]).is_absolute()
    assert row["images"][0].startswith("images/")
    assert (out_rel / row["images"][0]).is_file()
    assert row["metadata"]["vision_tokens"] > 0
    assert row["metadata"]["total_tokens"] <= 65536

    # Absolute & base64 image_path_mode
    out_abs = tmp_path / "qwen3_abs"
    rep_abs = export_dataset([store_root], out_abs, fmt="qwen3_sft", image_path_mode="absolute")
    assert rep_abs.exported_episodes == 1 and rep_abs.dataset_path is not None
    abs_row = json.loads(rep_abs.dataset_path.read_text(encoding="utf-8").splitlines()[0])
    assert Path(abs_row["images"][0]).is_absolute()

    out_b64 = tmp_path / "qwen3_b64"
    rep_b64 = export_dataset([store_root], out_b64, fmt="qwen3_sft", image_path_mode="base64")
    assert rep_b64.exported_episodes == 1 and rep_b64.dataset_path is not None
    b64_row = json.loads(rep_b64.dataset_path.read_text(encoding="utf-8").splitlines()[0])
    assert b64_row["images"][0].startswith("data:image/png;base64,")

    # Tiny max_seq_tokens budget skips sample cleanly and removes orphan image dir
    out_budget = tmp_path / "qwen3_budget"
    rep_budget = export_dataset([store_root], out_budget, fmt="qwen3_sft", max_seq_tokens=10)
    assert rep_budget.exported_episodes == 0
    assert any("exceeds_max_seq_tokens" in reason for reason in rep_budget.skipped_episodes.values())
    assert not (out_budget / "images" / pack_res.episode_file_key).exists()

    # Slim projects/sft/scripts/convert_rollouts_to_qwen3_8_sft.py verification
    repo_root = Path(__file__).resolve().parents[3]
    script_path = repo_root / "projects" / "sft" / "scripts" / "convert_rollouts_to_qwen3_8_sft.py"
    script_src = script_path.read_text(encoding="utf-8")
    assert len(script_src.splitlines()) < 60
    assert "sys.path.insert" not in script_src
    assert "_convert_bundle_to_openai_messages" not in script_src

    out_cli = tmp_path / "qwen3_script_out"
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'tools' / 'traj_store'}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(
        [sys.executable, str(script_path), str(store_root), "-o", str(out_cli)],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    cli_out = json.loads(proc.stdout.strip())
    assert cli_out["exported"] == 1
    script_row = json.loads((out_cli / "dataset.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert not Path(script_row["images"][0]).is_absolute()


def test_persistent_pack_worker_ndjson_protocol(tmp_path: Path) -> None:
    s1 = _build_wire_session(tmp_path / "pw_s1")
    s2 = _build_wire_session(tmp_path / "pw_s2")
    store_root = tmp_path / "pw_store"

    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{repo_root / 'tools' / 'traj_store'}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "traj_store", "pack-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        # 1. Immediate ready handshake on stdout
        ready = json.loads(proc.stdout.readline())
        assert ready == {"op": "ready", "version": 1}

        # 2. Ping
        proc.stdin.write(json.dumps({"op": "ping", "request_id": "p1"}) + "\n")
        proc.stdin.flush()
        pong = json.loads(proc.stdout.readline())
        assert pong == {"op": "pong", "ok": True, "request_id": "p1"}

        # 3. Pack request #1 (session_dir + store_root)
        proc.stdin.write(
            json.dumps(
                {
                    "op": "pack",
                    "request_id": "req_1",
                    "session_dir": str(s1),
                    "store_root": str(store_root),
                    "run_id": "run_pw",
                    "episode_id": "ep_01",
                    "attempt_id": "attempt_001",
                    "options": {"outputs": ["atif"], "video": False},
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        resp1 = json.loads(proc.stdout.readline())
        assert resp1["request_id"] == "req_1"
        assert resp1["ok"] is True
        assert resp1["episode_key"] == "run_pw/ep_01/attempt_001"
        assert resp1["manifest_sha256"]

        # 4. Pack request #2 (D4 PackEpisodeRequest field names: raw_source_dir + job_id)
        proc.stdin.write(
            json.dumps(
                {
                    "op": "pack",
                    "request_id": "req_2",
                    "raw_source_dir": str(s2),
                    "store_root": str(store_root),
                    "run_id": "run_pw",
                    "job_id": "ep_02",
                    "attempt_id": "attempt_001",
                    "options": {"outputs": ["atif"], "video": False},
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        resp2 = json.loads(proc.stdout.readline())
        assert resp2["request_id"] == "req_2"
        assert resp2["ok"] is True
        assert resp2["episode_key"] == "run_pw/ep_02/attempt_001"

        # 5. Malformed request does not kill worker
        proc.stdin.write("not-valid-json\n")
        proc.stdin.flush()
        err_resp = json.loads(proc.stdout.readline())
        assert err_resp["ok"] is False

        # 6. Graceful shutdown
        proc.stdin.write(json.dumps({"op": "shutdown", "request_id": "bye"}) + "\n")
        proc.stdin.flush()
        bye = json.loads(proc.stdout.readline())
        assert bye == {"op": "shutdown", "ok": True, "request_id": "bye"}
        proc.wait(timeout=10)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()

    ver = verify_store(store_root)
    assert ver.ok
    with TrajectoryReader(store_root) as reader:
        assert len(reader.list_episodes()) == 2


def test_boundary_no_legacy_shims_and_zero_noqa_c901() -> None:
    traj_store_root = Path(__file__).resolve().parents[1] / "traj_store"
    for removed in ("claude_messages.py", "codex_responses.py", "common.py"):
        assert not (traj_store_root / "ingest" / removed).exists()
    for py_file in traj_store_root.rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8")
        assert "noqa: C901" not in txt, f"Found noqa: C901 in {py_file}"
        assert "ingest.common" not in txt
        assert "ingest.claude_messages" not in txt
        assert "ingest.codex_responses" not in txt


def test_strict_outcome_parity_nonfatal_error_and_success_failure_category_conflict(tmp_path: Path) -> None:
    # 1. Accepted task_failure with non-fatal result.json error string must stay accepted=True
    s_fail = _build_wire_session(tmp_path / "s_task_fail")
    (s_fail / "native_outcome.json").write_text(json.dumps({"task_success": False, "native_steps": 5}), encoding="utf-8")
    (s_fail / "result.json").write_text(
        json.dumps({"task_success": False, "error": "max_steps_reached"}), encoding="utf-8"
    )
    (s_fail / "trajectory.jsonl").write_text(
        json.dumps({"type": "SessionClosed", "task_success": False, "accepted": True}) + "\n",
        encoding="utf-8",
    )
    st_fail = run_stage1_discovery(
        s_fail,
        default_backend="codex",
        wire_subdir="codex_responses",
        run_meta={"status_classification": "task_failure"},
        options=IngestOptions(strict_outcome_parity=True),
    )
    assert st_fail.classification == "task_failure"
    assert st_fail.accepted is True

    # 2. task_success=True combined with a non-null failure_category must be rejected as accepted=False
    s_conflict = _build_wire_session(tmp_path / "s_success_with_fc")
    (s_conflict / "native_outcome.json").write_text(json.dumps({"task_success": True, "native_steps": 3}), encoding="utf-8")
    (s_conflict / "trajectory.jsonl").write_text(
        json.dumps(
            {
                "type": "SessionClosed",
                "task_success": True,
                "accepted": True,
                "failure_category": "task_timeout",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    st_conflict = run_stage1_discovery(
        s_conflict,
        default_backend="codex",
        wire_subdir="codex_responses",
        run_meta={"status_classification": "success"},
        options=IngestOptions(strict_outcome_parity=True),
    )
    assert st_conflict.accepted is False
    assert st_conflict.classification == "success"

