"""Tests for WireAdapter protocol, parse_usage(), and traj_store.reader unified read facade."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import pytest
from PIL import Image
from traj_store.atif_io import write_atif_directory
from traj_store.ingest import (
    WIRE_ADAPTERS,
    ingest_session,
    parse_provider_response_usage,
    parse_usage,
)
from traj_store.reader import (
    detect_source_kind,
    list_episode_wire_files,
    list_store_episodes,
    load_episode_atif,
    load_episode_bundle,
    load_episode_media,
    read_episode_wire_request,
)
from traj_store.storage.parquet_store import ParquetStore


def _make_png(path: Path, color: tuple[int, int, int] = (20, 80, 200)) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buf, format="PNG")
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw


def _build_minimal_codex_session(session_dir: Path) -> Path:
    img_path = session_dir / "environment" / "images" / "frame_001.png"
    _make_png(img_path)
    ex1 = session_dir / "codex_responses" / "exchange_0001"
    ex1.mkdir(parents=True, exist_ok=True)
    req = {
        "model": "gpt-5.4",
        "instructions": "Be helpful.",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Inspect the scene."},
                    {
                        "type": "input_image",
                        "image_url": {
                            "$pi_rua_image": "environment/images/frame_001.png",
                            "media_type": "image/png",
                        },
                    },
                ],
            }
        ],
        "tools": [],
    }
    resp = {
        "id": "resp_001",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done inspecting."}],
            }
        ],
        "usage": {
            "input_tokens": 120,
            "output_tokens": 30,
            "total_tokens": 150,
            "input_tokens_details": {"cached_tokens": 20},
        },
    }
    (ex1 / "request.training.json.gz").write_bytes(gzip.compress(json.dumps(req).encode("utf-8")))
    (ex1 / "response.training.body.gz").write_bytes(gzip.compress(json.dumps(resp).encode("utf-8")))
    (ex1 / "meta.json").write_text(json.dumps({"model": "gpt-5.4", "status": "completed"}))
    return session_dir


def test_wire_adapter_registry_and_parse_usage(tmp_path: Path) -> None:
    assert [a.protocol_name for a in WIRE_ADAPTERS] == [
        "codex_responses",
        "claude_messages",
        "pi_agent_responses",
    ]
    sdir = _build_minimal_codex_session(tmp_path / "sess_001")

    usages = parse_usage(sdir)
    assert len(usages) == 1
    assert usages[0].input_tokens == 120
    assert usages[0].cached_tokens == 20
    assert usages[0].output_tokens == 30
    assert usages[0].total_tokens == 150

    # Codex SSE usage helper
    sse = (
        b'data: {"type":"response.completed","response":{"id":"r1","status":"completed",'
        b'"usage":{"input_tokens":50,"output_tokens":10,"total_tokens":60},"output":[]}}\n\n'
    )
    parsed = parse_provider_response_usage(sse, is_claude=False)
    assert parsed["status"] == "completed"
    assert parsed["usage"]["input_tokens"] == 50

    # Claude SSE usage helper
    claude_sse = (
        b'data: {"type":"message_start","message":{"id":"m1","usage":{"input_tokens":40,'
        b'"cache_read_input_tokens":10,"output_tokens":1}}}\n\n'
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":12}}\n\n'
        b'data: {"type":"message_stop"}\n\n'
    )
    parsed_c = parse_provider_response_usage(claude_sse, is_claude=True)
    assert parsed_c["status"] == "end_turn"
    assert parsed_c["usage"]["output_tokens"] == 12
    assert parsed_c["normalized_usage"]["input_tokens"] == 50


def test_reader_raw_atif_and_parquet_parity(tmp_path: Path) -> None:
    sdir = _build_minimal_codex_session(tmp_path / "raw_sess")
    assert detect_source_kind(sdir) == "raw_session"

    raw_atif = load_episode_atif(sdir)
    raw_bundle = load_episode_bundle(sdir)
    wire_files = list_episode_wire_files(sdir)
    assert len(wire_files) == 1
    assert wire_files[0]["exchange_id"] == "exchange_0001"
    req_json = read_episode_wire_request(sdir, 1)
    assert req_json["model"] == "gpt-5.4"

    # Media load by relative path & by media://blob_id
    assert raw_bundle.media_blobs
    blob_id = raw_bundle.media_blobs[0].blob_id
    img_bytes, img_mime = load_episode_media(sdir, f"media://{blob_id}")
    assert img_mime == "image/png"
    assert img_bytes.startswith(b"\x89PNG")

    # Write ATIF directory and read via reader (both atif_store and atif_dir)
    atif_store_root = tmp_path / "atif_store"
    record = ingest_session(sdir)
    atif_res = write_atif_directory(record, atif_store_root)
    assert detect_source_kind(atif_store_root) == "atif_store"
    assert detect_source_kind(atif_res.target_dir) == "atif_dir"
    atif_loaded = load_episode_atif(atif_res.target_dir)
    assert atif_loaded["session_id"] == raw_atif["session_id"]
    img_bytes2, _ = load_episode_media(atif_res.target_dir, f"media://{blob_id}")
    assert img_bytes2 == img_bytes
    atif_store_eps = list_store_episodes(atif_store_root)
    assert len(atif_store_eps) == 1
    assert load_episode_atif(atif_store_root, record.episode_key)["session_id"] == raw_atif["session_id"]

    # Write Parquet store and read via reader
    store_root = tmp_path / "parquet_store"
    store = ParquetStore(store_root)
    store.write_episode(record)
    assert detect_source_kind(store_root) == "parquet_store"

    eps = list_store_episodes(store_root)
    assert len(eps) == 1
    ep_key = eps[0]["episode_key"]
    pq_atif = load_episode_atif(store_root, ep_key)
    assert pq_atif["session_id"] == raw_atif["session_id"]
    img_bytes3, _ = load_episode_media(store_root, f"media://{blob_id}", episode_key=ep_key)
    assert img_bytes3 == img_bytes

    pq_wires = list_episode_wire_files(store_root, ep_key)
    assert len(pq_wires) == 1
    pq_req = read_episode_wire_request(store_root, 1, episode_key=ep_key)
    assert pq_req["exchange_index"] == 1


def test_reader_wire_dict_roundtrip_and_multi_exchange_indexing(tmp_path: Path) -> None:
    from traj_store.models import DepthObservation
    from traj_store.reader import _bundle_from_wire_dict, _bundle_to_wire_dict

    sdir = tmp_path / "multi_ex_sess"
    img_path = sdir / "environment" / "images" / "frame_001.png"
    _make_png(img_path)

    # Create two 0-based exchanges (exchange_0000 and exchange_0001) to verify no index collision
    ex0 = sdir / "codex_responses" / "exchange_0000"
    ex0.mkdir(parents=True, exist_ok=True)
    req0 = {
        "model": "gpt-5.4",
        "instructions": "Sys",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Turn 0"},
                    {"type": "input_image", "image_url": {"$pi_rua_image": "environment/images/frame_001.png"}},
                ],
            }
        ],
        "tools": [],
    }
    resp0 = {
        "id": "resp_0",
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Ack 0"}]}],
        "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    }
    (ex0 / "request.training.json.gz").write_bytes(gzip.compress(json.dumps(req0).encode("utf-8")))
    (ex0 / "response.training.body.gz").write_bytes(gzip.compress(json.dumps(resp0).encode("utf-8")))
    (ex0 / "meta.json").write_text(json.dumps({"model": "gpt-5.4", "status": "completed"}))

    ex1 = sdir / "codex_responses" / "exchange_0001"
    ex1.mkdir(parents=True, exist_ok=True)
    req1 = {
        "model": "gpt-5.4",
        "instructions": "Sys",
        "input": [
            *req0["input"],
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Ack 0"}]},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Turn 1"}]},
        ],
        "tools": [],
    }
    resp1 = {
        "id": "resp_1",
        "status": "completed",
        "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Ack 1"}]}],
        "usage": {"input_tokens": 140, "output_tokens": 15, "total_tokens": 155},
    }
    (ex1 / "request.training.json.gz").write_bytes(gzip.compress(json.dumps(req1).encode("utf-8")))
    (ex1 / "response.training.body.gz").write_bytes(gzip.compress(json.dumps(resp1).encode("utf-8")))
    (ex1 / "meta.json").write_text(json.dumps({"model": "gpt-5.4", "status": "completed"}))

    store_root = tmp_path / "pq_multi"
    rec = ingest_session(sdir)
    ParquetStore(store_root).write_episode(rec)

    # 1. Multi-exchange listing & retrieval must map cleanly to 1-based [1, 2] without collision
    wires = list_episode_wire_files(store_root, rec.episode_key)
    assert [w["index"] for w in wires] == [1, 2]
    assert [w["exchange_id"] for w in wires] == ["exchange_0000", "exchange_0001"]
    w1 = read_episode_wire_request(store_root, 1, episode_key=rec.episode_key)
    w2 = read_episode_wire_request(store_root, 2, episode_key=rec.episode_key)
    assert w1["exchange_id"] == "exchange_0000"
    assert w2["exchange_id"] == "exchange_0001"

    # 2. Wire dict round-trip with media_blobs and depth_observations preserves binary data
    bundle = load_episode_bundle(store_root, rec.episode_key, include_media=True)
    assert bundle.media_blobs and len(bundle.media_blobs) == 1
    depth = DepthObservation(
        obs_id="d_0",
        camera="agentview",
        width=2,
        height=2,
        encoding="uint16_mm_png",
        data=b"\x01\x02\x03\x04",
    )
    bundle_with_depth = type(bundle)(
        episode_key=bundle.episode_key,
        episode_file_key=bundle.episode_file_key,
        revision=bundle.revision,
        scalars=bundle.scalars,
        trajectory=bundle.trajectory,
        exchanges=bundle.exchanges,
        media_blobs=bundle.media_blobs,
        image_observations=bundle.image_observations,
        depth_observations=[depth],
        extra=bundle.extra,
    )
    wire_payload = _bundle_to_wire_dict(bundle_with_depth, include_media=True)
    restored = _bundle_from_wire_dict(wire_payload)
    assert restored.media_blobs is not None and restored.media_blobs[0].data == bundle.media_blobs[0].data
    assert restored.depth_observations is not None and restored.depth_observations[0].data == b"\x01\x02\x03\x04"

    # 3. 1-based indexing parity between raw_session and Parquet (0 must not alias to 1)
    raw_wires = list_episode_wire_files(sdir)
    assert [w["index"] for w in raw_wires] == [1, 2]
    assert [w["raw_index"] for w in raw_wires] == [0, 1]
    assert read_episode_wire_request(sdir, 1)["input"][0]["content"][0]["text"] == "Turn 0"
    assert read_episode_wire_request(sdir, 2)["input"][-1]["content"][0]["text"] == "Turn 1"
    with pytest.raises(FileNotFoundError):
        read_episode_wire_request(store_root, 0, episode_key=rec.episode_key)


def test_reader_path_traversal_guards_and_atif_dir_video(tmp_path: Path) -> None:
    """Reject traversal in ATIF store episode keys and video_relpath; serve valid sibling viz/videos mp4."""
    sdir = _build_minimal_codex_session(tmp_path / "sess_sec")
    rec = ingest_session(sdir)

    store_dir = tmp_path / "atif_store"
    atif_res = write_atif_directory(rec, store_dir)
    ep_dir = atif_res.target_dir
    # Place a valid mp4 under store_dir/viz/videos/ep_safe.mp4 and link it via video_relpath
    vid_path = store_dir / "viz" / "videos" / "ep_safe.mp4"
    vid_path.parent.mkdir(parents=True, exist_ok=True)
    vid_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    traj = json.loads((ep_dir / "trajectory.json").read_text(encoding="utf-8"))
    traj.setdefault("extra", {}).setdefault("viz", {})["video_relpath"] = "viz/videos/ep_safe.mp4"
    (ep_dir / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")

    # Serving video from ep_dir resolves sibling store_dir/viz/videos/ep_safe.mp4 safely
    vbytes, vmime = load_episode_media(ep_dir, "rollout.mp4")
    assert vmime == "video/mp4"
    assert vbytes.startswith(b"\x00\x00\x00\x18ftypmp42")

    # Traversal episode_key escaping atif/ must fail
    outside = store_dir / "escaped"
    outside.mkdir(parents=True, exist_ok=True)
    (outside / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")
    with pytest.raises(KeyError):
        load_episode_bundle(store_dir, episode_key="../escaped")

    # Traversal video_relpath must not read files outside store root
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"SECRET_OUTSIDE")
    traj["extra"]["viz"]["video_relpath"] = "../../../secret.mp4"
    (ep_dir / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_episode_media(ep_dir, "rollout.mp4")

