"""D5 §1 tests: high-performance Parquet storage, exact slice sizing, batch commits, ReaderPool LRU, DuckDB sandbox, grouped verify, and legacy store regression."""

from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from traj_store.config import StorageConfig
from traj_store.exporter import export_dataset
from traj_store.ingest import ingest_session
from traj_store.media import MediaRegistry
from traj_store.raw_writer import verify_raw_dir, write_raw_session
from traj_store.reader import _SCALAR_FIELDS, load_episode_media
from traj_store.saver import pack_run, pack_session
from traj_store.storage import (
    EPISODE_SCALAR_COLUMNS,
    MANIFEST_ARROW_SCHEMA,
    ParquetStore,
    ReaderPool,
    TrajectoryReader,
    compact_store,
    compute_store_disk_bytes,
)
from traj_store.storage.parquet_store import _measure_sliced_row_bytes
from traj_store.verifier import verify_store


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


def _build_session(
    sess_dir: Path,
    *,
    num_images: int = 1,
    color_seed: int = 10,
    image_ref_key: str = "$pi_rua_image",
    tools_sha: str = "sha_d5_test",
) -> Path:
    img_paths: list[str] = []
    for i in range(num_images):
        rel = f"images/obs_{i:02d}.png"
        _make_png(
            sess_dir / rel,
            ((color_seed + i * 7) % 255, (color_seed + i * 13) % 255, (color_seed + i * 29) % 255),
            size=(64, 64),
        )
        img_paths.append(rel)

    (sess_dir / "effective_harness.json").write_text(
        json.dumps(
            {
                "resolved_harness_sha256": "h_d5",
                "effective_tools_sha256": tools_sha,
                "effective_prompt_sha256": "p_d5",
                "effective_skills": ["rgb-grounding"],
                "allowed_native_tools": [],
                "oracle_assisted": False,
                "provenance": {"pi_rua_version": "0.2.0+test"},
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
                        "output": {"snapshot_id": "a" * 64, "state": {"native_steps": 0}},
                        "images": [{"name": f"cam_{i}", "path": p} for i, p in enumerate(img_paths)],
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
        "instructions": "Control the robot.",
        "tools": tools,
        "input": [{"type": "message", "role": "user", "content": "Pick the mug."}],
    }
    out0 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Inspect scene."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Capturing."}]},
        {"type": "function_call", "call_id": "c1", "name": "capture_scene", "arguments": '{"cameras":["agentview"]}'},
    ]
    _write_gz(wire / "exchange_0000" / "request.training.json.gz", json.dumps(req0).encode())
    _write_gz(
        wire / "exchange_0000" / "response.training.body.gz",
        _codex_sse("r0", out0, {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}),
    )
    (wire / "exchange_0000" / "meta.json").write_text(json.dumps({"index": 0, "status": 200, "complete": True}))

    fco_blocks: list[dict[str, Any]] = [{"type": "input_text", "text": "Captured observations:"}]
    for p in img_paths:
        fco_blocks.append({"type": "input_image", "image_url": {image_ref_key: p, "media_type": "image/png"}})

    req1 = {
        "model": "qwen3.8-flash",
        "instructions": "Control the robot.",
        "tools": tools,
        "input": req0["input"] + out0 + [{"type": "function_call_output", "call_id": "c1", "output": fco_blocks}],
    }
    out1 = [
        {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Task complete."}]},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done."}]},
    ]
    _write_gz(wire / "exchange_0001" / "request.training.json.gz", json.dumps(req1).encode())
    _write_gz(
        wire / "exchange_0001" / "response.training.body.gz",
        _codex_sse("r1", out1, {"input_tokens": 180, "output_tokens": 15, "total_tokens": 195}),
    )
    (wire / "exchange_0001" / "meta.json").write_text(json.dumps({"index": 1, "status": 200, "complete": True}))
    return sess_dir


def test_scalar_fields_aligned_with_schema() -> None:
    assert set(_SCALAR_FIELDS) == set(EPISODE_SCALAR_COLUMNS)
    assert len(_SCALAR_FIELDS) == len(EPISODE_SCALAR_COLUMNS)


def test_exact_arrow_sliced_row_bytes_and_compact_disk_bytes(tmp_path: Path) -> None:
    # 10 rows sharing one underlying nested list<struct<data: large_binary>> buffer (~10 MB total, 1 MB/row),
    # mirroring EPISODE_ARROW_SCHEMA's `media_blobs` column where PyArrow slice().nbytes overcounts the whole child buffer!
    payloads = [bytes([i % 256]) * 1_000_000 for i in range(10)]
    nested_type = pa.list_(pa.struct([("data", pa.large_binary())]))
    table = pa.table(
        {
            "key": pa.array([f"ep_{i}" for i in range(10)], type=pa.string()),
            "media_blobs": pa.array([[{"data": p}] for p in payloads], type=nested_type),
        }
    )
    row_slice = table.slice(3, 1)
    # Underlying child buffer is shared across all 10 rows (~10 MB), while exact offset-diff sizing is ~1 MB
    shared_buf_bytes = sum(
        buf.size for buf in row_slice.column("media_blobs").chunk(0).buffers() if buf is not None
    )
    exact_bytes = _measure_sliced_row_bytes(row_slice)
    assert shared_buf_bytes > 5_000_000
    assert 990_000 <= exact_bytes <= 1_020_000

    # Verify compact_store + compute_store_disk_bytes match exact physical st_size (0 B error)
    store_root = tmp_path / "store"
    store = ParquetStore(store_root)
    records = []
    for i in range(6):
        sdir = _build_session(tmp_path / f"sess_{i}", color_seed=20 + i)
        records.append(ingest_session(sdir, run_meta={"run_id": "r_cmp", "episode_id": f"ep_{i}"}))
    batch_res = store.write_episodes(records)
    assert len(batch_res.written) == 6
    assert batch_res.manifest_version == 1

    cmp_rep = compact_store(store_root, shard_size=10, row_group_rows=6, max_row_group_mb=64)
    assert cmp_rep.episodes_compacted == 6
    assert len(cmp_rep.shards_written) == 1

    shard_file = store_root / "data" / cmp_rep.shards_written[0]
    pf = pq.ParquetFile(shard_file)
    assert pf.num_row_groups == 1
    with TrajectoryReader(store_root) as reader:
        assert compute_store_disk_bytes(reader.list_episodes()) == shard_file.stat().st_size

    # Verify manifest carries shard_file_size_bytes and episode_payload_bytes
    manifest_tbl = pq.read_table(store_root / "data" / "manifests" / f"v{cmp_rep.new_manifest_version:06d}.parquet")
    assert "shard_file_size_bytes" in manifest_tbl.schema.names
    assert "episode_payload_bytes" in manifest_tbl.schema.names
    assert manifest_tbl.column("shard_file_size_bytes")[0].as_py() == shard_file.stat().st_size


def test_pack_run_single_manifest_commit_and_single_save_report_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "run_batch"
    for i in range(8):
        sdir = run_dir / "episodes" / f"ep_{i:02d}" / "attempt_001" / "artifacts" / "runs" / f"sess_{i:02d}"
        _build_session(sdir, color_seed=i * 11)

    save_report_writes = 0
    import traj_store.saver as saver_mod

    orig_atomic_write_json = saver_mod.atomic_write_json

    def _counting_atomic_write_json(path: Path, data: Any) -> None:
        nonlocal save_report_writes
        if Path(path).name == "save_report.json":
            save_report_writes += 1
        orig_atomic_write_json(path, data)

    monkeypatch.setattr(saver_mod, "atomic_write_json", _counting_atomic_write_json)

    store_root = tmp_path / "packed_store"
    rep = pack_run(
        run_dir,
        store_root,
        compact_after=False,
        config=StorageConfig(outputs=["atif"], video=False),
    )
    assert rep.ok
    assert rep.succeeded_count == 8

    # Exactly ONE manifest version created for all 8 episodes + ONE save_report.json write!
    manifests = sorted((store_root / "data" / "manifests").glob("v*.parquet"))
    assert len(manifests) == 1
    assert save_report_writes == 1

    # Unified sha256 matches episode_content_sha256
    report_data = json.loads((store_root / "save_report.json").read_text(encoding="utf-8"))
    with TrajectoryReader(store_root) as reader:
        for row in reader.list_episodes():
            ep_key = str(row["episode_key"])
            assert report_data["episodes"][ep_key]["outputs"]["atif"]["sha256"] == row["episode_content_sha256"]


def test_reader_pool_lru_blob_cache_and_stdio_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sdir = _build_session(tmp_path / "sess_30imgs", num_images=30, color_seed=5)
    store_root = tmp_path / "store_30"
    res = pack_session(
        sdir,
        store_root,
        run_meta={"run_id": "r_media", "episode_id": "ep_30"},
        config=StorageConfig(outputs=["atif"], video=False),
    )
    assert res.ok

    rg_reads = 0
    orig_read_rg = pq.ParquetFile.read_row_group

    def _counting_rg(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal rg_reads
        rg_reads += 1
        return orig_read_rg(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _counting_rg)

    with TrajectoryReader(store_root) as reader:
        bundle = reader.get_episode(res.episode_key, include_media=False)
        blob_ids = [obs.blob_id for obs in bundle.image_observations]
        assert len(blob_ids) == 30
        rg_reads_before_media = rg_reads
        # Read all 30 blobs via get_blob_bytes -> only ONE read_row_group for all 30 blobs!
        for bid in blob_ids:
            raw, mt = reader.get_blob_bytes(res.episode_key, bid)
            assert mt == "image/png"
            assert raw.startswith(b"\x89PNG")
    assert rg_reads - rg_reads_before_media == 1

    # ReaderPool + load_episode_media reuse cached Row Group
    ReaderPool.clear_default()
    raw0, mt0 = load_episode_media(store_root, blob_ids[0], episode_key=res.episode_key)
    assert mt0 == "image/png"
    assert raw0.startswith(b"\x89PNG")
    ReaderPool.clear_default()

    # Persistent _TrajHelperWorker stdio protocol test
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{Path(__file__).resolve().parents[1]}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.Popen(
        [sys.executable, "-m", "traj_store.reader", "--stdio-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"op": "episodes", "store_root": str(store_root)}) + "\n")
        proc.stdin.flush()
        resp1 = json.loads(proc.stdout.readline())
        assert resp1["ok"] is True
        assert len(resp1["payload"]["episodes"]) == 1

        proc.stdin.write(
            json.dumps(
                {
                    "op": "media",
                    "store_root": str(store_root),
                    "episode_key": res.episode_key,
                    "ref": f"media://{blob_ids[5]}",
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        resp2 = json.loads(proc.stdout.readline())
        assert resp2["ok"] is True
        assert resp2["payload"]["media_type"] == "image/png"

        proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
        proc.stdin.flush()
        resp3 = json.loads(proc.stdout.readline())
        assert resp3["ok"] is True
        proc.wait(timeout=10)
        assert proc.returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()


def test_duckdb_sandbox_and_default_no_media_view(tmp_path: Path) -> None:
    sdir = _build_session(tmp_path / "sess_sql", num_images=2)
    store_root = tmp_path / "store_sql"
    pack_session(
        sdir,
        store_root,
        run_meta={"run_id": "r_sql", "episode_id": "ep_sql"},
        config=StorageConfig(outputs=["atif"], video=False),
    )

    with TrajectoryReader(store_root) as reader:
        rows = reader.query_sql("SELECT * FROM episodes")
        assert len(rows) == 1
        assert "media_blobs" not in rows[0]
        assert "episode_key" in rows[0]

        media_rows = reader.query_sql("SELECT episode_key, len(media_blobs) AS n FROM episodes_with_media")
        assert media_rows[0]["n"] == 2

        # External file access must be blocked by DuckDB sandbox
        with pytest.raises(duckdb.Error):
            reader.query_sql("SELECT * FROM read_csv_auto('/etc/hosts')")


def test_grouped_verify_store_reads_each_row_group_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store_root = tmp_path / "store_grouped"
    store = ParquetStore(store_root)
    records = [
        ingest_session(
            _build_session(tmp_path / f"sg_{i}", color_seed=30 + i),
            run_meta={"run_id": "r_grp", "episode_id": f"ep_{i:02d}"},
        )
        for i in range(10)
    ]
    store.write_episodes(records)
    cmp_rep = compact_store(store_root, shard_size=10, row_group_rows=5, max_row_group_mb=64)
    assert cmp_rep.episodes_compacted == 10
    assert pq.ParquetFile(store_root / "data" / cmp_rep.shards_written[0]).num_row_groups == 2

    rg_reads = 0
    orig_read_rg = pq.ParquetFile.read_row_group

    def _counting_rg(self: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal rg_reads
        rg_reads += 1
        return orig_read_rg(self, *args, **kwargs)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", _counting_rg)
    ver_rep = verify_store(store_root)
    assert ver_rep.ok
    # 10 episodes across 2 Row Groups -> exactly 2 read_row_group calls!
    assert rg_reads == 2


def test_raw_writer_commit_only_and_media_registry_single_open(tmp_path: Path) -> None:
    sdir = _build_session(tmp_path / "sess_raw", num_images=2)
    dst_raw = tmp_path / "raw_out"
    res = write_raw_session(
        sdir,
        dst_raw,
        run_id="r_raw",
        episode_id="ep_raw",
        link_mode="copy",
        sync_policy="commit_only",
    )
    assert res.file_count > 0
    ok, issues = verify_raw_dir(res.raw_dir)
    assert ok, issues

    # MediaRegistry O(1) lookup + deduplication
    reg = MediaRegistry()
    p0 = sdir / "images" / "obs_00.png"
    b1 = reg.register_file(p0)
    b2 = reg.register_file(p0)
    assert b1.blob_id == b2.blob_id
    assert len(reg.blobs) == 1
    obs = reg.add_observation(
        blob_id=b1.blob_id,
        source_role="tool_output",
        step_id=2,
        tool_call_id="c1",
        camera="agentview",
        snapshot_id="a" * 64,
    )
    assert reg.get_blob(b1.blob_id) is b1
    assert reg.find_parent_observation("a" * 64, "agentview") is obs


def test_legacy_29_column_manifest_and_legacy_atif_extra_backward_compat(tmp_path: Path) -> None:
    """D5 §5.3 redline #1: legacy 29-col manifest + legacy trajectory.extra + $uni_robot_agent_image."""
    sdir = _build_session(
        tmp_path / "sess_legacy",
        num_images=2,
        image_ref_key="$uni_robot_agent_image",
    )
    rec = ingest_session(
        sdir,
        run_meta={"run_id": "r_leg", "episode_id": "ep_leg"},
        embed_legacy_atif_extra=True,
    )
    assert "exchanges" in rec.trajectory["extra"]
    assert "image_observations" in rec.trajectory["extra"]
    assert "tool_definitions" in rec.trajectory["agent"]["extra"]

    store_root = tmp_path / "legacy_store"
    store = ParquetStore(store_root)
    store.write_episode(rec)

    # Downgrade manifest parquet to the legacy 29-column schema (drop shard_file_size_bytes & episode_payload_bytes)
    manifest_path = store_root / "data" / "manifests" / "v000001.parquet"
    tbl = pq.read_table(manifest_path)
    legacy_cols = [
        name
        for name in MANIFEST_ARROW_SCHEMA.names
        if name not in {"shard_file_size_bytes", "episode_payload_bytes"}
    ]
    pq.write_table(tbl.select(legacy_cols), manifest_path)
    assert "shard_file_size_bytes" not in pq.read_schema(manifest_path).names

    # New reader, media fetch, disk size, SQL, verifier, compact, and qwen3_sft export ALL work seamlessly!
    with TrajectoryReader(store_root) as reader:
        eps = reader.list_episodes()
        assert len(eps) == 1
        bundle = reader.get_episode(rec.episode_key, include_media=True)
        assert len(bundle.exchanges) == 2
        assert len(bundle.image_observations) == 2
        raw, mt = reader.get_blob_bytes(rec.episode_key, bundle.image_observations[0].blob_id)
        assert mt == "image/png" and raw.startswith(b"\x89PNG")
        sql_rows = reader.query_sql("SELECT episode_key, num_turns FROM episodes")
        assert sql_rows[0]["episode_key"] == rec.episode_key
        assert compute_store_disk_bytes(eps) > 0

    assert verify_store(store_root).ok

    exp_rep = export_dataset(
        [store_root],
        tmp_path / "exp_legacy_qwen3",
        fmt="qwen3_sft",
        only_success=True,
        image_path_mode="relative",
    )
    assert exp_rep.exported_episodes == 1
    assert exp_rep.dataset_path is not None
    sample = json.loads(exp_rep.dataset_path.read_text(encoding="utf-8").splitlines()[0])
    assert sample["source"] == "qwen3_5_multimodal_chat"
    assert all(not Path(img).is_absolute() for img in sample["images"])


def test_verify_store_and_reader_reject_tampered_data_relpath_and_symlink_escape(tmp_path: Path) -> None:
    import shutil

    from traj_store.storage import CorruptedParquetError

    sdir = _build_session(tmp_path / "sess_sec", num_images=1)
    rec = ingest_session(sdir, run_meta={"run_id": "r_sec", "episode_id": "ep_sec"})

    # 1. Tampered traversal data_relpath ("../../outside.parquet") must be rejected by verify_store & readers
    store_trav = tmp_path / "store_trav"
    res = ParquetStore(store_trav).write_episode(rec)
    outside = tmp_path / "outside.parquet"
    shutil.copyfile(store_trav / "data" / res.data_relpath, outside)

    manifest_path = store_trav / "data" / "manifests" / "v000001.parquet"
    m_rows = pq.read_table(manifest_path).to_pylist()
    m_rows[0]["data_relpath"] = "../../outside.parquet"
    pq.write_table(
        pa.Table.from_pydict({c: [m_rows[0][c]] for c in MANIFEST_ARROW_SCHEMA.names}, schema=MANIFEST_ARROW_SCHEMA),
        manifest_path,
    )

    v_trav = verify_store(store_trav)
    assert not v_trav.ok
    assert any("Unsafe" in e or "escape" in e or "outside" in e for e in v_trav.errors)
    with pytest.raises(CorruptedParquetError):
        TrajectoryReader(store_trav)
    with pytest.raises(CorruptedParquetError):
        compact_store(store_trav)

    # 2. Symlink inside data/_staging pointing outside data/ must be rejected by verify_store, reader, and compact_store
    store_sym = tmp_path / "store_sym"
    res_sym = ParquetStore(store_sym).write_episode(rec)
    real_staged = store_sym / "data" / res_sym.data_relpath
    real_staged.unlink()
    os.symlink(outside, real_staged)

    v_sym = verify_store(store_sym)
    assert not v_sym.ok
    assert any("symlink" in e.lower() or "escape" in e.lower() for e in v_sym.errors)
    with TrajectoryReader(store_sym) as reader:
        with pytest.raises(CorruptedParquetError):
            reader.get_episode(rec.episode_key)
        with pytest.raises(CorruptedParquetError):
            reader.query_sql("SELECT episode_key FROM episodes")
    with pytest.raises(CorruptedParquetError):
        compact_store(store_sym)


def test_traj_helper_worker_drains_large_stderr_without_deadlock_and_surfaces_on_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import traj_store.reader as reader_mod

    orig_popen = subprocess.Popen

    # Case A: child emits >256 KiB on stderr (exceeds Linux 64 KiB pipe buffer) before answering on stdout
    noisy_script = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'shutdown':\n"
        "        sys.stdout.write(json.dumps({'ok': True, 'payload': {'bye': True}}) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "        break\n"
        "    for i in range(300):\n"
        "        sys.stderr.write(f'warn-{i:04d}-' + ('X' * 1000) + '\\n')\n"
        "    sys.stderr.flush()\n"
        "    sys.stdout.write(json.dumps({'ok': True, 'payload': {'answered': True}}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )

    def _spawn_noisy(*_args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        return orig_popen([sys.executable, "-c", noisy_script], **kwargs)

    monkeypatch.setenv("TRAJ_STORE_READER_TIMEOUT_S", "5.0")
    monkeypatch.setattr(reader_mod, "_find_traj_tools_python", lambda: Path(sys.executable))
    monkeypatch.setattr(reader_mod.subprocess, "Popen", _spawn_noisy)

    worker = reader_mod._TrajHelperWorker(idle_timeout_s=30.0)
    try:
        payload = worker.call({"op": "ping"})
        assert payload == {"answered": True}
    finally:
        worker.close()
    assert worker._stderr_thread is None

    # Case B: child emits diagnostic stderr and exits unexpectedly without replying on stdout
    crash_script = (
        "import sys\n"
        "sys.stdin.readline()\n"
        "sys.stderr.write('BOOM_HELPER_STDERR_MARKER\\n')\n"
        "sys.stderr.flush()\n"
        "sys.exit(2)\n"
    )

    def _spawn_crash(*_args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        return orig_popen([sys.executable, "-c", crash_script], **kwargs)

    monkeypatch.setattr(reader_mod.subprocess, "Popen", _spawn_crash)
    crash_worker = reader_mod._TrajHelperWorker(idle_timeout_s=30.0)
    try:
        with pytest.raises(RuntimeError, match="BOOM_HELPER_STDERR_MARKER") as exc_info:
            crash_worker.call({"op": "ping"})
        assert isinstance(exc_info.value.__cause__, EOFError)
    finally:
        crash_worker.close()


def test_reader_pool_keys_by_actual_manifest_version_and_evicts_superseded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import traj_store.storage.parquet_store as ps_mod

    store_root = tmp_path / "store_pool_ver"
    store = ParquetStore(store_root)
    pool = ReaderPool(max_readers=4)
    rec1 = ingest_session(
        _build_session(tmp_path / "sp_1", color_seed=41),
        run_meta={"run_id": "r_pool", "episode_id": "ep_01"},
    )
    store.write_episode(rec1)
    r1 = pool.get(store_root)
    assert r1.manifest_version == 1
    r1.get_episode(rec1.episode_key)  # populate _pf_pool
    assert len(r1._pf_pool) == 1
    r1_closed = False
    orig_close = r1.close

    def _track_close() -> None:
        nonlocal r1_closed
        r1_closed = True
        orig_close()

    monkeypatch.setattr(r1, "close", _track_close)

    for i in range(2, 4):
        rec = ingest_session(
            _build_session(tmp_path / f"sp_{i}", color_seed=40 + i),
            run_meta={"run_id": "r_pool", "episode_id": f"ep_{i:02d}"},
        )
        store.write_episode(rec)

    # Simulate TOCTOU race: ReaderPool.get() sees CURRENT=v2, while TrajectoryReader opens v3
    orig_read_ptr = ps_mod._read_current_pointer
    calls = {"n": 0}

    def _racy_ptr(data_dir: Path) -> dict[str, Any] | None:
        calls["n"] += 1
        if calls["n"] == 1:
            return {"version": 2, "manifest_relpath": "manifests/v000002.parquet"}
        return orig_read_ptr(data_dir)

    monkeypatch.setattr(ps_mod, "_read_current_pointer", _racy_ptr)
    try:
        r3 = pool.get(store_root)
        assert r3.manifest_version == 3
        resolved = store_root.resolve()
        assert list(pool._readers.keys()) == [(resolved, 3)]
        assert r1_closed is True
        assert len(r1._pf_pool) == 0

        # Subsequent get() hits cached (resolved, 3) instead of opening a duplicate reader
        r3_again = pool.get(store_root)
        assert r3_again is r3
    finally:
        pool.close_all()

