"""Phase 2 tests: versioned Parquet store, single-writer lock, crash recovery, concurrent reader isolation, GC, and leaf codecs."""

from __future__ import annotations

import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from PIL import Image
from traj_store.config import make_episode_file_key, make_episode_key, utc_now_iso
from traj_store.media import MediaRegistry
from traj_store.models import (
    EpisodeRecord,
    ExchangeInputRef,
    ExchangeRecord,
    ExchangeUsage,
    compute_episode_content_sha256,
    validate_atif_dict,
)
from traj_store.storage import (
    EpisodeConflictError,
    ParquetStore,
    TrajectoryReader,
    compact_store,
    gc_store,
)


def _make_png(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_episode(
    *,
    run_id: str = "run1",
    episode_id: str = "ep_000",
    attempt_id: str = "attempt_001",
    task: str = "task_a",
    task_success: bool | None = True,
    tokens: int | None = 1000,
    color: tuple[int, int, int] = (10, 20, 30),
    image_size: tuple[int, int] = (32, 32),
    message_text: str = "Done.",
) -> EpisodeRecord:
    reg = MediaRegistry()
    blob = reg.register_bytes(_make_png(color, size=image_size))
    reg.add_observation(
        blob_id=blob.blob_id,
        source_role="tool_output",
        step_id=3,
        tool_call_id="c1",
        camera="agentview",
        snapshot_id="a" * 64,
        short_snapshot_id="s1",
        calibration_precision="float64_raw",
        calibration_dict={"intrinsic_K": [[300.0, 0.0, 16.0], [0.0, 300.0, 16.0], [0.0, 0.0, 1.0]]},
    )
    ep_key = make_episode_key(run_id, episode_id, attempt_id)
    ep_fkey = make_episode_file_key(run_id, episode_id, attempt_id)
    traj = {
        "schema_version": "ATIF-v1.8",
        "session_id": ep_key,
        "agent": {"name": "uni-robot-agent", "version": "0.1.1", "model_name": "deepseek-flash"},
        "steps": [
            {"step_id": 1, "source": "system", "message": "Sys"},
            {"step_id": 2, "source": "user", "message": "Do task"},
            {
                "step_id": 3,
                "source": "agent",
                "message": message_text,
                "tool_calls": [{"tool_call_id": "c1", "function_name": "capture_scene", "arguments": {}}],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "c1",
                            "content": [
                                {"type": "image", "source": {"media_type": "image/png", "path": "media://blob_0000"}}
                            ],
                        }
                    ]
                },
            },
        ],
        "extra": {
            "run_id": run_id,
            "episode_id": episode_id,
            "attempt_id": attempt_id,
            "episode_file_key": ep_fkey,
            "content_versions": {},
        },
    }
    validate_atif_dict(traj)
    exchanges = [
        ExchangeRecord(
            exchange_index=0,
            exchange_id="exchange_0000",
            input_refs=[
                ExchangeInputRef(kind="step_message", step_id=1, role="system"),
                ExchangeInputRef(kind="step_message", step_id=2, role="user"),
            ],
            output_step_id=3,
            usage=ExchangeUsage(input_tokens=tokens, output_tokens=50, total_tokens=(tokens + 50 if tokens else None)),
        )
    ]
    extra = {"video_relpath": None}
    content_sha = compute_episode_content_sha256(
        trajectory=traj,
        exchanges=exchanges,
        media_blobs=reg.blobs,
        image_observations=reg.observations,
        depth_observations=[],
        extra=extra,
    )
    return EpisodeRecord(
        episode_key=ep_key,
        episode_file_key=ep_fkey,
        episode_content_sha256=content_sha,
        revision=1,
        run_id=run_id,
        episode_id=episode_id,
        attempt_id=attempt_id,
        benchmark="libero",
        suite="libero_goal",
        task=task,
        seed=0,
        repeat=0,
        model="deepseek-flash",
        backend="codex",
        protocol="direct_rgb_compact_v2",
        harness_schema_version=2,
        resolved_harness_sha256="hsha",
        effective_tools_sha256="tsha",
        effective_prompt_sha256="psha",
        completeness="wire_complete",
        calibration_precision="float64_raw",
        alignment_matched=1,
        alignment_ambiguous=0,
        alignment_unmatched=0,
        task_success=task_success,
        accepted=True,
        trainable=True,
        oracle_assisted=False,
        reward=1.0 if task_success else 0.0,
        num_turns=1,
        num_tool_calls=1,
        num_steps=10,
        num_media_blobs=len(reg.blobs),
        num_image_observations=len(reg.observations),
        total_tokens=(tokens + 50 if tokens is not None else None),
        cumulative_input_tokens=tokens,
        peak_prompt_tokens=tokens,
        cached_tokens=0 if tokens is not None else None,
        output_tokens=50 if tokens is not None else None,
        reasoning_tokens=None,
        billing_http_attempts=1,
        usage_unknown_attempts=0 if tokens is not None else 1,
        elapsed_s=12.5,
        created_at_utc=utc_now_iso(),
        trajectory=traj,
        exchanges=exchanges,
        content_versions={},
        media_blobs=reg.blobs,
        image_observations=reg.observations,
        depth_observations=[],
        extra=extra,
    )


def _assert_leaf_codecs(parquet_path: Path) -> None:
    pf = pq.ParquetFile(parquet_path)
    rg = pf.metadata.row_group(0)
    seen_blob_data = False
    seen_traj_json = False
    for idx in range(rg.num_columns):
        col = rg.column(idx)
        path = col.path_in_schema
        if path.startswith("media_blobs.") and path.endswith(".data"):
            assert col.compression == "UNCOMPRESSED", f"Expected UNCOMPRESSED for {path}, got {col.compression}"
            seen_blob_data = True
        else:
            assert col.compression == "ZSTD", f"Expected ZSTD for {path}, got {col.compression}"
            if path == "trajectory_json":
                seen_traj_json = True
    assert seen_blob_data and seen_traj_json


def test_leaf_compression_metadata_idempotency_conflict_and_overwrite(tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    store = ParquetStore(store_root)
    ep1 = _make_episode(episode_id="ep_001", tokens=500, color=(1, 2, 3), message_text="v1")

    res1 = store.write_episode(ep1)
    assert not res1.skipped
    assert res1.revision == 1
    assert res1.manifest_version == 1
    _assert_leaf_codecs(store.data_dir / res1.data_relpath)

    # Identical content -> idempotent skip!
    res1_dup = store.write_episode(ep1)
    assert res1_dup.skipped is True
    assert res1_dup.manifest_version == 1

    # Different content without overwrite -> EpisodeConflictError
    ep1_v2 = _make_episode(episode_id="ep_001", tokens=999, color=(4, 5, 6), message_text="v2")
    with pytest.raises(EpisodeConflictError):
        store.write_episode(ep1_v2, overwrite=False)

    # Compact v1 into an immutable shard first, then overwrite with v2!
    c_rep = compact_store(store_root, shard_size=10, row_group_rows=2)
    assert c_rep.episodes_compacted == 1
    assert len(c_rep.shards_written) == 1
    _assert_leaf_codecs(store.data_dir / c_rep.shards_written[0])

    # Overwrite writes immutable _r2.parquet without mutating shard_0000
    res2 = store.write_episode(ep1_v2, overwrite=True)
    assert not res2.skipped
    assert res2.revision == 2
    assert res2.data_relpath.endswith("_r2.parquet")

    reader = TrajectoryReader(store_root)
    assert len(reader.list_episodes()) == 1
    # DuckDB SEMI JOIN returns ONLY revision 2 (zero duplicate rev 1 from immutable shard!)
    rows = reader.query_sql("SELECT episode_key, revision, cumulative_input_tokens FROM episodes")
    assert rows == [{"episode_key": ep1.episode_key, "revision": 2, "cumulative_input_tokens": 999}]

    # get_episode with include_media=False skips media_blobs; get_blob_bytes reads raw PNG directly
    bundle_nomedia = reader.get_episode(ep1.episode_key, include_media=False)
    assert bundle_nomedia.media_blobs is None
    assert bundle_nomedia.trajectory["steps"][2]["message"] == "v2"
    raw_bytes, mime = reader.get_blob_bytes(ep1.episode_key, "blob_0000")
    assert mime == "image/png"
    assert raw_bytes == ep1_v2.media_blobs[0].data


def test_crash_injection_recovery_for_write_and_compact(tmp_path: Path) -> None:
    store_root = tmp_path / "crash_store"
    store = ParquetStore(store_root)

    ep1 = _make_episode(episode_id="ep_1")
    ep2 = _make_episode(episode_id="ep_2", color=(50, 60, 70))
    ep3 = _make_episode(episode_id="ep_3", color=(80, 90, 100))

    store.write_episode(ep1)

    # 1. Crash after writing immutable data file (manifest & CURRENT untouched!)
    with pytest.raises(RuntimeError, match="Injected crash after writing immutable data file"):
        store.write_episode(ep2, _fail_after="data")

    r_after_data_crash = TrajectoryReader(store_root)
    assert r_after_data_crash.manifest_version == 1
    assert [e["episode_id"] for e in r_after_data_crash.list_episodes()] == ["ep_1"]

    # 2. Retry ep2 -> allocates fresh revision _r2 without overwriting uncommitted _r1, and commits cleanly!
    res2 = store.write_episode(ep2)
    assert res2.revision == 2
    assert res2.manifest_version == 2

    # 3. Crash after writing manifest v3 before CURRENT swap!
    with pytest.raises(RuntimeError, match="Injected crash after writing manifest"):
        store.write_episode(ep3, _fail_after="manifest")

    r_after_manifest_crash = TrajectoryReader(store_root)
    assert r_after_manifest_crash.manifest_version == 2
    assert sorted(e["episode_id"] for e in r_after_manifest_crash.list_episodes()) == ["ep_1", "ep_2"]
    assert (store.data_dir / "manifests" / "v000003.parquet").is_file()

    # 4. Retry ep3 -> skips immutable orphan v3 and commits v4!
    res3 = store.write_episode(ep3)
    assert res3.manifest_version == 4
    r_v4 = TrajectoryReader(store_root)
    assert sorted(e["episode_id"] for e in r_v4.list_episodes()) == ["ep_1", "ep_2", "ep_3"]

    # 5. Crash during compact_store before CURRENT swap -> store stays cleanly at v4
    with pytest.raises(RuntimeError, match="Injected crash"):
        compact_store(store_root, _fail_after="manifest")
    assert TrajectoryReader(store_root).manifest_version == 4

    # 6. Subsequent compact_store succeeds cleanly
    c_ok = compact_store(store_root, shard_size=2, row_group_rows=2)
    assert c_ok.episodes_compacted == 3
    assert len(c_ok.shards_written) == 2
    r_final = TrajectoryReader(store_root)
    assert len(r_final.list_episodes()) == 3

    # 7. GC with older_than_s=0 cleans up all uncommitted orphan staging/shard/manifest files cleanly!
    gc_rep = gc_store(store_root, older_than_s=0.0, keep_manifests=1)
    assert any("v000003.parquet" in p for p in gc_rep.deleted_files)
    assert len(gc_rep.kept_manifests) == 1
    # Reader still reads every episode cleanly after GC!
    r_post_gc = TrajectoryReader(store_root)
    assert len(r_post_gc.query_sql("SELECT episode_key FROM episodes")) == 3


def test_concurrent_reader_isolation_compact_never_deletes_and_delayed_gc(tmp_path: Path) -> None:
    store_root = tmp_path / "iso_store"
    store = ParquetStore(store_root)

    eps = [_make_episode(episode_id=f"ep_{i:02d}", color=(i * 20, 10, 10)) for i in range(5)]
    for ep in eps:
        store.write_episode(ep)

    # Pin reader BEFORE compaction
    pinned_reader = TrajectoryReader(store_root)
    pinned_ver = pinned_reader.manifest_version
    staging_before = sorted((store.data_dir / "_staging").glob("*.parquet"))
    assert len(staging_before) == 5

    # Compact into shards (shard_size=2, row_group_rows=2 -> 3 shards)
    c_rep = compact_store(store_root, shard_size=2, row_group_rows=2)
    assert c_rep.episodes_compacted == 5
    assert len(c_rep.shards_written) == 3

    # CRITICAL P0-3: compact MUST NOT delete old _staging files!
    staging_after = sorted((store.data_dir / "_staging").glob("*.parquet"))
    assert staging_after == staging_before

    # Overwrite ep_00 with new data while pinned_reader is still open
    ep0_new = _make_episode(episode_id="ep_00", color=(255, 255, 0), message_text="updated")
    store.write_episode(ep0_new, overwrite=True)

    # Pinned reader STILL reads original v5 snapshot seamlessly!
    assert pinned_reader.manifest_version == pinned_ver
    b_old = pinned_reader.get_episode(eps[0].episode_key)
    assert b_old.trajectory["steps"][2]["message"] == "Done."
    assert b_old.media_blobs is not None and b_old.media_blobs[0].data == eps[0].media_blobs[0].data

    # Fresh reader sees updated ep_00
    fresh_reader = TrajectoryReader(store_root)
    b_new = fresh_reader.get_episode(eps[0].episode_key)
    assert b_new.trajectory["steps"][2]["message"] == "updated"

    # Drop a residual .tmp file to verify GC cleans it
    stray_tmp = store.data_dir / "_staging" / ".stray.parquet.tmp.1234"
    stray_tmp.write_bytes(b"stray")

    # GC with large older_than_s=3600 skips recent unreferenced files!
    gc_recent = gc_store(store_root, older_than_s=3600.0, keep_manifests=1)
    assert gc_recent.deleted_files == []
    assert len(gc_recent.skipped_recent_files) > 0
    assert stray_tmp.exists()

    # Backdate files so older_than_s=10 matches; test dry_run=True first
    old_mtime = time.time() - 7200
    for p in store.data_dir.rglob("*"):
        if p.is_file():
            os.utime(p, (old_mtime, old_mtime))

    gc_dry = gc_store(store_root, older_than_s=10.0, keep_manifests=1, dry_run=True)
    assert len(gc_dry.deleted_files) > 0
    assert stray_tmp.exists()  # dry_run deletes nothing!

    # Real GC deletes unreferenced _staging files, expired manifests, and stray .tmp
    gc_real = gc_store(store_root, older_than_s=10.0, keep_manifests=1, dry_run=False)
    assert gc_real.deleted_files == gc_dry.deleted_files
    assert not stray_tmp.exists()
    # Active shards & latest ep_00 _r2 staging file MUST still exist and be readable!
    r_check = TrajectoryReader(store_root)
    assert len(r_check.list_episodes()) == 5
    for ep in eps:
        bundle = r_check.get_episode(ep.episode_key)
        assert bundle.media_blobs is not None and len(bundle.media_blobs) == 1


def test_single_writer_lock_under_concurrent_threads_and_oversized_row_group_warning(tmp_path: Path) -> None:
    store_root = tmp_path / "mt_store"
    store = ParquetStore(store_root)
    eps = [_make_episode(episode_id=f"ep_t{i}", color=(i * 15, i * 10, 50)) for i in range(6)]

    def _write(ep: EpisodeRecord) -> int:
        return store.write_episode(ep).manifest_version

    with ThreadPoolExecutor(max_workers=4) as pool:
        versions = list(pool.map(_write, eps))

    assert sorted(versions) == [1, 2, 3, 4, 5, 6]
    reader = TrajectoryReader(store_root)
    assert len(reader.list_episodes()) == 6
    assert len(reader.query_sql("SELECT episode_key FROM episodes")) == 6

    # Verify max_row_group_mb soft cap emits warning for oversized episode without failing
    # Force an oversized episode by creating a 1.1 MB uncompressed-equivalent noisy PNG or setting max_row_group_mb=1 with large payload
    big_ep = _make_episode(episode_id="ep_big", message_text="X" * (1_200_000))
    store.write_episode(big_ep)
    c_rep = compact_store(store_root, shard_size=100, row_group_rows=10, max_row_group_mb=1)
    assert any("exceeds max_row_group_mb" in w for w in c_rep.warnings)
    assert TrajectoryReader(store_root).get_episode(big_ep.episode_key).trajectory["steps"][2]["message"] == "X" * 1_200_000


def test_p0_p1_security_gc_lineage_glob_sandbox_and_saver_compaction_refresh(tmp_path: Path) -> None:
    import duckdb
    import pyarrow as pa
    from traj_store.config import StorageConfig
    from traj_store.models import DepthObservation
    from traj_store.saver import pack_run, pack_session, read_save_report
    from traj_store.storage import MANIFEST_ARROW_SCHEMA, CorruptedParquetError

    # 1. Glob metacharacters in store directory name (`store_[ab]` vs sibling `store_a`) + DuckDB write sandboxing
    sibling = tmp_path / "store_a"
    glob_store = tmp_path / "store_[ab]"
    ParquetStore(sibling).write_episode(_make_episode(episode_id="ep_sibling", tokens=111))
    ParquetStore(glob_store).write_episode(_make_episode(episode_id="ep_target", tokens=222))

    r_glob = TrajectoryReader(glob_store)
    rows = r_glob.query_sql("SELECT episode_id, cumulative_input_tokens FROM episodes")
    assert rows == [{"episode_id": "ep_target", "cumulative_input_tokens": 222}]

    # DuckDB external filesystem access MUST be blocked
    pwn_path = tmp_path / "should_not_exist.csv"
    with pytest.raises(duckdb.PermissionException):
        r_glob.query_sql(f"COPY (SELECT episode_id FROM episodes) TO '{pwn_path}'")
    assert not pwn_path.exists()

    # 2. GC lineage: corrupted uncommitted crash-orphan manifest (ver < current_ver) MUST NOT crash GC or pin garbage
    s_lin = tmp_path / "lineage_store"
    st_lin = ParquetStore(s_lin)
    ep_a = _make_episode(episode_id="ep_a")
    ep_b = _make_episode(episode_id="ep_b", color=(20, 40, 60))
    st_lin.write_episode(ep_a)  # v1
    # Inject a corrupted uncommitted crash orphan v000002.parquet (e.g. partial write before crash)
    orphan_m = st_lin.data_dir / "manifests" / "v000002.parquet"
    orphan_m.write_bytes(b"TRUNCATED_CORRUPT_PARQUET")
    st_lin.write_episode(ep_b)  # commits v3 with parent_version=1!

    # GC with keep_manifests=3 must succeed cleanly and delete the corrupted orphan v2!
    gc_lin = gc_store(s_lin, older_than_s=0.0, keep_manifests=3)
    assert "manifests/v000002.parquet" in gc_lin.deleted_files
    assert not orphan_m.exists()
    assert sorted(gc_lin.kept_manifests) == ["manifests/v000001.parquet", "manifests/v000003.parquet"]

    # 3. GC rejects negative / NaN older_than_s and refuses to delete data when CURRENT's manifest is missing!
    with pytest.raises(ValueError):
        gc_store(s_lin, older_than_s=-1.0)
    with pytest.raises(ValueError):
        gc_store(s_lin, older_than_s=float("nan"))

    cur_manifest_path = st_lin.data_dir / "manifests" / "v000003.parquet"
    saved_bytes = cur_manifest_path.read_bytes()
    cur_manifest_path.unlink()
    staging_before = list((st_lin.data_dir / "_staging").glob("*.parquet"))
    with pytest.raises(CorruptedParquetError):
        gc_store(s_lin, older_than_s=0.0, keep_manifests=1)
    # Zero staging files deleted!
    assert list((st_lin.data_dir / "_staging").glob("*.parquet")) == staging_before
    cur_manifest_path.write_bytes(saved_bytes)

    # 4. Manifest data_relpath path traversal blocked on read
    bad_store = tmp_path / "traversal_store"
    st_bad = ParquetStore(bad_store)
    st_bad.write_episode(ep_a)
    m_path = st_bad.data_dir / "manifests" / "v000001.parquet"
    m_rows = pq.read_table(m_path).to_pylist()
    m_rows[0]["data_relpath"] = "../../outside.parquet"
    bad_tbl = pa.Table.from_pydict(
        {col: [m_rows[0][col]] for col in MANIFEST_ARROW_SCHEMA.names},
        schema=MANIFEST_ARROW_SCHEMA,
    )
    pq.write_table(bad_tbl, m_path)
    with pytest.raises(CorruptedParquetError, match="Unsafe or invalid data_relpath"):
        TrajectoryReader(bad_store)

    # 5. Empty store reader, strict bool/int list_episodes filters, recompact_all, DepthObservation + empty media_blobs
    empty_r = TrajectoryReader(tmp_path / "empty_store")
    assert empty_r.list_episodes() == []
    assert empty_r.query_sql("SELECT COUNT(*) AS n FROM episodes") == [{"n": 0}]

    s_depth = tmp_path / "depth_store"
    ep_empty_media = _make_episode(episode_id="ep_d1", task_success=None, tokens=None)
    ep_empty_media = ep_empty_media.model_copy(
        update={
            "media_blobs": [],
            "image_observations": [],
            "num_media_blobs": 0,
            "num_image_observations": 0,
            "depth_observations": [
                DepthObservation(
                    obs_id="d0",
                    camera="agentview",
                    snapshot_id=None,
                    width=4,
                    height=4,
                    encoding="float32_raw",
                    data=b"\x00" * 64,
                )
            ],
            "seed": 1,
        }
    )
    ParquetStore(s_depth).write_episode(ep_empty_media)
    c_re = compact_store(s_depth, shard_size=10, row_group_rows=1, recompact_all=True)
    assert c_re.episodes_compacted == 1
    r_d = TrajectoryReader(s_depth)
    assert len(r_d.list_episodes(task_success=None)) == 1
    assert r_d.list_episodes(seed=True) == []  # strict bool != int
    with pytest.raises(ValueError, match="Unknown filter columns"):
        r_d.list_episodes(nonexistent_col=1)
    bundle_d = r_d.get_episode(ep_empty_media.episode_key)
    assert bundle_d.media_blobs == []
    assert bundle_d.depth_observations is not None and len(bundle_d.depth_observations) == 1
    assert bundle_d.depth_observations[0].data == b"\x00" * 64

    # 6. pack_run(compact_after=True) refreshes save_report.json to shard path (survives GC!),
    #    and conflict without overwrite does NOT clobber intact complete save_report entry!
    run_dir = tmp_path / "mini_run"
    sess_dir = run_dir / "episodes" / "ep0" / "attempt_001" / "artifacts" / "runs" / "robouse_1"
    sess_dir.mkdir(parents=True)
    (sess_dir / "trajectory.jsonl").write_text(
        json.dumps({"type": "SessionOpened", "instruction": "Test"}) + "\n", encoding="utf-8"
    )
    out_store = tmp_path / "packed_store"
    rep = pack_run(run_dir, out_store, compact_after=True, config=StorageConfig(outputs=["atif"], video=False))
    assert rep.ok
    assert rep.episodes[0].outputs["atif"].path is not None
    assert rep.episodes[0].outputs["atif"].path.startswith("data/shards/")

    gc_store(out_store, older_than_s=0.0, keep_manifests=1)
    sr = read_save_report(out_store)
    assert sr is not None
    atif_path = sr["episodes"][rep.episodes[0].episode_key]["outputs"]["atif"]["path"]
    assert atif_path.startswith("data/shards/")
    assert (out_store / atif_path).is_file()

    # Now mutate session so conflict happens with overwrite=False; intact complete status in save_report MUST survive!
    sr_before = read_save_report(out_store)
    assert sr_before is not None
    # Force a complete status (not partial) by using a tiny raw+atif conflict check on raw output:
    res_raw = pack_session(
        sess_dir,
        out_store,
        run_meta={"run_id": "mini_run", "episode_id": "ep0", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["raw"], video=False),
    )
    assert res_raw.outputs["raw"].status == "complete"
    orig_raw_sha = res_raw.outputs["raw"].sha256
    (sess_dir / "trajectory.jsonl").write_text(
        json.dumps({"type": "SessionOpened", "instruction": "Changed!"}) + "\n", encoding="utf-8"
    )
    res_conflict = pack_session(
        sess_dir,
        out_store,
        run_meta={"run_id": "mini_run", "episode_id": "ep0", "attempt_id": "attempt_001"},
        config=StorageConfig(outputs=["raw"], video=False),
        overwrite=False,
    )
    assert not res_conflict.ok
    sr_after = read_save_report(out_store)
    assert sr_after is not None
    assert sr_after["episodes"][res_raw.episode_key]["outputs"]["raw"]["status"] == "complete"
    assert sr_after["episodes"][res_raw.episode_key]["outputs"]["raw"]["sha256"] == orig_raw_sha


def test_write_episodes_in_batch_duplicate_keys_coalesce_without_orphan_staging(tmp_path: Path) -> None:
    from traj_store.verifier import verify_store

    ep_a = _make_episode(episode_id="ep_dup", color=(10, 20, 30), message_text="first")
    ep_b = _make_episode(episode_id="ep_dup", color=(90, 80, 70), message_text="second")

    # 1. Identical duplicates in one batch -> 1 written, 1 skipped, 0 conflicts, 1 staging file
    s_ident = tmp_path / "dup_ident"
    st_ident = ParquetStore(s_ident)
    res_ident = st_ident.write_episodes([ep_a, ep_a])
    assert len(res_ident.written) == 1
    assert len(res_ident.skipped) == 1
    assert len(res_ident.conflicts) == 0
    assert len(res_ident.written) + len(res_ident.skipped) + len(res_ident.conflicts) == 2
    assert res_ident.skipped[0].data_relpath == res_ident.written[0].data_relpath
    assert res_ident.skipped[0].revision == res_ident.written[0].revision
    assert len(list((st_ident.data_dir / "_staging").glob("*.parquet"))) == 1
    assert verify_store(s_ident).ok

    # 2. Differing duplicates with overwrite=False, on_conflict="raise" -> raises and writes zero staging files
    s_raise = tmp_path / "dup_raise"
    st_raise = ParquetStore(s_raise)
    with pytest.raises(EpisodeConflictError):
        st_raise.write_episodes([ep_a, ep_b], overwrite=False, on_conflict="raise")
    assert not (st_raise.data_dir / "_staging").exists() or not list((st_raise.data_dir / "_staging").glob("*.parquet"))

    # 3. Differing duplicates with overwrite=False, on_conflict="skip" -> first written, second conflict
    s_skip = tmp_path / "dup_skip"
    st_skip = ParquetStore(s_skip)
    res_skip = st_skip.write_episodes([ep_a, ep_b], overwrite=False, on_conflict="skip")
    assert len(res_skip.written) == 1
    assert res_skip.written[0].content_sha256 == ep_a.episode_content_sha256
    assert len(res_skip.skipped) == 0
    assert len(res_skip.conflicts) == 1
    assert len(list((st_skip.data_dir / "_staging").glob("*.parquet"))) == 1
    assert verify_store(s_skip).ok

    # 4. Differing duplicates with overwrite=True -> coalesced to last record, zero orphan staging files
    s_ov = tmp_path / "dup_overwrite"
    st_ov = ParquetStore(s_ov)
    res_ov = st_ov.write_episodes([ep_a, ep_b], overwrite=True)
    assert len(res_ov.written) == 1
    assert res_ov.written[0].content_sha256 == ep_b.episode_content_sha256
    assert len(res_ov.skipped) == 1
    assert len(res_ov.conflicts) == 0
    assert len(list((st_ov.data_dir / "_staging").glob("*.parquet"))) == 1
    assert verify_store(s_ov).ok
    with TrajectoryReader(s_ov) as reader:
        assert reader.get_episode(ep_a.episode_key).trajectory["steps"][2]["message"] == "second"

    # 5. Committed ep_b followed by [ep_a, ep_b] with overwrite=True -> no-op commit, 0 new staging files
    prev_ver = res_ov.manifest_version
    staging_before = sorted((st_ov.data_dir / "_staging").glob("*.parquet"))
    res_noop = st_ov.write_episodes([ep_a, ep_b], overwrite=True)
    assert res_noop.manifest_version == prev_ver
    assert len(res_noop.written) == 0
    assert len(res_noop.skipped) == 2
    assert len(res_noop.conflicts) == 0
    assert sorted((st_ov.data_dir / "_staging").glob("*.parquet")) == staging_before
    assert verify_store(s_ov).ok

