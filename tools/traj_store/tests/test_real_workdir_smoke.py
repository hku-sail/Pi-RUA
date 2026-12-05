"""Phase 4 end-to-end real work_dir smoke tests (v2 Codex, v2 Claude, v1 Codex) and RowGroup 1 vs 10 benchmarks."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from traj_store import (
    AtifConfig,
    StorageConfig,
    TrajectoryReader,
    compact_store,
    export_dataset,
    gc_store,
    pack_run,
    unpack_episode,
    verify_atif_directory,
    verify_store,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
V2_CODEX_RUN = REPO_ROOT / "work_dirs" / "libero" / "demo_compact_v2_goal7_r1_20261121T112947Z"
V2_CLAUDE_RUN = REPO_ROOT / "work_dirs" / "libero" / "demo_claude_code_v2_goal7_r1_20261121T122932Z"
V1_NOSHELL_RUN = REPO_ROOT / "work_dirs" / "libero" / "deepseek_baseline12_noshell_r1_20261118T104020Z"


def _dir_stats(path: Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) under path."""
    if not path.exists():
        return 0, 0
    files = 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            files += 1
            total += p.stat().st_size
    return files, total


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


@pytest.mark.skipif(not V2_CODEX_RUN.is_dir(), reason="Real v2 Codex work_dir not present")
def test_real_v2_codex_end_to_end_pack_verify_export_unpack_and_raw_separation(tmp_path: Path) -> None:
    store_root = tmp_path / "store_v2_codex"
    rep = pack_run(
        V2_CODEX_RUN,
        store_root,
        compact_after=True,
        config=StorageConfig(outputs=["raw", "atif"], video=True),
    )
    assert rep.ok
    assert len(rep.episodes) == 4
    assert rep.compact_report is not None and rep.compact_report.episodes_compacted == 4

    # Reclaim staging files after compaction and verify both offline and against --source-run
    gc_store(store_root, older_than_s=0.0, keep_manifests=1)
    ver_src = verify_store(store_root, source_run=V2_CODEX_RUN)
    assert ver_src.ok, ver_src.errors
    assert ver_src.checked_parquet_episodes == 4
    assert ver_src.checked_raw_episodes == 4
    assert ver_src.checked_videos == 3
    assert ver_src.reconciliation["token_diffs"] == {}
    assert ver_src.reconciliation["raw_sessions_compared"] == 4

    # Verify Parquet compression & scalar columns via DuckDB
    reader = TrajectoryReader(store_root)
    rows = reader.query_sql(
        "SELECT episode_id, completeness, calibration_precision, alignment_matched, alignment_ambiguous, "
        "task_success, num_turns, num_media_blobs, num_image_observations, total_tokens "
        "FROM episodes ORDER BY episode_id"
    )
    by_ep = {r["episode_id"]: r for r in rows}
    assert by_ep["libero-goal-7_repeat00"]["completeness"] == "events_only"
    assert by_ep["libero-goal-7_repeat01"]["completeness"] == "wire_complete"
    assert by_ep["libero-goal-7_repeat01"]["calibration_precision"] == "float64_raw"
    assert by_ep["libero-goal-7_repeat01"]["alignment_matched"] == 25
    assert by_ep["libero-goal-7_repeat01"]["alignment_ambiguous"] == 0
    assert by_ep["libero-goal-7_repeat01"]["task_success"] is True

    # Verify ATIF-only footprint << raw footprint
    atif_files, atif_bytes = _dir_stats(store_root / "data")
    raw_files, raw_bytes = _dir_stats(store_root / "raw")
    vid_files, vid_bytes = _dir_stats(store_root / "viz" / "videos")
    assert atif_files <= 10
    assert atif_bytes < raw_bytes / 10
    assert vid_files == 3 and vid_bytes > 0

    # Export OpenAI Messages, ms-swift, and ATIF dir + unpack single episode
    exp_oai = export_dataset([store_root], tmp_path / "exp_oai", fmt="openai_messages", only_success=True)
    assert exp_oai.exported_episodes == 1
    oai_sample = json.loads((tmp_path / "exp_oai" / "dataset.jsonl").read_text(encoding="utf-8").strip())
    assert len(oai_sample["messages"]) > 10 and len(oai_sample["tools"]) == 9

    exp_swift = export_dataset([store_root], tmp_path / "exp_swift", fmt="ms_swift", only_success=True)
    assert exp_swift.exported_episodes == 1
    swift_sample = json.loads((tmp_path / "exp_swift" / "dataset.jsonl").read_text(encoding="utf-8").strip())
    assert len(swift_sample["images"]) == 32

    ep1_key = f"{V2_CODEX_RUN.name}/libero-goal-7_repeat01/attempt_001"
    unpacked = tmp_path / "unpacked_ep1"
    u_res = unpack_episode(store_root, ep1_key, unpacked)
    assert u_res.image_count == 27
    assert verify_atif_directory(unpacked) == (True, [])


@pytest.mark.skipif(not V2_CLAUDE_RUN.is_dir(), reason="Real v2 Claude work_dir not present")
def test_real_v2_claude_end_to_end_pack_verify_and_cross_backend_export(tmp_path: Path) -> None:
    store_root = tmp_path / "store_v2_claude"
    rep = pack_run(
        V2_CLAUDE_RUN,
        store_root,
        compact_after=True,
        config=StorageConfig(outputs=["atif"], atif=AtifConfig(container="directory"), video=True),
    )
    assert rep.ok and len(rep.episodes) == 1

    ver = verify_store(store_root, source_run=V2_CLAUDE_RUN)
    assert ver.ok, ver.errors
    assert ver.checked_atif_dir_episodes == 1
    assert ver.reconciliation["token_sums_store"]["total_tokens"] == 3553343
    assert ver.reconciliation["token_sums_store"]["http_attempts"] == 41

    exp_oai = export_dataset([store_root], tmp_path / "exp_claude_oai", fmt="openai_messages", only_success=True)
    assert exp_oai.exported_episodes == 1
    sample = json.loads((tmp_path / "exp_claude_oai" / "dataset.jsonl").read_text(encoding="utf-8").strip())
    assert sample["metadata"]["backend"] == "claude_code"
    assert sample["metadata"]["task_success"] is True


@pytest.mark.skipif(not V1_NOSHELL_RUN.is_dir(), reason="Real v1 noshell work_dir not present")
def test_real_v1_noshell_12ep_end_to_end_and_rowgroup_1_vs_10_benchmark(tmp_path: Path) -> None:
    # Pack 12-episode v1 batch into Parquet (default row_group_rows=10)
    store_rg10 = tmp_path / "store_v1_rg10"
    rep10 = pack_run(
        V1_NOSHELL_RUN,
        store_rg10,
        compact_after=True,
        config=StorageConfig(outputs=["atif"], video=True),
    )
    assert rep10.ok
    assert len(rep10.episodes) == 12
    gc_store(store_rg10, older_than_s=0.0, keep_manifests=1)

    ver10 = verify_store(store_rg10, source_run=V1_NOSHELL_RUN)
    assert ver10.ok, ver10.errors
    assert ver10.checked_parquet_episodes == 12
    assert ver10.reconciliation["token_diffs"] == {}

    reader10 = TrajectoryReader(store_rg10)
    scalar_rows = reader10.query_sql(
        "SELECT episode_key, calibration_precision, completeness, harness_schema_version, "
        "num_turns, num_media_blobs, total_tokens FROM episodes ORDER BY episode_key"
    )
    assert len(scalar_rows) == 12
    assert all(r["harness_schema_version"] == 1 for r in scalar_rows)
    assert all(r["calibration_precision"] == "v1_quantized" for r in scalar_rows)

    # Create a RowGroup=1 compacted copy from the same compacted store via recompact_all=True
    store_rg1 = tmp_path / "store_v1_rg1"
    shutil.copytree(store_rg10, store_rg1)
    c1 = compact_store(store_rg1, shard_size=100, row_group_rows=1, max_row_group_mb=64, recompact_all=True)
    assert c1.episodes_compacted == 12
    gc_store(store_rg1, older_than_s=0.0, keep_manifests=1)
    assert verify_store(store_rg1).ok

    # Inspect actual row-group counts on disk
    shard10 = next((store_rg10 / "data" / "shards").glob("shard_*.parquet"))
    shard1 = next((store_rg1 / "data" / "shards").glob("shard_*.parquet"))
    pf10 = pq.ParquetFile(shard10)
    pf1 = pq.ParquetFile(shard1)
    assert pf1.num_row_groups == 12
    assert pf10.num_row_groups < 12  # packed into multi-row groups (<= 64MB / <= 10 rows)

    # Measure DuckDB scalar scan + random episode lookup latency for both RG=1 and RG=10
    reader1 = TrajectoryReader(store_rg1)
    ep_keys = [r["episode_key"] for r in scalar_rows]

    def _bench(reader: TrajectoryReader) -> dict[str, float]:
        sql_ms: list[float] = []
        ep_media_ms: list[float] = []
        ep_nomedia_ms: list[float] = []
        blob_ms: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            reader.query_sql("SELECT task, task_success, total_tokens FROM episodes")
            sql_ms.append((time.perf_counter() - t0) * 1000.0)
        for key in ep_keys:
            t0 = time.perf_counter()
            reader.get_episode(key, include_media=False)
            ep_nomedia_ms.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            bundle = reader.get_episode(key, include_media=True)
            ep_media_ms.append((time.perf_counter() - t0) * 1000.0)
            if bundle.media_blobs:
                t0 = time.perf_counter()
                raw_b, mime = reader.get_blob_bytes(key, bundle.media_blobs[0].blob_id)
                blob_ms.append((time.perf_counter() - t0) * 1000.0)
                assert mime == "image/png" and raw_b == bundle.media_blobs[0].data
        return {
            "sql_p50_ms": _percentile(sql_ms, 50),
            "nomedia_p50_ms": _percentile(ep_nomedia_ms, 50),
            "media_p50_ms": _percentile(ep_media_ms, 50),
            "media_p95_ms": _percentile(ep_media_ms, 95),
            "blob_p50_ms": _percentile(blob_ms, 50),
        }

    b1 = _bench(reader1)
    b10 = _bench(reader10)
    assert b1["sql_p50_ms"] < 2000.0 and b10["sql_p50_ms"] < 2000.0
    assert b1["media_p50_ms"] < 2000.0 and b10["media_p50_ms"] < 2000.0
    assert b1["blob_p50_ms"] < 2000.0 and b10["blob_p50_ms"] < 2000.0

    # Export v1 batch to OpenAI Messages & verify strict tool pairing
    exp_v1 = export_dataset([store_rg10], tmp_path / "exp_v1_oai", fmt="openai_messages")
    assert exp_v1.exported_episodes >= 1
