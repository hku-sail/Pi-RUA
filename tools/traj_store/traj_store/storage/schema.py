"""Frozen PyArrow schemas and dynamic Parquet leaf-column compression mapping (R5 / §4.2–§4.3)."""

from __future__ import annotations

import io
import json
from functools import lru_cache
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from traj_store.models import EpisodeRecord

MEDIA_BLOB_STRUCT = pa.struct(
    [
        pa.field("blob_id", pa.string(), nullable=False),
        pa.field("sha256", pa.string(), nullable=False),
        pa.field("media_type", pa.string(), nullable=False),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("height", pa.int32(), nullable=False),
        pa.field("size_bytes", pa.int64(), nullable=False),
        pa.field("data", pa.large_binary(), nullable=False),
    ]
)

IMAGE_OBSERVATION_STRUCT = pa.struct(
    [
        pa.field("obs_id", pa.string(), nullable=False),
        pa.field("blob_id", pa.string(), nullable=False),
        pa.field("source_role", pa.string(), nullable=False),
        pa.field("step_id", pa.int32(), nullable=False),
        pa.field("tool_call_id", pa.string(), nullable=True),
        pa.field("camera", pa.string(), nullable=True),
        pa.field("snapshot_id", pa.string(), nullable=True),
        pa.field("short_snapshot_id", pa.string(), nullable=True),
        pa.field("parent_obs_id", pa.string(), nullable=True),
        pa.field("crop_box_xyxy", pa.list_(pa.int32()), nullable=True),
        pa.field("scale_xy", pa.list_(pa.float64()), nullable=True),
        pa.field("calibration_precision", pa.string(), nullable=False),
        pa.field("calibration_json", pa.string(), nullable=True),
    ]
)

DEPTH_OBSERVATION_STRUCT = pa.struct(
    [
        pa.field("obs_id", pa.string(), nullable=False),
        pa.field("camera", pa.string(), nullable=False),
        pa.field("snapshot_id", pa.string(), nullable=True),
        pa.field("width", pa.int32(), nullable=False),
        pa.field("height", pa.int32(), nullable=False),
        pa.field("encoding", pa.string(), nullable=False),
        pa.field("data", pa.large_binary(), nullable=False),
    ]
)

EPISODE_ARROW_SCHEMA = pa.schema(
    [
        # 1. Identity, content fingerprint, and config keys
        pa.field("episode_key", pa.string(), nullable=False),
        pa.field("episode_file_key", pa.string(), nullable=False),
        pa.field("episode_content_sha256", pa.string(), nullable=False),
        pa.field("revision", pa.int32(), nullable=False),
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("attempt_id", pa.string(), nullable=False),
        pa.field("benchmark", pa.string(), nullable=False),
        pa.field("suite", pa.string(), nullable=False),
        pa.field("task", pa.string(), nullable=False),
        pa.field("seed", pa.int32(), nullable=False),
        pa.field("repeat", pa.int32(), nullable=False),
        pa.field("model", pa.string(), nullable=False),
        pa.field("backend", pa.string(), nullable=False),
        pa.field("protocol", pa.string(), nullable=False),
        pa.field("harness_schema_version", pa.int32(), nullable=False),
        pa.field("resolved_harness_sha256", pa.string(), nullable=False),
        pa.field("effective_tools_sha256", pa.string(), nullable=False),
        pa.field("effective_prompt_sha256", pa.string(), nullable=False),
        # 2. Completeness, alignment quality, outcome, and scaling scalar columns
        pa.field("completeness", pa.string(), nullable=False),
        pa.field("calibration_precision", pa.string(), nullable=False),
        pa.field("alignment_matched", pa.int32(), nullable=False),
        pa.field("alignment_ambiguous", pa.int32(), nullable=False),
        pa.field("alignment_unmatched", pa.int32(), nullable=False),
        pa.field("task_success", pa.bool_(), nullable=True),
        pa.field("accepted", pa.bool_(), nullable=False),
        pa.field("trainable", pa.bool_(), nullable=False),
        pa.field("oracle_assisted", pa.bool_(), nullable=False),
        pa.field("reward", pa.float64(), nullable=True),
        pa.field("chain_completed_len", pa.int32(), nullable=True),
        pa.field("failure_category", pa.string(), nullable=True),
        pa.field("num_turns", pa.int32(), nullable=False),
        pa.field("num_tool_calls", pa.int32(), nullable=False),
        pa.field("num_steps", pa.int32(), nullable=True),
        pa.field("num_media_blobs", pa.int32(), nullable=False),
        pa.field("num_image_observations", pa.int32(), nullable=False),
        pa.field("total_tokens", pa.int64(), nullable=True),
        pa.field("cumulative_input_tokens", pa.int64(), nullable=True),
        pa.field("peak_prompt_tokens", pa.int64(), nullable=True),
        pa.field("cached_tokens", pa.int64(), nullable=True),
        pa.field("output_tokens", pa.int64(), nullable=True),
        pa.field("reasoning_tokens", pa.int64(), nullable=True),
        pa.field("billing_http_attempts", pa.int32(), nullable=False),
        pa.field("usage_unknown_attempts", pa.int32(), nullable=False),
        pa.field("elapsed_s", pa.float64(), nullable=True),
        pa.field("created_at_utc", pa.string(), nullable=False),
        # 3. Payload columns (read on demand via column pruning)
        pa.field("trajectory_json", pa.large_string(), nullable=False),
        pa.field("exchanges_json", pa.large_string(), nullable=False),
        pa.field("media_blobs", pa.list_(MEDIA_BLOB_STRUCT), nullable=False),
        pa.field("image_observations", pa.list_(IMAGE_OBSERVATION_STRUCT), nullable=False),
        pa.field("depth_observations", pa.list_(DEPTH_OBSERVATION_STRUCT), nullable=False),
        pa.field("extra_json", pa.large_string(), nullable=False),
    ]
)

MANIFEST_ARROW_SCHEMA = pa.schema(
    [
        pa.field("episode_key", pa.string(), nullable=False),
        pa.field("episode_file_key", pa.string(), nullable=False),
        pa.field("episode_content_sha256", pa.string(), nullable=False),
        pa.field("revision", pa.int32(), nullable=False),
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("episode_id", pa.string(), nullable=False),
        pa.field("attempt_id", pa.string(), nullable=False),
        pa.field("benchmark", pa.string(), nullable=False),
        pa.field("suite", pa.string(), nullable=False),
        pa.field("task", pa.string(), nullable=False),
        pa.field("seed", pa.int32(), nullable=False),
        pa.field("repeat", pa.int32(), nullable=False),
        pa.field("model", pa.string(), nullable=False),
        pa.field("backend", pa.string(), nullable=False),
        pa.field("resolved_harness_sha256", pa.string(), nullable=False),
        pa.field("effective_tools_sha256", pa.string(), nullable=False),
        pa.field("completeness", pa.string(), nullable=False),
        pa.field("task_success", pa.bool_(), nullable=True),
        pa.field("accepted", pa.bool_(), nullable=False),
        pa.field("trainable", pa.bool_(), nullable=False),
        pa.field("oracle_assisted", pa.bool_(), nullable=False),
        pa.field("num_turns", pa.int32(), nullable=False),
        pa.field("num_steps", pa.int32(), nullable=True),
        pa.field("total_tokens", pa.int64(), nullable=True),
        pa.field("peak_prompt_tokens", pa.int64(), nullable=True),
        pa.field("data_relpath", pa.string(), nullable=False),
        pa.field("row_group_index", pa.int32(), nullable=False),
        pa.field("row_in_group", pa.int32(), nullable=False),
        pa.field("file_size_bytes", pa.int64(), nullable=False),
        pa.field("shard_file_size_bytes", pa.int64(), nullable=True),
        pa.field("episode_payload_bytes", pa.int64(), nullable=True),
    ]
)

MANIFEST_OPTIONAL_EVOLVED_FIELDS: tuple[str, ...] = (
    "shard_file_size_bytes",
    "episode_payload_bytes",
)


def normalize_manifest_table(table: pa.Table) -> pa.Table:
    """Validate and upgrade legacy manifest tables missing nullable evolved tail columns."""
    clean_schema = table.schema.remove_metadata()
    if clean_schema.equals(MANIFEST_ARROW_SCHEMA):
        return table

    # Accept legacy manifests missing only the trailing nullable evolved columns
    cur_names = list(clean_schema.names)
    expected_names = list(MANIFEST_ARROW_SCHEMA.names)
    optional_set = set(MANIFEST_OPTIONAL_EVOLVED_FIELDS)
    missing = [name for name in expected_names if name not in cur_names]
    if not missing or not set(missing).issubset(optional_set):
        raise ValueError(f"Manifest schema mismatch: {table.schema}")

    upgraded = table
    for name in expected_names:
        if name not in cur_names:
            target_field = MANIFEST_ARROW_SCHEMA.field(name)
            upgraded = upgraded.append_column(
                target_field,
                pa.nulls(upgraded.num_rows, type=target_field.type),
            )
    if not upgraded.schema.remove_metadata().equals(MANIFEST_ARROW_SCHEMA):
        raise ValueError(f"Manifest schema mismatch after evolution upgrade: {upgraded.schema}")
    return upgraded

EPISODE_SCALAR_COLUMNS: tuple[str, ...] = tuple(
    f.name
    for f in EPISODE_ARROW_SCHEMA
    if f.name
    not in {
        "trajectory_json",
        "exchanges_json",
        "media_blobs",
        "image_observations",
        "depth_observations",
        "extra_json",
    }
)

EPISODE_NO_MEDIA_COLUMNS: tuple[str, ...] = tuple(
    f.name
    for f in EPISODE_ARROW_SCHEMA
    if f.name not in {"media_blobs", "depth_observations"}
)


@lru_cache(maxsize=1)
def derive_episode_parquet_leaf_paths() -> tuple[str, ...]:
    """Dynamically derive exact Parquet leaf column dot-paths from PyArrow for EPISODE_ARROW_SCHEMA."""
    buf = io.BytesIO()
    pq.write_table(EPISODE_ARROW_SCHEMA.empty_table(), buf)
    buf.seek(0)
    pf = pq.ParquetFile(buf)
    return tuple(pf.schema.column(i).path for i in range(len(pf.schema)))


def build_episode_compression_config(
    *,
    zstd_level: int = 3,
) -> tuple[dict[str, str], dict[str, int]]:
    """Build per-leaf-column compression codec and level maps (media_blobs.*.data = NONE, rest ZSTD)."""
    leaf_paths = derive_episode_parquet_leaf_paths()
    compression: dict[str, str] = {}
    compression_level: dict[str, int] = {}
    for path in leaf_paths:
        if path.startswith("media_blobs.") and path.endswith(".data"):
            compression[path] = "NONE"
        else:
            compression[path] = "ZSTD"
            compression_level[path] = zstd_level
    return compression, compression_level


def episode_record_to_row_dict(record: EpisodeRecord) -> dict[str, Any]:
    """Convert an EpisodeRecord into a column dict matching EPISODE_ARROW_SCHEMA."""
    return {
        "episode_key": record.episode_key,
        "episode_file_key": record.episode_file_key,
        "episode_content_sha256": record.episode_content_sha256,
        "revision": record.revision,
        "run_id": record.run_id,
        "episode_id": record.episode_id,
        "attempt_id": record.attempt_id,
        "benchmark": record.benchmark,
        "suite": record.suite,
        "task": record.task,
        "seed": record.seed,
        "repeat": record.repeat,
        "model": record.model,
        "backend": record.backend,
        "protocol": record.protocol,
        "harness_schema_version": record.harness_schema_version,
        "resolved_harness_sha256": record.resolved_harness_sha256,
        "effective_tools_sha256": record.effective_tools_sha256,
        "effective_prompt_sha256": record.effective_prompt_sha256,
        "completeness": record.completeness,
        "calibration_precision": record.calibration_precision,
        "alignment_matched": record.alignment_matched,
        "alignment_ambiguous": record.alignment_ambiguous,
        "alignment_unmatched": record.alignment_unmatched,
        "task_success": record.task_success,
        "accepted": record.accepted,
        "trainable": record.trainable,
        "oracle_assisted": record.oracle_assisted,
        "reward": record.reward,
        "chain_completed_len": record.chain_completed_len,
        "failure_category": record.failure_category,
        "num_turns": record.num_turns,
        "num_tool_calls": record.num_tool_calls,
        "num_steps": record.num_steps,
        "num_media_blobs": record.num_media_blobs,
        "num_image_observations": record.num_image_observations,
        "total_tokens": record.total_tokens,
        "cumulative_input_tokens": record.cumulative_input_tokens,
        "peak_prompt_tokens": record.peak_prompt_tokens,
        "cached_tokens": record.cached_tokens,
        "output_tokens": record.output_tokens,
        "reasoning_tokens": record.reasoning_tokens,
        "billing_http_attempts": record.billing_http_attempts,
        "usage_unknown_attempts": record.usage_unknown_attempts,
        "elapsed_s": record.elapsed_s,
        "created_at_utc": record.created_at_utc,
        "trajectory_json": json.dumps(record.trajectory, ensure_ascii=False, separators=(",", ":")),
        "exchanges_json": json.dumps(
            [ex.model_dump(mode="json") for ex in record.exchanges],
            ensure_ascii=False,
            separators=(",", ":"),
        ),
        "media_blobs": [
            {
                "blob_id": b.blob_id,
                "sha256": b.sha256,
                "media_type": b.media_type,
                "width": b.width,
                "height": b.height,
                "size_bytes": b.size_bytes,
                "data": b.data,
            }
            for b in record.media_blobs
        ],
        "image_observations": [
            {
                "obs_id": obs.obs_id,
                "blob_id": obs.blob_id,
                "source_role": obs.source_role,
                "step_id": obs.step_id,
                "tool_call_id": obs.tool_call_id,
                "camera": obs.camera,
                "snapshot_id": obs.snapshot_id,
                "short_snapshot_id": obs.short_snapshot_id,
                "parent_obs_id": obs.parent_obs_id,
                "crop_box_xyxy": obs.crop_box_xyxy,
                "scale_xy": obs.scale_xy,
                "calibration_precision": obs.calibration_precision,
                "calibration_json": obs.calibration_json,
            }
            for obs in record.image_observations
        ],
        "depth_observations": [
            {
                "obs_id": d.obs_id,
                "camera": d.camera,
                "snapshot_id": d.snapshot_id,
                "width": d.width,
                "height": d.height,
                "encoding": d.encoding,
                "data": d.data,
            }
            for d in record.depth_observations
        ],
        "extra_json": json.dumps(record.extra, ensure_ascii=False, separators=(",", ":")),
    }


def episode_records_to_arrow_table(records: list[EpisodeRecord]) -> pa.Table:
    """Convert one or more EpisodeRecords into a schema-validated PyArrow Table."""
    if not records:
        return EPISODE_ARROW_SCHEMA.empty_table()
    rows = [episode_record_to_row_dict(rec) for rec in records]
    columns = {field.name: [row[field.name] for row in rows] for field in EPISODE_ARROW_SCHEMA}
    return pa.Table.from_pydict(columns, schema=EPISODE_ARROW_SCHEMA)


def manifest_rows_to_arrow_table(rows: list[dict[str, Any]]) -> pa.Table:
    """Convert manifest row dicts into a schema-validated PyArrow Table."""
    if not rows:
        return MANIFEST_ARROW_SCHEMA.empty_table()
    columns = {
        field.name: [row.get(field.name) if field.nullable else row[field.name] for row in rows]
        for field in MANIFEST_ARROW_SCHEMA
    }
    return pa.Table.from_pydict(columns, schema=MANIFEST_ARROW_SCHEMA)


def manifest_row_from_episode(
    record: EpisodeRecord,
    *,
    data_relpath: str,
    row_group_index: int,
    row_in_group: int,
    file_size_bytes: int,
    shard_file_size_bytes: int | None = None,
    episode_payload_bytes: int | None = None,
) -> dict[str, Any]:
    """Build a manifest index entry matching MANIFEST_ARROW_SCHEMA."""
    return {
        "episode_key": record.episode_key,
        "episode_file_key": record.episode_file_key,
        "episode_content_sha256": record.episode_content_sha256,
        "revision": record.revision,
        "run_id": record.run_id,
        "episode_id": record.episode_id,
        "attempt_id": record.attempt_id,
        "benchmark": record.benchmark,
        "suite": record.suite,
        "task": record.task,
        "seed": record.seed,
        "repeat": record.repeat,
        "model": record.model,
        "backend": record.backend,
        "resolved_harness_sha256": record.resolved_harness_sha256,
        "effective_tools_sha256": record.effective_tools_sha256,
        "completeness": record.completeness,
        "task_success": record.task_success,
        "accepted": record.accepted,
        "trainable": record.trainable,
        "oracle_assisted": record.oracle_assisted,
        "num_turns": record.num_turns,
        "num_steps": record.num_steps,
        "total_tokens": record.total_tokens,
        "peak_prompt_tokens": record.peak_prompt_tokens,
        "data_relpath": data_relpath,
        "row_group_index": row_group_index,
        "row_in_group": row_in_group,
        "file_size_bytes": file_size_bytes,
        "shard_file_size_bytes": (
            shard_file_size_bytes if shard_file_size_bytes is not None else file_size_bytes
        ),
        "episode_payload_bytes": episode_payload_bytes,
    }
