# ATIF-v1.8 Trajectory Store (`./exp traj`)

`tools/traj_store/` (`traj-store`) is a standalone, zero-rebuild trajectory archival and dataset-export package in the `uv` workspace. It packs completed evaluation runs into a **self-contained, versioned ATIF-v1.8 Parquet store** (validated against pinned `atif==1.8.0`) for DuckDB SQL analytics, fast Trace Viewer replay, and downstream SFT/RL dataset export.

---

## 1. Trainer Workflow (`./exp traj`)

### One-Time Setup

Initialize the isolated trajectory tools environment (`pyarrow`, `duckdb`, `atif==1.8.0`):

```bash
./scripts/setup_traj_tools.sh
```

### End-to-End Flow (`pack-run` → `verify` → `export` → inspect `export_manifest.json`)

```bash
# 1. Pack a completed run into a Parquet store (add --row-group-rows 1 for fast Trace Viewer serving)
./exp traj pack-run work_dirs/<benchmark>/<run_id> \
  --out work_dirs/traj_stores/main \
  --row-group-rows 1

# 2. Verify store integrity offline, or reconcile token/attempt ledgers against the source work_dir
./exp traj verify work_dirs/traj_stores/main \
  --source-run work_dirs/<benchmark>/<run_id>

# 3. Export a homogeneous SFT dataset (formats: openai_messages, ms_swift, atif_dir)
./exp traj export work_dirs/traj_stores/main \
  --format openai_messages --only-success -o work_dirs/exports/sft_openai

# 4. Inspect export accounting, tool-schema digest, and skip reasons
cat work_dirs/exports/sft_openai/export_manifest.json
```

### Export Filtering, Homogeneity Guard & Terminal Tool-Call Preservation

- **Default export filters**:
  - `trainable == true` is required by default (pass `--include-untrainable` to override).
  - `oracle_assisted == true` episodes are skipped by default (pass `--allow-oracle-assisted` to override).
  - Pass `--only-success` to restrict SFT exports strictly to episodes with official `task_success == true`.
- **Tool-schema homogeneity guard (`effective_tools_sha256`)**: By default, `export` verifies that every selected episode has a non-empty, identical `effective_tools_sha256` digest and raises an error rather than silently mixing incompatible tool schemas across runs (pass `--allow-mixed-tools` only when mixing schemas is intentional).
- **Export accounting (`export_manifest.json`)**: Every export writes an atomic `export_manifest.json` alongside `dataset.jsonl` (or exported ATIF directories) recording the export `format`, `image_mode` / `image_path_mode`, source `store_roots`, active filter flags, shared `effective_tools_sha256`, `exported_episodes`, `exported_samples`, `skipped_count`, per-episode `skipped_episodes` reasons (`not_trainable`, `oracle_assisted`, `not_success`, etc.), and `warnings`.
- **Terminal episode-ending tool-call preservation (`stop_on_episode_ended: true`)**: When an episode runs with `harness_overrides.execution.stop_on_episode_ended: true` (resolved harness path `execution.stop_on_episode_ended`), the runner stops immediately (`stop_reason="episode_ended"`) if a successful non-completion tool receipt reports native environment termination before an explicit `finish` call, skipping any trailing assistant confirmation turn (explicit `finish` calls still return their receipt to the model). During ingestion, Stage 2 recognizes any cleanly aborted post-termination exchange (`aborted_after_episode_ended`) and Stage 5 verifies that final-step wire tool calls matched executed internal receipts ending the episode, annotating them with `executed_terminal_call: true` rather than flagging orphan tool calls or marking the trajectory partial. Both `openai_messages` and `ms_swift` exporters preserve that final assistant tool call cleanly without truncating the last step or failing strict tool-call/tool-result adjacency checks.

### Additional CLI Commands

```bash
# Run column-pruned, read-only DuckDB SQL queries over scalar episode columns
./exp traj query work_dirs/traj_stores/main \
  "SELECT benchmark, count(*) AS n, avg(CAST(task_success AS DOUBLE)) AS pass_rate, sum(total_tokens) AS tokens FROM episodes GROUP BY benchmark"

# Inspect one episode's metadata and structure
./exp traj inspect work_dirs/traj_stores/main "<episode_key>"

# Unpack one episode to a standard ATIF-v1.8 directory (trajectory.json + images/*)
./exp traj unpack work_dirs/traj_stores/main "<episode_key>" -o /tmp/unpacked_ep

# Compact staged files into shards & garbage-collect old unreferenced files
./exp traj compact work_dirs/traj_stores/main
./exp traj gc work_dirs/traj_stores/main --older-than 1h --keep-manifests 3
```

Available subcommands: `pack-run`, `pack-episode`, `pack-worker`, `compact`, `gc`, `query`, `inspect`, `export` (`openai_messages`, `ms_swift`, `atif_dir`), `unpack`, and `verify`. Run `./exp traj <subcommand> --help` or see the [`./exp` CLI Reference](../reference/cli-exp.md) for all flags.

To inspect a packed Parquet store interactively with 3D trajectories and multi-view RGB replay, open it directly in the [Trace Viewer](viewer-and-trajectories.md):

```bash
./exp trace-viewer work_dirs/traj_stores/main --port 8769
```

---

## 2. Ingest Architecture & Persistent `pack-worker`

`traj_store` ingests wire-captured sessions through a strict **5-stage unidirectional pipeline** orchestrated by `tools/traj_store/traj_store/ingest/pipeline.py` (with stage implementations under `ingest/stages/`):

```text
discovery → turns → alignment → media_calibration → atif_assembly
```

1. **`discovery`**: Resolves session artifacts, episode identity, outcome classification, and harness provenance.
2. **`turns`**: Parses backend wire exchanges (`codex_responses/`, `pi_agent_responses/`, and `claude_messages/` via `wire_codex` and `wire_claude`), filters immediate retries and benign post-episode-end cuts, reconciles token/billing ledgers, and tracks tool-schema constancy.
3. **`alignment`**: Performs deterministic three-tier wire-to-internal tool-call alignment without fabricating geometry on ambiguous calls.
4. **`media_calibration`**: Deduplicates original encoded image blobs (PNG, JPEG, WebP, or GIF, stored verbatim without transcoding) by SHA256 and attaches per-observation camera calibration (including derived crop intrinsics).
5. **`atif_assembly`**: Marks verified terminal episode-ending calls, validates the resulting ATIF-v1.8 document against `atif==1.8.0`, and produces the canonical `EpisodeRecord`.

Downstream export is split into pluggable exporters under `tools/traj_store/traj_store/exporters/` (`openai_messages`, `ms_swift`, and `atif_dir` via `atif_io.py`).

After ID-based matches, a content match requires a single candidate that no other call can use.
For example, if the image from one `move` call matches only result A and a text-only repeat could
match A or B, both calls are `ambiguous`. Neither inherits physics steps, robot state, or camera
calibration. Repack from the original session to apply this rule to an existing archive.

### Online Archival During Batch Runs (`trajectory_store:` YAML)

To archive episodes automatically as they finish during a `dynamic_worklist` batch run, first initialize the isolated `traj-tools` environment (`./scripts/setup_traj_tools.sh`) and confirm `traj_tools_python` in `configs/runtime.local.yaml` (defaults to `.venvs/traj-tools/bin/python`). Then enable `trajectory_store` in `configs/runtime.local.yaml` or an experiment recipe (validated by `tools/exp_runner/exp_runner/config/trajectory_store.py`):

```yaml
# Online ATIF output requires execution.scheduler: dynamic_worklist (the default)
trajectory_store:
  enabled: true
  outputs: [raw, atif]       # raw, atif, or [raw, atif]
  atif:
    container: parquet       # parquet (default) or directory
    parquet:
      shard_size: 100
      row_group_rows: 1
      max_row_group_mb: 64
  video: true
  compact_on_finish: true
  use_pack_worker: true      # set false to force per-episode subprocess packing
```

For online archival, `traj_store` exposes a persistent **`pack-worker`** subcommand (`python -m traj_store pack-worker` / `./exp traj pack-worker`) speaking line-delimited JSON (NDJSON) over `stdin`/`stdout` with all logs isolated to `stderr`. When `use_pack_worker: true` (the default), `exp_runner` keeps one persistent worker process alive per run to amortize Python/PyArrow startup across episodes, and automatically falls back to per-episode subprocess packing if disabled (`use_pack_worker: false`) or if the configured `traj_tools_python` does not support `pack-worker`.

---

## 3. Storage Formats & Orthogonal Outputs

`traj_store` separates raw archival from standardized ATIF trajectories into orthogonal outputs (`raw`, `atif`, or `[raw, atif]`). Note that `parquet` and `directory` are ATIF **storage container** values (`trajectory_store.atif.container` / `--container`), whereas `atif_dir` is an **`export --format`** output format:

| Output / Container | Description | Typical Use Case |
| :--- | :--- | :--- |
| **`atif` + `parquet` (default)** | Self-contained versioned Parquet shards under `data/` with original image bytes (`PNG`/`JPEG`/`WebP`/`GIF`) stored `UNCOMPRESSED` and `ZSTD`-compressed metadata/JSON | Primary archive (~20–32× smaller and ~1,000× fewer files than raw `work_dirs/`), DuckDB SQL queries, Trace Viewer replay, SFT/RL export |
| **`atif` + `directory`** | Standard ATIF-v1.8 directory container under `atif/<episode_key>/` (`trajectory.json` + `images/*`) | Interoperability with external ATIF-v1.8 tooling or single-episode inspection (`./exp traj unpack`) |
| **`raw`** | Full copy of original session artifacts under `raw/<episode_key>/` plus per-file SHA256 `raw_manifest.json` | Lossless forensic backup (ATIF failures never block or roll back `raw`) |

---

## 4. On-Disk Directory Layout & Commit Protocol

A Parquet trajectory store has the following on-disk layout:

```text
<store_root>/
├── data/
│   ├── CURRENT                         # Atomic pointer to active manifest (e.g. manifests/v000003.parquet)
│   ├── .store.lock                     # Single-writer advisory file lock
│   ├── manifests/
│   │   ├── v000001.parquet             # Immutable versioned index (MANIFEST_ARROW_SCHEMA)
│   │   └── v000002.parquet             # Includes lineage metadata (version + parent_version)
│   ├── _staging/                       # Newly packed episode Parquet files before compaction
│   │   └── <episode_file_key>_r001.parquet
│   └── shards/                         # Compacted immutable Parquet shards
│       └── shard_0001_<hash>.parquet
├── atif/                               # Optional ATIF directory container
│   └── <episode_key>/
│       ├── trajectory.json             # Validated against atif==1.8.0
│       └── images/*                    # Original image files (PNG, JPEG, WebP, or GIF)
├── raw/                                # Optional raw session archive + raw_manifest.json
└── viz/videos/                         # Optional rendered rollout videos
```

### Snapshot Isolation & Concurrency

- **Single-writer atomic commits**: Writers hold `data/.store.lock`, write immutable files to `_staging/` or `shards/`, write a new `manifests/vNNNNNN.parquet` (carrying `traj_store_manifest_version` and `traj_store_parent_version` Parquet key-value metadata), `fsync`, and atomically swap `data/CURRENT`.
- **Lock-free snapshot reads**: Readers resolve `data/CURRENT` once and read only immutable files referenced by that manifest—never blocked by concurrent writers or compaction.
- **Delayed garbage collection**: Unreferenced staging/shard/manifest files are reclaimed explicitly via `./exp traj gc --older-than 1h --keep-manifests 3`.

---

## 5. Parquet Compression & Row-Group Layout

Per-leaf-column compression is derived dynamically from the frozen PyArrow schema (`tools/traj_store/traj_store/storage/schema.py`):

- **`media_blobs.*.data` (`large_binary`)**: Stored **`UNCOMPRESSED` (`NONE`)** as verbatim original image bytes (`image/png`, `image/jpeg`, `image/webp`, or `image/gif`; zero transcoding, avoids wasting CPU re-compressing already compressed image payloads).
- **All other leaf columns**: Compressed with **`ZSTD`** (default level `3`).
- **Row-group sizing (`--row-group-rows`)**: Because embedded image payloads dominate row size (~3–5 MiB/episode), `--row-group-rows 1` eliminates multi-episode read amplification (1.0× read amplification, `<10 ms` P50 random image serving in Trace Viewer, only `+0.4%` file-size overhead). The default `ParquetConfig` uses `row_group_rows=10` capped by `max_row_group_mb=64`.

---

## 6. Frozen Arrow / Parquet Schemas

All schemas are frozen in `tools/traj_store/traj_store/storage/schema.py`.

### 6.1 Episode Table (`EPISODE_ARROW_SCHEMA`)

Each row represents one episode attempt. Columns are organized into three groups so DuckDB and `TrajectoryReader` can **column-prune** heavy payloads during metadata/scalar queries.

#### Group 1: Identity, Fingerprints & Config Keys

| Column | Arrow Type | Nullable | Description |
| :--- | :--- | :---: | :--- |
| `episode_key` | `string` | No | Canonical unique key for the episode attempt |
| `episode_file_key` | `string` | No | Filesystem-safe key used for staging/unpack filenames |
| `episode_content_sha256` | `string` | No | Content fingerprint for idempotent writes and conflict detection |
| `revision` | `int32` | No | Monotonic revision counter when overwriting an episode key |
| `run_id`, `episode_id`, `attempt_id` | `string` | No | Source batch run, episode, and attempt identifiers |
| `benchmark`, `suite`, `task` | `string` | No | Benchmark integration, suite name, and task identifier |
| `seed`, `repeat` | `int32` | No | Environment seed and repeat index |
| `model`, `backend`, `protocol` | `string` | No | Model ID, provider backend (e.g. `codex_responses`, `pi_agent_responses`, `claude_messages`), and protocol |
| `harness_schema_version` | `int32` | No | Harness v1/v2 schema version |
| `resolved_harness_sha256` | `string` | No | SHA256 of the frozen `resolved_harness.json` |
| `effective_tools_sha256` | `string` | No | SHA256 of the effective tool schemas sent on the wire |
| `effective_prompt_sha256` | `string` | No | SHA256 of the effective system prompt |

#### Group 2: Completeness, Alignment, Outcome & Token Scalars

| Column | Arrow Type | Nullable | Description |
| :--- | :--- | :---: | :--- |
| `completeness` | `string` | No | Ingestion completeness tier (e.g. full wire+env, `training_only`, `events_only`) |
| `calibration_precision` | `string` | No | Camera intrinsics/extrinsics fidelity (`exact`, `derived`, `none`, etc.) |
| `alignment_matched`, `alignment_ambiguous`, `alignment_unmatched` | `int32` | No | Deterministic wire-to-internal tool-call alignment counts |
| `task_success` | `bool` | Yes | Official benchmark success flag (`null` if incomplete/invalid) |
| `accepted`, `trainable`, `oracle_assisted` | `bool` | No | Validity, SFT/RL trainability, and oracle-assistance flags |
| `reward` | `float64` | Yes | Terminal scalar reward (when reported by benchmark) |
| `chain_completed_len` | `int32` | Yes | Completed subtask chain length (e.g. CALVIN LH-MTLC) |
| `failure_category` | `string` | Yes | Normalized failure classification |
| `num_turns`, `num_tool_calls`, `num_steps` | `int32` | `num_steps`: Yes | Model turns, tool calls, and environment physics steps |
| `num_media_blobs`, `num_image_observations` | `int32` | No | Counts of unique deduplicated blobs vs. per-turn image observations |
| `total_tokens`, `cumulative_input_tokens`, `peak_prompt_tokens`, `cached_tokens`, `output_tokens`, `reasoning_tokens` | `int64` | Yes | Token accounting reconciled against wire exchanges |
| `billing_http_attempts`, `usage_unknown_attempts` | `int32` | No | Total billed HTTP calls and calls missing usage payloads |
| `elapsed_s` | `float64` | Yes | Episode wall-clock duration in seconds |
| `created_at_utc` | `string` | No | ISO-8601 UTC timestamp |

#### Group 3: On-Demand Payload Columns (Column-Pruned in Scalar Scans)

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `trajectory_json` | `large_string` | Canonical **ATIF-v1.8** trajectory document (validated against `atif==1.8.0`) |
| `exchanges_json` | `large_string` | JSON list of `ExchangeRecord` wire exchanges for exact context reconstruction (faithful under sliding-window image eviction, dropped turns, and `previous_response_id` chaining) |
| `media_blobs` | `list<MEDIA_BLOB_STRUCT>` | SHA256-deduplicated lossless image payloads |
| `image_observations` | `list<IMAGE_OBSERVATION_STRUCT>` | Per-occurrence observation metadata referencing `blob_id` |
| `depth_observations` | `list<DEPTH_OBSERVATION_STRUCT>` | Optional raw depth-map payloads |
| `extra_json` | `large_string` | Extensible JSON metadata bag |

### 6.2 Nested Media & Observation Structs

- **`MEDIA_BLOB_STRUCT`**: `blob_id` (`string`), `sha256` (`string`), `media_type` (`string`, e.g. `image/png`), `width` (`int32`), `height` (`int32`), `size_bytes` (`int64`), `data` (`large_binary`, `UNCOMPRESSED`).
- **`IMAGE_OBSERVATION_STRUCT`**: `obs_id` (`string`), `blob_id` (`string`), `source_role` (`string`), `step_id` (`int32`), `tool_call_id` (`string?`), `camera` (`string?`), `snapshot_id` (`string?`), `short_snapshot_id` (`string?`), `parent_obs_id` (`string?`), `crop_box_xyxy` (`list<int32>?`), `scale_xy` (`list<float64>?`), `calibration_precision` (`string`), `calibration_json` (`string?`, including exact \(K_{\text{crop}} = M \cdot K_{\text{parent}}\) derivation for `crop_zoom`).
- **`DEPTH_OBSERVATION_STRUCT`**: `obs_id` (`string`), `camera` (`string`), `snapshot_id` (`string?`), `width` (`int32`), `height` (`int32`), `encoding` (`string`), `data` (`large_binary`).

### 6.3 Versioned Manifest Table (`MANIFEST_ARROW_SCHEMA`)

Each `data/manifests/vNNNNNN.parquet` file stores one index row per active episode so readers can filter metadata and jump directly to `(data_relpath, row_group_index, row_in_group)` without scanning shard payloads:

- **Indexed identity & filter columns**: `episode_key`, `episode_file_key`, `episode_content_sha256`, `revision`, `run_id`, `episode_id`, `attempt_id`, `benchmark`, `suite`, `task`, `seed`, `repeat`, `model`, `backend`, `resolved_harness_sha256`, `effective_tools_sha256`, `completeness`, `task_success`, `accepted`, `trainable`, `oracle_assisted`, `num_turns`, `num_steps`, `total_tokens`, `peak_prompt_tokens`.
- **Physical locator columns**: `data_relpath` (`string`), `row_group_index` (`int32`), `row_in_group` (`int32`), `file_size_bytes` (`int64`).
