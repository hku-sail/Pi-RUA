# `traj_store` — Unified ATIF-v1.8 Trajectory Store & Raw Archiver

Independent package under `tools/traj_store/` (strictly outside `src/`, zero imports from `pi_rua`, zero impact on running experiments or simulator virtual environments).

## Architecture & Package Layout

`traj_store` ingests wire-captured sessions via a **5-stage unidirectional pipeline** (`discovery → turns → alignment → media_calibration → atif_assembly`), separates pluggable dataset exporters under `exporters/`, and exposes a persistent NDJSON **`pack-worker`** subcommand (`python -m traj_store pack-worker`) for low-overhead online archival from `exp_runner`:

```text
tools/traj_store/
├── pyproject.toml
├── traj_store/
│   ├── cli.py                   # Subcommands: pack-run, pack-episode, pack-worker, compact, gc, query, inspect, export, unpack, verify
│   ├── config.py                # StorageConfig / ParquetConfig, lock & atomic write helpers
│   ├── saver.py                 # High-level pack_session / pack_run orchestration & save reports
│   ├── verifier.py              # Offline store verification & optional --source-run ledger reconciliation
│   ├── reader.py                # Unified reader facade for Parquet stores, ATIF dirs, and raw sessions
│   ├── exporter.py              # Export orchestration, candidate filtering, tools-hash guard, export_manifest.json
│   ├── atif_io.py               # ATIF-v1.8 directory container writer/reader & unpack
│   ├── raw_writer.py            # Lossless raw session archiver + per-file SHA256 raw_manifest.json
│   ├── alignment.py             # Three-tier deterministic wire-to-internal tool-call alignment
│   ├── media.py                 # SHA256-deduplicated original image blob (PNG/JPEG/WebP/GIF) & observation registry
│   ├── models.py                # EpisodeRecord, ExchangeRecord, MediaBlob, ImageObservation, context reconstruction
│   ├── ingest/
│   │   ├── pipeline.py          # Thin 5-stage unidirectional pipeline orchestrator
│   │   ├── protocol.py          # WireAdapter protocol & image-ref helpers ($pi_rua_image + legacy fallback)
│   │   ├── wire_codex.py        # Codex Responses wire parser (Harness v1 & v2)
│   │   ├── wire_claude.py       # Claude Messages SSE/JSON wire parser
│   │   └── stages/
│   │       ├── contracts.py     # Typed stage outputs & shared parsing helpers
│   │       ├── discovery.py     # Stage 1: session artifacts, identity, outcome classification
│   │       ├── turns.py         # Stage 2: turn selection, benign episode-end cuts, billing ledger, tool constancy
│   │       ├── alignment.py     # Stage 3: wire-to-internal tool-call alignment & enrichment
│   │       ├── media_calibration.py  # Stage 4: zero-transcode media dedup & exact/derived camera calibration
│   │       └── atif_assembly.py # Stage 5: terminal episode-ending call annotation & atif==1.8.0 validation
│   ├── exporters/
│   │   ├── base.py              # EpisodeExporter protocol, ExportOptions, canonical turn sequence & terminal-call preservation
│   │   ├── openai_messages.py   # OpenAI Multimodal Messages JSONL exporter
│   │   └── ms_swift.py          # ms-swift multimodal JSONL exporter
│   └── storage/
│       ├── schema.py            # Frozen EPISODE_ARROW_SCHEMA & MANIFEST_ARROW_SCHEMA
│       └── parquet_store.py     # Single-writer atomic commits, TrajectoryReader, DuckDB SQL, compaction, GC
└── tests/
```

## Features

- **Orthogonal Outputs**: Save `raw` (full original session directory + `raw_manifest.json` per-file SHA256), `atif` (standardized **ATIF-v1.8** two-plane trajectories), or `[raw, atif]` independently. ATIF failure never blocks or rolls back `raw`.
- **Two ATIF Storage Containers**: Self-contained versioned **`parquet`** (`data/` with verbatim original PNG/JPEG/WebP/GIF bytes stored `UNCOMPRESSED` in `media_blobs.*.data`, rest `ZSTD`) or standard ATIF **`directory`** (`atif/<key>/trajectory.json` + `images/*`), both validated against pinned upstream `atif==1.8.0`.
- **Four P0 Contracts**:
  - **P0-1**: Exchange-level context reconstruction (`ExchangeRecord` + immutable `content_versions` + `reconstruct_exchange_context`), faithful under `sliding_window` image eviction, dropped turns, and chained `previous_response_id` requests.
  - **P0-2**: Three-tier deterministic wire-to-internal alignment (`AgentActivity` exact `item_id ↔ transport_call_id` bridge → direct same-ID → unique content anchor; ambiguous/unmatched calls never inject `K/T` or `physics_steps`).
  - **P0-3**: Single-writer lock (`data/.store.lock`), immutable `_staging/` / `shards/` / `manifests/vNNNNNN.parquet` with lineage metadata, atomic `data/CURRENT` pointer, lock-free snapshot-isolated `TrajectoryReader`, and explicit delayed `gc`.
  - **P0-4**: Separation of SHA256-deduplicated `MediaBlob` bytes (zero transcoding) and per-occurrence `ImageObservation` metadata, including exact $K_{\text{crop}} = M \cdot K_{\text{parent}}$ derivation for `crop_zoom`.
- **Cross-Backend, Multi-Version & Early Termination**: Supports Codex Responses (Harness v1 & v2), Claude Messages (Anthropic SSE & JSON), `training_only` (`train.jsonl`), `events_only` fallbacks, and clean preservation of verified terminal native-end tool calls when `stop_on_episode_ended: true`.
- **Training Export & Verification**: Exports `openai_messages`, `ms_swift`, and `atif_dir` with strict `effective_tools_sha256` consistency, default `trainable`-only and `oracle_assisted` filtering, atomic `export_manifest.json` accounting, offline self-consistent `verify`, and optional `--source-run` ledger & raw-file reconciliation.
- **Persistent NDJSON `pack-worker`**: Long-lived `python -m traj_store pack-worker` daemon over `stdin`/`stdout` (logs strictly to `stderr`) used by `exp_runner` by default (`use_pack_worker: true`, with per-episode subprocess fallback when disabled or unsupported) to amortize Python/PyArrow startup across online episode archival.

## Setup

```bash
uv venv .venvs/traj-tools --python 3.11
uv pip install --python .venvs/traj-tools/bin/python -e "tools/traj_store[dev]"
```

## CLI Quickstart

```bash
# 1. Pack an experiment run (offline default: outputs=[atif], container=parquet)
.venvs/traj-tools/bin/python -m traj_store pack-run \
  work_dirs/libero/demo_compact_v2_goal7_r1_20261121T112947Z \
  --out /tmp/store_demo_v2

# 2. Verify store integrity offline, or reconcile against the source work_dir
.venvs/traj-tools/bin/python -m traj_store verify /tmp/store_demo_v2 \
  --source-run work_dirs/libero/demo_compact_v2_goal7_r1_20261121T112947Z

# 3. Query scalar columns via DuckDB (column-pruned, read-only sandboxed)
.venvs/traj-tools/bin/python -m traj_store query /tmp/store_demo_v2 \
  "SELECT episode_id, completeness, task_success, num_turns, peak_prompt_tokens, total_tokens FROM episodes"

# 4. Export SFT dataset (enforces consistent effective_tools_sha256 and skips oracle_assisted)
.venvs/traj-tools/bin/python -m traj_store export /tmp/store_demo_v2 \
  --format openai_messages --only-success -o /tmp/export_sft

# 5. Unpack one episode to a standard ATIF-v1.8 directory & run delayed GC
.venvs/traj-tools/bin/python -m traj_store unpack /tmp/store_demo_v2 "<episode_key>" -o /tmp/unpacked_ep
.venvs/traj-tools/bin/python -m traj_store gc /tmp/store_demo_v2 --older-than 1h --keep-manifests 3
```

## Empirical Benchmark Report (Phase 4 · Measured on Real `work_dirs/libero/`)

### 1. Storage Footprint & File Count Breakdown (ATIF Parquet vs ATIF Dir vs Raw vs Video)

| Real Batch | Episodes | Source Sessions (`work_dir`) | ATIF Parquet (`data/`, lossless PNG) | ATIF Dir (`atif/`) | Raw (`raw/`, incl. manifests) | Video (`viz/videos/`) | ATIF-Only Compression | Ledger Reconciliation vs `summary.json` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `demo_compact_v2_goal7_r1` (v2 Codex) | 4 | 325.38 MiB / 7,400 files | **11.92 MiB / 3 files** (2.98 MiB/ep) | 16.45 MiB / 139 files | 327.26 MiB / 7,404 files | 0.315 MiB / 3 files | **27.3×** (2,467× fewer files) | Exact (`token_diffs={}`) |
| `demo_claude_code_v2_goal7_r1` (v2 Claude) | 1 | 67.65 MiB / 1,942 files | **3.57 MiB / 3 files** (3.57 MiB/ep) | 4.95 MiB / 42 files | 68.15 MiB / 1,943 files | 0.081 MiB / 1 file | **19.0×** (647× fewer files) | `http_attempts=41` exact; SSE tokens recovered (`3,553,343`)* |
| `deepseek_baseline12_noshell_r1` (v1 Codex) | 12 | 1,874.38 MiB / 41,180 files | **58.20 MiB / 3 files** (4.85 MiB/ep) | — | — | 2.652 MiB / 12 files | **32.2×** (13,727× fewer files) | Exact (`token_diffs={}`) |

> All sizes are binary MiB (`bytes / 1024²`) excluding store-level `.lock` files (`data/.store.lock`, `raw/.*.lock`, `atif/.*.lock`, `viz/.video.lock`); all three batches passed `verify_store(..., source_run=...)` with `ok=True`, `atif==1.8.0` schema validation, `media_blobs.*.data == UNCOMPRESSED`, and all other columns `ZSTD`.  
> \* `demo_claude_code_v2_goal7_r1/summary.json` records `null` for token totals and `http_attempts=41`; `traj_store` reconciles `http_attempts=41` and recovers full token usage (`3,553,343` tokens, `usage_unknown_attempts=0`) directly from `claude_messages` SSE/meta traces.

### 2. RowGroup Sizing Benchmark (`row_group_rows=1` vs `row_group_rows=10` on 12-Episode v1 Batch)

Measured on `deepseek_baseline12_noshell_r1` (12 episodes, 58.2 MB shard, `max_row_group_mb=64`):

| Metric | `row_group_rows=1` | `row_group_rows=10` (capped at 6 rows/RG by 64 MB) | Observation |
| :--- | :---: | :---: | :--- |
| Shard size | 58.43 MB | 58.19 MB | Only **+0.4%** overhead for RG=1 |
| Row groups (`rows_per_rg`) | 12 (`[1] * 12`) | 2 (`[6, 6]`) | — |
| Single-episode read amplification | **1.00×** | 6.00× | RG=1 eliminates 6× over-read |
| DuckDB scalar scan P50 / P95 | 47.91 ms / 50.12 ms | 46.26 ms / 52.23 ms | Virtually identical |
| `get_episode(include_media=False)` P50 / P95 | **79.67 ms** / 182.92 ms | 91.48 ms / 193.46 ms | RG=1 ~13% faster |
| `get_episode(include_media=True)` P50 / P95 | **97.79 ms** / 211.25 ms | 126.63 ms / 210.73 ms | RG=1 ~23% faster P50 |
| `get_blob_bytes()` P50 / P95 | **9.80 ms / 15.42 ms** | 53.11 ms / 62.25 ms | **RG=1 is 5.4× faster** for random image serving |

**Recommendation**: Because embedded raw PNG payloads dominate row size (~3–5 MB/episode), **`--row-group-rows 1`** is recommended for Trace Viewer / random episode serving workloads (1.0× read amplification, <10 ms P50 image fetch, +0.4% size overhead), while **`row_group_rows=10`** remains the default in `ParquetConfig` per the specification and can be tuned via `--row-group-rows`.

## Tests

```bash
.venvs/traj-tools/bin/pytest tools/traj_store/tests -v
```
