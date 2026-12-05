# Pi-RUA Unified Viewer (`tools/viewer`)

Single-port pure-Python Web application combining:

- **Experiments Hub & Live Dashboard (`/`)**: real-time SSE batch monitoring, 1M context & token/cost telemetry, cross-run comparison & config diff, allowlisted live logs, recipes catalog, and authoritative `work_dirs/registry_tags.json` metadata edits (`viewer/app.py`, `viewer/catalog.py`, modular routers under `viewer/routers/`, and native ES modules under `viewer/static/dashboard/`).
- **Embedded Trace Viewer (`/trace`)**: deep per-episode trajectory explorer (dual-camera Before/After, locate pins, 3-track telemetry & 3D path, conversation reader, raw `.json.gz` wire requests, HTTP Range rollout video) served directly in-process by Python FastAPI (`viewer/trace_service.py`, `viewer/study_builder.py`, `viewer/routers/trace.py`, and native ES modules under `viewer/static/trace/`), supporting `work_dirs/`, raw sessions, unpacked ATIF directories, and ATIF Parquet stores (`traj_store.reader`) with zero Node.js dependency.
- **Shared Authoritative Batch Projection**: Both `RunCatalogService` (`viewer/catalog.py`) and the Trace Viewer episode discovery layer (`viewer/study_builder.py`) consume `exp_runner.run_store.projector.project_dynamic_run` for `dynamic_worklist` runs, keeping Hub stats, live Monitor status, and Trace Viewer episode views consistent with `exp_runner` without duplicating state reconstruction.
- **Optional Entry-Key + Cookie Auth (`--auth`)**: fail-closed secret-token login (`/open/<key>`, `/open-trace/<key>`) required whenever binding a non-loopback host (`viewer/auth.py`).

## Package layout

```text
tools/viewer/
├── pyproject.toml
├── viewer/
│   ├── app.py             # FastAPI application factory (ViewerAppState, middleware, static mounts, routers)
│   ├── server.py          # CLI entrypoint & compatibility facade
│   ├── state.py           # ViewerAppState, BoundedLRUCache, and PathContainmentGuard helpers
│   ├── routers/           # Modular FastAPI routers (health, batches, evaluation, media, trace, _shared)
│   ├── catalog.py         # RunCatalogService, project_dynamic_run integration, logs, config diff, compare, metadata store
│   ├── study_builder.py   # Pure-Python study/episode/wire/storyboard builders (work_dir via project_dynamic_run + ATIF/Parquet)
│   ├── trace_service.py   # In-process Trace Viewer service backed by RunCatalogService & bounded LRU caches
│   ├── media.py           # MediaReaderPool & scoped /api/runs/{id}/media image helpers
│   ├── auth.py            # Optional __Host-rua-dash cookie auth & non-loopback fail-closed guard
│   ├── hub.py             # Backward-compatible re-export shim for viewer.catalog
│   ├── trace_api.py       # Backward-compatible re-export shim for viewer.trace_service & routers.trace
│   ├── trace_data.py      # Backward-compatible re-export shim for viewer.study_builder
│   └── static/
│       ├── dashboard/     # Native ES modules (main, state, utils, charts, monitor, hub_*)
│       ├── trace/         # Native ES modules, HTML entrypoints, and modular CSS (trace/css/)
│       ├── shared/        # Shared frontend helpers (api, compare_matrix, format, html, login, tokens.css)
│       └── fonts/         # Bundled typography assets
└── tests/                 # Python unit & integration tests
```

## Quick start

```bash
# Unified Hub + Live Dashboard + Trace Viewer (single port, live watch on work_dirs)
./exp viewer --port 8765
# Alias:
./exp dashboard --port 8765

# Specific run(s) only, or disable embedded Trace Viewer
./exp viewer <run_id_1> <run_id_2> --no-watch --port 8768
./exp viewer --no-trace --port 8768

# Standalone Trace Viewer (opens work_dir, comparison YAML, ATIF dir, or Parquet store)
./exp trace-viewer <run_id_or_store_path> --port 4173

# Non-loopback / shared port-forward with fail-closed entry-key + cookie auth
./exp viewer --auth --host 0.0.0.0 --port 9325

# Persistent local tmux Hub (1 session)
bash scripts/start_local_hub.sh start
```

## Testing

```bash
PYTHONPATH=src:tools/exp_runner:tools/viewer:tools/traj_store \
  .venvs/libero-local/planner/bin/python -m unittest discover -s tools/viewer/tests -v
```
