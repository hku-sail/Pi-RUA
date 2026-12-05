# Dashboard & Trace Viewer

Pi-RUA ships a standalone, zero-rebuild observability package (`tools/viewer/`, `robot-viewer`) in the `uv` workspace—a unified read-only Web UI combining the **Experiments Hub**, **Online Dashboard**, and **3D Trace Viewer**.

For long-term archival, Parquet schemas, DuckDB SQL queries, and SFT/RL dataset export (`./exp traj`), see [ATIF-v1.8 Trajectory Store](trajectory-store.md).

---

## 1. Online Dashboard & Experiments Hub (`./exp dashboard`)

`./exp dashboard` (alias `./exp viewer`) launches the Experiments Hub and live SSE monitor. If the requested `--port` is already occupied, it automatically selects the next free port and prints the bound URL.

### Common Launch Modes

```bash
# 1. Watch all runs under work_dirs/ live (auto-discovery)
./exp dashboard --port 8768

# 2. Aggregate specific active runs into a single focused dashboard
./exp dashboard \
  work_dirs/libero/<run_id_1> \
  work_dirs/robotwin/<run_id_2> \
  work_dirs/r2r_ce/<run_id_3> \
  --no-watch --no-trace --port 8811

# 3. Run persistently in the background (reusing the robot-exp tmux socket)
tmux -L robot-exp new-session -d -s dash_all \
  "./exp dashboard work_dirs/<bench>/<run_1> work_dirs/<bench>/<run_2> --no-watch --no-trace --port 8811"
```

### Experiments Hub & Live Monitor Walkthrough

1. **Experiments Hub (`/`)** aggregates all tracked or explicitly passed runs in one table—displaying live slot counts, valid pass rates, combined token usage, KV cache hit ratios, and estimated API cost across benchmarks. Click **Monitor** on any row to drill into live execution, or **Logs** / **Edit** to inspect worker logs and tags.

![Pi-RUA Experiments Hub aggregating five active benchmarks](../assets/viewer/dashboard-hub.png)

2. **Batch Monitor (`Monitor` tab)** streams real-time SSE updates for active runs—and provides the same full inspection layout for archived runs—showing valid success rate, per-suite breakdown, camera trajectory preview (`External camera` / `Wrist camera`), context-window peak utilization, cache hit rate, estimated token cost, and per-task results. Use the top batch selector to switch between runs without leaving the monitor.

![Pi-RUA Batch Monitor showing an archived 40-task LIBERO evaluation with suite pass rates, dual-camera trajectory preview, and token/cache metrics](../assets/viewer/dashboard-monitor.png)

### Key Options

| Flag | Purpose |
| :--- | :--- |
| `[runs ...]` | Explicit run IDs or paths to monitor. Omit to auto-discover runs under `work_dirs/`. |
| `--no-watch` | Disable live `work_dirs/` auto-discovery when explicit `runs` are passed (keeps the view focused and avoids scanning unrelated runs). |
| `--no-trace` | Disable the embedded Trace Viewer backend (`/api/study` indexing). **Recommended for fast live monitoring** when `work_dirs/` sits on FUSE/network storage or when many workers are active. |
| `--watch-root <dir>` | Watch an additional directory for live runs (repeatable). |
| `--readonly` | Disable metadata edits (tags, notes, pins) from the UI. |
| `--auth` / `--auth-dir` | Enable passphrase + cookie authentication (required when binding `--host` beyond `127.0.0.1`). |
| `--host` / `--port` | Bind address (default `127.0.0.1`) and preferred port. |

See `./exp dashboard --help` or the [`./exp` CLI Reference](../reference/cli-exp.md) for the complete option list.

!!! tip "Fast connection on FUSE / busy hosts (`--no-trace`)"
    By default, the Dashboard embeds the Trace Viewer backend and probes `/api/study` on page load. On network/FUSE filesystems or hosts running many concurrent simulator slots, scanning episode traces and media can stall the browser on `Connecting...`. Launch with `--no-watch --no-trace` for snappy live monitoring, and open `./exp trace-viewer` separately when inspecting detailed trajectories.

---

## 2. Standalone Trace Viewer (`./exp trace-viewer`)

Open the 3D Trace Viewer directly on one or more runs, a Parquet/ATIF store, or a comparison YAML without starting the live batch monitor:

```bash
# Auto-discover all runs under work_dirs/ (omit positional paths)
./exp trace-viewer --port 8769

# Single run directory or run ID
./exp trace-viewer work_dirs/<benchmark>/<run_id> --port 8769

# Open/compare all runs under a benchmark folder via shell glob
./exp trace-viewer work_dirs/<benchmark>/* --port 8769

# Compare multiple runs side-by-side with custom labels
./exp trace-viewer \
  "Identity=work_dirs/libero/<run_a>" \
  "CompactV2=work_dirs/libero/<run_b>" \
  --port 8769

# Open a packed ATIF-v1.8 Parquet store or pass repeatable --trace-root paths
./exp trace-viewer work_dirs/traj_stores/main --port 8769
./exp trace-viewer --trace-root work_dirs/<benchmark>/<run_id> --port 8769
```

!!! note "Pass concrete run directories, not benchmark parent folders"
    Explicit positional paths and `--trace-root` expect a concrete run directory (containing `experiment.json` / `manifest.json` / `episodes/`), an ATIF directory, or a Parquet store, and disable `work_dirs/` auto-discovery. Passing a benchmark parent directory such as `work_dirs/r2r_ce` does not recurse into child runs and will show 0 episodes—use `work_dirs/r2r_ce/<run_id>`, `work_dirs/r2r_ce/*`, or omit the path to auto-discover all runs under `work_dirs/`.

See `./exp trace-viewer --help` for full arguments (`--trace-root`, `--host`, `--port`).

### Run Overview

Opening a run or store lands on the **Run Overview**, summarizing episode counts, success rate, total actions, simulation steps, execution verification, outcome distribution, and store/work-dir validation checks:

![Pi-RUA Trace Viewer Run Overview showing summary metrics, outcome distribution, and validation checks](../assets/viewer/trace-viewer-overview.png)

### Per-Episode Detail Replay

Selecting any episode opens the **Episode Detail** view with synchronized dual-camera RGB observations, structured tool-call receipts, and interactive 3D end-effector trajectory replay:

![Pi-RUA Trace Viewer Episode Detail showing dual-camera RGB observations, tool receipts, and 3D trajectory replay](../assets/viewer/episode-detail-hero.png)

!!! note "Early termination with `stop_on_episode_ended: true`"
    When `harness_overrides.execution.stop_on_episode_ended: true` is configured in an experiment recipe (resolved harness path `execution.stop_on_episode_ended`), the agent stops immediately (`stop_reason="episode_ended"`) if a successful non-completion tool receipt reports native environment termination before an explicit `finish` call (explicit `finish` calls still return their receipt so the model's final response ends the turn). Those native-end trajectories terminate cleanly on the final tool receipt without a trailing assistant confirmation turn—this is expected and preserved cleanly in both Trace Viewer and ATIF Parquet exports.

### What You Can Inspect

- **Experiments Hub (`/`)**: Browse all runs across benchmarks and tasksets, filter by tags, tasksets, or models, and jump straight into Trace Viewer Benchmarks or side-by-side comparisons.
- **Live Online Dashboard (SSE)**: Real-time unit status, pass/fail breakdown, throughput, context-window utilization (up to 1M context), token & cache-hit accounting, and live worker logs.
- **Embedded / Standalone 3D Trace Viewer (`/trace`)**:
  - **Benchmarks Leaderboard (`#/benchmarks`)**: Group runs by environment (`benchmark`/`taskset`, e.g., `libero/baseline_12`), filter by model/protocol/completeness, pin an in-table baseline to inspect `Δ pp` gains/regressions at a glance, and select up to 8 methods for deep comparison;
  - **Cross-Method Comparison (`#/compare`)**: Baseline-relative deltas (valid pass rate, shared-task macro accuracy, steps, rounds, tokens, wall time), resolved vs. effective harness diff, suite breakdown, and a `Task × Method` alignment matrix with `Disagreements` / `Improved` / `Regressed` filters;
  - **Same-Task Episode Switcher**: Jump directly from the comparison matrix into an episode trace and switch across compared methods on the same task from the episode header;
  - Synchronized multi-view RGB observations per turn, interactive 3D end-effector trajectory plots, pixel localization crosshairs (`locate` / `crop_zoom` / epipolar overlays), and complete wire JSON exchanges.

---

## Related

- [ATIF-v1.8 Trajectory Store (`./exp traj`)](trajectory-store.md) — On-disk Parquet layout, Arrow schemas, DuckDB querying, and SFT/RL export.
- [`./exp` CLI Reference](../reference/cli-exp.md) — Auto-generated flag reference for `./exp dashboard`, `./exp trace-viewer`, and `./exp traj`.
