# Workspace Overview

Edit configurations, prompts, and skills without rebuilding. New runs freeze the selected files; active and resumed runs retain their original assets. Engine changes require a new code snapshot.

---

## Terms Used in These Guides

| Term | Meaning |
| --- | --- |
| Experiment recipe | YAML selecting a benchmark, taskset, protocol, model, and batch settings |
| Benchmark | Environment integration and its runtime/camera configuration |
| Taskset | Task definitions and seed or initial-state selection |
| Protocol / harness | Agent tools, prompts, skills, observations, and execution policies; the resolved harness is what those policies become for a run |
| Episode | One task attempt with a particular initial condition and model session |
| Run | A launched batch, including its jobs, attempts, frozen configuration, and results |
| Thin Overlay | An immutable snapshot of workspace packages layered over base Python dependencies |
| Harness fingerprint | Hash of resolved harness policies and selected assets, not the entire experiment; see [Reproducibility](../guides/reproducibility.md) |

## The Five Workspace Zones

| Zone | Path | Rebuild Required? | Role |
|---|---|---|---|
| **1. Declarative Configs** | `configs/` | **No** | Orthogonal building blocks: `benchmarks/`, `tasksets/`, `protocols/`, `models/`, `comparisons/`, and experiment recipes under `configs/experiments/` |
| **2. Prompts and Skills** | `context/{prompts,skills}/` | **No** | Selected prompt and skill files are copied into new runs' `frozen_assets/` and included in `harness_sha256` |
| **3. Core Engine & Orchestrator** | `src/pi_rua/`, `tools/exp_runner/` | **Yes (`./exp rebuild`)** | Built into an immutable Thin Overlay snapshot so active experiments never race with ongoing development |
| **4. Viewer & Trajectory Store** | `tools/viewer/`, `tools/traj_store/` | **No** | Dashboard / Trace Viewer (`./exp dashboard`) and trajectory tools (`./exp traj`); edits do not change a run's frozen agent assets |
| **5. Run Outputs & Thin Containers** | `work_dirs/`, `docker/` | **No** (one-time Docker build per simulator) | Per-benchmark run directories, auto-generated `work_dirs/EXPERIMENTS.md` ledger, and thin simulator Dockerfiles |

---

## Four Configuration Building Blocks

An experiment recipe under `configs/experiments/<benchmark>/` combines four reusable definitions:

```mermaid
flowchart LR
    B["Benchmark<br/>configs/benchmarks/"] --> E["Experiment Recipe<br/>configs/experiments/"]
    T["Taskset<br/>configs/tasksets/"] --> E
    P["Protocol<br/>configs/protocols/"] --> E
    M["Model Profile<br/>configs/models/"] --> E
    E -->|"./exp plan / launch"| R["Frozen Run + harness_sha256<br/>work_dirs/&lt;benchmark&gt;/&lt;run_id&gt;/"]
```

- **Benchmark**: Simulator backend, cameras, environment variables, and `env_ref` / Docker image.
- **Taskset**: Pinned task lists, deterministic initial states, seed grids, or sequential chains (e.g., CALVIN 5-step chains).
- **Protocol**: Harness v2 control policy (`mcp_only` vs controlled scratch shell, tools, skills, sensors, context policy).
- **Model**: VLM endpoint, `provider_profile`, credential env var name, context window, and preflight rules.

To ablate a single parameter (such as image resolution, `crop_zoom`, or `context_policy`), add a concise `harness_overrides:` block inside the experiment YAML instead of cloning a protocol file.

---

## Immutable Thin Overlays (`./exp rebuild`)

When you modify Python code under `src/pi_rua/` or `tools/exp_runner/`, running:

```bash
./exp rebuild --allow-legacy-base --test
```

builds local wheels for `pi-rua`, `pi-rua-runtime`, and `robot-exp-runner`, publishes a new timestamped snapshot directory, and atomically flips the `LATEST` symlink.

- **In-flight batches and `./exp resume`** remain pinned to the exact overlay recorded when the run started.
- **New `./exp plan` / `./exp launch` invocations** automatically pick up `LATEST`.

---

## Inspect the Workspace

Query available commands, environments, recipes, and runs:

```bash
./exp --help          # Top-level commands
./exp env list        # Installed vs available simulator runtimes
./exp recipes         # Discovered experiment recipes
./exp ls              # Active & recent runs (refreshes work_dirs/EXPERIMENTS.md)
```

For full auto-generated command flags, embodied tools, and schema definitions, see the [Reference](../reference/index.md).
