# Pi-RUA

**One Config, One Harness.**

Evaluate vision-language agents on robot manipulation and navigation tasks. One experiment YAML selects the benchmark, model, prompts, skills, and tools. A run records observations, actions, and results for inspection and comparison.

![Pi-RUA One Config, One Harness Workflow](assets/workflow-one-config.svg)

## Start with Your Goal

<div class="grid cards" markdown>

-   :material-play-circle-outline:{ .lg .middle } **Run your first task**

    ---

    Install the workspace and run one LIBERO episode. Check each step, then open its trajectory.

    [Install](getting-started/installation.md) · [First Evaluation](getting-started/quickstart.md)

-   :material-file-cog-outline:{ .lg .middle } **Build your harness**

    ---

    Start with a complete YAML example. Add a prompt and skill, configure tools, and inspect what takes effect.

    [One Config, One Harness](guides/one-config-one-harness.md)

-   :material-chart-box-outline:{ .lg .middle } **Compare evaluations**

    ---

    Select a benchmark, understand the scoring rules, and preserve the evidence behind a result.

    [Benchmarks](guides/benchmarks/index.md) · [Evaluation Setting](guides/evaluation-setting.md) · [Reproducibility](guides/reproducibility.md)

-   :material-code-braces:{ .lg .middle } **Extend the project**

    ---

    Implement a model adapter, tool, or environment. Find the owning component and the checks to run.

    [Extension Recipes](guides/extending.md) · [Development Boundaries](concepts/development.md)

-   :material-database-export-outline:{ .lg .middle } **Trajectories & SFT Export**

    ---

    Pack runs into ATIF-v1.8 Parquet, verify store integrity, query via DuckDB, and export `openai_messages`, `ms_swift`, or `atif_dir` datasets.

    [ATIF-v1.8 Trajectory Store](guides/trajectory-store.md) · [Dashboard & Trace Viewer](guides/viewer-and-trajectories.md)

</div>

## From Config to Results

Validate an experiment offline first with `./exp plan` (zero GPU or API calls), then launch and monitor after completing [installation](getting-started/installation.md) and the simulator/model checks in [First Evaluation](getting-started/quickstart.md):

```bash
./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
./exp launch configs/experiments/libero/deepseek_libero_managed_demo.yaml --bg
./exp dashboard --port 8768 --readonly
```

`./exp plan` validates and resolves one task and one worker offline. `launch` writes a run directory; `dashboard` lets you inspect its status, camera observations, and tool calls. Evaluation uses the configured model API.

![Experiments Hub with run status and results](assets/viewer/dashboard-hub.png)

[Explore the Dashboard and Trace Viewer](guides/viewer-and-trajectories.md), or use the [trajectory store](guides/trajectory-store.md) for analysis and export.

## Find a Specific Answer

- **Configuration fields and overrides:** [Experiment YAML Reference](guides/experiment-config.md).
- **CLI flags, tool schemas, and Python API:** [Reference](reference/index.md).
- **Architecture and execution flow:** [Concepts](concepts/index.md).
- **i2rt real-robot setup and operation:** [i2rt Guide](i2rt/index.md) → [Station Setup](i2rt/station-setup.md) → [Panel Operations](i2rt/operations.md).
- **Setup or runtime errors:** [Troubleshooting](guides/troubleshooting.md).

Config and context edits apply to new runs without rebuilding Python packages. Existing runs retain their frozen assets. Each benchmark has its own runtime and asset requirements; consult its [setup guide](guides/benchmarks/index.md) before evaluation.
