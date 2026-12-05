# First Evaluation

Run one LIBERO task end-to-end and inspect the trajectory in the Dashboard.

- **Prerequisites:** Complete [Installation](installation.md) (planner workspace + LIBERO runtime on GPU `0`).
- **Recipe used:** `configs/experiments/libero/deepseek_libero_managed_demo.yaml` (1 task, 1 repeat, GPU `0` — [shown below](#recipe-used-by-this-guide)).

---

## 1. Inspect the Plan *(offline, no API calls)*

```bash
./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
```

Verify the key fields in the JSON output:

```json
{
  "units_count": 1,
  "repeats": 1,
  "total_planned_episodes": 1,
  "concurrency": 1,
  "gpus": [0],
  "packages_verified": true
}
```

!!! warning "Check `packages_verified`"
    A plan can succeed while still emitting a `package_warning` (e.g. missing simulator runtime or stale overlay). Resolve any warning before launching—see [Troubleshooting](../guides/troubleshooting.md).

---

## 2. Verify the Simulator *(GPU check, no API calls)*

```bash
./exp env list
./exp env doctor libero --gpu 0 --image-size 320
```

Confirm `doctor` exits `0` with `"passed": true`. If it fails, re-run with `--keep-artifacts` to inspect `service.log` and check [LIBERO setup](../guides/benchmarks/libero.md).

---

## 3. Verify the Model *(makes live API calls)*

```bash
export DEEPSEEK_API_KEY="<your-api-key>"
./exp check-models deepseek_official
./exp preflight --model deepseek_official
```

Confirm both checks pass (including vision and tool-calling preflight). To use a different provider, see [Model Providers](../guides/models.md).

---

## 4. Launch and Inspect the Result

Launch the single-episode run in the background:

```bash
./exp launch configs/experiments/libero/deepseek_libero_managed_demo.yaml --bg
./exp ls
```

Note the **run ID**, **run directory**, and **tmux session** printed by `launch`, then start the Dashboard:

```bash
./exp dashboard --port 8768 --readonly
```

Open the printed URL (default `http://127.0.0.1:8768`) to watch live status, camera observations, and tool calls.

![Batch Monitor showing an archived 40-task LIBERO evaluation with suite pass rates, dual-camera preview, and token/cache metrics (active runs stream live via SSE in the same view)](../assets/viewer/dashboard-monitor.png)

Open the embedded **Trace Viewer** (`/trace`)—or launch `./exp trace-viewer <run_dir>`—for the **Run Overview** (summary metrics, outcome distribution, and validation checks) and drill into any episode for dual-camera RGB observations, tool receipts, and 3D trajectory replay:

![Trace Viewer Run Overview showing summary metrics, outcome distribution, and validation checks](../assets/viewer/trace-viewer-overview.png)

![Trace Viewer Episode Detail showing dual-camera RGB observations, tool receipts, and 3D trajectory replay](../assets/viewer/episode-detail-hero.png)

??? tip "Running on a remote GPU host? Forward the port over SSH"
    Run this on your local machine (replacing `<user>@<gpu-host>` and the bound port if it changed), then open `http://127.0.0.1:8768`:

    ```bash
    ssh -N -L 8768:127.0.0.1:8768 <user>@<gpu-host>
    ```

### Follow Logs or Print a Summary

```bash
./exp logs <run_id> -f   # Ctrl-C stops tailing; the background run continues
./exp report <run_id>    # Print current outcome metrics
```

!!! note "Task outcome vs. execution health"
    A completed episode that does not solve the manipulation task is still a valid evaluation result—separate it from startup, provider, or infrastructure errors.

---

<a id="5-interrupt-and-resume"></a>

## 5. Interrupt and Resume *(optional)*

To stop a background run cleanly, attach to its experiment tmux session and press `Ctrl-C`:

```bash
tmux -L robot-exp ls
tmux -L robot-exp attach -t <experiment-session>
```

Wait for shutdown, then resume with the same frozen assets and overlay:

```bash
./exp resume <run_id> --bg
```

!!! note
    Re-running `./exp launch` creates a **new** run; use `./exp resume <run_id>` to continue an existing one. For recovery flags on exhausted retries, see [Batch Experiments](../guides/experiments.md).

---

## Recipe Used by This Guide

<!-- example-source: configs/experiments/libero/deepseek_libero_managed_demo.yaml -->
```yaml
name: deepseek_libero_managed_demo
description: "Single LIBERO Goal task with DeepSeek Flash and the managed EGL runtime"

benchmark: libero_managed
taskset: libero/demo_goal7
protocol: direct_rgb_compact_v2
model: deepseek_official

harness_overrides:
  execution:
    context_policy: identity

execution:
  repeats: 1
  concurrency: 1
  gpus: [0]
  base_port: 19700

tags: [demo, libero, deepseek, harness_v2]
```

## Next Steps

- **[One Config, One Harness](../guides/one-config-one-harness.md)** — Customize prompts, skills, and tools in your own recipe.
- **[Experiment YAML Reference](../guides/experiment-config.md)** — Look up batch scheduling and override merge rules.
- **[Evaluation Setting](../guides/evaluation-setting.md)** — Move from a smoke test to the standard evaluation suite.
- **[Dashboard & Trace Viewer](../guides/viewer-and-trajectories.md)** — Compare runs and inspect 3D trajectories.
