# `configs/local/` — Machine-Local & Ad-Hoc Experiment Overlays

All files in this directory (except this `README.md`) are **gitignored** via `.gitignore`:

```gitignore
/configs/local/*
!/configs/local/README.md
```

Use `configs/local/` for:
- One-off debugging, pilot sweeps, or private parameter tuning YAMLs that should not pollute tracked `configs/experiments/`.
- Single-level inheritance from tracked canonical recipes via `extends: ../experiments/<benchmark>/<baseline>.yaml`.

## Resolution Priority

`./exp plan`, `./exp prepare`, and `./exp launch` resolve relative recipe paths in the following order:
1. Direct filesystem path (e.g., `./configs/local/my_debug.yaml` or `<run_dir>/resolved_config.yaml`)
2. `configs/local/<spec>`
3. `configs/experiments/<spec>`

## Tip: Prefer CLI Overrides Over New YAML Files

For topology changes, task subsets, or remaining-job reruns, prefer zero-file CLI overrides:

```bash
# Override GPUs, concurrency, base port, or model without writing a new YAML
./exp launch libero/deepseek_ctx_dev12_arm5_v2.yaml --gpus 0,1,2,3 --workers 8 --base-port 26000

# Rerun only unfinished jobs from a prior run directory
./exp launch robodojo/baseline.yaml --filter-remaining-from <prior_run_id> --gpus 0,1 --workers 4
```

Every prepared run freezes `resolved_config.yaml`, `resolved_harness.json`, `effective_harness.json`, and `override_manifest.json` inside `run_dir` for 100% standalone reproducibility.
