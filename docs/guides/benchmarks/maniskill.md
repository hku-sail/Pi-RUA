# ManiSkill 3

ManiSkill 3 uses the RoboUse worker bridge with SAPIEN 3, PhysX, and Vulkan. A managed installation recipe is available, but the checked-in `configs/benchmarks/maniskill_gpu.yaml` uses an older workspace-specific worker layout. Follow the managed configuration below for a new checkout.

## Prerequisites and Scope

- Complete [workspace installation](../../getting-started/installation.md), including the planner Thin Overlay.
- Use Linux `x86_64` with an NVIDIA GPU and working Vulkan drivers. Check `vulkaninfo --summary` before starting the simulator.
- Install required task assets in the managed runtime as requested by the simulator; a successful Python installation alone does not establish asset availability.
- The package recipe pins `mani-skill==3.0.1`. Runtime installation and a passing doctor are required on each target host; offline config validation does not test physics or rendering.

## 1. Install and Verify

```bash
./exp env install maniskill_gpu
mkdir -p work_dirs/maniskill-install-check
./exp env doctor maniskill_gpu --gpu 0 \
  --report-path work_dirs/maniskill-install-check/doctor.json
```

Continue when the command exits with status `0` and the report contains `"passed": true`. On failure, add `--keep-artifacts` and inspect the failed step and service log. See [Troubleshooting](../troubleshooting.md) for Vulkan driver errors.

## 2. Select the Managed Runtime

Save this as `configs/benchmarks/maniskill_managed.yaml`:

```yaml
name: maniskill_gpu
description: ManiSkill GPU through the managed runtime
env_ref: maniskill_gpu
backend: local_venv
verify_native_harness: true
cameras: [scene, front]
```

`env_ref` resolves both native and worker Python from the installed runtime. Do not copy the legacy benchmark's `native_python`, `worker_python`, or Vulkan ICD path unless you intentionally maintain that separate worker installation. The shell environment must expose the valid host Vulkan configuration.

## 3. Create and Run an Experiment

Save this as `configs/experiments/maniskill/managed_core.yaml` (create the directory first):

```yaml
name: maniskill_managed_core
benchmark: maniskill_managed
taskset: maniskill/core_vision_5
protocol: direct_rgb_compact_v2
model: deepseek_official
harness_overrides:
  execution:
    context_policy: identity
execution:
  repeats: 1
  concurrency: 1
  gpus: [0]
  max_retries_per_job: 0
```

The checked-in taskset expands **5 tasks × 5 seeds = 25 episodes**, not one episode. For a smaller first model run, copy the taskset to a new name and retain one task and one seed, then reference that name above.

After configuring [model credentials](../models.md):

```bash
./exp plan configs/experiments/maniskill/managed_core.yaml
./exp launch configs/experiments/maniskill/managed_core.yaml --bg
./exp dashboard --port 8768
```

Confirm the plan's task count and GPU selection before launching; model execution can incur API charges. A completed episode and a successful task are different outcomes: inspect both the run status and task result in the Dashboard.

## Observation and Evaluation Limits

The benchmark requests `scene` and `front` RGB views. Optional depth can be enabled through `harness_overrides.sensors.depth`, but that changes the observation setting and must be reported separately from RGB-only evaluation. ManiSkill is outside the primary [evaluation matrix](../evaluation-setting.md).
