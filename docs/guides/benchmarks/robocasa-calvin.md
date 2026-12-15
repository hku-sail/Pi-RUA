# RoboCasa & CALVIN

**RoboCasa** (`robosuite 1.5.2`, 3-view kitchen manipulation) and **CALVIN** (`PyBullet`, 5-subtask LH-MTLC sequential chains) have third-party dependency trees that conflict with MuJoCo/LIBERO (`robosuite 1.4.0`). Both are supported through isolated local virtualenvs or **thin zero-rebuild Docker containers**.

---

## Prerequisites and Setup Scope

Complete [workspace installation](../../getting-started/installation.md), including the Thin Overlay. Use Linux with an NVIDIA GPU and working EGL; Docker additionally requires Docker and NVIDIA Container Toolkit. Installation downloads simulator dependencies and assets. Model credentials are needed only for model preflight and evaluation, not for doctor.

Both benchmark configs currently select `backend: local_venv`. Installing a Docker image does **not** change how an experiment launches. If you choose Docker, set `backend: docker` in the corresponding benchmark YAML before planning; preserve its `env_ref` and other settings. The doctor `--backend` flag applies only to that doctor invocation.

## 1. Provision & Verify

=== "Thin Docker Containers (Recommended)"

    Build each base simulator image once (workspace code is mounted read-only at runtime via Thin Overlay):

    ```bash
    # RoboCasa
    ./exp env install robocasa --backend docker
    ./exp env doctor robocasa --backend docker --gpu 0 --image-size 320

    # CALVIN
    ./exp env install calvin --backend docker
    ./exp env doctor calvin --backend docker --gpu 0 --image-size 200
    ```

=== "Isolated Local Virtualenv"

    ```bash
    ./exp env install robocasa
    ./exp env doctor robocasa --gpu 0 --image-size 320

    ./exp env install calvin
    ./exp env doctor calvin --gpu 0 --image-size 200
    ```

!!! note "First-time RoboCasa install & MuJoCo EGL GPU pinning"
    - The first `./exp env install robocasa` installs `robosuite` / `robocasa` and downloads kitchen texture, fixture, and object assets (expect ~15–30 minutes depending on network and filesystem speed).
    - On multi-GPU hosts where MuJoCo EGL only exposes device `0` (`MUJOCO_EGL_DEVICE_ID must be an integer between 0 and 0`), pin `execution.gpus: [0]` in your RoboCasa experiment YAML; multiple concurrent slots share GPU `0` cleanly.

---

## 2. Benchmark Characteristics

A successful doctor exits with status `0` and prints `"passed": true`. Use `--report-path work_dirs/doctor.json` to retain a report (create its parent directory first), or `--keep-artifacts` to inspect a failed service. Asset installation time depends on download bandwidth and storage; installation success alone does not verify rendering.

### RoboCasa (`configs/benchmarks/robocasa.yaml`)

- **Cameras**: `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand` (MuJoCo EGL).
- **Control semantics**: Native single-process `PandaOmron` arm-only `OSC_POSE` control (`control_mode: full_6dof` by default; `translation_only` preserves fixed orientation and prunes rotation parameters from `move`).
- **Tasksets**: `configs/tasksets/robocasa/` (`atomic_24` primary evaluation set; `atomic_core`, `smoke_2`). See [Evaluation Setting](../evaluation-setting.md) for the full 24-task catalog.

### CALVIN (`configs/benchmarks/calvin.yaml`)

- **Cameras**: `rgb_static` + `rgb_gripper` (heterogeneous PyBullet EGL resolutions).
- **Sequential chains**: Evaluates 5-subtask LH-MTLC chains (`configs/tasksets/calvin/`), using `submit_subtask` in agent-finish chain mode.
- **ATIF archival**: Chain-length metrics are preserved automatically in `./exp traj` Parquet exports.

See [Docker & Harbor Bridge](../docker-and-harbor.md) for custom Dockerfile builds and asset mounts.

## 3. Start with Small Experiments

Create the destination directory and save one of the following recipes. These use the checked-in benchmark, taskset, protocol, and model definitions. Set the benchmark backend as described above and configure [model credentials](../models.md).

=== "RoboCasa: two tasks"

    Save as `configs/experiments/robocasa/first_run.yaml`:

    ```yaml
    name: robocasa_first_run
    benchmark: robocasa
    taskset: robocasa/smoke_2
    protocol: direct_rgb_compact_v2
    model: deepseek_official
    harness_overrides:
      sensors:
        strict_image_size_check: false
      execution:
        context_policy: identity
    execution:
      repeats: 1
      concurrency: 1
      gpus: [0]
      max_retries_per_job: 0
    ```

    ```bash
    ./exp plan configs/experiments/robocasa/first_run.yaml
    ./exp launch configs/experiments/robocasa/first_run.yaml --bg
    ```

=== "CALVIN: two chains"

    Save as `configs/experiments/calvin/first_run.yaml`:

    ```yaml
    name: calvin_first_run
    benchmark: calvin
    taskset: calvin/smoke_2
    protocol: direct_rgb_compact_v2
    model: deepseek_official
    harness_overrides:
      sensors:
        strict_image_size_check: false
      execution:
        context_policy: identity
    execution:
      repeats: 1
      concurrency: 1
      gpus: [0]
      max_retries_per_job: 0
    ```

    ```bash
    ./exp plan configs/experiments/calvin/first_run.yaml
    ./exp launch configs/experiments/calvin/first_run.yaml --bg
    ```

Before launching, confirm **two jobs**, single concurrency, the intended GPU, and the chosen native backend in the plan. CALVIN jobs are five-subtask chains, so two chains do not mean two individual subtasks. Model execution incurs provider usage. Inspect run status and per-task outcomes using `./exp dashboard --port 8768`; a completed process alone does not establish task success.

## Known Limits and Larger Evaluations

The examples disable strict image-size equality because these environments may expose different camera resolutions. They retain the RGB-only protocol; keep depth and privileged observations disabled for comparisons with the standard setting.

For RoboCasa's 24-task evaluation, use `configs/experiments/robocasa/deepseek_robocasa_atomic24_identity.yaml` after checking its concurrency (currently six). CALVIN remains outside the primary 294-episode matrix; report chain progress separately from independent-task success rates. These recipes are configuration examples, not a claim of measured model performance.
