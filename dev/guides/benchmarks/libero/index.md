# LIBERO (including LIBERO-Plus & LIBERO-PRO)

Run **LIBERO**, **LIBERO-Plus**, and **LIBERO-PRO** evaluations through `./exp` using MuJoCo headless EGL rendering and dual calibrated RGB cameras (`agentview` and `robot0_eye_in_hand`).

---

## Setup Status

Managed LIBERO is the recommended first-run path. LIBERO-Plus and LIBERO-PRO are additional runtimes; PRO also needs the released perturbation assets described below. A passing environment doctor is required on the target machine and does not establish a model success rate.

## Prerequisites

- Linux `x86_64` with NVIDIA GPU (`nvidia-smi` visible) and working EGL drivers
- Python 3.11, `uv`, and `tmux` (for `--bg` runs)
- Planner Thin Overlay published (`./exp rebuild --allow-legacy-base --test`)

---

## 1. Install & Verify Managed LIBERO

The managed recipe installs pinned native dependencies (RoboUse `0.4.1`, MuJoCo `3.3.0`, `hf-libero 0.1.4`, RoboSuite `1.4.0`, BDDL `1.0.1`) and pinned assets from `lerobot/libero-assets` into the `cache_dir` configured in `configs/runtime.local.yaml`:

```bash
./exp env install libero
./exp env list
```

Run the zero-API local doctor:

```bash
mkdir -p work_dirs/libero-install-check
./exp env doctor libero --gpu 0 --image-size 320 \
  --report-path work_dirs/libero-install-check/doctor.json
```

Continue when doctor exits with status `0` and the JSON report contains `"passed": true`. A passing report verifies:

- Dual `320×320` RGB views (`agentview` and `robot0_eye_in_hand`);
- Camera intrinsics and extrinsics;
- Clean single-step simulation execution and port release.

!!! tip "Debugging install or doctor failures"
    Inspect `setup.log` inside the runtime directory on install failure, or re-run `./exp env doctor` with `--keep-artifacts` to preserve `service.log`. Configure `asset_mirrors` in `configs/runtime.local.yaml` if Hugging Face downloads require a mirror.

---

## 2. LIBERO-Plus & LIBERO-PRO Perturbation Suites

Install and verify the official perturbation runtimes with the same `./exp env` interface:

```bash
./exp env install libero_plus
./exp env doctor libero_plus --gpu 0 --image-size 320

./exp env install libero_pro
./exp env doctor libero_pro --gpu 0 --image-size 320
```

!!! warning "LIBERO-PRO missing transitive packages (`termcolor`, `future`)"
    If `./exp env install libero_pro` fails during the import check with `ModuleNotFoundError: No module named 'termcolor'` (from `robosuite`) or `'future'` (from `bddl`), install both packages into the runtime venv printed by the error and re-run install:

    ```bash
    uv pip install --python <libero_pro_runtime_root>/venv/bin/python termcolor future
    ./exp env install libero_pro
    ```

### Install Official LIBERO-PRO Perturbation Files (`bddl_files` & `init_files`)

The upstream `Zxy-MLlab/LIBERO-PRO` git repository does **not** include pre-generated `libero_*_task`, `libero_*_swap`, `libero_*_object`, or `libero_*_lan` perturbation files. Running `libero_pro/task_swap_80` without them fails with `FileNotFoundError: .../*.pruned_init`.

Download the official released `bddl_files/` and `init_files/` (50 verified initial states per task) from Hugging Face ([`zhouxueyang/LIBERO-Pro`](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)) into the managed runtime checkout, then restore tracked base files so `pi_rua`'s git cleanliness check (`libero_pro checkout has tracked modifications`) passes:

```bash
# Find <libero_pro_runtime_root> via `./exp env list`
RUNTIME_SRC="<libero_pro_runtime_root>/source"

git clone --depth 1 https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro /tmp/libero_pro_hf
cp -rf /tmp/libero_pro_hf/bddl_files/* "$RUNTIME_SRC/libero/libero/bddl_files/"
cp -rf /tmp/libero_pro_hf/init_files/* "$RUNTIME_SRC/libero/libero/init_files/"
rm -rf /tmp/libero_pro_hf

# Keep untracked official perturbation folders while restoring tracked base files
git -C "$RUNTIME_SRC" checkout -- .
```

Both benchmarks live under `configs/benchmarks/libero_plus.yaml` and `configs/benchmarks/libero_pro.yaml` with declarative `unit_cli_args` (`suite`, `init_state_index`, `settle_steps`, `max_steps`).

---

## 3. Plan & Launch an Evaluation

1. Export model credentials (see [Model Providers](../models.md)).
2. Validate the recipe offline with `./exp plan`:

```bash
./exp plan configs/experiments/libero/deepseek_libero_managed_demo.yaml
./exp launch configs/experiments/libero/deepseek_libero_managed_demo.yaml --bg
```

The managed demo selects one task, one repeat, one concurrent worker, and GPU `0`. Confirm those values in the plan. Launching the model incurs provider usage; inspect completion and the task outcome separately with `./exp dashboard --port 8768`. See the [Quickstart](../../getting-started/quickstart.md) for the full first-run workflow.

!!! warning "MuJoCo EGL GPU pinning on multi-GPU hosts"
    On hosts where MuJoCo EGL only exposes device `0`, slots assigned to GPU `1+` fail at startup with `RuntimeError: The MUJOCO_EGL_DEVICE_ID environment variable must be an integer between 0 and 0 (inclusive)`. Pin `execution.gpus: [0]` in LIBERO / LIBERO-PRO experiment YAMLs—multiple concurrent slots share GPU `0` cleanly.

For the pinned 12-task cross-suite smoke/dev benchmark (3 tasks each from Spatial, Object, Goal, and LIBERO-10 with SHA256-locked initial states), set `taskset: libero/baseline_12` in your experiment YAML. For the full Pi-RUA evaluation protocol and complete task catalogs (`libero/all_40`, `libero_pro/task_swap_80`), see [Evaluation Setting](../evaluation-setting.md).
