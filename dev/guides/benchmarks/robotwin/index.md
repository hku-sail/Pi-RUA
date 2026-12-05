# RoboTwin 2.0

Run dual-arm Aloha-AgileX RGB evaluations on **RoboTwin 2.0** through `./exp` using SAPIEN 3 + CuRobo in an isolated native virtual environment.

---

## Setup Status

RoboTwin requires manual native preparation. `./exp env install robotwin` does not build CuRobo or download the assets for you. Complete the steps below, register the prepared runtime, and run doctor before launching a model evaluation. The dependency combination below records the existing setup recipe; validate it on your own GPU and driver version.

## Prerequisites

- Linux `x86_64`, NVIDIA GPU with Vulkan/EGL drivers, CUDA Toolkit `12.4` (the documented A100 setup uses SAPIEN `3.0.0b1`, PyTorch `2.4.1+cu124`, CuRobo `0.7.8`, NumPy `1.26.4`)
- System packages (Debian/Ubuntu): `python3.11-dev`, `build-essential`, `ninja-build`, `libegl1`, `libgl1`, `libvulkan1`, `vulkan-tools`, `git`, `unzip`, `ffmpeg`, `tmux`
- Planner Thin Overlay published (`./exp rebuild --allow-legacy-base --test`)

---

## 1. Install RoboTwin & CuRobo in an Isolated Venv

Clone the pinned RoboTwin commit and install native dependencies into `.venvs/robotwin` (isolated from the planner environment):

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git .robotwin-downloader
git -C .robotwin-downloader checkout --detach ea8b21121ebb3cd201ff5b3fe361944ac94eda3f

uv venv .venvs/robotwin --python 3.11
robotwin_python="$PWD/.venvs/robotwin/bin/python"

uv pip install --python "$robotwin_python" \
  --index-url https://download.pytorch.org/whl/cu124 'torch==2.4.1'

uv pip install --python "$robotwin_python" \
  'numpy==1.26.4' 'scipy==1.10.1' 'sapien==3.0.0b1' 'mplib==0.2.1' \
  'open3d==0.18.0' 'opencv-python-headless==4.10.0.84' \
  'gymnasium==0.29.1' 'transforms3d==0.4.2' 'trimesh==4.4.3' \
  'imageio==2.34.2' 'toppra==0.6.11' h5py msgpack 'msgpack-numpy==0.4.8' \
  'pydantic>=2,<3' 'PyYAML>=6,<7' 'pillow>=10' 'rich>=13' 'jsonschema>=4.18' \
  'httpx>=0.28,<1' 'fastapi>=0.115,<1' 'uvicorn>=0.29,<1' opentelemetry-api \
  'huggingface-hub==0.25.0' 'setuptools==69.5.1' 'setuptools-scm==8.3.1' wheel
```

Build CuRobo `v0.7.8` against CUDA Toolkit 12.4:

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version

git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git \
  .robotwin-downloader/envs/curobo
uv pip install --python "$robotwin_python" --no-build-isolation \
  .robotwin-downloader/envs/curobo \
  'numpy==1.26.4' 'scipy==1.10.1' 'numpy-quaternion==2024.0.13' \
  'scikit-image==0.24.0' 'warp-lang==1.12.0'

"$robotwin_python" -c 'import sapien, mplib, open3d, torch; from curobo.wrap.reacher.motion_gen import MotionGen; assert torch.cuda.is_available(); print(torch.__version__)'
```

Download the required upstream RoboTwin 2.0 assets from Hugging Face ([`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)) into `.robotwin-downloader/assets/` (following the [upstream RoboTwin installation guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)):

```bash
cd .robotwin-downloader/assets
# Required for all 50 demo_clean tasks (embodiments + full 129-pack object library, ~3.5 GB)
curl -L -C - -o embodiments.zip "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/main/embodiments.zip"
curl -L -C - -o objects.zip "https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/main/objects.zip"
unzip -q -o embodiments.zip && rm -f embodiments.zip
unzip -q -o objects.zip && rm -f objects.zip
cd ..
"$robotwin_python" ./scripts/update_embodiment_config_path.py
cd ..
```

!!! warning "Full `objects.zip` required for `robotwin/clean_50`"
    Running `robotwin/clean_50` with only a partial subset of `assets/objects/` causes tasks with missing object packs (e.g., `dump_bin_bigbin`, `hanging_mug`, `lift_pot`) to fail during `setup_demo` with `AttributeError: 'NoneType' object has no attribute 'get_pose'`. `background_texture.zip` (~11 GB) is only needed for `demo_randomized` and can be skipped for `demo_clean`.

---

## 2. Register the Prepared Runtime

Run this from the repository root with the planner Python created during workspace installation. It records the prepared interpreter and source checkout without installing the harness into the native base. The `cache_dir` must match `configs/runtime.local.yaml` (the example uses the default):

```bash
.venvs/libero-local/planner/bin/python - <<'PYTHON'
from pathlib import Path
from pi_rua.envs.deployment.config import SetupConfig
from pi_rua.envs.deployment.setup import setup

runtime = setup(SetupConfig(
    integration="robotwin",
    runtime_python=Path(".venvs/robotwin/bin/python"),
    native_root=Path(".robotwin-downloader"),
    cache_dir=Path(".runtime-cache/envs"),
))
print(runtime.root)
PYTHON
```

The experiment benchmark also names `.venvs/robotwin/bin/python` and `.robotwin-downloader`. If you use different locations, update `native_python` and `native_root` in `configs/benchmarks/robotwin.yaml` to match. Use standard host Vulkan drivers, or configure `ROBOTWIN_VULKAN_DIR` only when you have the complete optional driver bundle.

## 3. Run Local Doctor (Zero LLM Calls)

Verify three native `320×240` RGB cameras, calibration matrices, stepping on `stack_blocks_two`, and clean port release:

```bash
mkdir -p work_dirs/robotwin-smoke
./exp env doctor robotwin --gpu 0 --report-path work_dirs/robotwin-smoke/doctor.json
```

Continue when doctor exits with status `0` and the report contains `"passed": true`. Pass `--keep-artifacts` if you need to inspect `service.log` on failure. A passing doctor confirms startup and basic simulator execution, not task completion.

---

## 4. Plan & Launch Evaluations

Configure model credentials (see [Model Providers](../models.md)), adjust `execution.gpus` to match your host, then plan and launch:

```bash
./exp plan configs/experiments/robotwin/deepseek_robotwin_smoke.yaml
./exp launch configs/experiments/robotwin/deepseek_robotwin_smoke.yaml --bg
```

The smoke recipe selects GPU `0`, one job, one concurrent worker, and no job retries. It uses a bounded protocol (16 turns, 240-second episode timeout) to check the model/runtime connection; it is not a full benchmark score. Model calls incur provider usage. Inspect the run and its trajectory with `./exp dashboard --port 8768`.

For the full 50-task evaluation protocol (`robotwin/clean_50`) and task catalog, see [Evaluation Setting](../evaluation-setting.md).

The full-evaluation recipe is `configs/experiments/robotwin/deepseek_robotwin_clean_50_identity.yaml`; inspect its GPU and concurrency settings before use. Use the curated official seeds for comparisons, and report initialization failures separately from task failures.

### Prompt Layering

RoboTwin evaluation recipes combine three prompt layers (see [Skills & Prompts](../skills-and-prompts.md) for assembly order and override rules):

- **Domain core (`prompts.core_file`)**: Inherited from the protocol (`context/prompts/domains/manipulation_common_core.md`).
- **General operational baseline (`prompts.system_files[0]`)**: `context/prompts/general/manipulation_v1.md` (or `manipulation_v2.md` for v4 protocols).
- **Aloha-AgileX robot invariants (`prompts.system_files[1]`)**: `context/prompts/robots/aloha_agilex_robotwin.md`, covering zero phantom TCP offset, in-place home reorientation, the `empty_floor` grasp trap, bimanual handover, and goal geometry.
