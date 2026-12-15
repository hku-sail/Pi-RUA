# RoboDojo Setup, RoboLab & Real-Robot Roadmap

Beyond the primary `./exp` benchmark suites, the underlying `pi_rua` harness provides integrations for **RoboDojo** and **RoboLab (DROID)**, with public real-robot workflows on the roadmap.

---

## Setup Scope

RoboDojo has a repository-based Docker setup described below. RoboLab native runtime provisioning (RoboLab 0.3.1 / IsaacLab) remains external, and Pi-RUA supports both connecting to an externally hosted `EnvironmentService` via `env_url` and adopting an externally prepared interpreter through the packaged `robolab` deployment adapter. Start with [LIBERO](libero.md) for the shortest end-to-end evaluation workflow.

A prepared service must expose the typed `EnvironmentService` contract, the expected episode identity, observation metadata, and supported controls. Use the [Development Guide](../../concepts/development.md) when assembling an `EpisodeRunSpec`; do not substitute an arbitrary simulator HTTP endpoint.

## RoboDojo (`integration: robodojo`)

- Composes shared scene, gripper, skill, and episode tools over a prepared RoboDojo episode (`src/pi_rua/envs/adapters/robodojo/`).
- Supports coordinated dual-arm targets (`move`, `grasp`, `release` accept one or two distinct arm targets applied together per native control step).
- Supports optional task-requirement supplements (`resources/prompts/robodojo/instruction_supplements.json`) alongside immutable ARX X5 hardware facts (`resources/prompts/robodojo/system.md`) and externalized operational rules (`context/prompts/robots/arx_x5_robodojo.md` via `prompts.system_files`).
- **Realistic RGB-only setting**: RoboDojo captures simulator depth by default; configure depth disabled on the environment service for RGB-only realistic evaluation.

---

## Set Up RoboDojo from a Fresh Checkout

All commands below run from the **repository root** after cloning this repository.
You do not need a maintainer's filesystem, exported distribution archive, or model
API key. The image includes the environment service code; assets are downloaded
separately and reused across containers. Installing the planner is only needed
later when you configure a model evaluation.

**Validation status:** packaging and local checks pass, but this Docker recipe has
not yet been image-built or GPU-validated. Run both doctors below on your host
before treating the environment as ready. Existing native L20 validation does not
validate this new image.

### 1. Prepare the host and build

Use Linux x86_64, Docker Engine with the Compose plugin, NVIDIA Container Toolkit,
and an RTX-capable GPU/driver supported by Isaac Sim 5.1. The host must expose
compute and graphics capabilities to containers. GPU architecture flags alone do
not guarantee Isaac Sim rendering support. Allow substantial disk space and access
to GitHub, PyPI, PyTorch, NVIDIA package indexes and Hugging Face for the first build
and download.

```bash
# From the cloned repository root:
docker build -f docker/robodojo.Dockerfile -t robodojo:local .
```

The image includes Python 3.11, Torch 2.7.0+cu126, Isaac Sim 5.1.0, pinned RoboDojo
and its submodules, a private IsaacLab compatibility build, and this checkout's
service code. Rebuild after changing code you want bundled in the image. No
host-specific driver libraries or credentials are included.

### 2. Download and verify assets

```bash
mkdir -p work_dirs/robodojo-docker/data work_dirs/robodojo-docker/outputs
export ROBODOJO_DATA="$PWD/work_dirs/robodojo-docker/data"
export ROBODOJO_OUTPUTS="$PWD/work_dirs/robodojo-docker/outputs"

docker run --rm -v "$ROBODOJO_DATA:/data" robodojo:local assets download
docker run --rm -v "$ROBODOJO_DATA:/data:ro" robodojo:local assets verify
```

The downloader uses the pinned Hugging Face snapshot and verifies file sizes and
upstream LFS SHA256/Git-blob hashes before saving `asset-manifest.json`. Verification
then works offline. Keep that manifest alongside `Assets/`. Downloads resume;
no GPU is needed for these two commands. The full snapshot can be larger than the
approximately 41 GB subset used in earlier native runs.

### 3. Verify the GPU environment

Read and accept NVIDIA's Omniverse license before setting the EULA variable.
Continue in the same shell so the paths above remain set:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export ROBODOJO_ASSETS="$ROBODOJO_DATA/Assets"
export ROBODOJO_GPU=0

docker compose -f docker/robodojo/compose.yaml run --rm --no-deps simulator \
  doctor --task push_T --run-id push-t
docker compose -f docker/robodojo/compose.yaml run --rm --no-deps simulator \
  doctor --task stack_blocks --run-id blocks
```

Both commands must exit with status `0` and report `"passed": true`. The doctor
checks interpreter/imports, GPU, asset structure, service startup, camera images
and calibration, a control step, finish, and cleanup. Reports and diagnostic
artifacts persist in `work_dirs/robodojo-docker/outputs/`. Startup allows 600 seconds;
use `--startup-timeout 900` if the first shader warm-up needs longer. If either
check fails, inspect its report and logs before starting an evaluation.

### 4. Start or stop an environment service

```bash
export ROBODOJO_TASK=push_T
export ROBODOJO_RUN_ID=push-t-001
export ROBODOJO_PORT=18760
docker compose -f docker/robodojo/compose.yaml up simulator

# From another shell with the same exported variables:
docker compose -f docker/robodojo/compose.yaml down
```

The service is exposed at `http://127.0.0.1:18760`; outputs are saved under the
selected run ID. Use a fresh run ID for another episode. The supplied configuration
uses seed 0 and RGB-only observations. This starts an environment service, **not**
a model evaluation or the all42 batch. Doctor success establishes infrastructure
readiness, not success on every benchmark task.

This direct Compose workflow is not wired into
`./exp env install robodojo --backend docker`; existing local-venv experiment
configs do not automatically use this service. Follow the
[Development Guide](../../concepts/development.md) when connecting a
prepared service to an evaluation. For image customization, standalone export,
managed GPU platforms and concurrent containers, see the repository's
`docker/robodojo/README.md`.

---

## RoboLab DROID (`integration: robolab`)

- Composes shared scene, gripper, skill, and `finish` providers for a single-DROID episode (`src/pi_rua/envs/adapters/robolab/`).
- Uses calibrated multi-view RGB triangulation with the optional `robolab_droid_joint` actor binding and sets `allow_automatic_retry=False` so native episode recordings are never automatically replayed.

### Supported RoboLab Integration Paths

Native RoboLab 0.3.1 / IsaacLab installation remains **external**; Pi-RUA does not auto-provision the simulator or IsaacLab dependencies, and there is no checked-in `configs/benchmarks/robolab.yaml` batch recipe. Once you have prepared RoboLab 0.3.1 (pinned native revision `ad45d4f974725d020f82c2b0d77d78533aeba2b3`) and IsaacLab externally on your GPU host, Pi-RUA supports two integration paths:

1. **Connect to an externally hosted `EnvironmentService` (`env_url`)**: Start a RoboLab `EnvironmentService` yourself with your RoboLab Python interpreter—where native server CLI flags such as `--gripper-torque-limit-nm`, `--compact-gpu-buffers`, and `--record-video` are supported directly:

    ```bash
    <path/to/robolab/python> -m pi_rua.envs.adapters.robolab.environment.server \
      --task <NativeTaskClass> --seed 0 --instruction-type default \
      --output-dir <output_dir> --port 18770 \
      --gripper-torque-limit-nm 16.5 --compact-gpu-buffers --record-video
    ```

    Then connect to that URL via either:
    - Python SDK `SessionConfig(integration="robolab", harness_spec=..., env_url="http://127.0.0.1:18770", integration_options={"task": "<NativeTaskClass>", "seed": 0, "instruction_type": "default"})` (`SessionConfig` rejects top-level `task`/`seed`; pass them in `integration_options`), or
    - Typed `EpisodeRunSpec(integration="robolab", harness_bundle_path=..., task="<NativeTaskClass>", seed=0, env_url="http://127.0.0.1:18770", integration_options={"instruction_type": "default"}, ...)` (`EpisodeRunSpec` accepts `task` and `seed` as top-level fields).
2. **Adopt an externally prepared RoboLab/IsaacLab Python interpreter via the packaged `robolab` deployment adapter**: `src/pi_rua/envs/adapters/robolab/deployment.py` and `src/pi_rua/envs/adapters/robolab/deployment.toml` (Python 3.11; verifies imports `robolab`, `isaaclab`, `torch`, `scipy`, `trimesh`, `fcl`, `pxr`) are auto-discovered by the deployment registry (`./exp env list`). Because native runtime provisioning is external, `./exp env install robolab` is intentionally unsupported. Instead:
   - **Adopt the external interpreter read-only** via the Python SDK: call `pi_rua.setup(SetupConfig(integration="robolab", runtime_python=Path("<path/to/robolab/python>")))` (optionally setting `native_root` or `cache_dir`; RoboLab does not use `runtime_profile`). Adoption checks the required imports without modifying the external environment and records `runtime.json` in the cache.
   - **Launch an owned single-DROID episode** (`pi_rua.envs.adapters.robolab.environment.server`, default port `18770`) with a required native task class name via either:
     - Python SDK `pi_rua.deploy(DeploymentConfig(integration="robolab", task="<NativeTaskClass>", seed=0, runtime_python=Path("<path/to/robolab/python>")))` (or reusing the adopted runtime cached by `setup`), or
     - A typed `EpisodeRunSpec` setting `integration="robolab"`, `task="<NativeTaskClass>"`, `seed=0`, `integration_options={"instruction_type": "default"}`, and `deploy=LocalDeploySpec(runtime_python="<path/to/robolab/python>")` (do not set both `env_url` and `deploy`).
   - Launching the owned server requires `pi_rua` to be importable from that interpreter (installed or bound via Thin Overlay). `DeploymentConfig` and `LocalDeploySpec` are strict schemas and accept standard deployment fields (`runtime_python`, `native_root`, `cache_dir`, `deploy_gpu`/`env_gpu`, `port`/`env_port`, `host`, `seed` on `DeploymentConfig` or `EpisodeRunSpec`); adapter-specific server flags (`--gripper-torque-limit-nm`, `--compact-gpu-buffers`, `--record-video`) are CLI flags for the external server command above rather than fields on `DeploymentConfig` or `LocalDeploySpec`.

**Recipe availability vs. hardware validation status:** The packaged `robolab` deployment adapter, registry discovery, and CPU adapter conformance tests are present in the repository, but that does **not** establish host GPU/IsaacLab readiness. Native RoboLab/IsaacLab runtime provisioning remains external, and target-GPU validation must be run on your prepared host (for example, `./exp env doctor robolab --runtime-python <path/to/robolab/python> --task <NativeTaskClass> --gpu 0`) before running model evaluations.

---

## Verification and Reporting

Validate service identity, camera names, image delivery, calibration, and applicable control commands before attaching a model. A successful connection is an infrastructure result; record task success through the environment's evaluation outcome. Keep the simulator/source version, asset identifiers, episode selection, and observation policy with any shared result.

The RoboDojo steps above prepare and verify an environment service; a model evaluation requires separate configuration. RoboLab native runtime provisioning remains external whether you host `env_url` independently or adopt your prepared interpreter via the packaged `robolab` deployment adapter; follow RoboLab/IsaacLab's own installation process before verifying and running with Pi-RUA. For new adapters, preserve the ownership and cleanup contracts in the Development Guide rather than copying a manipulation benchmark's launch settings.

## Real-Robot Release Status

**ARX One** and **Franka** are roadmap items. This guide does not provide a released real-robot setup or hardware deployment procedure; no release date is specified. Simulator support should not be interpreted as readiness to control physical hardware.
