# Standalone RoboDojo simulator

The image contains the environment service, Python 3.11.14, Torch 2.7.0+cu126,
Isaac Sim 5.1.0 and the pinned RoboDojo/IsaacLab/cuRobo sources. Recipients need
no robot_gpt checkout, private paths, model credentials or runtime code mount.
Assets remain a separate reusable volume. This is an environment service, not a
model evaluator: it does not start paid model calls or a 42-task evaluation batch.

**Validation status:** local packaging/entrypoint/asset-verifier tests only.
No Docker engine is available on the authoring machine; image build and GPU
acceptance have not yet been performed. Do not advertise this as a tested release.

## Maintainer: export the distributable directory

From the robot_gpt repository (Python 3.11+, no third-party packages needed):

```bash
python docker/robodojo/export.py /tmp/robodojo-distribution
```

Send that complete directory or a tarball of it. It contains `Dockerfile`, scripts,
`compose.yaml`, license, a frozen runtime source tree, and `bundle.json` SHA256s.
The export refuses an existing destination and excludes Git, credentials, runtime
archives, results and caches. Re-export when runtime code changes. The exported
README is this document; recipients start at the next section.

## Recipient: build once

Use Linux x86_64 with Docker Engine and NVIDIA Container Toolkit. A GPU is not
required for the build. The build downloads pinned Git submodules and packages
from GitHub, PyPI, PyTorch and NVIDIA; reserve substantial disk space for Isaac Sim
and its extension caches. Python/GLIBC requirements follow the
[NVIDIA Isaac Sim 5.1 documentation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html).

In the received directory, optionally verify its contents, then build:

```bash
python3 - <<'PY'
import hashlib, json, pathlib
for name, expected in json.loads(pathlib.Path('bundle.json').read_text())['sha256'].items():
    assert hashlib.sha256(pathlib.Path(name).read_bytes()).hexdigest() == expected, name
print('Bundle verified')
PY
docker build -t robodojo:local .
```

Maintainers may alternatively build from the original repository with
`docker build -f docker/robodojo.Dockerfile -t robodojo:local .`.
The CUDA architecture build argument defaults to `8.0;8.6;8.9;9.0+PTX`, not only
L20. Override with `--build-arg CUDA_ARCH_LIST=8.9` if desired. Compiled architecture
coverage does **not** establish Isaac Sim rendering support: use an NVIDIA RTX-capable
GPU and a driver supported by Isaac Sim 5.1, and run the doctor below. Other GPU
families, ARM and multi-GPU execution inside one service are not validated.
Host drivers are injected by NVIDIA Container Toolkit; never copy an old host's
driver libraries into the image. Driver validation remains enabled.

The original source is fixed at `ee67a1468510da7624a089164402359f2afc72c8`.
The private IsaacLab build preserves layout and applies the existing Starlette
compatibility patch plus bundled URDF importer 2.4.30. Top-level simulator versions
are pinned; transitive packages and base images are not a complete reproducible
lock. `/opt/robodojo-packages.txt` and `/opt/robodojo-build.json` record the build.
After validation, distribute a registry **image digest** for repeatable launches.

## Download and verify assets once

No GPU or model API key is needed. The full pinned `Assets/**` snapshot is fetched;
its size may exceed the approximately 41 GB subset used in previous local runs.

```bash
mkdir -p data outputs
docker run --rm -v "$PWD/data:/data" robodojo:local assets download
docker run --rm -v "$PWD/data:/data:ro" robodojo:local assets verify
```

The downloader resumes Hugging Face downloads and checks **every downloaded asset**
against upstream LFS SHA256 or Git-blob SHA1 and size. A manifest is written only
on success; `assets verify` then works offline. It pins HF dataset
`RoboDojo-Benchmark/RoboDojo@269457a3b42d8d0ae69898a601f2c1487c2f826e`.
Keep `asset-manifest.json` alongside `Assets/`. You may reuse an existing snapshot
by placing its Assets directory under `data/`, then running `assets download` to
fill gaps and generate a verified manifest. Do not run concurrent downloads to
the same directory. Corrupt existing downloads fail verification; remove the
identified corrupt file and retry download.

## GPU acceptance test, then launch

Read and accept NVIDIA's Omniverse license before setting this variable:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
export ROBODOJO_ASSETS="$PWD/data/Assets"
export ROBODOJO_OUTPUTS="$PWD/outputs"
export ROBODOJO_GPU=0

docker compose run --rm --no-deps simulator doctor --task push_T --run-id push-t
docker compose run --rm --no-deps simulator doctor --task stack_blocks --run-id blocks
docker compose up simulator
```

The doctor uses the same six-step implementation as the project: interpreter,
GPU, asset integrity, service launch, RGB/calibration/control/finish, and cleanup.
Exit status is nonzero on failure; JSON reports and diagnostic artifacts persist
under `outputs/`. Its default startup timeout is 600 seconds; override with
`--startup-timeout 900`. Asset byte verification is the separate `assets verify`
step above, not repeated on every launch. Smoke success is infrastructure
acceptance, not task success across all 42 tasks.

The service binds container port 18760, published on host **localhost only**.
Use `ROBODOJO_TASK`, `ROBODOJO_RUN_ID`, `ROBODOJO_PORT` to choose task, output name,
and host port. Choose a fresh run-id for each run. Stop with `docker compose down`.
No model calls or scheduled monitoring are started. For concurrency, use separate
Compose project names (`-p`), host ports and output directories; one service per
container. The first shader warm-up takes time. `kit-cache` persists across launches.
The root-owned container may create root-owned outputs; adapt ownership on your host.

For Merlin or another managed GPU platform, publish the tested image to an
accessible registry and select it as the instance image. Mount Assets at
`/opt/assets` and persistent results at `/outputs`, pass the same EULA and graphics
settings, then use the image's default command or
`python /usr/local/lib/robodojo-entrypoint.py serve --task push_T --run-id smoke --no-depth`.
No Docker daemon is needed inside that instance. Validate platform GPU/graphics
injection with the doctor before evaluating. No image is automatically pushed.

Advanced development: mount `src` at `/opt/overlay:ro` to override bundled code.
Production runs should use the frozen runtime. The standalone workflow does not
require, or change, the project's `./exp --backend docker` integration.
