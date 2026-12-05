# Docker & Harbor Bridge

Pi-RUA uses **thin simulator base Dockerfiles** (`docker/`) so conflicting third-party simulator runtimes stay isolated without ever requiring a Docker rebuild when you edit workspace code.

RoboDojo additionally provides a self-contained service image with bundled runtime code. See [RoboDojo setup](benchmarks/robodojo-robolab.md#set-up-robodojo-from-a-fresh-checkout) for repository-based build, assets, doctor and Compose instructions.

---

## 1. Zero-Rebuild Thin Container Design

The RoboCasa and CALVIN Dockerfiles package **only**:

1. Conflicting third-party simulator libraries (e.g., `robosuite 1.5.2 + robocasa` or `PyBullet + calvin_env`) into `/opt/env`;
2. Minimal `pi-rua-runtime` HTTP and schema dependencies.

Workspace code (`src/pi_rua/`) is not baked into these RoboCasa/CALVIN images. At runtime, `DockerContainerLauncher` mounts:

- Your immutable Thin Overlay read-only at `/opt/overlay:ro` (`PYTHONPATH=/opt/overlay`);
- Large simulator assets read-only at `/opt/assets:ro`.

---

## 2. Building & Verifying Images

Build each simulator base image once per upstream simulator version:

=== "Via `./exp env` (Recommended)"

    ```bash
    ./exp env install robocasa --backend docker
    ./exp env install calvin --backend docker
    ```

=== "Via Docker CLI"

    ```bash
    docker build -f docker/robocasa.Dockerfile -t robot-gpt/robocasa:latest docker/
    docker build -f docker/calvin.Dockerfile -t robot-gpt/calvin:latest docker/
    ```

Run the unified zero-API local doctor through `DockerContainerLauncher`:

```bash
./exp env doctor robocasa --backend docker --gpu 0 --image-size 320
./exp env doctor calvin --backend docker --gpu 0 --image-size 200
```

---

## 3. Optional Harbor Bridge

`docker/harbor_bridge/adapter.py` provides a lightweight (~100-line) HTTP bridge exposing any running `EnvironmentService` endpoint to Harbor-compatible evaluation runners, with zero reverse dependencies in `src/pi_rua/` or `tools/exp_runner/`.
