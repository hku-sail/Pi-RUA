# Thin Simulator Base Dockerfiles & Optional Harbor Bridge

## Design Principle: Zero Docker Rebuild on Workspace Code Changes

The RoboCasa and CALVIN Dockerfiles package **only** conflicting third-party simulator
dependencies (e.g. `robosuite 1.5.2 + robocasa` or `PyBullet + calvin_env`) and the
minimal `pi-rua-runtime` third-party HTTP/schema libraries into `/opt/env`.

Workspace code (`pi_rua`) is not baked into these RoboCasa/CALVIN images. At runtime,
`DockerContainerLauncher` mounts the immutable Thin Overlay read-only at
`/opt/overlay:ro` (`PYTHONPATH=/opt/overlay`) and large simulator assets read-only at
`/opt/assets:ro`.

## Build & Verify

```bash
# Build base simulator image (one-time per simulator version)
./exp env install robocasa --backend docker
./exp env install calvin --backend docker

# Or directly via Docker CLI:
docker build -f docker/robocasa.Dockerfile -t robot-gpt/robocasa:latest docker/
docker build -f docker/calvin.Dockerfile -t robot-gpt/calvin:latest docker/

# Run unified 6-step doctor through DockerContainerLauncher
./exp env doctor robocasa --backend docker --gpu 0 --image-size 320
./exp env doctor calvin --backend docker --gpu 0 --image-size 200
```

## Optional Harbor Bridge

`docker/harbor_bridge/adapter.py` provides a lightweight (~100 lines) HTTP wrapper
exposing any running `EnvironmentService` endpoint to Harbor-compatible runners, with
zero reverse dependencies in `src/pi_rua` or `tools/exp_runner`.

## RoboDojo / Isaac Sim

[RoboDojo](robodojo/README.md) additionally supports a standalone distribution:
`python docker/robodojo/export.py /tmp/robodojo-distribution` exports the Dockerfile,
frozen environment service, asset downloader/verifier, Compose startup and GPU
doctor. Recipients need no workspace source mount. Image build and GPU acceptance
remain required; the authoring host has no Docker engine.
