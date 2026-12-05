# Thin base image for RoboCasa (robosuite 1.5.2 + MuJoCo 3.3.1 + EGL/OSMesa).
# Workspace code is mounted read-only at /opt/overlay at runtime (zero rebuild on code edits).
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/overlay

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential ffmpeg \
    libegl1 libegl-mesa0 libgl1 libgl1-mesa-glx libosmesa6 libglfw3 libglew2.2 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv && uv venv /opt/env

# Install pinned third-party simulator + runtime HTTP/schema deps (never workspace packages).
RUN uv pip install --python /opt/env/bin/python \
    "numpy==2.2.5" "mujoco==3.3.1" "scipy==1.15.3" "numba==0.61.2" "llvmlite==0.44.0" \
    "pillow>=10" "imageio>=2.34" "imageio-ffmpeg>=0.5" "pyyaml>=6" \
    "fastapi>=0.115,<1" "uvicorn>=0.29,<1" "pydantic>=2,<3" "httpx>=0.28,<1" \
    "jsonschema>=4.18" "rich>=13.0.0" "huggingface-hub>=0.28,<2"

ARG ROBOSUITE_REPO=https://github.com/ARISE-Initiative/robosuite.git
ARG ROBOSUITE_REV=5ce6643f3092639d08f7b0f90ed1c6a84f50552c
ARG ROBOCASA_REPO=https://github.com/robocasa/robocasa.git
ARG ROBOCASA_REV=2ce1aecdd76e29b52d32fdb160436c5a3e230b07

RUN git clone --no-checkout "${ROBOSUITE_REPO}" /opt/native/robosuite \
    && git -C /opt/native/robosuite fetch origin "${ROBOSUITE_REV}" \
    && git -C /opt/native/robosuite checkout --detach "${ROBOSUITE_REV}" \
    && git clone --no-checkout "${ROBOCASA_REPO}" /opt/native/robocasa \
    && git -C /opt/native/robocasa fetch origin "${ROBOCASA_REV}" \
    && git -C /opt/native/robocasa checkout --detach "${ROBOCASA_REV}" \
    && uv pip install --python /opt/env/bin/python -e /opt/native/robosuite -e /opt/native/robocasa

RUN mkdir -p /opt/overlay /opt/assets \
    && ln -sfn /opt/assets /opt/native/robocasa/robocasa/models/assets_external
# Mount downloaded textures/fixtures/objects read-only at /opt/assets (or directly over /opt/native/robocasa/robocasa/models/assets)
WORKDIR /workspace
CMD ["/opt/env/bin/python"]
