# Thin base image for CALVIN LH-MTLC (PyBullet + calvin_env + EGL).
# Workspace code is mounted read-only at /opt/overlay and CALVIN assets at /opt/assets:ro.
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    UV_LINK_MODE=copy \
    PYOPENGL_PLATFORM=egl \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/overlay

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates build-essential ffmpeg \
    libegl1 libegl-mesa0 libgl1 libgl1-mesa-glx libosmesa6 libx11-6 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv && uv venv /opt/env

# Install pinned third-party simulator + runtime HTTP/schema deps (never workspace packages).
RUN uv pip install --python /opt/env/bin/python \
    "pybullet>=3.2.5" "numpy>=1.24,<2" "scipy>=1.10,<2" "pillow>=10" \
    "pyyaml>=6" "hydra-core>=1.3,<1.4" "omegaconf>=2.3" \
    "imageio>=2.34" "imageio-ffmpeg>=0.5" "PyOpenGL>=3.1" \
    "fastapi>=0.115,<1" "uvicorn>=0.29,<1" "pydantic>=2,<3" "httpx>=0.28,<1" \
    "jsonschema>=4.18" "rich>=13.0.0" "huggingface-hub>=0.28,<2"

ARG CALVIN_REPO=https://github.com/mees/calvin_env.git
ARG CALVIN_REV=25551a08362a64857331a66270e98051a888055e

RUN git clone --no-checkout "${CALVIN_REPO}" /opt/native \
    && git -C /opt/native fetch origin "${CALVIN_REV}" \
    && git -C /opt/native checkout --detach "${CALVIN_REV}" \
    && uv pip install --python /opt/env/bin/python --no-deps -e /opt/native

RUN mkdir -p /opt/overlay /opt/assets /opt/chains
WORKDIR /workspace
CMD ["/opt/env/bin/python"]
