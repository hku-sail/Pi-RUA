# Build from the repository root, or use export.py for a standalone context.
# CUDA devel is retained for cuRobo/Warp runtime compilation. No driver is baked in.
FROM nvidia/cuda:12.6.3-devel-ubuntu22.04
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
ARG CUDA_ARCH_LIST="8.0;8.6;8.9;9.0+PTX"
ENV DEBIAN_FRONTEND=noninteractive UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/python PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    PXR_WORK_THREAD_LIMIT=2 ROBODOJO_CPU_THREADS=8 \
    TORCH_CUDA_ARCH_LIST=${CUDA_ARCH_LIST}
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates build-essential cmake ninja-build pkg-config \
    ffmpeg libegl1 libgl1 libglu1-mesa libopengl0 libvulkan1 vulkan-tools \
    libglib2.0-0 libsm6 libxext6 libxrender1 libxi6 libxrandr2 libxt6 \
    libxkbcommon0 libnss3 libasound2 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
RUN uv python install 3.11.14 && uv venv --python 3.11.14 /opt/env
# Freeze the runtime service code in the image; no external workspace is required.
COPY src/pi_rua/envs/adapters/robodojo/deployment.toml /tmp/recipe/deployment.toml
COPY src/pi_rua/envs/adapters/robodojo/build_compat.py /tmp/recipe/build_compat.py
COPY docker/robodojo/build.py /tmp/recipe/build.py
RUN /opt/env/bin/python /tmp/recipe/build.py && rm -rf /tmp/recipe
COPY src/pi_rua/ /opt/runtime/pi_rua/
# A .pth makes runtime imports work even in doctor subprocesses that clear PYTHONPATH.
RUN /opt/env/bin/python -c "import pathlib,sysconfig; pathlib.Path(sysconfig.get_path('purelib'), 'robodojo-runtime.pth').write_text('/opt/runtime\n')"
COPY docker/robodojo/entrypoint.py /usr/local/lib/robodojo-entrypoint.py
COPY docker/robodojo/assets.py /usr/local/lib/robodojo-assets.py
RUN cp /opt/runtime/pi_rua/envs/adapters/robodojo/deployment.toml /opt/robodojo-recipe.toml
ENV PATH=/opt/env/bin:$PATH PYTHONPATH=/opt/overlay \
    XDG_CACHE_HOME=/cache XDG_DATA_HOME=/tmp/robodojo-data \
    XDG_CONFIG_HOME=/tmp/robodojo-config XDG_RUNTIME_DIR=/tmp/robodojo-xdg
RUN mkdir -p /opt/overlay /opt/assets /outputs /cache
ENV TMPDIR=/outputs/tmp
RUN mkdir -p /outputs/tmp
WORKDIR /workspace
ENTRYPOINT ["/opt/env/bin/python", "/usr/local/lib/robodojo-entrypoint.py"]
CMD ["serve", "--task", "push_T", "--run-id", "docker-smoke", "--no-depth"]
