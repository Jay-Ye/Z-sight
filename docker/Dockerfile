# Z-sight images. One file, one build target per use case; build only what you need:
#
#   docker build -f docker/Dockerfile --target model    -t z-sight:model    .   # training + policy server, no simulator
#   docker build -f docker/Dockerfile --target libero   -t z-sight:libero   .   # model + LIBERO simulator
#   docker build -f docker/Dockerfile --target robotwin -t z-sight:robotwin .   # model + RoboTwin 2.0 simulator
#
# SIMPLE and the real Unitree G1 only need the `model` target: the policy is served over HTTP / websocket and the
# simulator (or robot) runs in its own environment.
#
# The repository is mounted at /workspace at run time (docker run -v $PWD:/workspace ...), so code edits need no rebuild.
# Simulators live in separate virtualenvs because they need NumPy 1.x; the model environment uses NumPy 2.x.

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS model
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs curl wget ca-certificates ffmpeg unzip build-essential ninja-build \
        libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/opt/venv/bin:/root/.local/bin:${PATH}"
COPY docker/requirements.txt /opt/build/requirements.txt
# torch 2.7.1+cu128 and torchcodec 0.5+cu128 are a matched pair (the dataloader decodes video with torchcodec).
# causal-conv1d is compiled against that torch: --no-deps so it cannot move torch, and an explicit arch list
# because `docker build` has no GPU to detect (8.0 A100, 8.6 A6000/3090, 8.9 4090/L40S, 9.0 H100/H200).
RUN uv venv /opt/venv --python 3.11 --seed \
    && pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir --no-deps torchcodec==0.5 --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir -r /opt/build/requirements.txt \
    && TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0" MAX_JOBS=8 \
       pip install --no-cache-dir --no-deps --no-build-isolation causal-conv1d==1.6.2.post1
# flash-linear-attention is Triton code that needs a GPU to import, so only its presence is checked here.
RUN python -c "import importlib.util, torch, transformers, torchcodec.decoders, causal_conv1d; \
from transformers.models.qwen3_5 import Qwen3_5Config; \
assert importlib.util.find_spec('fla') is not None; \
print('torch', torch.__version__, '| transformers', transformers.__version__)"
ENV PYTHONPATH=/workspace:/workspace/src \
    TOKENIZERS_PARALLELISM=false
WORKDIR /workspace
CMD ["/bin/bash"]

# ---------------------------------------------------------------------------------------------------------------------
FROM model AS libero
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgles2 libglfw3 libosmesa6 cmake \
    && rm -rf /var/lib/apt/lists/*
COPY docker/requirements-libero.txt /opt/build/requirements-libero.txt
RUN uv venv /opt/venv-libero --python 3.11 --seed \
    && /opt/venv-libero/bin/pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128 \
    && /opt/venv-libero/bin/pip install --no-cache-dir -r /opt/build/requirements-libero.txt
ARG LIBERO_COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01
RUN git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /opt/LIBERO \
    && git -C /opt/LIBERO checkout ${LIBERO_COMMIT} \
    && /opt/venv-libero/bin/pip install --no-cache-dir --no-deps -e /opt/LIBERO \
    && echo /opt/LIBERO > "$(/opt/venv-libero/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/libero_repo.pth"
# LIBERO asks for its paths interactively on first import unless this file exists.
RUN mkdir -p /root/.libero && printf '%s\n' \
        'benchmark_root: /opt/LIBERO/libero/libero' \
        'bddl_files: /opt/LIBERO/libero/libero/bddl_files' \
        'init_states: /opt/LIBERO/libero/libero/init_files' \
        'datasets: /opt/LIBERO/libero/datasets' \
        'assets: /opt/LIBERO/libero/libero/assets' > /root/.libero/config.yaml \
    && cd /tmp && LIBERO_CONFIG_PATH=/root/.libero /opt/venv-libero/bin/python -c \
        "from libero.libero import benchmark, get_libero_path; print(get_libero_path('bddl_files'))"
# Headless GPU rendering: the NVIDIA runtime mounts libEGL_nvidia only with the graphics capability, and GLVND needs
# this vendor file to find it.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && printf '%s\n' \
        '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}' \
        > /usr/share/glvnd/egl_vendor.d/10_nvidia.json
ENV MUJOCO_GL=egl \
    NVIDIA_DRIVER_CAPABILITIES=all \
    LIBERO_CONFIG_PATH=/root/.libero

# ---------------------------------------------------------------------------------------------------------------------
FROM model AS robotwin
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libgles2 libvulkan1 libx11-6 libxi6 libglfw3 \
    && rm -rf /var/lib/apt/lists/*
COPY docker/requirements-robotwin.txt /opt/build/requirements-robotwin.txt
COPY scripts/robotwin/patch_runtime.py /opt/build/patch_runtime.py
# The simulator venv reuses the model venv's torch through a .pth file instead of installing a second copy.
RUN python -m venv /opt/venv-robotwin \
    && /opt/venv-robotwin/bin/pip install --no-cache-dir -r /opt/build/requirements-robotwin.txt \
    && printf '%s\n' /opt/venv/lib/python3.11/site-packages > /opt/venv-robotwin/lib/python3.11/site-packages/model_torch.pth
RUN git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git /opt/curobo \
    && cd /opt/curobo && TORCH_CUDA_ARCH_LIST='8.6;8.9;9.0+PTX' MAX_JOBS=4 \
       /opt/venv-robotwin/bin/pip install --no-build-isolation --no-deps -e .
# Sapien's bundled OIDN 2.0.1 cannot denoise on RTX 50-series GPUs; replace it with 2.3.3 and apply the upstream
# RoboTwin MPLib / URDF patches.
RUN curl -L --fail --retry 3 -o /opt/build/oidn.tar.gz \
        https://github.com/RenderKit/oidn/releases/download/v2.3.3/oidn-2.3.3.x86_64.linux.tar.gz \
    && echo '3c385230d9e6f63527ba72f2229594dbac5051674219d72e0044b5d0b841796f  /opt/build/oidn.tar.gz' | sha256sum -c - \
    && tar -xzf /opt/build/oidn.tar.gz -C /opt/build \
    && /opt/venv-robotwin/bin/python /opt/build/patch_runtime.py \
        --oidn-lib-dir /opt/build/oidn-2.3.3.x86_64.linux/lib --receipt-dir /opt/build/receipts \
    && rm /opt/build/oidn.tar.gz
ENV NVIDIA_DRIVER_CAPABILITIES=all \
    XDG_RUNTIME_DIR=/tmp \
    LD_LIBRARY_PATH=/opt/venv-robotwin/lib/python3.11/site-packages/sapien/oidn_library:/usr/local/cuda/lib64
