# syntax=docker/dockerfile:1.7

# `python:*-slim` is a glibc image on purpose. PyTorch publishes no
# musllinux wheels on PyPI or on any of its CUDA/ROCm indexes, so an
# Alpine base would mean building torch from source - hours of build
# time and a toolchain layer that undoes the size saving it was chosen
# for. The savings come from the multi-stage split below instead.
#
# The torch CUDA/ROCm wheels vendor their own accelerator libraries as
# pip dependencies, so this stays valid for every profile. Swap in
# `nvidia/cuda:13.3.0-runtime-ubuntu24.04` if a host ever needs the
# distribution copies as well.
ARG BASE_IMAGE=python:3.15.2-slim@sha256:63bb298d2b7b88f176f51b5189f54ce6535c997682ea70885d2132f5d473a8a5
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132
ARG TORCH_VERSION=2.15.0
ARG TORCHVISION_VERSION=0.29.1
ARG NUITKA_VERSION=4.4
ARG ENABLE_UI=false

FROM ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d AS uv

FROM ${BASE_IMAGE} AS base
# Keep downloads on the HTTPS archive used to verify package hashes.
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i 's|http://deb.debian.org/|https://deb.debian.org/|g' \
            /etc/apt/sources.list.d/debian.sources; \
    fi

# Pin the selected wheels before resolving their dependencies.
FROM base AS accelerator

ARG TORCH_INDEX_URL
ARG TORCH_VERSION
ARG TORCHVISION_VERSION

ENV UV_HTTP_TIMEOUT=600 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv venv --python /usr/local/bin/python "${VIRTUAL_ENV}" \
    && uv pip install --no-deps --default-index "${TORCH_INDEX_URL}" \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    && python -c 'import importlib.metadata as m; print(*(n + "==" + m.version(n) for n in ("torch", "torchvision")), sep="\n")' > /tmp/accelerator.txt \
    && uv pip install --index "${TORCH_INDEX_URL}" \
        --index-strategy unsafe-best-match --requirement /tmp/accelerator.txt \
    && rm /tmp/accelerator.txt \
    && find "${VIRTUAL_ENV}" -name "*.a" -delete

# The accelerator layer supplies torch, torchvision, and their dependencies.
# Prune both branches to keep PyPI's CUDA wheels out of the CPU and ROCm images.
FROM base AS locked-dependencies
ARG ENABLE_UI

WORKDIR /build
COPY pyproject.toml uv.lock ./

RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv <<'SH'
set -eu
set --
if [ "${ENABLE_UI}" = true ]; then
    set -- --extra ui
fi
uv export --locked --no-dev --no-emit-project --prune torch --prune torchvision \
    --no-header --format requirements-txt "$@" --output-file requirements.txt --quiet
SH

FROM accelerator AS runtime-dependencies

COPY --from=locked-dependencies /build/requirements.txt /tmp/requirements.txt
RUN --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv pip install --no-deps --require-hashes --requirement /tmp/requirements.txt \
    && uv pip check \
    && python -m compileall -q -j 0 -x '/aenum/_py2[.]py$' "${VIRTUAL_ENV}"

FROM runtime-dependencies AS build

ARG NUITKA_VERSION
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /build

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends build-essential

# Compile the application package to a native extension module. Only the
# resulting .so reaches the runtime stage, so no source of ours is
# interpreted - or shipped - in production.
#
# `stateless` is compiled with it, and has to be: Nuitka 4.1.3 discards
# the return value of a `yield from` when the delegated generator is
# interpreted, so every `yield from need(...)` in a compiled use case
# came back as None. Compiling both sides of the delegation restores it.
#
# Everything else stays a wheel: Nuitka's standalone mode has a long
# history of breaking on torch + transformers, whose PyTorch detection
# is metadata-based, and bundling them would not shrink the image.
RUN --mount=type=bind,source=src,target=/build/src \
    --mount=type=bind,from=uv,source=/uv,target=/usr/local/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    uv pip install "nuitka==${NUITKA_VERSION}" \
    && cd /build/src \
    && python -m nuitka \
        --module app \
        --include-package=app \
        --include-package=stateless \
        --output-dir=/build/compiled \
        --no-progressbar \
        --assume-yes-for-downloads \
    && rm -rf /build/compiled/app.build


FROM runtime-dependencies AS runtime

ARG ENABLE_UI

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    ENABLE_UI=${ENABLE_UI} \
    PYTHONPATH=/app \
    HF_HOME=/var/cache/huggingface \
    TORCHINDUCTOR_CACHE_DIR=/var/cache/torch/inductor \
    TRITON_CACHE_DIR=/var/cache/torch/triton \
    CUDA_CACHE_PATH=/var/cache/torch/cuda \
    # Keeps the caching allocator from fragmenting, which is worth a few
    # hundred megabytes of headroom against the VRAM budget.
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# OpenCV links glib, curl backs the health probe, and the optional model
# compiler needs a host C/C++ toolchain when it generates a new kernel.
# The cache directory is created and owned here because Docker seeds a
# fresh named volume from the image, and a missing directory yields a
# root-owned volume the unprivileged user cannot write to.
#
# UID 1000 is not arbitrary: Hugging Face runs Space containers as that
# user, and anything the process writes - the weight cache above all -
# has to be owned by it.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 curl ca-certificates gcc g++ libc6-dev \
    && groupadd --system --gid 1000 segmentation \
    && useradd --system --uid 1000 --gid segmentation --create-home \
        segmentation \
    && mkdir -p "${HF_HOME}" "${TORCHINDUCTOR_CACHE_DIR}" \
        "${TRITON_CACHE_DIR}" "${CUDA_CACHE_PATH}" \
    && chown -R segmentation:segmentation "${HF_HOME}" /var/cache/torch

WORKDIR /app

# The compiled extension only. `find /app -name '*.py'` is empty here,
# which is the acceptance criterion for shipping no interpreted source.
COPY --from=build --chown=segmentation:segmentation \
    /build/compiled/ /app/
COPY --chown=segmentation:segmentation \
    config/config.huggingface.yaml /app/config/config.huggingface.yaml

USER segmentation

# The image is published straight after this build, so the compiled
# extension gets exercised here rather than in a job that would have to
# pull several gigabytes back to do it. Building the transport touches
# every layer that matters - the venv, the .so, the settings - and loads
# no weights, so it costs a second.
RUN --mount=type=bind,source=config/config.example.yaml,target=/tmp/config.yaml \
    SEGMENTATION_CONFIG=/tmp/config.yaml \
    SEGMENTATION_USERNAME=build-check SEGMENTATION_PASSWORD=build-check-only python -c \
        "import app;" \
        "assert app.__compiled__;" \
        "from app.interfaces.http import create_app;" \
        "assert create_app()" \
    && test -z "$(find /app -name '*.py')"

EXPOSE 7860

CMD ["uvicorn", "app.interfaces.http:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "7860"]
