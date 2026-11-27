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
ARG POETRY_VERSION=2.5.1
ARG POETRY_EXPORT_VERSION=1.10.1
ARG ENABLE_UI=false

FROM ${BASE_IMAGE} AS base
# Keep downloads on the HTTPS archive used to verify package hashes.
RUN if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i 's|http://deb.debian.org/|https://deb.debian.org/|g' \
            /etc/apt/sources.list.d/debian.sources; \
    fi

# Pin the selected wheels before allowing PyPI to fill in dependencies.
FROM base AS accelerator

ARG TORCH_INDEX_URL
ARG TORCH_VERSION
ARG TORCHVISION_VERSION

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=600 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m venv "${VIRTUAL_ENV}" \
    && pip install --no-deps --index-url "${TORCH_INDEX_URL}" \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    && python -c 'import importlib.metadata as m; print(*(n + "==" + m.version(n) for n in ("torch", "torchvision")), sep="\n")' > /tmp/accelerator.txt \
    && pip install --extra-index-url "${TORCH_INDEX_URL}" \
        --requirement /tmp/accelerator.txt \
    && rm /tmp/accelerator.txt \
    && rm -rf "${VIRTUAL_ENV}"/lib/python*/site-packages/torch/include \
    && find "${VIRTUAL_ENV}" -name "*.a" -delete

# Export the lock as constraints. Only non-accelerator roots are installed
# from it, so PyPI's torch dependencies cannot pull CUDA into a CPU image.
FROM ${BASE_IMAGE} AS locked-dependencies

ARG POETRY_VERSION
ARG POETRY_EXPORT_VERSION
ARG ENABLE_UI

ENV POETRY_NO_INTERACTION=1 POETRY_KEYRING_ENABLED=false
WORKDIR /build

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install "poetry==${POETRY_VERSION}" \
        "poetry-plugin-export==${POETRY_EXPORT_VERSION}"

COPY pyproject.toml poetry.lock ./

RUN <<'SH'
set -eu
set --
if [ "${ENABLE_UI}" = true ]; then
    set -- --extras ui
fi
poetry export --only main --format constraints.txt --without-hashes \
    "$@" --output constraints.txt
python - <<'PY' > requirements.txt
from os import environ

from poetry.factory import Factory

package = Factory().create_poetry().package
ui_enabled = environ["ENABLE_UI"] == "true"
ui = {dep.name for dep in package.extras["ui"]} if ui_enabled else set()
for dep in package.requires:
    if dep.name not in {"torch", "torchvision"} and (
        not dep.is_optional() or dep.name in ui
    ):
        print(dep.to_pep_508(with_extras=False))
PY
SH

FROM accelerator AS runtime-dependencies

COPY --from=locked-dependencies /build/constraints.txt /build/requirements.txt /tmp/dependencies/
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --constraint /tmp/dependencies/constraints.txt \
        --requirement /tmp/dependencies/requirements.txt \
    && pip check \
    && python -m compileall -q -j 0 "${VIRTUAL_ENV}"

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
    --mount=type=cache,target=/root/.cache/pip \
    pip install "nuitka==${NUITKA_VERSION}" \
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
    # Keeps the caching allocator from fragmenting, which is worth a few
    # hundred megabytes of headroom against the VRAM budget.
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# opencv-python-headless still links glib; curl backs the health probe.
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
        libglib2.0-0 curl ca-certificates \
    && groupadd --system --gid 1000 segmentation \
    && useradd --system --uid 1000 --gid segmentation --create-home \
        segmentation \
    && mkdir -p "${HF_HOME}" \
    && chown segmentation:segmentation "${HF_HOME}"

WORKDIR /app

# The compiled extension only. `find /app -name '*.py'` is empty here,
# which is the acceptance criterion for shipping no interpreted source.
COPY --from=build --chown=segmentation:segmentation \
    /build/compiled/ /app/

USER segmentation

# The image is published straight after this build, so the compiled
# extension gets exercised here rather than in a job that would have to
# pull several gigabytes back to do it. Building the transport touches
# every layer that matters - the venv, the .so, the settings - and loads
# no weights, so it costs a second.
RUN AUTH_MODE=none python -c \
        "import app;" \
        "assert app.__compiled__;" \
        "from app.interfaces.http import create_app;" \
        "assert create_app()" \
    && test -z "$(find /app -name '*.py')"

EXPOSE 7860

CMD ["uvicorn", "app.interfaces.http:create_app", "--factory", \
     "--host", "0.0.0.0", "--port", "7860"]
