# projects/surrogate-model/Dockerfile

ARG BASE_TARGET=cpu

FROM python:3.14-slim-trixie AS runtime-cpu
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    procps \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

FROM runtime-cpu AS runtime-gpu
COPY --from=nvidia/cuda:13.2.0-cudnn-devel-ubuntu24.04 /usr/local/cuda-13.2 /usr/local/cuda-13.2
RUN ln -sfn /usr/local/cuda-13.2 /usr/local/cuda \
    && echo "/usr/local/cuda/lib64" > /etc/ld.so.conf.d/cuda.conf \
    && ldconfig
ENV CUDA_PATH=/usr/local/cuda \
    PATH="/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/wsl/lib"

FROM python:3.14-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.11.28-python3.14-trixie /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-workspace --package surrogate-model

COPY pyproject.toml uv.lock ./
COPY libs/lynceus-core ./libs/lynceus-core
COPY projects/surrogate-model ./projects/surrogate-model

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-editable --package surrogate-model

FROM runtime-${BASE_TARGET} AS app

COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

WORKDIR /app
ENTRYPOINT []
