# projects/candidates/Dockerfile

ARG BASE_TARGET=cpu

FROM python:3.14-slim-trixie AS cpu
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    procps \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.28-python3.14-trixie /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/

FROM cpu AS gpu

COPY --from=nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04 /usr/local/cuda-12.6 /usr/local/cuda-12.6
RUN ln -s /usr/local/cuda-12.6 /usr/local/cuda

ENV CUDA_PATH=/usr/local/cuda
ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/lib/wsl/lib"
ENV GPU_INCLUDE_PATH=/usr/local/cuda/include
ENV GPU_LIBRARY_PATH=/usr/local/cuda/lib64

FROM ${BASE_TARGET} AS app

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY libs/lynceus-core ./libs/lynceus-core

COPY projects/candidates ./projects/candidates
WORKDIR /app/projects/candidates

RUN uv pip install --system .

ENV CONFORMER_3D_ARTIFACT_PATH=/app/projects/candidates/checkpoints/conformer_3d_encoder_proto.pt

ENTRYPOINT []
