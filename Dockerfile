ARG DEV_BASE=base

FROM ubuntu:24.04 AS base
ENV DEBIAN_FRONTEND=noninteractive

# Install software-properties-common first to enable PPA additions,
# then add the deadsnakes PPA for Python 3.14, and install the rest.
RUN apt-get update && apt-get install -y software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa -y \
    && apt-get update && apt-get install -y \
    aria2 \
    git \
    curl \
    ca-certificates \
    build-essential \
    cmake \
    wget \
    sudo \
    unzip \
    zip \
    python3.14 \
    python3.14-dev \
    python3.14-venv \
    && rm -rf /var/lib/apt/lists/*

FROM base AS base-gpu
ARG CUDA_SERIES=13-2

RUN apt-get update && apt-get install -y gnupg wget \
    && wget -qO /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && apt-get update \
    && apt-get install -y \
    cuda-compiler-${CUDA_SERIES} \
    cuda-libraries-dev-${CUDA_SERIES} \
    cuda-runtime-${CUDA_SERIES} \
    cuda-cudart-dev-${CUDA_SERIES} \
    cudnn9-cuda-13 \
    cuda-nvtx-${CUDA_SERIES} \
    && rm -rf /var/lib/apt/lists/* /tmp/cuda-keyring.deb

ENV CUDA_PATH=/usr/local/cuda
ENV PATH="/usr/local/cuda/bin:${PATH}"
ENV GPU_INCLUDE_PATH=/usr/local/cuda/include
ENV GPU_LIBRARY_PATH=/usr/local/cuda/lib64

FROM ${DEV_BASE} AS dev

ARG USERNAME=appuser
ARG USER_UID=1000
ARG USER_GID=1000

RUN groupadd --gid ${USER_GID} ${USERNAME} || groupmod -n ${USERNAME} $(getent group ${USER_GID} | cut -d: -f1) \
    && useradd --uid ${USER_UID} --gid ${USER_GID} -m ${USERNAME} || usermod -l ${USERNAME} -m -d /home/${USERNAME} $(getent passwd ${USER_UID} | cut -d: -f1) \
    && echo "${USERNAME} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME}

RUN apt-get update \
    && apt-get install -y tree graphviz zsh \
    && rm -rf /var/lib/apt/lists/*

ARG ARGO_VERSION="v4.1.4"
RUN TARGETARCH=$(dpkg --print-architecture) \
    && curl -sSfLO "https://github.com/argoproj/argo-workflows/releases/download/${ARGO_VERSION}/argo-linux-${TARGETARCH}.gz" \
    && gunzip "argo-linux-${TARGETARCH}.gz" \
    && chmod +x "argo-linux-${TARGETARCH}" \
    && mv "argo-linux-${TARGETARCH}" /usr/local/bin/argo

ARG JUST_VERSION="1.40.0"
RUN TARGETARCH=$(dpkg --print-architecture) \
    && case "${TARGETARCH}" in \
    amd64) JUST_TARGET="x86_64-unknown-linux-musl" ;; \
    arm64) JUST_TARGET="aarch64-unknown-linux-musl" ;; \
    *) echo "Unsupported architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac \
    && curl -sSfL "https://github.com/casey/just/releases/download/${JUST_VERSION}/just-${JUST_VERSION}-${JUST_TARGET}.tar.gz" \
    | tar -xz -C /usr/local/bin just \
    && chmod +x /usr/local/bin/just

USER ${USERNAME}
ENV PATH="/home/${USERNAME}/.local/bin:${PATH}"
RUN curl -LsSf https://astral.sh/uv/install.sh | bash

WORKDIR /workspaces/app
RUN RUNZSH=no CHSH=no sh -c "$(curl -fsSL https://raw.githubusercontent.com/ohmyzsh/ohmyzsh/master/tools/install.sh)"
