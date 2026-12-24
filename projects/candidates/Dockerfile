# projects/candidates/Dockerfile

FROM python:3.14-slim-trixie AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1

COPY --from=ghcr.io/astral-sh/uv:0.11.28-python3.14-trixie /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-install-workspace --package candidates

COPY pyproject.toml uv.lock ./
COPY libs/lynceus-core ./libs/lynceus-core
COPY projects/candidates ./projects/candidates

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-editable --package candidates


FROM python:3.14-slim-trixie AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    procps \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv

ENTRYPOINT []
