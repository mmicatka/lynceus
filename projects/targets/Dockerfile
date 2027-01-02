# projects/targets/Dockerfile


FROM python:3.14-slim-trixie AS fpocket-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libnetcdf-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/Discngine/fpocket.git /tmp/fpocket \
    && make -C /tmp/fpocket -j"$(nproc)" \
    && make -C /tmp/fpocket install

FROM python:3.14-slim-trixie

RUN apt-get update && apt-get install -y --no-install-recommends \
    procps \
    curl \
<<<<<<< Updated upstream
    openjdk-25-jdk \
=======
    ca-certificates \
    libnetcdf-dev \
>>>>>>> Stashed changes
    git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=fpocket-builder /usr/local/bin/fpocket /usr/local/bin/mdpocket /usr/local/bin/

COPY --from=ghcr.io/astral-sh/uv:0.11.28-python3.14-trixie /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/

<<<<<<< Updated upstream
ENV P2RANK_VERSION=2.5.1
ENV P2RANK_HOME=/opt/p2rank_${P2RANK_VERSION}
ENV PATH="${P2RANK_HOME}:${PATH}"

RUN curl -fsSL "https://github.com/rdk/p2rank/releases/download/${P2RANK_VERSION}/p2rank_${P2RANK_VERSION}.tar.gz" \
    | tar -xz -C /opt
=======
RUN command -v fpocket && command -v mdpocket
>>>>>>> Stashed changes

WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY libs/lynceus-core ./libs/lynceus-core
COPY projects/targets ./projects/targets

WORKDIR /app/projects/targets

RUN uv pip install --system --no-cache-dir .

ENTRYPOINT []
