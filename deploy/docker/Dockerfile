# syntax=docker/dockerfile:1.7
# Multi-arch (linux/amd64, linux/arm64) image for all AQP commands.
# Build from the repo root:  docker buildx build -f deploy/docker/Dockerfile .
ARG PYTHON_VERSION=3.12

# ---------- builder: resolve & install dependencies with uv (respects uv.lock) ----------
FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Layer 1: third-party deps only (cached unless pyproject/uv.lock change).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --frozen --no-dev --no-install-project --extra all

# Layer 2: the project itself (editable, so aqp.core.config REPO_ROOT == /app).
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY config ./config
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra all

# ---------- runtime ----------
FROM python:${PYTHON_VERSION}-slim AS runtime
ARG VERSION=0.1.0
ARG REVISION=unknown
ARG CREATED=unknown
LABEL org.opencontainers.image.title="aqp" \
      org.opencontainers.image.description="Agentic Quant Research Platform" \
      org.opencontainers.image.source="https://github.com/vtghub/AgenticQuantResearchPlatform" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.created="${CREATED}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends tini \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 aqp \
    && useradd --uid 10001 --gid 10001 --home-dir /home/aqp --create-home --shell /usr/sbin/nologin aqp \
    && mkdir -p /app/var/home /app/var/cache /app/var/data \
    && chown -R 10001:10001 /app/var

COPY --from=builder --chown=10001:10001 /app /app

# HOME and caches point to writable locations so the root FS can be read-only
# (mount a volume/emptyDir at /app/var and /tmp).
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/app/var/home \
    XDG_CACHE_HOME=/app/var/cache \
    MPLCONFIGDIR=/app/var/cache/matplotlib \
    AQP_DATA_DIR=/app/var/data \
    AQP_CONFIG_DIR=/app/config \
    AQP_LOG_JSON=true

WORKDIR /app
USER 10001:10001
VOLUME ["/app/var"]
EXPOSE 8000

# python (not curl) because slim has no curl. Job containers disable this in compose/k8s.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["/usr/bin/tini", "--", "aqp"]
CMD ["api", "--host", "0.0.0.0", "--port", "8000"]
