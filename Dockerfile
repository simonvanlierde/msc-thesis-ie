# Hermetic runtime for the reproducible Snakemake pipeline.
# The uv.lock-pinned environment (GDAL/PROJ/GEOS via wheels + Python stack +
# Snakemake) is installed into /opt/venv, so the workflow runs without --sdm conda.
# The venv lives outside /work so that bind-mounting the repo does not shadow it.
# See docs/pipeline.md for the bind mount and runtime credentials.
FROM ghcr.io/astral-sh/uv:python3.15-trixie-slim@sha256:053efa9652f89ac056731b55b4912131fca1dd644d472b6a40340a62f183a5db

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /work

# Resolve dependencies before the source is present, so the layer caches across edits.
# Rasterio needs Expat at runtime; immutables needs a temporary C compiler.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=README.md,target=README.md \
    apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev libexpat1 \
    && uv sync --locked --no-dev --no-install-project \
    && apt-get purge -y --auto-remove gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

COPY . /work
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev \
    && groupadd --gid 1000 cooling \
    && useradd --create-home --uid 1000 --gid cooling cooling \
    && chown cooling:cooling /work

ENV PATH="/opt/venv/bin:$PATH"

USER cooling:cooling

CMD ["snakemake", "--cores", "1"]
