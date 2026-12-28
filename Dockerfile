FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
ARG LIGHTSTACK_EXTRAS=""
RUN set -efu; \
    set --; \
    for extra in $LIGHTSTACK_EXTRAS; do \
      case "$extra" in \
        local|documents|office|neo4j|all) set -- "$@" --extra "$extra" ;; \
        *) echo "Unknown LightStack runtime extra: $extra" >&2; exit 2 ;; \
      esac; \
    done; \
    uv sync --frozen --no-dev --compile-bytecode "$@"

# indexes, caches and HF model weights live on volumes
VOLUME ["/app/.lightstack", "/root/.cache"]

EXPOSE 8000

ENTRYPOINT ["uv", "run", "--no-sync", "lightstack"]
CMD ["serve", "--host", "0.0.0.0"]
