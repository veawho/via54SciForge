FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir . \
    && useradd --create-home --uid 10001 mcp \
    && chown -R mcp:mcp /app

USER mcp

# MCP stdio server: JSON-RPC on stdout, logs on stderr.
CMD ["via54-sciforge-mcp"]
