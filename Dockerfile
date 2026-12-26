FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8787 \
    DALET_PUBLIC_BYOK=1 \
    DALET_TRUST_PROXY=1 \
    DALET_CORS_ORIGINS=https://www.allenge.me,https://allenge007.github.io

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY vendor ./vendor
COPY docs/index.html docs/recorded-runs.json ./docs/

# Editable install keeps `dalet_search.__file__` under `/app/src` so `vendor/` and `docs/` resolve cleanly.
RUN pip install --no-cache-dir -e . \
    && useradd --create-home --shell /usr/sbin/nologin --uid 10001 appuser

USER appuser

EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8787\")}/api/health', timeout=3)" || exit 1

CMD ["sh", "-c", "exec python -m dalet_search demo --host 0.0.0.0 --port ${PORT:-8787} --public-byok --trust-proxy --cors-origins \"${DALET_CORS_ORIGINS:-https://www.allenge.me,https://allenge007.github.io}\""]
