# Kernel Agent dashboard — read-only, standard-library Python, no pip install.
# Build from the repository root:
#   docker build -f dashboard/Dockerfile -t kernel-agent-dashboard .
#   docker run --rm -p 8080:8080 kernel-agent-dashboard
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080 \
    RESULTS_DIR=/app/results

WORKDIR /app
COPY dashboard/ dashboard/
COPY tasks/rmsnorm_starter.cu tasks/rmsnorm_starter.cu
COPY results/ results/

RUN useradd --system --uid 10001 app && chown -R app /app
USER app

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import os,urllib.request;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
# PORT is injected by Cloud Run / Render / Railway / Fly / Heroku-style platforms.
CMD ["python", "-m", "dashboard", "serve"]
