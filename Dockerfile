FROM node:22-bookworm-slim AS dashboard
WORKDIR /dashboard
COPY dashboard/package*.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/index.html ./
COPY dashboard/src ./src
RUN npm run build

FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 HOME=/tmp
WORKDIR /app
COPY deploy/requirements.txt /tmp/runtime.txt
RUN pip install --no-cache-dir --only-binary=:all: -r /tmp/runtime.txt
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu && pip check
RUN groupadd -g 10001 aegis && useradd -M -u 10001 -g aegis aegis && \
    mkdir -p data/state data/raw/smd models/anomaly_v2/heldout reports/anomaly_v2/heldout && \
    chown -R aegis:aegis data/state reports
COPY src ./src
COPY demo/recording.json ./demo/recording.json
COPY --from=dashboard /dashboard/dist ./dashboard/dist
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=5s --start-period=15s --retries=3 CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health/ready',timeout=4)"]
CMD ["python","-m","uvicorn","src.api.main:app","--host","0.0.0.0","--port","8000","--workers","1"]
