FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM ubuntu:24.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates python3 python3-venv ffmpeg fontconfig \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus \
        fonts-inter fonts-montserrat fonts-open-sans fonts-roboto-unhinted fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# GPU=1 добавляет библиотеки CUDA для Whisper (см. docker-compose.gpu.yml)
ARG GPU=0
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.12/site-packages/nvidia/cublas/lib:/opt/venv/lib/python3.12/site-packages/nvidia/cudnn/lib
COPY backend/requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/venv \
    && pip install --no-cache-dir -r /tmp/requirements.lock \
    && if [ "$GPU" = "1" ]; then pip install --no-cache-dir nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"; fi
COPY backend/ /app/backend/
RUN pip install --no-cache-dir --no-deps /app/backend
COPY --from=web /web/dist /app/web
COPY docker-entrypoint.sh /usr/local/bin/

ENV REKORTERTIK_DATA_DIR=/data REKORTERTIK_FRONTEND_DIR=/app/web REKORTERTIK_HOST=0.0.0.0
WORKDIR /app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"
ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["python", "-m", "rekortertik.api.server"]
