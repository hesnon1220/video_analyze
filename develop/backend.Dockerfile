FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUTO_AMV_ROOT=/app \
    PYTHONPATH=/app/main/src \
    TORCH_HOME=/home/appuser/.cache/torch \
    YOLO_CONFIG_DIR=/home/appuser/.cache/ultralytics \
    XDG_CACHE_HOME=/home/appuser/.cache

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

WORKDIR /app
COPY main/requirements.txt /app/main/requirements.txt
COPY main/requirements-optional.txt /app/main/requirements-optional.txt
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 \
    && pip install --no-cache-dir -r /app/main/requirements.txt \
    && pip install --no-cache-dir ultralytics demucs

COPY main/requirements-subtitles.txt /app/main/requirements-subtitles.txt
RUN pip install --no-cache-dir -r /app/main/requirements-subtitles.txt

COPY main /app/main
RUN mkdir -p /app/output /app/logs /app/data /app/models /home/appuser/.cache /tmp/ultralytics \
    && chown -R appuser:appuser /app /home/appuser
USER appuser
EXPOSE 18080
CMD ["uvicorn", "auto_amv.api.app:app", "--host", "0.0.0.0", "--port", "18080", "--proxy-headers", "--forwarded-allow-ips", "*"]
