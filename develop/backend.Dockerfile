FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUTO_AMV_ROOT=/app \
    PYTHONPATH=/app/main/src \
    XDG_CACHE_HOME=/home/appuser/.cache

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

WORKDIR /app
ARG AUTO_AMV_RUNTIME=gpu
COPY main/requirements*.txt main/install_requirements.py /app/main/
RUN if [ "$AUTO_AMV_RUNTIME" = "gpu" ]; then python /app/main/install_requirements.py --gpu; \
    else python /app/main/install_requirements.py; fi

COPY main /app/main
RUN mkdir -p /app/output /app/logs /app/data /app/models /home/appuser/.cache \
    && chown -R appuser:appuser /app /home/appuser
USER appuser
EXPOSE 18080
CMD ["uvicorn", "auto_amv.api.app:app", "--host", "0.0.0.0", "--port", "18080", "--proxy-headers", "--forwarded-allow-ips", "*"]
