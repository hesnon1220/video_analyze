FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUTO_AMV_ROOT=/app \
    PYTHONPATH=/app/main/src \
    XDG_CACHE_HOME=/home/appuser/.cache \
    TORCH_HOME=/home/appuser/.cache/torch \
    TORCHINDUCTOR_CACHE_DIR=/home/appuser/.cache/torch/inductor \
    TRITON_CACHE_DIR=/home/appuser/.cache/torch/triton \
    CUDA_CACHE_PATH=/home/appuser/.cache/cuda \
    HF_HUB_DISABLE_TELEMETRY=1 \
    ORT_DISABLE_TELEMETRY=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser

WORKDIR /app
# gpu: PyTorch and ONNX Runtime on CUDA 13 (NVIDIA driver 580 or newer). Anything else: CPU only, no PyTorch.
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
