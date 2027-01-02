# MidFlight server image. On linux/amd64 the PyTorch wheel from PyPI includes CUDA, so the image
# runs on NVIDIA GPUs with `docker run --gpus all`. Build a smaller CPU-only image with
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
# Model weights are not in the image; they download to /data/hf on first start (mount a volume there).
FROM python:3.12-slim

ARG TORCH_INDEX=""
ARG TORCH_VERSION=2.6.0
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/data/hf HOST=0.0.0.0 PORT=8000

RUN if [ -n "$TORCH_INDEX" ]; then pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX"; \
    else pip install "torch==${TORCH_VERSION}"; fi

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY midflight ./midflight
RUN pip install ".[server]" && useradd -m -u 1000 midflight && mkdir -p /data/hf && chown -R midflight /data

USER midflight
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
LABEL org.opencontainers.image.source="https://github.com/TheArchitect2000/MidFlight" \
      org.opencontainers.image.description="MidFlight: LLM router that switches models mid-answer" \
      org.opencontainers.image.licenses="Apache-2.0"
ENTRYPOINT ["midflight", "serve"]
