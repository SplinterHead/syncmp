# ==========================================
# Global Build Variant Selector (cpu | cuda)
# ==========================================
ARG GPU_BACKEND=cpu

# ==========================================
# Stage 1: Frontend Builder
# ==========================================
FROM --platform=$BUILDPLATFORM node:22-alpine AS frontend-builder
WORKDIR /app/frontend

# Copy dependencies manifest
COPY frontend/package*.json ./
RUN npm install

# Copy frontend source files
COPY frontend/tsconfig*.json ./
COPY frontend/vite.config.ts ./
COPY frontend/tailwind.config.js ./
COPY frontend/postcss.config.js ./
COPY frontend/index.html ./
COPY frontend/src ./src

# Compile production assets into /app/frontend/dist
RUN npm run build

# ==========================================
# Stage 2A: CPU Backend Builder (macOS / ARM64 / CPU)
# ==========================================
FROM python:3.12-slim AS backend-builder-cpu
WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY backend/requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y opencv-python || true && \
    pip install --no-cache-dir --force-reinstall --no-deps "opencv-python-headless>=4.10.0,<4.11.0"

# ==========================================
# Stage 2B: FFmpeg NVENC Builder (CUDA)
# ==========================================
FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS ffmpeg-nvenc-builder
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        git \
        libx264-dev \
        nasm \
        pkg-config \
        wget \
        xz-utils \
        yasm && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /tmp/nv-codec-headers
RUN git clone --depth 1 -b n12.1.14.0 https://github.com/FFmpeg/nv-codec-headers.git . && \
    make install && \
    rm -rf /tmp/nv-codec-headers

WORKDIR /tmp/ffmpeg
RUN wget -q https://ffmpeg.org/releases/ffmpeg-6.1.2.tar.xz && \
    tar -xf ffmpeg-6.1.2.tar.xz --strip-components=1 && \
    ./configure \
        --prefix=/opt/ffmpeg \
        --enable-gpl \
        --enable-nonfree \
        --enable-libx264 \
        --enable-nvenc \
        --disable-doc \
        --disable-ffplay \
        --disable-static \
        --enable-shared && \
    make -j"$(nproc)" && \
    make install && \
    strip --strip-unneeded /opt/ffmpeg/bin/* /opt/ffmpeg/lib/*.so* || true && \
    rm -rf /opt/ffmpeg/include /opt/ffmpeg/lib/pkgconfig /opt/ffmpeg/share /tmp/ffmpeg

# ==========================================
# Stage 2C: CUDA Backend Builder (NVIDIA Prod)
# ==========================================
FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS backend-builder-cuda
ENV DEBIAN_FRONTEND=noninteractive \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
RUN uv python install 3.12 && \
    uv venv --python 3.12 /opt/venv && \
    rm -rf /opt/python/*/lib/python3.12/test \
           /opt/python/*/lib/python3.12/idlelib \
           /opt/python/*/lib/python3.12/tkinter \
           /opt/python/*/lib/python3.12/turtledemo \
           /opt/python/*/lib/python3.12/ensurepip

COPY backend/requirements.txt ./
RUN uv pip install --no-cache -r requirements.txt && \
    (uv pip uninstall opencv-python || true) && \
    (uv pip uninstall onnxruntime || true) && \
    uv pip install --no-cache "onnxruntime-gpu>=1.18.0,<1.21.0" && \
    uv pip install --no-cache --reinstall --no-deps "opencv-python-headless>=4.10.0,<4.11.0" && \
    find /opt/python /opt/venv -name '*.a' -delete

# ==========================================
# Stage 3A: Lightweight CPU Runtime Image
# ==========================================
FROM python:3.12-slim AS runner-cpu

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

# External JS runtime required by yt-dlp-ejs to solve YouTube challenges
COPY --from=denoland/deno:bin-2.9.10 /deno /usr/local/bin/deno

RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/sh -m appuser

WORKDIR /app

COPY --from=backend-builder-cpu /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SYNCMP_UPLOAD_DIR="/app/data/uploads" \
    SYNCMP_PROCESSING_DIR="/app/data/processing" \
    SYNCMP_HLS_DIR="/app/data/hls" \
    SYNCMP_THUMBNAILS_DIR="/app/data/thumbnails" \
    SYNCMP_STT_MODEL_DIR="/app/data/processing/models/whisper" \
    SYNCMP_OCR_MODEL_DIR="/app/data/processing/models/easyocr" \
    SYNCMP_SCENE_MODEL_DIR="/app/data/processing/models/transnetv2" \
    HF_HOME="/app/data/processing/models/hf" \
    SYNCMP_FRONTEND_DIST_DIR="/app/frontend/dist"

COPY --from=frontend-builder --chown=appuser:appgroup /app/frontend/dist /app/frontend/dist
COPY --chown=appuser:appgroup backend /app/backend

RUN mkdir -p /app/data/uploads /app/data/processing /app/data/processing/models/whisper /app/data/processing/models/hf /app/data/processing/models/easyocr /app/data/hls /app/data/thumbnails && \
    chown -R appuser:appgroup /app/data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

VOLUME ["/app/data/uploads"]

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ==========================================
# Stage 3B: NVIDIA CUDA + NVENC Runtime Image
# ==========================================
FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS runner-cuda
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        cuda-nvrtc-12-4 \
        libcublas-12-4 \
        libcudnn9-cuda-12=9.1.1.17-1 \
        libcufft-12-4 \
        libcurand-12-4 \
        libglib2.0-0 \
        libgomp1 \
        libx264-163 && \
    rm -rf /var/lib/apt/lists/*

COPY --from=ffmpeg-nvenc-builder /opt/ffmpeg/bin/ /usr/local/bin/
COPY --from=ffmpeg-nvenc-builder /opt/ffmpeg/lib/ /usr/local/lib/
# External JS runtime required by yt-dlp-ejs to solve YouTube challenges
COPY --from=denoland/deno:bin-2.9.10 /deno /usr/local/bin/deno

RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/sh -m appuser

WORKDIR /app

COPY --from=backend-builder-cuda /opt/python /opt/python
COPY --from=backend-builder-cuda /opt/venv /opt/venv
RUN { \
      echo "/usr/local/cuda/lib64"; \
      echo "/usr/local/cuda/targets/x86_64-linux/lib"; \
      echo "/usr/local/lib"; \
      echo "/usr/lib/x86_64-linux-gnu"; \
    } > /etc/ld.so.conf.d/00-cuda-syncmp.conf && ldconfig

ENV PATH="/opt/venv/bin:$PATH" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:/usr/local/cuda/targets/x86_64-linux/lib:/usr/local/lib:/usr/lib/x86_64-linux-gnu" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
    SYNCMP_UPLOAD_DIR="/app/data/uploads" \
    SYNCMP_PROCESSING_DIR="/app/data/processing" \
    SYNCMP_HLS_DIR="/app/data/hls" \
    SYNCMP_THUMBNAILS_DIR="/app/data/thumbnails" \
    SYNCMP_STT_MODEL_DIR="/app/data/processing/models/whisper" \
    SYNCMP_OCR_MODEL_DIR="/app/data/processing/models/easyocr" \
    SYNCMP_SCENE_MODEL_DIR="/app/data/processing/models/transnetv2" \
    HF_HOME="/app/data/processing/models/hf" \
    SYNCMP_FRONTEND_DIST_DIR="/app/frontend/dist"

COPY --from=frontend-builder --chown=appuser:appgroup /app/frontend/dist /app/frontend/dist
COPY --chown=appuser:appgroup backend /app/backend

RUN mkdir -p /app/data/uploads /app/data/processing /app/data/processing/models/whisper /app/data/processing/models/hf /app/data/processing/models/easyocr /app/data/hls /app/data/thumbnails && \
    chown -R appuser:appgroup /app/data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1

VOLUME ["/app/data/uploads"]

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ==========================================
# Stage 4: Selected Runtime Target
# ==========================================
FROM runner-${GPU_BACKEND} AS runner
