# =============================================================================
# AURA FastAPI service
#   docker build -f api/Dockerfile -t aura-api .
# Build context = repository root (the Dockerfiles need src/, api/, models/, data/).
# =============================================================================
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENCV_LOG_LEVEL=ERROR \
    MPLBACKEND=Agg

# libgomp  -> LightGBM OpenMP threading
# libglib2.0-0, libgl1 -> MediaPipe's native graph runtime (headless cv2 still needs glib)
RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libglib2.0-0 libgl1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- dependency layer (cached until requirements.txt changes) -------------- #
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    # mediapipe hard-declares opencv-contrib-python; the headless wheel is the one
    # that imports without a display server. Swap it, keeping pip metadata coherent.
    && pip uninstall -y opencv-contrib-python opencv-python || true \
    && pip install --no-deps --force-reinstall "opencv-contrib-python-headless==4.10.0.84"

# ---- application ------------------------------------------------------------ #
COPY src ./src
COPY api ./api
COPY models ./models
COPY data/labels ./data/labels
COPY data/videos/demo_clip.mp4 data/videos/demo_clip_schedule.csv ./data/videos/
COPY data/images ./data/images
COPY scripts ./scripts
COPY evaluation ./evaluation

RUN useradd -m -u 10001 aura \
    && mkdir -p /app/data /app/models \
    && chown -R aura:aura /app
USER aura

ENV API_HOST=0.0.0.0 \
    API_PORT=8000 \
    DB_BACKEND=auto \
    LOG_LEVEL=INFO

EXPOSE 8000

# Container-level healthcheck (no curl in slim images -> stdlib urllib).
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import os,urllib.request,sys; \
url=f\"http://127.0.0.1:{os.getenv('API_PORT','8000')}/health\"; \
sys.exit(0 if urllib.request.urlopen(url, timeout=4).status==200 else 1)"

# Train on first boot if the artifacts are absent (data/labels/features.csv ships in
# the image, so `docker compose up` is genuinely one command).
CMD ["sh", "-c", "[ -f models/fatigue_lgbm.pkl ] || python src/train.py --search-iter 8; \
uvicorn api.main:app --host ${API_HOST:-0.0.0.0} --port ${API_PORT:-8000} --workers ${API_WORKERS:-1}"]
