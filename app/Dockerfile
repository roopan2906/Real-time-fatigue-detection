# =============================================================================
# AURA Streamlit demo UI
#   docker build -f app/Dockerfile -t aura-app .
# Talks to the API through $API_URL (compose: http://api:8000) — never localhost.
# =============================================================================
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENCV_LOG_LEVEL=ERROR \
    MPLBACKEND=Agg \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

RUN apt-get update && apt-get install -y --no-install-recommends \
      libgomp1 libglib2.0-0 libgl1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip uninstall -y opencv-contrib-python opencv-python || true \
    && pip install --no-deps --force-reinstall "opencv-contrib-python-headless==4.10.0.84"

COPY src ./src
COPY app ./app
COPY api ./api
COPY models ./models
COPY data/labels ./data/labels
COPY data/videos/demo_clip.mp4 data/videos/demo_clip_schedule.csv ./data/videos/
COPY data/images ./data/images

RUN useradd -m -u 10002 aura \
    && mkdir -p /app/data /app/models /app/.streamlit \
    && chown -R aura:aura /app
USER aura

ENV API_URL=http://api:8000 \
    DB_BACKEND=sqlite \
    LOG_LEVEL=INFO

EXPOSE 8501

HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).read()==b'ok' else 1)"

# --server.enableCORS false: the preview/proxy rewrites the Host header, and
# Streamlit's static-asset origin check would otherwise reject it.
CMD ["sh", "-c", "streamlit run app/streamlit_app.py \
  --server.port ${STREAMLIT_SERVER_PORT:-8501} \
  --server.address 0.0.0.0 \
  --server.enableCORS false \
  --server.enableXsrfProtection false"]
