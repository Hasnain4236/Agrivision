# ============================================
# AgriVision - Dockerfile (serves the web app + API on port 8000)
#
#   docker build -t agrivision .
#   docker run -p 8000:8000 --env-file .env agrivision
#
# Secrets (.env) are passed at run time, never copied into the image.
# ============================================
FROM python:3.12-slim

WORKDIR /app

# OpenCV (pulled in by ultralytics) needs libGL + glib at runtime.
# (libgl1-mesa-glx no longer exists in current Debian; libgl1 replaces it.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch wheels: the default Linux wheels bundle ~3 GB of CUDA libraries.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements-serve.txt

# Application code, web frontend and the trained 38-class disease model
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY Yolo_model/ ./Yolo_model/

RUN mkdir -p data/soil_cache logs

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/v1/health', timeout=8).status == 200 else 1)"

# One worker: each worker loads its own copy of the model.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
