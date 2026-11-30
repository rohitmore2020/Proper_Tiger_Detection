# Stage 1: Export ONNX models & pre-build gallery cache
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY backend/requirements.txt /build/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /build/backend/requirements.txt onnx onnxruntime onnxscript

COPY backend /build/backend
COPY dataset /build/dataset

RUN curl -L -o /build/best_yolov8.pt "https://github.com/Gaurav0502/tiger-detection-using-enlightengan-and-yolo/raw/main/weights/best_yolov8.pt" && \
    PYTHONPATH=/build/backend python /build/backend/export_onnx.py && \
    PYTHONPATH=/build/backend python -c "from app.services.reid_engine import get_reid_engine; get_reid_engine()"

# Stage 2: Lightweight ONNX-only runtime (< 350 MB RAM, fits Render Free 512 MB)
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY backend/requirements-render.txt /app/backend/requirements-render.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/backend/requirements-render.txt

COPY --from=builder /build/best_yolov8.onnx /app/best_yolov8.onnx
COPY --from=builder /build/dinov2_small.onnx /app/dinov2_small.onnx
COPY --from=builder /build/backend /app/backend
COPY --from=builder /build/dataset /app/dataset

RUN mkdir -p /app/backend/uploads && chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    PYTHONPATH=/app/backend \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
