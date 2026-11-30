FROM python:3.11-slim

# System dependencies required by OpenCV / Ultralytics YOLO
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs as UID 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU PyTorch first for smaller image size, then remaining deps
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r /app/backend/requirements.txt

# Copy backend code, curated reference dataset, and download tiger-only YOLO weights
COPY backend /app/backend
COPY dataset /app/dataset
RUN curl -L -o /app/best_yolov8.pt "https://github.com/Gaurav0502/tiger-detection-using-enlightengan-and-yolo/raw/main/weights/best_yolov8.pt"

RUN mkdir -p /app/backend/uploads && chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    PYTHONPATH=/app/backend \
    HF_HOME=/home/user/.cache/huggingface \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

