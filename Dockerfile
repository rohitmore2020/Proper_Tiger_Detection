FROM python:3.11-slim

# System dependencies required by OpenCV / Ultralytics YOLO
RUN apt-get update && apt-get install -y --no-install-recommends \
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

# Copy backend code and curated reference dataset
COPY backend /app/backend
COPY dataset /app/dataset

RUN mkdir -p /app/backend/uploads && chown -R user:user /app

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    PYTHONPATH=/app/backend \
    HF_HOME=/home/user/.cache/huggingface \
    YOLO_CONFIG_DIR=/home/user/.config/Ultralytics

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]

