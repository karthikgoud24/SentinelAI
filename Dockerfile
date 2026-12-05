
# ==========================================
# SentinelAI - Production Dockerfile
# ==========================================

# Python base image
FROM python:3.12-slim

# Prevent Python from generating .pyc files
ENV PYTHONDONTWRITEBYTECODE=1

# Display Python logs immediately
ENV PYTHONUNBUFFERED=1

# Set default application port
ENV PORT=10000

# ==========================================
# Install system dependencies
# ==========================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# ==========================================
# Set working directory
# ==========================================

WORKDIR /app

# ==========================================
# Install Python dependencies
# ==========================================

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ==========================================
# Copy SentinelAI project files
# ==========================================

COPY . .

# ==========================================
# Train message classification model
# ==========================================

RUN python train.py --data data/sample_dataset.csv

# ==========================================
# Configure application port
# ==========================================

EXPOSE 10000

# ==========================================
# Start FastAPI backend
# ==========================================

CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
