FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Copy shared modules and assets
COPY ../shared /app/shared
COPY ../branding /app/branding
COPY ../datasets /app/datasets

# Create data directory for vector DB persistence
RUN mkdir -p /app/data/vector_db

# Expose ports
# 7865 = Gradio Dashboard
# 8000 = FastAPI API
EXPOSE 7865 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Default: run both UI and API
CMD ["python", "app.py", "--both"]
