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
COPY ../shared /app/shared
COPY ../branding /app/branding
COPY ../datasets /app/datasets

# Expose ports for Gradio UI and FastAPI
EXPOSE 7863 8000

# Default: run Gradio app
CMD ["python", "app.py"]
