FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    MONITORING_DB_PATH=/app/monitoring/monitoring.db

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Copy application source, config, and Streamlit assets
COPY params.yaml pyproject.toml ./
COPY configs/ ./configs/
COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY .streamlit/ ./.streamlit/

# Create runtime directories and prepare dataset + trained model artifacts explicitly
RUN mkdir -p /app/data/raw /app/data/processed /app/models/artifacts /app/reports/figures /app/reports/evaluation /app/monitoring \
    && python -m scripts.run_pipeline --download

# Create non-root user (numeric UID 1000 for Kubernetes runAsNonRoot compatibility)
RUN useradd --uid 1000 --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

USER 1000

EXPOSE 8501 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)" || exit 1

CMD ["python", "-m", "scripts.docker_entrypoint"]
