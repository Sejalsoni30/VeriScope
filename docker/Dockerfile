# ==============================================================================
# VeriScope Dockerfile (API & Streamlit)
# Build from repo root: docker build -f docker/Dockerfile -t veriscope .
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System packages for compiling lxml/trafilatura cleanly if wheels miss
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY app/ ./app/
COPY docker/start_hf.sh ./docker/start_hf.sh
RUN chmod +x ./docker/start_hf.sh && pip install --no-deps -e .

# Non-root user for security best practice
RUN useradd -m -u 1000 veriscope && chown -R veriscope:veriscope /app
USER veriscope

EXPOSE 8000 8501 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
