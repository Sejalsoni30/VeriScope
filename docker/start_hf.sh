#!/usr/bin/env bash
# Combined startup script for Hugging Face Spaces (free Docker Space, port 7860)
set -euo pipefail

export API_BASE_URL="http://127.0.0.1:8000"

# Start FastAPI backend in background
uvicorn api.main:app --host 127.0.0.1 --port 8000 &
API_PID=$!

# Ensure child process terminates on container stop
trap "kill ${API_PID} 2>/dev/null || true" EXIT

# Wait briefly for FastAPI readiness
for i in $(seq 1 20); do
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

# Start Streamlit on Hugging Face Spaces port 7860
exec streamlit run app/streamlit_app.py \
    --server.port "${PORT:-7860}" \
    --server.address 0.0.0.0 \
    --server.headless true
