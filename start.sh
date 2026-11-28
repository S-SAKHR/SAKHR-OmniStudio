#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"
source .venv/bin/activate

# Kill any running uvicorn processes and wait for the port to free up
pkill -9 -f uvicorn 2>/dev/null || true
sleep 1

PORT="${1:-8000}"
echo "Starting SAKHR OmniStudio at http://127.0.0.1:${PORT} ..."
exec uvicorn router_api:app --host 127.0.0.1 --port "$PORT" --reload
