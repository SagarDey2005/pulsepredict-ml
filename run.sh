#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/3] Generating dataset & training ML model..."
python3 -m backend.train

echo "[2/3] Running automated verification tests..."
python3 -m tests.test_app

echo "[3/3] Starting PulsePredict full-stack server on http://127.0.0.1:8000 ..."
exec python3 -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
