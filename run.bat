@echo off
cd /d "%~dp0"

echo [1/3] Generating dataset and training ML model...
python -m backend.train

echo [2/3] Running automated verification tests...
python -m tests.test_app

echo [3/3] Starting PulsePredict full-stack server on http://127.0.0.1:8000 ...
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
