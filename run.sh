#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi

if [ ! -f "$ROOT_DIR/model/tb_model.pth" ]; then
  echo "Trained model not found. Downloading dataset and training..."
  "$PYTHON_BIN" "$ROOT_DIR/model/download_dataset.py"
  "$PYTHON_BIN" "$ROOT_DIR/model/train.py"
fi

echo "Starting FastAPI backend on http://localhost:8000 ..."
(cd "$ROOT_DIR/backend" && "$PYTHON_BIN" -m uvicorn main:app --host 0.0.0.0 --port 8000) &
BACKEND_PID=$!

trap 'kill "$BACKEND_PID" 2>/dev/null || true' EXIT

echo "Starting Vite frontend on http://localhost:5173 ..."
cd "$ROOT_DIR/frontend"
if [ ! -d node_modules ]; then
  npm install
fi
npm run dev -- --port 5173
