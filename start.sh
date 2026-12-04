#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Starting local Tamil Whisper backend on http://127.0.0.1:8010 ..."
"$ROOT_DIR/backend/.venv/bin/uvicorn" main:app --app-dir "$ROOT_DIR/backend" --host 127.0.0.1 --port 8010 &
BACKEND_PID=$!

cleanup() {
  echo "Stopping servers..."
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Starting frontend on http://localhost:5173 ..."
cd "$ROOT_DIR/frontend"
npm run dev
