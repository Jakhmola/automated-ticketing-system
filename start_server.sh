#!/usr/bin/env bash
# Start the Automated Ticketing System (FastAPI) on Linux/macOS
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/backend"

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
