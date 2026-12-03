#!/bin/bash
# DocuMind — run with: ./run.sh  (Mac / Linux)
# Creates the venv and installs dependencies on first run.
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
  source .venv/bin/activate
  echo "Installing dependencies (first run takes a few minutes)..."
  pip install -r requirements.txt
else
  source .venv/bin/activate
fi
echo ""
echo "Starting DocuMind — open http://127.0.0.1:8000 in your browser."
uvicorn app.main:app --reload
