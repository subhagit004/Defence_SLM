#!/usr/bin/env bash
set -e
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "Place model folders in ./models (see models/README.md), then run:"
echo "  uvicorn backend.app.main:app --reload --port 8000   (from project root, PYTHONPATH=backend not needed)"
