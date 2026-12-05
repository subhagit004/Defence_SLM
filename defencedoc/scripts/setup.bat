@echo off
python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
echo Place model folders in .\models (see models\README.md), then run: uvicorn backend.app.main:app --port 8000
