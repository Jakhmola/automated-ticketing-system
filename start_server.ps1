# Starting Automated Ticketing System (FastAPI)...
cd backend
& ".\venv\Scripts\Activate.ps1"
& ".\venv\Scripts\python.exe" -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload
