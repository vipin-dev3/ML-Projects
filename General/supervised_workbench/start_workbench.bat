@echo off
cd /d "%~dp0"
echo Starting Supervised ML Workbench at http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
".venv\Scripts\python.exe" server.py --host 127.0.0.1 --port 8000
pause
