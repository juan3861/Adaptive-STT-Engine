@echo off
setlocal
cd /d "F:\ADAPTIVE_STT_ENGINE\dashboard"
start "" "http://127.0.0.1:8096/"
python "F:\ADAPTIVE_STT_ENGINE\dashboard\run_dashboard.py"
